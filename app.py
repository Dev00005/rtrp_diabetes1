import os
import joblib
import pandas as pd
import numpy as np
import shap
from flask import Flask, request, jsonify, render_template, send_file
from flask_cors import CORS
from flask_migrate import Migrate
from models import db, Prediction
from datetime import datetime
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from io import BytesIO

app = Flask(__name__)
CORS(app)

# Database Config
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///diabetes_advanced.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

db.init_app(app)
migrate = Migrate(app, db)

# Load Model and Training Data
MODEL_PATH = 'models/diabetes_model.pkl'
TRAIN_DATA_PATH = 'models/train_data.pkl'
SCALER_PATH = 'models/scaler.pkl'

model = None
X_train = None
explainer = None
scaler = None

if os.path.exists(MODEL_PATH):
    model = joblib.load(MODEL_PATH)
if os.path.exists(TRAIN_DATA_PATH):
    X_train = joblib.load(TRAIN_DATA_PATH)
    if model:
        # Logistic Regression usually uses KernelExplainer or LinearExplainer
        # KernelExplainer is more general. We use a subset for background.
        background = shap.sample(X_train, 50)
        explainer = shap.KernelExplainer(model.predict_proba, background)
if os.path.exists(SCALER_PATH):
    scaler = joblib.load(SCALER_PATH)

def get_recommendations(data):
    recs = {
        'general': [],
        'prefer': [],
        'avoid': []
    }
    
    # Blood Sugar Logic
    if data['glucose'] > 140:
        recs['general'].append("Your glucose level is high. Immediate lifestyle changes are recommended.")
        recs['prefer'].append("Whole grains, leafy greens, berries, fatty fish.")
        recs['avoid'].append("Sugary sodas, white bread, processed snacks, sweetened cereals.")
    else:
        recs['prefer'].append("Fiber-rich vegetables, lean proteins.")
        recs['avoid'].append("Excessive refined carbs.")

    # BMI Logic
    if data['bmi'] > 25:
        recs['general'].append("Maintaining a healthy weight can significantly reduce diabetes risk.")
        recs['prefer'].append("High-fiber foods, legumes, lean poultry, water over juices.")
        recs['avoid'].append("Trans fats, fast food, high-calorie desserts, fried foods.")
    
    # Blood Pressure Logic
    if data['blood_pressure'] > 90:
        recs['general'].append("High blood pressure detected. Reduce sodium intake.")
        recs['prefer'].append("Potassium-rich foods (bananas, spinach), low-fat dairy.")
        recs['avoid'].append("Table salt, canned soups, processed meats, pickles.")

    if not recs['general']:
        recs['general'].append("Your metrics are currently in a healthy range. Keep it up!")
        recs['prefer'].append("Balanced diet with complex carbs and proteins.")
        recs['avoid'].append("Excessive sugar and sedentary habits.")

    return recs

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/history-page')
def history_page():
    return render_template('history.html')

@app.route('/result/<int:id>')
def result_page(id):
    prediction = Prediction.query.get_or_404(id)
    return render_template('result.html', id=id)

@app.route('/api/prediction/<int:id>')
def get_prediction_api(id):
    prediction = Prediction.query.get_or_404(id)
    # We need to re-calculate SHAP values for the result page if we don't store them
    # For simplicity, we'll return the data and let the frontend request SHAP if needed
    # Or better, we calculate SHAP here and return it all.
    
    features = ['Pregnancies', 'Glucose', 'BloodPressure', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']
    input_data = pd.DataFrame([[
        prediction.pregnancies, prediction.glucose, prediction.blood_pressure, 
        prediction.insulin, prediction.bmi, prediction.diabetes_pedigree, prediction.age
    ]], columns=features)

    # Scale features
    if scaler:
        input_scaled = scaler.transform(input_data)
        input_scaled_df = pd.DataFrame(input_scaled, columns=features)
    else:
        input_scaled_df = input_data

    # SHAP Explanation
    shap_values = explainer.shap_values(input_scaled_df)
    if isinstance(shap_values, list):
        sv = shap_values[1][0]
    else:
        sv = shap_values[0, :, 1] if len(shap_values.shape) == 3 else shap_values[0]

    feature_importance = []
    for i, val in enumerate(sv):
        feature_importance.append({'feature': features[i], 'importance': float(val)})
    feature_importance = sorted(feature_importance, key=lambda x: abs(x['importance']), reverse=True)[:5]

    data = prediction.to_dict()
    # Parse recommendations from string if stored as "gen | pref | avoid"
    # Actually, let's just re-generate them based on the saved data for consistency
    recs = get_recommendations({
        'glucose': prediction.glucose,
        'bmi': prediction.bmi,
        'blood_pressure': prediction.blood_pressure,
        'age': prediction.age,
        'insulin': prediction.insulin
    })
    
    data['feature_importance'] = feature_importance
    data['dietary'] = recs
    return jsonify(data)

@app.route('/predict', methods=['POST'])
def predict():
    if not model or not explainer:
        return jsonify({'error': 'Model not ready.'}), 500
    
    data = request.get_json()
    try:
        patient_name = data.get('patientName', 'Anonymous')
        gender = data.get('gender')
        pregnancies = int(data.get('pregnancies', 0))
        glucose = float(data.get('glucose'))
        bp = float(data.get('bloodPressure'))
        insulin = float(data.get('insulin'))
        bmi = float(data.get('bmi'))
        pedigree = float(data.get('pedigreeFunction'))
        age = int(data.get('age'))

        # Prepare features
        features = ['Pregnancies', 'Glucose', 'BloodPressure', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']
        input_data = pd.DataFrame([[pregnancies, glucose, bp, insulin, bmi, pedigree, age]], columns=features)

        # Scale features
        if scaler:
            input_scaled = scaler.transform(input_data)
            input_scaled_df = pd.DataFrame(input_scaled, columns=features)
        else:
            input_scaled_df = input_data

        # Predict
        prob = model.predict_proba(input_scaled_df)[0][1]
        risk_percentage = round(prob * 100, 2)
        
        if risk_percentage <= 30:
            risk_level = "Low Risk"
        elif risk_percentage <= 60:
            risk_level = "Moderate Risk"
        else:
            risk_level = "High Risk"

        # Recommendations for database storage (simple version)
        recs = get_recommendations({'glucose': glucose, 'bmi': bmi, 'blood_pressure': bp, 'age': age, 'insulin': insulin})
        rec_text = " | ".join(recs['general']) + " || " + ", ".join(recs['prefer']) + " || " + ", ".join(recs['avoid'])

        # Save to DB
        new_pred = Prediction(
            patient_name=patient_name,
            gender=gender, pregnancies=pregnancies, glucose=glucose,
            blood_pressure=bp, insulin=insulin, bmi=bmi,
            diabetes_pedigree=pedigree, age=age,
            risk_percentage=risk_percentage, risk_level=risk_level,
            recommendations=rec_text
        )
        db.session.add(new_pred)
        db.session.commit()
        
        # Generate token number after saving (using ID)
        new_pred.token_number = f"TKN-{new_pred.id:04d}"
        db.session.commit()

        return jsonify({
            'id': new_pred.id,
            'status': 'success'
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/history', methods=['GET'])
def history():
    predictions = Prediction.query.order_by(Prediction.created_at.desc()).all()
    return jsonify([p.to_dict() for p in predictions])

@app.route('/delete/<int:id>', methods=['DELETE'])
def delete_prediction(id):
    pred = Prediction.query.get_or_404(id)
    db.session.delete(pred)
    db.session.commit()
    return jsonify({'status': 'deleted'})

@app.route('/generate-pdf/<int:id>')
def generate_pdf(id):
    pred = Prediction.query.get_or_404(id)
    
    buffer = BytesIO()
    p = canvas.Canvas(buffer, pagesize=letter)
    width, height = letter

    p.setFont("Helvetica-Bold", 16)
    p.drawString(100, height - 50, "Diabetes Prediction Report")
    
    p.setFont("Helvetica-Bold", 12)
    p.drawString(100, height - 80, f"Token: {pred.token_number}")
    p.drawString(100, height - 100, f"Patient Name: {pred.patient_name}")
    
    p.setFont("Helvetica", 10)
    p.drawString(100, height - 120, f"Date: {pred.created_at.strftime('%Y-%m-%d %H:%M')}")
    p.drawString(100, height - 140, f"Gender: {pred.gender} | Age: {pred.age}")
    
    p.drawString(100, height - 150, "Metrics:")
    p.drawString(120, height - 170, f"Glucose: {pred.glucose} mg/dL")
    p.drawString(120, height - 190, f"Blood Pressure: {pred.blood_pressure} mm Hg")
    p.drawString(120, height - 210, f"BMI: {pred.bmi}")
    p.drawString(120, height - 230, f"Insulin: {pred.insulin}")
    p.drawString(120, height - 250, f"Pregnancies: {pred.pregnancies}")

    p.setFont("Helvetica-Bold", 14)
    p.drawString(100, height - 290, "Assessment Result:")
    p.drawString(100, height - 310, f"Risk Level: {pred.risk_level}")
    p.drawString(100, height - 330, f"Risk Percentage: {pred.risk_percentage}%")

    p.setFont("Helvetica-Bold", 14)
    p.drawString(100, height - 370, "Personalized Recommendations:")
    p.setFont("Helvetica", 10)
    
    # Re-calculate dietary info for PDF
    recs = get_recommendations({
        'glucose': pred.glucose,
        'bmi': pred.bmi,
        'blood_pressure': pred.blood_pressure,
        'age': pred.age,
        'insulin': pred.insulin
    })
    
    y_pos = height - 390
    for rec in recs['general']:
        p.drawString(120, y_pos, f"- {rec}")
        y_pos -= 15

    p.setFont("Helvetica-Bold", 12)
    p.drawString(100, y_pos - 20, "Dietary Advice:")
    y_pos -= 40
    
    p.setFont("Helvetica-Bold", 10)
    p.drawString(120, y_pos, "Foods to Prefer:")
    p.setFont("Helvetica", 10)
    y_pos -= 15
    for item in recs['prefer']:
        p.drawString(140, y_pos, f"- {item}")
        y_pos -= 15
        
    p.setFont("Helvetica-Bold", 10)
    p.drawString(120, y_pos - 10, "Foods to Avoid:")
    p.setFont("Helvetica", 10)
    y_pos -= 25
    for item in recs['avoid']:
        p.drawString(140, y_pos, f"- {item}")
        y_pos -= 15

    p.showPage()
    p.save()
    
    buffer.seek(0)
    return send_file(buffer, as_attachment=True, download_name=f"report_{id}.pdf", mimetype='application/pdf')

if __name__ == '__main__':
    with app.app_context():
        db.create_all()
    app.run(debug=True, port=5001, host='0.0.0.0')
