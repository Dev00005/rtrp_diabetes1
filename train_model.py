import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_curve, auc
import joblib
import os

# Create models directory
if not os.path.exists('models'):
    os.makedirs('models')

# Load dataset
url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
column_names = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome']
df = pd.read_csv(url, names=column_names)

# Data Preprocessing: Handle missing values disguised as 0
cols_with_zeros = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
df[cols_with_zeros] = df[cols_with_zeros].replace(0, np.nan)
df.fillna(df.median(), inplace=True)

features = ['Pregnancies', 'Glucose', 'BloodPressure', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']
X = df[features]
y = df['Outcome']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Feature Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Convert back to DataFrame to keep feature names for SHAP
X_train_scaled_df = pd.DataFrame(X_train_scaled, columns=features)
X_test_scaled_df = pd.DataFrame(X_test_scaled, columns=features)

# Train models
print("--- Training Logistic Regression ---")
lr_model = LogisticRegression(max_iter=1000, solver='liblinear')
lr_model.fit(X_train_scaled_df, y_train)

print("\n--- Training Linear Discriminant Analysis (LDA) ---")
lda_model = LinearDiscriminantAnalysis()
lda_model.fit(X_train_scaled_df, y_train)

# Evaluation Function
def evaluate_model(model, name, X_test_eval, y_test_eval):
    y_pred = model.predict(X_test_eval)
    
    print(f"\n[{name}] Evaluation:")
    print(f"Accuracy:  {accuracy_score(y_test_eval, y_pred):.4f}")
    print(f"Precision: {precision_score(y_test_eval, y_pred):.4f}")
    print(f"Recall:    {recall_score(y_test_eval, y_pred):.4f}")
    print(f"F1-Score:  {f1_score(y_test_eval, y_pred):.4f}")
    print(f"Confusion Matrix:\n{confusion_matrix(y_test_eval, y_pred)}")

evaluate_model(lr_model, "Logistic Regression", X_test_scaled_df, y_test)
evaluate_model(lda_model, "LDA", X_test_scaled_df, y_test)

# Save best model (Logistic Regression used as primary for app)
joblib.dump(lr_model, 'models/diabetes_model.pkl')
joblib.dump(scaler, 'models/scaler.pkl')

# Save scaled training data for SHAP (important for background data)
joblib.dump(X_train_scaled_df, 'models/train_data.pkl')

print("\nAdvanced model, scaler, and training data saved.")
