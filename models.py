from flask_sqlalchemy import SQLAlchemy
from datetime import datetime

db = SQLAlchemy()

class Prediction(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    patient_name = db.Column(db.String(100))
    token_number = db.Column(db.String(20))
    gender = db.Column(db.String(10))
    pregnancies = db.Column(db.Integer)
    glucose = db.Column(db.Float)
    blood_pressure = db.Column(db.Float)
    insulin = db.Column(db.Float)
    bmi = db.Column(db.Float)
    diabetes_pedigree = db.Column(db.Float)
    age = db.Column(db.Integer)
    risk_percentage = db.Column(db.Float)
    risk_level = db.Column(db.String(20))
    recommendations = db.Column(db.Text)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

    def to_dict(self):
        return {
            'id': self.id,
            'patient_name': self.patient_name,
            'token_number': self.token_number,
            'gender': self.gender,
            'pregnancies': self.pregnancies,
            'glucose': self.glucose,
            'blood_pressure': self.blood_pressure,
            'insulin': self.insulin,
            'bmi': self.bmi,
            'diabetes_pedigree': self.diabetes_pedigree,
            'age': self.age,
            'risk_percentage': round(self.risk_percentage, 2),
            'risk_level': self.risk_level,
            'recommendations': self.recommendations,
            'timestamp': self.created_at.strftime("%Y-%m-%d %H:%M:%S")
        }
