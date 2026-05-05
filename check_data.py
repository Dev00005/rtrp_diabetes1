import joblib
import pandas as pd

data = joblib.load(open("models/train_data.pkl", "rb"))

print("Type:", type(data))
print("\nFirst 5 rows:")
print(data.head())

print("\nColumns:")
print(data.columns)