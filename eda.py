import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

if not os.path.exists('eda_reports'):
    os.makedirs('eda_reports')

# Load dataset
url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
column_names = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome']
df = pd.read_csv(url, names=column_names)

print("--- Initial Data Statistics ---")
print(df.describe())

# Handle zeros
cols_with_zeros = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
print("\n--- Counting Zero Values (Missing Data) ---")
for col in cols_with_zeros:
    print(f"{col}: { (df[col] == 0).sum() }")

# Replace 0 with NaN for visualization
df_viz = df.copy()
df_viz[cols_with_zeros] = df_viz[cols_with_zeros].replace(0, np.nan)

# Histograms
print("\nGenerating Histograms...")
plt.figure()
# pandas natively creates a grid of subplots when hist() is called on a DataFrame
df.hist(figsize=(12, 10), bins=20, grid=False, color='mediumseagreen', edgecolor='black')
plt.suptitle('Raw Feature Distributions (Before Cleaning)', fontsize=16)
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig('eda_reports/histograms.png')
plt.close()
print("Saved eda_reports/histograms.png")

# Heatmap
print("\nGenerating Correlation Heatmap...")
plt.figure(figsize=(10, 8))
corr = df_viz.corr()
plt.matshow(corr, fignum=1)
plt.xticks(range(len(corr.columns)), corr.columns, rotation=90)
plt.yticks(range(len(corr.columns)), corr.columns)
plt.colorbar()
for i in range(len(corr.columns)):
    for j in range(len(corr.columns)):
        plt.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", color="w")

plt.tight_layout()
plt.savefig('eda_reports/correlation_heatmap.png')
print("Saved eda_reports/correlation_heatmap.png")
