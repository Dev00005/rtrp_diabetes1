import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_curve, auc
import matplotlib.pyplot as plt
import seaborn as sns
import json
import os

def create_and_evaluate_models():
    # Load dataset
    url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
    column_names = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome']
    df = pd.read_csv(url, names=column_names)

    # Data Preprocessing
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
    X_train_scaled_df = pd.DataFrame(X_train_scaled, columns=features)
    X_test_scaled_df = pd.DataFrame(X_test_scaled, columns=features)

    # Train models
    lr_model = LogisticRegression(max_iter=1000, solver='liblinear')
    lr_model.fit(X_train_scaled_df, y_train)

    lda_model = LinearDiscriminantAnalysis()
    lda_model.fit(X_train_scaled_df, y_train)

    # Predictions
    lr_pred = lr_model.predict(X_test_scaled_df)
    lr_prob = lr_model.predict_proba(X_test_scaled_df)[:, 1]
    
    lda_pred = lda_model.predict(X_test_scaled_df)
    lda_prob = lda_model.predict_proba(X_test_scaled_df)[:, 1]

    # Metrics
    def print_metrics(name, y_true, y_pred):
        print(f"\n--- {name} Metrics ---")
        print(f"Accuracy:  {accuracy_score(y_true, y_pred):.4f}")
        print(f"Precision: {precision_score(y_true, y_pred):.4f}")
        print(f"Recall:    {recall_score(y_true, y_pred):.4f}")
        print(f"F1-Score:  {f1_score(y_true, y_pred):.4f}")
        print(f"Confusion Matrix:\n{confusion_matrix(y_true, y_pred)}")

    print_metrics("Logistic Regression", y_test, lr_pred)
    print_metrics("Linear Discriminant Analysis (LDA)", y_test, lda_pred)

    # Visualization
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # ROC Curves
    lr_fpr, lr_tpr, _ = roc_curve(y_test, lr_prob)
    lr_auc = auc(lr_fpr, lr_tpr)
    
    lda_fpr, lda_tpr, _ = roc_curve(y_test, lda_prob)
    lda_auc = auc(lda_fpr, lda_tpr)

    axes[0].plot(lr_fpr, lr_tpr, color='blue', lw=2, label=f'LR (AUC = {lr_auc:.2f})')
    axes[0].plot(lda_fpr, lda_tpr, color='green', lw=2, label=f'LDA (AUC = {lda_auc:.2f})')
    axes[0].plot([0, 1], [0, 1], color='gray', lw=1, linestyle='--')
    axes[0].set_xlim([0.0, 1.0])
    axes[0].set_ylim([0.0, 1.05])
    axes[0].set_xlabel('False Positive Rate')
    axes[0].set_ylabel('True Positive Rate')
    axes[0].set_title('ROC Curves')
    axes[0].legend(loc="lower right")

    # Confusion Matrix LR
    sns.heatmap(confusion_matrix(y_test, lr_pred), annot=True, fmt='d', cmap='Blues', ax=axes[1])
    axes[1].set_title('Logistic Regression Confusion Matrix')
    axes[1].set_ylabel('Actual')
    axes[1].set_xlabel('Predicted')

    # Confusion Matrix LDA
    sns.heatmap(confusion_matrix(y_test, lda_pred), annot=True, fmt='d', cmap='Greens', ax=axes[2])
    axes[2].set_title('LDA Confusion Matrix')
    axes[2].set_ylabel('Actual')
    axes[2].set_xlabel('Predicted')

    plt.tight_layout()
    plt.savefig('model_comparison.png')
    print("\nVisualizations saved to model_comparison.png")

def create_notebook():
    notebook_content = {
     "cells": [
      {
       "cell_type": "markdown",
       "metadata": {},
       "source": ["# Model Comparison: Logistic Regression vs LDA"]
      },
      {
       "cell_type": "code",
       "execution_count": None,
       "metadata": {},
       "outputs": [],
       "source": [
        "import pandas as pd\n",
        "import numpy as np\n",
        "from sklearn.model_selection import train_test_split\n",
        "from sklearn.linear_model import LogisticRegression\n",
        "from sklearn.discriminant_analysis import LinearDiscriminantAnalysis\n",
        "from sklearn.preprocessing import StandardScaler\n",
        "from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_curve, auc\n",
        "import matplotlib.pyplot as plt\n",
        "import seaborn as sns\n"
       ]
      },
      {
       "cell_type": "code",
       "execution_count": None,
       "metadata": {},
       "outputs": [],
       "source": [
        "# Load dataset\n",
        "url = \"https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv\"\n",
        "column_names = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome']\n",
        "df = pd.read_csv(url, names=column_names)\n",
        "\n",
        "# Data Preprocessing\n",
        "cols_with_zeros = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']\n",
        "df[cols_with_zeros] = df[cols_with_zeros].replace(0, np.nan)\n",
        "df.fillna(df.median(), inplace=True)\n",
        "\n",
        "features = ['Pregnancies', 'Glucose', 'BloodPressure', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']\n",
        "X = df[features]\n",
        "y = df['Outcome']\n",
        "\n",
        "# Split data\n",
        "X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)\n",
        "\n",
        "# Feature Scaling\n",
        "scaler = StandardScaler()\n",
        "X_train_scaled = scaler.fit_transform(X_train)\n",
        "X_test_scaled = scaler.transform(X_test)\n",
        "X_train_scaled_df = pd.DataFrame(X_train_scaled, columns=features)\n",
        "X_test_scaled_df = pd.DataFrame(X_test_scaled, columns=features)"
       ]
      },
      {
       "cell_type": "code",
       "execution_count": None,
       "metadata": {},
       "outputs": [],
       "source": [
        "# Train models\n",
        "lr_model = LogisticRegression(max_iter=1000, solver='liblinear')\n",
        "lr_model.fit(X_train_scaled_df, y_train)\n",
        "\n",
        "lda_model = LinearDiscriminantAnalysis()\n",
        "lda_model.fit(X_train_scaled_df, y_train)"
       ]
      },
      {
       "cell_type": "code",
       "execution_count": None,
       "metadata": {},
       "outputs": [],
       "source": [
        "# Predictions\n",
        "lr_pred = lr_model.predict(X_test_scaled_df)\n",
        "lr_prob = lr_model.predict_proba(X_test_scaled_df)[:, 1]\n",
        "\n",
        "lda_pred = lda_model.predict(X_test_scaled_df)\n",
        "lda_prob = lda_model.predict_proba(X_test_scaled_df)[:, 1]\n",
        "\n",
        "# Metrics\n",
        "def print_metrics(name, y_true, y_pred):\n",
        "    print(f\"\\n--- {name} Metrics ---\")\n",
        "    print(f\"Accuracy:  {accuracy_score(y_true, y_pred):.4f}\")\n",
        "    print(f\"Precision: {precision_score(y_true, y_pred):.4f}\")\n",
        "    print(f\"Recall:    {recall_score(y_true, y_pred):.4f}\")\n",
        "    print(f\"F1-Score:  {f1_score(y_true, y_pred):.4f}\")\n",
        "    print(f\"Confusion Matrix:\\n{confusion_matrix(y_true, y_pred)}\")\n",
        "\n",
        "print_metrics(\"Logistic Regression\", y_test, lr_pred)\n",
        "print_metrics(\"Linear Discriminant Analysis (LDA)\", y_test, lda_pred)"
       ]
      },
      {
       "cell_type": "code",
       "execution_count": None,
       "metadata": {},
       "outputs": [],
       "source": [
        "# Visualization\n",
        "fig, axes = plt.subplots(1, 3, figsize=(18, 5))\n",
        "\n",
        "# ROC Curves\n",
        "lr_fpr, lr_tpr, _ = roc_curve(y_test, lr_prob)\n",
        "lr_auc = auc(lr_fpr, lr_tpr)\n",
        "\n",
        "lda_fpr, lda_tpr, _ = roc_curve(y_test, lda_prob)\n",
        "lda_auc = auc(lda_fpr, lda_tpr)\n",
        "\n",
        "axes[0].plot(lr_fpr, lr_tpr, color='blue', lw=2, label=f'LR (AUC = {lr_auc:.2f})')\n",
        "axes[0].plot(lda_fpr, lda_tpr, color='green', lw=2, label=f'LDA (AUC = {lda_auc:.2f})')\n",
        "axes[0].plot([0, 1], [0, 1], color='gray', lw=1, linestyle='--')\n",
        "axes[0].set_xlim([0.0, 1.0])\n",
        "axes[0].set_ylim([0.0, 1.05])\n",
        "axes[0].set_xlabel('False Positive Rate')\n",
        "axes[0].set_ylabel('True Positive Rate')\n",
        "axes[0].set_title('ROC Curves')\n",
        "axes[0].legend(loc=\"lower right\")\n",
        "\n",
        "# Confusion Matrix LR\n",
        "sns.heatmap(confusion_matrix(y_test, lr_pred), annot=True, fmt='d', cmap='Blues', ax=axes[1])\n",
        "axes[1].set_title('Logistic Regression Confusion Matrix')\n",
        "axes[1].set_ylabel('Actual')\n",
        "axes[1].set_xlabel('Predicted')\n",
        "\n",
        "# Confusion Matrix LDA\n",
        "sns.heatmap(confusion_matrix(y_test, lda_pred), annot=True, fmt='d', cmap='Greens', ax=axes[2])\n",
        "axes[2].set_title('LDA Confusion Matrix')\n",
        "axes[2].set_ylabel('Actual')\n",
        "axes[2].set_xlabel('Predicted')\n",
        "\n",
        "plt.tight_layout()\n",
        "plt.show()"
       ]
      }
     ],
     "metadata": {
      "kernelspec": {
       "display_name": "Python 3",
       "language": "python",
       "name": "python3"
      },
      "language_info": {
       "codemirror_mode": {
        "name": "ipython",
        "version": 3
       },
       "file_extension": ".py",
       "mimetype": "text/x-python",
       "name": "python",
       "nbconvert_exporter": "python",
       "pygments_lexer": "ipython3",
       "version": "3.8.0"
      }
     },
     "nbformat": 4,
     "nbformat_minor": 4
    }

    with open('model_comparison.ipynb', 'w') as f:
        json.dump(notebook_content, f, indent=1)
    print("Notebook 'model_comparison.ipynb' created successfully.")

if __name__ == "__main__":
    create_notebook()
    try:
        import seaborn as sns
    except ImportError:
        print("Seaborn not installed, installing...")
        os.system("pip install seaborn")
    create_and_evaluate_models()
