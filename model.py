import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import joblib
import os
import urllib.request

# Define constants
DATASET_URL = "https://raw.githubusercontent.com/dphi-official/Datasets/master/Loan_Data/loan_train.csv"
DATASET_PATH = "loan_sanction_train.csv"
MODEL_PATH_LR = "logistic_model.pkl"
MODEL_PATH_RF = "random_forest_model.pkl"
ENCODERS_PATH = "encoders.pkl"

def download_dataset():
    """Downloads the dataset if not present locally."""
    if not os.path.exists(DATASET_PATH):
        print(f"Downloading dataset from {DATASET_URL}...")
        try:
            urllib.request.urlretrieve(DATASET_URL, DATASET_PATH)
            print("Download successful!")
        except Exception as e:
            print(f"Failed to download automatically. Error: {e}")
            print("\nPlease upload the dataset manually as 'loan_sanction_train.csv' in this folder.")
            return False
    else:
        print("Dataset already exists locally.")
    return True

def preprocess_and_train():
    """Handles EDA, missing values, encoding, and model training."""
    # 1. Load Dataset
    try:
        df = pd.read_csv(DATASET_PATH)
    except FileNotFoundError:
        print(f"Error: Could not find {DATASET_PATH}. Please make sure it's in the correct directory.")
        return

    print("\n--- Basic Data Info ---")
    print(df.info())
    
    # Drop irrelevant columns
    if "Loan_ID" in df.columns:
        df.drop("Loan_ID", axis=1, inplace=True)
    if "Unnamed: 0" in df.columns:
        df.drop("Unnamed: 0", axis=1, inplace=True)
        
    print("\n--- Missing Values Before Handling ---")
    print(df.isnull().sum())

    # 2. Handle missing values
    # For numerical columns, fill with median
    num_cols = df.select_dtypes(include=['int64', 'float64']).columns
    for col in num_cols:
        df[col] = df[col].fillna(df[col].median())
        
    # For categorical columns, fill with mode
    cat_cols = df.select_dtypes(include=['object']).columns
    for col in cat_cols:
        df[col] = df[col].fillna(df[col].mode()[0])

    print("\n--- Missing Values After Handling ---")
    print(df.isnull().sum())

    # 3. Label Encoding
    # We will use LabelEncoder on all categorical columns and save the encoders for frontend use
    encoders = {}
    for col in cat_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        encoders[col] = le

    # Save the encoding mapping for the predictor
    joblib.dump(encoders, ENCODERS_PATH)

    # 4. Train-Test Split
    X = df.drop("Loan_Status", axis=1)
    y = df["Loan_Status"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 5. Model Training (A) Logistic Regression
    lr_model = LogisticRegression(max_iter=1000)
    lr_model.fit(X_train, y_train)
    y_pred_lr = lr_model.predict(X_test)
    
    acc_lr = accuracy_score(y_test, y_pred_lr)
    print("\n--- Logistic Regression Results ---")
    print(f"Accuracy: {acc_lr:.4f}")
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_lr))
    print("Classification Report:\n", classification_report(y_test, y_pred_lr))

    # 5. Model Training (B) Random Forest
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_model.fit(X_train, y_train)
    y_pred_rf = rf_model.predict(X_test)
    
    acc_rf = accuracy_score(y_test, y_pred_rf)
    print("\n--- Random Forest Results ---")
    print(f"Accuracy: {acc_rf:.4f}")
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_rf))
    print("Classification Report:\n", classification_report(y_test, y_pred_rf))

    # Comparison
    print("\n--- Model Comparison ---")
    if acc_rf > acc_lr:
        print(f"Random Forest gives better accuracy ({acc_rf:.4f} vs {acc_lr:.4f})")
    else:
        print(f"Logistic Regression gives better accuracy ({acc_lr:.4f} vs {acc_rf:.4f})")

    # 6. Save Models
    joblib.dump(lr_model, MODEL_PATH_LR)
    joblib.dump(rf_model, MODEL_PATH_RF)
    print("\nModels and encoders saved successfully.")

    # 7. Correlation Heatmap creation (Optional, shown in EDA but will embed in Streamlit)
    plt.figure(figsize=(10,8))
    sns.heatmap(df.corr(), annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Correlation Heatmap")
    plt.savefig("correlation_heatmap.png")
    print("Heatmap saved as correlation_heatmap.png")

if __name__ == "__main__":
    if download_dataset():
        preprocess_and_train()
