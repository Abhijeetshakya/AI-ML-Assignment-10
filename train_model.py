"""
train_model.py
Assignment 10: End-to-End ML Model Deployment using GitHub and Render

Trains a classification model on the Heart Disease dataset and saves it
(along with the scaler) using Joblib for use by the Flask API in app.py.
"""

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# Task 1: Data Understanding and Preprocessing
# ---------------------------------------------------------------------------

# 1. Load the dataset using Pandas
df = pd.read_csv("heart.csv")

# 2. Display the first five records
print("First five records:")
print(df.head())

# 3. Identify numerical features and target variable
FEATURE_COLUMNS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal",
]
TARGET_COLUMN = "target"

print("\nNumerical features:", FEATURE_COLUMNS)
print("Target variable:", TARGET_COLUMN)

# 4. Check for missing values
print("\nMissing values per column:")
print(df.isnull().sum())

# 5. Split the dataset into 80% training and 20% testing
X = df[FEATURE_COLUMNS]
y = df[TARGET_COLUMN]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
print(f"\nTraining set shape: {X_train.shape}")
print(f"Testing set shape:  {X_test.shape}")

# Standardize features (helps the model and keeps the API input pipeline consistent)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ---------------------------------------------------------------------------
# Task 2: Model Development
# ---------------------------------------------------------------------------

# Train a Random Forest classifier
model = RandomForestClassifier(n_estimators=200, max_depth=6, random_state=42)
model.fit(X_train_scaled, y_train)

# Evaluate the model
y_pred = model.predict(X_test_scaled)
accuracy = accuracy_score(y_test, y_pred)

print(f"\nTest Accuracy: {accuracy:.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Save the trained model and the scaler using Joblib
joblib.dump(model, "model.pkl")
joblib.dump(scaler, "scaler.pkl")

# Save feature order + metrics so app.py and the README can reference them
metadata = {
    "feature_columns": FEATURE_COLUMNS,
    "target_column": TARGET_COLUMN,
    "test_accuracy": round(float(accuracy), 4),
    "model_type": "RandomForestClassifier",
}
with open("model_metadata.json", "w") as f:
    json.dump(metadata, f, indent=2)

print("\nSaved model.pkl, scaler.pkl, and model_metadata.json")
