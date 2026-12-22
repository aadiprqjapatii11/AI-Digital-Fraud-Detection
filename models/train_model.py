import pandas as pd
import numpy as np
import joblib
# Load cleaned dataset
df = pd.read_csv("data/processed/creditcard_cleaned.csv")

print("Dataset Loaded Successfully!")
print("Dataset Shape:", df.shape)

# Separate features and target
X = df.drop("Class", axis=1)
print("\nAll Features Names:")
y = df["Class"]

print("Features Shape:", X.shape)
print("Target Shape:", y.shape)

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
# Split dataset into training and testing

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nData Split Completed!")
print("Training Features:", X_train.shape)
print("Testing Features:", X_test.shape)

print("\nTraining Fraud Distribution:")
print(y_train.value_counts())

print("\nTesting Fraud Distribution:")
print(y_test.value_counts())

# Scale the features
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("\nFeature Scaling Completed!")

# Train Logistic Regression Model

print("\nTraining Logistic Regression Model...")

lr_model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced"
)

lr_model.fit(X_train_scaled, y_train)

lr_predictions = lr_model.predict(X_test_scaled)

print("Logistic Regression Training Completed!")

# Train Random Forest Model

print("\nTraining Random Forest Model...")

rf_model = RandomForestClassifier(
    n_estimators=100,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

rf_model.fit(X_train_scaled, y_train)

rf_predictions = rf_model.predict(X_test_scaled)

print("Random Forest Training Completed!")

# Model Evaluation

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

print("\n========== MODEL EVALUATION ==========")

# Logistic Regression
print("\nLogistic Regression Results:")

print("Accuracy:", accuracy_score(y_test, lr_predictions))
print("Precision:", precision_score(y_test, lr_predictions))
print("Recall:", recall_score(y_test, lr_predictions))
print("F1 Score:", f1_score(y_test, lr_predictions))

# Random Forest
print("\nRandom Forest Results:")

print("Accuracy:", accuracy_score(y_test, rf_predictions))
print("Precision:", precision_score(y_test, rf_predictions))
print("Recall:", recall_score(y_test, rf_predictions))
print("F1 Score:", f1_score(y_test, rf_predictions))

# Confusion Matrix

print("\nLogistic Regression Confusion Matrix:")
print(confusion_matrix(y_test, lr_predictions))

print("\nRandom Forest Confusion Matrix:")
print(confusion_matrix(y_test, rf_predictions))
# Save Trained Models

joblib.dump(lr_model, "models/logistic_regression.pkl")

joblib.dump(rf_model, "models/random_forest.pkl")

joblib.dump(scaler, "models/scaler.pkl")

print("\nAll Models Saved Successfully!")