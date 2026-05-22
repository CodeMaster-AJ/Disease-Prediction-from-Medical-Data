import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)
import joblib
import os

# -------------------------------
# 1. Load dataset
# -------------------------------
df = pd.read_csv("dataset/dataset.csv")

print("=" * 60)
print("DIABETES DISEASE PREDICTION - MODEL TRAINING")
print("=" * 60)

# -------------------------------
# 2. Basic dataset information
# -------------------------------
print("\n[INFO] Dataset Shape:", df.shape)
print("\n[INFO] Column Names:", list(df.columns))
print("\n[INFO] Missing Values:")
print(df.isnull().sum())

print("\n[INFO] First 5 rows:")
print(df.head())

# -------------------------------
# 3. Separate features and target
# -------------------------------
X = df.drop("Outcome", axis=1)
y = df["Outcome"]

print("\n[INFO] Features (X) shape:", X.shape)
print("[INFO] Target (y) shape:", y.shape)
print("[INFO] Class distribution:\n", y.value_counts())

# -------------------------------
# 4. Train-test split
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"\n[INFO] Training samples: {X_train.shape[0]}")
print(f"[INFO] Testing samples:  {X_test.shape[0]}")

# -------------------------------
# 5. Train RandomForestClassifier
# -------------------------------
print("\n[INFO] Training RandomForestClassifier...")
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)
print("[INFO] Training complete!")

# -------------------------------
# 6. Predict on test set
# -------------------------------
y_pred = model.predict(X_test)

# -------------------------------
# 7. Evaluation metrics
# -------------------------------
print("\n" + "=" * 60)
print("MODEL EVALUATION RESULTS")
print("=" * 60)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

print(f"\n  Accuracy:             {accuracy:.4f} ({accuracy*100:.2f}%)")
print(f"  Precision:            {precision:.4f} ({precision*100:.2f}%)")
print(f"  Recall:               {recall:.4f} ({recall*100:.2f}%)")
print(f"  F1-Score:             {f1:.4f} ({f1*100:.2f}%)")

print("\n  Confusion Matrix:")
print(f"                  Predicted")
print(f"                  Neg   Pos")
print(f"  Actual Neg      {cm[0,0]:3d}   {cm[0,1]:3d}")
print(f"  Actual Pos      {cm[1,0]:3d}   {cm[1,1]:3d}")

print("\n  Classification Report:")
print(classification_report(y_test, y_pred, target_names=["No Diabetes", "Diabetes"]))

# -------------------------------
# 8. Create models directory
# -------------------------------
os.makedirs("models", exist_ok=True)

# -------------------------------
# 9. Save model
# -------------------------------
model_path = "models/diabetes_model.pkl"
joblib.dump(model, model_path)
print(f"\n[INFO] Model saved to: {model_path}")
print("=" * 60)
