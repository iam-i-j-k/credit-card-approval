"""
train_model.py
---------------
End-to-end pipeline:
  1. Load raw data
  2. Clean (missing values, duplicates)
  3. Feature engineering (multi-class payment status -> binary, encoding, scaling)
  4. Train / test split (80/20)
  5. Train Logistic Regression, Decision Tree, Random Forest, XGBoost
  6. Evaluate (accuracy, precision, recall, F1, confusion matrix)
  7. Select best model by F1-score and save model + scaler + encoders

Run:
    python train_model.py

Outputs (saved to models/):
    model.pkl              -> best trained classifier
    scaler.pkl              -> fitted StandardScaler
    encoders.pkl             -> dict of fitted LabelEncoders per categorical column
    feature_columns.pkl      -> ordered list of feature column names
    metrics.json             -> comparison table of all 4 models
"""

import json
import pickle
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                              confusion_matrix, f1_score, precision_score,
                              recall_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

DATA_PATH = "data/credit_card_approval.csv"
MODEL_DIR = "models"

CATEGORICAL_COLS = [
    "Gender", "Own_Car", "Own_Realty", "Income_Type",
    "Education_Type", "Family_Status", "Housing_Type", "Occupation_Type",
]

NUMERIC_COLS = [
    "Children_Count", "Annual_Income", "Age_Years", "Employment_Years",
    "Flag_Mobil", "Flag_Work_Phone", "Flag_Phone", "Flag_Email", "Family_Members",
]

FEATURE_COLS = CATEGORICAL_COLS + NUMERIC_COLS
TARGET_COL = "Approved"


def load_and_clean(path):
    df = pd.read_csv(path)

    # Drop exact duplicate rows
    before = len(df)
    df = df.drop_duplicates()
    print(f"Dropped {before - len(df)} duplicate rows")

    # Handle missing values: fill categorical with 'Unknown', numeric with median
    for col in CATEGORICAL_COLS:
        df[col] = df[col].fillna("Unknown")
    for col in NUMERIC_COLS:
        df[col] = df[col].fillna(df[col].median())

    return df


def feature_engineer(df):
    """
    Multi-class Payment_Status -> already converted to binary 'Approved'
    during dataset generation (mirrors the real project's step of turning
    multi-class payment/DPD codes into a binary approve/reject label).
    Here we just make sure it's a clean 0/1 int column.
    """
    df[TARGET_COL] = df[TARGET_COL].astype(int)
    return df


def encode_and_scale(df, encoders=None, scaler=None, fit=True):
    df = df.copy()
    if encoders is None:
        encoders = {}

    for col in CATEGORICAL_COLS:
        if fit:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            encoders[col] = le
        else:
            le = encoders[col]
            df[col] = df[col].astype(str).map(
                lambda v: v if v in le.classes_ else le.classes_[0]
            )
            df[col] = le.transform(df[col])

    X = df[FEATURE_COLS].values.astype(float)

    if fit:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
    else:
        X_scaled = scaler.transform(X)

    return X_scaled, encoders, scaler


def evaluate_model(name, model, X_test, y_test):
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    prec = precision_score(y_test, preds, zero_division=0)
    rec = recall_score(y_test, preds, zero_division=0)
    f1 = f1_score(y_test, preds, zero_division=0)
    cm = confusion_matrix(y_test, preds).tolist()

    print(f"\n===== {name} =====")
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall   : {rec:.4f}")
    print(f"F1-score : {f1:.4f}")
    print("Confusion Matrix:")
    print(np.array(cm))
    print(classification_report(y_test, preds, zero_division=0))

    return {
        "model": name,
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "confusion_matrix": cm,
    }


def main():
    print("Loading and cleaning data...")
    df = load_and_clean(DATA_PATH)
    df = feature_engineer(df)

    print("\nEncoding categorical features & scaling numeric features...")
    X, encoders, scaler = encode_and_scale(df, fit=True)
    y = df[TARGET_COL].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"Train size: {X_train.shape[0]}  |  Test size: {X_test.shape[0]}")

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "Decision Tree": DecisionTreeClassifier(max_depth=8, random_state=42, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=10, random_state=42, class_weight="balanced"
        ),
        "XGBoost": XGBClassifier(
            n_estimators=300, max_depth=5, learning_rate=0.08,
            eval_metric="logloss", random_state=42,
            scale_pos_weight=(y_train == 0).sum() / max((y_train == 1).sum(), 1),
        ),
    }

    results = []
    trained_models = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        trained_models[name] = model
        results.append(evaluate_model(name, model, X_test, y_test))

    # Pick the best model by F1-score (good balance for imbalanced approval data)
    best = max(results, key=lambda r: r["f1_score"])
    best_model_name = best["model"]
    best_model = trained_models[best_model_name]

    print(f"\n>>> Best model: {best_model_name} (F1-score: {best['f1_score']}) <<<")

    import os
    os.makedirs(MODEL_DIR, exist_ok=True)

    with open(f"{MODEL_DIR}/model.pkl", "wb") as f:
        pickle.dump(best_model, f)
    with open(f"{MODEL_DIR}/scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
    with open(f"{MODEL_DIR}/encoders.pkl", "wb") as f:
        pickle.dump(encoders, f)
    with open(f"{MODEL_DIR}/feature_columns.pkl", "wb") as f:
        pickle.dump(FEATURE_COLS, f)

    with open(f"{MODEL_DIR}/metrics.json", "w") as f:
        json.dump({"results": results, "best_model": best_model_name}, f, indent=2)

    print(f"\nSaved best model ('{best_model_name}') and preprocessing objects to {MODEL_DIR}/")


if __name__ == "__main__":
    main()
