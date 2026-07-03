"""
app.py
------
Flask web application for the Credit Card Approval Prediction system.

Routes:
    /                -> Home page (dashboard / project intro)
    /predict  (GET)  -> Applicant input form
    /predict  (POST) -> Form validation, preprocessing, run model, show result
    /history         -> Past predictions (session-based)

Run:
    python app.py
Then open http://127.0.0.1:5000
"""

import json
import os
import pickle
from datetime import datetime

from flask import Flask, render_template, request, session, redirect, url_for

app = Flask(__name__)
app.secret_key = "credit-card-approval-secret-key"  # change in production

MODEL_DIR = "models"
HISTORY_FILE = "prediction_history.json"

# ---------------------------------------------------------------
# Load ML model + preprocessing objects once at startup
# ---------------------------------------------------------------
def load_model():
    with open(f"{MODEL_DIR}/model.pkl", "rb") as f:
        model = pickle.load(f)
    with open(f"{MODEL_DIR}/scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    with open(f"{MODEL_DIR}/encoders.pkl", "rb") as f:
        encoders = pickle.load(f)
    with open(f"{MODEL_DIR}/feature_columns.pkl", "rb") as f:
        feature_cols = pickle.load(f)
    metrics = {}
    if os.path.exists(f"{MODEL_DIR}/metrics.json"):
        with open(f"{MODEL_DIR}/metrics.json") as f:
            metrics = json.load(f)
    return model, scaler, encoders, feature_cols, metrics


MODEL, SCALER, ENCODERS, FEATURE_COLS, METRICS = load_model()

CATEGORICAL_COLS = [
    "Gender", "Own_Car", "Own_Realty", "Income_Type",
    "Education_Type", "Family_Status", "Housing_Type", "Occupation_Type",
]
NUMERIC_COLS = [
    "Children_Count", "Annual_Income", "Age_Years", "Employment_Years",
    "Flag_Mobil", "Flag_Work_Phone", "Flag_Phone", "Flag_Email", "Family_Members",
]

FORM_OPTIONS = {
    "Gender": ["M", "F"],
    "Own_Car": ["Y", "N"],
    "Own_Realty": ["Y", "N"],
    "Income_Type": ["Working", "Commercial associate", "Pensioner", "State servant", "Student"],
    "Education_Type": ["Higher education", "Secondary / secondary special",
                        "Incomplete higher", "Lower secondary", "Academic degree"],
    "Family_Status": ["Married", "Single / not married", "Civil marriage", "Separated", "Widow"],
    "Housing_Type": ["House / apartment", "Rented apartment", "With parents",
                      "Municipal apartment", "Office apartment", "Co-op apartment"],
    "Occupation_Type": ["Laborers", "Core staff", "Sales staff", "Managers", "Drivers",
                         "High skill tech staff", "Accountants", "Medicine staff",
                         "Security staff", "Cooking staff", "Unknown"],
}


# ---------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------
def load_history():
    if os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE) as f:
            return json.load(f)
    return []


def save_history(entry):
    history = load_history()
    history.insert(0, entry)
    history = history[:50]  # keep last 50 predictions
    with open(HISTORY_FILE, "w") as f:
        json.dump(history, f, indent=2)


def validate_form(form):
    """Route Handling -> Form Validation stage."""
    errors = []
    try:
        income = float(form.get("Annual_Income", ""))
        if income <= 0:
            errors.append("Annual income must be greater than 0.")
    except (TypeError, ValueError):
        errors.append("Annual income must be a valid number.")

    try:
        age = int(form.get("Age_Years", ""))
        if not (18 <= age <= 100):
            errors.append("Age must be between 18 and 100.")
    except (TypeError, ValueError):
        errors.append("Age must be a valid whole number.")

    try:
        emp_years = int(form.get("Employment_Years", "0"))
        if emp_years < 0:
            errors.append("Employment years cannot be negative.")
    except (TypeError, ValueError):
        errors.append("Employment years must be a valid whole number.")

    try:
        children = int(form.get("Children_Count", "0"))
        if children < 0:
            errors.append("Children count cannot be negative.")
    except (TypeError, ValueError):
        errors.append("Children count must be a valid whole number.")

    for col in CATEGORICAL_COLS:
        if form.get(col) not in FORM_OPTIONS[col]:
            errors.append(f"Please select a valid option for {col.replace('_', ' ')}.")

    return errors


def build_feature_vector(form):
    """Data Pre-processing -> Scaling & Encoding stage."""
    row = {}
    for col in CATEGORICAL_COLS:
        val = form.get(col)
        le = ENCODERS[col]
        if val not in le.classes_:
            val = le.classes_[0]
        row[col] = le.transform([val])[0]

    row["Children_Count"] = int(form.get("Children_Count", 0))
    row["Annual_Income"] = float(form.get("Annual_Income", 0))
    row["Age_Years"] = int(form.get("Age_Years", 0))
    row["Employment_Years"] = int(form.get("Employment_Years", 0))
    row["Flag_Mobil"] = 1
    row["Flag_Work_Phone"] = 1 if form.get("Flag_Work_Phone") == "on" else 0
    row["Flag_Phone"] = 1 if form.get("Flag_Phone") == "on" else 0
    row["Flag_Email"] = 1 if form.get("Flag_Email") == "on" else 0
    row["Family_Members"] = int(form.get("Children_Count", 0)) + (
        2 if form.get("Family_Status") in ["Married", "Civil marriage"] else 1
    )

    ordered = [row[c] for c in FEATURE_COLS]
    X = [ordered]
    X_scaled = SCALER.transform(X)
    return X_scaled, row


# ---------------------------------------------------------------
# Routes
# ---------------------------------------------------------------
@app.route("/")
def home():
    best_model = METRICS.get("best_model", "Random Forest")
    best_result = next(
        (r for r in METRICS.get("results", []) if r["model"] == best_model), None
    )
    return render_template("home.html", best_model=best_model, best_result=best_result)


@app.route("/predict", methods=["GET", "POST"])
def predict():
    if request.method == "GET":
        return render_template("predict.html", options=FORM_OPTIONS, form_data={}, errors=[])

    # POST -> Form Validation
    errors = validate_form(request.form)
    if errors:
        return render_template(
            "predict.html", options=FORM_OPTIONS, form_data=request.form, errors=errors
        )

    # Load ML Model (already loaded) -> Generate Prediction
    X_scaled, raw_row = build_feature_vector(request.form)
    pred = MODEL.predict(X_scaled)[0]
    proba = MODEL.predict_proba(X_scaled)[0]
    confidence = round(float(max(proba)) * 100, 2)
    result = "Approved" if pred == 1 else "Rejected"

    entry = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "result": result,
        "confidence": confidence,
        "Gender": request.form.get("Gender"),
        "Income_Type": request.form.get("Income_Type"),
        "Annual_Income": request.form.get("Annual_Income"),
        "Age_Years": request.form.get("Age_Years"),
        "Employment_Years": request.form.get("Employment_Years"),
        "Education_Type": request.form.get("Education_Type"),
    }
    save_history(entry)

    return render_template("result.html", result=result, confidence=confidence, entry=entry)


@app.route("/history")
def history():
    records = load_history()
    return render_template("history.html", records=records)


@app.route("/clear-history", methods=["POST"])
def clear_history():
    if os.path.exists(HISTORY_FILE):
        os.remove(HISTORY_FILE)
    return redirect(url_for("history"))


@app.route("/about")
def about():
    return render_template("about.html", metrics=METRICS)


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
