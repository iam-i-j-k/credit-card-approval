# Credit Card Approval Prediction System

A hands-on machine learning project that builds an intelligent web-based application
to predict whether a credit card application will be **approved** or **rejected**,
using Python, Flask, Machine Learning, Data Visualization, and a cloud-deployable
architecture (IBM Watson Machine Learning style pipeline).

Banks receive thousands of applications a day, and manual review is slow and
error-prone. This project automates the decision using a model trained on
applicant financial and demographic data, then serves real-time predictions
through a Flask web application.

---

## Project Structure

```
credit-card-approval/
│
├── data/
│   ├── generate_dataset.py       # Generates the synthetic applicant dataset
│   └── credit_card_approval.csv  # Dataset (10,000+ applicant records)
│
├── notebooks/
│   ├── eda.py                    # Exploratory Data Analysis script
│   └── eda_outputs/              # Count plots, distribution plots, heatmap (PNG)
│
├── models/
│   ├── model.pkl                 # Best trained classifier (auto-selected)
│   ├── scaler.pkl                # Fitted StandardScaler
│   ├── encoders.pkl              # Fitted LabelEncoders per categorical column
│   ├── feature_columns.pkl       # Ordered feature column list
│   └── metrics.json              # Accuracy / Precision / Recall / F1 for all 4 models
│
├── templates/                    # Flask HTML templates (dark premium theme)
│   ├── base.html
│   ├── home.html
│   ├── predict.html
│   ├── result.html
│   ├── history.html
│   └── about.html
│
├── static/css/style.css          # Styling
│
├── train_model.py                # Full preprocessing + training + evaluation pipeline
├── app.py                        # Flask web application
├── requirements.txt
└── README.md
```

---

## 1. Environment Setup

```bash
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

---

## 2. Generate the Dataset

The dataset mirrors the structure of the well-known "Credit Card Approval Prediction"
dataset (application + credit record), with realistic correlations between income,
employment length, education, and approval outcome. It is auto-generated so the
project runs fully offline with no external downloads required.

```bash
cd data
python generate_dataset.py
cd ..
```

This creates `data/credit_card_approval.csv` (~10,000 rows) with fields such as
Gender, Income Type, Annual Income, Employment Duration, Education Level, and
a multi-class `Payment_Status` column that gets converted into the binary
`Approved` target.

---

## 3. Exploratory Data Analysis

```bash
cd notebooks
python eda.py
cd ..
```

Generates count plots, distribution plots, an approval-rate-by-income-type bar
chart, and a correlation heatmap into `notebooks/eda_outputs/`.

---

## 4. Train the Models

```bash
python train_model.py
```

This runs the full pipeline:

1. **Data Preprocessing** — fills missing values, removes duplicates.
2. **Feature Engineering** — encodes categorical variables, scales numeric
   features, and confirms the multi-class payment status has been converted
   into a binary approve/reject label.
3. **Model Training** — trains Logistic Regression, Decision Tree, Random
   Forest, and XGBoost classifiers on an 80/20 train-test split.
4. **Evaluation** — computes Accuracy, Precision, Recall, F1-score, and a
   confusion matrix for each model.
5. **Model Selection** — the model with the highest F1-score is saved as
   `models/model.pkl`, along with the scaler and encoders needed to preprocess
   new applications the same way at prediction time.

---

## 5. Run the Web Application

```bash
python app.py
```

Then open **http://127.0.0.1:5000** in your browser.

### Pages
- **Dashboard (`/`)** — project overview and current model stats.
- **New Application (`/predict`)** — applicant input form with validation.
- **Prediction History (`/history`)** — last 50 predictions made in this session.
- **Model Details (`/about`)** — side-by-side comparison of all 4 trained models.

---

## Deployment (IBM Cloud / IBM Watson Machine Learning)

The architecture is designed to map directly onto an IBM Watson Machine Learning
deployment:

1. Push code to a GitHub repository.
2. Deploy the Flask application to **IBM Cloud**.
3. Register the trained model with **IBM Watson Machine Learning**.
4. Store `model.pkl` and `scaler.pkl`/`encoder.pkl` artifacts in **IBM Cloud
   Object Storage**.
5. The live web application calls the deployed Watson ML service for
   predictions, making the system accessible for real-time, scalable use.

Locally, the same result is achieved by loading `model.pkl` and `scaler.pkl`
directly inside `app.py` — so the project works identically whether run on
your machine or deployed to the cloud.

---

## Tech Stack

- **Data & ML:** NumPy, Pandas, scikit-learn, XGBoost
- **Visualization:** Matplotlib, Seaborn
- **Web Framework:** Flask (Jinja2 templates, vanilla CSS)
- **Model Persistence:** Python `pickle`

---

## Notes

- The dataset is synthetically generated with realistic correlations (income,
  education, employment length, and housing type all influence approval
  likelihood) so the models have genuine signal to learn from. Swap in a real
  dataset by replacing `data/credit_card_approval.csv` with the same column
  names, then re-run `train_model.py`.
- `class_weight="balanced"` / `scale_pos_weight` are used during training since
  real-world approval datasets are imbalanced (most applicants get approved).
