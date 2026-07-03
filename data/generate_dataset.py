"""
generate_dataset.py
--------------------
Generates a realistic synthetic Credit Card Approval dataset that mirrors the
structure of the well-known "Credit Card Approval Prediction" dataset
(application_record + credit_record style, combined into one file here).

Run:
    python generate_dataset.py

Output:
    credit_card_approval.csv  (saved in the same folder)
"""

import numpy as np
import pandas as pd

np.random.seed(42)

N = 10000  # number of applicants

# ---------------------------------------------------------------
# 1. Demographic / categorical fields
# ---------------------------------------------------------------
gender = np.random.choice(["M", "F"], size=N, p=[0.45, 0.55])
own_car = np.random.choice(["Y", "N"], size=N, p=[0.4, 0.6])
own_realty = np.random.choice(["Y", "N"], size=N, p=[0.6, 0.4])
children_count = np.random.choice([0, 1, 2, 3, 4], size=N, p=[0.55, 0.22, 0.15, 0.06, 0.02])

income_type = np.random.choice(
    ["Working", "Commercial associate", "Pensioner", "State servant", "Student"],
    size=N, p=[0.52, 0.23, 0.15, 0.09, 0.01]
)

education_type = np.random.choice(
    ["Higher education", "Secondary / secondary special", "Incomplete higher",
     "Lower secondary", "Academic degree"],
    size=N, p=[0.30, 0.50, 0.10, 0.06, 0.04]
)

family_status = np.random.choice(
    ["Married", "Single / not married", "Civil marriage", "Separated", "Widow"],
    size=N, p=[0.60, 0.18, 0.10, 0.07, 0.05]
)

housing_type = np.random.choice(
    ["House / apartment", "Rented apartment", "With parents",
     "Municipal apartment", "Office apartment", "Co-op apartment"],
    size=N, p=[0.65, 0.12, 0.10, 0.08, 0.03, 0.02]
)

occupation_type = np.random.choice(
    ["Laborers", "Core staff", "Sales staff", "Managers", "Drivers",
     "High skill tech staff", "Accountants", "Medicine staff",
     "Security staff", "Cooking staff", "Unknown"],
    size=N, p=[0.18, 0.13, 0.12, 0.11, 0.08, 0.07, 0.06, 0.06, 0.05, 0.05, 0.09]
)

# ---------------------------------------------------------------
# 2. Numeric fields (income, age, employment length)
# ---------------------------------------------------------------
# Annual income correlated loosely with income_type / education
base_income = np.random.lognormal(mean=11.2, sigma=0.45, size=N)
income_bump = pd.Series(income_type).map({
    "Working": 1.0, "Commercial associate": 1.25, "Pensioner": 0.65,
    "State servant": 1.05, "Student": 0.4
}).values
edu_bump = pd.Series(education_type).map({
    "Higher education": 1.25, "Academic degree": 1.5,
    "Secondary / secondary special": 0.95, "Incomplete higher": 1.05,
    "Lower secondary": 0.8
}).values
annual_income = np.round(base_income * income_bump * edu_bump, -2)
annual_income = np.clip(annual_income, 50000, 2000000)

age_years = np.random.randint(21, 70, size=N)
days_birth = -1 * (age_years * 365 + np.random.randint(0, 365, size=N))

employment_years = np.where(
    income_type == "Pensioner",
    0,
    np.clip(np.random.exponential(scale=6, size=N), 0, age_years - 18).astype(int)
)
days_employed = np.where(
    income_type == "Pensioner",
    365243,  # sentinel used by the original dataset for "not currently employed"
    -1 * (employment_years * 365 + np.random.randint(0, 365, size=N))
)

family_members = children_count + np.where(
    np.isin(family_status, ["Married", "Civil marriage"]), 2, 1
)

# ---------------------------------------------------------------
# 3. Flags
# ---------------------------------------------------------------
flag_mobil = np.ones(N, dtype=int)
flag_work_phone = np.random.choice([0, 1], size=N, p=[0.77, 0.23])
flag_phone = np.random.choice([0, 1], size=N, p=[0.6, 0.4])
flag_email = np.random.choice([0, 1], size=N, p=[0.85, 0.15])

# ---------------------------------------------------------------
# 4. Multi-class payment status -> the real dataset's STATUS column
#    0 = 1-29 days past due, 1 = 30-59 dpd, 2 = 60-89 dpd, 3 = 90-119 dpd,
#    4 = 120-149 dpd, 5 = written off / bad debt,
#    C = paid off that month, X = no loan for that month
# ---------------------------------------------------------------
# Build a "risk score" that drives payment status, then approval label
risk_score = (
    -0.0000025 * annual_income
    + 0.05 * children_count
    - 0.04 * employment_years
    + np.where(education_type == "Lower secondary", 1.2, 0)
    + np.where(education_type == "Higher education", -0.6, 0)
    + np.where(education_type == "Academic degree", -0.9, 0)
    + np.where(income_type == "Student", 0.8, 0)
    + np.where(family_status == "Separated", 0.3, 0)
    + np.where(housing_type == "Rented apartment", 0.25, 0)
    + np.where(housing_type == "With parents", 0.15, 0)
    + np.random.normal(0, 0.6, size=N)
)

risk_pct = (risk_score - risk_score.min()) / (risk_score.max() - risk_score.min())
# Skew so most applicants land in good-standing buckets (0-1), matching
# real-world credit portfolios where the majority of accounts are healthy.
payment_status_numeric = np.clip(np.round((risk_pct ** 2.2) * 5), 0, 5).astype(int)

status_map = {0: "C", 1: "0", 2: "1", 3: "2", 4: "3", 5: "4"}
payment_status = pd.Series(payment_status_numeric).map(status_map).values

# ---------------------------------------------------------------
# 5. Feature Engineering: multi-class payment status -> binary target
#    Approved (1) if payment status is "good standing" (C, X, or 0 = <30 dpd)
#    Rejected (0) if past-due 30+ days (categories "1","2","3","4","5")
# ---------------------------------------------------------------
def to_binary_target(status):
    if status in ["C", "X", "0"]:
        return 1  # Approved
    return 0  # Rejected

target = pd.Series(payment_status).apply(to_binary_target).values

# ---------------------------------------------------------------
# 6. Assemble DataFrame
# ---------------------------------------------------------------
df = pd.DataFrame({
    "ID": np.arange(100000, 100000 + N),
    "Gender": gender,
    "Own_Car": own_car,
    "Own_Realty": own_realty,
    "Children_Count": children_count,
    "Annual_Income": annual_income,
    "Income_Type": income_type,
    "Education_Type": education_type,
    "Family_Status": family_status,
    "Housing_Type": housing_type,
    "Days_Birth": days_birth,
    "Age_Years": age_years,
    "Days_Employed": days_employed,
    "Employment_Years": employment_years,
    "Flag_Mobil": flag_mobil,
    "Flag_Work_Phone": flag_work_phone,
    "Flag_Phone": flag_phone,
    "Flag_Email": flag_email,
    "Occupation_Type": occupation_type,
    "Family_Members": family_members,
    "Payment_Status": payment_status,
    "Approved": target,
})

# Inject a small amount of realistic missing data & a few duplicate rows,
# so the preprocessing step in the notebook has something real to clean.
missing_idx = np.random.choice(df.index, size=int(N * 0.02), replace=False)
df.loc[missing_idx, "Occupation_Type"] = np.nan

dup_rows = df.sample(15, random_state=1)
df = pd.concat([df, dup_rows], ignore_index=True)

out_path = "credit_card_approval.csv"
df.to_csv(out_path, index=False)
print(f"Saved {len(df)} rows to {out_path}")
print(df["Approved"].value_counts(normalize=True))
