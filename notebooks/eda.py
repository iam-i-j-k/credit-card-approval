"""
eda.py
------
Exploratory Data Analysis for the Credit Card Approval dataset.
Generates count plots and distribution plots and saves them as PNGs
inside notebooks/eda_outputs/.

Run:
    python eda.py
"""

import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")

DATA_PATH = "../data/credit_card_approval.csv"
OUT_DIR = "eda_outputs"
os.makedirs(OUT_DIR, exist_ok=True)

df = pd.read_csv(DATA_PATH)

print("Shape:", df.shape)
print("\nNulls per column:\n", df.isnull().sum())
print("\nApproval rate:\n", df["Approved"].value_counts(normalize=True))

# ---------------------------------------------------------------
# Count plots for categorical features
# ---------------------------------------------------------------
count_cols = ["Gender", "Own_Car", "Own_Realty", "Income_Type",
              "Education_Type", "Family_Status", "Housing_Type", "Approved"]

for col in count_cols:
    plt.figure(figsize=(7, 4))
    order = df[col].value_counts().index
    sns.countplot(data=df, x=col, order=order, hue=col, palette="viridis", legend=False)
    plt.title(f"Count Plot: {col}")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/count_{col}.png", dpi=110)
    plt.close()

# Approval rate by income type
plt.figure(figsize=(7, 4))
sns.barplot(data=df, x="Income_Type", y="Approved", hue="Income_Type",
            palette="crest", legend=False)
plt.title("Approval Rate by Income Type")
plt.ylabel("Approval Rate")
plt.xticks(rotation=30, ha="right")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/approval_rate_by_income_type.png", dpi=110)
plt.close()

# ---------------------------------------------------------------
# Distribution plots for numeric features
# ---------------------------------------------------------------
dist_cols = ["Annual_Income", "Age_Years", "Employment_Years", "Family_Members"]

for col in dist_cols:
    plt.figure(figsize=(7, 4))
    sns.histplot(df[col], kde=True, bins=40, color="#4C72B0")
    plt.title(f"Distribution Plot: {col}")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/dist_{col}.png", dpi=110)
    plt.close()

# Income distribution split by approval
plt.figure(figsize=(7, 4))
sns.kdeplot(data=df, x="Annual_Income", hue="Approved", fill=True, common_norm=False)
plt.xlim(0, 600000)
plt.title("Annual Income Distribution by Approval Outcome")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/income_by_approval.png", dpi=110)
plt.close()

# Correlation heatmap (numeric features only)
numeric_df = df.select_dtypes(include="number").drop(columns=["ID"])
plt.figure(figsize=(9, 7))
sns.heatmap(numeric_df.corr(), annot=True, fmt=".2f", cmap="coolwarm")
plt.title("Correlation Heatmap - Numeric Features")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/correlation_heatmap.png", dpi=110)
plt.close()

print(f"\nAll plots saved to {OUT_DIR}/")
