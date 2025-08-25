# --- 0) Imports
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# --- 1) Load
PATH = "/Users/tanvirakhtershakib/Desktop/Projects/WA_Fn-UseC_-Telco-Customer-Churn.csv"  # <- change if needed
df = pd.read_csv(PATH)

print("Working directory:", os.getcwd())
print(df.head())
print(df.info())

# --- 2) Clean
# TotalCharges sometimes loads as string; coerce to numeric
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
# Strip whitespace in object columns
for c in df.select_dtypes(include='object'):
    df[c] = df[c].astype(str).str.strip()

# Handle missing values (only a few in TotalCharges)
missing_before = df.isna().sum().sort_values(ascending=False).head()
df['TotalCharges'] = df['TotalCharges'].fillna(df['TotalCharges'].median())
missing_after = df.isna().sum().sort_values(ascending=False).head()
print("\nMissing before:\n", missing_before)
print("\nMissing after:\n", missing_after)

# --- 3) Quick metrics
# Churn rate
churn_rate = df['Churn'].value_counts(normalize=True).rename('share') * 100
print("\nChurn distribution (%):\n", churn_rate.round(2))

# Tenure summary by churn
tenure_summary = df.groupby('Churn')['tenure'].agg(['count','mean','median']).round(2)
print("\nTenure by churn:\n", tenure_summary)

# Monthly charges summary by churn
mc_summary = df.groupby('Churn')['MonthlyCharges'].agg(['mean','median']).round(2)
print("\nMonthlyCharges by churn:\n", mc_summary)

# Contract vs churn (most important categorical)
contract_pivot = (
    df.pivot_table(index='Contract', columns='Churn', values='customerID', aggfunc='count', fill_value=0)
)
contract_pivot['ChurnRate_%'] = contract_pivot.apply(lambda r: r.get('Yes',0) / (r.get('Yes',0)+r.get('No',0)) * 100, axis=1)
print("\nContract vs counts and churn rate (%):\n", contract_pivot.sort_values('ChurnRate_%', ascending=False).round(2))

# --- 4) Binning to profile churners
df['tenure_bin'] = pd.cut(df['tenure'], bins=[-1, 6, 12, 24, 48, 72], labels=['0-6','7-12','13-24','25-48','49-72'])
df['charges_bin'] = pd.qcut(df['MonthlyCharges'], q=4, labels=['Low','Med-Low','Med-High','High'])

tenure_churn = (
    df.groupby('tenure_bin')['Churn']
      .value_counts(normalize=True)
      .rename('rate').mul(100)
      .reset_index()
      .query("Churn == 'Yes'")[['tenure_bin','rate']]
      .sort_values('tenure_bin')
)
print("\nChurn rate by tenure bin (%):\n", tenure_churn)

charges_churn = (
    df.groupby('charges_bin')['Churn']
      .value_counts(normalize=True)
      .rename('rate').mul(100)
      .reset_index()
      .query("Churn == 'Yes'")[['charges_bin','rate']]
      .sort_values('charges_bin')
)
print("\nChurn rate by MonthlyCharges quartile (%):\n", charges_churn)

# --- 5) Plots (and save)
os.makedirs("outputs", exist_ok=True)

plt.figure()
sns.countplot(x='Churn', data=df)
plt.title('Churn vs Non-Churn Customers')
plt.tight_layout()
plt.savefig("outputs/01_churn_distribution.png", dpi=150)
plt.show()

plt.figure(figsize=(8,5))
sns.histplot(data=df, x="tenure", hue="Churn", multiple="stack", bins=30)
plt.title("Tenure vs Churn")
plt.tight_layout()
plt.savefig("outputs/02_tenure_vs_churn.png", dpi=150)
plt.show()

plt.figure(figsize=(8,5))
sns.boxplot(x="Churn", y="MonthlyCharges", data=df)
plt.title("Monthly Charges vs Churn")
plt.tight_layout()
plt.savefig("outputs/03_monthlycharges_vs_churn.png", dpi=150)
plt.show()

plt.figure(figsize=(7,5))
sns.barplot(data=tenure_churn, x='tenure_bin', y='rate')
plt.title('Churn Rate by Tenure Bin (%)')
plt.xlabel('Tenure (months)')
plt.ylabel('Churn Rate %')
plt.tight_layout()
plt.savefig("outputs/04_churn_by_tenure_bin.png", dpi=150)
plt.show()

plt.figure(figsize=(7,5))
sns.barplot(data=charges_churn, x='charges_bin', y='rate')
plt.title('Churn Rate by MonthlyCharges Quartile (%)')
plt.xlabel('MonthlyCharges quartile')
plt.ylabel('Churn Rate %')
plt.tight_layout()
plt.savefig("outputs/05_churn_by_charges_quartile.png", dpi=150)
plt.show()

# --- 6) Correlation heatmap (numeric only)
num_cols = ['tenure','MonthlyCharges','TotalCharges']
plt.figure(figsize=(5,4))
sns.heatmap(df[num_cols].corr(), annot=True, fmt=".2f")
plt.title("Numeric Feature Correlations")
plt.tight_layout()
plt.savefig("outputs/06_correlations.png", dpi=150)
plt.show()

# --- 7) Export key tables
churn_rate.round(2).to_csv("outputs/churn_rate.csv")
contract_pivot.round(2).to_csv("outputs/contract_churn_table.csv")
tenure_churn.round(2).to_csv("outputs/tenure_churn_table.csv", index=False)
charges_churn.round(2).to_csv("outputs/charges_churn_table.csv", index=False)

print("\nSaved outputs to ./outputs/")

# add to the bottom of main.py
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, classification_report

features = ['tenure','MonthlyCharges','TotalCharges','Contract','InternetService','PaymentMethod','PaperlessBilling']
X = df[features]
y = (df['Churn'] == 'Yes').astype(int)

num = ['tenure','MonthlyCharges','TotalCharges']
cat = ['Contract','InternetService','PaymentMethod','PaperlessBilling']

pre = ColumnTransformer([
    ('num', 'passthrough', num),
    ('cat', OneHotEncoder(handle_unknown='ignore'), cat)
])

clf = Pipeline([
    ('pre', pre),
    ('lr', LogisticRegression(max_iter=200))
])

Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
clf.fit(Xtr, ytr)
proba = clf.predict_proba(Xte)[:,1]
pred = (proba >= 0.5).astype(int)

print("\nROC-AUC:", round(roc_auc_score(yte, proba), 3))
print("\nReport:\n", classification_report(yte, pred))

