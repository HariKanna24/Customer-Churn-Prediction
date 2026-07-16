"""
Customer Churn Prediction - Step 1: Data Cleaning & Exploratory Data Analysis
Intern: Haresh S | Intern ID: CITS7117 | CodTech IT Solutions
Project: Customer Churn Prediction
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (8, 5)
plt.rcParams['font.size'] = 10

# ---------------------------------------------------------
# 1. LOAD DATA
# ---------------------------------------------------------
df = pd.read_csv("../data/Telco-Customer-Churn.csv")
print("Shape:", df.shape)
print(df.dtypes)

# ---------------------------------------------------------
# 2. DATA CLEANING
# ---------------------------------------------------------
# TotalCharges has some blank strings for customers with tenure=0; convert to numeric
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
print("\nMissing values after conversion:\n", df.isnull().sum()[df.isnull().sum() > 0])

# These are new customers (tenure = 0), fill TotalCharges with 0
df['TotalCharges'] = df['TotalCharges'].fillna(0)

# Drop customerID (not a predictive feature)
df_clean = df.drop(columns=['customerID'])

# Standardize "No internet service" / "No phone service" -> "No" for simplicity in a few cols
replace_cols = ['OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 'TechSupport',
                 'StreamingTV', 'StreamingMovies', 'MultipleLines']
for col in replace_cols:
    df_clean[col] = df_clean[col].replace({'No internet service': 'No', 'No phone service': 'No'})

# Convert SeniorCitizen from 0/1 to No/Yes for consistency
df_clean['SeniorCitizen'] = df_clean['SeniorCitizen'].map({0: 'No', 1: 'Yes'})

# Save cleaned dataset
df_clean.to_csv("../data/cleaned_telco_churn.csv", index=False)
print("\nCleaned data saved. Shape:", df_clean.shape)
print("Churn distribution:\n", df_clean['Churn'].value_counts(normalize=True) * 100)

# ---------------------------------------------------------
# 3. EXPLORATORY DATA ANALYSIS
# ---------------------------------------------------------

# Chart 1: Overall churn distribution
fig, ax = plt.subplots()
churn_counts = df_clean['Churn'].value_counts()
colors = ['#2E86AB', '#E63946']
ax.pie(churn_counts, labels=churn_counts.index, autopct='%1.1f%%', colors=colors, startangle=90,
       wedgeprops={'edgecolor': 'white', 'linewidth': 2})
ax.set_title('Overall Customer Churn Distribution', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig("../outputs/charts/01_churn_distribution.png", dpi=150)
plt.close()

# Chart 2: Churn by Contract type
fig, ax = plt.subplots()
contract_churn = pd.crosstab(df_clean['Contract'], df_clean['Churn'], normalize='index') * 100
contract_churn.plot(kind='bar', stacked=True, ax=ax, color=['#2E86AB', '#E63946'])
ax.set_title('Churn Rate by Contract Type', fontsize=13, fontweight='bold')
ax.set_ylabel('Percentage (%)')
ax.set_xlabel('Contract Type')
plt.xticks(rotation=15)
plt.legend(title='Churn')
plt.tight_layout()
plt.savefig("../outputs/charts/02_churn_by_contract.png", dpi=150)
plt.close()

# Chart 3: Monthly Charges distribution by churn
fig, ax = plt.subplots()
sns.kdeplot(data=df_clean, x='MonthlyCharges', hue='Churn', fill=True,
            palette=['#2E86AB', '#E63946'], ax=ax)
ax.set_title('Monthly Charges Distribution by Churn Status', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig("../outputs/charts/03_monthly_charges_by_churn.png", dpi=150)
plt.close()

# Chart 4: Tenure distribution by churn
fig, ax = plt.subplots()
sns.histplot(data=df_clean, x='tenure', hue='Churn', bins=30, multiple='stack',
             palette=['#2E86AB', '#E63946'], ax=ax)
ax.set_title('Customer Tenure Distribution by Churn Status', fontsize=13, fontweight='bold')
ax.set_xlabel('Tenure (months)')
plt.tight_layout()
plt.savefig("../outputs/charts/04_tenure_by_churn.png", dpi=150)
plt.close()

# Chart 5: Churn by Internet Service type
fig, ax = plt.subplots()
internet_churn = pd.crosstab(df_clean['InternetService'], df_clean['Churn'], normalize='index') * 100
internet_churn.plot(kind='bar', stacked=True, ax=ax, color=['#2E86AB', '#E63946'])
ax.set_title('Churn Rate by Internet Service Type', fontsize=13, fontweight='bold')
ax.set_ylabel('Percentage (%)')
plt.xticks(rotation=0)
plt.legend(title='Churn')
plt.tight_layout()
plt.savefig("../outputs/charts/05_churn_by_internet_service.png", dpi=150)
plt.close()

# Chart 6: Payment method vs churn
fig, ax = plt.subplots(figsize=(9, 5))
payment_churn = pd.crosstab(df_clean['PaymentMethod'], df_clean['Churn'], normalize='index') * 100
payment_churn.plot(kind='bar', stacked=True, ax=ax, color=['#2E86AB', '#E63946'])
ax.set_title('Churn Rate by Payment Method', fontsize=13, fontweight='bold')
ax.set_ylabel('Percentage (%)')
plt.xticks(rotation=20, ha='right')
plt.legend(title='Churn')
plt.tight_layout()
plt.savefig("../outputs/charts/06_churn_by_payment_method.png", dpi=150)
plt.close()

print("\nAll 6 EDA charts saved to outputs/charts/")

# ---------------------------------------------------------
# 4. KEY INSIGHTS SUMMARY (printed for README use)
# ---------------------------------------------------------
overall_churn = (df_clean['Churn'] == 'Yes').mean() * 100
mtm_churn = contract_churn.loc['Month-to-month', 'Yes']
two_yr_churn = contract_churn.loc['Two year', 'Yes']
fiber_churn = internet_churn.loc['Fiber optic', 'Yes']
avg_tenure_churned = df_clean[df_clean['Churn'] == 'Yes']['tenure'].mean()
avg_tenure_retained = df_clean[df_clean['Churn'] == 'No']['tenure'].mean()

print(f"""
KEY INSIGHTS:
- Overall churn rate: {overall_churn:.1f}%
- Month-to-month contract churn: {mtm_churn:.1f}% vs Two-year contract churn: {two_yr_churn:.1f}%
- Fiber optic internet churn rate: {fiber_churn:.1f}%
- Avg tenure of churned customers: {avg_tenure_churned:.1f} months vs retained: {avg_tenure_retained:.1f} months
""")
