# Customer Churn Prediction

**Intern:** Haresh S
**Intern ID:** CITS7117
**Domain:** Data Analytics
**Duration:** 4 Weeks (16 July 2026 – 13 August 2026)
**Organization:** CodTech IT Solutions Private Limited

## Project Scope

This project analyzes customer churn behavior for a telecom subscription business and builds a predictive model to identify customers at high risk of churning. From an MBA Marketing & Business Analytics lens, the goal is to translate churn drivers into **actionable retention strategies** — not just a technical classification exercise.

## Dataset

- **Source:** IBM Telco Customer Churn dataset (public, widely used for churn analysis benchmarking)
- **Size:** 7,043 customers, 21 attributes
- **Features:** Demographics (gender, senior citizen, partner, dependents), account info (tenure, contract, payment method, charges), and subscribed services (internet, phone, streaming, security add-ons)
- **Target variable:** `Churn` (Yes/No)

## Methodology

### 1. Data Cleaning
- Converted `TotalCharges` from string to numeric; handled 11 blank values (new customers with 0 tenure)
- Standardized categorical labels (e.g., "No internet service" → "No")
- Removed non-predictive identifier column (`customerID`)

### 2. Exploratory Data Analysis
Six charts were generated to understand churn patterns (see `outputs/charts/`):
1. Overall churn distribution
2. Churn rate by contract type
3. Monthly charges distribution by churn status
4. Tenure distribution by churn status
5. Churn rate by internet service type
6. Churn rate by payment method

### 3. Predictive Modeling
Two classification models were trained and compared:

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 80.0% | 64.4% | 55.1% | 59.4% | 0.841 |
| **Random Forest** | 76.2% | 53.6% | **78.1%** | 63.5% | **0.844** |

**Random Forest was selected as the final model** — while its raw accuracy is slightly lower, it catches 78% of actual churners (recall), which matters more in a retention context: missing a churner (false negative) costs more than a false alarm, since outreach to a loyal customer is low-cost, but losing a customer silently is not.

## Key Insights

- **Overall churn rate: 26.5%** — roughly 1 in 4 customers churns
- **Contract type is the #1 driver of churn.** Month-to-month customers churn at **42.7%** vs just **2.8%** for two-year contracts
- **Tenure matters:** churned customers average **18 months** tenure vs **37.6 months** for retained customers — most churn risk is concentrated in the first year
- **Fiber optic internet customers churn at 41.9%**, notably higher than DSL — possibly a price/service satisfaction issue worth investigating
- Top predictive features: **Contract type, tenure, monthly charges, total charges, internet service type**

## Business Recommendations

1. **Incentivize longer contracts.** Offer discounted pricing or added perks (e.g., free streaming add-on) for customers who upgrade from month-to-month to annual contracts — this is the single biggest lever against churn.
2. **Target first-year customers with a retention program.** Since churn risk is highest in the first 18 months, introduce proactive check-ins, loyalty milestones, or onboarding support during this window.
3. **Investigate fiber optic service satisfaction.** High churn among fiber customers despite being a premium product suggests a pricing or service-quality gap — consider a satisfaction survey or price-tier review.
4. **Use the model for targeted retention campaigns.** Rather than blanket discounts, marketing can use churn-probability scores to prioritize high-risk, high-value customers for personalized retention offers — improving ROI on retention spend.
5. **Bundle security/support add-ons.** Customers without Online Security or Tech Support show higher churn; bundling these as default inclusions (rather than upsells) may improve stickiness.

## Repository Structure

```
customer-churn-prediction/
├── data/
│   ├── Telco-Customer-Churn.csv       # Raw dataset
│   └── cleaned_telco_churn.csv        # Cleaned dataset
├── scripts/
│   ├── 01_cleaning_eda.py             # Data cleaning + EDA
│   └── 02_model_building.py           # Model training + evaluation
├── outputs/
│   ├── charts/                        # All 9 visualizations
│   └── model_comparison.csv           # Model metrics
└── README.md
```

## Tools Used

Python (pandas, numpy, scikit-learn, matplotlib, seaborn)

## No. of Weeks
4 Weeks
