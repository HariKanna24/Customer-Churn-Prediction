"""
Customer Churn Prediction - Step 2: Predictive Modeling
Intern: Haresh S | Intern ID: CITS7117 | CodTech IT Solutions
Project: Customer Churn Prediction
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                              confusion_matrix, classification_report, roc_auc_score, roc_curve)

sns.set_style("whitegrid")

# ---------------------------------------------------------
# 1. LOAD CLEANED DATA
# ---------------------------------------------------------
df = pd.read_csv("../data/cleaned_telco_churn.csv")

# ---------------------------------------------------------
# 2. ENCODE CATEGORICAL FEATURES
# ---------------------------------------------------------
df_model = df.copy()
target = df_model.pop('Churn').map({'Yes': 1, 'No': 0})

categorical_cols = df_model.select_dtypes(include='object').columns.tolist()
le_dict = {}
for col in categorical_cols:
    le = LabelEncoder()
    df_model[col] = le.fit_transform(df_model[col])
    le_dict[col] = le

# ---------------------------------------------------------
# 3. TRAIN-TEST SPLIT
# ---------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    df_model, target, test_size=0.2, random_state=42, stratify=target
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ---------------------------------------------------------
# 4. MODEL 1: LOGISTIC REGRESSION
# ---------------------------------------------------------
log_reg = LogisticRegression(max_iter=1000, random_state=42)
log_reg.fit(X_train_scaled, y_train)
log_pred = log_reg.predict(X_test_scaled)
log_proba = log_reg.predict_proba(X_test_scaled)[:, 1]

# ---------------------------------------------------------
# 5. MODEL 2: RANDOM FOREST
# ---------------------------------------------------------
rf = RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42, class_weight='balanced')
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)
rf_proba = rf.predict_proba(X_test)[:, 1]

# ---------------------------------------------------------
# 6. EVALUATION
# ---------------------------------------------------------
def evaluate(name, y_true, y_pred, y_proba):
    return {
        'Model': name,
        'Accuracy': accuracy_score(y_true, y_pred),
        'Precision': precision_score(y_true, y_pred),
        'Recall': recall_score(y_true, y_pred),
        'F1-Score': f1_score(y_true, y_pred),
        'ROC-AUC': roc_auc_score(y_true, y_proba)
    }

results = pd.DataFrame([
    evaluate('Logistic Regression', y_test, log_pred, log_proba),
    evaluate('Random Forest', y_test, rf_pred, rf_proba)
])
print(results.to_string(index=False))
results.to_csv("../outputs/model_comparison.csv", index=False)

# ---------------------------------------------------------
# 7. CONFUSION MATRICES
# ---------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
for ax, (name, pred) in zip(axes, [('Logistic Regression', log_pred), ('Random Forest', rf_pred)]):
    cm = confusion_matrix(y_test, pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=['No Churn', 'Churn'], yticklabels=['No Churn', 'Churn'])
    ax.set_title(f'{name}\nConfusion Matrix', fontweight='bold')
    ax.set_ylabel('Actual')
    ax.set_xlabel('Predicted')
plt.tight_layout()
plt.savefig("../outputs/charts/07_confusion_matrices.png", dpi=150)
plt.close()

# ---------------------------------------------------------
# 8. ROC CURVES
# ---------------------------------------------------------
fig, ax = plt.subplots(figsize=(7, 6))
for name, proba in [('Logistic Regression', log_proba), ('Random Forest', rf_proba)]:
    fpr, tpr, _ = roc_curve(y_test, proba)
    auc = roc_auc_score(y_test, proba)
    ax.plot(fpr, tpr, label=f'{name} (AUC = {auc:.3f})', linewidth=2)
ax.plot([0, 1], [0, 1], 'k--', alpha=0.4, label='Random Guess')
ax.set_xlabel('False Positive Rate')
ax.set_ylabel('True Positive Rate')
ax.set_title('ROC Curve Comparison', fontsize=13, fontweight='bold')
ax.legend()
plt.tight_layout()
plt.savefig("../outputs/charts/08_roc_curves.png", dpi=150)
plt.close()

# ---------------------------------------------------------
# 9. FEATURE IMPORTANCE (Random Forest)
# ---------------------------------------------------------
importances = pd.Series(rf.feature_importances_, index=df_model.columns).sort_values(ascending=False).head(10)
fig, ax = plt.subplots(figsize=(8, 5.5))
importances.sort_values().plot(kind='barh', ax=ax, color='#2E86AB')
ax.set_title('Top 10 Features Driving Churn Prediction', fontsize=13, fontweight='bold')
ax.set_xlabel('Importance Score')
plt.tight_layout()
plt.savefig("../outputs/charts/09_feature_importance.png", dpi=150)
plt.close()

print("\nTop 10 features driving churn:")
print(importances.sort_values(ascending=False))

print("\nModel evaluation charts saved. Best model by ROC-AUC:",
      results.loc[results['ROC-AUC'].idxmax(), 'Model'])
