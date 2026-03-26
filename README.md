# 💊 Pharmalink — B2B Medicine Distribution Platform
### Case Study Solution · Week 05 · Day 26
Gitlink: https://github.com/shubhamrangdal2001-hash/Assignment_Day26.git
> **PG Diploma · AI-ML & Agentic AI Engineering · IIT Gandhinagar**

---

## 📋 Overview

This repository contains the complete solution to the **Pharmalink Churn Prediction Case Study** — a real-world B2B pharmaceutical supply platform problem involving 1.5 million pharmacies across 700+ Indian cities.

**Business Problem:** 15% of pharmacies that were active 4 months ago have placed no orders in the last 30 days. The goal is to build an ML system to predict which pharmacies will churn in the next 30 days — enabling proactive retention.

---

## 🗂️ Repository Structure

```
📁 pharmalink-churn-prediction/
│
├── 📄 README.md                          ← You are here
├── 📄 Pharmalink_Case_Study_Solution.pdf ← Full written solution (submit on LMS)
│
├── 📁 data/
│   └── data_dictionary.md               ← Description of all 42 features
│
├── 📁 notebooks/
│   └── pharmalink_churn_analysis.ipynb  ← EDA + Model Training (if implemented)
│
└── 📁 solution/
    └── answers.md                        ← Markdown version of all 4 answers
```

---

## ✅ Questions Solved

### Q1 · Problem Identification

| Dimension | Answer | 
|-----------|--------|
| Supervised vs Unsupervised | **Supervised Learning** — labeled target `will_churn_next_30d` exists |
| Classification vs Regression | **Binary Classification** — output is 0 (active) or 1 (churned) |
| ML Category | **Churn Prediction / Risk Scoring** — imbalanced tabular classification |

---

### Q2 · 5-Stage ML Pipeline

| Stage | Pharmalink-Specific Action |
|-------|---------------------------|
| **Data Collection** | Pull `last_order_date`, `order_frequency_60d`, `credit_utilization_ratio`, `app_sessions_30d`, `city_tier` from app backend + credit system |
| **Data Preprocessing** | Median imputation for `payment_delay_days`; encode `store_type` + `city_tier`; StandardScaler on `avg_order_value`; SMOTE for class imbalance |
| **Model Training** | XGBoost Classifier with stratified k-fold (k=5) cross-validation |
| **Model Evaluation** | Recall, F1-Score, AUC-ROC; confusion matrix focusing on false negatives |
| **Deployment** | Daily scoring pipeline → CRM alerts for pharmacies with churn prob > 0.6 |

---

### Q3 · Evaluation Strategy

**→ Prioritize: RECALL**

The CRO explicitly stated:
> *"We can afford to call 500 pharmacies who were never going to churn. But if we lose a high-revenue hospital account placing ₹8 lakh monthly orders without warning, that's unacceptable."*

| Metric | Error Type | Business Cost |
|--------|-----------|---------------|
| **Recall (Chosen ✅)** | More false positives | Unnecessary sales calls — acceptable |
| Precision | More false negatives | Silent loss of ₹8L/month accounts — unacceptable |

**Implementation:** Lower the classification threshold from 0.5 → 0.35 to maximize recall.

---

### Q4 · Advanced Thinking — Tier-3 Behavior

**Recommended Approach: Interaction Features + Tier-Aware Target Engineering**

```python
# Step 1 — Dynamic churn window by tier
def get_churn_window(city_tier):
    if city_tier == 1:   return 30  # Frequent buyers
    elif city_tier == 2: return 45  # Semi-frequent
    else:                return 60  # Bulk/infrequent Tier-3

# Step 2 — Interaction features
df['order_freq_x_tier'] = df['order_frequency_60d'] * df['city_tier']
df['value_per_session'] = df['avg_order_value'] / (df['app_sessions_30d'] + 1)
df['credit_stress']     = df['credit_utilization_ratio'] * df['payment_delay_days']
```

| Approach | Verdict |
|----------|---------|
| One global model | ❌ Misclassifies Tier-3 as churned |
| Separate models per tier | ⚠️ Data fragmentation + maintenance overhead |
| **Interaction features + tier-aware target** | ✅ **Recommended** — best of both worlds |

---

## 🧠 Key ML Concepts Applied

- Binary Supervised Classification
- Class Imbalance Handling (SMOTE, `class_weight`)
- XGBoost for tabular data
- Recall vs Precision trade-off (asymmetric cost)
- Feature engineering with domain knowledge
- Stratified k-fold cross-validation
- Threshold tuning for business objectives

---

## 📦 Dataset Features Used

```
Behavioral:   last_order_date, order_frequency_60d, avg_order_value, app_sessions_30d
Financial:    credit_utilization_ratio, payment_delay_days, credit_limit, outstanding_amount
Engagement:   product_diversity_score, return_rate, complaints_logged
Demographic:  city_tier, years_of_operation, store_type
Target:       will_churn_next_30d  (1 = Churn, 0 = Active)
```

---

## 🚀 Final Recommendation

> Use a **single XGBoost model** with interaction features and tier-aware churn windows.  
> Prioritize **Recall** as the primary metric.  
> Deploy as a **daily automated scoring pipeline** with escalation alerts for ₹2L+ accounts.

---

## 👤 Author

**Shubham**  
PG Diploma · AI-ML & Agentic AI Engineering  
IIT Gandhinagar · Batch 2025–26

---

*Submitted as part of Week 05 · Day 26 Case Study Assignment*
