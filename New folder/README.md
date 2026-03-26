# Pharmalink – B2B Medicine Distribution Platform
## Churn Prediction | Week 5 Day 26 | PG Diploma AI-ML, IIT Gandhinagar

---

## Assignment Overview

This assignment solves a real-world churn prediction problem for **Pharmalink**, a B2B pharmaceutical supply platform connecting 1.8M+ pharmacies with drug manufacturers across India.

The goal is to predict which pharmacies will churn in the next 30 days and design an ML system that prioritizes **Recall** over Precision (as directed by the CRO).

---

## Folder Structure

```
pharmalink/
├── pharmalink_data_simulation.py   # Generates synthetic dataset (50k pharmacies, 42 features)
├── pharmalink_pipeline.py          # Full 5-stage ML pipeline
├── pharmalink_tiered_model.py      # Compares global vs. tiered model approaches
├── pharmalink_dataset.csv          # Generated dataset (auto-created on run)
├── churn_scores.csv                # Deployment output scores (auto-created on run)
└── README.md
```

---

## How to Run

### Step 1 — Install Dependencies

```bash
pip install scikit-learn pandas numpy imbalanced-learn
```

### Step 2 — Generate Dataset

```bash
python pharmalink_data_simulation.py
```

This creates `pharmalink_dataset.csv` with 50,000 pharmacy records and 41 features.

### Step 3 — Run the Full ML Pipeline

```bash
python pharmalink_pipeline.py
```

This runs all 5 stages:
1. Data Collection
2. Data Preprocessing (encoding, scaling, SMOTE)
3. Model Training (Logistic Regression, Random Forest, Gradient Boosting)
4. Model Evaluation (Recall-focused)
5. Deployment output (churn scores exported to CSV)

### Step 4 — Run the Tiered Model Comparison

```bash
python pharmalink_tiered_model.py
```

This compares three strategies:
- A single global model
- Separate models per city tier (Tier-1, Tier-2, Tier-3)
- Global model with interaction features

---

## Key Design Decisions

| Decision | Reason |
|---|---|
| **Recall as primary metric** | CRO said missing a churner (₹8L/month account) is unacceptable |
| **SMOTE for imbalance** | Only ~22% of pharmacies churn — SMOTE balances the training set |
| **Tiered models** | Tier-3 pharmacies order infrequently; a 30-day gap is normal for them |
| **Interaction features** | `relative_inactivity = days_since_last_order / expected_gap_by_tier` |
| **GradientBoosting** | Best for tabular mixed-feature data |

---

## Dataset Features

- **Behavioral**: `last_order_date`, `order_frequency_60d`, `avg_order_value`, `app_sessions_30d`
- **Financial**: `credit_utilization_ratio`, `payment_delay_days`, `outstanding_amount`
- **Engagement**: `product_diversity_score`, `return_rate`, `complaints_logged`
- **Demographic**: `city_tier`, `years_of_operation`, `store_type`
- **Target**: `will_churn_next_30d` (1 = Churn, 0 = Active)

---

## Author

PG Diploma Student — AI-ML & Agentic AI Engineering, IIT Gandhinagar
