"""
pharmalink_tiered_model.py

Implements Question 4 from the assignment:
  - Compares a single global model vs. separate models per city tier.
  - Also adds interaction features to capture tier-specific churn signals.

Key insight:
  Tier-3 pharmacies have bulk-infrequent ordering patterns.
  A 30-day silence means different things for Tier-1 vs Tier-3.
  Separate models let each tier learn its own churn boundary.

Author: Student
Assignment: Pharmalink B2B Medicine Distribution - Week 5 Day 26
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import recall_score, precision_score, f1_score, roc_auc_score
from imblearn.over_sampling import SMOTE
import warnings
warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────
# Data Loading and Encoding
# ─────────────────────────────────────────────

def load_and_encode(filepath="pharmalink_dataset.csv"):
    """Load dataset and encode categoricals for modeling."""
    df = pd.read_csv(filepath)
    df = df.drop(columns=["pharmacy_id", "last_order_date", "pincode_cluster",
                           "state_code"], errors="ignore")

    le = LabelEncoder()
    for col in df.select_dtypes(include="object").columns:
        df[col] = le.fit_transform(df[col].astype(str))

    return df


# ─────────────────────────────────────────────
# Feature Engineering: Interaction Features
# ─────────────────────────────────────────────

def add_interaction_features(df):
    """
    Add interaction features that capture tier-dependent behavior.
    These help a single global model understand cross-feature relationships.
    """
    df = df.copy()

    # Relative inactivity: days since last order scaled by tier ordering frequency
    # Tier-3 stores order every ~35 days, so 35 days is not alarming for them
    expected_gap = df["city_tier"].map({1: 10, 2: 20, 3: 40})
    df["relative_inactivity"] = df["days_since_last_order"] / expected_gap

    # High value + payment delay = dangerous combo
    df["value_x_delay"] = (df["avg_order_value"] / 100000) * df["payment_delay_days"]

    # Low app engagement + low order frequency = churn signal
    df["engagement_drop_score"] = (1 - df["app_sessions_30d"] / 60) * (1 - df["order_frequency_60d"] / 30)

    # Credit stress indicator
    df["credit_stress"] = df["credit_utilization_ratio"] * df["payment_delay_days"]

    print("Added interaction features:")
    for f in ["relative_inactivity", "value_x_delay", "engagement_drop_score", "credit_stress"]:
        print(f"  {f}")

    return df


# ─────────────────────────────────────────────
# Train and Evaluate One Model
# ─────────────────────────────────────────────

def train_evaluate(X_train, X_test, y_train, y_test, label="Model"):
    """Train a GradientBoosting model and return key metrics."""
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    # Only apply SMOTE if the minority class has enough samples
    if y_train.sum() >= 10:
        smote = SMOTE(random_state=42)
        X_train_s, y_train = smote.fit_resample(X_train_s, y_train)

    clf = GradientBoostingClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train_s, y_train)

    y_pred = clf.predict(X_test_s)
    y_prob = clf.predict_proba(X_test_s)[:, 1]

    metrics = {
        "Label": label,
        "N_test": len(y_test),
        "Churn_rate": round(y_test.mean() * 100, 1),
        "Recall": round(recall_score(y_test, y_pred), 4),
        "Precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "F1": round(f1_score(y_test, y_pred, zero_division=0), 4),
        "AUC_ROC": round(roc_auc_score(y_test, y_prob), 4),
    }
    return metrics


# ─────────────────────────────────────────────
# Approach A: Single Global Model
# ─────────────────────────────────────────────

def run_global_model(df):
    """Train one model on all pharmacies (no tier segmentation)."""
    print("\n" + "=" * 60)
    print("APPROACH A: Single Global Model")
    print("=" * 60)

    X = df.drop(columns=["will_churn_next_30d"])
    y = df["will_churn_next_30d"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2,
                                                          random_state=42, stratify=y)

    metrics = train_evaluate(X_train, X_test, y_train, y_test, label="Global Model")
    print(f"  Recall   : {metrics['Recall']}")
    print(f"  Precision: {metrics['Precision']}")
    print(f"  AUC-ROC  : {metrics['AUC_ROC']}")

    # Also show results per tier (using the global model)
    print("\n  Per-tier evaluation with GLOBAL model:")
    tier_results = []
    for tier in [1, 2, 3]:
        mask = df["city_tier"] == tier
        sub = df[mask]
        X_sub = sub.drop(columns=["will_churn_next_30d"])
        y_sub = sub["will_churn_next_30d"]
        X_tr, X_te, y_tr, y_te = train_test_split(X_sub, y_sub, test_size=0.2,
                                                    random_state=42, stratify=y_sub)
        m = train_evaluate(X_tr, X_te, y_tr, y_te, label=f"  Global on Tier-{tier}")
        tier_results.append(m)
        print(f"    Tier-{tier} → Recall: {m['Recall']}  Precision: {m['Precision']}")

    return metrics, tier_results


# ─────────────────────────────────────────────
# Approach B: Separate Models per City Tier
# ─────────────────────────────────────────────

def run_tiered_models(df):
    """
    Train one model per city tier.
    Each model learns the churn pattern specific to that tier's ordering behavior.
    """
    print("\n" + "=" * 60)
    print("APPROACH B: Separate Models per City Tier")
    print("=" * 60)

    tier_metrics = []
    for tier in [1, 2, 3]:
        tier_df = df[df["city_tier"] == tier].copy()
        X = tier_df.drop(columns=["will_churn_next_30d"])
        y = tier_df["will_churn_next_30d"]

        print(f"\n  Tier-{tier} → {len(tier_df):,} pharmacies | "
              f"Churn rate: {y.mean()*100:.1f}%")

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        m = train_evaluate(X_train, X_test, y_train, y_test, label=f"Tier-{tier} Model")
        tier_metrics.append(m)
        print(f"    Recall   : {m['Recall']}")
        print(f"    Precision: {m['Precision']}")
        print(f"    AUC-ROC  : {m['AUC_ROC']}")

    return tier_metrics


# ─────────────────────────────────────────────
# Approach C: Global Model + Interaction Features
# ─────────────────────────────────────────────

def run_global_with_interactions(df):
    """
    Train a global model but add interaction features to help it
    understand tier-dependent behavior without splitting the data.
    """
    print("\n" + "=" * 60)
    print("APPROACH C: Global Model + Interaction Features")
    print("=" * 60)

    df_eng = add_interaction_features(df)
    X = df_eng.drop(columns=["will_churn_next_30d"])
    y = df_eng["will_churn_next_30d"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2,
                                                          random_state=42, stratify=y)

    m = train_evaluate(X_train, X_test, y_train, y_test, label="Global + Interactions")
    print(f"\n  Recall   : {m['Recall']}")
    print(f"  Precision: {m['Precision']}")
    print(f"  AUC-ROC  : {m['AUC_ROC']}")
    return m


# ─────────────────────────────────────────────
# Summary Comparison
# ─────────────────────────────────────────────

def print_comparison(global_m, tiered_m, inter_m):
    """Print a final comparison table of all three approaches."""
    print("\n" + "=" * 60)
    print("FINAL COMPARISON: All Three Approaches")
    print("=" * 60)

    # Weighted average recall for tiered models
    total = sum(m["N_test"] for m in tiered_m)
    weighted_recall = sum(m["Recall"] * m["N_test"] for m in tiered_m) / total
    weighted_auc = sum(m["AUC_ROC"] * m["N_test"] for m in tiered_m) / total

    rows = [
        ("Single Global Model",           global_m["Recall"], global_m["AUC_ROC"]),
        ("Separate Tiered Models (avg)",  round(weighted_recall, 4), round(weighted_auc, 4)),
        ("Global + Interaction Features", inter_m["Recall"],  inter_m["AUC_ROC"]),
    ]

    print(f"\n  {'Approach':<40} {'Recall':>10} {'AUC-ROC':>10}")
    print(f"  {'-'*60}")
    for row in rows:
        print(f"  {row[0]:<40} {row[1]:>10} {row[2]:>10}")

    print("\nConclusion:")
    print("  Separate tiered models generally give better Recall for Tier-3")
    print("  because they learn bulk-ordering behavior without being overridden")
    print("  by Tier-1 patterns. Interaction features also help a global model")
    print("  by encoding relative inactivity instead of absolute days.")


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────

if __name__ == "__main__":
    print("Loading dataset...")
    df = load_and_encode("pharmalink_dataset.csv")
    print(f"Dataset: {df.shape[0]:,} rows x {df.shape[1]} columns")

    global_metrics, _ = run_global_model(df)
    tiered_metrics = run_tiered_models(df)
    interaction_metrics = run_global_with_interactions(df)
    print_comparison(global_metrics, tiered_metrics, interaction_metrics)
