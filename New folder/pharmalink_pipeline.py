"""
pharmalink_pipeline.py

Full ML pipeline for Pharmalink churn prediction.
Covers: Data loading → Preprocessing → Model Training → Evaluation

This maps directly to the 5-stage ML pipeline from the assignment:
  Stage 1 - Data Collection (loading the dataset)
  Stage 2 - Data Preprocessing (encoding, scaling, SMOTE)
  Stage 3 - Model Training (XGBoost classifier)
  Stage 4 - Model Evaluation (Recall-focused metrics)
  Stage 5 - Deployment-ready output (probability scores exported)

Author: Student
Assignment: Pharmalink B2B Medicine Distribution - Week 5 Day 26
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, precision_score, recall_score, f1_score
)
from imblearn.over_sampling import SMOTE
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# STAGE 1: Data Collection / Loading
# ─────────────────────────────────────────────

def load_data(filepath="pharmalink_dataset.csv"):
    """Load the Pharmalink pharmacy dataset."""
    print("=" * 60)
    print("STAGE 1: Data Collection")
    print("=" * 60)

    df = pd.read_csv(filepath)
    print(f"Loaded {len(df):,} pharmacy records with {df.shape[1]} columns")
    print(f"\nTarget distribution (will_churn_next_30d):")
    vc = df["will_churn_next_30d"].value_counts()
    for label, count in vc.items():
        tag = "Churn" if label == 1 else "Active"
        print(f"  {tag} ({label}): {count:,}  ({count/len(df)*100:.1f}%)")
    return df


# ─────────────────────────────────────────────
# STAGE 2: Data Preprocessing
# ─────────────────────────────────────────────

def preprocess(df):
    """
    Clean and prepare data for training.
    - Drop non-numeric columns that are identifiers or dates
    - Encode categorical features
    - Scale numerical features
    - Apply SMOTE to handle class imbalance
    """
    print("\n" + "=" * 60)
    print("STAGE 2: Data Preprocessing")
    print("=" * 60)

    # Drop columns not useful for modeling
    drop_cols = ["pharmacy_id", "last_order_date", "pincode_cluster", "state_code"]
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])

    # Encode categorical features
    le = LabelEncoder()
    cat_cols = df.select_dtypes(include="object").columns.tolist()
    for col in cat_cols:
        df[col] = le.fit_transform(df[col].astype(str))
        print(f"  Encoded: {col}")

    # Separate features and target
    X = df.drop(columns=["will_churn_next_30d"])
    y = df["will_churn_next_30d"]

    print(f"\nFeatures used for training: {X.shape[1]}")
    print(f"Class imbalance before SMOTE: {y.value_counts().to_dict()}")

    # Train-test split (80/20)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Scale numerical features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Apply SMOTE to fix class imbalance on training set only
    smote = SMOTE(random_state=42)
    X_train_res, y_train_res = smote.fit_resample(X_train_scaled, y_train)
    print(f"Class distribution after SMOTE: {dict(zip(*np.unique(y_train_res, return_counts=True)))}")

    return X_train_res, X_test_scaled, y_train_res, y_test, X.columns.tolist()


# ─────────────────────────────────────────────
# STAGE 3: Model Training
# ─────────────────────────────────────────────

def train_models(X_train, y_train):
    """
    Train multiple classifiers.
    We compare Logistic Regression, Random Forest, and Gradient Boosting.
    Gradient Boosting (XGBoost-style) works best for tabular data with mixed features.
    """
    print("\n" + "=" * 60)
    print("STAGE 3: Model Training")
    print("=" * 60)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=500, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, random_state=42),
    }

    trained = {}
    for name, model in models.items():
        print(f"  Training {name}...")
        model.fit(X_train, y_train)
        trained[name] = model

    print("  All models trained successfully.")
    return trained


# ─────────────────────────────────────────────
# STAGE 4: Model Evaluation
# ─────────────────────────────────────────────

def evaluate_models(trained_models, X_test, y_test):
    """
    Evaluate each model with Recall as the primary metric.
    As per the CRO's requirement: missing a real churner is much worse
    than a false alarm.
    """
    print("\n" + "=" * 60)
    print("STAGE 4: Model Evaluation (Recall-Focused)")
    print("=" * 60)
    print("Primary metric: RECALL  (Missing a churner = lost revenue)")
    print("-" * 60)

    results = {}

    for name, model in trained_models.items():
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_prob)
        cm = confusion_matrix(y_test, y_pred)

        results[name] = {
            "Precision": precision,
            "Recall": recall,
            "F1-Score": f1,
            "AUC-ROC": auc,
        }

        print(f"\n[ {name} ]")
        print(f"  Precision : {precision:.4f}")
        print(f"  Recall    : {recall:.4f}  ← KEY METRIC")
        print(f"  F1-Score  : {f1:.4f}")
        print(f"  AUC-ROC   : {auc:.4f}")
        print(f"  Confusion Matrix:")
        print(f"    TN={cm[0,0]}  FP={cm[0,1]}")
        print(f"    FN={cm[1,0]}  TP={cm[1,1]}")

    # Pick best model by recall
    best_name = max(results, key=lambda k: results[k]["Recall"])
    print(f"\n{'='*60}")
    print(f"Best Model by Recall: {best_name}")
    print(f"  Recall: {results[best_name]['Recall']:.4f}")
    return results, best_name, trained_models[best_name]


# ─────────────────────────────────────────────
# STAGE 5: Deployment - Export Scores
# ─────────────────────────────────────────────

def export_churn_scores(model, X_test, y_test, feature_names, output_file="churn_scores.csv"):
    """
    Stage 5: Deployment simulation.
    Exports pharmacy-level churn probability scores for the CRM/sales team.
    High-risk pharmacies (score > 0.5) get flagged for outreach.
    """
    print("\n" + "=" * 60)
    print("STAGE 5: Deployment - Exporting Churn Scores")
    print("=" * 60)

    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = model.predict(X_test)

    scores_df = pd.DataFrame({
        "predicted_churn_prob": y_prob.round(4),
        "predicted_label": y_pred,
        "actual_label": y_test.values,
        "risk_level": pd.cut(
            y_prob, bins=[0, 0.3, 0.6, 1.0],
            labels=["Low", "Medium", "High"]
        )
    })

    scores_df.to_csv(output_file, index=False)

    print(f"Scores exported to: {output_file}")
    print(f"\nRisk Level Breakdown:")
    print(scores_df["risk_level"].value_counts())
    print(f"\nSample high-risk pharmacies:")
    print(scores_df[scores_df["risk_level"] == "High"].head(5).to_string(index=False))

    return scores_df


# ─────────────────────────────────────────────
# Feature Importance Analysis
# ─────────────────────────────────────────────

def show_feature_importance(model, feature_names, top_n=10):
    """Print top N most important features."""
    print("\n" + "=" * 60)
    print(f"Top {top_n} Most Important Features")
    print("=" * 60)

    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
        fi = pd.Series(importances, index=feature_names).sort_values(ascending=False)
        for feat, score in fi.head(top_n).items():
            bar = "█" * int(score * 200)
            print(f"  {feat:<35} {score:.4f}  {bar}")
    else:
        print("  Feature importance not available for this model type.")


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────

if __name__ == "__main__":
    # Run full pipeline
    df = load_data("pharmalink_dataset.csv")
    X_train, X_test, y_train, y_test, feature_names = preprocess(df)
    trained_models = train_models(X_train, y_train)
    results, best_name, best_model = evaluate_models(trained_models, X_test, y_test)
    show_feature_importance(best_model, feature_names)
    scores_df = export_churn_scores(best_model, X_test, y_test, feature_names)
