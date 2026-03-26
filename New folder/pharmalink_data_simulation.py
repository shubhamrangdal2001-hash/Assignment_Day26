"""
pharmalink_data_simulation.py

Generates a synthetic dataset for the Pharmalink churn prediction problem.
This simulates 1.5 million pharmacies with 42 features matching the case study.

Author: Student
Assignment: Pharmalink B2B Medicine Distribution - Week 5 Day 26
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import random

# Fix seed so results are reproducible
np.random.seed(42)
random.seed(42)

NUM_PHARMACIES = 50_000  # Using 50k as a manageable sample (scales to 1.5M logic)


def generate_pharmalink_dataset(n=NUM_PHARMACIES):
    """
    Builds a synthetic dataset with behavioral, financial, engagement,
    and demographic features matching the Pharmalink case study.
    """

    print(f"Generating dataset for {n} pharmacies...")

    # ---- Demographic Features ----
    city_tier = np.random.choice([1, 2, 3], size=n, p=[0.35, 0.40, 0.25])
    store_type = np.random.choice(["independent", "chain"], size=n, p=[0.72, 0.28])
    years_of_operation = np.round(np.random.exponential(scale=5, size=n).clip(0.5, 30), 1)

    # ---- Behavioral Features (influenced by city tier) ----
    # Tier-1 places frequent small orders; Tier-3 places rare bulk orders
    base_freq = np.where(city_tier == 1, 8, np.where(city_tier == 2, 4, 2))
    order_frequency_60d = np.random.poisson(lam=base_freq, size=n).clip(0, 30)

    # Average order value - Tier-3 orders more per order
    base_aov = np.where(city_tier == 1, 15000, np.where(city_tier == 2, 35000, 75000))
    avg_order_value = np.random.normal(loc=base_aov, scale=base_aov * 0.3, size=n).clip(1000, 800000)

    # Last order date (days ago from today)
    base_days = np.where(city_tier == 1, 10, np.where(city_tier == 2, 20, 35))
    days_since_last_order = np.random.exponential(scale=base_days, size=n).clip(1, 120).astype(int)

    today = datetime(2024, 12, 1)
    last_order_date = [
        (today - timedelta(days=int(d))).strftime("%Y-%m-%d")
        for d in days_since_last_order
    ]

    # ---- Financial Features ----
    credit_limit = np.random.choice([50000, 100000, 200000, 500000], size=n, p=[0.3, 0.35, 0.25, 0.1])
    outstanding_amount = (credit_limit * np.random.beta(a=2, b=5, size=n)).round(2)
    credit_utilization_ratio = (outstanding_amount / credit_limit).round(4)
    payment_delay_days = np.random.exponential(scale=5, size=n).clip(0, 60).astype(int)

    # ---- Engagement Features ----
    # Sessions drop before churn
    app_sessions_30d = np.random.poisson(lam=np.where(city_tier == 1, 18, 8), size=n).clip(0, 60)
    product_diversity_score = np.random.beta(a=3, b=2, size=n).round(4)  # 0-1 scale
    return_rate = np.random.beta(a=1, b=9, size=n).round(4)              # mostly low
    complaints_logged = np.random.poisson(lam=0.5, size=n).clip(0, 10)

    # ---- Extra filler features to reach ~42 features ----
    avg_delivery_days = np.random.normal(loc=3, scale=1, size=n).clip(1, 10).round(1)
    total_orders_lifetime = (order_frequency_60d * years_of_operation * 6).astype(int).clip(1, 5000)
    discount_usage_rate = np.random.beta(a=2, b=3, size=n).round(4)
    referral_count = np.random.poisson(lam=1, size=n).clip(0, 20)
    avg_basket_size = np.random.poisson(lam=12, size=n).clip(1, 80)
    reorder_ratio = np.random.beta(a=4, b=2, size=n).round(4)
    has_app_notifications_on = np.random.choice([0, 1], size=n, p=[0.3, 0.7])
    region = np.random.choice(["North", "South", "East", "West", "Central"], size=n)
    state_code = np.random.randint(1, 29, size=n)
    pincode_cluster = np.random.randint(100, 999, size=n)
    weekday_order_ratio = np.random.beta(a=5, b=2, size=n).round(4)
    night_order_ratio = np.random.beta(a=1, b=5, size=n).round(4)
    seasonal_order_spike = np.random.choice([0, 1], size=n, p=[0.6, 0.4])
    support_tickets_resolved = np.random.poisson(lam=0.3, size=n).clip(0, 5)
    account_age_days = (years_of_operation * 365).astype(int)
    last_payment_days_ago = np.random.exponential(scale=15, size=n).clip(0, 90).astype(int)
    gst_registered = np.random.choice([0, 1], size=n, p=[0.15, 0.85])
    number_of_branches = np.random.choice([1, 2, 3, 5], size=n, p=[0.6, 0.2, 0.12, 0.08])
    drug_license_valid = np.random.choice([0, 1], size=n, p=[0.05, 0.95])
    category_count_ordered = np.random.randint(1, 20, size=n)
    generic_vs_branded_ratio = np.random.beta(a=2, b=3, size=n).round(4)
    cold_chain_orders = np.random.poisson(lam=0.8, size=n).clip(0, 15)
    urgent_orders_ratio = np.random.beta(a=1, b=6, size=n).round(4)
    bulk_order_flag = np.where(avg_order_value > 50000, 1, 0)

    # ---- Target Variable: will_churn_next_30d ----
    # Churn probability influenced by real signals
    churn_score = (
        0.30 * (days_since_last_order / 120)
        + 0.20 * (1 - order_frequency_60d / 30)
        + 0.15 * (payment_delay_days / 60)
        + 0.15 * credit_utilization_ratio
        + 0.10 * (1 - app_sessions_30d / 60)
        + 0.10 * return_rate
    )
    churn_prob = 1 / (1 + np.exp(-10 * (churn_score - 0.5)))  # sigmoid
    will_churn_next_30d = (np.random.random(size=n) < churn_prob).astype(int)

    # ---- Assemble DataFrame ----
    df = pd.DataFrame({
        "pharmacy_id": [f"PH{str(i).zfill(7)}" for i in range(n)],
        # Demographic
        "city_tier": city_tier,
        "store_type": store_type,
        "years_of_operation": years_of_operation,
        "region": region,
        "state_code": state_code,
        "pincode_cluster": pincode_cluster,
        "gst_registered": gst_registered,
        "drug_license_valid": drug_license_valid,
        "number_of_branches": number_of_branches,
        # Behavioral
        "last_order_date": last_order_date,
        "days_since_last_order": days_since_last_order,
        "order_frequency_60d": order_frequency_60d,
        "avg_order_value": avg_order_value.round(2),
        "total_orders_lifetime": total_orders_lifetime,
        "avg_basket_size": avg_basket_size,
        "reorder_ratio": reorder_ratio,
        "weekday_order_ratio": weekday_order_ratio,
        "night_order_ratio": night_order_ratio,
        "seasonal_order_spike": seasonal_order_spike,
        "bulk_order_flag": bulk_order_flag,
        "category_count_ordered": category_count_ordered,
        "urgent_orders_ratio": urgent_orders_ratio,
        # Financial
        "credit_limit": credit_limit,
        "outstanding_amount": outstanding_amount,
        "credit_utilization_ratio": credit_utilization_ratio,
        "payment_delay_days": payment_delay_days,
        "last_payment_days_ago": last_payment_days_ago,
        "discount_usage_rate": discount_usage_rate,
        "generic_vs_branded_ratio": generic_vs_branded_ratio,
        # Engagement
        "app_sessions_30d": app_sessions_30d,
        "product_diversity_score": product_diversity_score,
        "return_rate": return_rate,
        "complaints_logged": complaints_logged,
        "support_tickets_resolved": support_tickets_resolved,
        "has_app_notifications_on": has_app_notifications_on,
        "referral_count": referral_count,
        "account_age_days": account_age_days,
        # Operational
        "avg_delivery_days": avg_delivery_days,
        "cold_chain_orders": cold_chain_orders,
        "number_of_branches": number_of_branches,
        "drug_license_valid": drug_license_valid,
        # Target
        "will_churn_next_30d": will_churn_next_30d,
    })

    # Drop duplicate columns (number_of_branches and drug_license_valid appear twice above)
    df = df.loc[:, ~df.columns.duplicated()]

    return df


if __name__ == "__main__":
    df = generate_pharmalink_dataset()

    print(f"\nDataset Shape : {df.shape}")
    print(f"Total Features: {df.shape[1] - 2}")  # excluding pharmacy_id and target
    print(f"\nChurn Distribution:")
    print(df["will_churn_next_30d"].value_counts(normalize=True).mul(100).round(2))

    print(f"\nChurn rate by City Tier:")
    print(df.groupby("city_tier")["will_churn_next_30d"].mean().mul(100).round(2))

    df.to_csv("pharmalink_dataset.csv", index=False)
    print("\nDataset saved to pharmalink_dataset.csv")
