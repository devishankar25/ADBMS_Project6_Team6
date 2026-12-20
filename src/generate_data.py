"""
Phase 1: Synthetic Telecom Customer Dataset Generation
ADBMS Project 6 - Team 6

This script creates a reproducible synthetic dataset of 800 telecom customers
with realistic usage patterns and no personal information (no PII).

Output:
    data/telecom_customers.csv
"""

from pathlib import Path
import numpy as np
import pandas as pd


# Fixed random seed so every run produces the exact same 800 rows
RANDOM_SEED = 42
TOTAL_CUSTOMERS = 800

# Build the output path relative to this script's parent project folder
PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_PATH = PROJECT_ROOT / "data" / "telecom_customers.csv"


def generate_group(
    rng,
    count,
    tenure_range,
    revenue_mean_std,
    calls_mean_std,
    data_mean_std,
    sms_mean_std,
    support_mean_std,
    package_choices,
    package_probs,
):
    """Generate one synthetic group of customers using normal distributions."""
    # Tenure is generated uniformly between a minimum and maximum number of months
    tenure = rng.integers(tenure_range[0], tenure_range[1] + 1, size=count)

    # Usage features use normal distributions clipped to sensible telecom limits
    monthly_revenue = np.clip(
        rng.normal(revenue_mean_std[0], revenue_mean_std[1], size=count),
        120.0,
        3200.0,
    )
    avg_call_minutes = np.clip(
        rng.normal(calls_mean_std[0], calls_mean_std[1], size=count),
        15.0,
        1800.0,
    )
    data_usage_gb = np.clip(
        rng.normal(data_mean_std[0], data_mean_std[1], size=count),
        0.5,
        110.0,
    )
    sms_count = np.clip(
        rng.normal(sms_mean_std[0], sms_mean_std[1], size=count),
        0,
        300,
    )
    support_calls = np.clip(
        rng.normal(support_mean_std[0], support_mean_std[1], size=count),
        0,
        12,
    )

    # Assign package type using weighted probabilities
    package_type = rng.choice(package_choices, size=count, p=package_probs)

    return pd.DataFrame(
        {
            "tenure_months": tenure.astype(int),
            "monthly_revenue": np.round(monthly_revenue, 2),
            "avg_call_minutes": np.round(avg_call_minutes, 1),
            "data_usage_gb": np.round(data_usage_gb, 2),
            "sms_count": np.round(sms_count).astype(int),
            "support_calls": np.round(support_calls).astype(int),
            "package_type": package_type,
        }
    )


def build_dataset(seed=RANDOM_SEED):
    """Build the full 800-row synthetic telecom customer dataset."""
    rng = np.random.default_rng(seed)

    # Group 1: Budget / Light Users (220 customers)
    # Low monthly bill (Rs), light calls, low data, few SMS, rare support calls
    budget_users = generate_group(
        rng=rng,
        count=220,
        tenure_range=(1, 30),
        revenue_mean_std=(280, 75),
        calls_mean_std=(140, 60),
        data_mean_std=(3.5, 1.8),
        sms_mean_std=(30, 18),
        support_mean_std=(0.8, 0.9),
        package_choices=["Basic", "Standard", "Premium", "Unlimited"],
        package_probs=[0.70, 0.25, 0.04, 0.01],
    )

    # Group 2: Voice-Heavy Loyalists (190 customers)
    # Long tenure, high call minutes, moderate data and revenue (Rs)
    voice_loyalists = generate_group(
        rng=rng,
        count=190,
        tenure_range=(28, 72),
        revenue_mean_std=(640, 130),
        calls_mean_std=(820, 180),
        data_mean_std=(9.0, 4.0),
        sms_mean_std=(105, 38),
        support_mean_std=(1.2, 1.0),
        package_choices=["Basic", "Standard", "Premium", "Unlimited"],
        package_probs=[0.12, 0.58, 0.22, 0.08],
    )

    # Group 3: Heavy Data Streamers (220 customers)
    # Moderate tenure, very high data usage (GB), higher bills (Rs), fewer SMS
    data_streamers = generate_group(
        rng=rng,
        count=220,
        tenure_range=(6, 48),
        revenue_mean_std=(1180, 210),
        calls_mean_std=(380, 120),
        data_mean_std=(42.0, 11.0),
        sms_mean_std=(48, 24),
        support_mean_std=(1.4, 1.1),
        package_choices=["Basic", "Standard", "Premium", "Unlimited"],
        package_probs=[0.02, 0.13, 0.45, 0.40],
    )

    # Group 4: High-Support Active Users (158 customers)
    # Broad tenure, high bills (Rs), active calls/data/SMS, frequent support calls
    high_support_users = generate_group(
        rng=rng,
        count=158,
        tenure_range=(2, 54),
        revenue_mean_std=(1420, 260),
        calls_mean_std=(610, 170),
        data_mean_std=(26.0, 9.0),
        sms_mean_std=(150, 45),
        support_mean_std=(6.0, 1.6),
        package_choices=["Basic", "Standard", "Premium", "Unlimited"],
        package_probs=[0.04, 0.22, 0.44, 0.30],
    )

    # Group 5: Extreme Heavy / Edge-Case Users (12 customers)
    # Represents realistic rare heavy-usage customers (useful when studying outliers)
    edge_case_users = generate_group(
        rng=rng,
        count=12,
        tenure_range=(18, 72),
        revenue_mean_std=(2450, 280),
        calls_mean_std=(1380, 170),
        data_mean_std=(78.0, 12.0),
        sms_mean_std=(230, 35),
        support_mean_std=(8.5, 1.8),
        package_choices=["Basic", "Standard", "Premium", "Unlimited"],
        package_probs=[0.0, 0.0, 0.25, 0.75],
    )

    # Combine all groups into one table
    df = pd.concat(
        [budget_users, voice_loyalists, data_streamers, high_support_users, edge_case_users],
        ignore_index=True,
    )

    # Shuffle rows reproducibly so customer types are mixed in the CSV
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    # Check that we generated the exact requested number of rows
    if len(df) != TOTAL_CUSTOMERS:
        raise ValueError(f"Expected {TOTAL_CUSTOMERS} rows, got {len(df)}")

    # Add anonymous customer IDs (NO real names, phone numbers, emails, or addresses)
    customer_ids = [f"CUST_{i:04d}" for i in range(1, len(df) + 1)]
    df.insert(0, "customer_id", customer_ids)

    # Keep columns in the exact required order
    expected_columns = [
        "customer_id",
        "tenure_months",
        "monthly_revenue",
        "avg_call_minutes",
        "data_usage_gb",
        "sms_count",
        "support_calls",
        "package_type",
    ]
    return df[expected_columns]


def main():
    # Create the data folder if it does not already exist
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    df = build_dataset(seed=RANDOM_SEED)
    df.to_csv(OUTPUT_PATH, index=False)

    print(f"Saved dataset to: {OUTPUT_PATH}")
    print(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns")
    print(f"Columns: {list(df.columns)}")
    print("\nMissing values per column:")
    print(df.isna().sum())
    print("\nFirst 10 rows:")
    print(df.head(10).to_string(index=False))
    print("\nNumeric summary (original units):")
    print(df.describe().round(2).to_string())
    print("\nPackage type counts:")
    print(df["package_type"].value_counts().to_string())


if __name__ == "__main__":
    main()
