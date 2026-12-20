"""
Phase 2: Data Preprocessing and Feature Scaling
ADBMS Project 6 - Team 6

This script loads the raw synthetic telecom dataset, runs basic quality checks,
profiles raw feature scale differences, applies StandardScaler-equivalent
z-score standardization using pandas/NumPy (ddof=0), and saves the scaled
matrix and customer IDs separately.

Note:
    sklearn.preprocessing is intentionally not imported because Windows
    Application Control blocked one of its compiled DLLs in this environment.
    Using (value - mean) / std(ddof=0) produces the exact same result as
    sklearn's StandardScaler.

Inputs:
    data/telecom_customers.csv

Outputs:
    data/telecom_customers_scaled.csv   (6 scaled numerical features only)
    data/customer_ids.csv               (customer_id preserved in matching row order)
"""

from pathlib import Path
import numpy as np
import pandas as pd


# Build paths relative to the project root folder
PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_PATH = PROJECT_ROOT / "data" / "telecom_customers.csv"
SCALED_OUTPUT_PATH = PROJECT_ROOT / "data" / "telecom_customers_scaled.csv"
IDS_OUTPUT_PATH = PROJECT_ROOT / "data" / "customer_ids.csv"

# Columns excluded from clustering distance calculations:
# - customer_id: unique text identifier (would add meaningless noise)
# - package_type: categorical text label (saved in raw CSV for later profiling)
EXCLUDED_COLUMNS = ["customer_id", "package_type"]

# Six numerical features used for clustering
NUMERIC_FEATURES = [
    "tenure_months",
    "monthly_revenue",
    "avg_call_minutes",
    "data_usage_gb",
    "sms_count",
    "support_calls",
]


def main():
    # Step 1: Load the original raw dataset (read-only; never overwritten)
    df = pd.read_csv(INPUT_PATH)
    print(f"Loaded dataset from: {INPUT_PATH}")
    print(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns")
    print(f"Columns: {list(df.columns)}")

    # Step 2: Check missing values and duplicate rows
    print("\n--- Data Quality Checks ---")
    missing_counts = df.isna().sum()
    print("Missing values per column:")
    print(missing_counts.to_string())
    print(f"Total missing values: {int(missing_counts.sum())}")

    duplicate_rows = int(df.duplicated().sum())
    duplicate_ids = int(df["customer_id"].duplicated().sum())
    print(f"Duplicate full rows: {duplicate_rows}")
    print(f"Duplicate customer_id values: {duplicate_ids}")

    # Step 3 & 4: Exclude customer_id and package_type; select 6 numerical features
    print(f"\nExcluded from clustering features: {EXCLUDED_COLUMNS}")
    print(f"Selected numerical features ({len(NUMERIC_FEATURES)}): {NUMERIC_FEATURES}")
    X_raw = df[NUMERIC_FEATURES].copy()

    # Step 5: Profile descriptive statistics and raw scale differences BEFORE scaling
    print("\n--- Descriptive Statistics BEFORE Scaling (Original Units) ---")
    print(X_raw.describe().round(2).to_string())

    raw_scale_summary = pd.DataFrame(
        {
            "min": X_raw.min(),
            "max": X_raw.max(),
            "range (max-min)": X_raw.max() - X_raw.min(),
            "mean": X_raw.mean(),
            "std (ddof=0)": X_raw.std(ddof=0),
        }
    )
    print("\n--- Raw Feature Scale Differences BEFORE Scaling ---")
    print(raw_scale_summary.round(2).to_string())

    largest_range_feature = raw_scale_summary["range (max-min)"].idxmax()
    smallest_range_feature = raw_scale_summary["range (max-min)"].idxmin()
    range_ratio = (
        raw_scale_summary.loc[largest_range_feature, "range (max-min)"]
        / raw_scale_summary.loc[smallest_range_feature, "range (max-min)"]
    )
    print(
        f"\nWhy scaling is needed: '{largest_range_feature}' has a range "
        f"{range_ratio:.1f}x larger than '{smallest_range_feature}'. "
        "Without StandardScaler, large-scale features would dominate Euclidean distance."
    )

    # Step 6: Apply StandardScaler-equivalent z-score standardization using pandas/NumPy
    # Formula: z = (value - mean) / population_std, using ddof=0 to match StandardScaler
    means = X_raw.mean()
    stds = X_raw.std(ddof=0)
    if (stds == 0).any():
        zero_cols = list(stds[stds == 0].index)
        raise ValueError(f"Cannot standardize constant feature(s) with std=0: {zero_cols}")

    X_scaled = (X_raw - means) / stds

    # Step 7 & 8: Save scaled features and customer_id separately (matching row order)
    SCALED_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    X_scaled.to_csv(SCALED_OUTPUT_PATH, index=False)

    customer_ids = df[["customer_id"]].copy()
    customer_ids.to_csv(IDS_OUTPUT_PATH, index=False)

    print(f"\nSaved scaled features to: {SCALED_OUTPUT_PATH}")
    print(f"Saved customer IDs to:    {IDS_OUTPUT_PATH}")

    # Step 9: Verify scaled features have mean ~ 0 and standard deviation ~ 1
    # StandardScaler uses population std (ddof=0) internally
    scaled_means = X_scaled.mean()
    scaled_stds_pop = X_scaled.std(ddof=0)
    scaled_stds_sample = X_scaled.std(ddof=1)

    verification_table = pd.DataFrame(
        {
            "mean": scaled_means,
            "std (ddof=0)": scaled_stds_pop,
            "std (ddof=1)": scaled_stds_sample,
            "min": X_scaled.min(),
            "max": X_scaled.max(),
        }
    )
    print("\n--- Verification AFTER Scaling (Z-Score Standardization, ddof=0) ---")
    print(verification_table.round(6).to_string())

    mean_ok = bool(np.allclose(scaled_means.values, 0.0, atol=1e-10))
    std_ok = bool(np.allclose(scaled_stds_pop.values, 1.0, atol=1e-10))
    no_nulls_scaled = int(X_scaled.isna().sum().sum()) == 0
    row_match = len(X_scaled) == len(customer_ids) == len(df)
    print("\n--- Automated Checks ---")
    print(f"Scaled row count matches original (800) & IDs: {row_match} ({len(X_scaled)} rows)")
    print(f"Only 6 numeric columns in scaled CSV:          {list(X_scaled.columns) == NUMERIC_FEATURES}")
    print(f"No missing values in scaled data:              {no_nulls_scaled}")
    print(f"All feature means approx 0 (atol=1e-10):       {mean_ok}")
    print(f"All feature stds (ddof=0) approx 1 (1e-10):    {std_ok}")

    # Step 10: Preview both saved files
    print("\n--- Preview: First 5 rows of customer_ids.csv ---")
    print(customer_ids.head(5).to_string(index=False))

    print("\n--- Preview: First 5 rows of telecom_customers_scaled.csv ---")
    print(X_scaled.head(5).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
