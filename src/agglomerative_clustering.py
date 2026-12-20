"""
Phase 4: Agglomerative Hierarchical Clustering (Single-Link)
ADBMS Project 6 - Team 6

This script performs bottom-up Agglomerative Hierarchical Clustering using
SciPy with method="single" (nearest-neighbor linkage) and Euclidean distance.

Important Note on Single-Link Chaining Effect:
    In single-link clustering, the distance between two clusters is the
    SHORTEST distance between any single point in one cluster and any single
    point in the other cluster. Because of this, a few intermediate "bridge"
    points can link otherwise separate groups together into one giant cluster
    (a "chain"), while isolated outliers often stay alone in tiny 1-customer
    clusters. This is a known limitation of single-link clustering and is
    clearly documented rather than hidden.

Inputs:
    data/telecom_customers_scaled.csv   (6 standardized numerical features)
    data/customer_ids.csv               (customer_id in matching row order)
    data/telecom_customers.csv          (original units, used ONLY for profiling)

Outputs:
    outputs/agglomerative_dendrogram.png
    outputs/agglomerative_assignments.csv
    outputs/agglomerative_cluster_profiles.csv
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

# Non-interactive backend for clean PNG export on Windows
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy.cluster.hierarchy import linkage, dendrogram, fcluster


# Paths relative to project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCALED_PATH = PROJECT_ROOT / "data" / "telecom_customers_scaled.csv"
IDS_PATH = PROJECT_ROOT / "data" / "customer_ids.csv"
RAW_PATH = PROJECT_ROOT / "data" / "telecom_customers.csv"

OUTPUT_DIR = PROJECT_ROOT / "outputs"
DENDROGRAM_PATH = OUTPUT_DIR / "agglomerative_dendrogram.png"
ASSIGNMENTS_PATH = OUTPUT_DIR / "agglomerative_assignments.csv"
PROFILES_PATH = OUTPUT_DIR / "agglomerative_cluster_profiles.csv"

# Clustering settings
NUMERIC_FEATURES = [
    "tenure_months",
    "monthly_revenue",
    "avg_call_minutes",
    "data_usage_gb",
    "sms_count",
    "support_calls",
]
N_CLUSTERS = 5
LINKAGE_METHOD = "single"
DISTANCE_METRIC = "euclidean"
TRUNCATE_LAST_P = 20  # Keep dendrogram readable by showing the last 20 merged clusters


def save_truncated_dendrogram(Z, n_clusters, output_path):
    """
    Plot and save a readable truncated dendrogram showing the final merges.

    When truncate_mode="lastp" is used, SciPy displays leaf counts inside
    parentheses like "(796)" to show how many customers belong to a branch.
    """
    fig, ax = plt.subplots(figsize=(11, 6))

    dendrogram(
        Z,
        truncate_mode="lastp",
        p=TRUNCATE_LAST_P,
        show_leaf_counts=True,
        leaf_rotation=45,
        leaf_font_size=9,
        show_contracted=True,
        ax=ax,
    )

    # Calculate a horizontal cut line between 5 clusters and 4 clusters
    # Z[-4, 2] merges 5 -> 4 clusters; Z[-5, 2] merges 6 -> 5 clusters
    cut_height = (Z[-n_clusters + 1, 2] + Z[-n_clusters, 2]) / 2.0
    if Z[-n_clusters + 1, 2] > Z[-n_clusters, 2]:
        ax.axhline(
            y=cut_height,
            color="#d62728",
            linestyle="--",
            linewidth=1.5,
            label=f"Cut for {n_clusters} clusters (dist ≈ {cut_height:.2f})",
        )
        ax.legend(loc="upper right", fontsize=9.5)

    ax.set_title(
        f"Agglomerative Single-Link Dendrogram (Last {TRUNCATE_LAST_P} Clusters Shown)",
        fontsize=13,
        pad=12,
    )
    ax.set_xlabel("Cluster Index or (Number of Customers in Merged Branch)", fontsize=11)
    ax.set_ylabel("Euclidean Distance (Single-Link / Nearest Neighbor)", fontsize=11)
    ax.grid(axis="y", linestyle=":", alpha=0.6)

    # Subtle note highlighting single-link chaining behavior
    fig.text(
        0.5,
        0.01,
        "Note: Single-link clustering is prone to the chaining effect—bridge points can merge most customers into one large cluster while outliers form tiny clusters.",
        ha="center",
        fontsize=8.5,
        color="#444444",
        style="italic",
    )

    plt.tight_layout(rect=[0, 0.035, 1, 1])
    plt.savefig(output_path, dpi=200)
    plt.close(fig)


def build_cluster_profiles(assignments_df, raw_df):
    """
    Merge cluster assignments with the original dataset and compute mean
    customer profiles in original units (months, Rs, minutes, GB, SMS, calls).
    """
    merged = raw_df.merge(assignments_df, on="customer_id", how="inner")
    if len(merged) != len(raw_df):
        raise ValueError(
            f"Merge mismatch: expected {len(raw_df)} rows, got {len(merged)}"
        )

    total_customers = len(merged)
    profile_rows = []

    for cluster_id in sorted(merged["cluster"].unique()):
        group = merged[merged["cluster"] == cluster_id]
        row = {
            "cluster": int(cluster_id),
            "customer_count": int(len(group)),
            "percentage": round(100.0 * len(group) / total_customers, 2),
        }
        for col in NUMERIC_FEATURES:
            row[f"{col}_mean"] = round(float(group[col].mean()), 2)

        # Included for business description only (never used in clustering distances)
        row["top_package_type"] = group["package_type"].mode().iloc[0]
        profile_rows.append(row)

    return pd.DataFrame(profile_rows)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load standardized features, customer IDs, and original raw dataset
    scaled_df = pd.read_csv(SCALED_PATH)
    ids_df = pd.read_csv(IDS_PATH)
    raw_df = pd.read_csv(RAW_PATH)

    if len(scaled_df) != len(ids_df) or len(scaled_df) != len(raw_df):
        raise ValueError("Row counts do not match across scaled, ID, and raw CSV files.")

    # 2. Confirm exact six standardized numerical features are used
    if list(scaled_df.columns) != NUMERIC_FEATURES:
        raise ValueError(f"Unexpected scaled columns: {list(scaled_df.columns)}")

    X = scaled_df[NUMERIC_FEATURES].to_numpy(dtype=float)
    print(f"Loaded scaled feature matrix: {X.shape[0]} rows x {X.shape[1]} features")
    print(f"Features used for clustering: {NUMERIC_FEATURES}")
    print("Note: customer_id and package_type are NOT included in distance calculations.")

    # 3. Run bottom-up Agglomerative Clustering with method="single" and Euclidean distance
    # Each customer starts in its own cluster (800 clusters).
    # At each step, the two closest clusters (minimum pairwise distance) are merged.
    print(
        f"\nRunning SciPy linkage(method='{LINKAGE_METHOD}', metric='{DISTANCE_METRIC}')..."
    )
    Z = linkage(X, method=LINKAGE_METHOD, metric=DISTANCE_METRIC)
    print(f"Linkage matrix shape: {Z.shape} (799 merges for 800 customers)")

    # Print the final 8 merges to make the hierarchical structure easy to inspect
    print("\n--- Final 8 Merges (Single-Link) ---")
    print("Merge# | Dist   | Combined Cluster Size")
    for idx in range(len(Z) - 8, len(Z)):
        merge_num = idx + 1
        dist = Z[idx, 2]
        size = int(Z[idx, 3])
        print(f"{merge_num:6d} | {dist:6.4f} | {size}")

    # 4. Save readable truncated dendrogram
    save_truncated_dendrogram(Z, N_CLUSTERS, DENDROGRAM_PATH)
    print(f"\nSaved truncated dendrogram to: {DENDROGRAM_PATH}")

    # 5. Cut the dendrogram into 5 clusters using fcluster
    # Note: fcluster returns 1-based cluster labels (1, 2, 3, 4, 5)
    labels = fcluster(Z, t=N_CLUSTERS, criterion="maxclust")

    # 6. Save customer IDs and cluster assignments
    assignments_df = pd.DataFrame(
        {
            "customer_id": ids_df["customer_id"],
            "cluster": labels.astype(int),
        }
    )
    assignments_df.to_csv(ASSIGNMENTS_PATH, index=False)
    print(f"Saved assignments to: {ASSIGNMENTS_PATH}")

    # Show cluster sizes and check chaining effect
    print(f"\n--- Customer Counts per Cluster (Single-Link, K = {N_CLUSTERS}) ---")
    counts = assignments_df["cluster"].value_counts().sort_index()
    for cid, cnt in counts.items():
        pct = 100.0 * cnt / len(assignments_df)
        print(f"Cluster {cid}: {cnt:3d} customers ({pct:.2f}%)")

    largest_count = int(counts.max())
    smallest_count = int(counts.min())
    largest_pct = 100.0 * largest_count / len(assignments_df)
    print(
        f"\nChaining Check: Largest cluster holds {largest_count} customers ({largest_pct:.2f}%), "
        f"while the smallest holds {smallest_count} customer(s). "
        "Highly imbalanced cluster sizes are the classic single-link chaining effect."
    )

    # 7 & 8. Merge with original dataset and save profiles in original units
    profiles_df = build_cluster_profiles(assignments_df, raw_df)
    profiles_df.to_csv(PROFILES_PATH, index=False)
    print(f"\nSaved cluster profiles (original units) to: {PROFILES_PATH}")
    print("\n--- Cluster Profiles (Original Units: months, Rs, minutes, GB, counts) ---")
    print(profiles_df.to_string(index=False))


if __name__ == "__main__":
    main()
