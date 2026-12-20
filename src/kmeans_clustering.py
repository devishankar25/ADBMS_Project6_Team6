"""
Phase 3: Manual K-Means Clustering (NumPy Implementation)
ADBMS Project 6 - Team 6

Note:
    scikit-learn is intentionally NOT imported because sklearn.cluster is
    blocked by Windows Application Control on this machine. Instead, K-Means
    (with K-means++ initialization) is implemented directly with NumPy so
    every step is transparent and easy to explain in viva.

Inputs:
    data/telecom_customers_scaled.csv   (6 standardized numerical features)
    data/customer_ids.csv               (customer_id in matching row order)
    data/telecom_customers.csv          (original units, used ONLY for profiling)

Outputs:
    outputs/kmeans_assignments.csv
    outputs/kmeans_cluster_profiles.csv
    outputs/kmeans_elbow_values.csv
    outputs/kmeans_elbow.png
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

# Use a non-interactive backend so saving PNG files works smoothly on Windows
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# Paths relative to project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCALED_PATH = PROJECT_ROOT / "data" / "telecom_customers_scaled.csv"
IDS_PATH = PROJECT_ROOT / "data" / "customer_ids.csv"
RAW_PATH = PROJECT_ROOT / "data" / "telecom_customers.csv"

OUTPUT_DIR = PROJECT_ROOT / "outputs"
ASSIGNMENTS_PATH = OUTPUT_DIR / "kmeans_assignments.csv"
PROFILES_PATH = OUTPUT_DIR / "kmeans_cluster_profiles.csv"
ELBOW_CSV_PATH = OUTPUT_DIR / "kmeans_elbow_values.csv"
ELBOW_PLOT_PATH = OUTPUT_DIR / "kmeans_elbow.png"

# Clustering configuration
NUMERIC_FEATURES = [
    "tenure_months",
    "monthly_revenue",
    "avg_call_minutes",
    "data_usage_gb",
    "sms_count",
    "support_calls",
]
RANDOM_SEED = 42
SELECTED_K = 5
MAX_ITER = 300
ELBOW_K_RANGE = range(2, 9)  # Tests K = 2, 3, 4, 5, 6, 7, 8


def compute_euclidean_distances(X, centroids):
    """
    Compute the Euclidean distance from every customer row to every centroid.

    Returns a 2D array of shape (n_samples, k), where entry [i, j] is the
    distance between customer i and centroid j.
    """
    # X[:, None, :] has shape (n_samples, 1, n_features)
    # centroids[None, :, :] has shape (1, k, n_features)
    diff = X[:, None, :] - centroids[None, :, :]
    return np.linalg.norm(diff, axis=2)


def kmeans_plus_plus_init(X, k, rng):
    """
    Select k starting centroids using the K-means++ method.

    Idea:
        1. Pick the first centroid randomly from the customers.
        2. For each remaining centroid, measure each point's squared distance
           to the nearest centroid already chosen.
        3. Pick the next centroid with probability proportional to that
           squared distance so initial centroids start well spread out.
    """
    n_samples, n_features = X.shape
    centroids = np.empty((k, n_features), dtype=float)

    # First centroid: uniform random pick
    first_index = rng.integers(0, n_samples)
    centroids[0] = X[first_index]

    # Remaining k - 1 centroids
    for c in range(1, k):
        distances = compute_euclidean_distances(X, centroids[:c])
        min_sq_distances = np.min(distances, axis=1) ** 2
        total = min_sq_distances.sum()

        if total == 0:
            # Fallback if all points are identical
            next_index = rng.integers(0, n_samples)
        else:
            probabilities = min_sq_distances / total
            next_index = rng.choice(n_samples, p=probabilities)

        centroids[c] = X[next_index]

    return centroids


def calculate_sse(X, labels, centroids):
    """
    Calculate SSE (Sum of Squared Errors), also called inertia.

    SSE = sum over all points of ||point - assigned_centroid||^2
    Lower SSE means points sit closer to their cluster centers.
    """
    assigned_centroids = centroids[labels]
    return float(np.sum((X - assigned_centroids) ** 2))


def run_kmeans(X, k, seed=RANDOM_SEED, max_iter=MAX_ITER):
    """
    Run manual K-Means clustering on standardized numeric array X.

    Returns:
        labels          : integer cluster ID (0 to k-1) for each row
        centroids       : final centroid coordinates in scaled space
        sse             : final SSE (inertia)
        iterations_run  : number of iterations executed until stopping
    """
    rng = np.random.default_rng(seed)

    # Step 1: Initialize k centroids with K-means++
    centroids = kmeans_plus_plus_init(X, k, rng)
    prev_labels = None
    iterations_run = 0

    for iteration in range(1, max_iter + 1):
        iterations_run = iteration

        # Step 2: Assignment step - assign each customer to the nearest centroid
        distances = compute_euclidean_distances(X, centroids)
        labels = np.argmin(distances, axis=1)

        # Step 3: Convergence check - stop if no customer changed cluster
        if prev_labels is not None and np.array_equal(labels, prev_labels):
            break

        prev_labels = labels.copy()

        # Step 4: Update step - move each centroid to the mean of its assigned points
        new_centroids = centroids.copy()
        for cluster_id in range(k):
            members = X[labels == cluster_id]
            if len(members) > 0:
                new_centroids[cluster_id] = members.mean(axis=0)
            else:
                # Rare edge case: if a cluster becomes empty, place its centroid
                # at the point farthest from its nearest current centroid.
                nearest_dist = np.min(distances, axis=1)
                farthest_idx = int(np.argmax(nearest_dist))
                new_centroids[cluster_id] = X[farthest_idx]

        centroids = new_centroids

    # Step 5: Compute final SSE (inertia) using the final centroids and labels
    final_distances = compute_euclidean_distances(X, centroids)
    final_labels = np.argmin(final_distances, axis=1)
    sse = calculate_sse(X, final_labels, centroids)

    return final_labels, centroids, sse, iterations_run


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
        # Compute mean of each usage feature in original units
        for col in NUMERIC_FEATURES:
            row[f"{col}_mean"] = round(float(group[col].mean()), 2)

        # Include most common package type for business interpretation only
        # (never used in clustering distances; unsupervised task)
        row["top_package_type"] = group["package_type"].mode().iloc[0]
        profile_rows.append(row)

    return pd.DataFrame(profile_rows)


def save_elbow_plot(elbow_df, selected_k, output_path):
    """Save the K-Means elbow chart (SSE vs K) at 200 dpi."""
    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(
        elbow_df["k"],
        elbow_df["sse"],
        marker="o",
        linewidth=2,
        markersize=7,
        color="#1f77b4",
        label="SSE (Inertia)",
    )

    # Highlight the K value chosen for Phase 3 profiling
    ax.axvline(
        x=selected_k,
        color="#d62728",
        linestyle="--",
        linewidth=1.5,
        label=f"Selected K = {selected_k}",
    )

    # Label each point with its rounded SSE value
    for _, row in elbow_df.iterrows():
        ax.annotate(
            f"{row['sse']:.1f}",
            xy=(row["k"], row["sse"]),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            fontsize=8.5,
        )

    ax.set_title("K-Means Elbow Method (Scaled Telecom Features)", fontsize=13, pad=12)
    ax.set_xlabel("Number of Clusters (K)", fontsize=11)
    ax.set_ylabel("SSE / Inertia (Standardized Units)", fontsize=11)
    ax.set_xticks(list(elbow_df["k"]))
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend()

    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close(fig)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load standardized features and customer IDs (kept separate from distances)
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

    # 3 & 4. Run manual K-Means for K = 5
    labels, _, sse_k5, iterations_k5 = run_kmeans(
        X, k=SELECTED_K, seed=RANDOM_SEED, max_iter=MAX_ITER
    )
    print(f"\n--- K-Means Results (K = {SELECTED_K}, seed = {RANDOM_SEED}) ---")
    print(f"Converged in iterations: {iterations_k5} (max_iter = {MAX_ITER})")
    print(f"Final SSE (Inertia):     {sse_k5:.4f}")

    # 5. Save customer IDs and cluster assignments
    assignments_df = pd.DataFrame(
        {
            "customer_id": ids_df["customer_id"],
            "cluster": labels.astype(int),
        }
    )
    assignments_df.to_csv(ASSIGNMENTS_PATH, index=False)
    print(f"Saved assignments to: {ASSIGNMENTS_PATH}")

    # 6. Show customer counts per cluster
    print("\n--- Customer Counts per Cluster (K = 5) ---")
    counts = assignments_df["cluster"].value_counts().sort_index()
    for cid, cnt in counts.items():
        pct = 100.0 * cnt / len(assignments_df)
        print(f"Cluster {cid}: {cnt:3d} customers ({pct:.2f}%)")

    # 7 & 8. Merge with original dataset and compute/save original-unit profiles
    profiles_df = build_cluster_profiles(assignments_df, raw_df)
    profiles_df.to_csv(PROFILES_PATH, index=False)
    print(f"\nSaved cluster profiles (original units) to: {PROFILES_PATH}")
    print("\n--- Cluster Profiles (Original Units: months, Rs, minutes, GB, counts) ---")
    print(profiles_df.to_string(index=False))

    # 9. Test K from 2 to 8 and save SSE values
    elbow_rows = []
    print("\n--- Elbow Method: Testing K = 2 to 8 ---")
    for k in ELBOW_K_RANGE:
        _, _, sse_k, iters_k = run_kmeans(X, k=k, seed=RANDOM_SEED, max_iter=MAX_ITER)
        elbow_rows.append({"k": int(k), "sse": round(sse_k, 4), "iterations": int(iters_k)})
        print(f"K = {k}: SSE = {sse_k:.4f} (converged in {iters_k} iterations)")

    elbow_df = pd.DataFrame(elbow_rows)
    elbow_df.to_csv(ELBOW_CSV_PATH, index=False)
    print(f"Saved elbow values to: {ELBOW_CSV_PATH}")

    # 10. Generate and save elbow chart
    save_elbow_plot(elbow_df, SELECTED_K, ELBOW_PLOT_PATH)
    print(f"Saved elbow plot to:   {ELBOW_PLOT_PATH}")


if __name__ == "__main__":
    main()
