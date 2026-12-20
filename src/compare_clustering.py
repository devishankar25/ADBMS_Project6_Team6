"""
Phase 6: Clustering Comparison and Visualization
ADBMS Project 6 - Team 6

This script compares the three completed unsupervised clustering methods on
the same 800 telecom customers using the six standardized numerical features:
    1. K-Means (Manual NumPy, K = 5)
    2. Agglomerative Hierarchical Clustering (SciPy, method="single", K = 5)
    3. Divisive Hierarchical Clustering (Top-Down Bisecting K-Means, K = 5)

Important Notes:
    - scikit-learn is intentionally NOT imported (blocked by Windows
      Application Control on this machine).
    - PCA is computed with NumPy SVD and is used ONLY for 2D visualization.
      All clustering distances and SSE values use the full 6D standardized data.
    - No accuracy or confusion matrix is computed (unsupervised task).
    - No ground truth or causation is claimed.
    - Customer profiles are described in ORIGINAL units (months, Rs, minutes, GB).

Outputs:
    outputs/clustering_comparison.csv
    outputs/kmeans_pca.png
    outputs/agglomerative_pca.png
    outputs/divisive_pca.png
    outputs/cluster_size_comparison.png
    outputs/sse_comparison.png
    outputs/clustering_comparison_summary.txt
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

# Non-interactive backend for clean PNG export on Windows
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# Paths relative to project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

SCALED_PATH = DATA_DIR / "telecom_customers_scaled.csv"
IDS_PATH = DATA_DIR / "customer_ids.csv"
RAW_PATH = DATA_DIR / "telecom_customers.csv"

KMEANS_ASSIGN_PATH = OUTPUT_DIR / "kmeans_assignments.csv"
AGGLO_ASSIGN_PATH = OUTPUT_DIR / "agglomerative_assignments.csv"
DIVISIVE_ASSIGN_PATH = OUTPUT_DIR / "divisive_assignments.csv"

KMEANS_PROFILE_PATH = OUTPUT_DIR / "kmeans_cluster_profiles.csv"
AGGLO_PROFILE_PATH = OUTPUT_DIR / "agglomerative_cluster_profiles.csv"
DIVISIVE_PROFILE_PATH = OUTPUT_DIR / "divisive_cluster_profiles.csv"
DIVISIVE_HISTORY_PATH = OUTPUT_DIR / "divisive_split_history.csv"

COMPARISON_CSV_PATH = OUTPUT_DIR / "clustering_comparison.csv"
KMEANS_PCA_PATH = OUTPUT_DIR / "kmeans_pca.png"
AGGLO_PCA_PATH = OUTPUT_DIR / "agglomerative_pca.png"
DIVISIVE_PCA_PATH = OUTPUT_DIR / "divisive_pca.png"
SIZE_COMPARE_PATH = OUTPUT_DIR / "cluster_size_comparison.png"
SSE_COMPARE_PATH = OUTPUT_DIR / "sse_comparison.png"
SUMMARY_TXT_PATH = OUTPUT_DIR / "clustering_comparison_summary.txt"

NUMERIC_FEATURES = [
    "tenure_months",
    "monthly_revenue",
    "avg_call_minutes",
    "data_usage_gb",
    "sms_count",
    "support_calls",
]
EXPECTED_ROWS = 800

# Consistent color palette for up to 5 clusters per method
CLUSTER_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]


def verify_and_align_assignments(base_ids_df, assign_path, method_name):
    """
    Verify an assignment CSV has 800 unique matching customer IDs and align
    its cluster column to the exact row order of base_ids_df.
    """
    df = pd.read_csv(assign_path)

    if len(df) != EXPECTED_ROWS:
        raise ValueError(f"{method_name}: expected {EXPECTED_ROWS} rows, got {len(df)}")
    if list(df.columns) != ["customer_id", "cluster"]:
        raise ValueError(f"{method_name}: unexpected columns {list(df.columns)}")
    if df.isna().any().any():
        raise ValueError(f"{method_name}: missing values found in assignment CSV")
    if df["customer_id"].nunique() != EXPECTED_ROWS:
        raise ValueError(f"{method_name}: duplicate customer_id values found")

    # Merge on customer_id in the exact order of customer_ids.csv
    aligned = base_ids_df.merge(df, on="customer_id", how="left")
    if aligned["cluster"].isna().any():
        raise ValueError(f"{method_name}: customer_id mismatch with customer_ids.csv")

    print(
        f"Verified {method_name}: {len(aligned)} customers, "
        f"{aligned['cluster'].nunique()} clusters, IDs matched."
    )
    return aligned["cluster"].to_numpy(dtype=int)


def compute_total_sse(X, labels):
    """
    Compute total within-cluster SSE in the 6D standardized feature space.

    SSE = sum over each cluster of sum(||point - cluster_mean||^2)
    """
    total_sse = 0.0
    for cid in np.unique(labels):
        members = X[labels == cid]
        center = members.mean(axis=0)
        total_sse += float(np.sum((members - center) ** 2))
    return total_sse


def compute_pca_2d_svd(X):
    """
    Compute a 2D PCA projection using NumPy SVD ONLY (no sklearn).

    PCA finds the two perpendicular directions (PC1 and PC2) that capture
    the most variance in the 6 standardized features. Used ONLY for 2D plots.
    """
    # Center each column around zero (standardized features are already ~0 mean)
    X_centered = X - X.mean(axis=0)

    # Singular Value Decomposition: X_centered = U @ diag(S) @ Vt
    _, singular_values, vt = np.linalg.svd(X_centered, full_matrices=False)

    # Project onto the first two principal components
    components_2d = vt[:2]
    X_pca_2d = X_centered @ components_2d.T

    # Fraction of total variance captured by each principal component
    variances = singular_values ** 2
    explained_ratio = variances / variances.sum()

    return X_pca_2d, explained_ratio[:2]


def summarize_method(method_name, X, labels, baseline_sse):
    """Calculate comparison metrics for one clustering method."""
    unique_ids, counts = np.unique(labels, return_counts=True)
    total_n = len(labels)
    total_sse = compute_total_sse(X, labels)
    reduction_pct = 100.0 * (baseline_sse - total_sse) / baseline_sse

    sizes_text = ", ".join(f"{int(c)}:{int(n)}" for c, n in zip(unique_ids, counts))
    pcts_text = ", ".join(
        f"{int(c)}:{100.0 * int(n) / total_n:.1f}%" for c, n in zip(unique_ids, counts)
    )

    return {
        "method": method_name,
        "num_clusters": int(len(unique_ids)),
        "total_sse": round(total_sse, 4),
        "sse_reduction_pct": round(reduction_pct, 2),
        "min_cluster_size": int(counts.min()),
        "max_cluster_size": int(counts.max()),
        "cluster_sizes": sizes_text,
        "cluster_percentages": pcts_text,
    }


def save_pca_scatter(X_pca, explained_ratio, labels, method_title, output_path, xlim, ylim):
    """Create and save a 2D PCA scatter plot colored by cluster at 200 dpi."""
    fig, ax = plt.subplots(figsize=(8.6, 6.2))
    unique_ids = np.sort(np.unique(labels))

    for i, cid in enumerate(unique_ids):
        mask = labels == cid
        count = int(mask.sum())
        pct = 100.0 * count / len(labels)
        color = CLUSTER_COLORS[i % len(CLUSTER_COLORS)]
        ax.scatter(
            X_pca[mask, 0],
            X_pca[mask, 1],
            s=32,
            alpha=0.78,
            color=color,
            edgecolors="white",
            linewidths=0.35,
            label=f"Cluster {int(cid)} (n={count}, {pct:.1f}%)",
        )

    pc1_pct = 100.0 * explained_ratio[0]
    pc2_pct = 100.0 * explained_ratio[1]
    total_pct = pc1_pct + pc2_pct

    ax.set_title(
        f"{method_title} — 2D PCA Projection",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )
    ax.set_xlabel(f"PC1 ({pc1_pct:.1f}% variance explained)", fontsize=11)
    ax.set_ylabel(f"PC2 ({pc2_pct:.1f}% variance explained)", fontsize=11)
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.grid(True, linestyle=":", alpha=0.55)
    ax.legend(title="Assigned Clusters", fontsize=8.8, title_fontsize=9.3, loc="best")

    fig.text(
        0.5,
        0.01,
        f"PCA (NumPy SVD) captures {total_pct:.1f}% of variance and is for 2D visualization ONLY. "
        "All clustering distances and SSE used the 6 standardized features.",
        ha="center",
        fontsize=8.3,
        color="#444444",
        style="italic",
    )

    plt.tight_layout(rect=[0, 0.035, 1, 1])
    plt.savefig(output_path, dpi=200)
    plt.close(fig)


def save_cluster_size_comparison(methods_labels, output_path):
    """Side-by-side bar charts comparing cluster sizes across all three methods."""
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 5.2), sharey=True)

    for ax, (method_name, labels) in zip(axes, methods_labels):
        unique_ids, counts = np.unique(labels, return_counts=True)
        bar_labels = [f"C{int(c)}" for c in unique_ids]
        colors = [CLUSTER_COLORS[i % len(CLUSTER_COLORS)] for i in range(len(unique_ids))]

        bars = ax.bar(bar_labels, counts, color=colors, edgecolor="#333333", linewidth=0.6)
        ax.set_title(method_name, fontsize=11.5, fontweight="bold", pad=10)
        ax.set_xlabel("Cluster ID", fontsize=10)
        ax.grid(axis="y", linestyle=":", alpha=0.6)

        for bar, cnt in zip(bars, counts):
            pct = 100.0 * cnt / len(labels)
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                cnt + 14,
                f"{int(cnt)}\n({pct:.1f}%)",
                ha="center",
                va="bottom",
                fontsize=7.8,
            )

    axes[0].set_ylabel("Number of Customers", fontsize=11)
    axes[0].set_ylim(0, 910)

    fig.suptitle(
        "Cluster Size Distribution Comparison (800 Customers, K = 5)",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(output_path, dpi=200)
    plt.close(fig)


def save_sse_comparison(comparison_df, baseline_sse, output_path):
    """Bar chart comparing total within-cluster SSE across all three methods."""
    fig, ax = plt.subplots(figsize=(8.6, 5.4))
    methods = comparison_df["method"].tolist()
    sse_values = comparison_df["total_sse"].tolist()
    colors = ["#1f77b4", "#d62728", "#2ca02c"]

    bars = ax.bar(methods, sse_values, color=colors, width=0.55, edgecolor="#333333", linewidth=0.7)

    # Reference line showing SSE when all 800 standardized customers sit in 1 cluster
    ax.axhline(
        y=baseline_sse,
        color="#555555",
        linestyle="--",
        linewidth=1.4,
        label=f"1-Cluster Baseline SSE = {baseline_sse:.0f}",
    )

    for bar, val, red_pct in zip(bars, sse_values, comparison_df["sse_reduction_pct"]):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 80,
            f"{val:.2f}\n({red_pct:.1f}% below baseline)",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
        )

    ax.set_title(
        "Total Within-Cluster SSE Comparison (Standardized 6D Features, K = 5)",
        fontsize=12.5,
        fontweight="bold",
        pad=12,
    )
    ax.set_ylabel("Total Within-Cluster SSE (Lower = Tighter Clusters)", fontsize=10.5)
    ax.set_ylim(0, baseline_sse * 1.15)
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    ax.legend(loc="upper right", fontsize=9)

    fig.text(
        0.5,
        0.01,
        "Note: Lower SSE indicates tighter clusters around centroids, but SSE alone does not guarantee the most useful segmentation.",
        ha="center",
        fontsize=8.3,
        color="#444444",
        style="italic",
    )

    plt.tight_layout(rect=[0, 0.035, 1, 1])
    plt.savefig(output_path, dpi=200)
    plt.close(fig)


def format_profiles_text(profile_df, id_prefix="Cluster"):
    """Format cluster profiles in ORIGINAL units as readable text lines."""
    lines = []
    for _, row in profile_df.iterrows():
        lines.append(
            f"  - {id_prefix} {int(row['cluster'])}: {int(row['customer_count'])} customers "
            f"({row['percentage']:.2f}%) | Avg tenure: {row['tenure_months_mean']:.1f} mo | "
            f"Revenue: Rs {row['monthly_revenue_mean']:.2f} | Calls: {row['avg_call_minutes_mean']:.1f} min | "
            f"Data: {row['data_usage_gb_mean']:.2f} GB | SMS: {row['sms_count_mean']:.1f} | "
            f"Support calls: {row['support_calls_mean']:.2f} | Top package: {row['top_package_type']}"
        )
    return "\n".join(lines)


def write_summary_text(
    comparison_df,
    baseline_sse,
    explained_ratio,
    kmeans_profiles,
    agglo_profiles,
    divisive_profiles,
    divisive_history,
    output_path,
):
    """Write a concise, beginner-friendly comparison summary text file."""
    km_row = comparison_df.loc[comparison_df["method"] == "K-Means"].iloc[0]
    ag_row = comparison_df.loc[comparison_df["method"] == "Agglomerative (Single-Link)"].iloc[0]
    dv_row = comparison_df.loc[comparison_df["method"] == "Divisive (Bisecting K-Means)"].iloc[0]

    pc1_pct = 100.0 * explained_ratio[0]
    pc2_pct = 100.0 * explained_ratio[1]
    pca_total_pct = pc1_pct + pc2_pct

    split_lines = []
    for _, s in divisive_history.iterrows():
        split_lines.append(
            f"  - Split {int(s['split_step'])}: Node {int(s['parent_node'])} "
            f"(n={int(s['parent_size'])}, SSE={s['parent_sse']:.2f}) -> "
            f"Node {int(s['child_left_node'])} (n={int(s['child_left_size'])}) + "
            f"Node {int(s['child_right_node'])} (n={int(s['child_right_size'])}) "
            f"| Total SSE after = {s['total_sse_after_split']:.2f}"
        )

    summary = f"""ADBMS Project 6 - Telecom Customer Segmentation
Phase 6: Clustering Comparison Summary (Unsupervised Analysis)
================================================================

SCOPE AND IMPORTANT RULES
- Customers analyzed: 800 synthetic telecom customers (no PII).
- Clustering features (6 standardized numeric features, ddof=0):
  tenure_months, monthly_revenue, avg_call_minutes, data_usage_gb,
  sms_count, support_calls.
- Excluded from distance and SSE calculations: customer_id and package_type.
- 1-Cluster Baseline SSE (all 800 standardized rows together): {baseline_sse:.4f}.
- PCA (NumPy SVD) captures {pca_total_pct:.1f}% of variance (PC1: {pc1_pct:.1f}%, PC2: {pc2_pct:.1f}%)
  and is used ONLY for 2D scatter plot visualization.
- This is an UNSUPERVISED project: no accuracy or confusion matrix is computed,
  and no ground truth or causation is claimed.
- All customer profiles below are reported in ORIGINAL units
  (months, Rs, minutes, GB, SMS count, support call count).

COMPARISON METRICS (K = 5)
----------------------------------------------------------------
1. K-Means (Manual NumPy, K-means++):
   - Clusters: {int(km_row['num_clusters'])} | Total SSE: {km_row['total_sse']:.4f} ({km_row['sse_reduction_pct']:.2f}% below baseline)
   - Cluster size range: min = {int(km_row['min_cluster_size'])}, max = {int(km_row['max_cluster_size'])}
   - Sizes: {km_row['cluster_sizes']}

2. Agglomerative (SciPy Single-Link):
   - Clusters: {int(ag_row['num_clusters'])} | Total SSE: {ag_row['total_sse']:.4f} ({ag_row['sse_reduction_pct']:.2f}% below baseline)
   - Cluster size range: min = {int(ag_row['min_cluster_size'])}, max = {int(ag_row['max_cluster_size'])}
   - Sizes: {ag_row['cluster_sizes']}

3. Divisive (Top-Down Bisecting K-Means):
   - Clusters: {int(dv_row['num_clusters'])} | Total SSE: {dv_row['total_sse']:.4f} ({dv_row['sse_reduction_pct']:.2f}% below baseline)
   - Cluster size range: min = {int(dv_row['min_cluster_size'])}, max = {int(dv_row['max_cluster_size'])}
   - Sizes: {dv_row['cluster_sizes']}

1. K-MEANS CLUSTERING
----------------------------------------------------------------
How it works:
  K-Means picks 5 starting centers using K-means++, assigns every customer to
  the nearest center (Euclidean distance), recomputes each center as the mean
  of its members, and repeats until assignments stop changing.

Observed result (original units):
{format_profiles_text(kmeans_profiles)}

Strengths:
  - Simple, fast, and achieves the lowest SSE ({km_row['total_sse']:.2f}) among the three methods.
  - Produces well-balanced major customer segments that are easy to explain
    to business teams (plus a small 12-customer extreme heavy-usage group).
Limitations:
  - Requires choosing K in advance and assumes roughly spherical clusters.
  - Sensitive to outliers and starting centroids (mitigated with K-means++).

2. AGGLOMERATIVE CLUSTERING (SINGLE-LINK)
----------------------------------------------------------------
How it works:
  Starts with all 800 customers in 800 individual clusters and repeatedly merges
  the two closest clusters. With method="single", cluster distance is the
  SHORTEST distance between any single point in one cluster and any point in
  the other. The dendrogram is then cut into 5 clusters.

Observed result and chaining effect (original units):
{format_profiles_text(agglo_profiles)}

Strengths:
  - Builds a full merge hierarchy (dendrogram) and does not need K upfront.
  - Clearly isolates rare, extreme-usage customers (Clusters 2 to 5 hold only
    1, 2, 9, and 1 customers).
Limitations:
  - Strong chaining effect: bridge points linked 787 of 800 customers (98.38%)
    into Cluster 1, leaving its SSE very high ({ag_row['total_sse']:.2f}).
  - Imbalanced segments make it poorly suited for general customer targeting.

3. DIVISIVE HIERARCHICAL CLUSTERING (TOP-DOWN)
----------------------------------------------------------------
How it works:
  Starts with all 800 customers in 1 root cluster (SSE = {baseline_sse:.2f}).
  At each step, it selects the active cluster with the highest SSE and splits
  it into two subclusters using manual NumPy K-Means (K = 2, seed = 42).

Split log summary:
{chr(10).join(split_lines)}

Observed result (original units):
{format_profiles_text(divisive_profiles)}

Strengths:
  - Produces an interpretable top-down tree showing exactly which large or
    diverse group was split at each step.
  - Produces balanced, actionable segments very close to K-Means (SSE = {dv_row['total_sse']:.2f}).
Limitations:
  - Greedy: early splits are permanent and cannot be undone later, which is why
    its SSE ({dv_row['total_sse']:.2f}) is slightly higher than flat K-Means ({km_row['total_sse']:.2f}).
  - Still relies on K-Means (K = 2) inside each split.

WHY SSE ALONE CANNOT DETERMINE THE BEST ALGORITHM
----------------------------------------------------------------
- SSE measures how tightly points sit around their cluster mean (centroid).
  Because K-Means and Divisive explicitly minimize squared distance to means,
  they naturally score much lower on SSE than Single-Link.
- Single-Link optimizes nearest-neighbor distance (not centroid distance), so
  its chaining effect keeps 787 customers in one wide cluster with a very high
  SSE ({ag_row['total_sse']:.2f}). Even so, Single-Link can still be useful when
  the goal is spotting isolated outlier customers rather than balanced groups.
- Adding more clusters (larger K) always lowers SSE—even if extra splits add
  little business value.
- Therefore, evaluating clustering requires combining SSE with cluster-size
  balance, visual inspection (dendrogram/tree/PCA plots), and how clearly the
  segments make sense in original units (Rs, minutes, GB, months).
"""
    output_path.write_text(summary.strip() + "\n", encoding="utf-8")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load datasets and profile tables
    scaled_df = pd.read_csv(SCALED_PATH)
    ids_df = pd.read_csv(IDS_PATH)
    raw_df = pd.read_csv(RAW_PATH)

    kmeans_profiles = pd.read_csv(KMEANS_PROFILE_PATH)
    agglo_profiles = pd.read_csv(AGGLO_PROFILE_PATH)
    divisive_profiles = pd.read_csv(DIVISIVE_PROFILE_PATH)
    divisive_history = pd.read_csv(DIVISIVE_HISTORY_PATH)

    if len(scaled_df) != EXPECTED_ROWS or len(ids_df) != EXPECTED_ROWS or len(raw_df) != EXPECTED_ROWS:
        raise ValueError("Base CSV files do not all contain 800 rows.")
    if list(scaled_df.columns) != NUMERIC_FEATURES:
        raise ValueError(f"Unexpected scaled feature columns: {list(scaled_df.columns)}")
    if not (ids_df["customer_id"] == raw_df["customer_id"]).all():
        raise ValueError("customer_ids.csv does not align with telecom_customers.csv")

    X = scaled_df[NUMERIC_FEATURES].to_numpy(dtype=float)
    baseline_sse = float(np.sum((X - X.mean(axis=0)) ** 2))
    print(f"Loaded standardized matrix: {X.shape[0]} rows x {X.shape[1]} features")
    print(f"1-Cluster baseline SSE (all 800 rows): {baseline_sse:.4f}")

    # 2. Verify and align all three assignment CSVs
    print("\n--- Verifying Customer IDs Across All 3 Methods ---")
    kmeans_labels = verify_and_align_assignments(ids_df, KMEANS_ASSIGN_PATH, "K-Means")
    agglo_labels = verify_and_align_assignments(ids_df, AGGLO_ASSIGN_PATH, "Agglomerative (Single-Link)")
    divisive_labels = verify_and_align_assignments(ids_df, DIVISIVE_ASSIGN_PATH, "Divisive (Bisecting K-Means)")

    methods_labels = [
        ("K-Means", kmeans_labels),
        ("Agglomerative (Single-Link)", agglo_labels),
        ("Divisive (Bisecting K-Means)", divisive_labels),
    ]

    # 3 & 4. Build and save comparison metrics CSV
    comparison_rows = [
        summarize_method(name, X, labels, baseline_sse) for name, labels in methods_labels
    ]
    comparison_df = pd.DataFrame(comparison_rows)
    comparison_df.to_csv(COMPARISON_CSV_PATH, index=False)
    print(f"\nSaved comparison metrics to: {COMPARISON_CSV_PATH}")
    print("\n--- Clustering Comparison Table ---")
    print(comparison_df.to_string(index=False))

    # 5. Compute PCA 2D projection via NumPy SVD (visualization ONLY)
    X_pca, explained_ratio = compute_pca_2d_svd(X)
    print(
        f"\nPCA (NumPy SVD, for 2D visualization ONLY): "
        f"PC1 = {100.0 * explained_ratio[0]:.2f}%, "
        f"PC2 = {100.0 * explained_ratio[1]:.2f}% "
        f"(Combined = {100.0 * explained_ratio.sum():.2f}%)"
    )

    # Shared axis limits across all 3 PCA plots for easy side-by-side comparison
    pad_x = 0.06 * (X_pca[:, 0].max() - X_pca[:, 0].min())
    pad_y = 0.06 * (X_pca[:, 1].max() - X_pca[:, 1].min())
    xlim = (X_pca[:, 0].min() - pad_x, X_pca[:, 0].max() + pad_x)
    ylim = (X_pca[:, 1].min() - pad_y, X_pca[:, 1].max() + pad_y)

    save_pca_scatter(X_pca, explained_ratio, kmeans_labels, "K-Means (K=5)", KMEANS_PCA_PATH, xlim, ylim)
    save_pca_scatter(X_pca, explained_ratio, agglo_labels, "Agglomerative Single-Link (K=5)", AGGLO_PCA_PATH, xlim, ylim)
    save_pca_scatter(X_pca, explained_ratio, divisive_labels, "Divisive Bisecting K-Means (K=5)", DIVISIVE_PCA_PATH, xlim, ylim)
    print(f"Saved PCA scatter plots to:\n  {KMEANS_PCA_PATH}\n  {AGGLO_PCA_PATH}\n  {DIVISIVE_PCA_PATH}")

    # 6. Cluster size comparison chart
    save_cluster_size_comparison(methods_labels, SIZE_COMPARE_PATH)
    print(f"Saved cluster size comparison chart to: {SIZE_COMPARE_PATH}")

    # 7. SSE comparison chart
    save_sse_comparison(comparison_df, baseline_sse, SSE_COMPARE_PATH)
    print(f"Saved SSE comparison chart to: {SSE_COMPARE_PATH}")

    # 8. Comparison summary text file
    write_summary_text(
        comparison_df=comparison_df,
        baseline_sse=baseline_sse,
        explained_ratio=explained_ratio,
        kmeans_profiles=kmeans_profiles,
        agglo_profiles=agglo_profiles,
        divisive_profiles=divisive_profiles,
        divisive_history=divisive_history,
        output_path=SUMMARY_TXT_PATH,
    )
    print(f"Saved comparison summary text to: {SUMMARY_TXT_PATH}")


if __name__ == "__main__":
    main()
