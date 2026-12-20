"""
Phase 5: Divisive Hierarchical Clustering (Top-Down Bisecting K-Means)
ADBMS Project 6 - Team 6

Note:
    scikit-learn is intentionally NOT imported because sklearn.cluster is
    blocked by Windows Application Control on this machine. All clustering
    calculations are implemented directly with NumPy.

How Top-Down Divisive Clustering Works:
    1. Start with ALL 800 customers inside ONE single root cluster.
    2. Compute the SSE (Sum of Squared Errors) of every active cluster.
       A higher SSE means customers inside that cluster are more spread out.
    3. Pick the active cluster with the HIGHEST SSE.
    4. Split (bisect) that cluster into two smaller subclusters using
       manual NumPy K-Means with K = 2 and K-means++ initialization.
    5. Log the split details (parent/child sizes and SSE values).
    6. Repeat steps 2-5 until we have exactly 5 final clusters (4 splits).

Inputs:
    data/telecom_customers_scaled.csv   (6 standardized numerical features)
    data/customer_ids.csv               (customer_id in matching row order)
    data/telecom_customers.csv          (original units, used ONLY for profiling)

Outputs:
    outputs/divisive_assignments.csv
    outputs/divisive_cluster_profiles.csv
    outputs/divisive_split_history.csv
    outputs/divisive_tree.png
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

# Non-interactive backend for clean PNG export on Windows
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


# Paths relative to project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCALED_PATH = PROJECT_ROOT / "data" / "telecom_customers_scaled.csv"
IDS_PATH = PROJECT_ROOT / "data" / "customer_ids.csv"
RAW_PATH = PROJECT_ROOT / "data" / "telecom_customers.csv"

OUTPUT_DIR = PROJECT_ROOT / "outputs"
ASSIGNMENTS_PATH = OUTPUT_DIR / "divisive_assignments.csv"
PROFILES_PATH = OUTPUT_DIR / "divisive_cluster_profiles.csv"
SPLIT_HISTORY_PATH = OUTPUT_DIR / "divisive_split_history.csv"
TREE_PLOT_PATH = OUTPUT_DIR / "divisive_tree.png"

# Clustering settings
NUMERIC_FEATURES = [
    "tenure_months",
    "monthly_revenue",
    "avg_call_minutes",
    "data_usage_gb",
    "sms_count",
    "support_calls",
]
TARGET_CLUSTERS = 5
RANDOM_SEED = 42
MAX_ITER = 300


def compute_euclidean_distances(X, centroids):
    """Return Euclidean distances of shape (n_samples, k) between points and centroids."""
    diff = X[:, None, :] - centroids[None, :, :]
    return np.linalg.norm(diff, axis=2)


def kmeans_plus_plus_init(X, k, rng):
    """Pick k well-separated starting centroids using K-means++."""
    n_samples, n_features = X.shape
    centroids = np.empty((k, n_features), dtype=float)

    # First centroid chosen uniformly at random
    centroids[0] = X[rng.integers(0, n_samples)]

    # Remaining centroids chosen with probability proportional to D^2
    for c in range(1, k):
        distances = compute_euclidean_distances(X, centroids[:c])
        min_sq_distances = np.min(distances, axis=1) ** 2
        total = min_sq_distances.sum()

        if total == 0:
            next_idx = rng.integers(0, n_samples)
        else:
            probs = min_sq_distances / total
            next_idx = rng.choice(n_samples, p=probs)

        centroids[c] = X[next_idx]

    return centroids


def compute_cluster_sse(X_subset):
    """
    Compute the SSE of one cluster around its own mean (centroid).

    SSE = sum over all points in cluster of ||point - cluster_mean||^2
    """
    center = X_subset.mean(axis=0)
    return float(np.sum((X_subset - center) ** 2))


def run_kmeans_bisect(X_subset, seed=RANDOM_SEED, max_iter=MAX_ITER):
    """
    Manually split one cluster into 2 subclusters using NumPy K-Means (K = 2).

    Returns:
        labels          : array of 0 or 1 for each row in X_subset
        iterations_run  : iterations executed until convergence
    """
    if len(X_subset) < 2:
        raise ValueError("Cannot split a cluster with fewer than 2 customers.")

    rng = np.random.default_rng(seed)
    k = 2
    centroids = kmeans_plus_plus_init(X_subset, k, rng)
    prev_labels = None
    iterations_run = 0

    for iteration in range(1, max_iter + 1):
        iterations_run = iteration

        # Assign each customer in this subset to the nearer of the 2 centroids
        distances = compute_euclidean_distances(X_subset, centroids)
        labels = np.argmin(distances, axis=1)

        # Stop early when assignments no longer change
        if prev_labels is not None and np.array_equal(labels, prev_labels):
            break

        prev_labels = labels.copy()

        # Recompute centroids
        new_centroids = centroids.copy()
        for cid in range(k):
            members = X_subset[labels == cid]
            if len(members) > 0:
                new_centroids[cid] = members.mean(axis=0)
            else:
                # Edge case: move empty centroid to the point farthest from the other
                nearest_dist = np.min(distances, axis=1)
                new_centroids[cid] = X_subset[int(np.argmax(nearest_dist))]

        centroids = new_centroids

    # Final assignment step with final centroids
    final_distances = compute_euclidean_distances(X_subset, centroids)
    final_labels = np.argmin(final_distances, axis=1)
    return final_labels, iterations_run


def run_divisive_clustering(X, target_clusters=TARGET_CLUSTERS):
    """
    Perform top-down divisive clustering starting from 1 cluster of all rows.

    Returns:
        final_labels    : cluster label (0 to target_clusters-1) for every row
        split_history   : list of dicts logging every split
        nodes           : dict of all tree nodes (for drawing the tree diagram)
    """
    n_samples = len(X)
    root_indices = np.arange(n_samples)
    root_sse = compute_cluster_sse(X[root_indices])

    # Track every node created in the binary split tree
    nodes = {
        0: {
            "node_id": 0,
            "indices": root_indices,
            "size": int(n_samples),
            "sse": root_sse,
            "children": None,
            "split_step": None,
            "depth": 0,
            "final_cluster": None,
        }
    }

    # Active (unsplit) leaf nodes currently forming the partition
    active_node_ids = [0]
    next_node_id = 1
    split_history = []

    print(f"Start: 1 root cluster (Node 0) with {n_samples} customers, SSE = {root_sse:.4f}")

    split_step = 0
    while len(active_node_ids) < target_clusters:
        # Select the active cluster with the highest SSE (must have >= 2 customers)
        splittable_ids = [nid for nid in active_node_ids if nodes[nid]["size"] >= 2]
        if not splittable_ids:
            raise RuntimeError("No clusters with 2 or more customers remain to split.")

        parent_id = max(splittable_ids, key=lambda nid: nodes[nid]["sse"])
        parent_node = nodes[parent_id]
        parent_indices = parent_node["indices"]
        X_parent = X[parent_indices]

        # Split the selected cluster into 2 subclusters using manual K-Means (K=2)
        sub_labels, iters_run = run_kmeans_bisect(
            X_parent, seed=RANDOM_SEED, max_iter=MAX_ITER
        )
        left_mask = sub_labels == 0
        right_mask = sub_labels == 1

        if not np.any(left_mask) or not np.any(right_mask):
            raise RuntimeError(
                f"Split failed: Node {parent_id} produced an empty child cluster."
            )

        split_step += 1
        left_indices = parent_indices[left_mask]
        right_indices = parent_indices[right_mask]

        left_sse = compute_cluster_sse(X[left_indices])
        right_sse = compute_cluster_sse(X[right_indices])

        left_id = next_node_id
        right_id = next_node_id + 1
        next_node_id += 2

        child_depth = parent_node["depth"] + 1
        nodes[left_id] = {
            "node_id": left_id,
            "indices": left_indices,
            "size": int(len(left_indices)),
            "sse": left_sse,
            "children": None,
            "split_step": None,
            "depth": child_depth,
            "final_cluster": None,
        }
        nodes[right_id] = {
            "node_id": right_id,
            "indices": right_indices,
            "size": int(len(right_indices)),
            "sse": right_sse,
            "children": None,
            "split_step": None,
            "depth": child_depth,
            "final_cluster": None,
        }

        # Update parent node metadata and active cluster list
        parent_node["children"] = (left_id, right_id)
        parent_node["split_step"] = split_step

        active_node_ids.remove(parent_id)
        active_node_ids.extend([left_id, right_id])

        total_sse_after = sum(nodes[nid]["sse"] for nid in active_node_ids)
        sse_reduction = parent_node["sse"] - (left_sse + right_sse)

        record = {
            "split_step": split_step,
            "parent_node": int(parent_id),
            "parent_size": int(parent_node["size"]),
            "parent_sse": round(parent_node["sse"], 4),
            "child_left_node": int(left_id),
            "child_left_size": int(len(left_indices)),
            "child_left_sse": round(left_sse, 4),
            "child_right_node": int(right_id),
            "child_right_size": int(len(right_indices)),
            "child_right_sse": round(right_sse, 4),
            "sse_reduction": round(sse_reduction, 4),
            "total_sse_after_split": round(total_sse_after, 4),
            "kmeans_iterations": int(iters_run),
        }
        split_history.append(record)

        print(
            f"Split {split_step}: Node {parent_id} (n={parent_node['size']}, SSE={parent_node['sse']:.2f}) "
            f"-> Node {left_id} (n={len(left_indices)}, SSE={left_sse:.2f}) "
            f"+ Node {right_id} (n={len(right_indices)}, SSE={right_sse:.2f}) "
            f"| Total SSE={total_sse_after:.2f} (iters={iters_run})"
        )

    # Assign final cluster IDs (0..4) in deterministic leaf node order
    final_node_ids = sorted(active_node_ids)
    final_labels = np.full(n_samples, -1, dtype=int)
    for cluster_id, node_id in enumerate(final_node_ids):
        nodes[node_id]["final_cluster"] = cluster_id
        final_labels[nodes[node_id]["indices"]] = cluster_id

    if (final_labels < 0).any():
        raise RuntimeError("Some customers were not assigned to any final cluster.")

    return final_labels, split_history, nodes


def build_cluster_profiles(assignments_df, raw_df):
    """Merge assignments with the original dataset and summarize in original units."""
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

        # Included for business context only (never used in clustering distances)
        row["top_package_type"] = group["package_type"].mode().iloc[0]
        profile_rows.append(row)

    return pd.DataFrame(profile_rows)


def compute_tree_positions(nodes, root_id=0):
    """
    Assign clean (x, y) coordinates to every node in the binary tree so that
    leaf clusters sit evenly spaced and internal nodes sit centered above
    their two children (prevents overlapping boxes).
    """
    max_depth = max(node["depth"] for node in nodes.values())
    leaf_counter = [0]
    positions = {}

    def assign(nid):
        node = nodes[nid]
        y = max_depth - node["depth"]
        if node["children"] is None:
            x = float(leaf_counter[0])
            leaf_counter[0] += 1
        else:
            left_id, right_id = node["children"]
            assign(left_id)
            assign(right_id)
            x = (positions[left_id][0] + positions[right_id][0]) / 2.0
        positions[nid] = (x, float(y))

    assign(root_id)
    return positions, max_depth, leaf_counter[0]


def save_divisive_tree_plot(nodes, split_history, output_path):
    """Draw and save the top-down Divisive clustering split tree at 200 dpi."""
    positions, max_depth, n_leaves = compute_tree_positions(nodes, root_id=0)
    total_customers = nodes[0]["size"]
    final_total_sse = split_history[-1]["total_sse_after_split"]

    fig_width = max(10.5, 2.3 * n_leaves)
    fig_height = max(6.8, 1.85 * (max_depth + 1))
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))

    box_w = 0.84
    box_h = 0.50

    # Draw connecting lines first so boxes sit cleanly on top
    for node in nodes.values():
        if node["children"] is not None:
            px, py = positions[node["node_id"]]
            for child_id in node["children"]:
                cx, cy = positions[child_id]
                ax.plot(
                    [px, cx],
                    [py - box_h / 2.0, cy + box_h / 2.0],
                    color="#555555",
                    linewidth=1.5,
                    zorder=1,
                )

    # Draw node boxes with clear labels
    for nid, node in nodes.items():
        x, y = positions[nid]
        is_leaf = node["children"] is None

        if is_leaf:
            facecolor = "#e8f5e9"
            edgecolor = "#2e7d32"
            pct = 100.0 * node["size"] / total_customers
            title_line = f"Cluster {node['final_cluster']} (Node {nid})"
            detail_line = f"n = {node['size']} ({pct:.1f}%)\nSSE = {node['sse']:.1f}"
        elif nid == 0:
            facecolor = "#e3f2fd"
            edgecolor = "#1565c0"
            title_line = f"Root (Node 0) | Split #{node['split_step']}"
            detail_line = f"n = {node['size']} (100.0%)\nSSE = {node['sse']:.1f}"
        else:
            facecolor = "#fff3e0"
            edgecolor = "#ef6c00"
            title_line = f"Node {nid} | Split #{node['split_step']}"
            detail_line = f"n = {node['size']}\nSSE = {node['sse']:.1f}"

        patch = FancyBboxPatch(
            (x - box_w / 2.0, y - box_h / 2.0),
            box_w,
            box_h,
            boxstyle="round,pad=0.03,rounding_size=0.06",
            facecolor=facecolor,
            edgecolor=edgecolor,
            linewidth=1.6,
            zorder=2,
        )
        ax.add_patch(patch)

        ax.text(
            x,
            y + 0.10,
            title_line,
            ha="center",
            va="center",
            fontsize=8.8,
            fontweight="bold",
            color="#222222",
            zorder=3,
        )
        ax.text(
            x,
            y - 0.10,
            detail_line,
            ha="center",
            va="center",
            fontsize=8.1,
            color="#333333",
            zorder=3,
        )

    ax.set_title(
        "Divisive Hierarchical Clustering Tree (Top-Down Bisecting K-Means, K = 5)",
        fontsize=13,
        fontweight="bold",
        pad=26,
    )
    ax.text(
        0.5,
        1.015,
        f"Each split bisects the active cluster with the highest SSE using manual NumPy K-Means (K=2, seed=42) | Final Total SSE = {final_total_sse:.2f}",
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=9.2,
        color="#444444",
    )

    # Compact legend showing node types
    legend_handles = [
        FancyBboxPatch((0, 0), 1, 1, facecolor="#e3f2fd", edgecolor="#1565c0", linewidth=1.4, label="Root (All Customers)"),
        FancyBboxPatch((0, 0), 1, 1, facecolor="#fff3e0", edgecolor="#ef6c00", linewidth=1.4, label="Split Internal Node"),
        FancyBboxPatch((0, 0), 1, 1, facecolor="#e8f5e9", edgecolor="#2e7d32", linewidth=1.4, label="Final Leaf Cluster"),
    ]
    ax.legend(handles=legend_handles, loc="lower center", bbox_to_anchor=(0.5, -0.02), ncol=3, frameon=False, fontsize=9)

    ax.set_xlim(-0.65, n_leaves - 0.35)
    ax.set_ylim(-0.55, max_depth + 0.55)
    ax.axis("off")

    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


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

    # 3. Run top-down Divisive clustering until 5 clusters are obtained
    print(f"\n--- Divisive Hierarchical Clustering (Top-Down to K = {TARGET_CLUSTERS}) ---")
    labels, split_history, nodes = run_divisive_clustering(
        X, target_clusters=TARGET_CLUSTERS
    )
    final_total_sse = split_history[-1]["total_sse_after_split"]
    print(f"\nFinal Total SSE (sum across 5 clusters): {final_total_sse:.4f}")

    # 4. Save customer IDs and final cluster assignments
    assignments_df = pd.DataFrame(
        {
            "customer_id": ids_df["customer_id"],
            "cluster": labels.astype(int),
        }
    )
    assignments_df.to_csv(ASSIGNMENTS_PATH, index=False)
    print(f"Saved assignments to: {ASSIGNMENTS_PATH}")

    # Show customer counts per cluster
    print("\n--- Customer Counts per Cluster (Divisive, K = 5) ---")
    counts = assignments_df["cluster"].value_counts().sort_index()
    for cid, cnt in counts.items():
        pct = 100.0 * cnt / len(assignments_df)
        print(f"Cluster {cid}: {cnt:3d} customers ({pct:.2f}%)")

    # 5 & 6. Save cluster profiles in original units
    profiles_df = build_cluster_profiles(assignments_df, raw_df)
    profiles_df.to_csv(PROFILES_PATH, index=False)
    print(f"\nSaved cluster profiles (original units) to: {PROFILES_PATH}")
    print("\n--- Cluster Profiles (Original Units: months, Rs, minutes, GB, counts) ---")
    print(profiles_df.to_string(index=False))

    # 7. Save split history
    split_history_df = pd.DataFrame(split_history)
    split_history_df.to_csv(SPLIT_HISTORY_PATH, index=False)
    print(f"\nSaved split history to: {SPLIT_HISTORY_PATH}")
    print("\n--- Split History Table ---")
    print(split_history_df.to_string(index=False))

    # 8. Generate and save divisive split tree diagram
    save_divisive_tree_plot(nodes, split_history, TREE_PLOT_PATH)
    print(f"\nSaved divisive tree diagram to: {TREE_PLOT_PATH}")


if __name__ == "__main__":
    main()
