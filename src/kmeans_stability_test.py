"""
K-Means Initialization Stability Test (Manual NumPy Implementation)
ADBMS Project 6 - Team 6

Purpose:
    Tests how consistent the manual NumPy K-Means (K = 5, K-means++) results
    are across 10 different random starting seeds, compared against the
    original K-Means assignments saved in outputs/kmeans_assignments.csv.

Important Rules Followed:
    - Does NOT modify src/kmeans_clustering.py or overwrite any existing outputs.
    - Does NOT import scikit-learn (blocked by Windows Application Control).
    - Computes Adjusted Rand Index (ARI) manually using NumPy.
    - Uses ONLY the 6 standardized numerical features (never customer_id or
      package_type) in clustering distance calculations.
    - Treats ARI purely as a clustering agreement/stability measure between
      runs — NOT as accuracy against ground truth (unsupervised task).

Inputs:
    data/telecom_customers_scaled.csv
    data/customer_ids.csv
    outputs/kmeans_assignments.csv

Outputs (new separate files):
    outputs/kmeans_stability_results.csv
    outputs/kmeans_stability_summary.txt
"""

from pathlib import Path
import numpy as np
import pandas as pd

# Reuse the exact manual NumPy K-Means function and constants without modifying it
from kmeans_clustering import (
    run_kmeans,
    NUMERIC_FEATURES,
    SELECTED_K,
    MAX_ITER,
)


# Paths relative to the project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCALED_PATH = PROJECT_ROOT / "data" / "telecom_customers_scaled.csv"
IDS_PATH = PROJECT_ROOT / "data" / "customer_ids.csv"
BASELINE_ASSIGN_PATH = PROJECT_ROOT / "outputs" / "kmeans_assignments.csv"

OUTPUT_DIR = PROJECT_ROOT / "outputs"
RESULTS_CSV_PATH = OUTPUT_DIR / "kmeans_stability_results.csv"
SUMMARY_TXT_PATH = OUTPUT_DIR / "kmeans_stability_summary.txt"

# 10 distinct random seeds (includes original seed=42 as a reproducibility check)
BASELINE_SEED = 42
TEST_SEEDS = [0, 7, 13, 21, 42, 55, 77, 99, 123, 2026]
EXPECTED_ROWS = 800


def comb2(values):
    """
    Compute binomial coefficient n choose 2 = n * (n - 1) / 2.
    Works on both a single integer/float and a NumPy array.
    """
    arr = np.asarray(values, dtype=np.float64)
    return arr * (arr - 1.0) / 2.0


def compute_adjusted_rand_index(labels_a, labels_b):
    """
    Manually compute the Adjusted Rand Index (ARI) using NumPy.

    Why ARI?
        Cluster numbers like 0, 1, 2 are arbitrary across runs (cluster 0 in
        one run may match cluster 3 in another). ARI ignores label numbering
        and measures how consistently pairs of customers are placed in the
        same cluster or in different clusters, adjusted for chance agreement.

    Interpretation:
        1.0   = identical grouping (up to cluster label renaming)
        ~0.0  = agreement no better than random assignment
        < 0.0 = less agreement than expected by chance
    """
    a = np.asarray(labels_a)
    b = np.asarray(labels_b)

    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("ARI inputs must be 1D arrays of the same length.")

    n = len(a)
    if n < 2:
        return 1.0

    # Map arbitrary cluster labels to contiguous integer indices
    _, a_idx = np.unique(a, return_inverse=True)
    _, b_idx = np.unique(b, return_inverse=True)
    n_a = int(a_idx.max()) + 1
    n_b = int(b_idx.max()) + 1

    # Build the contingency table: entry [i, j] = customers in cluster i of A and j of B
    contingency = np.zeros((n_a, n_b), dtype=np.int64)
    np.add.at(contingency, (a_idx, b_idx), 1)

    # Sum of pairs placed in the same cluster in both labelings
    sum_comb_c = float(np.sum(comb2(contingency)))

    # Row and column pair counts
    row_sums = contingency.sum(axis=1)
    col_sums = contingency.sum(axis=0)
    sum_comb_a = float(np.sum(comb2(row_sums)))
    sum_comb_b = float(np.sum(comb2(col_sums)))

    # Total number of distinct customer pairs
    total_pairs = float(comb2(n))
    if total_pairs == 0.0:
        return 1.0

    expected_index = (sum_comb_a * sum_comb_b) / total_pairs
    max_index = 0.5 * (sum_comb_a + sum_comb_b)
    denominator = max_index - expected_index

    if denominator == 0.0:
        return 1.0 if sum_comb_c == expected_index else 0.0

    return float((sum_comb_c - expected_index) / denominator)


def format_cluster_sizes(labels):
    """Format raw cluster counts as '0:n0, 1:n1, ...' and sorted counts list."""
    unique_ids, counts = np.unique(labels, return_counts=True)
    raw_map = ", ".join(f"{int(cid)}:{int(cnt)}" for cid, cnt in zip(unique_ids, counts))
    sorted_counts = sorted(int(cnt) for cnt in counts)
    sorted_text = ", ".join(str(cnt) for cnt in sorted_counts)
    return raw_map, sorted_counts, sorted_text


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load standardized features, customer IDs, and original K-Means assignments
    scaled_df = pd.read_csv(SCALED_PATH)
    ids_df = pd.read_csv(IDS_PATH)
    baseline_df = pd.read_csv(BASELINE_ASSIGN_PATH)

    if list(scaled_df.columns) != NUMERIC_FEATURES:
        raise ValueError(f"Unexpected scaled columns: {list(scaled_df.columns)}")

    if not (len(scaled_df) == len(ids_df) == len(baseline_df) == EXPECTED_ROWS):
        raise ValueError("Row counts do not match expected 800 rows across input files.")

    # Align baseline assignments strictly to customer_ids.csv row order
    if list(baseline_df.columns) != ["customer_id", "cluster"]:
        raise ValueError(f"Unexpected baseline columns: {list(baseline_df.columns)}")
    if baseline_df["customer_id"].nunique() != EXPECTED_ROWS:
        raise ValueError("Duplicate customer_id found in baseline assignments.")

    aligned_baseline = ids_df.merge(baseline_df, on="customer_id", how="left")
    if aligned_baseline["cluster"].isna().any():
        raise ValueError("Customer ID mismatch between customer_ids.csv and baseline assignments.")

    X = scaled_df[NUMERIC_FEATURES].to_numpy(dtype=float)
    baseline_labels = aligned_baseline["cluster"].to_numpy(dtype=int)

    # Quick baseline checks
    baseline_raw_sizes, baseline_sorted_sizes, baseline_sorted_text = format_cluster_sizes(
        baseline_labels
    )
    print(f"Loaded scaled features: {X.shape[0]} rows x {X.shape[1]} features")
    print(f"Original K-Means (seed={BASELINE_SEED}) cluster sizes: {baseline_raw_sizes}")
    print(f"Original K-Means sorted cluster sizes: [{baseline_sorted_text}]")
    print(f"\nRunning {len(TEST_SEEDS)} K-Means stability tests (K={SELECTED_K}, max_iter={MAX_ITER})...")

    # 2. Run K-Means across 10 different random seeds and record metrics
    rows = []
    for run_num, seed in enumerate(TEST_SEEDS, start=1):
        labels, _, sse, iterations = run_kmeans(
            X, k=SELECTED_K, seed=seed, max_iter=MAX_ITER
        )

        # Verification checks for each individual run
        n_assigned = int(len(labels))
        n_clusters = int(len(np.unique(labels)))
        if n_assigned != EXPECTED_ROWS:
            raise ValueError(f"Seed {seed}: expected {EXPECTED_ROWS} assignments, got {n_assigned}")
        if n_clusters != SELECTED_K:
            raise ValueError(f"Seed {seed}: expected {SELECTED_K} clusters, got {n_clusters}")

        # Measure agreement vs original K-Means assignments using manual ARI
        ari = compute_adjusted_rand_index(baseline_labels, labels)
        raw_sizes, sorted_counts, sorted_text = format_cluster_sizes(labels)

        rows.append(
            {
                "run": run_num,
                "seed": int(seed),
                "is_baseline_seed": bool(seed == BASELINE_SEED),
                "num_clusters": n_clusters,
                "customers_assigned": n_assigned,
                "iterations": int(iterations),
                "final_sse": round(sse, 4),
                "ari_vs_original": round(ari, 6),
                "min_cluster_size": int(sorted_counts[0]),
                "max_cluster_size": int(sorted_counts[-1]),
                "cluster_sizes_raw": raw_sizes,
                "cluster_sizes_sorted": sorted_text,
            }
        )

        print(
            f"  Run {run_num:2d} | seed={seed:4d} | iters={iterations:2d} | "
            f"SSE={sse:9.4f} | ARI={ari:.6f} | sizes(sorted)=[{sorted_text}]"
        )

    results_df = pd.DataFrame(rows)
    results_df.to_csv(RESULTS_CSV_PATH, index=False)

    # 3. Compute honest summary statistics (both all 10 runs and 9 non-baseline seeds)
    non_base_df = results_df[~results_df["is_baseline_seed"]].copy()
    baseline_row = results_df[results_df["is_baseline_seed"]].iloc[0]

    sse_min = float(results_df["final_sse"].min())
    sse_max = float(results_df["final_sse"].max())
    sse_mean = float(results_df["final_sse"].mean())
    sse_std = float(results_df["final_sse"].std(ddof=0))
    sse_range = sse_max - sse_min

    ari_all_min = float(results_df["ari_vs_original"].min())
    ari_all_max = float(results_df["ari_vs_original"].max())
    ari_all_mean = float(results_df["ari_vs_original"].mean())

    ari_nb_min = float(non_base_df["ari_vs_original"].min())
    ari_nb_max = float(non_base_df["ari_vs_original"].max())
    ari_nb_mean = float(non_base_df["ari_vs_original"].mean())

    unique_sse_count = int(results_df["final_sse"].nunique())
    unique_size_patterns = int(results_df["cluster_sizes_sorted"].nunique())
    perfect_match_count = int((non_base_df["ari_vs_original"] >= 0.999999).sum())

    # Honest data-driven stability interpretation (never overclaim!)
    if perfect_match_count == len(non_base_df) and sse_range < 1e-4:
        stability_verdict = (
            "Perfect initialization stability observed across all tested seeds: "
            "every non-baseline run matched the original clustering (ARI = 1.000000) "
            "and produced the exact same SSE."
        )
    elif ari_nb_min >= 0.95 and sse_range <= 5.0:
        stability_verdict = (
            "Very high (though not necessarily exact) initialization stability observed: "
            "all 9 non-baseline seeds achieved ARI >= 0.95 and stayed within a narrow SSE range."
        )
    elif ari_nb_min >= 0.80:
        stability_verdict = (
            "Moderately high initialization stability observed: most seeds agreed closely "
            "with the original clustering, though minor boundary differences or local minima appeared."
        )
    else:
        stability_verdict = (
            "Notable sensitivity to random initialization observed: at least one seed "
            "produced a meaningfully different partition (lower ARI and/or higher SSE). "
            "K-Means converges to local minima, so running multiple seeds is important."
        )

    # 4. Write detailed human-readable summary TXT
    summary_lines = [
        "ADBMS Project 6 - Telecom Customer Segmentation",
        "K-Means Initialization Stability Test Summary",
        "=" * 64,
        "",
        "TEST SETUP",
        "-" * 64,
        f"- Dataset: data/telecom_customers_scaled.csv ({EXPECTED_ROWS} rows x {len(NUMERIC_FEATURES)} features)",
        f"- Clustering features: {', '.join(NUMERIC_FEATURES)}",
        "- Excluded from distances: customer_id and package_type",
        f"- Algorithm: Manual NumPy K-Means with K-means++ (reused from src/kmeans_clustering.py)",
        f"- Parameters: K = {SELECTED_K}, max_iter = {MAX_ITER}, scikit-learn NOT used",
        f"- Comparison reference: outputs/kmeans_assignments.csv (original seed = {BASELINE_SEED})",
        f"- Agreement metric: Adjusted Rand Index (ARI), implemented manually with NumPy",
        "  (Unsupervised agreement metric only — NOT accuracy or ground truth.)",
        f"- Seeds tested ({len(TEST_SEEDS)} runs): {TEST_SEEDS}",
        "",
        "PER-RUN RESULTS",
        "-" * 64,
        results_df[
            [
                "run",
                "seed",
                "iterations",
                "final_sse",
                "ari_vs_original",
                "min_cluster_size",
                "max_cluster_size",
                "cluster_sizes_sorted",
            ]
        ].to_string(index=False),
        "",
        "SUMMARY STATISTICS",
        "-" * 64,
        f"- Baseline check (seed = {BASELINE_SEED}): SSE = {baseline_row['final_sse']:.4f}, "
        f"ARI = {baseline_row['ari_vs_original']:.6f}, iterations = {baseline_row['iterations']}",
        f"- Distinct final SSE values across 10 runs: {unique_sse_count}",
        f"- Distinct sorted cluster-size patterns across 10 runs: {unique_size_patterns}",
        f"- Final SSE (all 10 runs): min = {sse_min:.4f}, max = {sse_max:.4f}, "
        f"range = {sse_range:.4f}, mean = {sse_mean:.4f}, std (ddof=0) = {sse_std:.4f}",
        f"- ARI vs original (all 10 runs, includes seed=42): "
        f"min = {ari_all_min:.6f}, max = {ari_all_max:.6f}, mean = {ari_all_mean:.6f}",
        f"- ARI vs original (9 non-baseline seeds only): "
        f"min = {ari_nb_min:.6f}, max = {ari_nb_max:.6f}, mean = {ari_nb_mean:.6f}",
        f"- Non-baseline seeds matching original exactly (ARI >= 0.999999): "
        f"{perfect_match_count} of {len(non_base_df)}",
        "",
        "STABILITY INTERPRETATION",
        "-" * 64,
        stability_verdict,
        "",
        "Why ARI is reported alongside SSE:",
        "- K-Means labels (0..4) are arbitrary and can swap numbers between runs.",
        "  ARI handles label permutation automatically.",
        "- Two runs can have similar SSE values yet assign borderline customers",
        "  to different clusters, or converge to different local minima.",
        "- These results test sensitivity to K-means++ random seeds on this fixed",
        "  800-row synthetic dataset only; they do not claim causation, ground truth,",
        "  or generalization to unseen real-world telecom datasets.",
        "",
        "VERIFICATION CHECKS",
        "-" * 64,
        f"- Exactly 10 test runs completed: PASS ({len(results_df)} runs)",
        f"- Every run has K = {SELECTED_K} clusters: PASS (all min/max num_clusters = {results_df['num_clusters'].min()}/{results_df['num_clusters'].max()})",
        f"- Every customer assigned exactly once per run: PASS ({int(results_df['customers_assigned'].min())}/{int(results_df['customers_assigned'].max())} rows)",
        "- Existing src/kmeans_clustering.py and existing outputs modified: NO",
        "",
    ]

    SUMMARY_TXT_PATH.write_text("\n".join(summary_lines), encoding="utf-8")

    print(f"\nSaved stability results CSV to: {RESULTS_CSV_PATH}")
    print(f"Saved stability summary TXT to: {SUMMARY_TXT_PATH}")
    print(f"\nVerdict: {stability_verdict}")


if __name__ == "__main__":
    main()
