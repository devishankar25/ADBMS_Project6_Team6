# Telecom Customer Segmentation Using Partitioning and Hierarchical Clustering

- **Course:** Advanced Database Management Systems (ADBMS) — MCA Semester 1
- **Project:** Project 6 (Team 6)
- **Learning Type:** Unsupervised Machine Learning (Clustering)

An end-to-end, reproducible Python study comparing three clustering algorithms—**K-Means** (partitioning), **Agglomerative Single-Link** (bottom-up hierarchical), and **Divisive Bisecting K-Means** (top-down hierarchical)—on a **synthetic dataset of 800 telecom customers** with no personally identifiable information (PII).

> **Important Note on Synthetic Data & Unsupervised Learning:** All customer records in this repository are **synthetically generated** using a fixed random seed (`seed=42`). Clustering is **unsupervised**: this project does not compute Accuracy or a Confusion Matrix, does not treat cluster labels as ground truth, and does not claim causation.

---

## Table of Contents

- [Abstract](#abstract)
- [Problem Statement](#problem-statement)
- [Objectives](#objectives)
- [ADBMS Syllabus Concepts Covered](#adbms-syllabus-concepts-covered)
- [System Workflow and Architecture](#system-workflow-and-architecture)
- [Dataset Description](#dataset-description)
- [Data Cleaning and Standardization Methodology](#data-cleaning-and-standardization-methodology)
- [Implementation Note: NumPy & SciPy vs. scikit-learn](#implementation-note-numpy--scipy-vs-scikit-learn)
- [Clustering Algorithms & Verified Results](#clustering-algorithms--verified-results)
  - [1. K-Means Clustering (Partitioning)](#1-k-means-clustering-partitioning)
  - [2. Agglomerative Clustering (Single-Link)](#2-agglomerative-clustering-single-link)
  - [3. Divisive Hierarchical Clustering (Top-Down)](#3-divisive-hierarchical-clustering-top-down)
- [Algorithm Comparison (K = 5)](#algorithm-comparison-k--5)
- [K-Means Stability Testing](#k-means-stability-testing)
- [PCA for 2D Visualization Only](#pca-for-2d-visualization-only)
- [Practical Applications](#practical-applications)
- [Repository Structure](#repository-structure)
- [Environment Setup (Windows PowerShell & Python 3.12)](#environment-setup-windows-powershell--python-312)
- [Exact Script Execution Order](#exact-script-execution-order)
- [Expected Generated Files](#expected-generated-files)
- [Limitations and Future Enhancements](#limitations-and-future-enhancements)
- [References and Acknowledgements](#references-and-acknowledgements)

---

## Abstract

Telecom operators serve customers with widely differing billing levels, calling habits, mobile data consumption, SMS activity, and support demand. Grouping similar customers without predefined labels helps analysts interpret usage patterns and compare data-mining techniques. This project builds a reproducible synthetic dataset of 800 telecom customers, profiles raw scale differences across six numerical features, standardizes all features to zero mean and unit variance (`ddof=0`), and applies three clustering strategies with `K = 5`: manual NumPy **K-Means** (with K-means++ initialization), SciPy **Agglomerative Single-Link** (`method="single"`), and manual NumPy **Divisive top-down bisecting K-Means**. Against a 1-cluster baseline Sum of Squared Errors (SSE) of **4800.0000**, K-Means achieved **1190.9468** (75.19% reduction), Divisive achieved **1228.6766** (74.40% reduction), and Single-Link Agglomerative achieved **4262.3169** (11.20% reduction) due to strong chaining (787 of 800 customers placed into one cluster). Customer profiles are interpreted in original units (months, Rs, minutes, GB, SMS count, and support calls), while PCA (NumPy SVD) is used exclusively for 2D visualization.

---

## Problem Statement

Given unlabeled telecom customer usage records spanning six numerical attributes on vastly different measurement scales (e.g., `monthly_revenue` ranges across 2,791.02 Rs while `support_calls` ranges across 11 calls), how do partitioning and hierarchical clustering methods compare in terms of within-cluster compactness (SSE), cluster-size balance, interpretability, and sensitivity to outliers—without using identifier columns (`customer_id`), categorical labels (`package_type`), or supervised ground-truth metrics?

---

## Objectives

1. Generate a clean, reproducible **synthetic** dataset of 800 telecom customers (`seed=42`) with zero PII.
2. Perform data quality checks, exclude non-distance attributes (`customer_id`, `package_type`), quantify raw feature scale differences, and apply z-score standardization before clustering.
3. Implement and execute three unsupervised clustering algorithms at `K = 5`:
   - Partitioning: **K-Means** with K-means++ initialization and elbow analysis (`K = 2` to `8`).
   - Bottom-up hierarchical: **Agglomerative Single-Link** (`method="single"`, Euclidean distance) with a readable truncated dendrogram and explicit chaining analysis.
   - Top-down hierarchical: **Divisive clustering** starting from all 800 rows in one cluster and recursively bisecting the highest-SSE cluster while logging each split.
4. Profile resulting clusters in **original units** (`months`, `Rs`, `minutes`, `GB`, `SMS`, `support calls`) and reference `package_type` strictly for post-clustering interpretation.
5. Compare all three methods using total 6D standardized SSE, cluster-size distributions, and 2D PCA projections (visualization only).
6. Document strengths, limitations, and why SSE alone cannot select a clustering algorithm.

---

## ADBMS Syllabus Concepts Covered

- **Data Mining & Unsupervised Learning:** Discovering structure in unlabeled tabular data without target labels or accuracy/confusion matrices.
- **Data Preprocessing & Feature Scaling:** Missing-value and duplicate checks, attribute selection (excluding identifiers and categorical columns from distance math), and z-score standardization so large-scale features do not dominate Euclidean distance.
- **Proximity / Distance Measures:** Euclidean distance in 6-dimensional standardized feature space, nearest-neighbor linkage distance, and centroid-based squared error (SSE / inertia).
- **Partitioning Clustering:** K-Means algorithm, K-means++ initialization, iterative assignment/centroid update until convergence, and Elbow method for selecting `K`.
- **Hierarchical Clustering (Bottom-Up & Top-Down):**
  - Agglomerative Single-Link linkage matrix, truncated dendrogram interpretation, cutting a dendrogram into `K` clusters, and the **chaining effect**.
  - Divisive top-down splitting hierarchy, greedy highest-SSE cluster selection, and split-history logging.
- **Cluster Evaluation & Interpretation:** Within-cluster SSE, baseline SSE comparison, cluster-size balance, outlier isolation, original-unit cluster profiling, and honest treatment of limitations.
- **Dimensionality Reduction for Visualization:** Principal Component Analysis (PCA via NumPy SVD) strictly to project 6D clusters onto 2D scatter plots.

---

## System Workflow and Architecture

```mermaid
flowchart TD
    A["Phase 1: generate_data.py<br/>Synthetic 800 rows (seed=42, no PII)"] --> B["data/telecom_customers.csv<br/>8 columns (ID + 6 numeric + package_type)"]
    B --> C["Phase 2: preprocess_data.py<br/>Quality checks & raw scale profiling"]
    C --> D["Exclude customer_id & package_type<br/>Z-score standardization (ddof=0)"]
    D --> E["data/telecom_customers_scaled.csv<br/>(800 x 6 numeric features)"]
    D --> F["data/customer_ids.csv<br/>(row-aligned IDs)"]

    E --> G["Phase 3: kmeans_clustering.py<br/>Manual NumPy K-Means + K-means++<br/>Elbow K=2..8, final K=5"]
    E --> H["Phase 4: agglomerative_clustering.py<br/>SciPy Single-Link (Euclidean)<br/>Truncated dendrogram, cut K=5"]
    E --> I["Phase 5: divisive_clustering.py<br/>Top-down bisecting K-Means (K=2)<br/>Log splits from 1 to 5 clusters"]

    G --> J["outputs/kmeans_*.csv & kmeans_elbow.png"]
    H --> K["outputs/agglomerative_*.csv & dendrogram.png"]
    I --> L["outputs/divisive_*.csv & divisive_tree.png"]

    B -.->|"Original units & package_type<br/>for profiling ONLY"| G
    B -.->|"Original units & package_type<br/>for profiling ONLY"| H
    B -.->|"Original units & package_type<br/>for profiling ONLY"| I

    J --> M["Phase 6: compare_clustering.py<br/>Verify IDs, 6D SSE, NumPy SVD PCA (2D plot only)"]
    K --> M
    L --> M
    E --> M
    F --> M
    B -.->|"Profiling check"| M

    M --> N["outputs/clustering_comparison.csv<br/>clustering_comparison_summary.txt<br/>3 PCA PNGs + size & SSE comparison PNGs"]
```

---

## Dataset Description

The dataset in `data/telecom_customers.csv` contains **800 synthetic rows** and **8 columns**, created reproducibly by `src/generate_data.py` with `RANDOM_SEED = 42`. It simulates five overlapping usage profiles clipped to realistic telecom ranges and shuffled with `random_state=42`. **It contains zero real customer records, names, phone numbers, emails, or addresses.**

### Columns Overview

| Column | Role in Project | Units / Values | Description |
| :--- | :--- | :--- | :--- |
| `customer_id` | Identifier (**excluded** from clustering) | `CUST_0001` to `CUST_0800` | Anonymous row ID saved separately in `data/customer_ids.csv` |
| `tenure_months` | Clustering feature #1 | Months (int) | How long the customer has been subscribed |
| `monthly_revenue` | Clustering feature #2 | Rs (float) | Average monthly billing amount |
| `avg_call_minutes` | Clustering feature #3 | Minutes (float) | Average monthly voice call duration |
| `data_usage_gb` | Clustering feature #4 | GB (float) | Average monthly mobile data consumption |
| `sms_count` | Clustering feature #5 | Count (int) | Average monthly SMS messages sent |
| `support_calls` | Clustering feature #6 | Count (int) | Monthly customer support calls |
| `package_type` | Categorical (**excluded** from clustering) | `Basic`, `Standard`, `Premium`, `Unlimited` | Used **only** to summarize the most common plan inside each cluster |

**Package distribution (original data, 800 rows):** `Premium`: 256 | `Standard`: 227 | `Basic`: 179 | `Unlimited`: 138.

### Why Synthetic Data?
- Protects privacy (zero PII, safe to publish on GitHub).
- Guarantees exact reproducibility (`seed=42`).
- Allows transparent demonstration of both typical customer usage ranges and rare heavy-usage edge cases (such as the 12 extreme heavy-usage rows helpful for observing single-link chaining and outlier isolation).

---

## Data Cleaning and Standardization Methodology

Performed by `src/preprocess_data.py`:

1. **Data Quality Checks:**
   - Shape verified: **800 rows × 8 columns**.
   - Missing values: **0** across all columns.
   - Duplicate full rows: **0**.
   - Duplicate `customer_id` values: **0**.
2. **Column Exclusion:**
   - `customer_id` is excluded because arbitrary IDs carry no behavioral similarity.
   - `package_type` is excluded because it is categorical text, not a numeric distance input (retained in `data/telecom_customers.csv` only for post-clustering profiling).
3. **Raw Scale Profiling (Before Scaling):**

| Feature | Min | Max | Range (`Max - Min`) | Mean | Std (`ddof=0`) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `tenure_months` | 1.00 | 72.00 | 71.00 | 29.64 | 17.28 |
| `monthly_revenue` | 120.00 | 2911.02 | **2791.02** | 873.18 | 525.38 |
| `avg_call_minutes` | 15.00 | 1631.90 | 1616.90 | 473.01 | 302.22 |
| `data_usage_gb` | 0.50 | 83.63 | 83.13 | 20.66 | 18.37 |
| `sms_count` | 0.00 | 287.00 | 287.00 | 79.46 | 56.41 |
| `support_calls` | 0.00 | 11.00 | **11.00** | 2.20 | 2.26 |

   `monthly_revenue` has a range **253.7× larger** than `support_calls`. Without scaling, Euclidean distance would be dominated by `monthly_revenue` and `avg_call_minutes`, drowning out `support_calls`, `tenure_months`, and `data_usage_gb`.

4. **Z-Score Standardization (`StandardScaler` equivalent):**
   $$z = \frac{x - \mu}{\sigma_{\text{ddof}=0}}$$
   Using population standard deviation (`ddof=0`) matches scikit-learn's `StandardScaler`. After scaling (`data/telecom_customers_scaled.csv`), the maximum absolute feature mean is `1.58e-16` (~0) and every feature standard deviation is `1.00` (floating-point precision `0.9999999999999998` to `1.0`). Consequently, the **1-cluster baseline SSE** of all 800 rows across 6 standardized features is exactly:
   $$\text{Baseline SSE} = 800 \times 6 = 4800.0000$$

---

## Implementation Note: NumPy & SciPy vs. scikit-learn

In the Windows environment used to develop this project, **Windows Application Control blocked compiled extensions (DLLs) inside `scikit-learn`** (`sklearn.preprocessing`, `sklearn.cluster`). Therefore, all six analysis scripts intentionally avoid importing `scikit-learn`:

- **Standardization (`preprocess_data.py`):** Implemented directly with `pandas`/`NumPy` using `z = (x - mean) / std(ddof=0)`, mathematically identical to `StandardScaler`.
- **K-Means & K-means++ (`kmeans_clustering.py`):** Implemented directly with `NumPy`, making every distance calculation, centroid update, and SSE step transparent for viva explanation.
- **Agglomerative Single-Link (`agglomerative_clustering.py`):** Implemented with **SciPy** (`scipy.cluster.hierarchy.linkage`, `dendrogram`, `fcluster`) using `method="single"` and `metric="euclidean"`.
- **Divisive Clustering (`divisive_clustering.py`):** Implemented directly with `NumPy` using top-down highest-SSE selection and manual `K = 2` K-Means bisection.
- **PCA Visualization (`compare_clustering.py`):** Implemented directly with `NumPy` SVD (`np.linalg.svd`).

`requirements.txt` contains the full snapshot of the local virtual environment (including `scikit-learn==1.10.0` from initial setup), though the seven Python scripts in `src/` only require `numpy`, `pandas`, `matplotlib`, and `scipy`.

---

## Clustering Algorithms & Verified Results

All three methods operate on the exact same **800 × 6 standardized matrix** (`data/telecom_customers_scaled.csv`). Every profile table below reports cluster averages in **original units** from `data/telecom_customers.csv`.

### 1. K-Means Clustering (Partitioning)

Implemented in `src/kmeans_clustering.py` with `RANDOM_SEED = 42`, `MAX_ITER = 300`, K-means++ centroid initialization, and Euclidean distance.

- **Elbow Analysis (`K = 2` to `8`, from `outputs/kmeans_elbow_values.csv`):**

| K | Total SSE | Iterations to Converge |
| :---: | ---: | :---: |
| 2 | 3393.4743 | 11 |
| 3 | 2422.8601 | 4 |
| 4 | 1430.1084 | 7 |
| **5** | **1190.9468** | **6** |
| 6 | 1092.9509 | 8 |
| 7 | 1022.6290 | 8 |
| 8 | 938.3221 | 11 |

SSE drops sharply from `K = 2` to `K = 4` and continues to fall noticeably to `K = 5` (down to **1190.9468**, a 75.19% reduction from baseline 4800.0000), after which reductions become smaller and flatter (`K = 6` saves ~98.00 SSE, `K = 7` saves ~70.32 SSE). `K = 5` is selected as the elbow point for this comparative study.

![K-Means Elbow Method Plot](outputs/kmeans_elbow.png)

- **K-Means Cluster Profiles (`K = 5`, original units, from `outputs/kmeans_cluster_profiles.csv`):**

| Cluster | Count | Share | Avg Tenure (mo) | Avg Revenue (Rs) | Avg Calls (min) | Avg Data (GB) | Avg SMS | Avg Support Calls | Top Package |
| :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 0 | 220 | 27.50% | 15.83 | 281.40 | 138.39 | 3.40 | 29.93 | 0.88 | Basic |
| 1 | 224 | 28.00% | 26.31 | 1189.47 | 391.97 | 41.16 | 52.06 | 1.44 | Premium |
| 2 | 191 | 23.88% | 49.71 | 623.09 | 795.50 | 8.47 | 104.86 | 1.30 | Standard |
| 3 | 153 | 19.12% | 28.54 | 1443.26 | 597.80 | 26.40 | 147.91 | 5.86 | Premium |
| 4 | 12 | 1.50% | 39.42 | 2530.75 | 1396.60 | 75.52 | 222.00 | 8.08 | Unlimited |

**Observed descriptive profiles:**
- *Cluster 0 (220):* Lower-spend, shorter-tenure light users (`Basic` most common).
- *Cluster 1 (224):* Moderate-tenure, heavy mobile data users with moderate voice/SMS (`Premium` most common).
- *Cluster 2 (191):* Longer-tenure, voice-focused users with modest data (`Standard` most common).
- *Cluster 3 (153):* Higher-bill, active multi-service users with frequent support calls (`Premium` most common).
- *Cluster 4 (12):* Rare extreme heavy-usage customers across all metrics (`Unlimited` most common).

![K-Means 2D PCA Visualization](outputs/kmeans_pca.png)

---

### 2. Agglomerative Clustering (Single-Link)

Implemented in `src/agglomerative_clustering.py` using SciPy:
- Starts with 800 singleton clusters.
- Repeatedly merges the pair of clusters with the **shortest Euclidean distance between any single point in one cluster and any single point in the other** (`method="single"`, `metric="euclidean"`).
- Displays a readable truncated dendrogram showing the last 20 merged clusters (`truncate_mode="lastp", p=20`), with a horizontal cut yielding `K = 5` clusters.

**Chaining Effect Observed:** Because single-link uses only the *nearest pair* of points between clusters, intermediate "bridge" customers link most observations into one huge chain—**787 of 800 customers (98.38%) end up in Cluster 1**—while extreme heavy-usage customers break off into tiny clusters of sizes **1, 2, 9, and 1**. This explains why Single-Link has a much higher SSE (**4262.3169**) than K-Means and Divisive, yet remains informative for spotting rare outliers.

![Agglomerative Single-Link Truncated Dendrogram](outputs/agglomerative_dendrogram.png)

- **Agglomerative Single-Link Cluster Profiles (`K = 5`, original units, from `outputs/agglomerative_cluster_profiles.csv`):**

| Cluster | Count | Share | Avg Tenure (mo) | Avg Revenue (Rs) | Avg Calls (min) | Avg Data (GB) | Avg SMS | Avg Support Calls | Top Package |
| :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 1 | 787 | 98.38% | 29.49 | 847.43 | 458.22 | 19.83 | 77.35 | 2.10 | Premium |
| 2 | 1 | 0.12% | 26.00 | 1248.53 | 1029.80 | 20.01 | 31.00 | 8.00 | Standard |
| 3 | 2 | 0.25% | 65.00 | 2528.45 | 1498.90 | 78.83 | 193.50 | 5.50 | Unlimited |
| 4 | 9 | 1.12% | 30.78 | 2565.63 | 1379.49 | 74.40 | 238.56 | 8.33 | Unlimited |
| 5 | 1 | 0.12% | 66.00 | 2221.37 | 1346.00 | 78.98 | 130.00 | 11.00 | Unlimited |

![Agglomerative Single-Link 2D PCA Visualization](outputs/agglomerative_pca.png)

---

### 3. Divisive Hierarchical Clustering (Top-Down)

Implemented in `src/divisive_clustering.py` using top-down bisecting K-Means:
1. Begin with all 800 customers in one root node (Node 0, SSE = `4800.0000`).
2. Select the active leaf cluster with the **highest SSE**.
3. Bisect that cluster into two child clusters using manual NumPy K-Means (`K = 2`, K-means++, `RANDOM_SEED = 42`).
4. Log parent/child sizes, SSE values, and iterations; repeat until 5 leaf clusters exist (4 splits).

- **Verified Split History (`outputs/divisive_split_history.csv`):**

| Split Step | Parent Node (Size, SSE) | Left Child (Size, SSE) | Right Child (Size, SSE) | SSE Reduction | Total SSE After Split | K-Means Iter. |
| :---: | :--- | :--- | :--- | ---: | ---: | :---: |
| 1 | Node 0 (800, 4800.0000) | Node 1 (627, 2651.1813) | Node 2 (173, 742.2930) | 1406.5257 | 3393.4743 | 11 |
| 2 | Node 1 (627, 2651.1813) | Node 3 (436, 1339.4743) | Node 4 (191, 298.3469) | 1013.3601 | 2380.1142 | 5 |
| 3 | Node 3 (436, 1339.4743) | Node 5 (220, 110.5120) | Node 6 (216, 318.8890) | 910.0733 | 1470.0409 | 4 |
| 4 | Node 2 (173, 742.2930) | Node 7 (12, 33.1875) | Node 8 (161, 467.7413) | 241.3643 | **1228.6766** | 2 |

Notice why Divisive SSE (**1228.6766**) is slightly higher than flat K-Means (**1190.9468**): top-down bisection is **greedy**—early splits are permanent and cannot be reassigned globally later.

![Divisive Top-Down Split Tree](outputs/divisive_tree.png)

- **Divisive Cluster Profiles (`K = 5`, original units, from `outputs/divisive_cluster_profiles.csv`):**

| Cluster | Count | Share | Avg Tenure (mo) | Avg Revenue (Rs) | Avg Calls (min) | Avg Data (GB) | Avg SMS | Avg Support Calls | Top Package |
| :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 0 | 191 | 23.88% | 49.65 | 631.40 | 789.80 | 8.81 | 103.68 | 1.29 | Standard |
| 1 | 220 | 27.50% | 15.83 | 281.40 | 138.39 | 3.40 | 29.93 | 0.88 | Basic |
| 2 | 216 | 27.00% | 26.06 | 1181.51 | 387.36 | 41.01 | 51.36 | 1.38 | Premium |
| 3 | 12 | 1.50% | 39.42 | 2530.75 | 1396.60 | 75.52 | 222.00 | 8.08 | Unlimited |
| 4 | 161 | 20.12% | 28.83 | 1431.47 | 600.52 | 26.92 | 145.49 | 5.73 | Premium |

![Divisive Clustering 2D PCA Visualization](outputs/divisive_pca.png)

---

## Algorithm Comparison (K = 5)

Verified directly from `outputs/clustering_comparison.csv` and `outputs/clustering_comparison_summary.txt` (1-cluster baseline SSE = **4800.0000**):

| Method | Clusters | Total SSE (6D) | SSE Reduction vs. Baseline | Min Size | Max Size | Cluster Sizes | Cluster Shares |
| :--- | :---: | ---: | ---: | :---: | :---: | :--- | :--- |
| **K-Means** (Manual NumPy, K-means++) | 5 | **1190.9468** | **75.19%** | 12 | 224 | `0:220, 1:224, 2:191, 3:153, 4:12` | `0:27.5%, 1:28.0%, 2:23.9%, 3:19.1%, 4:1.5%` |
| **Agglomerative** (SciPy Single-Link) | 5 | **4262.3169** | **11.20%** | 1 | 787 | `1:787, 2:1, 3:2, 4:9, 5:1` | `1:98.4%, 2:0.1%, 3:0.2%, 4:1.1%, 5:0.1%` |
| **Divisive** (Bisecting K-Means) | 5 | **1228.6766** | **74.40%** | 12 | 220 | `0:191, 1:220, 2:216, 3:12, 4:161` | `0:23.9%, 1:27.5%, 2:27.0%, 3:1.5%, 4:20.1%` |

*(Note: Cluster numbers such as `0`, `1`, `2` are arbitrary labels assigned independently by each algorithm.)*

![Cluster Size Comparison Across Methods](outputs/cluster_size_comparison.png)

![Total SSE Comparison Across Methods](outputs/sse_comparison.png)

### Why SSE Alone Cannot Determine the Best Algorithm
- SSE measures squared distance to cluster **centroids** (means). Because K-Means and Divisive explicitly optimize centroid-based squared error, they naturally yield lower SSE than Single-Link.
- Single-Link optimizes nearest-neighbor distance instead, so its chaining effect leaves 787 customers inside one wide cluster (high SSE), even though it isolates extreme outliers cleanly.
- Increasing `K` always lowers SSE mathematically—even when extra splits provide little practical value.
- Good unsupervised evaluation combines SSE with **cluster-size balance**, **visual structure** (elbow, dendrogram, tree, PCA plots), and **domain readability** in original units.

---

## K-Means Stability Testing

To test how sensitive manual NumPy K-Means (`K = 5`, K-means++, `max_iter = 300`) is to random starting centroids, a separate stability test was run across **10 distinct random seeds** (`[0, 7, 13, 21, 42, 55, 77, 99, 123, 2026]`) on `data/telecom_customers_scaled.csv` without modifying `src/kmeans_clustering.py` or any original output:

- Script: [src/kmeans_stability_test.py](src/kmeans_stability_test.py)
- Detailed CSV results: [outputs/kmeans_stability_results.csv](outputs/kmeans_stability_results.csv)
- Summary report: [outputs/kmeans_stability_summary.txt](outputs/kmeans_stability_summary.txt)

### Evaluation Metrics
- **SSE comparison:** Measures within-cluster compactness across runs on the exact same 6D standardized features. Higher SSE indicates convergence to a less compact local minimum.
- **Adjusted Rand Index (ARI):** Implemented manually with NumPy (no `scikit-learn`). Because cluster numbers (`0`–`4`) are arbitrary and can swap between runs, ARI ignores label numbering and measures pairwise agreement between each run and the original `seed = 42` assignments in `outputs/kmeans_assignments.csv`, adjusted for chance (`1.000000` = identical partition up to label renaming). ARI is used here purely as an **unsupervised stability metric**, not as accuracy against ground truth.

### Verified Per-Run Results (`K = 5`, 800 Customers per Run)

| Run | Seed | Iterations | Final SSE | ARI vs. Original | Sorted Cluster Sizes |
| :---: | :---: | :---: | ---: | ---: | :--- |
| 1 | 0 | 13 | 1345.8649 | 0.870615 | `97, 128, 163, 192, 220` |
| 2 | 7 | 5 | 1190.9468 | 1.000000 | `12, 153, 191, 220, 224` |
| 3 | 13 | 3 | 1190.9468 | 1.000000 | `12, 153, 191, 220, 224` |
| 4 | 21 | 18 | 1190.9468 | 1.000000 | `12, 153, 191, 220, 224` |
| 5 | 42 *(baseline)* | 6 | 1190.9468 | 1.000000 | `12, 153, 191, 220, 224` |
| 6 | 55 | 9 | 1359.1287 | 0.903018 | `90, 102, 164, 220, 224` |
| 7 | 77 | 7 | 1359.1793 | 0.903119 | `89, 103, 164, 220, 224` |
| 8 | 99 | 15 | 1325.3181 | 0.943074 | `75, 90, 191, 220, 224` |
| 9 | 123 | 6 | 1392.7238 | 0.874633 | `106, 114, 164, 192, 224` |
| 10 | 2026 | 6 | 1190.9468 | 1.000000 | `12, 153, 191, 220, 224` |

### Summary Statistics & Interpretation
- **SSE minimum:** `1190.9468`
- **SSE maximum:** `1392.7238` (range: `201.7770`)
- **Mean SSE:** `1273.6949` (std, `ddof=0`: `84.1927`)
- **Mean ARI against original (all 10 runs):** `0.949446` (min `0.870615`, max `1.000000`)
- **Mean ARI against original (9 non-baseline seeds only):** `0.943829`
- **Exact matching partitions:** **5 out of 10 runs** (`seeds 7, 13, 21, 42, 2026`, including the original `seed = 42` baseline; 4 of 9 non-baseline seeds matched exactly)
- **Distinct SSE values / size patterns:** **6** each across the 10 runs

**Why different initializations produce different local minima:** K-Means is a greedy iterative algorithm that alternates between assigning points to the nearest centroid and recomputing centroids. Because SSE is non-convex, different K-means++ starting points can guide iterations into different **local minima** where no single move lowers SSE further, even though another partition achieves a lower global SSE. On this dataset, K-Means shows **moderately high—not perfect—stability**: 5 of 10 seeds recovered the low-SSE partition (`1190.9468`, isolating the 12-customer heavy-usage group), while the remaining 5 seeds converged to higher-SSE local minima (`1325.3181` to `1392.7238`) with minimum cluster sizes between `75` and `106`. In practice, this demonstrates why running multiple random starts and choosing the lowest-SSE result is recommended.

---

## PCA for 2D Visualization Only

All three clustering methods run strictly in the **full 6-dimensional standardized space** (`tenure_months`, `monthly_revenue`, `avg_call_minutes`, `data_usage_gb`, `sms_count`, `support_calls`).

In `src/compare_clustering.py`, **Principal Component Analysis (PCA)** is computed using NumPy SVD solely to project the 6D points onto 2D scatter plots (`kmeans_pca.png`, `agglomerative_pca.png`, `divisive_pca.png`). Together, the first two components capture **74.0%** of total variance (**PC1: 49.9%**, **PC2: 24.2%**). PCA outputs are **never** fed into clustering distance calculations or SSE metrics.

---

## Practical Applications

While this project uses synthetic data, the same clustering workflow supports several real-world telecom analytics tasks:

1. **Plan & Tariff Tailoring:** Identifying distinct usage mixes—such as light-usage budget customers, heavy mobile-data streamers, and voice-heavy long-tenure subscribers—can guide product teams in designing clearer plan tiers.
2. **Proactive Customer Support Monitoring:** Separating high-revenue accounts that also show elevated support-call counts helps operations teams review service bottlenecks and prioritize callback or troubleshooting workflows.
3. **Outlier & Anomaly Triage:** Comparing centroid-based clustering with Single-Link hierarchical clustering helps surface rare, extreme-usage accounts (for billing verification, fraud checks, or dedicated enterprise-account review) without letting those few rows distort mainstream segments.
4. **Capacity & Resource Planning:** Understanding proportions of voice-heavy vs. data-heavy subscriber groups supports network bandwidth forecasting and support-staff allocation.

---

## Repository Structure

```text
ADBMS_Project6_Team6/
├── .gitignore
├── AGENTS.md
├── README.md
├── requirements.txt
├── data/
│   ├── telecom_customers.csv           # Raw synthetic dataset (800 x 8, no PII)
│   ├── telecom_customers_scaled.csv    # Standardized 6 numeric features (ddof=0)
│   └── customer_ids.csv                # Row-aligned customer IDs
├── outputs/
│   ├── kmeans_assignments.csv
│   ├── kmeans_cluster_profiles.csv
│   ├── kmeans_elbow_values.csv
│   ├── kmeans_elbow.png
│   ├── kmeans_pca.png
│   ├── agglomerative_assignments.csv
│   ├── agglomerative_cluster_profiles.csv
│   ├── agglomerative_dendrogram.png
│   ├── agglomerative_pca.png
│   ├── divisive_assignments.csv
│   ├── divisive_cluster_profiles.csv
│   ├── divisive_split_history.csv
│   ├── divisive_tree.png
│   ├── divisive_pca.png
│   ├── cluster_size_comparison.png
│   ├── sse_comparison.png
│   ├── clustering_comparison.csv
│   ├── clustering_comparison_summary.txt
│   ├── kmeans_stability_results.csv
│   └── kmeans_stability_summary.txt
└── src/
    ├── generate_data.py                # Phase 1: Synthetic data generation
    ├── preprocess_data.py              # Phase 2: Quality checks & z-score scaling
    ├── kmeans_clustering.py            # Phase 3: Manual NumPy K-Means + elbow
    ├── agglomerative_clustering.py     # Phase 4: SciPy Single-Link + dendrogram
    ├── divisive_clustering.py          # Phase 5: Top-down bisecting K-Means + tree
    ├── compare_clustering.py           # Phase 6: Comparison, PCA plots & summary
    └── kmeans_stability_test.py        # Stability check: 10-seed K-Means + manual ARI
```

*(Local environment files such as `.venv/`, `.vscode/`, Word reports, report-generation scripts, credentials, and temporary files are excluded via `.gitignore`.)*

---

## Environment Setup (Windows PowerShell & Python 3.12)

### Python & Library Requirements
- **Tested Python version:** Python **3.12.10** (compatible with Python 3.12).
- **Libraries used by the 7 Python scripts:** `numpy`, `pandas`, `matplotlib`, `scipy`.
- **Full pinned snapshot:** `requirements.txt` (includes all packages present in the original local `.venv`).

### Step 1: Clone the Repository
```powershell
git clone <your-repo-url>
cd ADBMS_Project6_Team6
```

### Step 2: Create and Activate a Virtual Environment
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```
*(If PowerShell blocks script activation, run `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned` once and retry.)*

### Step 3: Install Dependencies
Option A — Install the exact packages needed to run the 7 Python scripts:
```powershell
python -m pip install --upgrade pip
pip install numpy pandas matplotlib scipy
```
Option B — Install the full pinned snapshot from `requirements.txt`:
```powershell
pip install -r requirements.txt
```

---

## Exact Script Execution Order

Run all scripts from the project root directory with `.venv` activated:

```powershell
python src\generate_data.py
python src\preprocess_data.py
python src\kmeans_clustering.py
python src\agglomerative_clustering.py
python src\divisive_clustering.py
python src\compare_clustering.py
python src\kmeans_stability_test.py
```

Each script reads only the outputs of previous phases and writes its own artifacts cleanly into `data/` or `outputs/`.

---

## Expected Generated Files

| Phase | Script | Generated Files |
| :---: | :--- | :--- |
| 1 | `src/generate_data.py` | `data/telecom_customers.csv` |
| 2 | `src/preprocess_data.py` | `data/telecom_customers_scaled.csv`, `data/customer_ids.csv` |
| 3 | `src/kmeans_clustering.py` | `outputs/kmeans_assignments.csv`, `outputs/kmeans_cluster_profiles.csv`, `outputs/kmeans_elbow_values.csv`, `outputs/kmeans_elbow.png` |
| 4 | `src/agglomerative_clustering.py` | `outputs/agglomerative_assignments.csv`, `outputs/agglomerative_cluster_profiles.csv`, `outputs/agglomerative_dendrogram.png` |
| 5 | `src/divisive_clustering.py` | `outputs/divisive_assignments.csv`, `outputs/divisive_cluster_profiles.csv`, `outputs/divisive_split_history.csv`, `outputs/divisive_tree.png` |
| 6 | `src/compare_clustering.py` | `outputs/clustering_comparison.csv`, `outputs/clustering_comparison_summary.txt`, `outputs/kmeans_pca.png`, `outputs/agglomerative_pca.png`, `outputs/divisive_pca.png`, `outputs/cluster_size_comparison.png`, `outputs/sse_comparison.png` |
| 7 | `src/kmeans_stability_test.py` | `outputs/kmeans_stability_results.csv`, `outputs/kmeans_stability_summary.txt` |

---

## Limitations and Future Enhancements

### Limitations
- **Synthetic dataset:** Results demonstrate algorithm behavior on modeled telecom usage, not real-world operator populations.
- **No ground truth or causation:** Cluster labels reflect geometric similarity only; no supervised accuracy, confusion matrix, or causal claims apply.
- **Initialization sensitivity (not perfect stability):** While a 10-seed K-Means initialization stability test has been completed (see [K-Means Stability Testing](#k-means-stability-testing)), 5 of 10 seeds converged to higher-SSE local minima (`1325.3181` to `1392.7238`). Bootstrap resampling, subsampling stability, and stability testing for the other algorithms have not yet been performed.
- **Algorithm assumptions:** K-Means assumes roughly spherical clusters and requires `K` in advance; Single-Link suffers from chaining; Divisive top-down splitting is greedy and cannot undo earlier splits.
- **Limited internal metrics:** Comparison currently relies on SSE, cluster sizes, visual plots, and original-unit profiles; metrics such as Silhouette Score, Davies-Bouldin Index, or Calinski-Harabasz Index are not yet included.
- **2D PCA information loss:** PCA preserves **74.0%** of total variance in 2D (`26.0%` is not shown in the scatter plots).

### Future Enhancements
- Add internal validation indices (Silhouette Score, Davies-Bouldin Index, Calinski-Harabasz Index) implemented in NumPy/SciPy.
- Compare additional linkage criteria (`complete`, `average`, `ward`) against `single` linkage to illustrate chaining mitigation.
- Explore density-based clustering (e.g., DBSCAN) for handling noise and non-spherical usage patterns.
- Extend with an interactive dashboard or SQL/DBMS staging pipeline demonstrating direct database-to-clustering integration.

---

## References and Acknowledgements

- MacQueen, J. (1967). *Some methods for classification and analysis of multivariate observations.* Proceedings of the 5th Berkeley Symposium on Mathematical Statistics and Probability.
- Arthur, D., & Vassilvitskii, S. (2007). *k-means++: The advantages of careful seeding.* Proceedings of the 18th Annual ACM-SIAM Symposium on Discrete Algorithms (SODA).
- Han, J., Kamber, M., & Pei, J. *Data Mining: Concepts and Techniques.* Morgan Kaufmann.
- Tan, P.-N., Steinbach, M., & Kumar, V. *Introduction to Data Mining.* Pearson.
- NumPy, pandas, SciPy (`scipy.cluster.hierarchy`), and Matplotlib official documentation.
- **Acknowledgements:** Prepared for **ADBMS Project 6 (Team 6)**, MCA Semester 1, following simple, transparent, viva-friendly Python practices.
