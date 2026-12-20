# Project 6 Rules - ADBMS Team 6

- Topic: Telecom Customer Segmentation (K-Means, Agglomerative Single-Link, Divisive).
- Environment: Windows local .venv (Python 3). Save charts to outputs/ (dpi=200, plt.close()).
- Data rule: Reproducible synthetic dataset (seed=42, 800 rows, 6+ usage features + package, NO PII).
- Never include customer_id or text IDs in clustering distance calculations.
- Always profile raw scale differences FIRST, then apply StandardScaler before all 3 methods.
- Agglomerative MUST use method="single" with a readable truncated dendrogram and chaining note.
- Divisive MUST start with all rows in 1 cluster, recursively bisect highest-SSE cluster, log splits.
- Explain customer profiles in ORIGINAL units (Rs, minutes, GB, months). PCA is for 2D plots ONLY.
- Never compute Accuracy or Confusion Matrix (unsupervised!). Never claim causation or ground truth.
- Code style: Simple, commented, beginner-friendly Python an MCA Sem-1 student can explain in viva.
- Quota rule: Do NOT run pip install or long terminal loops unless I explicitly ask.
