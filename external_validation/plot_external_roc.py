"""Render the ROC curve for the D1-only external validation control."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from plot_utils import save_roc_comparison  # noqa: E402

RESULTS_DIR = os.path.join(HERE, "results")

fpr = np.load(os.path.join(RESULTS_DIR, "dim1_roc_fpr.npy"))
tpr = np.load(os.path.join(RESULTS_DIR, "dim1_roc_tpr.npy"))

metrics = {}
with open(os.path.join(RESULTS_DIR, "dim1_external_validation_metrics.csv"), encoding="utf-8") as f:
    next(f)
    for line in f:
        k, v = line.strip().split(",")
        metrics[k] = float(v)

out_path = os.path.join(RESULTS_DIR, "roc_dim1_external_validation.png")
save_roc_comparison(
    [(fpr, tpr, metrics["AUC"], "DeepSMCA (D1) — external set", "#2563EB")],
    out_path,
)
print(f"saved {out_path}")
