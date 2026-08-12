"""Scatter plots of Bliss synergy scores against the Loewe-like and HSA references."""
import os
import sys

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from plot_utils import setup_style  # noqa: E402

setup_style()

RESULTS_DIR = os.path.join(HERE, "results")
df = pd.read_csv(os.path.join(RESULTS_DIR, "synergy_scores_all_pairs.csv"))

fig, axes = plt.subplots(1, 2, figsize=(11, 5))

for ax, col, label, color in [
    (axes[0], "Loewe_like_score", "Loewe-like (dose-additive proxy)", "#2563EB"),
    (axes[1], "HSA_score", "HSA (highest single agent)", "#D97706"),
]:
    ax.scatter(df["Bliss_score"], df[col], s=3, alpha=0.15, color=color, linewidths=0)
    ax.set_xlabel("Bliss synergy score")
    ax.set_ylabel(f"{label} synergy score")
    lims = [min(df["Bliss_score"].min(), df[col].min()), max(df["Bliss_score"].max(), df[col].max())]
    ax.plot(lims, lims, "k--", linewidth=0.8, alpha=0.5)
    ax.set_title(label)

plt.tight_layout()
out_path = os.path.join(RESULTS_DIR, "synergy_score_comparison.png")
plt.savefig(out_path)
plt.close()
print(f"saved {out_path}")
