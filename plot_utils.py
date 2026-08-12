# plot_utils.py
"""Academic-style plotting utilities."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Academic color palette
COLORS = {
    "deepsmca": "#2563EB",
    "deepsynergy": "#DC2626",
    "svm": "#059669",
    "rf": "#D97706",
    "knn": "#7C3AED",
    "mlp": "#DB2777",
    "d1": "#3B82F6",
    "d2": "#10B981",
    "d3": "#F59E0B",
}

def setup_style():
    """Configure matplotlib for academic publication."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 11,
        "axes.labelsize": 12,
        "axes.titlesize": 13,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

setup_style()


def save_roc_comparison(roc_data, save_path):
    """Plot ROC curves for multiple methods on one figure.

    Args:
        roc_data: list of (fpr, tpr, auc, label, color)
        save_path: output PNG path
    """
    fig, ax = plt.subplots(figsize=(6, 5.5))
    for fpr, tpr, auc_val, label, color in roc_data:
        ax.plot(fpr, tpr, color=color, linewidth=1.8,
                label=f"{label} (AUC = {auc_val:.4f})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=0.8, alpha=0.5)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve Comparison")
    ax.legend(loc="lower right")
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.02])
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
