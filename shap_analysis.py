# shap_analysis.py
"""Post-hoc interpretability analysis of the trained DeepSMCA model with SHAP.

Attribution is computed with a KernelExplainer over the concatenated
D1+D2+D3 input space, and reported as:
- a beeswarm summary of per-feature SHAP values;
- the twenty features with the largest mean |SHAP|, coloured by modality;
- the share of total attribution carried by each of D1, D2 and D3;
- waterfall attributions for a representative positive and negative compound.
"""

import os
import sys
import warnings
import numpy as np
import torch
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config
from data_loader import load_all_data
from model_def import DeepSMCAModel
from plot_utils import setup_style, COLORS

setup_style()


def pool_d3(d3_array):
    """Pool D3 from (2639, 32) to (2639,) using mean, matching model's AvgPool1d(32)."""
    return d3_array.mean(axis=-1)


def prepare_shap_data(d1_dict, d2_dict, d3_dict, names):
    """Concatenate D1(208) + D2(84) + D3_pooled(2639) = 2931 dim vector."""
    X = []
    for name in names:
        d1 = d1_dict[name]  # (208,)
        d2 = d2_dict[name]  # (84,)
        d3 = pool_d3(d3_dict[name])  # (2639,)
        X.append(np.concatenate([d1, d2, d3]))
    return np.array(X, dtype=np.float32)


def build_feature_names(d1_names, d2_cols):
    """Build full feature name list with dimension prefixes."""
    names = [f"D1:{n}" for n in d1_names]
    names += [f"D2:{c}" for c in d2_cols]
    names += [f"D3:node_{i}" for i in range(config.D3_NODES)]
    return names


def main():
    device = torch.device(config.DEVICE if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Load data
    (train_names, valid_names, d1_dict, d2_dict, d3_dict,
     labels_dict, d1_scaler, d2_scaler, d1_feature_names, d2_cols) = load_all_data(str(device))

    # Load model
    model = DeepSMCAModel().to(device)
    state_dict = torch.load(config.RESNET_WEIGHTS, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()

    # Prepare data
    X_train = prepare_shap_data(d1_dict, d2_dict, d3_dict, train_names)
    X_valid = prepare_shap_data(d1_dict, d2_dict, d3_dict, valid_names)
    feature_names = build_feature_names(d1_feature_names, d2_cols)

    print(f"SHAP input shape: train={X_train.shape}, valid={X_valid.shape}")
    print(f"Feature dimensions: D1=208, D2={len(d2_cols)}, D3={config.D3_NODES}")

    # Build prediction function
    def predict_fn(X):
        X_t = torch.tensor(X, dtype=torch.float32).to(device)
        with torch.no_grad():
            output = model.forward_concat(X_t)
            probs = torch.softmax(output, dim=1)[:, 1].cpu().numpy()
        return probs

    # Use KernelExplainer with kmeans background
    print("\nComputing SHAP background (kmeans, k=50)...")
    background = shap.kmeans(X_train, 50)

    print("Creating KernelExplainer...")
    explainer = shap.KernelExplainer(predict_fn, background)

    # Explain validation set (or a subset if too large)
    n_explain = min(len(X_valid), 100)
    print(f"Computing SHAP values for {n_explain} samples (this may take a while)...")
    shap_values = explainer.shap_values(X_valid[:n_explain], nsamples=200)

    # Save raw SHAP values
    np.save(os.path.join(config.SHAP_DIR, "shap_values.npy"), shap_values)
    np.save(os.path.join(config.SHAP_DIR, "X_explain.npy"), X_valid[:n_explain])

    # ── Summary plot (beeswarm) ──────────────────────────────────────────
    print("\nGenerating SHAP summary plot...")
    # Only show top features for readability
    fig, ax = plt.subplots(figsize=(10, 8))
    shap.summary_plot(
        shap_values, X_valid[:n_explain],
        feature_names=feature_names,
        max_display=30, show=False,
    )
    plt.tight_layout()
    plt.savefig(os.path.join(config.FIGURES_DIR, "shap_summary_beeswarm.png"))
    plt.close("all")

    # ── Bar plot (mean |SHAP|) ───────────────────────────────────────────
    print("Generating SHAP bar plot (top 20)...")
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    top_idx = np.argsort(mean_abs_shap)[::-1][:20]

    fig, ax = plt.subplots(figsize=(8, 6))
    top_names = [feature_names[i] for i in top_idx]
    top_vals = mean_abs_shap[top_idx]

    # Color by dimension
    bar_colors = []
    for name in top_names:
        if name.startswith("D1:"):
            bar_colors.append(COLORS["d1"])
        elif name.startswith("D2:"):
            bar_colors.append(COLORS["d2"])
        else:
            bar_colors.append(COLORS["d3"])

    ax.barh(range(len(top_names)), top_vals[::-1], color=bar_colors[::-1], alpha=0.85)
    ax.set_yticks(range(len(top_names)))
    ax.set_yticklabels(top_names[::-1], fontsize=9)
    ax.set_xlabel("Mean |SHAP value|")
    ax.set_title("Top 20 Feature Importance (SHAP)")

    # Legend for dimensions
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=COLORS["d1"], label="D1: Molecular Descriptors"),
        Patch(facecolor=COLORS["d2"], label="D2: ADMET Parameters"),
        Patch(facecolor=COLORS["d3"], label="D3: PPI Network"),
    ]
    ax.legend(handles=legend_elements, loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(config.FIGURES_DIR, "shap_top20_bar.png"))
    plt.close()

    # ── Dimension contribution analysis ──────────────────────────────────
    print("Analyzing dimension contributions...")
    d1_end = 208
    d2_end = 208 + len(d2_cols)

    d1_contrib = np.abs(shap_values[:, :d1_end]).sum()
    d2_contrib = np.abs(shap_values[:, d1_end:d2_end]).sum()
    d3_contrib = np.abs(shap_values[:, d2_end:]).sum()
    total = d1_contrib + d2_contrib + d3_contrib

    dim_results = {
        "D1 (Molecular Descriptors)": d1_contrib / total * 100,
        "D2 (ADMET Parameters)": d2_contrib / total * 100,
        "D3 (PPI Network)": d3_contrib / total * 100,
    }

    print(f"  D1 contribution: {dim_results['D1 (Molecular Descriptors)']:.1f}%")
    print(f"  D2 contribution: {dim_results['D2 (ADMET Parameters)']:.1f}%")
    print(f"  D3 contribution: {dim_results['D3 (PPI Network)']:.1f}%")

    # Pie chart
    fig, ax = plt.subplots(figsize=(6, 5))
    colors_pie = [COLORS["d1"], COLORS["d2"], COLORS["d3"]]
    wedges, texts, autotexts = ax.pie(
        list(dim_results.values()),
        labels=list(dim_results.keys()),
        colors=colors_pie,
        autopct="%1.1f%%",
        startangle=90,
        pctdistance=0.7,
    )
    ax.set_title("Feature Dimension Contribution (SHAP)")
    plt.tight_layout()
    plt.savefig(os.path.join(config.FIGURES_DIR, "shap_dimension_contribution.png"))
    plt.close()

    # Save dimension stats
    import pandas as pd
    dim_df = pd.DataFrame({
        "Dimension": list(dim_results.keys()),
        "Contribution (%)": [f"{v:.1f}" for v in dim_results.values()],
        "Sum |SHAP|": [f"{v:.4f}" for v in [d1_contrib, d2_contrib, d3_contrib]],
    })
    dim_df.to_csv(os.path.join(config.TABLES_DIR, "dimension_contributions.csv"), index=False)

    # ── Waterfall plots for representative samples ───────────────────────
    print("Generating waterfall plots for representative samples...")
    y_valid_arr = np.array([labels_dict[n] for n in valid_names[:n_explain]])

    # Pick one positive and one negative sample
    pos_indices = np.where(y_valid_arr == 1)[0]
    neg_indices = np.where(y_valid_arr == 0)[0]

    for label_name, indices in [("positive", pos_indices), ("negative", neg_indices)]:
        if len(indices) == 0:
            continue
        idx = indices[0]
        explanation = shap.Explanation(
            values=shap_values[idx],
            base_values=explainer.expected_value,
            data=X_valid[idx],
            feature_names=feature_names,
        )
        fig, ax = plt.subplots(figsize=(10, 8))
        shap.plots.waterfall(explanation, max_display=15, show=False)
        plt.title(f"SHAP Waterfall — {label_name.capitalize()} Sample")
        plt.tight_layout()
        plt.savefig(os.path.join(config.FIGURES_DIR, f"shap_waterfall_{label_name}.png"))
        plt.close("all")
        print(f"  Waterfall ({label_name}) saved")

    # ── Class distribution chart ─────────────────────────────────────────
    print("Generating class distribution chart...")
    fig, ax = plt.subplots(figsize=(6, 4))
    labels_all = ["Anti-Aging\n(Positive)", "No-Anti-Aging\n(Negative)"]
    train_pos = sum(1 for n in train_names if labels_dict[n] == 1)
    train_neg = sum(1 for n in train_names if labels_dict[n] == 0)
    valid_pos = sum(1 for n in valid_names if labels_dict[n] == 1)
    valid_neg = sum(1 for n in valid_names if labels_dict[n] == 0)

    x_pos = np.arange(2)
    w = 0.35
    bars1 = ax.bar(x_pos - w / 2, [train_pos, train_neg], w,
                   label="Training", color=COLORS["d1"], alpha=0.85)
    bars2 = ax.bar(x_pos + w / 2, [valid_pos, valid_neg], w,
                   label="Validation", color=COLORS["d3"], alpha=0.85)
    for bars in [bars1, bars2]:
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 5,
                    str(int(bar.get_height())), ha="center", va="bottom", fontsize=10)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels_all)
    ax.set_ylabel("Number of Compounds")
    ax.set_title("Dataset Class Distribution")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(config.FIGURES_DIR, "class_distribution.png"))
    plt.close()

    print(f"\nAll SHAP results saved to {config.FIGURES_DIR} and {config.SHAP_DIR}")


if __name__ == "__main__":
    main()
