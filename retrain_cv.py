# retrain_cv.py
"""Retrain DeepSMCA under 5-fold stratified cross-validation.

The primary results are reported on a single train/validation split. Because the
dataset is class-imbalanced (78.2% positive), this script re-estimates DeepSMCA's
performance under a protocol designed for that setting, so that the comparison
against the baselines can be reported as mean +/- std rather than as a single
split:

- inverse-frequency class weighting in the cross-entropy loss;
- early stopping on validation AUC rather than accuracy, since accuracy is
  dominated by the majority class;
- 5-fold stratified cross-validation with independent retraining per fold;
- decision threshold selected by Youden's J on the held-out fold.
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, matthews_corrcoef, roc_curve,
)

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config
from data_loader import load_all_data, DeepSMCADataset
from model_def import DeepSMCAModel
from plot_utils import setup_style, save_roc_comparison

setup_style()


def evaluate_predictions(y_true, y_pred, y_prob=None):
    """Compute classification metrics."""
    metrics = {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "Recall": recall_score(y_true, y_pred, average="weighted", zero_division=0),
        "F1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "Specificity": recall_score(y_true, y_pred, pos_label=0, zero_division=0),
        "MCC": matthews_corrcoef(y_true, y_pred),
    }
    if y_prob is not None:
        metrics["AUC"] = roc_auc_score(y_true, y_prob)
    return metrics


def train_one_fold(train_names, valid_names, d1_dict, d2_dict, d3_dict, labels_dict,
                   device, epochs=100, lr=5e-5, patience=20):
    """Train DeepSMCA on one fold with class-weighted loss and AUC early stopping."""
    train_ds = DeepSMCADataset(train_names, d1_dict, d2_dict, d3_dict, labels_dict)
    valid_ds = DeepSMCADataset(valid_names, d1_dict, d2_dict, d3_dict, labels_dict)
    train_dl = DataLoader(train_ds, batch_size=32, shuffle=True)
    valid_dl = DataLoader(valid_ds, batch_size=64, shuffle=False)

    # Class weights: inverse frequency
    y_train = np.array([labels_dict[n] for n in train_ds.names])
    n_neg = int(sum(y_train == 0))
    n_pos = int(sum(y_train == 1))
    w_neg = len(y_train) / (2.0 * n_neg)
    w_pos = len(y_train) / (2.0 * n_pos)
    class_weight = torch.tensor([w_neg, w_pos], dtype=torch.float32).to(device)

    model = DeepSMCAModel().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    loss_func = nn.CrossEntropyLoss(weight=class_weight)

    best_auc = 0.0
    best_state = None
    no_improve = 0

    for epoch in range(epochs):
        # Train
        model.train()
        for d1, d2, d3, label in train_dl:
            d1, d2, d3, label = d1.to(device), d2.to(device), d3.to(device), label.to(device)
            optimizer.zero_grad()
            output = model(d1, d2, d3)
            loss = loss_func(output, label)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()

        # Validate
        model.eval()
        all_labels, all_probs = [], []
        with torch.no_grad():
            for d1, d2, d3, label in valid_dl:
                d1, d2, d3 = d1.to(device), d2.to(device), d3.to(device)
                output = model(d1, d2, d3)
                probs = torch.softmax(output, dim=1)[:, 1].cpu().numpy()
                all_labels.extend(label.numpy())
                all_probs.extend(probs)

        auc = roc_auc_score(all_labels, all_probs)
        if auc > best_auc:
            best_auc = auc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    # Load best model
    model.load_state_dict(best_state)
    model.eval()

    # Final evaluation
    all_labels, all_probs = [], []
    with torch.no_grad():
        for d1, d2, d3, label in valid_dl:
            d1, d2, d3 = d1.to(device), d2.to(device), d3.to(device)
            output = model(d1, d2, d3)
            probs = torch.softmax(output, dim=1)[:, 1].cpu().numpy()
            all_labels.extend(label.numpy())
            all_probs.extend(probs)

    y_true = np.array(all_labels)
    y_prob = np.array(all_probs)

    # Default threshold (argmax)
    y_pred_default = (y_prob >= 0.5).astype(int)
    metrics_default = evaluate_predictions(y_true, y_pred_default, y_prob)

    # Optimal threshold (Youden's J)
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    j_scores = tpr - fpr
    opt_idx = np.argmax(j_scores)
    opt_threshold = thresholds[opt_idx]
    y_pred_optimal = (y_prob >= opt_threshold).astype(int)
    metrics_optimal = evaluate_predictions(y_true, y_pred_optimal, y_prob)

    return metrics_default, metrics_optimal, best_auc, y_true, y_prob, model


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    (train_names, valid_names, d1_dict, d2_dict, d3_dict,
     labels_dict, _, _, _, _) = load_all_data(str(device))

    # Combine all data for CV
    all_names = train_names + valid_names
    all_labels = np.array([labels_dict[n] for n in all_names])
    n_pos = int(sum(all_labels == 1))
    n_neg = int(sum(all_labels == 0))
    print(f"Total: {len(all_names)} samples ({n_pos} pos / {n_neg} neg)")
    print(f"Class ratio: {n_pos/n_neg:.1f}:1")
    print("Training with inverse-frequency class weights")

    skf = StratifiedKFold(n_splits=config.N_FOLDS, shuffle=True, random_state=config.RANDOM_SEED)

    fold_defaults = []
    fold_optimals = []
    roc_data = []

    for fold_i, (train_idx, val_idx) in enumerate(skf.split(all_names, all_labels)):
        print(f"\n{'='*50}")
        print(f"  Fold {fold_i + 1}/{config.N_FOLDS}")
        print(f"{'='*50}")
        fold_train = [all_names[i] for i in train_idx]
        fold_valid = [all_names[i] for i in val_idx]

        y_tr = sum(labels_dict[n] for n in fold_train)
        y_va = sum(labels_dict[n] for n in fold_valid)
        print(f"  Train: {len(fold_train)} ({y_tr} pos / {len(fold_train)-y_tr} neg)")
        print(f"  Valid: {len(fold_valid)} ({y_va} pos / {len(fold_valid)-y_va} neg)")

        m_def, m_opt, best_auc, y_true, y_prob, _ = train_one_fold(
            fold_train, fold_valid, d1_dict, d2_dict, d3_dict, labels_dict,
            device, epochs=100, lr=5e-5, patience=20,
        )
        fold_defaults.append(m_def)
        fold_optimals.append(m_opt)

        fpr, tpr, _ = roc_curve(y_true, y_prob)
        roc_data.append((fpr, tpr, m_opt["AUC"], f"Fold {fold_i+1}", None))

        print(f"  Default:  Acc={m_def['Accuracy']:.4f} AUC={m_def['AUC']:.4f} "
              f"Spec={m_def['Specificity']:.4f} MCC={m_def['MCC']:.4f}")
        print(f"  Optimal:  Acc={m_opt['Accuracy']:.4f} AUC={m_opt['AUC']:.4f} "
              f"Spec={m_opt['Specificity']:.4f} MCC={m_opt['MCC']:.4f}")

    # ── Summary ──────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("DeepSMCA (Retrained) — 5-Fold CV Summary")
    print(f"{'='*60}")

    rows = []
    for label, fold_list in [("Default threshold", fold_defaults),
                              ("Optimal threshold", fold_optimals)]:
        print(f"\n{label}:")
        row = {"Variant": label}
        for metric in ["Accuracy", "Precision", "Recall", "F1", "AUC", "Specificity", "MCC"]:
            vals = [f[metric] for f in fold_list]
            mean, std = np.mean(vals), np.std(vals)
            row[metric] = f"{mean:.4f} +/- {std:.4f}"
            print(f"  {metric:12s}: {mean:.4f} +/- {std:.4f}")
        rows.append(row)

    # Save results
    df = pd.DataFrame(rows).set_index("Variant")
    csv_path = os.path.join(config.TABLES_DIR, "deepsmca_retrained_cv.csv")
    df.to_csv(csv_path)
    print(f"\nResults saved to {csv_path}")

    # Save per-fold ROC
    colors = ["#2563EB", "#DC2626", "#059669", "#D97706", "#7C3AED"]
    roc_colored = [(fpr, tpr, auc, label, colors[i])
                   for i, (fpr, tpr, auc, label, _) in enumerate(roc_data)]
    roc_path = os.path.join(config.FIGURES_DIR, "roc_deepsmca_retrained_cv.png")
    save_roc_comparison(roc_colored, roc_path)
    print(f"ROC plot saved to {roc_path}")


if __name__ == "__main__":
    main()
