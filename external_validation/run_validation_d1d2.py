"""External validation of the D1+D2 (descriptor + ADMET) sub-model.

This is the main external-validation result. The full tri-modal DeepSMCA cannot
be evaluated on this set: its D3 modality is a protein-protein interaction
network built from a compound's documented targets, and only 16 of the 85
external compounds have enough target annotation for such a network to exist
(see run_validation_full.py). The D1+D2 sub-model, already trained as part of the
ablation study, is therefore used instead -- its ADMET modality can be computed
for every external compound through ADMETlab 2.0.

D1 descriptors are computed from SMILES with RDKit; D2 parameters are taken from
the ADMETlab output. Both are normalized with the MinMax scalers fitted during
training, and the network weights are loaded unchanged. The reported figures thus
describe the generalization of a reduced sub-model, not of the full tri-modal
architecture.
"""
import os
import sys

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.nn import functional as F
from torchvision.models import resnet18
from rdkit import Chem
from rdkit.ML.Descriptors import MoleculeDescriptors
from sklearn.metrics import (
    roc_auc_score, roc_curve, accuracy_score, f1_score,
    precision_score, recall_score, matthews_corrcoef, confusion_matrix,
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import config  # noqa: E402

DATA_DIR = os.path.join(HERE, "data")
RESULTS_DIR = os.path.join(HERE, "results")
EXTERNAL_SET_CSV = os.path.join(DATA_DIR, "external_test_set.csv")
D2_ADMET_CSV = os.path.join(DATA_DIR, "external_d2_admet.csv")
D1_COLUMNS_TXT = os.path.join(DATA_DIR, "dim1_feature_columns.txt")
D2_COLUMNS_TXT = os.path.join(DATA_DIR, "d2_feature_columns.txt")

CHECKPOINT_DIR = os.path.join(config.DIM12_DIR, "checkpoints")
MODEL_WEIGHTS = os.path.join(CHECKPOINT_DIR, "ResNet")
D1_SCALER = os.path.join(CHECKPOINT_DIR, "minmaxscaler1.pkl")
D2_SCALER = os.path.join(CHECKPOINT_DIR, "minmaxscaler2.pkl")

PERCENT_COLUMNS = ("PPB", "Fu")  # ADMETlab reports these as percentage strings


class BiModalModel(nn.Module):
    """D1+D2 ablation architecture, as trained in the primary project."""

    def __init__(self):
        super().__init__()
        self.dense1 = nn.Linear(208, 512)
        self.dense2 = nn.Linear(84, 512)
        self.final_dense = nn.Linear(512, 1024)
        self.f_count = 2
        self.conv = nn.Conv2d(self.f_count, 3, 1)
        self.classifier = resnet18(num_classes=2)
        self.norm1 = nn.BatchNorm1d(512)
        self.norm2 = nn.BatchNorm1d(512)
        self.dropout = nn.Dropout(0.1)
        self.relu = nn.ReLU()

    def forward(self, d1, d2):
        x1 = self.norm1(torch.sigmoid(self.dense1(d1)))
        x2 = self.dropout(self.norm2(self.relu(self.dense2(d2))))
        x = torch.stack([x1, x2], dim=1)
        x = self.final_dense(x)
        x = x.view(-1, self.f_count, 32, 32)
        return self.classifier(self.conv(x))


def read_columns(path):
    with open(path, encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def strip_percent(value):
    """ADMETlab writes PPB/Fu as e.g. '95%'; convert to a fraction."""
    return float(str(value)[:-1]) * 0.01


def compute_d1(smiles, calculator):
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return None
    feat = np.array(calculator.CalcDescriptors(mol), dtype=np.float64)
    return np.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0)


def compute_d2(admet_row, columns):
    values = [strip_percent(admet_row[c]) if c in PERCENT_COLUMNS else admet_row[c]
              for c in columns]
    feat = np.array(values, dtype=np.float64)
    return np.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0)


def main():
    d1_columns = read_columns(D1_COLUMNS_TXT)
    d2_columns = read_columns(D2_COLUMNS_TXT)
    calculator = MoleculeDescriptors.MolecularDescriptorCalculator(d1_columns)
    d1_scaler = joblib.load(D1_SCALER)
    d2_scaler = joblib.load(D2_SCALER)

    model = BiModalModel()
    model.load_state_dict(torch.load(MODEL_WEIGHTS, map_location="cpu"))
    model.eval()

    external = pd.read_csv(EXTERNAL_SET_CSV)
    admet = {row["compound"]: row.to_dict()
             for _, row in pd.read_csv(D2_ADMET_CSV).iterrows()}

    rows, skipped = [], []
    for _, row in external.iterrows():
        compound = row["compound"]
        if compound not in admet:
            skipped.append((compound, "no_admet_data"))
            continue
        d1 = compute_d1(row["smiles"], calculator)
        if d1 is None:
            skipped.append((compound, "smiles_parse_failed"))
            continue
        t1 = torch.tensor(d1_scaler.transform([d1]), dtype=torch.float)
        t2 = torch.tensor(d2_scaler.transform([compute_d2(admet[compound], d2_columns)]),
                          dtype=torch.float)
        with torch.no_grad():
            prob = float(F.softmax(model(t1, t2), dim=1)[0, 1])
        rows.append((compound, int(row["label"]), prob))

    predictions = pd.DataFrame(rows, columns=["compound", "y_true", "y_score"])
    predictions["y_pred"] = (predictions["y_score"] >= 0.5).astype(int)

    y_true = predictions["y_true"].values
    y_score = predictions["y_score"].values
    y_pred = predictions["y_pred"].values
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    metrics = {
        "AUC": roc_auc_score(y_true, y_score),
        "ACC": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred),
        "Recall": recall_score(y_true, y_pred),
        "Specificity": tn / (tn + fp),
        "F1": f1_score(y_true, y_pred),
        "MCC": matthews_corrcoef(y_true, y_pred),
        "n": len(predictions),
        "n_pos": int(y_true.sum()),
        "n_neg": int((y_true == 0).sum()),
        "n_skipped": len(skipped),
    }

    os.makedirs(RESULTS_DIR, exist_ok=True)
    predictions.to_csv(os.path.join(RESULTS_DIR, "dim12_external_validation_predictions.csv"),
                       index=False)
    pd.DataFrame(metrics.items(), columns=["metric", "value"]).to_csv(
        os.path.join(RESULTS_DIR, "dim12_external_validation_metrics.csv"), index=False)

    for key in ["AUC", "ACC", "Precision", "Recall", "Specificity", "F1", "MCC"]:
        print(f"{key}={metrics[key]:.4f}")
    print(f"n={metrics['n']} (positives {metrics['n_pos']} / negatives {metrics['n_neg']}), "
          f"skipped {metrics['n_skipped']}: {skipped}")

    fpr, tpr, _ = roc_curve(y_true, y_score)
    plt.figure(figsize=(5.2, 5))
    plt.plot(fpr, tpr, color="#2b6cb0", lw=2.2,
             label=f"DeepSMCA (D1+D2)  AUC = {metrics['AUC']:.3f}")
    plt.plot([0, 1], [0, 1], "--", color="gray", lw=1)
    plt.xlabel("False Positive Rate", fontsize=12)
    plt.ylabel("True Positive Rate", fontsize=12)
    plt.xlim(0, 1)
    plt.ylim(0, 1.02)
    plt.legend(loc="lower right", fontsize=10, frameon=True)
    plt.tight_layout()
    roc_path = os.path.join(RESULTS_DIR, "roc_dim12_external_validation.png")
    plt.savefig(roc_path, dpi=300)
    plt.close()
    print(f"saved ROC -> {roc_path}")


if __name__ == "__main__":
    main()
