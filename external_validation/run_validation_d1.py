"""External validation of the D1-only (molecular descriptor) sub-model.

Reported as a control alongside the D1+D2 main result (run_validation_d1d2.py):
it isolates how much of the external performance comes from molecular structure
alone, before the ADMET modality is added.
"""
import csv
import sys
import os

import numpy as np
import torch
import joblib
from torch.nn import functional as F
from sklearn.metrics import (
    roc_auc_score, roc_curve, accuracy_score, f1_score,
    precision_score, recall_score, matthews_corrcoef, confusion_matrix,
)

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import config  # noqa: E402

# CompatModel is the D1 sub-model architecture, defined in the primary project.
sys.path.insert(0, config.DIM1_DIR)

from rdkit import Chem  # noqa: E402
from rdkit.ML.Descriptors import MoleculeDescriptors  # noqa: E402
from model.models import CompatModel  # noqa: E402

DATA_DIR = os.path.join(HERE, "data")
RESULTS_DIR = os.path.join(HERE, "results")
DATA_CSV = os.path.join(DATA_DIR, "external_test_set.csv")
FEATURE_COLUMNS_TXT = os.path.join(DATA_DIR, "dim1_feature_columns.txt")
MODEL_PATH = os.path.join(config.DIM1_DIR, "checkpoints", "ResNet")
SCALER_PATH = os.path.join(config.DIM1_DIR, "checkpoints", "minmaxscaler.pkl")


def load_feature_columns():
    with open(FEATURE_COLUMNS_TXT, encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def compute_descriptors(smiles, calculator):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"RDKit failed to parse SMILES: {smiles}")
    return calculator.CalcDescriptors(mol)


def load_data():
    rows = []
    with open(DATA_CSV, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append(row)
    return rows


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = CompatModel("ResNet")
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model = model.to(device)
    model.eval()

    scaler = joblib.load(SCALER_PATH)
    feature_columns = load_feature_columns()
    calculator = MoleculeDescriptors.MolecularDescriptorCalculator(feature_columns)

    rows = load_data()
    y_true, y_score, compounds, skipped = [], [], [], []

    for row in rows:
        smiles = row["smiles"]
        mol_ok = True
        try:
            feat = compute_descriptors(smiles, calculator)
            feat = np.array(list(feat), dtype=np.float64)
            if not np.all(np.isfinite(feat)):
                feat = np.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0)
        except Exception:
            mol_ok = False

        if not mol_ok:
            skipped.append((row["compound"], "descriptor_failed"))
            continue

        scaled = scaler.transform([feat])
        tensor = torch.tensor(scaled, dtype=torch.float, device=device)
        with torch.no_grad():
            out = model(tensor)
            prob = F.softmax(out, dim=1).cpu().numpy()[0]

        y_true.append(int(row["label"]))
        y_score.append(float(prob[1]))  # P(Anti-Aging)
        compounds.append(row["compound"])

    y_true = np.array(y_true)
    y_score = np.array(y_score)
    y_pred = (y_score >= 0.5).astype(int)

    auc = roc_auc_score(y_true, y_score)
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred)
    rec = recall_score(y_true, y_pred)
    mcc = matthews_corrcoef(y_true, y_pred)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    specificity = tn / (tn + fp)

    print(f"n_samples={len(y_true)}  (positives={int(y_true.sum())}, negatives={int((1-y_true).sum())})")
    print(f"skipped={len(skipped)}: {skipped}")
    print(f"AUC={auc:.4f}")
    print(f"ACC={acc:.4f}")
    print(f"F1={f1:.4f}")
    print(f"Precision={prec:.4f}")
    print(f"Recall/Sensitivity={rec:.4f}")
    print(f"Specificity={specificity:.4f}")
    print(f"MCC={mcc:.4f}")
    print(f"Confusion matrix: TN={tn} FP={fp} FN={fn} TP={tp}")

    fpr, tpr, _ = roc_curve(y_true, y_score)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, "dim1_external_validation_metrics.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["metric", "value"])
        for k, v in [("AUC", auc), ("ACC", acc), ("F1", f1), ("Precision", prec),
                     ("Recall", rec), ("Specificity", specificity), ("MCC", mcc),
                     ("n_samples", len(y_true)), ("n_positive", int(y_true.sum())),
                     ("n_negative", int((1 - y_true).sum())), ("n_skipped", len(skipped))]:
            w.writerow([k, v])

    with open(os.path.join(RESULTS_DIR, "dim1_external_validation_predictions.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["compound", "y_true", "y_score", "y_pred"])
        for c, yt, ys, yp in zip(compounds, y_true, y_score, y_pred):
            w.writerow([c, yt, ys, yp])

    np.save(os.path.join(RESULTS_DIR, "dim1_roc_fpr.npy"), fpr)
    np.save(os.path.join(RESULTS_DIR, "dim1_roc_tpr.npy"), tpr)
    print(f"saved metrics, per-compound predictions and ROC arrays -> {RESULTS_DIR}")


if __name__ == "__main__":
    main()
