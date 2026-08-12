"""Pipeline check for the D1 external-validation code path.

Runs the exact model, scaler and feature-construction code used by
run_validation_d1.py, but on the D1 model's own held-out validation split. If the
numbers here match the model's reported internal performance, any gap observed on
the external set is attributable to the external data rather than to the
inference pipeline.
"""
import sys
import os

import numpy as np
import torch
import joblib
import pandas as pd
from torch.nn import functional as F
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import config  # noqa: E402

sys.path.insert(0, config.DIM1_DIR)
from model.models import CompatModel  # noqa: E402

VALID_CSV = os.path.join(config.DIM1_DIR, "datas", "valid_datas.csv")
MODEL_PATH = os.path.join(config.DIM1_DIR, "checkpoints", "ResNet")
SCALER_PATH = os.path.join(config.DIM1_DIR, "checkpoints", "minmaxscaler.pkl")
FEATURE_COLUMNS_TXT = os.path.join(HERE, "data", "dim1_feature_columns.txt")

feature_columns = [l.strip() for l in open(FEATURE_COLUMNS_TXT, encoding="utf-8") if l.strip()]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = CompatModel("ResNet")
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()

scaler = joblib.load(SCALER_PATH)

df = pd.read_csv(VALID_CSV, encoding="utf-8")
df.replace(np.inf, 0, inplace=True)
df.dropna(inplace=True)

feats = scaler.transform(df[feature_columns])
tensor = torch.tensor(feats, dtype=torch.float, device=device)
with torch.no_grad():
    out = model(tensor)
    prob = F.softmax(out, dim=1).cpu().numpy()

y_true = df["label"].values.astype(int)
y_score = prob[:, 1]
y_pred = (y_score >= 0.5).astype(int)

print(f"n={len(y_true)} pos={y_true.sum()} neg={(1-y_true).sum()}")
print(f"AUC={roc_auc_score(y_true, y_score):.4f}")
print(f"ACC={accuracy_score(y_true, y_pred):.4f}")
print(f"F1={f1_score(y_true, y_pred):.4f}")
