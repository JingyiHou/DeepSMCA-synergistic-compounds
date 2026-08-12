"""
Full tri-modal DeepSMCA external validation, using D1 (molecular descriptors,
already built) + D2 (ADMET, fetched via fetch_admet_d2.py) + D3 (PPI network,
fetched via fetch_ppi_d3.py). Compounds without a usable D3 network (no
documented target / no overlap with the model's fixed aging-gene vocabulary)
are reported separately rather than silently dropped or padded with zeros
passed off as real data.
"""
import os
import sys

import joblib
import numpy as np
import pandas as pd
import torch
import dgl
import networkx as nx
from torch.nn import functional as F
from rdkit import Chem
from rdkit.ML.Descriptors import MoleculeDescriptors
from sklearn.metrics import (
    roc_auc_score, roc_curve, accuracy_score, f1_score,
    precision_score, recall_score, matthews_corrcoef, confusion_matrix,
)

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import config  # noqa: E402
from model_def import DeepSMCAModel  # noqa: E402

# torch.load(vgae.pth) unpickles a VGAEModel instance whose class lives in the
# primary project's "model.models" package -- it must be importable.
sys.path.insert(0, config.DIM123_DIR)

DATA_DIR = os.path.join(HERE, "data")
RESULTS_DIR = os.path.join(HERE, "results")
EXTERNAL_SET_CSV = os.path.join(DATA_DIR, "external_test_set.csv")
D1_COLUMNS_TXT = os.path.join(DATA_DIR, "dim1_feature_columns.txt")
D2_ADMET_CSV = os.path.join(DATA_DIR, "external_d2_admet.csv")
D2_COLUMNS_TXT = os.path.join(DATA_DIR, "d2_feature_columns.txt")
D3_NETWORK_DIR = os.path.join(DATA_DIR, "external_d3_network")
D3_COVERAGE_CSV = os.path.join(DATA_DIR, "external_d3_coverage.csv")

# Bare inorganic salts / elements: ADMET predictors do not apply to them.
NON_ORGANIC_EXCLUDE = {"Lithium Chloride", "Magnesium"}

DIM123_DIR = config.DIM123_DIR
D1_SCALER = config.D1_SCALER_PKL
D2_SCALER = config.D2_SCALER_PKL
VGAE_WEIGHTS = config.VGAE_WEIGHTS
D3_ENCODER = config.D3_ENCODER_PKL
MODEL_WEIGHTS = config.RESNET_WEIGHTS
D3_NODES = config.D3_NODES


def compute_d1(smiles, columns, calculator):
    mol = Chem.MolFromSmiles(smiles)
    feat = np.array(calculator.CalcDescriptors(mol), dtype=np.float64)
    return np.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0)


def cpu_vgae_encode(vgae_model, graph, feats):
    h = vgae_model.layers[0](graph, feats)
    h = vgae_model.layers[1](graph, h)
    mean = vgae_model.layers[2](graph, h)
    log_std = vgae_model.layers[3](graph, h)
    return mean, log_std


def build_d3_tensor(compound, encoder, vgae_model):
    path = f"{D3_NETWORK_DIR}/{compound}.tsv"
    if not os.path.exists(path) or os.path.getsize(path) <= 1:
        return None
    try:
        df = pd.read_csv(path, sep="\t")
    except pd.errors.EmptyDataError:
        return None
    if df.shape[0] == 0:
        # isolated node(s) with no known mutual interaction: too little
        # relational signal for the graph encoder to add anything meaningful
        return None
    try:
        df["#node1"] = encoder.transform(df["#node1"])
        df["node2"] = encoder.transform(df["node2"])
    except ValueError:
        return None

    graph = dgl.from_networkx(nx.from_pandas_edgelist(df, "#node1", "node2", edge_attr="combined_score"))
    feats = torch.ones((graph.num_nodes(), 1))
    with torch.no_grad():
        mean, log_std = cpu_vgae_encode(vgae_model, graph, feats)

    real_mean = torch.zeros(D3_NODES, 16)
    real_mean[: mean.shape[0], :] = mean
    real_log_std = torch.zeros(D3_NODES, 16)
    real_log_std[: log_std.shape[0], :] = log_std
    return np.concatenate([real_mean.numpy(), real_log_std.numpy()], axis=-1).astype(np.float32)


def main():
    d1_columns = [l.strip() for l in open(D1_COLUMNS_TXT, encoding="utf-8") if l.strip()]
    d2_columns = [l.strip() for l in open(D2_COLUMNS_TXT, encoding="utf-8") if l.strip()]
    calculator = MoleculeDescriptors.MolecularDescriptorCalculator(d1_columns)

    d1_scaler = joblib.load(D1_SCALER)
    d2_scaler = joblib.load(D2_SCALER)
    d3_encoder = joblib.load(D3_ENCODER)

    vgae_model = torch.load(VGAE_WEIGHTS, map_location="cpu")
    vgae_model = vgae_model.cpu()
    vgae_model.eval()

    model = DeepSMCAModel()
    model.load_state_dict(torch.load(MODEL_WEIGHTS, map_location="cpu"))
    model.eval()

    ext = pd.read_csv(EXTERNAL_SET_CSV)
    ext = ext[~ext["compound"].isin(NON_ORGANIC_EXCLUDE)].reset_index(drop=True)
    d2_admet = pd.read_csv(D2_ADMET_CSV).set_index("compound")
    for col in ("PPB", "Fu"):  # ADMETlab reports these as "NN.N%" strings
        if col in d2_admet.columns:
            d2_admet[col] = d2_admet[col].apply(
                lambda x: float(str(x).replace("%", "")) * 0.01 if "%" in str(x) else float(x))

    y_true, y_score, compounds, skipped = [], [], [], []
    for _, row in ext.iterrows():
        name, smiles, label = row["compound"], row["smiles"], int(row["label"])

        if name not in d2_admet.index:
            skipped.append((name, "no_d2"))
            continue
        d3_feat = build_d3_tensor(name, d3_encoder, vgae_model)
        if d3_feat is None:
            skipped.append((name, "no_d3"))
            continue

        d1_raw = compute_d1(smiles, d1_columns, calculator)
        d1_scaled = d1_scaler.transform([d1_raw])[0]

        d2_raw = d2_admet.loc[name, d2_columns].values.astype(np.float64)
        d2_scaled = d2_scaler.transform([d2_raw])[0]

        d1_t = torch.tensor(d1_scaled, dtype=torch.float32).unsqueeze(0)
        d2_t = torch.tensor(d2_scaled, dtype=torch.float32).unsqueeze(0)
        d3_t = torch.tensor(d3_feat, dtype=torch.float32).unsqueeze(0)

        with torch.no_grad():
            out = model(d1_t, d2_t, d3_t)
            prob = F.softmax(out, dim=1).numpy()[0]

        y_true.append(label)
        y_score.append(float(prob[1]))
        compounds.append(name)

    print(f"usable with full D1+D2+D3: {len(y_true)} / {len(ext)}")
    print(f"skipped: {len(skipped)} -> {skipped}")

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

    print(f"n={len(y_true)} (pos={int(y_true.sum())}, neg={int((1 - y_true).sum())})")
    print(f"AUC={auc:.4f} ACC={acc:.4f} F1={f1:.4f} Precision={prec:.4f} "
          f"Recall={rec:.4f} Specificity={specificity:.4f} MCC={mcc:.4f}")

    fpr, tpr, _ = roc_curve(y_true, y_score)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    import csv as csv_mod
    with open(os.path.join(RESULTS_DIR, "full_model_external_validation_metrics.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv_mod.writer(f)
        w.writerow(["metric", "value"])
        for k, v in [("AUC", auc), ("ACC", acc), ("F1", f1), ("Precision", prec), ("Recall", rec),
                     ("Specificity", specificity), ("MCC", mcc), ("n_samples", len(y_true)),
                     ("n_positive", int(y_true.sum())), ("n_negative", int((1 - y_true).sum())),
                     ("n_skipped", len(skipped))]:
            w.writerow([k, v])
    with open(os.path.join(RESULTS_DIR, "full_model_external_validation_predictions.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv_mod.writer(f)
        w.writerow(["compound", "y_true", "y_score", "y_pred"])
        for c, yt, ys, yp in zip(compounds, y_true, y_score, y_pred):
            w.writerow([c, yt, ys, yp])
    with open(os.path.join(RESULTS_DIR, "full_model_external_validation_skipped.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv_mod.writer(f)
        w.writerow(["compound", "reason"])
        for c, r in skipped:
            w.writerow([c, r])
    np.save(os.path.join(RESULTS_DIR, "full_model_roc_fpr.npy"), fpr)
    np.save(os.path.join(RESULTS_DIR, "full_model_roc_tpr.npy"), tpr)
    print(f"saved metrics, predictions, skip list and ROC arrays -> {RESULTS_DIR}")


if __name__ == "__main__":
    main()
