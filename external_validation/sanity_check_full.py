"""Pipeline check for the tri-modal external-validation code path.

Runs the same model loading and D1/D2/D3 feature construction used by
run_validation_full.py, but on a random sample of the model's own validation
compounds, whose three modalities are already available. It establishes that the
tri-modal inference path reproduces the model's internal performance before that
path is applied to external compounds.
"""
import sys
import os

import joblib
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from sklearn.metrics import roc_auc_score, accuracy_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import config  # noqa: E402
from model_def import DeepSMCAModel  # noqa: E402

# The VGAE checkpoint unpickles a class defined in the primary project.
sys.path.insert(0, config.DIM123_DIR)

DIM123_DIR = config.DIM123_DIR
MODEL_WEIGHTS = config.RESNET_WEIGHTS
D1_SCALER = config.D1_SCALER_PKL
D2_SCALER = config.D2_SCALER_PKL
VGAE_WEIGHTS = config.VGAE_WEIGHTS
D3_ENCODER = config.D3_ENCODER_PKL
D3_NODES = config.D3_NODES


def modi(x):
    return float(str(x).replace("%", "")) * 0.01 if "%" in str(x) else float(x)


def main():
    import dgl
    import networkx as nx

    d1_scaler = joblib.load(D1_SCALER)
    d2_scaler = joblib.load(D2_SCALER)
    d3_encoder = joblib.load(D3_ENCODER)
    vgae_model = torch.load(VGAE_WEIGHTS, map_location="cpu").cpu().eval()

    model = DeepSMCAModel()
    model.load_state_dict(torch.load(MODEL_WEIGHTS, map_location="cpu"))
    model.eval()

    df = pd.read_csv(f"{DIM123_DIR}/datas/valid_datas.csv")
    d1_columns = df.columns[4:212].tolist()  # same slice convention as train_datas
    sample = df.sample(n=30, random_state=0)

    y_true, y_score, used = [], [], []
    for _, row in sample.iterrows():
        name, label = row["Compound"], int(row["label"])

        d2_path = None
        for label_dir in ("Anti-Aging", "No-Anti-Aging"):
            p = f"{DIM123_DIR}/datas/valid_datas/{label_dir}/{name}.csv"
            if os.path.exists(p):
                d2_path = p
                break
        d3_path = None
        for label_dir in ("Anti-Aging", "No-Anti-Aging"):
            p = f"{DIM123_DIR}/datas/d3_valid_datas/{label_dir}/{name}.tsv"
            if os.path.exists(p):
                d3_path = p
                break
        if d2_path is None or d3_path is None:
            continue

        d1_raw = row[d1_columns].values.astype(np.float64)
        d1_scaled = d1_scaler.transform([d1_raw])[0]

        d2_df = pd.read_csv(d2_path)
        d2_cols = d2_df.columns[1:-4].tolist()
        for col in ("PPB", "Fu"):
            if col in d2_df.columns:
                d2_df[col] = d2_df[col].apply(modi)
        d2_raw = d2_df.iloc[0][d2_cols].values.astype(np.float64)
        d2_scaled = d2_scaler.transform([d2_raw])[0]

        net_df = pd.read_csv(d3_path, sep="\t")
        net_df.drop(["node1_string_id", "node2_string_id"], axis=1, inplace=True, errors="ignore")
        try:
            net_df["#node1"] = d3_encoder.transform(net_df["#node1"])
            net_df["node2"] = d3_encoder.transform(net_df["node2"])
        except ValueError:
            continue
        graph = dgl.from_networkx(nx.from_pandas_edgelist(net_df, "#node1", "node2", edge_attr="combined_score"))
        feats = torch.ones((graph.num_nodes(), 1))
        with torch.no_grad():
            h = vgae_model.layers[0](graph, feats)
            h = vgae_model.layers[1](graph, h)
            mean = vgae_model.layers[2](graph, h)
            log_std = vgae_model.layers[3](graph, h)
        real_mean = torch.zeros(D3_NODES, 16)
        real_mean[: mean.shape[0], :] = mean
        real_log_std = torch.zeros(D3_NODES, 16)
        real_log_std[: log_std.shape[0], :] = log_std
        d3_feat = torch.cat([real_mean, real_log_std], dim=-1).numpy()

        d1_t = torch.tensor(d1_scaled, dtype=torch.float32).unsqueeze(0)
        d2_t = torch.tensor(d2_scaled, dtype=torch.float32).unsqueeze(0)
        d3_t = torch.tensor(d3_feat, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            out = model(d1_t, d2_t, d3_t)
            prob = F.softmax(out, dim=1).numpy()[0]

        y_true.append(label)
        y_score.append(float(prob[1]))
        used.append(name)

    y_true = np.array(y_true)
    y_score = np.array(y_score)
    y_pred = (y_score >= 0.5).astype(int)
    print(f"n={len(y_true)} (from 30 sampled valid compounds, {len(used)} had complete D1/D2/D3)")
    print(f"AUC={roc_auc_score(y_true, y_score):.4f}  ACC={accuracy_score(y_true, y_pred):.4f}")


if __name__ == "__main__":
    main()
