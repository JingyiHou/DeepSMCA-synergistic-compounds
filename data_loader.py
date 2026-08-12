# data_loader.py
"""Unified data loader for DeepSMCA experiments.

Loads the pre-trained scalers and VGAE encoder and builds the three-dimensional
feature tensors (D1 molecular descriptors, D2 ADMET, D3 PPI network) from the
primary DeepSMCA project directories (see config.DEEPSMCA_ROOT).
"""

import os
import sys
import warnings

import joblib
import numpy as np
import pandas as pd
import torch
import dgl
import networkx as nx
from torch.utils.data import Dataset

warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config  # noqa: E402

# The VGAE checkpoint is a pickled model instance whose class lives in the
# primary project's `model.models` package, so that package must be importable.
sys.path.insert(0, config.DIM123_DIR)


def modi(x):
    """Convert percentage string like '95%' to float 0.95."""
    return float(str(x).replace("%", "")) * 0.01 if "%" in str(x) else float(x)


def compute_d1_features(smiles_list):
    """Compute RDKit molecular descriptors for a list of SMILES strings."""
    from rdkit import Chem
    from rdkit.Chem import Descriptors
    from rdkit.ML.Descriptors import MoleculeDescriptors

    des_list = [x[0] for x in Descriptors._descList]
    calculator = MoleculeDescriptors.MolecularDescriptorCalculator(des_list)

    features = []
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            features.append(list(calculator.CalcDescriptors(mol)))
        else:
            features.append([0.0] * len(des_list))
    return np.array(features, dtype=np.float32)


def get_d1_feature_names():
    """Return list of RDKit descriptor names."""
    from rdkit.Chem import Descriptors
    return [x[0] for x in Descriptors._descList]


def load_d2_features(d2_dir, compound_names, scaler=None):
    """Load ADMET features from per-compound CSV files."""
    d2_data = {}
    d2_columns = None

    for label_name in os.listdir(d2_dir):
        label_dir = os.path.join(d2_dir, label_name)
        if not os.path.isdir(label_dir):
            continue
        for fname in os.listdir(label_dir):
            name = fname.replace(".csv", "")
            if name not in compound_names:
                continue
            df = pd.read_csv(os.path.join(label_dir, fname), encoding="utf-8")
            if d2_columns is None:
                d2_columns = df.columns[1:-4].tolist()
            for col in ["PPB", "Fu"]:
                if col in df.columns:
                    df[col] = df[col].apply(modi)
            df.fillna(0, inplace=True)
            df.replace(np.inf, 0, inplace=True)
            d2_data[name] = df.iloc[0][d2_columns].values.astype(np.float32)

    if not d2_data:
        return {}, d2_columns or []

    if scaler is not None:
        all_vals = np.array(list(d2_data.values()))
        all_scaled = scaler.transform(all_vals)
        for i, name in enumerate(d2_data.keys()):
            d2_data[name] = all_scaled[i]

    return d2_data, d2_columns


def load_d3_features(d3_dir, compound_names, vgae_model, encoder, device="cuda"):
    """Encode PPI network features using the pre-trained VGAE (runs on CPU)."""
    d3_data = {}
    vgae_model = vgae_model.cpu()
    vgae_model.eval()

    # The checkpointed encoder places its Gaussian noise on a hardcoded CUDA
    # device; rebind it so the same weights can be evaluated on CPU.
    def _cpu_encoder(g, features):
        h = vgae_model.layers[0](g, features)
        h = vgae_model.layers[1](g, h)
        vgae_model.mean = vgae_model.layers[2](g, h)
        vgae_model.log_std = vgae_model.layers[3](g, h)
        gaussian_noise = torch.randn(features.size(0), vgae_model.hidden2_dim)
        sampled_z = vgae_model.mean + gaussian_noise * torch.exp(vgae_model.log_std)
        return sampled_z
    import types
    vgae_model.encoder = types.MethodType(lambda self, g, f: _cpu_encoder(g, f), vgae_model)

    for label_name in os.listdir(d3_dir):
        label_dir = os.path.join(d3_dir, label_name)
        if not os.path.isdir(label_dir):
            continue
        for fname in os.listdir(label_dir):
            name = fname[:-4].strip()
            if name not in compound_names:
                continue
            fpath = os.path.join(label_dir, fname)
            df = pd.read_csv(fpath, delimiter="\t", encoding="utf-8")
            if df.shape[0] == 0:
                continue
            df.drop(["node1_string_id", "node2_string_id"], axis=1, inplace=True, errors="ignore")
            try:
                df["#node1"] = encoder.transform(df["#node1"])
                df["node2"] = encoder.transform(df["node2"])
            except ValueError:
                continue

            graph = dgl.from_networkx(
                nx.from_pandas_edgelist(df, "#node1", "node2", edge_attr="combined_score")
            )
            feats = torch.ones((graph.num_nodes(), 1))
            with torch.no_grad():
                vgae_model(graph, feats)
            mean = vgae_model.mean
            log_std = vgae_model.log_std
            real_mean = torch.zeros(config.D3_NODES, 16)
            real_mean[: mean.shape[0], :] = mean.cpu()
            real_log_std = torch.zeros(config.D3_NODES, 16)
            real_log_std[: log_std.shape[0], :] = log_std.cpu()
            d3_data[name] = np.concatenate(
                [real_mean.numpy(), real_log_std.numpy()], axis=-1
            ).astype(np.float32)

    return d3_data


class DeepSMCADataset(Dataset):
    """Dataset that yields (d1, d2, d3, label) tuples."""

    def __init__(self, names, d1_dict, d2_dict, d3_dict, labels_dict):
        self.names = [n for n in names if n in d1_dict and n in d2_dict and n in d3_dict]
        self.d1 = d1_dict
        self.d2 = d2_dict
        self.d3 = d3_dict
        self.labels = labels_dict

    def __len__(self):
        return len(self.names)

    def __getitem__(self, idx):
        name = self.names[idx]
        d1 = torch.tensor(self.d1[name], dtype=torch.float32)
        d2 = torch.tensor(self.d2[name], dtype=torch.float32)
        d3 = torch.tensor(self.d3[name], dtype=torch.float32)
        label = torch.tensor(self.labels[name], dtype=torch.long)
        return d1, d2, d3, label


def load_all_data(device="cuda"):
    """Load train and validation data with all three feature dimensions.

    Returns:
        train_names, valid_names: lists of compound names
        d1_dict, d2_dict, d3_dict: name -> feature array
        labels_dict: name -> int label
        d1_scaler, d2_scaler: fitted MinMaxScaler objects
        d1_feature_names: list of descriptor names
    """
    print("Loading D1 features (molecular descriptors)...")
    d1_scaler = joblib.load(config.D1_SCALER_PKL)
    d2_scaler = joblib.load(config.D2_SCALER_PKL)

    df_train = pd.read_csv(config.D1_TRAIN_CSV)
    df_valid = pd.read_csv(config.D1_VALID_CSV)
    d1_feature_names = get_d1_feature_names()

    # Build D1 features
    d1_dict = {}
    labels_dict = {}
    train_names = []
    valid_names = []

    for df, name_list in [(df_train, train_names), (df_valid, valid_names)]:
        for _, row in df.iterrows():
            name = row["Compound"]
            smi = row["SMLIES"]
            label = int(row["label"])
            feats = compute_d1_features([smi])[0]
            feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)
            feats = d1_scaler.transform(feats.reshape(1, -1))[0]
            d1_dict[name] = feats.astype(np.float32)
            labels_dict[name] = label
            name_list.append(name)

    all_names = set(train_names + valid_names)

    print("Loading D2 features (ADMET)...")
    d2_dict_train, d2_cols = load_d2_features(config.D2_TRAIN_DIR, all_names, d2_scaler)
    d2_dict_valid, _ = load_d2_features(config.D2_VALID_DIR, all_names, d2_scaler)
    d2_dict = {**d2_dict_train, **d2_dict_valid}

    print("Loading D3 features (PPI network via VGAE)...")
    vgae_model = torch.load(config.VGAE_WEIGHTS, map_location="cpu")
    d3_encoder = joblib.load(config.D3_ENCODER_PKL)
    d3_dict_train = load_d3_features(config.D3_TRAIN_DIR, all_names, vgae_model, d3_encoder, device)
    d3_dict_valid = load_d3_features(config.D3_VALID_DIR, all_names, vgae_model, d3_encoder, device)
    d3_dict = {**d3_dict_train, **d3_dict_valid}

    common = set(d1_dict.keys()) & set(d2_dict.keys()) & set(d3_dict.keys())
    train_names = [n for n in train_names if n in common]
    valid_names = [n for n in valid_names if n in common]
    print(f"Loaded {len(train_names)} train + {len(valid_names)} valid samples "
          f"(from {len(common)} compounds with complete features)")

    return (train_names, valid_names, d1_dict, d2_dict, d3_dict,
            labels_dict, d1_scaler, d2_scaler, d1_feature_names, d2_cols)
