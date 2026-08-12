# config.py
"""Path configuration and hyperparameters for the DeepSMCA supplementary analyses.

The trained DeepSMCA weights, fitted scalers and three-dimensional feature data
are not redistributed here (see README). Point `DEEPSMCA_ROOT` at the directory
holding the primary DeepSMCA project, e.g.

    export DEEPSMCA_ROOT=/path/to/ResNet-DNN-Bliss

If the variable is unset, a sibling directory named `ResNet-DNN-Bliss` next to
this repository is assumed.
"""

import os

# ── Base Paths ──────────────────────────────────────────────────────────────
REPO_DIR = os.path.dirname(os.path.abspath(__file__))
DEEPSMCA_ROOT = os.path.abspath(
    os.environ.get("DEEPSMCA_ROOT", os.path.join(REPO_DIR, os.pardir, "ResNet-DNN-Bliss"))
)

BASE_DIR = os.path.join(DEEPSMCA_ROOT, "rk-desc")
DIM123_DIR = os.path.join(BASE_DIR, "rk-descriptor-dim123")   # tri-modal model (D1+D2+D3)
DIM12_DIR = os.path.join(BASE_DIR, "rk-descriptor-dim12")     # bi-modal ablation model (D1+D2)
DIM1_DIR = os.path.join(BASE_DIR, "rk-descriptor-dim1")       # single-modality ablation model (D1)
DIM0_DIR = os.path.join(BASE_DIR, "rk-descriptor-0")          # compound list and labels
COMBINATION_DIR = os.path.join(DEEPSMCA_ROOT, "rk-descriptor-combination-dim1")

# ── Data Paths ──────────────────────────────────────────────────────────────
D1_TRAIN_CSV = os.path.join(DIM123_DIR, "datas/train_datas.csv")
D1_VALID_CSV = os.path.join(DIM123_DIR, "datas/valid_datas.csv")
D2_TRAIN_DIR = os.path.join(DIM123_DIR, "datas/train_datas")
D2_VALID_DIR = os.path.join(DIM123_DIR, "datas/valid_datas")
D3_TRAIN_DIR = os.path.join(DIM123_DIR, "datas/d3_train_datas")
D3_VALID_DIR = os.path.join(DIM123_DIR, "datas/d3_valid_datas")
SMILES_XLS = os.path.join(DIM123_DIR, "datas/Compounds SMLIES.xls")
TYPE_XLS = os.path.join(DIM0_DIR, "Type.xls")

# ── Checkpoint Paths ────────────────────────────────────────────────────────
CHECKPOINT_DIR = os.path.join(DIM123_DIR, "checkpoints")
RESNET_WEIGHTS = os.path.join(CHECKPOINT_DIR, "ResNet")
VGAE_WEIGHTS = os.path.join(CHECKPOINT_DIR, "vgae.pth")
D3_ENCODER_PKL = os.path.join(CHECKPOINT_DIR, "d3_encoder.pkl")
D1_SCALER_PKL = os.path.join(CHECKPOINT_DIR, "minmaxscaler1.pkl")
D2_SCALER_PKL = os.path.join(CHECKPOINT_DIR, "minmaxscaler2.pkl")

# ── Output Paths ────────────────────────────────────────────────────────────
OUTPUT_DIR = os.environ.get("DEEPSMCA_OUTPUT_DIR", os.path.join(REPO_DIR, "results"))
FIGURES_DIR = os.path.join(OUTPUT_DIR, "figures")
TABLES_DIR = os.path.join(OUTPUT_DIR, "tables")
SHAP_DIR = os.path.join(OUTPUT_DIR, "shap")

# ── Feature Dimensions ──────────────────────────────────────────────────────
D1_DIM = 208   # RDKit molecular descriptors
D2_DIM = 84    # ADMET parameters
D3_NODES = 2639
D3_EMBED_DIM = 32  # VGAE: 16 mean + 16 log_std
D3_FLAT_DIM = D3_NODES * D3_EMBED_DIM  # 2639 * 32 = 84448

# ── Training Parameters ────────────────────────────────────────────────────
N_FOLDS = 5
RANDOM_SEED = 20
BATCH_SIZE = 32
DEVICE = "cuda"

for d in [OUTPUT_DIR, FIGURES_DIR, TABLES_DIR, SHAP_DIR]:
    os.makedirs(d, exist_ok=True)
