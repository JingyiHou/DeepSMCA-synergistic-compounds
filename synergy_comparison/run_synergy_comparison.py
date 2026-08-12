"""Compare Bliss independence against two alternative synergy reference models.

Bliss independence is the reference model used for the combination predictions in
the paper. To check that this choice does not systematically distort which
compound pairs are flagged as synergistic, the same predicted probabilities are
scored under two further reference models and the three rankings are compared.

The dataset carries no concentration gradients, so classical Loewe additivity and
ZIP -- both of which are defined through dose-response curve fitting -- cannot be
computed in their textbook form. What is used here instead are probability-level
analogues of their underlying assumptions, which is stated explicitly rather than
presented as an implementation of the classical definitions:

  Bliss (independence)     E_bliss = P_a + P_b - P_a * P_b
  Loewe-like (additivity)  E_loewe = min(1, P_a + P_b)
  HSA (highest single agent, the standard third reference model when dose-response
                           data is unavailable)
                           E_hsa   = max(P_a, P_b)

  synergy score = P_ab - E_reference

Agreement is quantified by Pearson and Spearman correlation over all pairs, and by
the overlap between the 50 most synergistic pairs under each model.
"""
import sys
import os
import itertools

import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from rdkit.ML.Descriptors import MoleculeDescriptors
import joblib
from scipy.stats import pearsonr, spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import config  # noqa: E402
from combination_model import CombinationModel  # noqa: E402

RESULTS_DIR = os.path.join(HERE, "results")
COMB_DIR = config.COMBINATION_DIR
COMPOUNDS_XLS = os.path.join(config.DIM0_DIR, "Compounds SMLIES.xls")
FEATURE_COLUMNS_TXT = os.path.join(
    os.path.dirname(HERE), "external_validation", "data", "dim1_feature_columns.txt")
MODEL_PATH = os.path.join(COMB_DIR, "checkpoints", "ResNet")
SCALER_PATH = os.path.join(COMB_DIR, "checkpoints", "minmaxscaler1.pkl")


def load_compounds():
    df = pd.read_excel(COMPOUNDS_XLS)
    df = df.dropna(subset=["SMLIES"])
    return df[["Coumpound", "SMLIES"]].rename(columns={"Coumpound": "compound", "SMLIES": "smiles"})


def main():
    feature_columns = [l.strip() for l in open(FEATURE_COLUMNS_TXT, encoding="utf-8") if l.strip()]
    calculator = MoleculeDescriptors.MolecularDescriptorCalculator(feature_columns)
    scaler = joblib.load(SCALER_PATH)

    model = CombinationModel(MODEL_PATH)

    compounds = load_compounds()
    print(f"loaded {len(compounds)} compounds")

    feats = {}
    single_prob = {}
    for _, row in compounds.iterrows():
        mol = Chem.MolFromSmiles(row["smiles"])
        if mol is None:
            continue
        desc = np.array(calculator.CalcDescriptors(mol), dtype=np.float64)
        desc = np.nan_to_num(desc, nan=0.0, posinf=0.0, neginf=0.0)
        scaled = scaler.transform([desc])
        tensor = torch.tensor(scaled, dtype=torch.float)
        feats[row["compound"]] = tensor
        single_prob[row["compound"]] = float(model.single_prob(tensor).item())

    names = list(feats.keys())
    print(f"usable compounds (valid SMILES): {len(names)}  -> {len(names)*(len(names)-1)//2} pairs")

    records = []
    for a, b in itertools.combinations(names, 2):
        p_a, p_b = single_prob[a], single_prob[b]
        p_ab = float(model.pair_prob(feats[a], feats[b]).item())

        e_bliss = p_a + p_b - p_a * p_b
        e_loewe = min(1.0, p_a + p_b)
        e_hsa = max(p_a, p_b)

        s_bliss = p_ab - e_bliss
        s_loewe = p_ab - e_loewe
        s_hsa = p_ab - e_hsa

        records.append({
            "compound_a": a, "compound_b": b,
            "P_a": p_a, "P_b": p_b, "P_ab": p_ab,
            "Bliss_score": s_bliss, "Loewe_like_score": s_loewe, "HSA_score": s_hsa,
        })

    df = pd.DataFrame(records)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    df.to_csv(os.path.join(RESULTS_DIR, "synergy_scores_all_pairs.csv"), index=False)

    pear_bl, p_bl = pearsonr(df["Bliss_score"], df["Loewe_like_score"])
    spear_bl, sp_bl = spearmanr(df["Bliss_score"], df["Loewe_like_score"])
    pear_bh, p_bh = pearsonr(df["Bliss_score"], df["HSA_score"])
    spear_bh, sp_bh = spearmanr(df["Bliss_score"], df["HSA_score"])

    K = 50
    top_bliss = set(df.nlargest(K, "Bliss_score")[["compound_a", "compound_b"]].apply(tuple, axis=1))
    top_loewe = set(df.nlargest(K, "Loewe_like_score")[["compound_a", "compound_b"]].apply(tuple, axis=1))
    top_hsa = set(df.nlargest(K, "HSA_score")[["compound_a", "compound_b"]].apply(tuple, axis=1))
    overlap_bl = len(top_bliss & top_loewe) / K
    overlap_bh = len(top_bliss & top_hsa) / K

    summary = {
        "n_pairs": len(df),
        "pearson_bliss_loewe": pear_bl, "pearson_p_bliss_loewe": p_bl,
        "spearman_bliss_loewe": spear_bl, "spearman_p_bliss_loewe": sp_bl,
        "pearson_bliss_hsa": pear_bh, "pearson_p_bliss_hsa": p_bh,
        "spearman_bliss_hsa": spear_bh, "spearman_p_bliss_hsa": sp_bh,
        f"top{K}_overlap_bliss_loewe": overlap_bl,
        f"top{K}_overlap_bliss_hsa": overlap_bh,
    }
    for k, v in summary.items():
        print(f"{k}: {v}")

    pd.Series(summary).to_csv(os.path.join(RESULTS_DIR, "synergy_comparison_summary.csv"))
    print(f"saved per-pair scores and summary -> {RESULTS_DIR}")


if __name__ == "__main__":
    main()
