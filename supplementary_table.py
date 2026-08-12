# supplementary_table.py
"""Generate the supplementary tables describing the dataset.

Covers the full compound list with structures and labels, the class distribution,
the training/validation split, and the definition of the three feature modalities.
"""

import os
import sys
import warnings
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config


def main():
    print("Generating supplementary dataset tables...")

    # ── Table 1: Compound List ───────────────────────────────────────────
    df_type = pd.read_excel(config.TYPE_XLS)
    df_smiles = pd.read_excel(config.SMILES_XLS)

    # Merge
    df_type.columns = [c.strip() for c in df_type.columns]
    df_smiles.columns = [c.strip() for c in df_smiles.columns]

    compound_table = df_type[["NO.", "Coumpound", "Type"]].copy()
    compound_table.columns = ["ID", "Compound Name", "Label"]

    # Build SMILES map from multiple sources
    smiles_map = dict(zip(df_smiles["Coumpound"], df_smiles["SMLIES"]))
    # Also pull SMILES from train/valid CSV files (much better coverage)
    for csv_path in [config.D1_TRAIN_CSV, config.D1_VALID_CSV]:
        if os.path.exists(csv_path):
            df_csv = pd.read_csv(csv_path)
            if "Compound" in df_csv.columns and "SMLIES" in df_csv.columns:
                for _, row in df_csv.iterrows():
                    if row["Compound"] not in smiles_map and pd.notna(row["SMLIES"]):
                        smiles_map[row["Compound"]] = row["SMLIES"]
    compound_table["SMILES"] = compound_table["Compound Name"].map(smiles_map).fillna("N/A")

    # Data source
    compound_table["Data Source"] = "DrugAge / Literature"

    csv_path = os.path.join(config.TABLES_DIR, "supplementary_compound_list.csv")
    compound_table.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"  Compound list: {len(compound_table)} compounds -> {csv_path}")

    # ── Table 2: Class Distribution ──────────────────────────────────────
    label_counts = compound_table["Label"].value_counts()
    total = len(compound_table)
    dist_data = []
    for label, count in label_counts.items():
        dist_data.append({
            "Class": label,
            "Count": count,
            "Proportion (%)": f"{count / total * 100:.1f}",
        })
    dist_data.append({
        "Class": "Total",
        "Count": total,
        "Proportion (%)": "100.0",
    })
    dist_df = pd.DataFrame(dist_data)
    dist_csv = os.path.join(config.TABLES_DIR, "class_distribution.csv")
    dist_df.to_csv(dist_csv, index=False)
    print(f"  Class distribution -> {dist_csv}")
    print(f"    Anti-Aging: {label_counts.get('Anti-Aging', 0)}")
    print(f"    No-Anti-Aging: {label_counts.get('No-Anti-Aging', 0)}")

    # ── Table 3: Train/Valid Split ───────────────────────────────────────
    df_train = pd.read_csv(config.D1_TRAIN_CSV)
    df_valid = pd.read_csv(config.D1_VALID_CSV)

    split_data = []
    for split_name, df in [("Training", df_train), ("Validation", df_valid)]:
        n_total = len(df)
        n_pos = (df["label"] == 1).sum()
        n_neg = (df["label"] == 0).sum()
        split_data.append({
            "Split": split_name,
            "Total": n_total,
            "Anti-Aging (Positive)": n_pos,
            "No-Anti-Aging (Negative)": n_neg,
            "Positive Ratio (%)": f"{n_pos / n_total * 100:.1f}",
        })
    split_data.append({
        "Split": "Overall",
        "Total": len(df_train) + len(df_valid),
        "Anti-Aging (Positive)": (df_train["label"] == 1).sum() + (df_valid["label"] == 1).sum(),
        "No-Anti-Aging (Negative)": (df_train["label"] == 0).sum() + (df_valid["label"] == 0).sum(),
        "Positive Ratio (%)": f"{((df_train['label']==1).sum() + (df_valid['label']==1).sum()) / (len(df_train)+len(df_valid)) * 100:.1f}",
    })
    split_df = pd.DataFrame(split_data)
    split_csv = os.path.join(config.TABLES_DIR, "train_valid_split.csv")
    split_df.to_csv(split_csv, index=False)
    print(f"  Train/Valid split -> {split_csv}")

    # ── Table 4: Feature Dimension Summary ───────────────────────────────
    # Count available D2/D3 data
    d2_train_count = 0
    d2_dir = config.D2_TRAIN_DIR
    for label_dir in os.listdir(d2_dir):
        p = os.path.join(d2_dir, label_dir)
        if os.path.isdir(p):
            d2_train_count += len([f for f in os.listdir(p) if f.endswith(".csv")])

    d3_train_count = 0
    d3_dir = config.D3_TRAIN_DIR
    for label_dir in os.listdir(d3_dir):
        p = os.path.join(d3_dir, label_dir)
        if os.path.isdir(p):
            d3_train_count += len([f for f in os.listdir(p) if f.endswith(".tsv")])

    feat_data = [
        {"Dimension": "D1: Molecular Descriptors", "Features": 208,
         "Source": "RDKit (208 molecular descriptors from SMILES)",
         "Samples with Data": len(df_train) + len(df_valid)},
        {"Dimension": "D2: ADMET Parameters", "Features": 84,
         "Source": "pkCSM predicted ADMET properties",
         "Samples with Data": d2_train_count},
        {"Dimension": "D3: PPI Network", "Features": "2639 nodes x 32 (VGAE embedding)",
         "Source": "STRING database protein-protein interactions",
         "Samples with Data": d3_train_count},
    ]
    feat_df = pd.DataFrame(feat_data)
    feat_csv = os.path.join(config.TABLES_DIR, "feature_dimensions.csv")
    feat_df.to_csv(feat_csv, index=False)
    print(f"  Feature dimensions -> {feat_csv}")

    print(f"\nAll supplementary tables saved to {config.TABLES_DIR}")


if __name__ == "__main__":
    main()
