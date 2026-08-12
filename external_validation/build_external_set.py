"""Assemble the external validation set.

Positives are the Geroprotectors.org candidates that are absent from the primary
1079-compound dataset; negatives are approved drugs drawn from DrugCentral. Both
pools are filtered at two levels before the set is fixed:

1. name-level exclusion against the primary compound list (and, for the negative
   pool, against the full Geroprotectors listing);
2. structure-level exclusion by RDKit canonical SMILES against every compound in
   the model's own training and validation data.

The second step is what makes the set genuinely independent. A single molecule
frequently appears under several chemical aliases -- FCCP and
Carbonylcyanide-P-Trifluoromethoxyphenylhydrazone, Fasudil and HA-1077, busulfan
and Myleran are the same substances -- so name-level matching alone leaves
training compounds inside the "external" set. Twelve of the 98 name-unique
candidates were found to be structurally identical to a training or validation
compound and are removed here.

Negatives are then resampled from the structurally deduplicated pool under a
fixed seed, so the composition of the set follows from the procedure rather than
from which individual compounds happened to be excluded.
"""
import json
import csv
import os
import random
import sys

import pandas as pd
from rdkit import Chem

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import config  # noqa: E402

DATA_DIR = os.path.join(HERE, "data")
POS_JSON = os.path.join(DATA_DIR, "gero_new_with_smiles.json")
NEG_POOL_JSON = os.path.join(DATA_DIR, "drugcentral_candidates.json")
OUT_CSV = os.path.join(DATA_DIR, "external_test_set.csv")
DIM1_DIR = config.DIM1_DIR
NEG_SAMPLE_SIZE = 50
SEED = 42


def canon(smiles):
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        return Chem.MolToSmiles(mol)
    except Exception:
        return None


def load_internal_canonical_smiles():
    """Canonical SMILES of every compound in the D1 model's train+valid data."""
    train = pd.read_csv(f"{DIM1_DIR}/datas/train_datas.csv")
    valid = pd.read_csv(f"{DIM1_DIR}/datas/valid_datas.csv")
    smiles_all = list(train["SMLIES"]) + list(valid["SMLIES"])
    canon_set = {canon(s) for s in smiles_all}
    canon_set.discard(None)
    return canon_set


def load_positives(internal_canon):
    records = json.load(open(POS_JSON, encoding="utf-8"))
    rows, leaked = [], []
    for r in records:
        if r["label"] != "Anti-Aging" or not r["smiles"]:
            continue
        c = canon(r["smiles"])
        if c is not None and c in internal_canon:
            leaked.append(r["name"])
            continue
        rows.append({
            "compound": r["name"],
            "smiles": r["smiles"],
            "label": 1,
            "source": f"Geroprotectors.org ({r['gp_id']})",
        })
    print(f"positives: {len(rows)} kept, {len(leaked)} dropped (structurally identical to a training compound): {leaked}")
    return rows


def load_negatives(internal_canon):
    pool = json.load(open(NEG_POOL_JSON, encoding="utf-8"))
    clean_pool, leaked = [], []
    for row in pool:
        c = canon(row["SMILES"])
        if c is not None and c in internal_canon:
            leaked.append(row["INN"])
            continue
        clean_pool.append(row)
    print(f"negative pool: {len(clean_pool)}/{len(pool)} kept after structural dedup "
          f"({len(leaked)} dropped, e.g. {leaked[:5]})")

    random.seed(SEED)
    sampled = random.sample(clean_pool, NEG_SAMPLE_SIZE)
    return [{
        "compound": row["INN"],
        "smiles": row["SMILES"],
        "label": 0,
        "source": "DrugCentral (excl. DrugAge/Geroprotectors/training data)",
    } for row in sampled]


def main():
    internal_canon = load_internal_canonical_smiles()
    print(f"train+valid unique canonical SMILES: {len(internal_canon)}")

    pos = load_positives(internal_canon)
    neg = load_negatives(internal_canon)
    print(f"final external set: {len(pos)} positives, {len(neg)} negatives, {len(pos)+len(neg)} total")

    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["compound", "smiles", "label", "source"])
        w.writeheader()
        for row in pos + neg:
            w.writerow(row)
    print(f"wrote {OUT_CSV}")


if __name__ == "__main__":
    main()
