"""
One-time acquisition script for the DrugCentral negative-control pool used
in external validation. Output is frozen as data/drugcentral_candidates.json
(name-level exclusion applied here; the structural/canonical-SMILES exclusion
against the dim1 model's own train/valid data is applied downstream in
build_external_set.py, since it depends on that model's data files).

DrugCentral is an open, registration-free database of approved active
pharmaceutical ingredients.
Source: https://drugcentral.org/  (bulk structures file hosted at
https://unmtid-shinyapps.net/download/DrugCentral/)
"""
import csv
import os
import sys
import re
import urllib.request

STRUCTURES_URL = "https://unmtid-shinyapps.net/download/DrugCentral/2021_09_01/structures.smiles.tsv"
HERE = os.path.dirname(os.path.abspath(__file__))
EXTVAL_DIR = os.path.dirname(HERE)
sys.path.insert(0, os.path.dirname(EXTVAL_DIR))
import config  # noqa: E402

DATA_DIR = os.path.join(EXTVAL_DIR, "data")
LOCAL_COMPOUND_LIST = os.path.join(config.TABLES_DIR, "supplementary_compound_list.csv")
GEROPROTECTORS_JSON = os.path.join(DATA_DIR, "gero_new_with_smiles.json")
OUT_JSON = os.path.join(DATA_DIR, "drugcentral_candidates.json")


def normalize(name):
    return re.sub(r"[^a-z0-9]+", "", name.lower().strip())


def main():
    import json

    req = urllib.request.Request(STRUCTURES_URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        text = resp.read().decode("utf-8")

    local_names = set()
    with open(LOCAL_COMPOUND_LIST, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            local_names.add(normalize(row["Compound Name"]))

    gero_names = set()
    try:
        gero = json.load(open(GEROPROTECTORS_JSON, encoding="utf-8"))
        gero_names = {normalize(r["name"]) for r in gero}
    except FileNotFoundError:
        pass  # run fetch_geroprotectors_positives.py first for the full exclusion list

    excluded = local_names | gero_names
    print(f"exclusion list (local 1079 + Geroprotectors 215): {len(excluded)}")

    rows = list(csv.DictReader(text.splitlines(), delimiter="\t"))
    print(f"DrugCentral total entries: {len(rows)}")

    candidates = [row for row in rows if row.get("INN") and normalize(row["INN"]) not in excluded]
    print(f"candidates after name-based exclusion: {len(candidates)}")

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(candidates, f, ensure_ascii=False)
    print(f"wrote {OUT_JSON}")


if __name__ == "__main__":
    main()
