"""
D3 (PPI network) acquisition for the external validation compounds.

The pretrained VGAE's node encoder (d3_encoder.pkl) was fit on a fixed,
aging-related gene panel of 2535 genes -- any node outside this vocabulary
makes sklearn's LabelEncoder.transform() fail for that compound's entire
network (confirmed by inspecting data_loader.py's load_d3_features, which
silently drops a compound if its edge list contains even one unseen gene).
So networks for the external compounds must be built using ONLY genes from
this same fixed panel.

Pipeline per compound:
  1. Resolve to a ChEMBL molecule via exact InChIKey structure match.
  2. Get target(s) from ChEMBL's curated mechanism-of-action data (if none,
     fall back to the most potent bioactivity record, pchembl_value >= 6).
  3. Map target -> UniProt accession -> STRING preferred gene symbol.
  4. If that gene is not itself in the 2535-gene vocabulary, expand once via
     STRING's interaction_partners and keep only partners that ARE in the
     vocabulary (bridge nodes).
  5. Query STRING's network endpoint among the resulting vocabulary-gene set
     to get real pairwise combined_score edges.
  6. Compounds with zero vocabulary-gene hits get no D3 network -- this is a
     genuine data-availability gap for compounds without documented
     pharmacology (natural products, generic metabolites), not an error,
     and is reported as such rather than hidden.

Only #node1, node2 and combined_score are used downstream (load_d3_features
builds the graph from an edge list weighted by combined_score alone); the
other STRING sub-scores are included for schema completeness but unused.
"""
import os
import sys
import json
import ssl
import time
import urllib.request
import urllib.parse

import joblib
import pandas as pd
from rdkit import Chem

_CTX = ssl.create_default_context()
_CTX.check_hostname = False
_CTX.verify_mode = ssl.CERT_NONE

CHEMBL_API = "https://www.ebi.ac.uk/chembl/api/data"
STRING_API = "https://string-db.org/api"
HERE = os.path.dirname(os.path.abspath(__file__))
EXTVAL_DIR = os.path.dirname(HERE)
sys.path.insert(0, os.path.dirname(EXTVAL_DIR))
import config  # noqa: E402

DATA_DIR = os.path.join(EXTVAL_DIR, "data")
EXTERNAL_SET_CSV = os.path.join(DATA_DIR, "external_test_set.csv")
D3_ENCODER_PKL = config.D3_ENCODER_PKL
OUT_DIR = os.path.join(DATA_DIR, "external_d3_network")
COVERAGE_LOG = os.path.join(DATA_DIR, "external_d3_coverage.csv")
NON_ORGANIC_EXCLUDE = {"Lithium Chloride", "Magnesium"}


def fetch_json(url, timeout=20):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout, context=_CTX) as resp:
        return json.loads(resp.read())


def resolve_chembl_id(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    inchi_key = Chem.MolToInchiKey(mol)
    url = f"{CHEMBL_API}/molecule.json?molecule_structures__standard_inchi_key={inchi_key}"
    try:
        data = fetch_json(url)
        mols = data.get("molecules", [])
        return mols[0]["molecule_chembl_id"] if mols else None
    except Exception:
        return None


def get_targets_for_molecule(chembl_id):
    """Return a list of UniProt accessions, preferring curated mechanism data."""
    try:
        data = fetch_json(f"{CHEMBL_API}/mechanism.json?molecule_chembl_id={chembl_id}")
        target_ids = [m["target_chembl_id"] for m in data.get("mechanisms", []) if m.get("target_chembl_id")]
    except Exception:
        target_ids = []

    if not target_ids:
        try:
            data = fetch_json(
                f"{CHEMBL_API}/activity.json?molecule_chembl_id={chembl_id}"
                f"&pchembl_value__gte=6&order_by=-pchembl_value&limit=5"
            )
            target_ids = list({a["target_chembl_id"] for a in data.get("activities", []) if a.get("target_chembl_id")})
        except Exception:
            target_ids = []

    accessions = []
    for tid in target_ids[:5]:
        try:
            tdata = fetch_json(f"{CHEMBL_API}/target/{tid}.json")
            for comp in tdata.get("target_components", []):
                acc = comp.get("accession")
                if acc:
                    accessions.append(acc)
        except Exception:
            continue
        time.sleep(0.2)
    return list(dict.fromkeys(accessions))


def string_resolve_gene(accession):
    try:
        data = fetch_json(f"{STRING_API}/json/get_string_ids?identifiers={accession}&species=9606")
        return data[0]["preferredName"] if data else None
    except Exception:
        return None


def string_partners_in_vocab(gene, vocab, limit=30):
    try:
        data = fetch_json(f"{STRING_API}/json/interaction_partners?identifiers={urllib.parse.quote(gene)}"
                           f"&species=9606&limit={limit}")
        return [d["preferredName_B"] for d in data if d["preferredName_B"] in vocab]
    except Exception:
        return []


def string_network(genes):
    ids = "%0d".join(urllib.parse.quote(g) for g in genes)
    try:
        return fetch_json(f"{STRING_API}/json/network?identifiers={ids}&species=9606")
    except Exception:
        return []


def build_compound_network(smiles, vocab):
    chembl_id = resolve_chembl_id(smiles)
    if chembl_id is None:
        return None, "no_chembl_match"

    accessions = get_targets_for_molecule(chembl_id)
    if not accessions:
        return None, "no_target_data"

    seed_genes = set()
    for acc in accessions:
        gene = string_resolve_gene(acc)
        time.sleep(0.2)
        if gene is None:
            continue
        if gene in vocab:
            seed_genes.add(gene)
        else:
            seed_genes.update(string_partners_in_vocab(gene, vocab))
        time.sleep(0.2)

    if not seed_genes:
        return None, "no_vocab_overlap"
    if len(seed_genes) == 1:
        # a lone node is valid but has no edges; still usable (VGAE handles isolated nodes)
        return pd.DataFrame(columns=["#node1", "node2", "node1_string_id", "node2_string_id",
                                      "neighborhood_on_chromosome", "gene_fusion",
                                      "phylogenetic_cooccurrence", "homology", "coexpression",
                                      "experimentally_determined_interaction", "database_annotated",
                                      "automated_textmining", "combined_score"]), f"single_node:{list(seed_genes)[0]}"

    edge_columns = ["#node1", "node2", "node1_string_id", "node2_string_id",
                     "neighborhood_on_chromosome", "gene_fusion", "phylogenetic_cooccurrence",
                     "homology", "coexpression", "experimentally_determined_interaction",
                     "database_annotated", "automated_textmining", "combined_score"]
    edges = string_network(sorted(seed_genes))
    rows = []
    for e in edges:
        rows.append({
            "#node1": e["preferredName_A"], "node2": e["preferredName_B"],
            "node1_string_id": e["stringId_A"], "node2_string_id": e["stringId_B"],
            "neighborhood_on_chromosome": e.get("nscore", 0), "gene_fusion": e.get("fscore", 0),
            "phylogenetic_cooccurrence": e.get("pscore", 0), "homology": 0,
            "coexpression": e.get("ascore", 0),
            "experimentally_determined_interaction": e.get("escore", 0),
            "database_annotated": e.get("dscore", 0), "automated_textmining": e.get("tscore", 0),
            "combined_score": e.get("score", 0),
        })
    return pd.DataFrame(rows, columns=edge_columns), f"ok:{len(seed_genes)}_genes_{len(rows)}_edges"


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    vocab = set(joblib.load(D3_ENCODER_PKL).classes_)
    print(f"vocabulary size: {len(vocab)}")

    ext = pd.read_csv(EXTERNAL_SET_CSV)
    ext = ext[~ext["compound"].isin(NON_ORGANIC_EXCLUDE)].reset_index(drop=True)

    coverage = []
    for i, row in ext.iterrows():
        name, smiles = row["compound"], row["smiles"]
        df, status = build_compound_network(smiles, vocab)
        if df is not None:
            out_path = f"{OUT_DIR}/{name}.tsv"
            df.to_csv(out_path, sep="\t", index=False)
        coverage.append({"compound": name, "status": status, "has_network": df is not None})
        print(f"[{i+1}/{len(ext)}] {name}: {status}")
        time.sleep(0.3)

    cov_df = pd.DataFrame(coverage)
    cov_df.to_csv(COVERAGE_LOG, index=False)
    n_ok = cov_df["has_network"].sum()
    print(f"\ncoverage: {n_ok}/{len(cov_df)} compounds have a D3 network "
          f"({len(cov_df) - n_ok} lack usable target/vocabulary data)")


if __name__ == "__main__":
    main()
