"""
One-time acquisition script for the Geroprotectors.org positive pool used in
external validation. Output is frozen as data/gero_new_with_smiles.json
so the validation pipeline does not depend on the website staying online
(its TLS certificate has in fact already expired -- requests below disable
verification for that reason only, against a read-only public database).

Steps: crawl the 11 listing pages -> collect all compound IDs/names -> keep
only those absent from the local 1079-compound training list -> for each
candidate, parse its life-extension experiment data to assign an Anti-Aging/
No-Anti-Aging/Unknown label -> resolve a SMILES string via PubChem (by CAS
number, falling back to compound name).

Source: https://geroprotectors.org/
"""
import re
import csv
import os
import sys
import json
import time
import urllib.request
import urllib.parse
import http.client
import ssl

BASE_URL = "https://geroprotectors.org"
HERE = os.path.dirname(os.path.abspath(__file__))
EXTVAL_DIR = os.path.dirname(HERE)
sys.path.insert(0, os.path.dirname(EXTVAL_DIR))
import config  # noqa: E402

DATA_DIR = os.path.join(EXTVAL_DIR, "data")
LOCAL_COMPOUND_LIST = os.path.join(config.TABLES_DIR, "supplementary_compound_list.csv")
OUT_JSON = os.path.join(DATA_DIR, "gero_new_with_smiles.json")

_ctx = ssl.create_default_context()
_ctx.check_hostname = False
_ctx.verify_mode = ssl.CERT_NONE


def fetch(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=20, context=_ctx) as resp:
        return resp.read().decode("utf-8", errors="ignore")


def normalize(name):
    return re.sub(r"[^a-z0-9]+", "", name.lower().strip())


def list_all_compounds():
    """Crawl the paginated listing (11 pages) for every GPxxxxx id + name."""
    seen = {}
    for page in range(1, 12):
        url = BASE_URL + ("/" if page == 1 else f"/?page={page}")
        html = fetch(url)
        for m in re.finditer(r'href="/compounds/(GP\d+)"[^>]*>([^<]+)<', html):
            gp_id, name = m.group(1), m.group(2).strip()
            seen[gp_id] = name
        time.sleep(0.3)
    return seen


def parse_detail(html):
    cas_m = re.search(r"CAS:&nbsp;([\w-]+)", html)
    cas = cas_m.group(1) if cas_m else None

    experiments = []
    for block in re.finditer(r'<div class="life-extension">.*?</dl></div>', html, re.S):
        dts = re.findall(r"<dt>([^<]+)</dt><dd>([^<]*)</dd>", block.group(0))
        experiments.append({k.strip(): v.strip() for k, v in dts})

    opposite = re.findall(
        r'<div class="oposity-effect">.*?<span>Opposite effect</span><span>([^<]*)</span>', html, re.S
    )
    return cas, experiments, opposite


def to_float(s):
    try:
        return None if s in ("", "—", None) else float(s)
    except ValueError:
        return None


def label_compound(experiments, opposite):
    ls_values = []
    for e in experiments:
        for key in ("Mean LS (%)", "Median LS (%)", "Max LS (%)", "Mortality rate derease (%)"):
            v = to_float(e.get(key))
            if v is not None:
                ls_values.append(v)
    has_opposite = any(o.strip().lower() == "yes" for o in opposite)

    if not ls_values and not experiments:
        return "Unknown"
    if ls_values and max(ls_values) > 0 and not (has_opposite and max(ls_values) <= 0):
        return "Anti-Aging"
    if ls_values and max(ls_values) <= 0:
        return "No-Anti-Aging"
    if not ls_values and has_opposite:
        return "No-Anti-Aging"
    return "Unknown"


def resolve_smiles(cas, name):
    for query in (cas, name):
        if not query:
            continue
        url = (BASE_URL.replace(BASE_URL, "https://pubchem.ncbi.nlm.nih.gov/rest/pug")
               + f"/compound/name/{urllib.parse.quote(query)}/property/SMILES,ConnectivitySMILES/JSON")
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=8) as resp:
                data = json.loads(resp.read())
                prop = data["PropertyTable"]["Properties"][0]
                smiles = prop.get("SMILES") or prop.get("ConnectivitySMILES")
                if smiles:
                    return smiles
        except (urllib.error.URLError, http.client.HTTPException, KeyError, IndexError):
            pass
        time.sleep(0.2)
    return None


def main():
    local_names = set()
    with open(LOCAL_COMPOUND_LIST, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            local_names.add(normalize(row["Compound Name"]))

    all_compounds = list_all_compounds()
    print(f"Geroprotectors.org total unique compounds: {len(all_compounds)}")

    candidates = {gp: name for gp, name in all_compounds.items() if normalize(name) not in local_names}
    print(f"independent of local 1079-compound list: {len(candidates)}")

    records = []
    for gp_id, name in candidates.items():
        html = fetch(f"{BASE_URL}/compounds/{gp_id}")
        cas, experiments, opposite = parse_detail(html)
        label = label_compound(experiments, opposite)
        smiles = resolve_smiles(cas, name) if label == "Anti-Aging" else None
        records.append({"gp_id": gp_id, "name": name, "cas": cas, "label": label, "smiles": smiles})
        time.sleep(0.3)

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)

    n_pos = sum(1 for r in records if r["label"] == "Anti-Aging" and r["smiles"])
    print(f"labeled Anti-Aging with resolved SMILES: {n_pos} -> wrote {OUT_JSON}")


if __name__ == "__main__":
    main()
