"""
D2 (ADMET) acquisition for the 87 external validation compounds, via
ADMETlab 2.0's batch screening endpoint (https://admetmesh.scbdd.com/).

The site's public-facing single-molecule form is JS-driven, but the batch
upload endpoint (/service/screening/cal) accepts a plain multipart POST of a
SMILES list and returns a results page containing a direct CSV download
link -- no browser automation needed. Output columns are identical to the
original training data's ADMET schema (same 89 columns), just in a
different order; this script re-orders to the reference column order (see
data/d2_feature_columns.txt) before saving, since the model's frozen
MinMaxScaler expects a fixed column order.
"""
import os
import re
import ssl
import time
import urllib.request

import pandas as pd

_CTX = ssl.create_default_context()
_CTX.check_hostname = False
_CTX.verify_mode = ssl.CERT_NONE

BASE = "https://admetmesh.scbdd.com"
HERE = os.path.dirname(os.path.abspath(__file__))
EXTVAL_DIR = os.path.dirname(HERE)
DATA_DIR = os.path.join(EXTVAL_DIR, "data")
EXTERNAL_SET_CSV = os.path.join(DATA_DIR, "external_test_set.csv")
REF_COLUMNS_TXT = os.path.join(DATA_DIR, "d2_feature_columns.txt")
OUT_CSV = os.path.join(DATA_DIR, "external_d2_admet.csv")

# ADMET property predictors are built for organic drug-like molecules; bare
# inorganic ions/salts have no bonds and no carbon skeleton, so ADMETlab
# errors out on them (confirmed via a ZeroDivisionError server-side). These
# two are excluded from the D2/D3 full-model pipeline for this reason, fixed
# before running (not a post-hoc exclusion to improve results); they remain
# part of the separately-reported dim1-only (D1) external validation, since
# molecular descriptors are still computable for them.
NON_ORGANIC_EXCLUDE = {"Lithium Chloride", "Magnesium"}


def submit_batch(smiles_list):
    import http.cookiejar

    cj = http.cookiejar.CookieJar()
    opener = urllib.request.build_opener(
        urllib.request.HTTPCookieProcessor(cj),
        urllib.request.HTTPSHandler(context=_CTX),
    )

    req = urllib.request.Request(f"{BASE}/service/screening/index",
                                  headers={"User-Agent": "Mozilla/5.0"})
    html = opener.open(req, timeout=20).read().decode("utf-8", errors="ignore")
    csrf = re.search(r'csrfmiddlewaretoken" value="([^"]*)"', html).group(1)

    boundary = "----admetBoundary123456"
    body = []
    body.append(f"--{boundary}\r\nContent-Disposition: form-data; name=\"csrfmiddlewaretoken\"\r\n\r\n{csrf}\r\n")
    body.append(f"--{boundary}\r\nContent-Disposition: form-data; name=\"method\"\r\n\r\n1\r\n")
    body.append(f"--{boundary}\r\nContent-Disposition: form-data; name=\"is_example\"\r\n\r\n0\r\n")
    body.append(f"--{boundary}\r\nContent-Disposition: form-data; name=\"uploadfile\"; filename=\"smiles.txt\"\r\n"
                f"Content-Type: text/plain\r\n\r\n" + "\n".join(smiles_list) + "\r\n")
    body.append(f"--{boundary}--\r\n")
    data = "".join(body).encode("utf-8")

    req = urllib.request.Request(
        f"{BASE}/service/screening/cal", data=data, method="POST",
        headers={
            "User-Agent": "Mozilla/5.0",
            "Content-Type": f"multipart/form-data; boundary={boundary}",
            "Referer": f"{BASE}/service/screening/index",
        },
    )
    resp_html = opener.open(req, timeout=60).read().decode("utf-8", errors="ignore")
    m = re.search(r'(/static/files/filter/result/tmp/[a-zA-Z0-9_.]+\.csv)', resp_html)
    if not m:
        raise RuntimeError("ADMETlab did not return a result CSV link -- check response HTML")
    return BASE + m.group(1)


def main():
    ext = pd.read_csv(EXTERNAL_SET_CSV)
    ext = ext[~ext["compound"].isin(NON_ORGANIC_EXCLUDE)].reset_index(drop=True)
    smiles_list = ext["smiles"].tolist()
    print(f"submitting {len(smiles_list)} SMILES to ADMETlab 2.0 batch screening "
          f"(excluded {len(NON_ORGANIC_EXCLUDE)} non-organic entries: {sorted(NON_ORGANIC_EXCLUDE)})...")

    csv_url = submit_batch(smiles_list)
    print(f"result: {csv_url}")
    time.sleep(1)

    req = urllib.request.Request(csv_url, headers={"User-Agent": "Mozilla/5.0"})
    raw = urllib.request.urlopen(req, timeout=30, context=_CTX).read().decode("utf-8")
    result = pd.read_csv(pd.io.common.StringIO(raw))
    print(f"received {len(result)} rows, {len(result.columns)} columns")

    ref_columns = [l.strip() for l in open(REF_COLUMNS_TXT, encoding="utf-8") if l.strip()]
    missing = [c for c in ref_columns if c not in result.columns]
    if missing:
        raise RuntimeError(f"ADMETlab result missing expected columns: {missing}")

    # Align to the compound list by row order (ADMETlab preserves submission order)
    result.insert(0, "compound", ext["compound"].values[: len(result)])
    result = result[["compound", "smiles"] + ref_columns]
    result.to_csv(OUT_CSV, index=False)
    print(f"wrote {OUT_CSV}")


if __name__ == "__main__":
    main()
