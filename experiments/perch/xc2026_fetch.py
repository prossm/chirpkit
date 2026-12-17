#!/usr/bin/env python3
"""
Build and download the 2026 fair-test set (recordings Perch 2.0, released August 2025, cannot
have heard), and the recordist of every xeno-canto recording in the training data.

1. For each of the 252 classes, query xeno-canto API v3 (gen + sp, no date filter, 500 per page)
   and keep every recording's ID and recordist (recordists.json).
2. Test set: uploaded on or after 2026-01-01, ID not in combined_manifest.csv, identification
   status 'identified', audio available. Manifest: data/raw/xc2026/manifest.csv (ID, class,
   species, licence, recordist, quality, dates, length, country, recordist seen in training).
3. Download each file to data/raw/xc2026/ at one request per second; resumable.
Audio stays local (git-ignored) and is never redistributed; licences are in the manifest.
The key is read from ~/.config/xeno-canto/api_key and never printed.
"""
import csv
import json
import os
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/raw/xc2026"
OUT.mkdir(parents=True, exist_ok=True)
KEY = os.environ.get("XC_API_KEY") or open(os.path.expanduser("~/.config/xeno-canto/api_key")).read().strip()
UA = {"User-Agent": "chirpkit-eval/0.1"}
classes = json.loads((ROOT / "experiments/labels/class_list.json").read_text())["classes"]
train_ids = {r["xc_id"]: r for r in csv.DictReader(open(ROOT / "data/manifests/label_corrections.csv"))
             if r["xc_id"] and r["split"] == "train"}
known = {r["xc_id"] for r in csv.DictReader(open(ROOT / "data/manifests/combined_manifest.csv")) if r["xc_id"]}


def get(params):
    for attempt in range(3):
        try:
            r = requests.get("https://xeno-canto.org/api/3/recordings", timeout=60, headers=UA,
                             params={**params, "key": KEY, "per_page": 500})
            if r.ok:
                return r.json()
        except Exception:
            pass
        time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"query failed: {params['query']}")


rec_file = ROOT / "experiments/perch/xc2026_recordists.json"
if rec_file.exists():
    data = json.loads(rec_file.read_text())
else:
    data = {"recordings": {}, "errors": []}
    for c in classes:
        gen, sp = c.split()[:2]
        page, pages = 1, 1
        while page <= pages:
            try:
                j = get({"query": f"gen:{gen} sp:{sp}", "page": page})
            except RuntimeError as e:
                data["errors"].append(str(e))
                break
            pages = int(j.get("numPages", 1))
            for r in j.get("recordings", []):
                data["recordings"][r["id"]] = {k: r.get(k) for k in (
                    "gen", "sp", "en", "rec", "lic", "q", "date", "uploaded", "length", "cnt", "status",
                    "file", "file-name", "smp", "type")} | {"class": c, "restricted": "_meta" in r}
            page += 1
            time.sleep(1)
    rec_file.write_text(json.dumps(data, ensure_ascii=False))
allrec = data["recordings"]
print(f"{len(allrec)} recordings listed for the 252 classes; query errors: {len(data['errors'])}")

# recordists in the training data (xeno-canto IDs only; iNaturalist-sourced InsectSet files have none)
train_rec = {}
for xid, row in train_ids.items():
    if xid in allrec:
        train_rec.setdefault(allrec[xid]["rec"], set()).add(row["corrected_label"])
print(f"training xeno-canto IDs with a known recordist: {sum(x in allrec for x in train_ids)} of {len(train_ids)}; "
      f"{len(train_rec)} recordists")

test = [(i, r) for i, r in allrec.items() if r["uploaded"] >= "2026-01-01" and i not in known
        and r["status"] == "identified" and r["file"] and not r["restricted"]]
test.sort(key=lambda x: int(x[0]))
rows = []
for i, r in test:
    ext = Path(r["file-name"]).suffix.lower() or ".mp3"
    rows.append({"xc_id": i, "class": r["class"], "species": f"{r['gen']} {r['sp']}", "en": r["en"],
                 "recordist": r["rec"], "licence": r["lic"], "quality": r["q"], "recorded": r["date"],
                 "uploaded": r["uploaded"], "length": r["length"], "country": r["cnt"], "sample_rate": r["smp"],
                 "recordist_in_training": "yes" if r["rec"] in train_rec else "no",
                 "recordist_has_this_species_in_training": "yes" if r["class"] in train_rec.get(r["rec"], ()) else "no",
                 "file": f"XC{i}{ext}", "url": r["file"]})
with (OUT / "manifest.csv").open("w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print(f"test set: {len(rows)} recordings; recordist seen in training: "
      f"{sum(r['recordist_in_training'] == 'yes' for r in rows)}; same recordist and species: "
      f"{sum(r['recordist_has_this_species_in_training'] == 'yes' for r in rows)}", flush=True)

failed = []
for k, r in enumerate(rows, 1):
    dest = OUT / r["file"]
    if dest.exists() and dest.stat().st_size > 0:
        continue
    try:
        resp = requests.get(r["url"], timeout=300, headers=UA)
        resp.raise_for_status()
        tmp = dest.with_suffix(".part")
        tmp.write_bytes(resp.content)
        tmp.rename(dest)
    except Exception as e:
        failed.append((r["xc_id"], str(e).replace(KEY, "<key>")[:150]))
    if k % 100 == 0:
        print(f"  downloaded {k}/{len(rows)}", flush=True)
    time.sleep(1)
print(f"download done; failed {len(failed)}: {failed[:10]}")
