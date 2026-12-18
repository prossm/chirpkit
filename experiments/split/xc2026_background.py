#!/usr/bin/env python3
"""
Does a listed background species go with wrong answers on the 2026 set?

Re-lists the test set's species on xeno-canto (API v3, gen + sp + since:2026-01-01, one request per
second) to read each recording's 'also' field (background species), then splits Perch 7.0 and
BirdNET retrained accuracy by whether any background species is listed. Scored on the 1,285
recordings whose recordist is in training only; the 149 new-recordist recordings are held back.
Writes xc2026_background.json (per-ID background lists) and xc2026_background_results.json.
"""
import csv
import json
import os
import time
from pathlib import Path

import requests
import torch

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "experiments/split"
KEY = open(os.path.expanduser("~/.config/xeno-canto/api_key")).read().strip()
test = list(csv.DictReader(open(ROOT / "data/manifests/xc2026_manifest.csv")))
want = {r["xc_id"] for r in test}
f = HERE / "xc2026_background.json"
also = json.loads(f.read_text()) if f.exists() else {}
if not also:
    for sp in sorted({r["species"] for r in test}):
        gen, s = sp.split()[:2]
        page, pages = 1, 1
        while page <= pages:
            for attempt in range(4):
                try:
                    r = requests.get("https://xeno-canto.org/api/3/recordings", timeout=60,
                                     headers={"User-Agent": "chirpkit-eval/0.1"},
                                     params={"query": f"gen:{gen} sp:{s} since:2026-01-01", "page": page,
                                             "key": KEY, "per_page": 500})
                    if r.ok:
                        break
                except Exception:
                    pass
                time.sleep(5 * (attempt + 1))
            j = r.json()
            pages = int(j.get("numPages", 1))
            for rec in j.get("recordings", []):
                if rec["id"] in want:
                    also[rec["id"]] = [a for a in (rec.get("also") or []) if a and a.strip()]
            page += 1
            time.sleep(1)
    f.write_text(json.dumps(also, ensure_ascii=False, indent=0))
print(f"background lists found for {len(also)} of {len(want)} recordings")

pr = torch.load(ROOT / "data/embeddings/xc2026/probs.pt", weights_only=False)
y, ok = pr["yt"], pr["ok"]
seen = torch.tensor([r["recordist_in_training"] == "yes" for r in test])
has = torch.tensor([bool(also.get(r["xc_id"])) for r in test])
known = torch.tensor([r["xc_id"] in also for r in test])
res = {"found": len(also), "scored_on": "1,285 recordings whose recordist is in training"}
for name in ("Perch 7.0", "BirdNET retrained (corrected labels)"):
    right = pr["probs"][name]["test"].argmax(1) == y
    res[name] = {}
    for g, m in (("background species listed", has), ("none listed", ~has)):
        mm = ok & seen & known & m
        res[name][g] = {"n": int(mm.sum()), "species_accuracy": float(right[mm].float().mean())}
    print(name, json.dumps(res[name]))
(HERE / "xc2026_background_results.json").write_text(json.dumps(res, indent=1))
