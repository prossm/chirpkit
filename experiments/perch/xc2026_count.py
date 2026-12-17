#!/usr/bin/env python3
"""
Count xeno-canto recordings uploaded in 2026 for ChirpKit's 252 species (the fair test set):
recordings Perch 2.0 (released August 2025) cannot have heard. Excludes every recording ID
already in data/manifests/combined_manifest.csv; only recordings whose identification status is
'identified' and whose audio is available (not a restricted species) count as usable. Lists candidates; downloads nothing.
The API key is read from ~/.config/xeno-canto/api_key (or XC_API_KEY) and never printed.
"""
import csv
import json
import os
import time
from collections import Counter
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]
key = os.environ.get("XC_API_KEY") or open(os.path.expanduser("~/.config/xeno-canto/api_key")).read().strip()
classes = json.loads((ROOT / "experiments/labels/class_list.json").read_text())["classes"]
known = {r["xc_id"] for r in csv.DictReader(open(ROOT / "data/manifests/combined_manifest.csv")) if r["xc_id"]}
out, per_species, errors = [], {}, []
for c in classes:
    gen, sp = c.split()[:2]
    page, pages = 1, 1
    while page <= pages:
        try:
            r = requests.get("https://xeno-canto.org/api/3/recordings", timeout=60,
                             params={"query": f"gen:{gen} sp:{sp} since:2026-01-01", "key": key, "page": page, "per_page": 500},
                             headers={"User-Agent": "chirpkit-eval/0.1"})
            j = r.json()
        except Exception as e:
            errors.append([c, str(e).replace(key, "<key>")[:200]])
            break
        pages = int(j.get("numPages", 1))
        for rec in j.get("recordings", []):
            if rec["uploaded"] < "2026-01-01" or rec["id"] in known:
                continue
            row = {k: rec.get(k) for k in ("id", "gen", "sp", "en", "grp", "status", "lic", "date", "uploaded",
                                           "length", "q", "type", "cnt", "smp", "file", "file-name")} | {"class": c}
            row["usable"] = rec.get("status") == "identified" and bool(rec.get("file")) and "_meta" not in rec
            out.append(row)
        page += 1
        time.sleep(1)
    per_species[c] = sum(o["class"] == c and o["usable"] for o in out)
(ROOT / "experiments/perch/xc2026_candidates.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
use = [o for o in out if o["usable"]]
lic = Counter(o["lic"].rstrip("/").split("/licenses/")[-1] for o in use)
mins = sum(int(m) * 60 + int(s) for m, s in (o["length"].split(":")[-2:] for o in use)) / 60
print(json.dumps({"found": len(out), "not_usable": dict(Counter(f"{o['status']}, file={'yes' if o['file'] else 'no'}"
                                                              for o in out if not o["usable"])), "recordings": len(use), "species_with_any": sum(v > 0 for v in per_species.values()),
                  "species_with_5_plus": sum(v >= 5 for v in per_species.values()), "audio_minutes": round(mins),
                  "licences": dict(lic), "quality": dict(Counter(o["q"] for o in use)),
                  "groups": dict(Counter(o["grp"] for o in use)), "errors": errors,
                  "top_species": Counter({k: v for k, v in per_species.items()}).most_common(12)}, indent=1))
