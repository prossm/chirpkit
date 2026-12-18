#!/usr/bin/env python3
"""
Count only, no downloads: iNaturalist observations with sound, research grade, uploaded on or after
2026-01-01, for the 252 classes, not already in the training data (InsectSet459 iNaturalist IDs).

Names are resolved to iNaturalist taxa (/v1/taxa, rank species, exact name or a synonym match);
counts come from /v1/observations?sounds=true&quality_grade=research&created_d1=2026-01-01, with
observation IDs listed so training IDs can be excluded. One request per second, generic User-Agent.
Writes experiments/split/inat2026_count.json.
"""
import csv
import json
import re
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]
UA = {"User-Agent": "chirpkit-eval/0.1"}
API = "https://api.inaturalist.org/v1"
classes = json.loads((ROOT / "experiments/labels/class_list.json").read_text())["classes"]
train_obs = {m.group(1) for r in csv.DictReader(open(ROOT / "data/manifests/combined_manifest.csv"))
             if (m := re.search(r"_IN(\d+)_", r["path"]))}


def get(path, params):
    for a in range(4):
        try:
            r = requests.get(f"{API}/{path}", params=params, headers=UA, timeout=60)
            if r.ok:
                time.sleep(1)
                return r.json()
        except Exception:
            pass
        time.sleep(5 * (a + 1))
    raise RuntimeError(path)


out = {"criteria": "sounds=true, quality_grade=research, created_d1=2026-01-01", "species": {}, "unresolved": []}
for k, c in enumerate(classes):
    name = " ".join(c.split()[:2])
    j = get("taxa", {"q": name, "rank": "species", "per_page": 30})
    hit = next((t for t in j["results"] if t["name"] == name), None) or \
        next((t for t in j["results"] if t.get("matched_term", "").lower() == name.lower()), None)
    if not hit:
        out["unresolved"].append(c)
        continue
    ids, page = [], 1
    while True:
        o = get("observations", {"taxon_id": hit["id"], "sounds": "true", "quality_grade": "research",
                                 "created_d1": "2026-01-01", "per_page": 200, "page": page, "only_id": "true"})
        ids += [str(x["id"]) for x in o["results"]]
        if page * 200 >= o["total_results"] or not o["results"]:
            break
        page += 1
    new = [i for i in ids if i not in train_obs]
    out["species"][c] = {"inat_taxon": hit["name"], "taxon_id": hit["id"], "observations": len(ids), "not_in_training": len(new)}
    if k % 25 == 0:
        print(f"{k}/{len(classes)}", flush=True)
vals = out["species"].values()
out["total_not_in_training"] = sum(v["not_in_training"] for v in vals)
out["species_with_any"] = sum(v["not_in_training"] > 0 for v in vals)
out["species_with_5_or_more"] = sum(v["not_in_training"] >= 5 for v in vals)
(ROOT / "experiments/split/inat2026_count.json").write_text(json.dumps(out, indent=1))
print(json.dumps({k: v for k, v in out.items() if k != "species"}, indent=1))
