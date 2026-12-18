#!/usr/bin/env python3
"""
The 30 most confident wrong Perch 7.0 answers among the 1,285 2026 recordings whose recordist is in
training (the 149 new-recordist recordings are left out), with xeno-canto links, for listening.
Uses the probabilities saved by experiments/split/calibration.py. Writes confident_wrong_1285.csv.
"""
import csv
import json
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
classes = json.loads((ROOT / "experiments/labels/class_list.json").read_text())["classes"]
pr = torch.load(ROOT / "data/embeddings/xc2026/probs.pt", weights_only=False)
test = list(csv.DictReader(open(ROOT / "data/manifests/xc2026_manifest.csv")))
p, y, ok = pr["probs"]["Perch 7.0"]["test"], pr["yt"], pr["ok"]
conf, top = p.topk(2, dim=1)
out = []
for i, r in enumerate(test):
    if r["recordist_in_training"] != "yes" or not ok[i] or top[i, 0] == y[i]:
        continue
    out.append({"xc_id": r["xc_id"], "link": f"https://xeno-canto.org/{r['xc_id']}", "label": r["class"],
                "perch_answer": classes[top[i, 0]], "confidence": round(float(conf[i, 0]), 3),
                "second": classes[top[i, 1]], "second_conf": round(float(conf[i, 1]), 3),
                "prob_of_label": round(float(p[i, y[i]]), 4), "same_genus": r["class"].split()[0] == classes[top[i, 0]].split()[0],
                "quality": r["quality"], "length": r["length"], "country": r["country"], "recordist": r["recordist"],
                "recordist_has_this_species_in_training": r["recordist_has_this_species_in_training"]})
out.sort(key=lambda d: -d["confidence"])
with open(ROOT / "experiments/split/confident_wrong_1285.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0]))
    w.writeheader()
    w.writerows(out[:30])
print(f"{len(out)} wrong among the 1,285; top 30 written")
for d in out[:30]:
    print(f"{d['confidence']:.2f}  {d['link']}  label {d['label']} -> {d['perch_answer']}  "
          f"(label prob {d['prob_of_label']:.3f}; {d['quality']}, {d['length']}, {d['country']}; {d['recordist']})")
