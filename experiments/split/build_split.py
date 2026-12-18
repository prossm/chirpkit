#!/usr/bin/env python3
"""
A recordist-grouped split of the 25,140 training recordings, and what the current models score on
the part of it they can be scored on.

Who recorded what:
  xeno-canto recordings: the recordist from xeno-canto (group_meta.json).
  InsectSet459 files from iNaturalist: the observer (login and display name) from iNaturalist;
    otherwise InsectSet459's own 'contributor' column.
  Names are compared after removing accents, case, spaces, and punctuation, so 'mathieu_pelissie'
  on iNaturalist and 'Mathieu Pélissié' on xeno-canto are one person. An iNaturalist login and
  display name are the same person.
Groups (union-find): recordings by the same person are one group. With --site, recordings within
  the same 0.1-degree cell (about 11 km) are also joined, whoever made them. Identical audio and
  the same xeno-canto ID in both sources are always joined (overlap_val_rows.csv).
Assignment: groups in random order (seed 0), largest first; a group goes to validation when that
  moves its species toward 30% validation, and never when it would leave a species with no
  training recordings. Species recorded by one group only therefore have no validation recordings.
Scoring the current models (trained on the old random split) is only fair on old-validation
  recordings whose group has nothing in old training; the old validation set is also split into the
  three recordist groups of the fair test.
Writes experiments/split/grouped_split.csv (path, row, group, split) and grouped_split_results.json.
"""
import csv
import json
import random
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
SITE = "--site" in sys.argv
NIGHT = "--site-night" in sys.argv  # join same 0.1-degree cell only on the same date
SITE = SITE and not NIGHT
TAG = "_site_night" if NIGHT else "_site" if SITE else ""
F = 0.30
rows = list(csv.DictReader(open(ROOT / "data/manifests/label_corrections.csv")))
meta = json.loads((ROOT / "experiments/split/group_meta.json").read_text())
ann = {Path(r["file_name"]).stem: r for r in csv.DictReader(open(ROOT / "data/raw/insectset459/InsectSet459_Train_Val_Annotation.csv"))}


def norm(s):
    s = unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]", "", s)


parent = {}


def find(x):
    parent.setdefault(x, x)
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


def union(a, b):
    parent[find(a)] = find(b)


who, cell, src_of = {}, {}, Counter()
for r in rows:
    p = r["path"]
    node = "row:" + p
    find(node)
    names, lat, lon, date = [], None, None, None
    m = re.search(r"_IN(\d+)_", p)
    if r["xc_id"] and r["xc_id"] in meta["xc"]:
        x = meta["xc"][r["xc_id"]]
        names, lat, lon, date = [x["rec"]], x["lat"], x["lon"], x["date"]
        src_of["xeno-canto"] += 1
    elif m and meta["inat"].get(m.group(1)):
        x = meta["inat"][m.group(1)]
        names, lat, lon, date = [x["login"], x["name"]], x["lat"], x["lon"], x["date"]
        src_of["iNaturalist"] += 1
    if not any(norm(n) for n in names) and Path(p).stem in ann:
        names = [ann[Path(p).stem]["contributor"]]
        src_of["InsectSet459 contributor column"] += 1
    keys = [norm(n) for n in names if norm(n)]
    if not keys:
        src_of["unknown"] += 1
    for k in keys:
        union(node, "who:" + k)
    who[p] = keys[0] if keys else None
    try:
        c = (round(float(lat), 1), round(float(lon), 1))
        cell[p] = c
        if SITE:
            union(node, f"site:{c}")
        if NIGHT and date and not str(date).endswith("-00"):
            union(node, f"night:{c}:{date}")
    except (TypeError, ValueError):
        cell[p] = None
for d in csv.DictReader(open(ROOT / "experiments/labels/overlap_val_rows.csv")):
    union("row:" + d["val_path"], "row:" + d["train_path"])
byxc = defaultdict(list)
for r in rows:
    if r["xc_id"]:
        byxc[r["xc_id"]].append(r["path"])
for ps in byxc.values():
    for q in ps[1:]:
        union("row:" + ps[0], "row:" + q)

grp = {r["path"]: find("row:" + r["path"]) for r in rows}
inc = [r for r in rows if r["in_class_list"] == "1"]
members = defaultdict(list)
for r in inc:
    members[grp[r["path"]]].append(r)
tot = Counter(r["corrected_label"] for r in inc)

# ---- assignment
order = list(members)
random.Random(0).shuffle(order)
order.sort(key=lambda g: -len(members[g]))
left = Counter(tot)
V, T = Counter(), Counter()
split = {}
for g in order:
    n = Counter(r["corrected_label"] for r in members[g])
    starve = any(T[s] + left[s] - k == 0 for s, k in n.items())
    gain = sum(k * (F * tot[s] - V[s] - k / 2) / tot[s] for s, k in n.items())
    side = "val" if (not starve and gain > 0) else "train"
    for s, k in n.items():
        left[s] -= k
        (V if side == "val" else T)[s] += k
    split[g] = side


# ---- improve: flip single groups while that lowers the cost. Cost: squared distance of each
# species' validation share from 30%, plus a large penalty for a species that could have validation
# recordings (two or more groups) but has none; a flip that leaves a species with no training
# recordings is never made.
ngroups = Counter()
for g in members:
    for s in {r["corrected_label"] for r in members[g]}:
        ngroups[s] += 1
cnt = {g: Counter(r["corrected_label"] for r in members[g]) for g in members}


def sp_cost(s, v):
    return ((v / tot[s] - F) ** 2) + (1.0 if v == 0 and ngroups[s] > 1 else 0.0)


for sweep in range(20):
    flips = 0
    for g in order:
        n = cnt[g]
        to_val = split[g] == "train"
        if to_val and any(T[s] - k == 0 for s, k in n.items()):
            continue
        sign = 1 if to_val else -1
        d = sum(sp_cost(s, V[s] + sign * k) - sp_cost(s, V[s]) for s, k in n.items())
        if d < -1e-9:
            for s, k in n.items():
                V[s] += sign * k
                T[s] -= sign * k
            split[g] = "val" if to_val else "train"
            flips += 1
    if not flips:
        break
out = ROOT / "experiments/split" / f"grouped_split{TAG}.csv"
with open(out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["path", "row", "old_split", "label", "recordist_key", "group", "split"])
    gid = {g: i for i, g in enumerate(order)}
    for r in rows:
        g = grp[r["path"]]
        w.writerow([r["path"], r["row"], r["split"], r["corrected_label"], who[r["path"]] or "",
                    gid.get(g, -1), split.get(g, "excluded")])

sizes = sorted((len(v) for v in members.values()), reverse=True)
nv = sum(V.values())
no_val = sorted(s for s in tot if V[s] == 0)
frac = np.array([V[s] / tot[s] for s in tot])
res = {"site_joined": "any date" if SITE else "same date" if NIGHT else "no", "recordist_from": dict(src_of), "recordings": len(inc),
       "people": len({k for k in who.values() if k}), "groups": len(members),
       "largest_groups": sizes[:10], "largest_group_share": sizes[0] / len(inc),
       "train": len(inc) - nv, "val": nv, "val_share": nv / len(inc),
       "species_with_validation": len(tot) - len(no_val), "species_without_validation": len(no_val),
       "species_without_validation_recordings": sum(tot[s] for s in no_val),
       "species_val_share_quartiles": [float(q) for q in np.percentile(frac[frac > 0], [25, 50, 75])],
       "species_without_validation_list": no_val}

# ---- current models on the old split, by recordist relation to old training
pr = torch.load(ROOT / "data/embeddings/xc2026/probs.pt", weights_only=False)
oldv = sorted((r for r in rows if r["split"] == "val"), key=lambda r: int(r["row"]))
old_train_groups = {grp[r["path"]] for r in rows if r["split"] == "train"}
tr_people = defaultdict(set)
for r in rows:
    if r["split"] == "train" and who[r["path"]]:
        tr_people[who[r["path"]]].add(r["corrected_label"])
fair = pr["fair_v"].numpy()
rel = []
for r in oldv:
    k = who[r["path"]]
    rel.append("unknown recordist" if not k else "new recordist" if k not in tr_people else
               "same recordist and species" if r["corrected_label"] in tr_people[k] else "recordist in training, other species")
rel = np.array(rel)
clean = np.array([grp[r["path"]] not in old_train_groups for r in oldv])
newval = np.array([split.get(grp[r["path"]]) == "val" for r in oldv])
yv = pr["yv"]
res["current_models_on_old_validation"] = {}
for name, d in pr["probs"].items():
    pred = d["val"].argmax(1)
    right = (pred == yv).numpy()
    out_m = {}
    for g, m in [("all (old validation, not in training)", fair),
                 ("new recordist", fair & (rel == "new recordist")),
                 ("recordist in training, other species", fair & (rel == "recordist in training, other species")),
                 ("same recordist and species", fair & (rel == "same recordist and species")),
                 ("unknown recordist", fair & (rel == "unknown recordist")),
                 ("group has nothing in old training", fair & clean),
                 ("in the new grouped validation and nothing in old training", fair & clean & newval)]:
        out_m[g] = {"n": int(m.sum()), "species": float(right[m].mean()) if m.any() else None,
                    "species_count": len({r["corrected_label"] for r, mm in zip(oldv, m) if mm})}
    res["current_models_on_old_validation"][name] = out_m
(ROOT / "experiments/split" / f"grouped_split{TAG}_results.json").write_text(
    json.dumps(res, indent=1, ensure_ascii=False))
print(json.dumps({k: v for k, v in res.items() if k != "species_without_validation_list"}, indent=1, ensure_ascii=False))
