#!/usr/bin/env python3
"""
Final, one-time scoring of the held-out test sets, for the crops model (arm B, 3% cut-offs) and
Perch 7.0. Run once; nothing is tuned on these sets.

Test sets:
  - the 149 2026 xeno-canto recordings whose recordist is not in training
  - the 2026 iNaturalist TEST set (observer not in training): balanced 1,794 (primary), all 3,879 (secondary)

Ship rule, fixed before scoring (Patrick, Dec 18): ship the crops model unless its whole-recording
species accuracy on the balanced iNaturalist test set is more than 2 points below Perch 7.0's.

Writes experiments/split/final_test_results.json; refuses to run if it already exists.
"""
import csv
import json
import sys
from math import comb
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
LAB, HERE = ROOT / "experiments/labels", ROOT / "experiments/perch"
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experiments/hyperbolic"), str(LAB)]
from compare_heads import Context, backoff_nodes, outcome  # noqa: E402
from chirpkit.perch.ensemble import PerchEnsembleClassifier  # noqa: E402

OUTF = ROOT / "experiments/split/final_test_results.json"
if OUTF.exists():
    sys.exit(f"{OUTF} exists: the test sets are scored once")
RULE = ("ship the crops model unless its whole-recording species accuracy on the balanced iNaturalist "
        "test set is more than 2 points below Perch 7.0's")

classes = json.loads((LAB / "class_list.json").read_text())["classes"]
cid = {c: i for i, c in enumerate(classes)}
ctx = Context(classes, HERE / "taxonomy_252.csv", merge=False)


def windows(E, keep):
    off = np.load(E / "perch_offsets.npy")
    W = np.load(E / "perch_windows.npy", mmap_mode="r")
    idx = [i for i in keep if off[i + 1] > off[i]]
    P = torch.from_numpy(np.stack([np.asarray(W[off[i]:off[i + 1]], np.float32).mean(0) for i in idx]))
    Pw = torch.from_numpy(np.concatenate([np.asarray(W[off[i]:off[i + 1]], np.float32) for i in idx]))
    return idx, P, Pw, [int(off[i + 1] - off[i]) for i in idx]


sets = {}
xc = list(csv.DictReader(open(ROOT / "data/manifests/xc2026_manifest.csv")))
idx, P, Pw, n = windows(ROOT / "data/embeddings/xc2026", [i for i, r in enumerate(xc) if r["recordist_in_training"] == "no"])
sets["xeno-canto 2026, new recordists (149)"] = (P, Pw, n, [xc[i]["class"] for i in idx])
man = {r["obs_id"]: r for r in csv.DictReader(open(ROOT / "data/manifests/inat2026_manifest.csv"))}
rows = json.loads((ROOT / "data/embeddings/inat2026/rows.json").read_text())
for name, f in (("iNaturalist 2026 test, balanced (primary)", lambda r: r["set"] == "test" and r["balanced"] == "True"),
                ("iNaturalist 2026 test, all (secondary)", lambda r: r["set"] == "test")):
    idx, P, Pw, n = windows(ROOT / "data/embeddings/inat2026", [i for i, o in enumerate(rows) if f(man[o])])
    sets[name] = (P, Pw, n, [man[rows[i]]["class"] for i in idx])


def temp(p, t):
    return p if t is None else (p.clamp_min(1e-12).log() / t).softmax(1)


def load_ens(d):
    e = PerchEnsembleClassifier(d)
    e.load_models()
    return lambda X: torch.cat([e.probabilities(X[j:j + 8192].numpy()).float() for j in range(0, len(X), 8192)])


def backoff(p, yy, tau):
    return outcome(backoff_nodes(p.numpy() @ ctx.member.T, ctx, tau), yy.numpy(), ctx)


def top1(p, yy, t):
    c, k = p.max(1)
    a = c >= t
    return {"answered": float(a.float().mean()),
            "wrong_among_answered": float((k[a] != yy[a]).float().mean()) if a.any() else float("nan")}


def mcnemar(b, c):
    k, m = min(b, c), b + c
    return 1.0 if m == 0 else min(1.0, 2 * sum(comb(m, i) for i in range(k + 1)) / 2 ** m)


ai = json.loads((ROOT / "models/trained/chirpkit-perch-aug/ensemble_info.json").read_text())["calibration"]
c7 = json.loads((ROOT / "experiments/split/calibration_results.json").read_text())["Perch 7.0"]["validation"]
models = {"crops (arm B, 3% cut-offs)": (load_ens(ROOT / "models/trained/chirpkit-perch-aug"),
                                         (ai["recording"]["temperature"], ai["recording"]["backoff"], ai["recording"]["top1"]),
                                         (ai["window"]["temperature"], ai["window"]["backoff"], ai["window"]["top1"])),
          "Perch 7.0": (load_ens(ROOT / "models/trained/chirpkit-perch-ensemble"),
                        (None, c7["backoff_threshold"], c7["top1_threshold"]), (None, c7["backoff_threshold"], c7["top1_threshold"]))}
res = {"rule": RULE, "sets": {}}
for sname, (P, Pw, n, labels) in sets.items():
    yt = torch.tensor([cid[c] for c in labels])
    ytw = torch.cat([yt[k].repeat(m) for k, m in enumerate(n)])
    out = {"recordings": len(yt), "windows": len(ytw), "species": len(set(labels))}
    right = {}
    for mname, (f, (T, b, t), (Tw, wb, wt)) in models.items():
        p, pw = temp(f(P), T), temp(f(Pw), Tw)
        right[mname] = p.argmax(1) == yt
        pc = torch.zeros(len(classes))
        for c in set(yt.tolist()):
            pc[c] = right[mname][yt == c].float().mean()
        out[mname] = {"recording_accuracy": float(right[mname].float().mean()),
                      "per_species_accuracy": float(pc[list(set(yt.tolist()))].mean()),
                      "recording_at_cutoffs": {"cutoffs": [b, t], "backoff": backoff(p, yt, b), "top1": top1(p, yt, t)},
                      "single_window_accuracy": float((pw.argmax(1) == ytw).float().mean()),
                      "window_at_cutoffs": {"cutoffs": [wb, wt], "backoff": backoff(pw, ytw, wb), "top1": top1(pw, ytw, wt)}}
    a, o = right["crops (arm B, 3% cut-offs)"], right["Perch 7.0"]
    b, c = int((a & ~o).sum()), int((~a & o).sum())
    out["head_to_head"] = {"crops_right_7.0_wrong": b, "7.0_right_crops_wrong": c, "exact_mcnemar_p": mcnemar(b, c)}
    res["sets"][sname] = out
    print(sname, json.dumps({k: (v["recording_accuracy"], v["recording_at_cutoffs"]["backoff"]["exact"],
                                 v["recording_at_cutoffs"]["backoff"]["wrong"], v["single_window_accuracy"])
                             if isinstance(v, dict) and "recording_accuracy" in v else v for k, v in out.items()}))
prim = res["sets"]["iNaturalist 2026 test, balanced (primary)"]
gap = prim["crops (arm B, 3% cut-offs)"]["recording_accuracy"] - prim["Perch 7.0"]["recording_accuracy"]
res["decision"] = {"crops_minus_7.0_points": round(100 * gap, 2), "ship": bool(gap >= -0.02)}
print("decision:", res["decision"])
OUTF.write_text(json.dumps(res, indent=1))
