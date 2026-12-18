#!/usr/bin/env python3
"""
Check each model's cut-offs on the 2026 iNaturalist DEV set (observer already in training, 2,288
sounds), next to the 1,285 2026 xeno-canto recordings (recordist in training). Nothing is tuned here:
every temperature and cut-off comes from the model's own cross-validation (or, for Perch 7.0, its
old validation set). The iNaturalist TEST set (observer not in training) is never loaded.

Models: the new window-trained model (models/trained/chirpkit-perch-aug, 3% cut-offs), the grouped
model (models/trained/chirpkit-perch-grouped), and Perch 7.0. Whole recordings (mean of windows) and
single 5-second windows. Writes experiments/split/inat2026_dev_check.json.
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

classes = json.loads((LAB / "class_list.json").read_text())["classes"]
cid = {c: i for i, c in enumerate(classes)}
ctx = Context(classes, HERE / "taxonomy_252.csv", merge=False)

E = ROOT / "data/embeddings/inat2026"
man = {r["obs_id"]: r for r in csv.DictReader(open(ROOT / "data/manifests/inat2026_manifest.csv"))}
rows = json.loads((E / "rows.json").read_text())
off = np.load(E / "perch_offsets.npy")
W = np.load(E / "perch_windows.npy", mmap_mode="r")
idx = [i for i, o in enumerate(rows) if man[o]["set"] == "dev" and off[i + 1] > off[i]]  # DEV only
assert all(man[rows[i]]["set"] == "dev" for i in idx)
P = torch.from_numpy(np.stack([np.asarray(W[off[i]:off[i + 1]], np.float32).mean(0) for i in idx]))
Pw = torch.from_numpy(np.concatenate([np.asarray(W[off[i]:off[i + 1]], np.float32) for i in idx]))
yt = torch.tensor([cid[man[rows[i]]["class"]] for i in idx])
ytw = torch.cat([yt[k].repeat(int(off[i + 1] - off[i])) for k, i in enumerate(idx)])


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
    k, n = min(b, c), b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


ai = json.loads((ROOT / "models/trained/chirpkit-perch-aug/ensemble_info.json").read_text())["calibration"]
gi = json.loads((ROOT / "experiments/split/grouped_cv_results.json").read_text())["calibration"]
c7 = json.loads((ROOT / "experiments/split/calibration_results.json").read_text())["Perch 7.0"]["validation"]
models = {  # name: (dir, recording (T, backoff, top1), window (T, backoff, top1))
    "new (window-trained, arm B)": ("chirpkit-perch-aug",
                                    (ai["recording"]["temperature"], ai["recording"]["backoff"], ai["recording"]["top1"]),
                                    (ai["window"]["temperature"], ai["window"]["backoff"], ai["window"]["top1"])),
    "grouped (mean embeddings)": ("chirpkit-perch-grouped",
                                  (gi["temperature"], gi["backoff_threshold"], gi["top1_threshold"]), None),
    "Perch 7.0": ("chirpkit-perch-ensemble", (None, c7["backoff_threshold"], c7["top1_threshold"]), None),
}
res = {"set": "iNaturalist 2026 DEV (observer in training)", "sounds": len(idx), "windows": len(ytw),
       "species": len(set(yt.tolist())), "note": "no tuning; cut-offs from each model's own validation"}
preds = {}
for name, (d, (T, b, t), wc) in models.items():
    f = load_ens(ROOT / "models/trained" / d)
    raw, raww = f(P), f(Pw)
    p = temp(raw, T)
    Tw, wb, wt = wc or (T, b, t)
    pw = temp(raww, Tw)
    preds[name] = p.argmax(1)
    res[name] = {"recording_accuracy": float((p.argmax(1) == yt).float().mean()),
                 "recording_at_cutoffs": {"cutoffs": [b, t], "backoff": backoff(p, yt, b), "top1": top1(p, yt, t)},
                 "single_window_accuracy": float((pw.argmax(1) == ytw).float().mean()),
                 "window_at_cutoffs": {"cutoffs": [wb, wt], "backoff": backoff(pw, ytw, wb), "top1": top1(pw, ytw, wt)}}
    r = res[name]
    print(f"{name}: recording {r['recording_accuracy']:.1%}; at cut-offs exact {r['recording_at_cutoffs']['backoff']['exact']:.1%}, "
          f"wrong {r['recording_at_cutoffs']['backoff']['wrong']:.1%}; top-1 answers {r['recording_at_cutoffs']['top1']['answered']:.1%}, "
          f"wrong {r['recording_at_cutoffs']['top1']['wrong_among_answered']:.1%} | window {r['single_window_accuracy']:.1%}; "
          f"exact {r['window_at_cutoffs']['backoff']['exact']:.1%}, wrong {r['window_at_cutoffs']['backoff']['wrong']:.1%}; "
          f"top-1 answers {r['window_at_cutoffs']['top1']['answered']:.1%}, wrong {r['window_at_cutoffs']['top1']['wrong_among_answered']:.1%}")
new = preds["new (window-trained, arm B)"] == yt
for other in ("grouped (mean embeddings)", "Perch 7.0"):
    o = preds[other] == yt
    b, c = int((new & ~o).sum()), int((~new & o).sum())
    res[f"new vs {other}"] = {"new_right_other_wrong": b, "other_right_new_wrong": c, "exact_mcnemar_p": mcnemar(b, c)}
    print(f"new vs {other}: {b} vs {c}, p = {mcnemar(b, c):.3f}")
(ROOT / "experiments/split/inat2026_dev_check.json").write_text(json.dumps(res, indent=1))
