#!/usr/bin/env python3
"""
How overconfident are the scores on new audio?

Runs the model setup of experiments/perch/xc2026_score.py (everything before its metrics section,
so the models are exactly those of the fair test, BirdNET retrained with the same seeds), saves
every model's probabilities on validation and on the 2026 set to data/embeddings/xc2026/probs.pt
(git-ignored), then:

1. Cut-offs chosen on validation (the 7,128 validation recordings not also in training, all 252
   classes): the matched-error threshold for at most 5% wrong (compare_heads.score), and the top-1
   confidence that keeps species answers 95% right. Each is applied unchanged to the 2026 set,
   overall and by recordist group.
2. Calibration: mean top-1 confidence against accuracy, and expected calibration error (15 bins).
3. Cut-offs re-chosen on the 1,285 recordings whose recordist appears in training (never on the
   149 new-recordist recordings), then applied to the 149 as a test.
"""
import json
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
src = (ROOT / "experiments/perch/xc2026_score.py").read_text().split("# ---- metrics")[0]
exec(compile(src, "xc2026_score.py (setup)", "exec"))  # noqa: S102 - our own script

from compare_heads import backoff_nodes, outcome  # noqa: E402

KEEP = ["Perch 7.0", "BirdNET retrained (corrected labels)", "BirdNET 6.0, generous"]
cache = ROOT / "data/embeddings/xc2026/probs.pt"
fn = {"Perch 7.0": (lambda X: perch.probabilities(X), P_full, Xp_val),
      "BirdNET retrained (corrected labels)": (bn, B_full, Xb["val"]),
      "BirdNET 6.0, generous": (lambda X: v6(X, "generous"), B_full, Xb["val"])}
probs = {k: {"test": f(Xt).float(), "val": f(Xv).float()} for k, (f, Xt, Xv) in fn.items()}
torch.save({"probs": probs, "yt": yt, "yv": yv, "fair_v": fair_v, "ok": torch.from_numpy(ok)}, cache)

okm = torch.from_numpy(ok)
seen = np.array([r["recordist_in_training"] == "yes" for r in test])
seen_sp = np.array([r["recordist_has_this_species_in_training"] == "yes" for r in test])
G = {"all": np.ones(len(test), bool), "new recordist (149)": ~seen,
     "recordist in training, other species": seen & ~seen_sp, "same recordist and species": seen_sp,
     "recordist in training (1,285)": seen}
TAUS = np.round(np.arange(0.05, 1.0, 0.01), 2)


def backoff(p, y, tau):
    return outcome(backoff_nodes(p.numpy() @ ctx.member.T, ctx, tau), y.numpy(), ctx)


def pick_backoff(p, y, max_wrong=0.05):
    for t in TAUS:
        if backoff(p, y, t)["wrong"] <= max_wrong:
            return float(t)
    return 1.0


def top1(p, y, t):  # answer the species only when top-1 confidence >= t, else say nothing
    c, k = p.max(1)
    a = c >= t
    return {"answered": float(a.float().mean()),
            "wrong_among_answered": float((k[a] != y[a]).float().mean()) if a.any() else float("nan"),
            "wrong_of_all": float(((k != y) & a).float().mean())}


def pick_top1(p, y, max_wrong=0.05):  # lowest cut-off whose answers are at most 5% wrong
    for t in np.round(np.arange(0.0, 1.0, 0.01), 2):
        r = top1(p, y, t)
        if r["wrong_among_answered"] <= max_wrong:
            return float(t)
    return 1.0


def ece(p, y, bins=15):
    c, k = p.max(1)
    right = (k == y).float()
    e = 0.0
    for lo in np.linspace(0, 1, bins + 1)[:-1]:
        m = (c > lo) & (c <= lo + 1 / bins)
        if m.any():
            e += m.float().mean() * abs(right[m].mean() - c[m].mean())
    return {"mean_confidence": float(c.mean()), "accuracy": float(right.mean()), "ece": float(e)}


out = {}
for name in KEEP:
    pv, yvv = probs[name]["val"][fair_v], yv[fair_v]
    pt = probs[name]["test"]
    tb, tt = pick_backoff(pv, yvv), pick_top1(pv, yvv)
    r = {"validation": {"backoff_threshold": tb, "backoff": backoff(pv, yvv, tb),
                        "top1_threshold": tt, "top1": top1(pv, yvv, tt), "calibration": ece(pv, yvv)},
         "fair_test_at_validation_cutoffs": {}, "recalibrated_on_1285": {}}
    for g, m in G.items():
        mm = okm & torch.from_numpy(m)
        r["fair_test_at_validation_cutoffs"][g] = {"n": int(mm.sum()), "backoff": backoff(pt[mm], yt[mm], tb),
                                                   "top1": top1(pt[mm], yt[mm], tt), "calibration": ece(pt[mm], yt[mm])}
    cal = okm & torch.from_numpy(seen)
    new = okm & torch.from_numpy(~seen)
    tb2, tt2 = pick_backoff(pt[cal], yt[cal]), pick_top1(pt[cal], yt[cal])
    r["recalibrated_on_1285"] = {"backoff_threshold": tb2, "top1_threshold": tt2,
                                 "on_1285": {"backoff": backoff(pt[cal], yt[cal], tb2), "top1": top1(pt[cal], yt[cal], tt2)},
                                 "test_on_149": {"backoff": backoff(pt[new], yt[new], tb2), "top1": top1(pt[new], yt[new], tt2)}}
    out[name] = r
    a = r["fair_test_at_validation_cutoffs"]
    print(f"\n{name}: validation cut-offs backoff {tb}, top-1 {tt}; recalibrated on 1,285: backoff {tb2}, top-1 {tt2}")
    for g in G:
        b, t, c = a[g]["backoff"], a[g]["top1"], a[g]["calibration"]
        print(f"  {g:38} n={a[g]['n']:4}  backoff wrong {b['wrong']:.1%} exact {b['exact']:.1%} | "
              f"top-1 answered {t['answered']:.1%}, wrong among answered {t['wrong_among_answered']:.1%} | "
              f"conf {c['mean_confidence']:.1%} vs acc {c['accuracy']:.1%}, ECE {c['ece']:.3f}")
    v = r["validation"]
    print(f"  {'validation':38} n={int(fair_v.sum()):4}  backoff wrong {v['backoff']['wrong']:.1%} exact {v['backoff']['exact']:.1%} | "
          f"top-1 answered {v['top1']['answered']:.1%}, wrong {v['top1']['wrong_among_answered']:.1%} | "
          f"conf {v['calibration']['mean_confidence']:.1%} vs acc {v['calibration']['accuracy']:.1%}, ECE {v['calibration']['ece']:.3f}")
    t149 = r["recalibrated_on_1285"]["test_on_149"]
    print(f"  149 at cut-offs from the 1,285: backoff wrong {t149['backoff']['wrong']:.1%} exact {t149['backoff']['exact']:.1%}; "
          f"top-1 answered {t149['top1']['answered']:.1%}, wrong among answered {t149['top1']['wrong_among_answered']:.1%}")
(ROOT / "experiments/split/calibration_results.json").write_text(json.dumps(out, indent=1))
