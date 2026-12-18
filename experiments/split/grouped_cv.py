#!/usr/bin/env python3
"""
Steps 1 to 3 of the grouped retrain plan, on the stored mean Perch embeddings (7.0 recipe, no
augmentation).

1. Grouped 5-fold cross-validation. Recordist groups from experiments/split/grouped_split.csv are
   dealt into 5 folds, largest first, each to the fold that keeps every species nearest 20% per
   fold, never putting all of a species' groups in one fold. Groups holding a species that only
   one group recorded are never held out (fold -1). For each fold: 7 seeds of the 7.0 recipe
   (DeepMLP 1536-512-256-128-252, AdamW 1e-3, weight decay 1e-4, batch 512, label smoothing 0.1,
   LR halved after 10 epochs without gain, early stopping after 20) with early stopping on the
   held-out fold. Out-of-fold predictions (ensemble = mean log-softmax) give an honest number per
   species. Each run's best epoch and LR halvings are recorded.
2. Final ensemble: 7 seeds on all recordings for the median best epoch, with LR halved at the
   median epochs where the CV runs halved it. No validation set is used.
3. Calibration on the out-of-fold predictions: a temperature (by negative log-likelihood), then the
   matched cut-off (at most 5% wrong, compare_heads backoff) and the top-1 cut-off that keeps
   answers 95% right. Checked on the 1,285 2026 recordings whose recordist is in training (the
   149 new-recordist recordings are not scored here), next to Perch 7.0 on the same recordings.
Writes models/trained/chirpkit-perch-grouped/ (git-ignored) and experiments/split/grouped_cv_results.json.
"""
import copy
import csv
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
LAB, HERE = ROOT / "experiments/labels", ROOT / "experiments/perch"
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experiments/hyperbolic"), str(LAB)]
from compare_heads import Context, DeepMLPClassifier, Net, backoff_nodes, leaf_probs, outcome  # noqa: E402
from retrain_baselines import SEEDS  # noqa: E402
from chirpkit.perch.ensemble import PerchEnsembleClassifier  # noqa: E402

torch.set_num_threads(8)
OUT = ROOT / "models/trained/chirpkit-perch-grouped"
K, EPOCHS, PATIENCE, BATCH, LR = 5, 200, 20, 512, 1e-3
t_start = time.time()
say = lambda m: print(f"[{(time.time() - t_start) / 60:5.1f} min] {m}", flush=True)  # noqa: E731

classes = json.loads((LAB / "class_list.json").read_text())["classes"]
cid = {c: i for i, c in enumerate(classes)}
ctx = Context(classes, HERE / "taxonomy_252.csv", merge=False)
rows = list(csv.DictReader(open(ROOT / "data/manifests/label_corrections.csv")))
grp = {r["path"]: int(r["group"]) for r in csv.DictReader(open(ROOT / "experiments/split/grouped_split.csv"))}
Xs = {s: np.load(ROOT / f"data/embeddings/combined_perch/X_{s}_embeddings.npy") for s in ("train", "val")}
X = torch.from_numpy(np.stack([Xs[r["split"]][int(r["row"])] for r in rows]))
y = torch.tensor([cid.get(r["corrected_label"], -1) for r in rows])
use = (y >= 0).numpy()
dup = {d["val_path"] for d in csv.DictReader(open(LAB / "overlap_val_rows.csv"))}
scored = np.array([r["path"] not in dup for r in rows]) & use  # count each duplicated recording once

# ---- folds
members = defaultdict(list)
for i, r in enumerate(rows):
    if use[i]:
        members[grp[r["path"]]].append(i)
gs = {g: Counter(int(y[i]) for i in ix) for g, ix in members.items()}
ngroups = Counter(s for c in gs.values() for s in c)
tot = Counter(int(v) for v in y[use])
fold_of = {}
cnt = [Counter() for _ in range(K)]
ngf = [Counter() for _ in range(K)]
for g in sorted(gs, key=lambda g: (-len(members[g]), g)):
    c = gs[g]
    if any(ngroups[s] == 1 for s in c):
        fold_of[g] = -1
        continue
    best, bf = None, None
    for f in range(K):
        if any(ngf[f][s] + 1 == ngroups[s] for s in c):  # would hold out every group of a species
            continue
        d = sum(((cnt[f][s] + k - tot[s] / K) ** 2 - (cnt[f][s] - tot[s] / K) ** 2) / tot[s] for s, k in c.items())
        if best is None or d < best:
            best, bf = d, f
    fold_of[g] = -1 if bf is None else bf
    if bf is not None:
        for s, k in c.items():
            cnt[bf][s] += k
            ngf[bf][s] += 1
fold = np.array([fold_of.get(grp[r["path"]], -1) if use[i] else -2 for i, r in enumerate(rows)])
held_species = {int(y[i]) for i in np.where(fold >= 0)[0]}
say(f"folds: {[int((fold == f).sum()) for f in range(K)]} held out; {int((fold == -1).sum())} never held out; "
    f"{len(held_species)} species held out somewhere")


def new_net():
    return Net(DeepMLPClassifier(n_classes=len(classes), embedding_dim=1536), nn.Linear(128, len(classes)))


def train(seed, Xtr, ytr, Xv=None, yv=None, epochs=EPOCHS, milestones=None):
    """The 7.0 recipe. With a held-out set: plateau LR and early stopping on it. Without: a fixed
    number of epochs with LR halved at the given milestones."""
    torch.manual_seed(seed)
    net = new_net()
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=1e-4)
    sched = (torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=10) if Xv is not None
             else torch.optim.lr_scheduler.MultiStepLR(opt, milestones=milestones or [], gamma=0.5))
    g = torch.Generator().manual_seed(seed)
    best, best_state, best_ep, bad, halvings = -1.0, None, 0, 0, []
    for ep in range(1, epochs + 1):
        net.train()
        perm = torch.randperm(len(Xtr), generator=g)
        for i in range(0, len(Xtr), BATCH):
            idx = perm[i:i + BATCH]
            loss = net.loss(Xtr[idx], ytr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        lr0 = opt.param_groups[0]["lr"]
        if Xv is None:
            sched.step()
            continue
        acc = (leaf_probs(net, Xv).argmax(1) == yv).float().mean().item()
        sched.step(acc)
        if opt.param_groups[0]["lr"] < lr0:
            halvings.append(ep)
        if acc > best:
            best, best_state, best_ep, bad = acc, copy.deepcopy(net.state_dict()), ep, 0
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    if best_state is not None:
        net.load_state_dict(best_state)
    return net, {"best_epoch": best_ep, "best_acc": best, "stopped": ep, "halvings": halvings}


def ens(ps):
    return torch.stack([p.clamp_min(1e-12).log() for p in ps]).mean(0).softmax(1)


# ---- step 1: grouped CV
oof = torch.zeros(len(rows), len(classes))
runs = []
for f in range(K):
    tr = torch.from_numpy((fold != f) & (fold >= -1))
    ho = torch.from_numpy(fold == f)
    ps = []
    for s in SEEDS:
        net, info = train(s, X[tr], y[tr], X[ho], y[ho])
        ps.append(leaf_probs(net, X[ho]))
        runs.append({"fold": f, "seed": s, **info})
        say(f"fold {f} seed {s}: best epoch {info['best_epoch']}, held-out {info['best_acc']:.1%}, halvings {info['halvings']}")
    oof[ho] = ens(ps)
m = torch.from_numpy((fold >= 0) & scored)
yo, po = y[m], oof[m]
pred = po.argmax(1)
per = defaultdict(list)
for a, b in zip(pred.tolist(), yo.tolist()):
    per[b].append(a == b)
src = np.array([r["path"].split("/")[0] for r in rows])
cv = {"recordings": int(m.sum()), "species": len(per), "species_accuracy": float((pred == yo).float().mean()),
      "top5": float((po.topk(5).indices == yo[:, None]).any(1).float().mean()),
      "per_species_average": float(np.mean([np.mean(v) for v in per.values()])),
      "by_source": {s: float((oof[torch.from_numpy((fold >= 0) & scored & (src == s))].argmax(1) ==
                              y[torch.from_numpy((fold >= 0) & scored & (src == s))]).float().mean())
                    for s in ("xenocanto", "insectset459")},
      "by_fold": [float((oof[torch.from_numpy((fold == f) & scored)].argmax(1) ==
                         y[torch.from_numpy((fold == f) & scored)]).float().mean()) for f in range(K)]}
say(f"grouped CV, out of fold: {cv['species_accuracy']:.1%} species on {cv['recordings']} recordings, "
    f"{cv['species']} species; per-species average {cv['per_species_average']:.1%}")

# ---- step 2: final ensemble on everything
E = int(np.median([r["best_epoch"] for r in runs]))
H = sorted(h for r in runs for h in r["halvings"] if h <= E)
nh = int(np.median([len([h for h in r["halvings"] if h <= r["best_epoch"]]) for r in runs]))
miles = [int(np.median([r["halvings"][j] for r in runs if len(r["halvings"]) > j])) for j in range(nh)]
say(f"final: {E} epochs, LR halved at {miles}")
OUT.mkdir(parents=True, exist_ok=True)
allm = torch.from_numpy(fold >= -1)
finals = []
for k, s in enumerate(SEEDS):
    net, _ = train(s, X[allm], y[allm], epochs=E, milestones=miles)
    finals.append(net)
    state = {**{n: v for n, v in net.trunk.state_dict().items() if not n.startswith("output.")},
             **{f"output.{n}": v for n, v in net.head.state_dict().items()}}
    torch.save({"model_state_dict": state, "seed": s, "epochs": E, "milestones": miles}, OUT / f"ensemble_model_{k + 1}.pth")
    say(f"final seed {s} saved")
for f in ("classes.json",):
    (OUT / f).write_text((ROOT / "models/trained/chirpkit-perch-ensemble" / f).read_text())


# ---- step 3: calibration on out-of-fold predictions
def temp(p, t):
    return (p.clamp_min(1e-12).log() / t).softmax(1)


ts = np.round(np.arange(0.5, 3.01, 0.05), 2)
nll = [float(-temp(po, t)[torch.arange(len(yo)), yo].clamp_min(1e-12).log().mean()) for t in ts]
T = float(ts[int(np.argmin(nll))])
pc = temp(po, T)


def backoff(p, yy, tau):
    return outcome(backoff_nodes(p.numpy() @ ctx.member.T, ctx, tau), yy.numpy(), ctx)


def pick_backoff(p, yy):
    for t in np.round(np.arange(0.05, 1.0, 0.01), 2):
        if backoff(p, yy, t)["wrong"] <= 0.05:
            return float(t)
    return 1.0


def top1(p, yy, t):
    c, k = p.max(1)
    a = c >= t
    return {"answered": float(a.float().mean()),
            "wrong_among_answered": float((k[a] != yy[a]).float().mean()) if a.any() else float("nan")}


def pick_top1(p, yy):
    for t in np.round(np.arange(0.0, 1.0, 0.01), 2):
        if top1(p, yy, t)["wrong_among_answered"] <= 0.05:
            return float(t)
    return 1.0


def ece(p, yy, bins=15):
    c, k = p.max(1)
    right = (k == yy).float()
    e = sum(float(((c > lo) & (c <= lo + 1 / bins)).float().mean()) *
            abs(float(right[(c > lo) & (c <= lo + 1 / bins)].mean()) - float(c[(c > lo) & (c <= lo + 1 / bins)].mean()))
            for lo in np.linspace(0, 1, bins + 1)[:-1] if ((c > lo) & (c <= lo + 1 / bins)).any())
    return {"mean_confidence": float(c.mean()), "accuracy": float(right.mean()), "ece": float(e)}


tb, tt = pick_backoff(pc, yo), pick_top1(pc, yo)
cal = {"temperature": T, "backoff_threshold": tb, "top1_threshold": tt,
       "oof": {"backoff": backoff(pc, yo, tb), "top1": top1(pc, yo, tt), "calibration": ece(pc, yo),
               "calibration_before_temperature": ece(po, yo)}}
say(f"temperature {T}; cut-offs: matched {tb}, top-1 {tt}")

# ---- check on the 1,285 (recordist in training); the 149 are not scored here
E26 = ROOT / "data/embeddings/xc2026"
test = list(csv.DictReader(open(ROOT / "data/manifests/xc2026_manifest.csv")))
off, W = np.load(E26 / "perch_offsets.npy"), np.load(E26 / "perch_windows.npy", mmap_mode="r")
seen = np.array([r["recordist_in_training"] == "yes" for r in test])
idx = np.where(seen & (off[1:] > off[:-1]))[0]
P = torch.from_numpy(np.stack([np.asarray(W[off[i]:off[i + 1]], np.float32).mean(0) for i in idx]))
yt = torch.tensor([cid[test[i]["class"]] for i in idx])
p_new = temp(ens([leaf_probs(n, P) for n in finals]), T)
old = PerchEnsembleClassifier(ROOT / "models/trained/chirpkit-perch-ensemble")
old.load_models()
p_old = old.probabilities(P).float()
c7 = json.loads((ROOT / "experiments/split/calibration_results.json").read_text())["Perch 7.0"]["validation"]
check = {"recordings": len(idx), "note": "2026 recordings whose recordist is in training; the 149 are held back"}
for name, p, b, t in (("grouped final, OOF cut-offs", p_new, tb, tt),
                      ("Perch 7.0, its validation cut-offs", p_old, c7["backoff_threshold"], c7["top1_threshold"])):
    check[name] = {"species_accuracy": float((p.argmax(1) == yt).float().mean()),
                   "backoff": backoff(p, yt, b), "top1": top1(p, yt, t), "calibration": ece(p, yt),
                   "thresholds": [b, t]}
    say(f"{name}: species {check[name]['species_accuracy']:.1%}; matched cut-off {b}: wrong "
        f"{check[name]['backoff']['wrong']:.1%}, exact {check[name]['backoff']['exact']:.1%}; "
        f"top-1 {t}: wrong among answered {check[name]['top1']['wrong_among_answered']:.1%}")
a, b = p_new.argmax(1) == yt, p_old.argmax(1) == yt
check["head_to_head"] = {"new_right_old_wrong": int((a & ~b).sum()), "old_right_new_wrong": int((~a & b).sum())}

info = {"model_version": "7.1-grouped (experiment, not shipped)", "backbone": "perch-v2", "embedding_dim": 1536,
        "n_classes": len(classes), "num_models": len(SEEDS), "hidden_dims": [512, 256, 128], "dropout": 0.4,
        "combine": "mean of log-softmax over models (geometric mean of probabilities)",
        "recipe": "7.0 (DeepMLP 1536-512-256-128-252), mean Perch embeddings, no augmentation",
        "final_epochs": E, "final_lr_halvings": miles, "temperature": T, "seeds": SEEDS,
        "thresholds": {"backoff_5pct_wrong": tb, "top1_95pct_right": tt}}
(OUT / "ensemble_info.json").write_text(json.dumps(info, indent=1))
res = {"folds": {"held_out_per_fold": [int((fold == f).sum()) for f in range(K)],
                 "never_held_out": int((fold == -1).sum()), "species_held_out": len(held_species)},
       "cv_out_of_fold": cv, "runs": runs, "final": info, "calibration": cal, "check_on_1285": check,
       "minutes": (time.time() - t_start) / 60}
(ROOT / "experiments/split/grouped_cv_results.json").write_text(json.dumps(res, indent=1))
np.save(ROOT / "experiments/split/grouped_cv_folds.npy", fold)
say("done")
