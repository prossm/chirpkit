#!/usr/bin/env python3
"""
Train Perch heads on per-window embeddings with random short crops and augmented audio, on the
same grouped folds as grouped_cv.py (experiments/split/grouped_cv_folds.npy), and compare.

Recipe (7.0 network, DeepMLP 1536-512-256-128-252, AdamW lr 1e-3, weight decay 1e-4, batch 512,
label smoothing 0.1) with ONE change: no learning-rate halving. The LR stays at 1e-3; early stopping
on the held-out fold (patience 20, at most 200 epochs) picks the epoch, and the final model trains
for the median of those epochs at the same constant LR, so it matches its cross-validation.

Arms (each epoch draws a fresh example per recording), compared at the first 3 seeds per fold each,
as ensembles and as single-model averages, so ensemble size does not decide the winner:
  A  control: mean of all original windows (the 7.0 input), constant LR
  B  crops:   original windows, random crop
  C  crops + augmented: the crop comes from the augmented copy with probability 0.5
Winner: highest out-of-fold whole-recording accuracy (3-seed ensemble); within 0.5 points, the higher
single-window accuracy. The winner then gets seeds 4 to 7 per fold for calibration, and the final
7-seed model is trained from it.
  Crop: a contiguous run of windows; length 1 (a single 5-second window) with probability 1/3,
  2 to 6 windows with probability 1/3, otherwise up to 24 windows (2 minutes, the analysis cap);
  the input is the mean of the run.
Evaluation on each held-out fold, original audio only:
  recording: mean of all windows (as 7.0 is scored), and single window: every window scored alone.
Final model: the winning arm, 7 seeds, all recordings. Calibration on its 7-seed out-of-fold predictions: a
temperature, then cut-offs for at most 3% wrong (matched back-off and top-1), for whole recordings
and for single windows. Checked on the 1,285 2026 recordings whose recordist is in training, next
to the grouped model and Perch 7.0; the 149 new-recordist recordings are not scored.
Writes models/trained/chirpkit-perch-aug/ (git-ignored) and experiments/split/train_windows_results.json.
"""
import copy
import csv
import json
import sys
import time
from collections import defaultdict
from math import comb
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
OUT = ROOT / "models/trained/chirpkit-perch-aug"
K, EPOCHS, PATIENCE, BATCH, LR = 5, 200, 20, 512, 1e-3
MAX_WRONG = 0.03
QUICK = "--quick" in sys.argv  # smoke test: 1 seed, few epochs
t0 = time.time()
say = lambda m: print(f"[{(time.time() - t0) / 60:6.1f} min] {m}", flush=True)  # noqa: E731

classes = json.loads((LAB / "class_list.json").read_text())["classes"]
cid = {c: i for i, c in enumerate(classes)}
ctx = Context(classes, HERE / "taxonomy_252.csv", merge=False)
rows = list(csv.DictReader(open(ROOT / "data/manifests/label_corrections.csv")))
y = torch.tensor([cid.get(r["corrected_label"], -1) for r in rows])
fold = np.load(ROOT / "experiments/split/grouped_cv_folds.npy")
dup = {d["val_path"] for d in csv.DictReader(open(LAB / "overlap_val_rows.csv"))}
scored = np.array([r["path"] not in dup for r in rows]) & (y >= 0).numpy()
src = np.array([r["path"].split("/")[0] for r in rows])

# ---- windows, in label_corrections row order
man = [r["path"] for r in csv.DictReader(open(ROOT / "data/manifests/combined_manifest.csv"))]
pos = {p: i for i, p in enumerate(r["path"] for r in rows)}
shards = sorted(f for f in (ROOT / "data/embeddings/perch_windows/shards").glob("*.npz") if not f.name.startswith("._"))
n = len(rows)
o_list, a_list = [None] * n, [None] * n
for f in shards:
    z = np.load(f)  # read each array once: z[key] decompresses the whole array on every access
    oo, ao, zo, za, zr = z["orig_offsets"], z["aug_offsets"], z["orig"], z["aug"], z["rows"]
    for j, m in enumerate(zr):
        i = pos[man[int(m)]]
        o_list[i] = zo[oo[j]:oo[j + 1]]
        a_list[i] = za[ao[j]:ao[j + 1]]
have = np.array([o is not None and len(o) > 0 for o in o_list])
haveaug = np.array([a is not None and len(a) > 0 for a in a_list])
say(f"windows for {have.sum()} of {n} recordings; augmented for {haveaug.sum()}")
assert QUICK or have[(y >= 0).numpy()].all(), "extraction incomplete"


def pack(lst):
    lens = np.array([0 if x is None else len(x) for x in lst])
    off = np.concatenate([[0], np.cumsum(lens)])
    W = np.concatenate([x for x in lst if x is not None and len(x)]) if lens.sum() else np.zeros((0, 1536), np.float16)
    return torch.from_numpy(W.astype(np.float16)), off, lens


WO, OFF_O, LEN_O = pack(o_list)
WA, OFF_A, LEN_A = pack(a_list)
del o_list, a_list
MEAN_O = torch.stack([WO[OFF_O[i]:OFF_O[i + 1]].float().mean(0) if LEN_O[i] else torch.zeros(1536) for i in range(n)])
use = have & (y >= 0).numpy()


def crops(idx, rng, aug):
    """One crop per recording in idx, vectorized: returns [len(idx), 1536]."""
    idx = np.asarray(idx)
    use_a = (rng.random(len(idx)) < 0.5) & haveaug[idx] if aug else np.zeros(len(idx), bool)
    L = np.where(use_a, LEN_A[idx], LEN_O[idx])
    s0 = np.where(use_a, OFF_A[idx], OFF_O[idx])
    u = rng.random(len(idx))
    mid = np.floor(rng.random(len(idx)) * (np.minimum(L, 6) - 1)).astype(int) + 2  # 2..min(L, 6)
    ln = np.where((u < 1 / 3) | (L == 1), 1, np.where(u < 2 / 3, mid, np.minimum(L, 24)))
    ln = np.minimum(ln, L)
    st = np.floor(rng.random(len(idx)) * (L - ln + 1)).astype(int)
    ar = np.arange(24)
    pos_ = s0[:, None] + st[:, None] + ar[None, :]
    mask = ar[None, :] < ln[:, None]
    pos_ = np.where(mask, pos_, s0[:, None])  # padding points at a valid window, masked out below
    out = torch.empty(len(idx), 1536)
    mk = torch.from_numpy(mask).float()
    for src_w, sel in ((WA, use_a), (WO, ~use_a)):
        if sel.any():
            g = src_w[torch.from_numpy(pos_[sel])].float()  # [b, 24, 1536]
            m = mk[torch.from_numpy(sel)]
            out[torch.from_numpy(sel)] = (g * m[..., None]).sum(1) / m.sum(1, keepdim=True)
    return out


def new_net():
    return Net(DeepMLPClassifier(n_classes=len(classes), embedding_dim=1536), nn.Linear(128, len(classes)))


def window_probs(net, idx, bs=8192):
    """Score every original window of the recordings in idx alone. Returns probs and labels."""
    sel = np.concatenate([np.arange(OFF_O[i], OFF_O[i + 1]) for i in idx])
    lab = torch.cat([y[i].repeat(int(LEN_O[i])) for i in idx])
    W = WO[sel]
    p = torch.cat([leaf_probs(net, W[j:j + bs].float()) for j in range(0, len(W), bs)])
    return p, lab


def train(arm, seed, tr, ho=None, epochs=EPOCHS):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = new_net()
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=1e-4)
    Xho = MEAN_O[ho] if ho is not None else None
    best, state, best_ep, bad = -1.0, None, 0, 0
    for ep in range(1, epochs + 1):
        net.train()
        perm = rng.permutation(tr)
        Y = y[perm]
        for j in range(0, len(perm), BATCH):
            b_ = perm[j:j + BATCH]
            Xb = MEAN_O[b_] if arm == "A" else crops(b_, rng, arm == "C")
            loss = net.loss(Xb, Y[j:j + BATCH])
            opt.zero_grad()
            loss.backward()
            opt.step()
        if ho is None:
            continue
        acc = (leaf_probs(net, Xho).argmax(1) == y[ho]).float().mean().item()
        if acc > best:
            best, state, best_ep, bad = acc, copy.deepcopy(net.state_dict()), ep, 0
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    if state is not None:
        net.load_state_dict(state)
    return net, {"best_epoch": best_ep, "best_acc": best, "stopped": ep}


def ens(ps):
    return torch.stack([p.clamp_min(1e-12).log() for p in ps]).mean(0).softmax(1)


ARMS = ["A", "B", "C"]
NCMP, NFINAL = 3, 7  # arms are compared at 3 seeds each; the winner is topped up to 7
if QUICK:
    NCMP, NFINAL, EPOCHS = 1, 2, 3
res = {"recipe": "7.0 network, constant LR 1e-3 (no halving), early stopping on the held-out fold",
       "comparison": f"every arm at the first {NCMP} seeds per fold; ensemble and single-model averages",
       "winner_rule": "highest out-of-fold whole-recording accuracy of the 3-seed ensemble; if two arms are "
                      "within 0.5 points, the one with the higher single-window accuracy", "arms": {}}
nets = defaultdict(dict)  # nets[arm][(fold, seed)]
runs = defaultdict(list)
folds = {}
for f in range(K):
    tr = np.where(use & (fold != f) & (fold >= -1))[0]
    ho = np.where(use & (fold == f))[0]
    if len(ho) == 0:
        continue
    folds[f] = (tr, ho)
    for arm in ARMS:
        for s in SEEDS[:NCMP]:
            net, info = train(arm, s, tr, ho, epochs=EPOCHS)
            nets[arm][(f, s)] = net
            runs[arm].append({"fold": f, "seed": s, **info})
            say(f"fold {f} arm {arm} seed {s}: best epoch {info['best_epoch']}, held-out {info['best_acc']:.1%}")

m = torch.from_numpy((fold >= 0) & scored & use)


def evaluate(arm, seeds):
    """Out-of-fold scores for an arm: the ensemble of `seeds`, and each seed's model alone."""
    oof = torch.zeros(n, len(classes))
    single = {s: torch.zeros(n, dtype=torch.long) for s in seeds}
    win_ens, win_single, win_y = [], {s: [] for s in seeds}, []
    for f, (tr, ho) in folds.items():
        ps = [leaf_probs(nets[arm][(f, s)], MEAN_O[ho]) for s in seeds]
        oof[ho] = ens(ps)
        for s, p in zip(seeds, ps):
            single[s][ho] = p.argmax(1)
        pw = [window_probs(nets[arm][(f, s)], ho) for s in seeds]
        win_ens.append(ens([p for p, _ in pw]))
        for s, (p, _) in zip(seeds, pw):
            win_single[s].append(p.argmax(1))
        win_y.append(pw[0][1])
    yo, pred = y[m], oof[m].argmax(1)
    pw, yw = torch.cat(win_ens), torch.cat(win_y)
    per = defaultdict(list)
    for a_, b_ in zip(pred.tolist(), yo.tolist()):
        per[b_].append(a_ == b_)
    rec_single = [float((single[s][m] == yo).float().mean()) for s in seeds]
    win_single_acc = [float((torch.cat(win_single[s]) == yw).float().mean()) for s in seeds]
    return {"seeds_per_fold": len(seeds), "recordings": int(m.sum()), "species": len(per), "windows": len(yw),
            "recording_accuracy": float((pred == yo).float().mean()),
            "recording_single_model_average": float(np.mean(rec_single)), "recording_single_models": rec_single,
            "single_window_accuracy": float((pw.argmax(1) == yw).float().mean()),
            "single_window_single_model_average": float(np.mean(win_single_acc)), "single_window_single_models": win_single_acc,
            "per_species_average": float(np.mean([np.mean(v) for v in per.values()])),
            "by_source": {s_: float((oof[m & torch.from_numpy(src == s_)].argmax(1) == y[m & torch.from_numpy(src == s_)]).float().mean())
                          for s_ in ("xenocanto", "insectset459")}}, oof, pw, yw


for arm in ARMS:
    r, _, _, _ = evaluate(arm, SEEDS[:NCMP])
    r["median_best_epoch"] = float(np.median([x["best_epoch"] for x in runs[arm]]))
    res["arms"][arm] = r
    say(f"arm {arm} ({NCMP} seeds): recording {r['recording_accuracy']:.1%} (single models {r['recording_single_model_average']:.1%}), "
        f"single window {r['single_window_accuracy']:.1%} (single models {r['single_window_single_model_average']:.1%}), "
        f"xeno-canto {r['by_source']['xenocanto']:.1%}, per-species {r['per_species_average']:.1%}")

ranked = sorted(ARMS, key=lambda a_: -res["arms"][a_]["recording_accuracy"])
WIN = ranked[0]
if res["arms"][ranked[0]]["recording_accuracy"] - res["arms"][ranked[1]]["recording_accuracy"] < 0.005:
    WIN = max(ranked[:2], key=lambda a_: res["arms"][a_]["single_window_accuracy"])
res["winner"] = WIN
say(f"winner: arm {WIN}; topping up to {NFINAL} seeds per fold for calibration")
for f, (tr, ho) in folds.items():
    for s in SEEDS[NCMP:NFINAL]:
        net, info = train(WIN, s, tr, ho, epochs=EPOCHS)
        nets[WIN][(f, s)] = net
        runs[WIN].append({"fold": f, "seed": s, **info})
        say(f"fold {f} arm {WIN} seed {s}: best epoch {info['best_epoch']}, held-out {info['best_acc']:.1%}")
rw, oof_w, pw_w, yw_w = evaluate(WIN, SEEDS[:NFINAL])
res["winner_at_7_seeds"] = rw
say(f"arm {WIN} at {NFINAL} seeds: recording {rw['recording_accuracy']:.1%}, single window {rw['single_window_accuracy']:.1%}")

# ---- final model: the winning arm on everything, constant LR, fixed epochs
E = int(np.median([r["best_epoch"] for r in runs[WIN]]))
allm = np.where(use & (fold >= -1))[0]
OUT.mkdir(parents=True, exist_ok=True)
finals = []
for k, s in enumerate(SEEDS[:NFINAL]):
    net, _ = train(WIN, s, allm, epochs=E)
    finals.append(net)
    state = {**{nm: v for nm, v in net.trunk.state_dict().items() if not nm.startswith("output.")},
             **{f"output.{nm}": v for nm, v in net.head.state_dict().items()}}
    torch.save({"model_state_dict": state, "seed": s, "epochs": E, "lr": "constant 1e-3", "arm": WIN},
               OUT / f"ensemble_model_{k + 1}.pth")
(OUT / "classes.json").write_text(
    (ROOT / "models/trained/chirpkit-perch-ensemble/classes.json").read_text())
say(f"final arm {WIN}: {len(finals)} seeds, {E} epochs at constant LR")


# ---- calibration on the winning arm's 7-seed out-of-fold predictions, cut-offs for at most 3% wrong
def temp(p, t):
    return (p.clamp_min(1e-12).log() / t).softmax(1)


def fit_temp(p, yy):
    ts = np.round(np.arange(0.5, 3.01, 0.05), 2)
    nll = [float(-temp(p, t)[torch.arange(len(yy)), yy].clamp_min(1e-12).log().mean()) for t in ts]
    return float(ts[int(np.argmin(nll))])


def backoff(p, yy, tau):
    return outcome(backoff_nodes(p.numpy() @ ctx.member.T, ctx, tau), yy.numpy(), ctx)


def pick_backoff(p, yy):
    for t in np.round(np.arange(0.05, 1.0, 0.01), 2):
        if backoff(p, yy, t)["wrong"] <= MAX_WRONG:
            return float(t)
    return 1.0


def top1(p, yy, t):
    c, k = p.max(1)
    a = c >= t
    return {"answered": float(a.float().mean()),
            "wrong_among_answered": float((k[a] != yy[a]).float().mean()) if a.any() else float("nan")}


def pick_top1(p, yy):
    for t in np.round(np.arange(0.0, 1.0, 0.01), 2):
        if top1(p, yy, t)["wrong_among_answered"] <= MAX_WRONG:
            return float(t)
    return 1.0


def ece(p, yy, bins=15):
    c, k = p.max(1)
    right = (k == yy).float()
    e = 0.0
    for lo in np.linspace(0, 1, bins + 1)[:-1]:
        mm = (c > lo) & (c <= lo + 1 / bins)
        if mm.any():
            e += float(mm.float().mean()) * abs(float(right[mm].mean()) - float(c[mm].mean()))
    return {"mean_confidence": float(c.mean()), "accuracy": float(right.mean()), "ece": e}


po, yo = oof_w[m], y[m]
pw, yw = pw_w, yw_w
T, Tw = fit_temp(po, yo), fit_temp(pw, yw)
cut = {"recording": {"temperature": T, "backoff": pick_backoff(temp(po, T), yo), "top1": pick_top1(temp(po, T), yo)},
       "window": {"temperature": Tw, "backoff": pick_backoff(temp(pw, Tw), yw), "top1": pick_top1(temp(pw, Tw), yw)}}
res["calibration"] = {"max_wrong": MAX_WRONG, "cutoffs": cut,
                      "oof_recording": {"backoff": backoff(temp(po, T), yo, cut["recording"]["backoff"]),
                                        "top1": top1(temp(po, T), yo, cut["recording"]["top1"]), "calibration": ece(temp(po, T), yo)},
                      "oof_window": {"backoff": backoff(temp(pw, Tw), yw, cut["window"]["backoff"]),
                                     "top1": top1(temp(pw, Tw), yw, cut["window"]["top1"]), "calibration": ece(temp(pw, Tw), yw)}}
say(f"calibration: recording T {T}, cut-offs {cut['recording']}; window T {Tw}, cut-offs {cut['window']}")

# ---- check on the 1,285 (the 149 are held back)
E26 = ROOT / "data/embeddings/xc2026"
test = list(csv.DictReader(open(ROOT / "data/manifests/xc2026_manifest.csv")))
off = np.load(E26 / "perch_offsets.npy")
W26 = np.load(E26 / "perch_windows.npy", mmap_mode="r")
idx = [i for i, r in enumerate(test) if r["recordist_in_training"] == "yes" and off[i + 1] > off[i]]
P = torch.from_numpy(np.stack([np.asarray(W26[off[i]:off[i + 1]], np.float32).mean(0) for i in idx]))
Pw = torch.from_numpy(np.concatenate([np.asarray(W26[off[i]:off[i + 1]], np.float32) for i in idx]))
yt = torch.tensor([cid[test[i]["class"]] for i in idx])
ytw = torch.cat([yt[k].repeat(int(off[i + 1] - off[i])) for k, i in enumerate(idx)])


def load_ens(d):
    e = PerchEnsembleClassifier(d)
    e.load_models()
    return lambda X: torch.cat([e.probabilities(X[j:j + 8192].numpy()).float() for j in range(0, len(X), 8192)])


gi = json.loads((ROOT / "experiments/split/grouped_cv_results.json").read_text())
c7 = json.loads((ROOT / "experiments/split/calibration_results.json").read_text())["Perch 7.0"]["validation"]
models = {
    "new (winning arm)": (lambda X: temp(ens([leaf_probs(nt, X) for nt in finals]), T),
                                lambda X: temp(ens([leaf_probs(nt, X) for nt in finals]), Tw),
                                (cut["recording"]["backoff"], cut["recording"]["top1"]), (cut["window"]["backoff"], cut["window"]["top1"])),
    "grouped (mean embeddings)": (lambda X, f=load_ens(ROOT / "models/trained/chirpkit-perch-grouped"): temp(f(X), gi["calibration"]["temperature"]),
                                  None, (gi["calibration"]["backoff_threshold"], gi["calibration"]["top1_threshold"]), None),
    "Perch 7.0": (load_ens(ROOT / "models/trained/chirpkit-perch-ensemble"), None,
                  (c7["backoff_threshold"], c7["top1_threshold"]), None),
}
check = {"recordings": len(idx), "windows": len(ytw), "note": "2026, recordist in training; the 149 are held back"}
preds = {}
for name, (frec, fwin, (b, t), wc) in models.items():
    p = frec(P)
    preds[name] = p.argmax(1)
    pwin = (fwin or frec)(Pw)
    wb, wt = wc or (b, t)
    check[name] = {"recording_accuracy": float((p.argmax(1) == yt).float().mean()),
                   "recording_at_cutoffs": {"cutoffs": [b, t], "backoff": backoff(p, yt, b), "top1": top1(p, yt, t),
                                            "calibration": ece(p, yt)},
                   "single_window_accuracy": float((pwin.argmax(1) == ytw).float().mean()),
                   "window_at_cutoffs": {"cutoffs": [wb, wt], "backoff": backoff(pwin, ytw, wb), "top1": top1(pwin, ytw, wt)}}
    c = check[name]
    say(f"{name}: recording {c['recording_accuracy']:.1%}, wrong at cut-offs {c['recording_at_cutoffs']['backoff']['wrong']:.1%} "
        f"(top-1 {c['recording_at_cutoffs']['top1']['wrong_among_answered']:.1%}); single window {c['single_window_accuracy']:.1%}, "
        f"wrong at cut-offs {c['window_at_cutoffs']['backoff']['wrong']:.1%} (top-1 {c['window_at_cutoffs']['top1']['wrong_among_answered']:.1%})")


def mcnemar(b, c):
    k, nn_ = min(b, c), b + c
    return 1.0 if nn_ == 0 else min(1.0, 2 * sum(comb(nn_, i) for i in range(k + 1)) / 2 ** nn_)


new = preds["new (winning arm)"] == yt
for other in ("grouped (mean embeddings)", "Perch 7.0"):
    o = preds[other] == yt
    b, c = int((new & ~o).sum()), int((~new & o).sum())
    check[f"new vs {other}"] = {"new_right_other_wrong": b, "other_right_new_wrong": c, "exact_mcnemar_p": mcnemar(b, c)}
res["check_on_1285"] = check
res["final"] = {"arm": WIN, "seeds": SEEDS[:NFINAL], "epochs": E, "lr": "constant 1e-3"}
(OUT / "ensemble_info.json").write_text(json.dumps({
    "model_version": f"7.2-arm{WIN} (experiment, not shipped)", "backbone": "perch-v2", "embedding_dim": 1536,
    "n_classes": len(classes), "num_models": len(finals), "hidden_dims": [512, 256, 128], "dropout": 0.4,
    "combine": "mean of log-softmax over models (geometric mean of probabilities)",
    "note": "the saved models give raw probabilities; apply the calibration temperature before the cut-offs",
    **res["final"], "calibration": cut}, indent=1))
res["minutes"] = (time.time() - t0) / 60
(ROOT / "experiments/split" / ("train_windows_quick.json" if QUICK else "train_windows_results.json")).write_text(json.dumps(res, indent=1))
say("done")
