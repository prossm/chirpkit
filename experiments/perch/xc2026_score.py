#!/usr/bin/env python3
"""
Score the 2026 fair test (xeno-canto uploads Perch 2.0 cannot have heard) and, next to every
number, the validation set restricted to the same species (validation recordings not also in
training). Models, all on the 252 corrected classes:
  Perch 7.0            the released ensemble (models/trained/chirpkit-perch-ensemble)
  Perch alone          Perch's own logits, best of the classes it has (no training)
  BirdNET retrained    the model-6.0 recipe on corrected labels (7 seeds, retrained here)
  BirdNET 6.0          the released model 6.0, its labels read literally and generously
Metrics: species and top-5 accuracy, per-species average, genus accuracy, exact species at a
matched error rate (wrong answers at most 5%, compare_heads.score), and splits by quality grade
and by whether the recordist appears in the training data.
"""
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
HERE, LAB = ROOT / "experiments/perch", ROOT / "experiments/labels"
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experiments/hyperbolic"), str(LAB)]
from build_taxonomy import Gbif, accept_match  # noqa: E402
from compare_heads import Context, DeepMLPClassifier, Net, fit, leaf_probs, score  # noqa: E402
from retrain_baselines import SEEDS  # noqa: E402
from chirpkit.perch.ensemble import PerchEnsembleClassifier  # noqa: E402

E = ROOT / "data/embeddings/xc2026"
classes = json.loads((LAB / "class_list.json").read_text())["classes"]
cid = {c: i for i, c in enumerate(classes)}
ctx = Context(classes, HERE / "taxonomy_252.csv", merge=False)
genus = np.array([c.split()[0] for c in classes])
ens_mean = lambda ps: torch.stack([p.clamp_min(1e-12).log() for p in ps]).mean(0).softmax(1)  # noqa: E731

# ---- fair-test rows and embeddings
test = list(csv.DictReader(open(ROOT / "data/raw/xc2026/manifest.csv")))
failed = json.loads((E / "failed.json").read_text())
off = np.load(E / "perch_offsets.npy")
W = np.load(E / "perch_windows.npy")
WL = np.load(E / "perch_window_logits.npy").astype(np.float32)
ok = np.array([r["xc_id"] not in failed and off[i + 1] > off[i] for i, r in enumerate(test)])
yt = torch.tensor([cid[r["class"]] for r in test])


def win_mean(A, i, n=None):
    a = A[off[i]:off[i + 1]]
    return a[:n].mean(0) if n else a.mean(0)


P_full = np.stack([win_mean(W, i) if ok[i] else np.zeros(1536, np.float32) for i in range(len(test))])
P_2min = np.stack([win_mean(W, i, 24) if ok[i] else np.zeros(1536, np.float32) for i in range(len(test))])
L_full = np.stack([win_mean(WL, i) if ok[i] else np.full(len(classes), np.nan, np.float32) for i in range(len(test))])
L_2min = np.stack([win_mean(WL, i, 24) if ok[i] else np.full(len(classes), np.nan, np.float32) for i in range(len(test))])
B_full, B_2min = np.load(E / "birdnet_full.npy"), np.load(E / "birdnet_2min.npy")

# ---- validation rows (not also in training, in the class list)
rows = list(csv.DictReader(open(ROOT / "data/manifests/label_corrections.csv")))
part = {s: sorted((r for r in rows if r["split"] == s), key=lambda r: int(r["row"])) for s in ("train", "val")}
dup = {r["val_path"] for r in csv.DictReader(open(LAB / "overlap_val_rows.csv"))}
yv = torch.tensor([cid.get(r["corrected_label"], -1) for r in part["val"]])
ytr = torch.tensor([cid.get(r["corrected_label"], -1) for r in part["train"]])
fair_v = torch.tensor([r["path"] not in dup for r in part["val"]]) & (yv >= 0)
test_species = sorted({r["class"] for r in test if ok[test.index(r)]})
same_sp = torch.tensor([classes[y] in test_species if y >= 0 else False for y in yv.tolist()]) & fair_v
Xb = {s: torch.from_numpy(np.load(f"data/embeddings/combined/X_{s}_embeddings.npy")) for s in ("train", "val")}
Xp_val = np.load("data/embeddings/combined_perch/X_val_embeddings.npy")
Lp_val = np.load("data/embeddings/combined_perch/X_val_logits_mean.npy").astype(np.float32)

# ---- models
perch = PerchEnsembleClassifier(ROOT / "models/trained/chirpkit-perch-ensemble")
perch.load_models()
plabels = json.loads((ROOT / "data/embeddings/combined_perch/perch_labels.json").read_text())
pidx = {n: i for i, n in enumerate(plabels)}
cols = [pidx.get({"Magicicada cassini": "Magicicada cassinii"}.get(c, c), -1) for c in classes]


def alone(L):  # Perch's own logits over our classes -> probabilities (classes it lacks get none)
    L = torch.from_numpy(np.nan_to_num(L, nan=-1e9))
    return L.softmax(1)


args = type("A", (), dict(epochs=200, patience=20, batch=512, lr=1e-3, head_lr=1e-2))
print("retraining BirdNET on corrected labels (7 seeds)", flush=True)
bn_models = []
for s in SEEDS:
    torch.manual_seed(s)
    net = Net(DeepMLPClassifier(n_classes=len(classes)), nn.Linear(128, len(classes)))
    fit(net, Xb["train"][ytr >= 0], ytr[ytr >= 0], Xb["val"][yv >= 0], yv[yv >= 0], args, s)
    bn_models.append(net)
bn = lambda X: ens_mean([leaf_probs(n, torch.as_tensor(X)) for n in bn_models])  # noqa: E731

# released model 6.0, mapped to corrected classes (as in retrain_baselines.py)
old_labels = json.loads(Path("data/embeddings/combined/metadata.json").read_text())["species"]
olds = []
for k in range(1, 8):
    ck = torch.load(f"models/trained/chirpkit-ensemble/ensemble_model_{k}.pth", map_location="cpu", weights_only=True)
    m = DeepMLPClassifier(n_classes=len(old_labels))
    m.load_state_dict(ck["model_state_dict"])
    olds.append(m.eval())
gbif = Gbif(LAB / "gbif_cache.json")
tax = {r["label"]: r["scientific_name"] for r in csv.DictReader(open(ROOT / "experiments/hyperbolic/taxonomy.csv"))}
acc2c = {r["gbif_accepted"]: r["corrected_label"] for r in rows}


def literal(lab):
    m = gbif.match(tax[lab])
    return acc2c.get(m["species"] if accept_match(m, tax[lab]) and m.get("species") else tax[lab])


maj = defaultdict(Counter)
for r in part["train"]:
    maj[r["original_label"]][r["corrected_label"]] += 1
maps = {"literal": [cid.get(literal(x), -1) for x in old_labels],
        "generous": [cid.get(maj[x].most_common(1)[0][0], -1) for x in old_labels]}


def v6(X, how):
    with torch.no_grad():
        p = torch.stack([m(torch.as_tensor(X)) for m in olds]).mean(0).softmax(1)  # production: mean logits
    out = torch.zeros(len(p), len(classes) + 1)
    out.index_add_(1, torch.tensor([i if i >= 0 else len(classes) for i in maps[how]]), p)
    return out[:, :len(classes)]


# ---- metrics
def metrics(p, y, mask):
    p, y = p[mask], y[mask]
    pred = p.argmax(1)
    per = defaultdict(list)
    for a, b in zip(pred.tolist(), y.tolist()):
        per[b].append(a == b)
    s = score(p, y, ctx, [0.5], False, 0.05)["at_max_wrong"]
    return {"n": int(mask.sum()), "species": float((pred == y).float().mean()),
            "top5": float((p.topk(5).indices == y[:, None]).any(1).float().mean()),
            "per_species_average": float(np.mean([np.mean(v) for v in per.values()])),
            "genus": float((genus[pred] == genus[y]).mean()),
            "exact_at_5pct_wrong": s["exact"], "wrong_at_that_threshold": s["wrong"], "threshold": s["threshold"]}


okm = torch.from_numpy(ok)
models = {
    "Perch 7.0": (lambda: perch.probabilities(P_full), lambda: perch.probabilities(P_2min), lambda: perch.probabilities(Xp_val)),
    "BirdNET retrained (corrected labels)": (lambda: bn(B_full), lambda: bn(B_2min), lambda: bn(Xb["val"])),
    "BirdNET 6.0, generous": (lambda: v6(B_full, "generous"), lambda: v6(B_2min, "generous"), lambda: v6(Xb["val"], "generous")),
    "BirdNET 6.0, literal": (lambda: v6(B_full, "literal"), lambda: v6(B_2min, "literal"), lambda: v6(Xb["val"], "literal")),
    "Perch alone (no training)": (lambda: alone(L_full), lambda: alone(L_2min),
                                  lambda: alone(np.where(np.array(cols) >= 0, Lp_val[:, [max(j, 0) for j in cols]], np.nan))),
}
qual = np.array([r["quality"] for r in test])
seen = np.array([r["recordist_in_training"] == "yes" for r in test])
seen_sp = np.array([r["recordist_has_this_species_in_training"] == "yes" for r in test])
# three groups that don't overlap
GROUPS = {"new recordist": ~seen, "recordist in training, other species": seen & ~seen_sp,
          "same recordist and species in training": seen_sp, "all": np.ones(len(test), bool)}
preds = {}
res = {"test_recordings": len(test), "scored": int(ok.sum()), "failed": len(failed), "species": len(test_species),
       "validation_same_species_rows": int(same_sp.sum()), "models": {}}
for name, (f_full, f_2min, f_val) in models.items():
    pf, p2, pv = f_full(), f_2min(), f_val()
    r = {"fair_test_whole": metrics(pf, yt, okm), "fair_test_first_2min": metrics(p2, yt, okm),
         "validation_same_103_species": metrics(pv, yv.clamp_min(0), same_sp),
         "validation_all_252": metrics(pv, yv.clamp_min(0), fair_v), "by_quality": {}, "by_recordist": {}}
    for g, m in (("A", qual == "A"), ("B", qual == "B"), ("C", qual == "C"), ("D/E", np.isin(qual, ["D", "E"]))):
        r["by_quality"][g] = metrics(pf, yt, okm & torch.from_numpy(m))
    for g, m in GROUPS.items():
        r["by_recordist"][g] = metrics(pf, yt, okm & torch.from_numpy(m))
    preds[name] = pf.argmax(1)
    res["models"][name] = r
    print(f"{name:40} fair whole {r['fair_test_whole']['species']:.1%}  2min {r['fair_test_first_2min']['species']:.1%}  "
          f"val(103 sp) {r['validation_same_103_species']['species']:.1%}", flush=True)
# head to head on the same recordings: where two models disagree on correctness, who is right?
from math import comb  # noqa: E402


def mcnemar(b, c):  # exact two-sided binomial test on the discordant pairs
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


recs = np.array([r["recordist"] for r in test])
res["groups"] = {}
for g, m in GROUPS.items():
    mm = okm & torch.from_numpy(m)
    info = {"recordings": int(mm.sum()), "species": len({test[i]["class"] for i in np.where(mm.numpy())[0]}),
            "recordists": len(set(recs[mm.numpy()])), "head_to_head": {}}
    for other in ("BirdNET retrained (corrected labels)", "BirdNET 6.0, generous"):
        a, b = preds["Perch 7.0"][mm] == yt[mm], preds[other][mm] == yt[mm]
        pr, ow = int((a & ~b).sum()), int((~a & b).sum())
        info["head_to_head"][f"Perch 7.0 vs {other}"] = {
            "perch_right_other_wrong": pr, "other_right_perch_wrong": ow, "both_right": int((a & b).sum()),
            "both_wrong": int((~a & ~b).sum()), "perch_accuracy": float(a.float().mean()),
            "other_accuracy": float(b.float().mean()), "exact_mcnemar_p": mcnemar(pr, ow)}
    res["groups"][g] = info
    h = info["head_to_head"]["Perch 7.0 vs BirdNET retrained (corrected labels)"]
    print(f"{g:42} n={info['recordings']:4} species={info['species']:3} recordists={info['recordists']:3}  "
          f"Perch-only right {h['perch_right_other_wrong']}, BirdNET-only right {h['other_right_perch_wrong']}, "
          f"p={h['exact_mcnemar_p']:.2g}", flush=True)

# per-species: Perch vs BirdNET retrained on the fair test
pp, pb = models["Perch 7.0"][0]().argmax(1), models["BirdNET retrained (corrected labels)"][0]().argmax(1)
per = []
for c in test_species:
    m = okm & (yt == cid[c])
    per.append({"species": c, "n": int(m.sum()), "perch": float((pp[m] == cid[c]).float().mean()),
                "birdnet": float((pb[m] == cid[c]).float().mean())})
per.sort(key=lambda x: x["perch"] - x["birdnet"])
res["per_species"] = per
(HERE / "xc2026_results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
print(json.dumps({k: v for k, v in res.items() if k not in ("models", "per_species")}, indent=1))
