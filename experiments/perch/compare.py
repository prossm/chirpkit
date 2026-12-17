#!/usr/bin/env python3
"""
BirdNET vs Perch 2.0 as ChirpKit's backbone, on the same recordings, split, and corrected labels
(experiments/labels/class_list.json, 252 classes). Hand-off tasks 7 and 8.

Models, all trained with compare_heads.fit (the production recipe) and the 7 production seeds:
  BirdNET MLP        1,024 -> 512 -> 256 -> 128 -> 252 (from retrain_baselines.py's saved probabilities)
  Perch MLP          the same network on 1,536-dim Perch embeddings
  Perch linear probe one linear layer, 1,536 -> 252 (seed 42), as in the PULSE comparison
  BirdNET + Perch    the MLP on both embeddings joined (2,560 dims)
  Perch out of box   Perch's own logits, no training: closed-set (best of the classes Perch has)
                     and open-set (Perch's top answer of all 14,795)
Scored on validation recordings not also in training (overlap.py) and in the class list.
"""
import csv
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
LAB = HERE.parent / "labels"
sys.path[:0] = [str(HERE.parent / "hyperbolic"), str(LAB)]
from build_taxonomy import Gbif  # noqa: E402
from compare_heads import Context, DeepMLPClassifier, Net, fit, leaf_probs, score  # noqa: E402
from retrain_baselines import SEEDS  # noqa: E402

PERCH = Path("data/embeddings/combined_perch")
SPELLING = {"Magicicada cassini": "Magicicada cassinii"}  # ChirpKit's spelling -> Perch's


def taxonomy(classes, gbif, out):
    with out.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["label", "order", "family", "genus", "accepted_species", "duplicate_group"])
        for c in classes:
            m = gbif.match(c)
            w.writerow([c, m.get("order", ""), m.get("family", ""), m.get("genus", c.split()[0]),
                        m.get("species", c), ""])


def main():
    sys.stdout.reconfigure(line_buffering=True)
    t0 = time.time()
    args = type("A", (), dict(epochs=200, patience=20, batch=512, lr=1e-3, head_lr=1e-2))
    rows = list(csv.DictReader(open("data/manifests/label_corrections.csv")))
    part = {s: sorted((r for r in rows if r["split"] == s), key=lambda r: int(r["row"])) for s in ("train", "val")}
    tr, va = part["train"], part["val"]
    classes = json.loads((LAB / "class_list.json").read_text())["classes"]
    cid = {c: i for i, c in enumerate(classes)}
    yt = torch.tensor([cid.get(r["corrected_label"], -1) for r in tr])
    yv = torch.tensor([cid.get(r["corrected_label"], -1) for r in va])
    dup = {r["val_path"] for r in csv.DictReader(open(LAB / "overlap_val_rows.csv"))}
    fair = torch.tensor([r["path"] not in dup for r in va]) & (yv >= 0)
    keep = yt >= 0
    src = np.array([r["path"].split("/")[0] for r in va])

    gbif = Gbif(LAB / "gbif_cache.json")
    taxonomy(classes, gbif, HERE / "taxonomy_252.csv")
    ctx = Context(classes, HERE / "taxonomy_252.csv", merge=False)

    load = lambda d, s, k="embeddings": torch.from_numpy(np.load(d / f"X_{s}_{k}.npy"))  # noqa: E731
    B = {s: load(Path("data/embeddings/combined"), s) for s in ("train", "val")}
    P = {s: load(PERCH, s) for s in ("train", "val")}
    J = {s: torch.cat([B[s], P[s]], 1) for s in ("train", "val")}

    def train(X, n_in, seeds, linear=False):
        out = []
        for s in seeds:
            torch.manual_seed(s)
            net = (Net(None, nn.Linear(n_in, len(classes))) if linear else
                   Net(DeepMLPClassifier(n_classes=len(classes), embedding_dim=n_in), nn.Linear(128, len(classes))))
            fit(net, X["train"][keep], yt[keep], X["val"][yv >= 0], yv[yv >= 0], args, s)  # stops like the BirdNET baseline
            out.append(leaf_probs(net, X["val"]))
        return out

    ens = lambda ps: torch.stack([p.clamp_min(1e-12).log() for p in ps]).mean(0).softmax(1)  # noqa: E731
    saved = torch.load(LAB / "val_probs.pt")
    assert saved["classes"] == classes, "rerun retrain_baselines.py for the current class list"
    print("Perch MLP")
    perch = train(P, 1536, SEEDS)
    print("Perch linear probe")
    probe = train(P, 1536, [42], linear=True)
    print("BirdNET + Perch")
    joint = train(J, 2560, SEEDS)
    birdnet = list(saved["corrected"])

    # Perch out of the box
    plabels = json.loads((PERCH / "perch_labels.json").read_text())
    pidx = {n: i for i, n in enumerate(plabels)}
    col = [pidx.get(SPELLING.get(c, c), -1) for c in classes]
    covered = torch.tensor([j >= 0 for j in col])
    logits = {k: torch.from_numpy(np.load(PERCH / f"X_val_logits_{k}.npy").astype(np.float32)) for k in ("mean", "max")}
    oob = {}
    insect = {}

    def is_insect(name):
        if name not in insect:
            m = gbif.match(name) if len(name.split()) == 2 else {}
            insect[name] = m.get("class") == "Insecta"
        return insect[name]

    rows_c = fair & covered[yv.clamp_min(0)]
    for k, L in logits.items():
        closed = torch.full((len(va), len(classes)), -1e9)
        closed[:, covered] = L[:, [j for j in col if j >= 0]]
        top = L.argmax(1)
        names = [plabels[i] for i in top[rows_c]]
        oob[k] = {"closed_set_species": float((closed.argmax(1) == yv)[rows_c].float().mean()),
                  "open_set_species": float(np.mean([n == SPELLING.get(classes[y], classes[y])
                                                     for n, y in zip(names, yv[rows_c].tolist())])),
                  "open_set_top1_not_an_insect": float(np.mean([not is_insect(n) for n in names])),
                  "most_common_non_insect_answers": Counter(n for n in names if not is_insect(n)).most_common(8)}
        if k == "mean":
            oob_probs = closed.softmax(1)

    def evaluate(ps):
        e = ens(ps)
        r = score(e[fair], yv[fair], ctx, [0.5], False, 0.05)
        r["top5"] = float((e[fair].topk(5).indices == yv[fair][:, None]).any(1).float().mean())
        r["single_models"] = [float((p[fair].argmax(1) == yv[fair]).float().mean()) for p in ps]
        r["by_source"] = {s: float((e.argmax(1) == yv)[fair & torch.from_numpy(src == s)].float().mean())
                          for s in ("insectset459", "xenocanto")}
        r["eisentraut_and_rubratibialis"] = {
            c: {"val_rows": int((fair & (yv == cid[c])).sum()),
                "correct": int((fair & (yv == cid[c]) & (e.argmax(1) == yv)).sum())}
            for c in ("Chorthippus eisentrauti", "Chorthippus rubratibialis")}
        return r, e

    res = {"rows": {"train": int(keep.sum()), "val_scored": int(fair.sum()), "classes": len(classes),
                    "classes_perch_has": int(covered.sum()),
                    "classes_perch_lacks": [c for c, j in zip(classes, col) if j < 0],
                    "val_scored_covered": int(rows_c.sum())}, "models": {}}
    probs = {}
    for name, ps in (("BirdNET MLP", birdnet), ("Perch MLP", perch), ("Perch linear probe", probe),
                     ("BirdNET + Perch MLP", joint)):
        res["models"][name], probs[name] = evaluate(ps)
    r = score(oob_probs[rows_c], yv[rows_c], ctx, [0.5], False, 0.05)
    res["models"]["Perch out of box (closed set, covered classes)"] = {**r, **oob["mean"], "max_over_windows": oob["max"]}

    # species where Perch gains or loses most against BirdNET (5+ scored validation recordings)
    pb, pp = probs["BirdNET MLP"].argmax(1), probs["Perch MLP"].argmax(1)
    per = []
    for c, i in cid.items():
        m = fair & (yv == i)
        if m.sum() >= 5:
            per.append((c, int(m.sum()), float((pb[m] == i).float().mean()), float((pp[m] == i).float().mean())))
    per.sort(key=lambda x: x[3] - x[2])
    res["perch_loses_most"] = [dict(zip(("species", "val", "birdnet", "perch"), x)) for x in per[:10]]
    res["perch_gains_most"] = [dict(zip(("species", "val", "birdnet", "perch"), x)) for x in per[::-1][:10]]
    res["seconds"] = round(time.time() - t0)
    (HERE / "comparison_results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))

    print(f"\n{'model':<48}{'species':>8}{'top5':>7}{'genus':>7}{'family':>7}{'order':>7}  exact at <=5% wrong")
    for n, r in res["models"].items():
        b = r["at_max_wrong"]
        print(f"{n:<48}{r['species']:>8.1%}{r.get('top5', float('nan')):>7.1%}{r['genus']:>7.1%}{r['family']:>7.1%}"
              f"{r['order']:>7.1%}  {b['exact']:.1%}" + ("" if b["reached"] else " (never under 5%)"))
    print(json.dumps({k: v for k, v in res.items() if k != "models"}, indent=1, ensure_ascii=False))
    for n, r in res["models"].items():
        print(n, {k: r[k] for k in ("single_models", "by_source", "eisentraut_and_rubratibialis",
                                    "closed_set_species", "open_set_species", "open_set_top1_not_an_insect",
                                    "most_common_non_insect_answers") if k in r})


if __name__ == "__main__":
    main()
