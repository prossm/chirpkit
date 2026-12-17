#!/usr/bin/env python3
"""
Train and save the Perch ensemble that ChirpKit ships (model 7.0).

Same data, split, recipe, and 7 seeds as compare.py, whose models were not saved, so each
seed's validation accuracy should match compare.py's exactly (checked below). Writes
models/trained/chirpkit-perch-ensemble/: ensemble_model_1..7.pth, classes.json, and
ensemble_info.json. The weights are git-ignored and ship as a release asset.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
LAB = HERE.parent / "labels"
sys.path[:0] = [str(HERE.parent / "hyperbolic"), str(LAB)]
from compare_heads import DeepMLPClassifier, Net, fit, leaf_probs  # noqa: E402
from retrain_baselines import SEEDS  # noqa: E402

OUT = Path("models/trained/chirpkit-perch-ensemble")


def main():
    sys.stdout.reconfigure(line_buffering=True)
    args = type("A", (), dict(epochs=200, patience=20, batch=512, lr=1e-3, head_lr=1e-2))
    rows = list(csv.DictReader(open("data/manifests/label_corrections.csv")))
    part = {s: sorted((r for r in rows if r["split"] == s), key=lambda r: int(r["row"])) for s in ("train", "val")}
    classes = json.loads((LAB / "class_list.json").read_text())["classes"]
    cid = {c: i for i, c in enumerate(classes)}
    yt = torch.tensor([cid.get(r["corrected_label"], -1) for r in part["train"]])
    yv = torch.tensor([cid.get(r["corrected_label"], -1) for r in part["val"]])
    dup = {r["val_path"] for r in csv.DictReader(open(LAB / "overlap_val_rows.csv"))}
    fair = torch.tensor([r["path"] not in dup for r in part["val"]]) & (yv >= 0)
    X = {s: torch.from_numpy(np.load(f"data/embeddings/combined_perch/X_{s}_embeddings.npy")) for s in ("train", "val")}
    expected = json.loads((HERE / "comparison_results.json").read_text())["models"]["Perch MLP"]["single_models"]

    OUT.mkdir(parents=True, exist_ok=True)
    probs, accs = [], []
    for k, s in enumerate(SEEDS):
        torch.manual_seed(s)
        net = Net(DeepMLPClassifier(n_classes=len(classes), embedding_dim=1536), nn.Linear(128, len(classes)))
        fit(net, X["train"][yt >= 0], yt[yt >= 0], X["val"][yv >= 0], yv[yv >= 0], args, s)
        p = leaf_probs(net, X["val"])
        probs.append(p)
        accs.append(float((p[fair].argmax(1) == yv[fair]).float().mean()))
        print(f"seed {s}: {accs[-1]:.4%} (compare.py: {expected[k]:.4%})")
        # one module: the trunk with the head as its output layer, as DeepMLPClassifier expects
        state = {**{f"{n}": v for n, v in net.trunk.state_dict().items() if not n.startswith("output.")},
                 **{f"output.{n}": v for n, v in net.head.state_dict().items()}}
        torch.save({"model_state_dict": state, "seed": s, "val_acc": accs[-1] * 100}, OUT / f"ensemble_model_{k + 1}.pth")

    ens = torch.stack([p.clamp_min(1e-12).log() for p in probs]).mean(0).softmax(1)
    acc = float((ens[fair].argmax(1) == yv[fair]).float().mean())
    tax = {r["label"]: r for r in csv.DictReader(open(HERE / "taxonomy_252.csv"))}
    (OUT / "classes.json").write_text(json.dumps([
        {"index": i, "label": c, "scientific_name": c, "accepted_name": tax[c]["accepted_species"],
         "genus": tax[c]["genus"], "family": tax[c]["family"], "order": tax[c]["order"]}
        for i, c in enumerate(classes)], indent=1, ensure_ascii=False))
    (OUT / "ensemble_info.json").write_text(json.dumps({
        "model_version": "7.0", "backbone": "perch-v2", "embedding_dim": 1536, "n_classes": len(classes),
        "num_models": len(SEEDS), "seeds": SEEDS, "hidden_dims": [512, 256, 128], "dropout": 0.4,
        "combine": "mean of log-softmax over models (geometric mean of probabilities)",
        "individual_accuracies": [a * 100 for a in accs], "ensemble_accuracy": acc * 100,
        "scored_on": f"{int(fair.sum())} validation recordings not also in training (experiments/labels/overlap.py)",
        "labels": "corrected labels, experiments/labels/class_list.json",
        "perch": {"port": "matijama/perch-v2-pytorch", "commit": "70830fb6770a72f582689cbf0fd9174f319ccbed",
                  "precision": "fp32", "window": "5 s at 32 kHz, mean of window embeddings"}}, indent=1))
    same = all(abs(a - e) < 1e-6 for a, e in zip(accs, expected))
    print(f"ensemble {acc:.4%}; every seed matches compare.py: {same}")


if __name__ == "__main__":
    main()
