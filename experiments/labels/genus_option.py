#!/usr/bin/env python3
"""
Option for the small species: group some by genus, and score it alongside the current setup.
  Ctenodecticus granatensis, masferreri, lusitanicus  -> one class, "Ctenodecticus (genus)"
  Teleogryllus oceanicus, commodus                    -> one class, "Teleogryllus (genus)"
  Gryllus multipulsator, rubens, firmus, vocalis      -> "Gryllus species", the old catch-all
Reads label_corrections.csv without changing it. Trains 7 seeds the same way as
retrain_baselines.py, whose saved validation probabilities (val_probs.pt) are the current setup.
Both are scored on validation recordings not also in training, and the current setup's
predictions are summed into the grouped classes so both answer at the same level.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "hyperbolic"))
from compare_heads import DeepMLPClassifier, Net, fit, leaf_probs, load_embeddings  # noqa: E402
from retrain_baselines import SEEDS  # noqa: E402

GROUPS = {"Ctenodecticus (genus)": ["Ctenodecticus granatensis", "Ctenodecticus masferreri", "Ctenodecticus lusitanicus"],
          "Teleogryllus (genus)": ["Teleogryllus oceanicus", "Teleogryllus commodus"],
          "Gryllus species": ["Gryllus multipulsator", "Gryllus rubens", "Gryllus firmus", "Gryllus vocalis"]}


def main():
    sys.stdout.reconfigure(line_buffering=True)
    args = type("A", (), dict(epochs=200, patience=20, batch=512, lr=1e-3, head_lr=1e-2))
    Xt, _, Xv, _, _ = load_embeddings(Path("data/embeddings/combined"))
    rows = list(csv.DictReader(open("data/manifests/label_corrections.csv")))
    tr = sorted((r for r in rows if r["split"] == "train"), key=lambda r: int(r["row"]))
    va = sorted((r for r in rows if r["split"] == "val"), key=lambda r: int(r["row"]))
    saved = torch.load(HERE / "val_probs.pt")
    classes = saved["classes"]
    to_group = {s: g for g, ss in GROUPS.items() for s in ss}
    gclasses = sorted({to_group.get(c, c) for c in classes})
    gid = {c: i for i, c in enumerate(gclasses)}
    M = torch.zeros(len(classes), len(gclasses))
    for i, c in enumerate(classes):
        M[i, gid[to_group.get(c, c)]] = 1
    gt = torch.tensor([gid[to_group.get(r["corrected_label"], r["corrected_label"])] for r in tr])
    gv = torch.tensor([gid[to_group.get(r["corrected_label"], r["corrected_label"])] for r in va])
    cid = {c: i for i, c in enumerate(classes)}
    cv = torch.tensor([cid[r["corrected_label"]] for r in va])
    dup = {r["val_path"] for r in csv.DictReader(open(HERE / "overlap_val_rows.csv"))}
    fair = torch.tensor([r["path"] not in dup for r in va])
    hit = torch.tensor([r["corrected_label"] in to_group for r in va]) & fair
    small = torch.tensor([int(r["species_recordings"]) < 30 for r in va]) & fair

    probs = []
    for s in SEEDS:
        torch.manual_seed(s)
        net = fit(Net(DeepMLPClassifier(n_classes=len(gclasses)), nn.Linear(128, len(gclasses))),
                  Xt, gt, Xv, gv, args, s)
        probs.append(leaf_probs(net, Xv))
    ens = lambda ps: torch.stack([p.clamp_min(1e-12).log() for p in ps]).mean(0).softmax(1)  # noqa: E731
    grouped, current = ens(probs), ens(list(saved["corrected"]))
    cur_g = current @ M
    acc = lambda p, y, m: float((p[m].argmax(1) == y[m]).float().mean())  # noqa: E731
    gcols = [gid[g] for g in GROUPS]

    def report(p, single):
        pred = p.argmax(1)
        return {"accuracy_at_grouped_level": acc(p, gv, fair),
                "accuracy_on_grouped_species_rows": acc(p, gv, hit),
                "accuracy_on_all_under_30_rows": acc(p, gv, small),
                "single_models_mean": float(np.mean([acc(q, gv, fair) for q in single])),
                "per_group": {g: {"val_rows": int(((gv == gid[g]) & fair).sum()),
                                  "found": int(((pred == gid[g]) & (gv == gid[g]) & fair).sum()),
                                  "false_alarms": int(((pred == gid[g]) & (gv != gid[g]) & fair).sum())}
                              for g in GROUPS},
                "answers_in_grouped_classes": int(sum(((pred == c) & fair).sum() for c in gcols))}

    res = {"groups": GROUPS, "classes_current": len(classes), "classes_grouped": len(gclasses),
           "train_rows_in_groups": {g: int(sum(gt == gid[g])) for g in GROUPS},
           "rows": {"scored": int(fair.sum()), "grouped_species": int(hit.sum()), "under_30": int(small.sum())},
           "current setup, summed to groups": report(cur_g, [p @ M for p in saved["corrected"]]),
           "grouped by genus": report(grouped, probs),
           "current setup at species level": {"accuracy": acc(current, cv, fair),
                                              "accuracy_on_grouped_species_rows": acc(current, cv, hit)}}
    (HERE / "genus_option_results.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
