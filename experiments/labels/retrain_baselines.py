#!/usr/bin/env python3
"""
What the label fixes are worth on their own: the BirdNET classifier trained twice on the same
split, once on the original labels and once on the corrected ones (data/manifests/
label_corrections.csv). Same embeddings, recipe (compare_heads.fit), and 7 production seeds.
The released production models are scored too, without retraining. Classes are class_list.json:
every corrected species with training recordings, including those under ChirpKit's 30-recording
minimum (252). Rows of the two species left out are not trained on or scored.

Scored two ways:
  own labels   every validation row against the labels that model was trained on. Not comparable
               between the two models: the answer key differs.
  fair test    every model against the corrected species, on the same rows: validation
               recordings that are not also in training. The original models' classes are read (a) literally, as the species they name, and (b) generously, as
               whichever species most of that class's training recordings really are.
"""
import argparse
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
sys.path.insert(0, str(HERE.parent / "hyperbolic"))
from build_taxonomy import Gbif, accept_match  # noqa: E402
from compare_heads import DeepMLPClassifier, Net, fit, leaf_probs, load_embeddings  # noqa: E402

SEEDS = [42, 123, 456, 789, 2024, 3141, 5678]


def main():
    sys.stdout.reconfigure(line_buffering=True)
    args = argparse.Namespace(epochs=200, patience=20, batch=512, lr=1e-3, head_lr=1e-2)
    Xt, yt, Xv, yv, labels = load_embeddings(Path("data/embeddings/combined"))
    rows = list(csv.DictReader(open("data/manifests/label_corrections.csv")))
    part = {s: sorted((r for r in rows if r["split"] == s), key=lambda r: int(r["row"])) for s in ("train", "val")}
    tr, va = part["train"], part["val"]
    assert [r["original_label"] for r in tr] == [labels[i] for i in yt]
    assert [r["original_label"] for r in va] == [labels[i] for i in yv]

    classes = json.loads((HERE / "class_list.json").read_text())["classes"]
    cid = {c: i for i, c in enumerate(classes)}
    ct = torch.tensor([cid.get(r["corrected_label"], -1) for r in tr])
    cv = torch.tensor([cid.get(r["corrected_label"], -1) for r in va])
    # also in training: same xeno-canto ID or the same audio (overlap.py)
    dup = {r["val_path"] for r in csv.DictReader(open(HERE / "overlap_val_rows.csv"))}
    overlap = torch.tensor([r["path"] in dup for r in va])
    inlist = cv >= 0
    fair = ~overlap & inlist
    everyone = inlist  # corrected-label scores leave out the two species not in the class list
    small = torch.tensor([int(r["species_recordings"]) < 30 for r in va])
    changed = torch.tensor([r["change"] == "wrong_species" for r in va])

    # original class -> corrected class, two readings
    gbif = Gbif(HERE / "gbif_cache.json")
    tax = {r["label"]: r["scientific_name"] for r in csv.DictReader(open(HERE.parent / "hyperbolic/taxonomy.csv"))}
    acc2c = {r["gbif_accepted"]: r["corrected_label"] for r in rows}

    def literal(lab):
        m = gbif.match(tax[lab])
        return acc2c.get(m["species"] if accept_match(m, tax[lab]) and m.get("species") else tax[lab])

    maj = defaultdict(Counter)
    for r in tr:
        maj[r["original_label"]][r["corrected_label"]] += 1
    reads = {"literal": [cid.get(literal(x), -1) for x in labels],
             "generous": [cid.get(maj[x].most_common(1)[0][0], -1) for x in labels]}

    def to_corrected(p, how):
        out = torch.zeros(len(p), len(classes) + 1)  # last column: no such corrected class
        out.index_add_(1, torch.tensor([i if i >= 0 else len(classes) for i in reads[how]]), p)
        return out

    def train(y, yval, keep, keepv, n):
        probs = []
        for s in SEEDS:
            torch.manual_seed(s)
            net = fit(Net(DeepMLPClassifier(n_classes=n), nn.Linear(128, n)),
                      Xt[keep], y[keep], Xv[keepv], yval[keepv], args, s)
            probs.append(leaf_probs(net, Xv))
        # production averages logits; log-probabilities differ from logits only by a constant per clip
        return probs, torch.stack([p.clamp_min(1e-12).log() for p in probs]).mean(0).softmax(1)

    def released():
        probs, logits = [], []
        for k in range(1, 8):
            ck = torch.load(f"models/trained/chirpkit-ensemble/ensemble_model_{k}.pth", map_location="cpu", weights_only=True)
            net = DeepMLPClassifier(n_classes=len(labels))
            net.load_state_dict(ck["model_state_dict"])
            net.eval()
            with torch.no_grad():
                logits.append(net(Xv))
            probs.append(logits[-1].softmax(1))
        return probs, torch.stack(logits).mean(0).softmax(1)

    genus = np.array([c.split()[0] for c in classes] + ["-"])

    def acc(p, y, mask):
        p, y = p[mask], y[mask]
        return float((p.argmax(1) == y).float().mean())

    def scores(p, mask):
        pr, y = p[mask], cv[mask]
        return {"species": acc(p, cv, mask), "top5": float((pr.topk(5).indices == y[:, None]).any(1).float().mean()),
                "genus": float((genus[pr.argmax(1)] == genus[y]).mean())}

    t0, res = time.time(), {}
    print("original labels")
    po, eo = train(yt, yv, torch.ones(len(yt), dtype=bool), torch.ones(len(yv), dtype=bool), len(labels))
    print("corrected labels")
    pc, ec = train(ct, cv, ct >= 0, cv >= 0, len(classes))

    res["rows"] = {"train_original": len(yt), "train_corrected": int((ct >= 0).sum()), "val": len(yv),
                   "val_also_in_train": int(overlap.sum()), "val_not_in_class_list": int((~inlist).sum()),
                   "fair_test": int(fair.sum()), "fair_test_with_changed_species": int((fair & changed).sum()),
                   "fair_test_under_minimum": int((fair & small).sum()), "classes_original": len(labels), "classes_corrected": len(classes)}
    alll = torch.ones(len(yv), dtype=bool)
    one = lambda ps, f: {"mean": float(np.mean([f(p) for p in ps])), "min": float(min(f(p) for p in ps)),  # noqa: E731
                         "max": float(max(f(p) for p in ps)), "seed42": float(f(ps[0]))}
    res["own_labels"] = {
        "original": {"single": one(po, lambda p: acc(p, yv, alll)), "ensemble": acc(eo, yv, alll)},
        "corrected": {"single": one(pc, lambda p: acc(p, cv, everyone)), "ensemble": acc(ec, cv, everyone)}}
    pp, ep = released()
    lit = lambda p: to_corrected(p, "literal")  # noqa: E731
    res["side_by_side"] = {
        rows_name: {
            kind: {"production, old labels": acc(old, yv, m), "production, corrected labels": acc(lit(old), cv, m),
                   "retrained on corrected labels": acc(new, cv, m)}
            for kind, old, new in (("single (model_1 / seed 42)", pp[0], pc[0]), ("7-model ensemble", ep, ec))}
        for rows_name, m in (("all validation", everyone), ("validation not also in training", fair))}
    res["fair_test"] = {}
    for name, ps, e in [("production, literal", [lit(p) for p in pp], lit(ep)),
                        ("production, generous", [to_corrected(p, "generous") for p in pp], to_corrected(ep, "generous")),
                        ("original, literal", [to_corrected(p, "literal") for p in po], to_corrected(eo, "literal")),
                        ("original, generous", [to_corrected(p, "generous") for p in po], to_corrected(eo, "generous")),
                        ("corrected", pc, ec)]:
        res["fair_test"][name] = {
            "single": one(ps, lambda p: acc(p, cv, fair)), "ensemble": scores(e, fair),
            "ensemble_species_changed_rows": acc(e, cv, fair & changed),
            "ensemble_species_unchanged_rows": acc(e, cv, fair & ~changed),
            "ensemble_under_minimum_rows": acc(e, cv, fair & small)}
    torch.save({"classes": classes, "corrected": torch.stack(pc), "original": torch.stack(po),
                "production": torch.stack(pp)}, HERE / "val_probs.pt")  # for genus_option.py; not committed
    res["seconds"] = round(time.time() - t0)
    (HERE / "baseline_results.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
