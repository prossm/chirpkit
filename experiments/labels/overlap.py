#!/usr/bin/env python3
"""
Which validation recordings are also in training, found three independent ways:
  xc_id     the same xeno-canto recording ID (InsectSet459 keeps it in many filenames)
  identical the stored BirdNET embedding is byte-for-byte the same as a training row
  near      cosine similarity to some training row of at least 0.9999 (the same audio,
            possibly re-encoded or under another ID; distinct recordings sit far lower)
Writes overlap.json and overlap_val_rows.csv.
"""
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def main():
    rows = list(csv.DictReader(open("data/manifests/label_corrections.csv")))
    src = {r["path"]: r["path"].split("/")[0] for r in rows}
    tr = sorted((r for r in rows if r["split"] == "train"), key=lambda r: int(r["row"]))
    va = sorted((r for r in rows if r["split"] == "val"), key=lambda r: int(r["row"]))
    Xt = np.load("data/embeddings/combined/X_train_embeddings.npy")
    Xv = np.load("data/embeddings/combined/X_val_embeddings.npy")
    nt = Xt / np.linalg.norm(Xt, axis=1, keepdims=True)
    nv = Xv / np.linalg.norm(Xv, axis=1, keepdims=True)
    best, arg = np.empty(len(va)), np.empty(len(va), int)
    for i in range(0, len(va), 512):
        s = nv[i:i + 512] @ nt.T
        arg[i:i + 512], best[i:i + 512] = s.argmax(1), s.max(1)
    by_id = {}
    for j, r in enumerate(tr):
        if r["xc_id"]:
            by_id.setdefault(r["xc_id"], j)
    exact = {}
    for j, x in enumerate(Xt):
        exact.setdefault(x.tobytes(), j)

    out, cnt = [], Counter()
    for i, r in enumerate(va):
        how, j = [], None
        if r["xc_id"] in by_id:
            how.append("xc_id"); j = by_id[r["xc_id"]]
        if Xv[i].tobytes() in exact:
            how.append("identical"); j = exact[Xv[i].tobytes()] if j is None else j
        if best[i] >= 0.9999:
            how.append("near"); j = int(arg[i]) if j is None else j
        if not how:
            continue
        t = tr[j]
        same_species = r["corrected_label"] == t["corrected_label"]
        out.append({"val_path": r["path"], "train_path": t["path"], "matched_by": "+".join(how),
                    "val_source": src[r["path"]], "train_source": src[t["path"]],
                    "cosine": round(float(best[i]), 7), "same_xc_id": r["xc_id"] == t["xc_id"] != "",
                    "original_labels_agree": r["original_label"] == t["original_label"],
                    "corrected_labels_agree": same_species})
        cnt["+".join(how)] += 1
    with (HERE / "overlap_val_rows.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    hist = np.histogram(best, bins=[0, .9, .99, .999, .9999, .99999, 1.0001])[0]
    res = {"val_recordings": len(va), "also_in_training": len(out), "by_method": dict(cnt),
           "found_only_by_audio_not_by_id": sum("xc_id" not in o["matched_by"] for o in out),
           "same_id_but_audio_differs": sum(o["matched_by"] == "xc_id" for o in out),
           "sources_val_to_train": dict(Counter(f"{o['val_source']} -> {o['train_source']}" for o in out)),
           "original_labels_disagree": sum(not o["original_labels_agree"] for o in out),
           "corrected_labels_disagree": sum(not o["corrected_labels_agree"] for o in out),
           "nearest_train_cosine_histogram": dict(zip(["<0.9", "0.9-0.99", "0.99-0.999", "0.999-0.9999",
                                                       "0.9999-0.99999", ">=0.99999"], map(int, hist)))}
    (HERE / "overlap.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
