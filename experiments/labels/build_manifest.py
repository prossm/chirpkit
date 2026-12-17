#!/usr/bin/env python3
"""
Rebuild which recording each saved BirdNET embedding came from, and save it.

scripts/extract_embeddings_final.py never saved its file list. This repeats its scan, its
30-recording filter, and its seeded split using its own functions, then stops unless every
label matches the stored y_train and y_val in order. Nothing in data/embeddings is changed.

    PYTHONPATH=BirdNET-Analyzer python experiments/labels/build_manifest.py
"""
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
from extract_embeddings_final import load_xenocanto_mapping, scan_audio_directory  # noqa: E402

RAW, EMB = Path("data/raw"), Path("data/embeddings/combined")


def main():
    mapping = load_xenocanto_mapping()
    files, species = scan_audio_directory(RAW / "insectset459/Train")
    f2, s2 = scan_audio_directory(RAW / "xenocanto/audio", is_xenocanto=True, xeno_mapping=mapping)
    files, species = files + f2, species + s2
    n = Counter(species)
    keep = [(f, s) for f, s in zip(files, species) if n[s] >= 30]
    enc = LabelEncoder()
    y = enc.fit_transform([s for _, s in keep])
    assert list(enc.classes_) == json.loads((EMB / "metadata.json").read_text())["species"], "classes differ"
    tr, va, ytr, yva = train_test_split([f for f, _ in keep], y, test_size=0.3, random_state=42, stratify=y)
    assert np.array_equal(ytr, np.load(EMB / "y_train.npy")), "train labels differ"
    assert np.array_equal(yva, np.load(EMB / "y_val.npy")), "val labels differ"
    out = Path("data/manifests/combined_manifest.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["path", "source", "xc_id", "label", "label_index", "split", "row"])
        for split, fs, ys in (("train", tr, ytr), ("val", va, yva)):
            for i, (f, k) in enumerate(zip(fs, ys)):
                rel = Path(f).relative_to(RAW)
                m = re.search(r"XC(\d+)", rel.name)
                w.writerow([rel, rel.parts[0], m[1] if m else "", enc.classes_[k], k, split, i])
    print(f"Wrote {out}: {len(tr)} train, {len(va)} val, {len(enc.classes_)} labels, all matching")


if __name__ == "__main__":
    main()
