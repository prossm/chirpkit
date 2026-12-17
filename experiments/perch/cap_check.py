#!/usr/bin/env python3
"""
How much accuracy does capping analysis at the first N seconds cost? For validation recordings
(not also in training) longer than 60 s, embed the first 60, 120, and 180 s with the same
loading and windowing as inference, and score the released ensemble against the full-recording
embedding (stored, data/embeddings/combined_perch).
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from chirpkit.perch.audio import SAMPLE_RATE, frame  # noqa: E402
from chirpkit.perch.ensemble import PerchEnsembleClassifier  # noqa: E402
from chirpkit.perch.extractor import PerchEmbeddingExtractor  # noqa: E402

CAPS = (60, 120, 180)
dur = json.loads(Path(sys.argv[1]).read_text())
rows = [r for r in csv.DictReader(open(ROOT / "data/manifests/label_corrections.csv"))
        if r["split"] == "val" and r["in_class_list"] == "1"]
dup = {r["val_path"] for r in csv.DictReader(open(ROOT / "experiments/labels/overlap_val_rows.csv"))}
rows = [r for r in rows if r["path"] not in dup and dur["data/raw/" + r["path"]][0] > 60]
ens = PerchEnsembleClassifier(ROOT / "models/trained/chirpkit-perch-ensemble")
ens.load_models()
names = [c["label"] for c in ens.classes]
ex = PerchEmbeddingExtractor(ROOT / "models/perch-v2", device="mps", batch=8)
X = np.load(ROOT / "data/embeddings/combined_perch/X_val_embeddings.npy", mmap_mode="r")
full, capped = [], {c: [] for c in CAPS}
for k, r in enumerate(rows):
    p = ROOT / "data/raw" / r["path"]
    with sf.SoundFile(str(p)) as f:
        a = f.read(frames=int(max(CAPS) * f.samplerate), dtype="float32", always_2d=True).mean(1)
        sr = f.samplerate
    a = torch.from_numpy(np.ascontiguousarray(soxr.resample(a, sr, SAMPLE_RATE), dtype=np.float32))
    w = frame(a)
    for c in CAPS:
        capped[c].append(ex.embed_windows(w[:c // 5]))
    full.append(np.asarray(X[int(r["row"])]))
    if k % 200 == 0:
        print(k, len(rows), flush=True)
truth = [r["corrected_label"] for r in rows]
acc = lambda E: float(np.mean([names[i] == t for i, t in zip(ens.probabilities(np.stack(E)).argmax(1).tolist(), truth)]))  # noqa: E731
pred_full = ens.probabilities(np.stack(full)).argmax(1)
res = {"recordings_over_60s": len(rows), "accuracy_full_recording": acc(full)}
for c in CAPS:
    longer = [dur["data/raw/" + r["path"]][0] > c for r in rows]
    pc = ens.probabilities(np.stack(capped[c])).argmax(1)
    res[f"cap_{c}s"] = {"accuracy": acc(capped[c]), "recordings_actually_cut": int(sum(longer)),
                        "answer_changed_vs_full": int((pc != pred_full).sum())}
out = ROOT / "experiments/perch/cap_check_results.json"
out.write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
