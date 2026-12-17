#!/usr/bin/env python3
"""
Does production's half-precision (FP16) BirdNET change ChirpKit's answers?

Takes 1,000 random validation recordings, extracts them with the FP16 model, and runs both
those and the stored FP32 embeddings through the released 7-model ensemble exactly as it ships
(original labels). See BIRDNET_MODEL_REFERENCE.md.

    PYTHONPATH=BirdNET-Analyzer python experiments/labels/fp16_check.py   # also needs resampy
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
import birdnet_analyzer.config as cfg  # noqa: E402
import birdnet_analyzer.model as bm  # noqa: E402
from chirpkit.models.chirpkit_ensemble import ChirpKitEnsembleClassifier  # noqa: E402
from chirpkit.transfer_learning.birdnet_embeddings import BirdNETEmbeddingExtractor  # noqa: E402


def main(n=1000):
    rows = [r for r in csv.DictReader(open("data/manifests/combined_manifest.csv")) if r["split"] == "val"]
    ref = np.load("data/embeddings/combined/X_val_embeddings.npy")
    y = np.load("data/embeddings/combined/y_val.npy")
    pick = np.sort(np.random.default_rng(42).choice(len(rows), n, replace=False))
    ex = BirdNETEmbeddingExtractor()
    cfg.MODEL_PATH = str(Path(cfg.BIRDNET_MODEL_PATH).with_name("BirdNET_GLOBAL_6K_V2.4_Model_FP16.tflite"))
    bm.INTERPRETER = None
    bm.load_model(class_output=False)
    half = np.stack([np.asarray(ex.extract_embeddings_from_audio("data/raw/" + rows[i]["path"])).ravel() for i in pick])
    ok = np.abs(half).sum(1) > 0
    half, full, yy = half[ok].astype(np.float32), ref[pick][ok], y[pick][ok]
    cos = (half * full).sum(1) / np.linalg.norm(half, axis=1) / np.linalg.norm(full, axis=1)
    clf = ChirpKitEnsembleClassifier("models/trained/chirpkit-ensemble", mode="ensemble", device=torch.device("cpu"))
    clf.load_models()
    p16, p32 = [torch.softmax(clf._predict_ensemble(torch.from_numpy(e)), 1).numpy() for e in (half, full)]
    a, b = p16.argmax(1), p32.argmax(1)
    res = {"clips": int(ok.sum()), "failed": int((~ok).sum()), "cosine_min": float(cos.min()),
           "cosine_median": float(np.median(cos)), "cosine_at_least_0.999": float((cos >= .999).mean()),
           "top1_changed": int((a != b).sum()), "right_to_wrong": int(((b == yy) & (a != yy)).sum()),
           "wrong_to_right": int(((b != yy) & (a == yy)).sum()),
           "accuracy_fp32": float((b == yy).mean()), "accuracy_fp16": float((a == yy).mean()),
           "max_confidence_shift": float(np.abs(p16 - p32).max()),
           "confidence_when_changed": [round(float(v), 3) for v in p32.max(1)[a != b]]}
    Path(__file__).with_name("fp16_results.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
