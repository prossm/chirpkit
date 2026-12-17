#!/usr/bin/env python3
"""
Embeddings for the 2026 fair-test set (data/raw/xc2026/manifest.csv), in manifest order.

Perch 2.0 (same loading and windowing as inference, chirpkit.perch.audio), full model on MPS:
  perch_windows.npy        every 5-second window's 1,536-dim embedding (float32), all recordings
  perch_window_logits.npy  each window's Perch logits for the 252 classes (float16; NaN where
                           Perch has no such class)
  perch_offsets.npy        window range of recording i: offsets[i]:offsets[i+1]
BirdNET (FP32, as the training embeddings; needs PYTHONPATH=BirdNET-Analyzer and resampy):
  birdnet_full.npy, birdnet_2min.npy  mean of all 3-second chunks / of the first 40 (120 s)
Failures are recorded in failed.json; their rows are zero with no windows.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from chirpkit.perch.audio import frame, load  # noqa: E402

OUT = ROOT / "data/embeddings/xc2026"
OUT.mkdir(parents=True, exist_ok=True)
rows = list(csv.DictReader(open(ROOT / "data/raw/xc2026/manifest.csv")))
classes = json.loads((ROOT / "experiments/labels/class_list.json").read_text())["classes"]
failed = {}

# Perch
from perchv2_pytorch import PerchV2  # noqa: E402
model = PerchV2.from_pretrained(device="mps")
pidx = {n: i for i, n in enumerate(model.labels)}
SPELL = {"Magicicada cassini": "Magicicada cassinii"}
cols = [pidx.get(SPELL.get(c, c), -1) for c in classes]
have = torch.tensor([j >= 0 for j in cols])
take = torch.tensor([max(j, 0) for j in cols])
wins, logits, offsets = [], [], [0]
with torch.inference_mode():
    for k, r in enumerate(rows):
        try:
            w = frame(load(ROOT / "data/raw/xc2026" / r["file"]))
            e, l = [], []
            for i in range(0, len(w), 8):
                o = model(w[i:i + 8].to("mps"))
                e.append(o["embedding"].float().cpu())
                l.append(o["label"].float().cpu()[:, take])
            e, l = torch.cat(e), torch.cat(l)
            l[:, ~have] = float("nan")
            wins.append(e.numpy())
            logits.append(l.half().numpy())
        except Exception as ex:
            failed[r["xc_id"]] = f"perch: {ex}"[:300]
        offsets.append(offsets[-1] + (len(wins[-1]) if r["xc_id"] not in failed else 0))
        if k % 200 == 0:
            print(f"perch {k}/{len(rows)}", flush=True)
np.save(OUT / "perch_windows.npy", np.concatenate(wins))
np.save(OUT / "perch_window_logits.npy", np.concatenate(logits))
np.save(OUT / "perch_offsets.npy", np.array(offsets))
del model
torch.mps.empty_cache()

# BirdNET, FP32 (the October 2025 setup; see experiments/labels/BIRDNET_MODEL_REFERENCE.md)
from extract_embeddings_final import BirdNETEmbeddingExtractor  # noqa: E402
import birdnet_analyzer.config as cfg  # noqa: E402
import birdnet_analyzer.model as bm  # noqa: E402
ex = BirdNETEmbeddingExtractor()
cfg.MODEL_PATH = cfg.BIRDNET_MODEL_PATH
bm.INTERPRETER = None
bm.load_model(class_output=False)
assert cfg.MODEL_PATH.endswith("FP32.tflite")
full, two = np.zeros((len(rows), 1024), np.float32), np.zeros((len(rows), 1024), np.float32)
for k, r in enumerate(rows):
    try:
        e = np.asarray(ex.extract_embeddings_from_audio(str(ROOT / "data/raw/xc2026" / r["file"]), aggregate="all"))
        e = e.reshape(-1, 1024)
        if not np.abs(e).sum():
            raise ValueError("empty embedding")
        full[k], two[k] = e.mean(0), e[:40].mean(0)
    except Exception as exn:
        failed.setdefault(r["xc_id"], f"birdnet: {exn}"[:300])
    if k % 200 == 0:
        print(f"birdnet {k}/{len(rows)}", flush=True)
np.save(OUT / "birdnet_full.npy", full)
np.save(OUT / "birdnet_2min.npy", two)
(OUT / "failed.json").write_text(json.dumps(failed, indent=1))
print(f"done: {len(rows)} recordings, {offsets[-1]} Perch windows, failed {len(failed)}")
