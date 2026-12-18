#!/usr/bin/env python3
"""
Per-window Perch 2.0 embeddings for the downloaded iNaturalist 2026 sounds (test and dev sets), in
the order of data/raw/inat2026/manifest.csv. Windowing and decoding are chirpkit.perch.audio, as in
training and inference. Writes data/embeddings/inat2026/ (git-ignored): perch_windows.npy (float16),
perch_offsets.npy, rows.json (obs_id per row), failed.json.

    caffeinate -ims ~/.venvs/chirpkit-perch/bin/python -u experiments/split/inat2026_extract.py
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from perchv2_pytorch import PerchV2

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from chirpkit.perch.audio import frame, load  # noqa: E402

RAW, OUT = ROOT / "data/raw/inat2026", ROOT / "data/embeddings/inat2026"
OUT.mkdir(parents=True, exist_ok=True)
rows = list(csv.DictReader(open(RAW / "manifest.csv")))
dev = "mps" if torch.backends.mps.is_available() else "cpu"
model = PerchV2.from_pretrained(device=dev, embeddings_only=True)
W, off, failed = [], [0], {}
with torch.inference_mode():
    for k, r in enumerate(rows):
        f = RAW / "audio" / r["file"]
        try:
            w = frame(load(f))
            if not torch.isfinite(w).all():
                raise ValueError("non-finite audio")
            e = torch.cat([model.embed(w[j:j + 16].to(dev))[2].float().cpu() for j in range(0, len(w), 16)])
            W.append(e.numpy().astype(np.float16))
        except Exception as ex:
            failed[r["obs_id"]] = ("missing file" if not f.exists() else repr(ex))[:300]
            W.append(np.zeros((0, 1536), np.float16))
        off.append(off[-1] + len(W[-1]))
        if dev == "mps" and (len(W[-1]) > 64 or k % 25 == 0):
            torch.mps.empty_cache()  # MPS caches freed buffers; keep the footprint small
        if k % 500 == 0:
            print(f"{k}/{len(rows)}", flush=True)
np.save(OUT / "perch_windows.npy", np.concatenate(W))
np.save(OUT / "perch_offsets.npy", np.array(off))
(OUT / "rows.json").write_text(json.dumps([r["obs_id"] for r in rows]))
(OUT / "failed.json").write_text(json.dumps(failed, indent=1))
print(f"done: {len(rows)} sounds, {off[-1]} windows, failed {len(failed)}")
