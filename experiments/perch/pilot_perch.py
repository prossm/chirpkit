#!/usr/bin/env python3
"""
Time Perch 2.0 on a 200-recording pilot and estimate the full extraction.

Picks 50 short and 50 long recordings (below and above the source's median length)
from each source, runs them on the Apple GPU and on the CPU, checks that the two give
the same embeddings, and scales the timing to the whole corpus. Decoding and the model
are timed separately: decoding scales with hours of audio, the model with windows.

Windowing mirrors BirdNET's rules: non-overlapping 5 s windows at 32 kHz, a final window
under 1 s is dropped unless it is the only one, and a short final window is zero-padded.

Nothing is written to data/. Run in an environment with perch-v2-pytorch installed:
    python experiments/perch/pilot_perch.py --files files.json --durations dur.json
--files: {"train": [paths], "val": [paths]}; --durations: {path: [seconds, rate, channels]}
"""
import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
from perchv2_pytorch import PerchV2, load_audio

SR, WIN = 32000, 160000


def frame(audio: torch.Tensor) -> torch.Tensor:
    chunks = []
    for i in range(0, len(audio), WIN):
        c = audio[i:i + WIN]
        if len(c) >= SR or (not chunks and i == 0):
            chunks.append(torch.nn.functional.pad(c, (0, WIN - len(c))))
    return torch.stack(chunks)


def n_windows(seconds: float) -> int:
    full, rest = divmod(seconds, 5.0)
    return max(1, int(full) + (rest >= 1.0))


@torch.inference_mode()
def run(model, windows, device, batch):
    emb, log = [], []
    for i in range(0, len(windows), batch):
        o = model(windows[i:i + batch].to(device))
        emb.append(o["embedding"].float().cpu())
        log.append(o["label"].float().cpu())
    return torch.cat(emb).mean(0).numpy(), torch.cat(log)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", type=Path, required=True)
    ap.add_argument("--durations", type=Path, required=True)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--out", type=Path, default=Path(__file__).parent / "pilot_results.json")
    a = ap.parse_args()
    F, D = json.loads(a.files.read_text()), json.loads(a.durations.read_text())
    allf = sorted(F["train"] + F["val"])
    rng = np.random.default_rng(42)
    pick = []
    for src in ("insectset459", "xenocanto"):
        fs = [f for f in allf if f"/{src}/" in f]
        med = np.median([D[f][0] for f in fs])
        for long_ in (False, True):
            pool = [f for f in fs if (D[f][0] >= med) == long_]
            pick += [(f, src, "long" if long_ else "short") for f in rng.choice(pool, 50, replace=False)]

    t = time.perf_counter()
    wins, failed, decode_s = {}, [], {}
    for f, *_ in pick:
        t0 = time.perf_counter()
        try:
            wins[f] = frame(load_audio(f))
        except Exception as e:
            failed.append([f, repr(e)])
        decode_s[f] = time.perf_counter() - t0
    decode = time.perf_counter() - t
    audio_h = sum(D[f][0] for f in wins) / 3600
    nwin = sum(len(w) for w in wins.values())
    total_h = sum(v[0] for v in D.values()) / 3600
    total_win = sum(n_windows(v[0]) for v in D.values())
    print(f"pilot {len(wins)} ok, {len(failed)} failed, {audio_h:.2f} h audio, {nwin} windows; "
          f"decode {decode:.1f} s", flush=True)

    res = {"machine": platform.platform(), "torch": torch.__version__, "batch": a.batch,
           "recordings": len(wins), "failed": failed, "audio_hours": audio_h, "windows": nwin,
           "decode_seconds": decode, "corpus_hours": total_h, "corpus_windows": total_win,
           "expected_windows_pilot": sum(n_windows(D[f][0]) for f in wins), "devices": {}}
    embs, tops = {}, {}
    for dev in (["mps"] if torch.backends.mps.is_available() else []) + ["cpu"]:
        model = PerchV2.from_pretrained(device=dev)
        run(model, torch.zeros(a.batch, WIN), dev, a.batch)  # warm-up
        t = time.perf_counter()
        out = {f: run(model, w, dev, a.batch) for f, w in wins.items()}
        sec = time.perf_counter() - t
        embs[dev] = {f: o[0] for f, o in out.items()}
        tops[dev] = {f: model.labels[int(o[1].max(0).values.argmax())] for f, o in out.items()}
        est = decode / audio_h * total_h + sec / nwin * total_win
        res["devices"][dev] = {"model_seconds": sec, "windows_per_second": nwin / sec,
                               "seconds_per_audio_hour": (decode + sec) / audio_h,
                               "full_run_hours": est / 3600,
                               "finite": bool(all(np.isfinite(e).all() for e in embs[dev].values()))}
        print(dev, json.dumps(res["devices"][dev]), flush=True)
    if "mps" in embs:
        c = [float(x @ embs["cpu"][f] / np.linalg.norm(x) / np.linalg.norm(embs["cpu"][f]))
             for f, x in embs["mps"].items()]
        res["mps_vs_cpu"] = {"min_cosine": min(c), "median_cosine": float(np.median(c)),
                             "below_0.9999": sum(v < 0.9999 for v in c),
                             "same_top1": sum(tops["mps"][f] == tops["cpu"][f] for f in wins)}
        print(res["mps_vs_cpu"])
    res["top1"] = [{"file": f, "source": s, "length": l, "top1": tops["cpu"].get(f)} for f, s, l in pick]
    a.out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
