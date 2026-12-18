#!/usr/bin/env python3
"""
Per-window Perch 2.0 embeddings for every training recording (data/manifests/combined_manifest.csv,
25,140 rows), for the original audio and for one augmented copy of it.

Why windows and not means: so heads can be trained on random short crops (short clips did worst on
the 2026 set) and for the realtime work. Windowing is frame() from chirpkit.perch.audio, as in
training and inference: 5 s at 32 kHz, no overlap, final window under 1 s dropped unless it is the
only one, short final window zero-padded.

Augmented copy, seeded per row (seed = 1_000_003 + row in the manifest), in this order:
  1. gain: uniform -6 to +6 dB
  2. background noise (probability 0.8): a 5-second stretch from the noise bank, looped to length,
     mixed at an SNR drawn uniformly from 6 to 24 dB (RMS over the whole recording). The noise comes
     only from training recordings, never from the 2026 set, and always from a recording of another
     species and another recordist.
  3. phone-style compression (probability 0.6): one of AAC 48/64/96 kbps or MP3 64/96 kbps through ffmpeg, decoded back with the same loader inference uses. No resampling to
     16 kHz and no lower bitrates: in a 24-recording test those erased most bush-cricket song above
     8 kHz (cosine to the original down to 0.06), which would only teach mislabelled noise. Opus at
     32 and 48 kbps did the same to 2 of 24 recordings (cosine 0.10 and 0.19), so it is left out.
Noise bank: 1,000 training recordings chosen at random (seed 0); from each, the quietest 5-second
stretch by RMS over 1-second steps. Saved to <out>/noise_bank.npz with its sources.

Output in <out>/shards/NNNN.npz (250 recordings each, written atomically; a rerun resumes after the
last finished shard): float16 windows for original and augmented, their offsets, and the
augmentation applied to each row (augment.jsonl). Exit code 3 if tracking past --max-hours.

    caffeinate -ims ~/.venvs/chirpkit-perch/bin/python -u experiments/perch/extract_windows_aug.py
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from perchv2_pytorch import PerchV2

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from chirpkit.perch.audio import SAMPLE_RATE, frame, load  # noqa: E402

RAW = ROOT / "data/raw"
SR = SAMPLE_RATE
CODECS = [("aac", "m4a", ["-c:a", "aac", "-b:a", b]) for b in ("48k", "64k", "96k")] + \
         [("mp3", "mp3", ["-c:a", "libmp3lame", "-b:a", b]) for b in ("64k", "96k")]


def rms(x):
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64)) + 1e-20))


def build_noise_bank(rows, groups, out):
    f = out / "noise_bank.npz"
    if f.exists():
        z = np.load(f, allow_pickle=False)
        return z["noise"], [json.loads(s) for s in z["meta"]]
    rng = np.random.default_rng(0)
    pick = rng.choice(len(rows), size=min(1000, len(rows)), replace=False)
    noise, meta = [], []
    for k, i in enumerate(pick):
        try:
            a = load(RAW / rows[i]["path"]).numpy()
        except Exception:
            continue
        if len(a) < 5 * SR:
            continue
        sec = np.array([rms(a[j:j + SR]) for j in range(0, len(a) - SR + 1, SR)])
        win = np.convolve(sec, np.ones(5), "valid")  # 5-second stretches
        j = int(win.argmin()) * SR
        seg = a[j:j + 5 * SR]
        if rms(seg) < 1e-6:  # digital silence is no use as noise
            continue
        noise.append(seg.astype(np.float16))
        meta.append({"row": int(i), "label": rows[i]["label"], "group": groups.get(rows[i]["path"], ""),
                     "start_s": j // SR})
        if k % 100 == 0:
            print(f"noise bank {k}/{len(pick)}", flush=True)
    noise = np.stack(noise)
    np.savez(f, noise=noise, meta=np.array([json.dumps(m) for m in meta]))
    return noise, meta


def compress(a, rng, tmpdir):
    spec = {}
    x, sr = a, SR
    name, ext, args = CODECS[rng.integers(len(CODECS))]
    spec["codec"] = f"{name} {args[-1]}"
    with tempfile.TemporaryDirectory(dir=tmpdir) as d:
        src, dst = Path(d) / "in.wav", Path(d) / f"out.{ext}"
        sf.write(src, x, sr, subtype="FLOAT")
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(src), *args, str(dst)],
                       check=True, timeout=600)
        y = load(dst).numpy()
    return y, spec


def augment(a, i, rows, groups, noise, nmeta, tmpdir):
    rng = np.random.default_rng(1_000_003 + i)
    spec = {}
    g = float(rng.uniform(-6, 6))
    a = a * 10 ** (g / 20)
    spec["gain_db"] = round(g, 2)
    if rng.random() < 0.8:
        me, mg = rows[i]["label"], groups.get(rows[i]["path"], "")
        ok = [k for k, m in enumerate(nmeta) if m["label"] != me and (not mg or m["group"] != mg)]
        k = ok[rng.integers(len(ok))]
        n = np.resize(noise[k].astype(np.float32), len(a))
        snr = float(rng.uniform(6, 24))
        n *= rms(a) / (rms(n) * 10 ** (snr / 20))
        a = a + n
        spec |= {"noise_row": nmeta[k]["row"], "snr_db": round(snr, 2)}
    if rng.random() < 0.6:
        a, s = compress(a.astype(np.float32), rng, tmpdir)
        spec |= s
    peak = float(np.abs(a).max())
    if peak > 1.0:  # keep the waveform in range after gain and noise
        a = a / peak
        spec["normalized_peak"] = round(peak, 3)
    return a.astype(np.float32), spec


def prepare(i, rows, groups, noise, nmeta, tmpdir):
    try:
        a = load(RAW / rows[i]["path"])
        if not torch.isfinite(a).all():
            return i, None, None, None, "non-finite audio"
        wo = frame(a)
        b, spec = augment(a.numpy(), i, rows, groups, noise, nmeta, tmpdir)
        wa = frame(torch.from_numpy(b))
        if not torch.isfinite(wa).all():
            return i, wo, None, spec, "non-finite augmented audio"
        return i, wo, wa, spec, None
    except Exception as e:
        return i, None, None, None, repr(e)[:300]


@torch.inference_mode()
def embed(model, w, device, batch):
    return torch.cat([model.embed(w[j:j + batch].to(device))[2].float().cpu()
                      for j in range(0, len(w), batch)]).numpy().astype(np.float16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "data/embeddings/perch_windows")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--ahead", type=int, default=6, help="recordings decoded ahead of the model")
    ap.add_argument("--shard", type=int, default=250)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--max-hours", type=float, default=14)
    a = ap.parse_args()
    rows = list(csv.DictReader(open(ROOT / "data/manifests/combined_manifest.csv")))[:a.limit]
    gs = list(csv.DictReader(open(ROOT / "experiments/split/grouped_split.csv")))
    groups = {r["path"]: r["group"] for r in gs}
    corrected = {r["path"]: r["label"] for r in gs}
    for r in rows:  # compare species by corrected label
        r["label"] = corrected.get(r["path"], r["label"])
    sdir = a.out / "shards"
    sdir.mkdir(parents=True, exist_ok=True)
    tmpdir = a.out / "tmp"
    tmpdir.mkdir(exist_ok=True)
    log = (a.out / "extract.log").open("a")

    def say(m):
        line = f"{time.strftime('%Y-%m-%d %I:%M:%S %p %Z')}  {m}"
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    noise, nmeta = build_noise_bank(rows, groups, a.out)
    say(f"noise bank: {len(noise)} stretches from training recordings")
    shards = [list(range(s, min(s + a.shard, len(rows)))) for s in range(0, len(rows), a.shard)]
    todo = [k for k in range(len(shards)) if not (sdir / f"{k:04d}.npz").exists()]
    say(f"{len(rows)} recordings, {len(shards)} shards, {len(todo)} to do; {a.device}")
    model = PerchV2.from_pretrained(device=a.device, embeddings_only=True)  # no 14,795-class head: far less GPU memory
    t0, done, wins = time.time(), 0, 0
    left = sum(len(shards[k]) for k in todo)
    with ThreadPoolExecutor(a.workers) as pool:
        for k in todo:
            idx = shards[k]
            WO, WA, no, na, specs, errs = [], [], [0], [0], [], {}
            queue, nxt = [], 0
            while nxt < len(idx) or queue:  # decode a few recordings ahead, not the whole shard
                while nxt < len(idx) and len(queue) < a.ahead:
                    queue.append(pool.submit(prepare, idx[nxt], rows, groups, noise, nmeta, tmpdir))
                    nxt += 1
                i, wo, wa, spec, err = queue.pop(0).result()
                eo = embed(model, wo, a.device, a.batch) if wo is not None else np.zeros((0, 1536), np.float16)
                ea = embed(model, wa, a.device, a.batch) if wa is not None else np.zeros((0, 1536), np.float16)
                WO.append(eo)
                WA.append(ea)
                no.append(no[-1] + len(eo))
                na.append(na[-1] + len(ea))
                specs.append(json.dumps({"row": i, **(spec or {})}))
                if err:
                    errs[rows[i]["path"]] = err
                wins += len(eo) + len(ea)
                # MPS keeps freed buffers cached; without this the process grew to a 12 GB footprint
                if a.device == "mps" and (len(eo) > 64 or len(specs) % 25 == 0):
                    torch.mps.empty_cache()
            tmp = sdir / f"{k:04d}.tmp"
            with tmp.open("wb") as fh:
                np.savez(fh, rows=np.array(idx), orig=np.concatenate(WO), orig_offsets=np.array(no),
                         aug=np.concatenate(WA), aug_offsets=np.array(na), augment=np.array(specs),
                         errors=np.array([json.dumps(errs)]))
            os.replace(tmp, sdir / f"{k:04d}.npz")
            for p, e in errs.items():
                say(f"FAILED {p}: {e}")
            done += len(idx)
            el = time.time() - t0
            eta = el / done * (left - done) / 3600
            say(f"shard {k + 1}/{len(shards)}: {done}/{left} recordings, {wins / el:.1f} windows/s, "
                f"{eta:.1f} h left")
            if el > 1800 and el / 3600 + eta > a.max_hours:
                say(f"STOPPING: tracking past {a.max_hours:g} h. Finished shards are kept; rerun to resume.")
                sys.exit(3)
            if a.device == "mps":
                torch.mps.empty_cache()
    say("DONE")


if __name__ == "__main__":
    main()
