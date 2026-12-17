#!/usr/bin/env python3
"""
Extract Perch 2.0 embeddings for every recording in data/manifests/combined_manifest.csv.

Windowing mirrors BirdNET's rules (see frame() in pilot_perch.py). Per recording it saves the
mean embedding (1,536 float32), the mean and max logit over windows for all 14,795 Perch
classes (float16), and the window count. Nothing here uses ChirpKit's labels, so later label
fixes don't need another extraction.

Work is saved in chunks of 250 recordings, each written to a temporary file and renamed, so
rerunning the same command carries on after the last finished chunk. Rows follow the manifest.
Exit codes: 0 finished, 3 stopped because the run is tracking past --max-hours.

    caffeinate -ims ~/.venvs/chirpkit-perch/bin/python experiments/perch/extract_perch.py
"""
import argparse
import csv
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from perchv2_pytorch import PerchV2

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from chirpkit.perch.audio import frame, load as load_32k  # noqa: E402  (the same code inference uses)

RAW = Path("data/raw")


def load(path):
    try:
        w = frame(load_32k(RAW / path))
        return w if torch.isfinite(w).all() else "non-finite audio"
    except Exception as e:
        return repr(e)


def prefetch(paths, pool, ahead):
    """Yield (position, windows or error) in order, decoding a few files ahead."""
    queue, it = [], iter(enumerate(paths))
    while True:
        while len(queue) < ahead:
            nxt = next(it, None)
            if nxt is None:
                break
            queue.append((nxt[0], pool.submit(load, nxt[1])))
        if not queue:
            return
        i, fut = queue.pop(0)
        yield i, fut.result()


@torch.inference_mode()
def run_chunk(model, paths, pool, a, tick):
    n, C = len(paths), len(model.labels)
    emb, mean = np.zeros((n, 1536), np.float64), np.zeros((n, C), np.float64)
    top, count, errors = np.full((n, C), -np.inf, np.float32), np.zeros(n, np.int32), {}
    buf, owner = [], []

    def flush(k):
        """Run the first k buffered windows as one batch."""
        out = model(torch.stack(buf[:k]).to(a.device))
        e, l = out["embedding"].float().cpu().numpy(), out["label"].float().cpu().numpy()
        for j, o in enumerate(owner[:k]):
            emb[o] += e[j]
            mean[o] += l[j]
            np.maximum(top[o], l[j], out=top[o])
        del buf[:k], owner[:k]
        tick(k)

    for i, w in prefetch(paths, pool, a.ahead):
        if isinstance(w, str):
            errors[paths[i]] = w
            continue
        count[i] = len(w)
        for x in w:
            buf.append(x)
            owner.append(i)
            if len(buf) == a.batch:
                flush(a.batch)
    if buf:
        flush(len(buf))
    d = np.maximum(count, 1)[:, None]
    emb, mean = (emb / d).astype(np.float32), (mean / d).astype(np.float16)
    top[count == 0] = 0
    for i in np.where((count > 0) & ~(np.isfinite(emb).all(1) & np.isfinite(mean).all(1)))[0]:
        errors[paths[i]] = "non-finite model output"
    return {"embedding": emb, "logit_mean": mean, "logit_max": top.astype(np.float16), "windows": count}, errors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("data/embeddings/combined_perch"))
    ap.add_argument("--device", default="mps")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--ahead", type=int, default=4)
    ap.add_argument("--chunk", type=int, default=250)
    ap.add_argument("--limit", type=int, help="only the first N recordings (for testing)")
    ap.add_argument("--log-minutes", type=float, default=3)
    ap.add_argument("--max-hours", type=float, default=12)
    a = ap.parse_args()
    rows = list(csv.DictReader(open("data/manifests/combined_manifest.csv")))[:a.limit]
    paths = [r["path"] for r in rows]
    chunks = [paths[i:i + a.chunk] for i in range(0, len(paths), a.chunk)]
    cdir = a.out / "chunks"
    cdir.mkdir(parents=True, exist_ok=True)
    state_f = a.out / "progress.json"
    state = json.loads(state_f.read_text()) if state_f.exists() else {"hours": 0.0, "errors": {}}
    todo = [i for i in range(len(chunks)) if not (cdir / f"{i:04d}.npz").exists()]
    log = (a.out / "extract.log").open("a")

    def say(m):
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {m}"
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    say(f"{len(paths)} recordings, {len(chunks)} chunks, {len(todo)} to do; {a.device}, batch {a.batch}")
    model = PerchV2.from_pretrained(device=a.device)
    t0 = last = time.time()
    c = {"win": 0, "win_last": 0, "rec": 0}
    prior, left = state["hours"], sum(len(chunks[i]) for i in todo)

    def save_state():
        state["hours"] = prior + (time.time() - t0) / 3600
        tmp = state_f.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=1))
        os.replace(tmp, state_f)

    def tick(k):
        nonlocal last
        c["win"] += k
        now = time.time()
        if now - last >= a.log_minutes * 60:
            el = now - t0
            msg = f"{(c['win'] - c['win_last']) / (now - last):.1f} windows/s now, {c['win'] / el:.1f} average"
            if c["rec"]:
                eta = el / c["rec"] * (left - c["rec"]) / 3600
                total = prior + eta + el / 3600
                msg += f"; {c['rec']}/{left} recordings; {eta:.1f} h left, {total:.1f} h in total"
                if el > 1800 and total > a.max_hours:
                    say(msg)
                    say(f"STOPPING: tracking to {total:.1f} h, over the {a.max_hours:g} h limit. Finished chunks are kept.")
                    save_state()
                    sys.exit(3)
            say(msg)
            last, c["win_last"] = now, c["win"]

    with ThreadPoolExecutor(2) as pool:
        for i in todo:
            data, errors = run_chunk(model, chunks[i], pool, a, tick)
            for p, e in errors.items():
                say(f"FAILED {p}: {e}")
            tmp = cdir / f"{i:04d}.tmp"
            with tmp.open("wb") as fh:
                np.savez(fh, **data)
            os.replace(tmp, cdir / f"{i:04d}.npz")
            state["errors"].update(errors)
            c["rec"] += len(chunks[i])
            save_state()
            if a.device == "mps":
                torch.mps.empty_cache()

    # assemble in the BirdNET folder's layout
    parts = [np.load(cdir / f"{i:04d}.npz") for i in range(len(chunks))]
    for key, name in (("embedding", "embeddings"), ("logit_mean", "logits_mean"),
                      ("logit_max", "logits_max"), ("windows", "windows")):
        full = np.concatenate([p[key] for p in parts])
        assert len(full) == len(rows)
        for s in ("train", "val"):
            sel = [j for j, r in enumerate(rows) if r["split"] == s]
            assert [int(rows[j]["row"]) for j in sel] == list(range(len(sel)))
            np.save(a.out / f"X_{s}_{name}.npy", full[sel])
    (a.out / "perch_labels.json").write_text(json.dumps(list(model.labels)))
    (a.out / "metadata.json").write_text(json.dumps({
        "model": "Perch 2.0, matijama/perch-v2-pytorch", "code": "70830fb6770a72f582689cbf0fd9174f319ccbed",
        "device": a.device, "embedding_dim": 1536, "recordings": len(rows), "hours": state["hours"],
        "windowing": "5 s at 32 kHz, no overlap, final window under 1 s dropped, short ones zero-padded",
        "rows": "same order as data/manifests/combined_manifest.csv", "failed": state["errors"]}, indent=1))
    say(f"DONE: {len(rows)} recordings, {len(state['errors'])} failed, {state['hours']:.2f} h")


if __name__ == "__main__":
    main()
