#!/usr/bin/env python3
"""
Parity check: does a deployed ChirpKit Perch model give the same answers as the evaluated models?

Reference: the released ensemble applied to the stored training-time Perch embeddings
(data/embeddings/combined_perch). Sample: 300 validation recordings not also in training,
drawn with seed 42 and saved to parity_sample.csv so every target uses the same files.

  local  run ChirpKit (CHIRPKIT_BACKBONE=perch) in this process on each file
  api    POST each file to <url>/api/classify, the way the apps do (SoundCurious's full pipeline)

    CHIRPKIT_BACKBONE=perch python experiments/perch/parity.py local
    python experiments/perch/parity.py api --url https://<staging host> --out parity_staging.json

--ensemble picks the reference ensemble directory (default models/trained/chirpkit-perch-ensemble,
model 7.0). For a calibrated ensemble (7.1 on), the check also compares the app's label (species
named vs "Likely") with the reference's: top score at or above the species cut-off.
"""
import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
RAW = ROOT / "data/raw"
ENSEMBLE = ROOT / "models/trained/chirpkit-perch-ensemble"


def sample(n=300):
    f = HERE / "parity_sample.csv"
    if f.exists():
        return list(csv.DictReader(f.open()))
    rows = [r for r in csv.DictReader(open(ROOT / "data/manifests/label_corrections.csv"))
            if r["split"] == "val" and r["in_class_list"] == "1"]
    dup = {r["val_path"] for r in csv.DictReader(open(ROOT / "experiments/labels/overlap_val_rows.csv"))}
    rows = [r for r in rows if r["path"] not in dup]
    pick = sorted(np.random.default_rng(42).choice(len(rows), n, replace=False))
    out = [{"path": rows[i]["path"], "row": rows[i]["row"], "label": rows[i]["corrected_label"]} for i in pick]
    with f.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    return out


CAP = 120  # SoundCurious analyses only the first MAX_ANALYSIS_SECONDS (default 120) of an upload


def capped_reference(items, top, conf):
    """For recordings longer than CAP, the reference is the released model on their first CAP
    seconds, decoded the way SoundCurious does (soundfile, first CAP seconds)."""
    import soundfile as sf
    import tempfile
    import chirpkit
    clf = chirpkit.InsectClassifier(backbone="perch", device="cpu")
    clf.enable_enrichment = False
    assert clf.load_model()
    n = 0
    for i, it in enumerate(items):
        with sf.SoundFile(str(RAW / it["path"])) as f:
            if f.frames / f.samplerate <= CAP + 0.01:
                continue
            a, sr = f.read(frames=int(CAP * f.samplerate), dtype="float32"), f.samplerate
        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name
        sf.write(tmp, a, sr)
        r = clf.predict(tmp)
        top[i], conf[i] = r["species"], r["confidence"]
        n += 1
    return n


def reference(items):
    import torch
    from chirpkit.perch.ensemble import PerchEnsembleClassifier
    ens = PerchEnsembleClassifier(ENSEMBLE)
    ens.load_models()
    X = np.load(ROOT / "data/embeddings/combined_perch/X_val_embeddings.npy", mmap_mode="r")
    emb = np.stack([np.asarray(X[int(r["row"])]) for r in items])
    p = ens.probabilities(emb)
    names = [c["label"] for c in ens.classes]
    return emb, [names[i] for i in p.argmax(1).tolist()], p.max(1).values.tolist()


def summarise(items, ref_top, ref_conf, got_top, got_conf, seconds, extra):
    ok = [g is not None for g in got_top]
    agree = [g == r for g, r in zip(got_top, ref_top)]
    diffs = [{"path": it["path"], "truth": it["label"], "reference": r, "reference_conf": round(rc, 3),
              "got": g, "got_conf": None if gc is None else round(gc, 3)}
             for it, r, rc, g, gc in zip(items, ref_top, ref_conf, got_top, got_conf) if g != r]
    s = np.array([x for x, o in zip(seconds, ok) if o])
    return {"recordings": len(items), "answered": int(sum(ok)), "top1_agree": int(sum(agree)),
            "top1_agreement": sum(agree) / len(items),
            "correct_vs_truth": {"reference": int(sum(r == it["label"] for r, it in zip(ref_top, items))),
                                 "got": int(sum(g == it["label"] for g, it in zip(got_top, items)))},
            "seconds_per_clip": {"median": float(np.median(s)), "p90": float(np.percentile(s, 90)),
                                 "max": float(s.max())} if len(s) else None,
            "disagreements": diffs, **extra}


def run_local(items, ref_emb, ref_top, ref_conf):
    import chirpkit
    clf = chirpkit.InsectClassifier(backbone="perch", device="cpu")
    clf.enable_enrichment = False
    assert clf.load_model()
    got_top, got_conf, seconds, cos = [], [], [], []
    for it, e in zip(items, ref_emb):
        t = time.perf_counter()
        r = clf.predict(str(RAW / it["path"]))
        seconds.append(time.perf_counter() - t)
        got_top.append(r.get("species"))
        got_conf.append(r.get("confidence"))
        v = clf.embedding_extractor.extract_embeddings_from_audio(str(RAW / it["path"]))
        cos.append(float(v @ e / np.linalg.norm(v) / np.linalg.norm(e)))
    c = np.array(cos)
    extra = {"target": "local CPU, FP32", "embedding_cosine_vs_training": {
        "min": float(c.min()), "median": float(np.median(c)), "below_0.9999": int((c < 0.9999).sum())},
        "tensorflow_imported": "tensorflow" in sys.modules}
    return summarise(items, ref_top, ref_conf, got_top, got_conf, seconds, extra)


def run_api(items, ref_top, ref_conf, url):
    import requests
    got_top, got_conf, seconds, errors, got_named = [], [], [], [], []
    for it in items:
        p = RAW / it["path"]
        t = time.perf_counter()
        try:
            r = requests.post(f"{url.rstrip('/')}/api/classify", timeout=300,
                              files={"audio": (p.name, p.open("rb"), "audio/mpeg" if p.suffix == ".mp3" else "audio/wav")})
            r.raise_for_status()
            c = r.json()["insect"]["classification"]
            got_top.append(c.get("species"))
            got_conf.append(c.get("confidence"))
            got_named.append(c.get("species_confident"))
        except Exception as e:
            got_top.append(None)
            got_conf.append(None)
            got_named.append(None)
            errors.append({"path": it["path"], "error": str(e)[:300]})
        seconds.append(time.perf_counter() - t)
    extra = {"target": url, "errors": errors, "note": "seconds include upload and network"}
    cut = json.loads((ENSEMBLE / "ensemble_info.json").read_text()).get("calibration", {}).get("recording", {}).get("top1")
    if cut is not None:
        ref_named = [c >= cut for c in ref_conf]
        same = [g == r_ for g, r_ in zip(got_named, ref_named)]
        dc = [abs(g - r_) for g, r_ in zip(got_conf, ref_conf) if g is not None]
        extra["label"] = {"species_cutoff": cut, "agree": int(sum(same)), "named_reference": int(sum(ref_named)),
                          "named_app": int(sum(bool(g) for g in got_named)),
                          "confidence_abs_diff": {"median": float(np.median(dc)), "max": float(np.max(dc))},
                          "label_disagreements": [{"path": it["path"], "reference_conf": round(rc, 4), "got_conf": gc,
                                                   "got_named": g} for it, rc, gc, g, ok in
                                                  zip(items, ref_conf, got_conf, got_named, same) if not ok]}
    return summarise(items, ref_top, ref_conf, got_top, got_conf, seconds, extra)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("target", choices=["local", "api"])
    ap.add_argument("--url")
    ap.add_argument("--out")
    ap.add_argument("--ensemble", default=str(ROOT / "models/trained/chirpkit-perch-ensemble"))
    a = ap.parse_args()
    global ENSEMBLE
    ENSEMBLE = Path(a.ensemble).resolve()
    os.environ["CHIRPKIT_PERCH_ENSEMBLE_DIR"] = str(ENSEMBLE)  # the capped reference uses the same model
    items = sample()
    emb, ref_top, ref_conf = reference(items)
    n_capped = 0
    if a.target == "api":  # the app analyses only the first CAP seconds of long uploads
        n_capped = capped_reference(items, ref_top, ref_conf)
    res = run_local(items, emb, ref_top, ref_conf) if a.target == "local" else run_api(items, ref_top, ref_conf, a.url)
    res["reference_capped_at_seconds"] = CAP if a.target == "api" else None
    res["recordings_longer_than_cap"] = n_capped
    out = HERE / (a.out or f"parity_{a.target}.json")
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in res.items() if k not in ("disagreements", "errors")}, indent=1))
    print("disagreements:", json.dumps(res["disagreements"][:20], indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
