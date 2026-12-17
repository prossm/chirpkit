"""
Peak memory and time per clip for one ChirpKit backbone, run inside the SoundCurious image
(disco run). Mirrors the model worker: create InsectClassifier(auto_download=True),
load_model(), then classify 48 kHz WAV files like the ones SoundCurious writes.
Usage inside the container: python stage_measure.py perch|birdnet
"""
import json
import os
import resource
import sys
import tempfile
import time

backbone = sys.argv[1]
os.environ["CHIRPKIT_BACKBONE"] = backbone
rss = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024  # noqa: E731  MB (Linux reports KB)
out = {"backbone": backbone, "omp_threads": os.environ.get("OMP_NUM_THREADS"), "cpus": os.cpu_count()}
t0 = time.perf_counter()
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
out["peak_mb_after_numpy"] = rss()
import chirpkit  # noqa: E402
out["import_seconds"] = time.perf_counter() - t0
out["peak_mb_after_import"] = rss()
c = chirpkit.InsectClassifier(auto_download=True)
c.enable_enrichment = False
assert c.load_model()
out["cold_start_seconds"] = time.perf_counter() - t0
out["peak_mb_after_load"] = rss()
rng = np.random.default_rng(0)
times = {}
for secs in (10, 30, 60):
    t = np.arange(secs * 48000) / 48000
    y = (0.05 * np.sin(2 * np.pi * 4500 * t) * (np.sin(2 * np.pi * 3 * t) > 0) + 0.01 * rng.standard_normal(len(t))).astype("float32")
    f = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name
    sf.write(f, y, 48000)
    runs = []
    for _ in range(3):
        s = time.perf_counter()
        r = c.predict(f)
        runs.append(time.perf_counter() - s)
        assert r.get("success"), r
    times[f"{secs}s"] = {"first": runs[0], "median": float(np.median(runs))}
out["seconds_per_clip"] = times
out["peak_mb_after_60s_clip"] = rss()
out["n_classes"] = c.n_classes
out["model_info"] = r["model_info"]
out["tensorflow_imported"] = "tensorflow" in sys.modules
out["birdnet_imported"] = any(m.startswith("birdnet_analyzer") for m in sys.modules)
print("MEASURE " + json.dumps(out))
