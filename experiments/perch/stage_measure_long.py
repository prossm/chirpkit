"""
Peak memory and time for one long upload through SoundCurious's real pipeline, inside the
SoundCurious image (disco run). Each stage runs in its own process, as in production:
  make    write a <minutes>-long 48 kHz stereo 16-bit WAV to /tmp in chunks
  decode  the web process: AudioProcessor.process_audio + _prepare_audio_for_chirpkit
  model   the model worker: load ChirpKit, then classify the WAV the web process wrote
Usage inside the container: python stage_measure_long.py <stage> <minutes>
"""
import asyncio
import json
import os
import resource
import sys
import time

sys.path.insert(0, "/app")
stage, minutes = sys.argv[1], float(sys.argv[2])
rss = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024  # noqa: E731
src, prepared = "/tmp/long_upload.wav", "/tmp/long_prepared.wav"
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

if stage == "make":
    rng = np.random.default_rng(0)
    with sf.SoundFile(src, "w", 48000, 2, "PCM_16") as f:
        for k in range(int(minutes * 6)):  # 10 s at a time
            t = (np.arange(480000) + k * 480000) / 48000
            y = 0.05 * np.sin(2 * np.pi * 4500 * t) * (np.sin(2 * np.pi * 3 * t) > 0) + 0.01 * rng.standard_normal(len(t))
            f.write(np.stack([y, y], 1))
    print("MEASURE " + json.dumps({"stage": stage, "upload_mb": os.path.getsize(src) / 1e6}))
elif stage == "decode":
    from services.audio_processor import AudioProcessor
    from services.insect_classifier import InsectClassifier as SC
    base = rss()
    data = open(src, "rb").read()
    ap, runs = AudioProcessor(), []
    for _ in range(2):  # the first call in a fresh process includes one-off JIT compilation
        s = time.perf_counter()
        pa = asyncio.run(ap.process_audio(data))
        path, _ = SC._prepare_audio_for_chirpkit(SC.__new__(SC), pa)
        runs.append(time.perf_counter() - s)
    os.replace(path, prepared)
    print("MEASURE " + json.dumps({"stage": stage, "seconds_first": runs[0], "seconds_warm": runs[1], "peak_mb": rss(),
                                   "peak_mb_before": base, "analysed_seconds": len(pa.raw_waveform) / pa.raw_sample_rate,
                                   "uploaded_duration": pa.metadata.get("uploaded_duration"),
                                   "analysis_capped": pa.metadata.get("analysis_capped")}))
else:
    import chirpkit
    c = chirpkit.InsectClassifier(auto_download=True)
    c.enable_enrichment = False
    assert c.load_model()
    loaded = rss()
    s = time.perf_counter()
    r = c.predict(prepared)
    print("MEASURE " + json.dumps({"stage": stage, "backbone": os.environ.get("CHIRPKIT_BACKBONE"),
                                   "seconds": time.perf_counter() - s, "peak_mb_after_load": loaded,
                                   "peak_mb": rss(), "success": r.get("success")}))
