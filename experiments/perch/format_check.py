#!/usr/bin/env python3
"""
Does the Perch path decode every format SoundCurious receives, and give the same answer?

  decode   (run in SoundCurious's environment) push each clip through SoundCurious's own upload
           pipeline, AudioProcessor then _prepare_audio_for_chirpkit, and save the 48 kHz WAV it
           hands to ChirpKit
  classify (run in ChirpKit's environment, CHIRPKIT_BACKBONE=perch) classify each clip twice:
           decoded by ChirpKit itself, and the SoundCurious WAV; compare with the original file

    python format_check.py decode   <clips dir> <soundcurious repo>
    python format_check.py classify <clips dir> <sources.txt>
"""
import asyncio
import json
import sys
from pathlib import Path


def decode(clips, repo):
    sys.path.insert(0, str(Path(repo) / "python_backend"))
    from services.audio_processor import AudioProcessor
    from services.insect_classifier import InsectClassifier as SC
    ap, out = AudioProcessor(), Path(clips) / "soundcurious_wav"
    out.mkdir(exist_ok=True)
    res = {}
    for f in sorted(Path(clips).iterdir()):
        if f.is_dir() or f.name == "sources.txt":
            continue
        try:
            pa = asyncio.run(ap.process_audio(f.read_bytes()))
            tmp, _ = SC._prepare_audio_for_chirpkit(SC.__new__(SC), pa)
            Path(tmp).rename(out / (f.name + ".wav"))
            res[f.name] = "ok"
        except Exception as e:
            res[f.name] = f"FAILED: {e}"
    print(json.dumps(res, indent=1))


def classify(clips, sources):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
    import chirpkit
    clf = chirpkit.InsectClassifier(backbone="perch", device="cpu")
    clf.enable_enrichment = False
    assert clf.load_model()
    raw = Path(__file__).resolve().parents[2] / "data/raw"
    src = dict(line.split("\t") for line in Path(sources).read_text().splitlines())
    rows, ok = [], {"direct": 0, "soundcurious": 0}
    for path, truth in src.items():
        stem = Path(path).stem
        orig = clf.predict(str(raw / path))["species"]
        for f in sorted(Path(clips).glob(stem + "__*")):
            fmt = f.name.split("__")[1]
            d = clf.predict(str(f))
            s = clf.predict(str(Path(clips) / "soundcurious_wav" / (f.name + ".wav")))
            row = {"file": stem, "format": fmt, "truth": truth, "original_answer": orig,
                   "direct": d.get("species") if d.get("success") else "FAILED: " + str(d.get("error")),
                   "via_soundcurious": s.get("species") if s.get("success") else "FAILED: " + str(s.get("error"))}
            ok["direct"] += row["direct"] == orig
            ok["soundcurious"] += row["via_soundcurious"] == orig
            rows.append(row)
    print(json.dumps(rows, indent=1, ensure_ascii=False))
    print(json.dumps({"clips": len(rows), "same_answer_as_full_original": ok,
                      "decode_failures": sum("FAILED" in (r["direct"] + r["via_soundcurious"]) for r in rows)}))


if __name__ == "__main__":
    {"decode": decode, "classify": classify}[sys.argv[1]](*sys.argv[2:])
