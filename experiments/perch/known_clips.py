#!/usr/bin/env python3
"""Send a fixed set of known validation clips to a SoundCurious API and save its answers.
Used to check the BirdNET rollback still answers the same after the model volume changes.
    python known_clips.py <url> <out.json> [--compare earlier.json]"""
import csv
import json
import sys
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]
rows = list(csv.DictReader(open(ROOT / "experiments/perch/parity_sample.csv")))
clips = rows[::38][:8]
url, out = sys.argv[1].rstrip("/"), Path(sys.argv[2])
res = []
for r in clips:
    p = ROOT / "data/raw" / r["path"]
    c = requests.post(f"{url}/api/classify", timeout=300,
                      files={"audio": (p.name, p.open("rb"), "audio/mpeg" if p.suffix == ".mp3" else "audio/wav")}).json()
    k = c["insect"]["classification"]
    res.append({"path": r["path"], "truth": r["label"], "species": k.get("species"),
                "confidence": round(k.get("confidence", 0), 4), "model_label": k.get("model_label")})
out.write_text(json.dumps(res, indent=1, ensure_ascii=False))
for x in res:
    print(f"{x['truth'][:28]:28} -> {str(x['species'])[:34]:34} {x['confidence']:.3f}  {x['model_label']}")
if "--compare" in sys.argv:
    old = json.loads(Path(sys.argv[sys.argv.index("--compare") + 1]).read_text())
    same = [a["species"] == b["species"] for a, b in zip(old, res)]
    drift = max(abs(a["confidence"] - b["confidence"]) for a, b in zip(old, res))
    print(f"same species as before: {sum(same)} of {len(same)}; largest confidence change {drift:.4f}")
