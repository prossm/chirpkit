#!/usr/bin/env python3
"""Send the phone-style clips (make_phone_clips.sh) to a SoundCurious API and compare with the
answers ChirpKit gave locally for the same files.

    python phone_clips_api.py <clips dir> <url> [reference json] [output json]

Reference defaults to format_check_results.json (model 7.0); output to phone_clips_staging.json."""
import json
import mimetypes
import sys
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
clips, url = Path(sys.argv[1]), sys.argv[2].rstrip("/")
REF = sys.argv[3] if len(sys.argv) > 3 else "format_check_results.json"
OUT = sys.argv[4] if len(sys.argv) > 4 else "phone_clips_staging.json"
local = {(r["file"], r["format"]): r for r in json.loads((HERE / REF).read_text())["rows"]}
mime = {".m4a": "audio/mp4", ".caf": "audio/x-caf", ".webm": "audio/webm", ".3gp": "audio/3gpp",
        ".mp3": "audio/mpeg", ".ogg": "audio/ogg", ".flac": "audio/flac", ".wav": "audio/wav"}
rows = []
for f in sorted(clips.glob("*__*.*")):
    stem, fmt = f.name.split("__")
    r = requests.post(f"{url}/api/classify", timeout=300, files={"audio": (f.name, f.open("rb"), mime[f.suffix])})
    got = r.json()["insect"]["classification"].get("species") if r.ok else f"HTTP {r.status_code}: {r.text[:120]}"
    ref = local[(stem, fmt)]
    rows.append({"file": stem, "format": fmt, "staging": got, "local_direct": ref["direct"],
                 "local_via_soundcurious": ref["via_soundcurious"], "original_answer": ref["original_answer"]})
same = sum(r["staging"] == r["local_via_soundcurious"] for r in rows)
fails = sum(str(r["staging"]).startswith("HTTP") for r in rows)
out = {"clips": len(rows), "same_as_local_soundcurious_pipeline": same, "http_failures": fails, "rows": rows}
(HERE / OUT).write_text(json.dumps(out, indent=1, ensure_ascii=False))
print(json.dumps({k: v for k, v in out.items() if k != "rows"}))
for r in rows:
    if r["staging"] != r["local_via_soundcurious"]:
        print("DIFF", r)
