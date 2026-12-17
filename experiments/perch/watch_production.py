#!/usr/bin/env python3
"""
Watch SoundCurious production for a while after the Perch switch.
- streams `disco logs` to monitor/prod_logs.txt (restarting the stream if it drops)
- every 5 minutes: /api/ready and /api/health
- every 30 minutes: one known clip through /api/classify (answer, confidence, seconds)
- every 30 minutes: the deployment list, to spot restarts or redeploys
Writes monitor/checks.jsonl. Usage: watch_production.py <hours> <out dir>
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import requests

HOURS, OUT = float(sys.argv[1]), Path(sys.argv[2])
URL, DISCO = "https://www.soundcurious.com", ["disco", "--disco", "disco.soundcurious.com"]
CLIP = Path(__file__).resolve().parents[2] / "data/raw/xenocanto/audio/XC850379_La_Greca's_Slender_Bush-cricket_Italy.mp3"
OUT.mkdir(parents=True, exist_ok=True)
logf = (OUT / "prod_logs.txt").open("ab")
checks = (OUT / "checks.jsonl").open("a")
end = time.time() + HOURS * 3600


def stream():
    return subprocess.Popen(["disco", "logs", "--disco", "disco.soundcurious.com", "--project", "soundcurious-prod"],
                            stdout=logf, stderr=subprocess.STDOUT)


def record(kind, **kw):
    checks.write(json.dumps({"t": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "kind": kind, **kw}) + "\n")
    checks.flush()


proc, n = stream(), 0
while time.time() < end:
    if proc.poll() is not None:
        record("log_stream_restarted", code=proc.returncode)
        proc = stream()
    for path in ("/api/ready", "/api/health"):
        try:
            r = requests.get(URL + path, timeout=30)
            record(path, status=r.status_code, body=r.text[:200])
        except Exception as e:
            record(path, status=None, error=str(e)[:200])
    if n % 6 == 0:
        try:
            t = time.perf_counter()
            r = requests.post(URL + "/api/classify", timeout=300, files={"audio": (CLIP.name, CLIP.open("rb"), "audio/mpeg")})
            c = r.json()["insect"]["classification"]
            record("known_clip", status=r.status_code, seconds=round(time.perf_counter() - t, 2),
                   species=c.get("species"), confidence=c.get("confidence"), model=c.get("model_label"))
        except Exception as e:
            record("known_clip", status=None, error=str(e)[:200])
        d = subprocess.run(["disco", "deploy:list", "--disco", "disco.soundcurious.com", "--project", "soundcurious-prod"],
                           capture_output=True, text=True)
        record("deployments", latest=[l for l in (d.stdout + d.stderr).splitlines() if l.startswith("20")][:2])
    n += 1
    time.sleep(300)
proc.terminate()
record("done")
