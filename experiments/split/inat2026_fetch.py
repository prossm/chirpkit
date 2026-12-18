#!/usr/bin/env python3
"""
Build and download the iNaturalist 2026 sets (approved Dec 17, 2026).

Candidates: research grade, with sound, uploaded on or after 2026-01-01, observation not in the
training data, for the 252 classes. iNaturalist names are mapped to our classes: subspecies count
as their species, and these differ on iNaturalist: Meimuna opalifera = Sinfonia opalifera, Odontura
= Odonturella, Platypleura kaempferi = Planopleura kaempferi, Magicicada cassini = M. cassinii,
Pomponia yayeyamana = Trombonia yayeyamana. Only the first sound of each observation, and only
sounds with a Creative Commons licence (no 'all rights reserved').

Sets (observer compared with every person in the training data, as in build_split.py):
  test  observer NOT in training. Test-only, scored once at the end; nothing is tuned on it.
        balanced (primary): at most 30 per species and 3 per observer per species, chosen with a
        fixed seed (0) here, before anything is scored. All of them: secondary.
  dev   observer already in training. Like the 1,285 xeno-canto recordings: may be used to check
        cut-offs, and that use is always stated.

Outputs:
  data/raw/inat2026/manifest.csv   everything, including observer and coordinates (git-ignored)
  data/raw/inat2026/audio/         the sound files (git-ignored, never redistributed)
  data/manifests/inat2026_manifest.csv  IDs, class, licence, format, set, balanced (no names, no places)
Downloads: one request per second and at most 4.5 GB per hour (iNaturalist asks for under 5 GB per
hour and 24 GB per day); resumable; generic User-Agent.
"""
import csv
import json
import random
import re
import time
import unicodedata
from collections import Counter
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "experiments/split"
RAW = ROOT / "data/raw/inat2026"
AUD = RAW / "audio"
AUD.mkdir(parents=True, exist_ok=True)
UA = {"User-Agent": "chirpkit-eval/0.1"}
API = "https://api.inaturalist.org/v1"
classes = json.loads((ROOT / "experiments/labels/class_list.json").read_text())["classes"]
cnt = json.loads((HERE / "inat2026_count.json").read_text())["species"]
FIX = {"Magicicada cassini": "Magicicada cassinii", "Pomponia yayeyamana": "Trombonia yayeyamana"}
train_obs = {m.group(1) for r in csv.DictReader(open(ROOT / "data/manifests/combined_manifest.csv"))
             if (m := re.search(r"_IN(\d+)_", r["path"]))}


def norm(s):
    s = unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]", "", s)


people = {r["recordist_key"] for r in csv.DictReader(open(HERE / "grouped_split.csv")) if r["recordist_key"]}
for v in json.loads((HERE / "group_meta.json").read_text())["inat"].values():
    if v:
        people |= {norm(v["login"]), norm(v["name"])} - {""}


def get(path, params):
    for a in range(5):
        try:
            r = requests.get(f"{API}/{path}", params=params, headers=UA, timeout=60)
            if r.ok:
                time.sleep(1)
                return r.json()
        except Exception:
            pass
        time.sleep(5 * (a + 1))
    raise RuntimeError(path)


# ---- 1. list (cached)
cache = RAW / "listing.json"
obs = json.loads(cache.read_text()) if cache.exists() else {}
if not obs:
    for k, c in enumerate(classes):
        tid = (cnt.get(c) or {}).get("taxon_id")
        if c in FIX:
            j = get("taxa", {"q": FIX[c], "rank": "species", "per_page": 10})
            tid = next(t["id"] for t in j["results"] if t["name"] == FIX[c])
        if not tid:
            continue
        page = 1
        while True:
            j = get("observations", {"taxon_id": tid, "sounds": "true", "quality_grade": "research",
                                     "created_d1": "2026-01-01", "per_page": 200, "page": page})
            for o in j["results"]:
                if str(o["id"]) in train_obs or not o.get("sounds"):
                    continue
                u, s = o.get("user") or {}, o["sounds"][0]
                lat, lon = ((o.get("location") or "") + ",").split(",")[:2]
                obs[str(o["id"])] = {
                    "class": c, "inat_taxon": (o.get("taxon") or {}).get("name"), "login": u.get("login"), "name": u.get("name"),
                    "sound_id": s.get("id"), "licence": s.get("license_code") or "", "url": (s.get("file_url") or "").split("?")[0],
                    "lat": lat, "lon": lon, "obscured": bool(o.get("obscured")), "accuracy_m": o.get("positional_accuracy"),
                    "observed_on": o.get("observed_on"), "created": (o.get("created_at") or "")[:10], "place": o.get("place_guess")}
            if page * 200 >= j["total_results"] or not j["results"]:
                break
            page += 1
        if k % 25 == 0:
            print(f"listed {k}/{len(classes)} classes, {len(obs)} observations", flush=True)
    cache.write_text(json.dumps(obs, ensure_ascii=False))

# ---- 2. sets and the balanced selection (fixed seed, before any scoring)
for o in obs.values():
    o["set"] = "dev" if {norm(o["login"]), norm(o["name"])} & people else "test"
    o["ext"] = o["url"].rsplit(".", 1)[-1].lower() if "." in o["url"].rsplit("/", 1)[-1] else ""
keep = {k: o for k, o in obs.items() if o["licence"] and o["url"]}
ids = sorted(k for k, o in keep.items() if o["set"] == "test")
random.Random(0).shuffle(ids)
sp, spo = Counter(), Counter()
for k in ids:
    o = keep[k]
    if sp[o["class"]] < 30 and spo[(o["class"], o["login"])] < 3:
        sp[o["class"]] += 1
        spo[(o["class"], o["login"])] += 1
        o["balanced"] = True
for o in keep.values():
    o.setdefault("balanced", False)
    o["file"] = f"{o['sound_id']}.{o['ext'] or 'bin'}"
order = sorted(keep, key=lambda k: (keep[k]["set"] != "test", not keep[k]["balanced"], int(k)))
cols = ["obs_id", "sound_id", "class", "inat_taxon", "licence", "ext", "set", "balanced", "created", "observed_on",
        "login", "name", "lat", "lon", "obscured", "accuracy_m", "place", "url", "file"]
with open(RAW / "manifest.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols)
    w.writeheader()
    for k in order:
        w.writerow({"obs_id": k, **{c: keep[k].get(c) for c in cols[1:]}})
pub = ["obs_id", "sound_id", "class", "inat_taxon", "licence", "ext", "set", "balanced", "created"]
with open(ROOT / "data/manifests/inat2026_manifest.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=pub + ["observation"])
    w.writeheader()
    for k in order:
        w.writerow({"obs_id": k, **{c: keep[k].get(c) for c in pub[1:]},
                    "observation": f"https://www.inaturalist.org/observations/{k}"})
s = Counter((o["set"], o["balanced"]) for o in keep.values())
print(f"listed {len(obs)}; CC-licensed {len(keep)}: test {s[('test', True)] + s[('test', False)]} "
      f"(balanced {s[('test', True)]}, {len({o['class'] for o in keep.values() if o['balanced']})} species), "
      f"dev {s[('dev', False)]}", flush=True)

# ---- 3. download, resumable, 1 per second, under 4.5 GB per hour
t0, got, nbytes, failed = time.time(), 0, 0, {}
todo = [k for k in order if not (AUD / keep[k]["file"]).exists()]
print(f"{len(todo)} files to download", flush=True)
for n, k in enumerate(todo):
    o = keep[k]
    for a in range(4):
        try:
            r = requests.get(o["url"], headers=UA, timeout=120)
            if r.ok and r.content:
                tmp = AUD / (o["file"] + ".part")
                tmp.write_bytes(r.content)
                tmp.rename(AUD / o["file"])
                got += 1
                nbytes += len(r.content)
                break
            failed[k] = f"HTTP {r.status_code}"
        except Exception as e:
            failed[k] = repr(e)[:200]
        time.sleep(5 * (a + 1))
    else:
        continue
    failed.pop(k, None)
    el = time.time() - t0
    time.sleep(max(1.0, nbytes / (4.5e9 / 3600) - el) if nbytes > 4.5e9 * el / 3600 else 1.0)
    if (n + 1) % 250 == 0:
        print(f"  {n + 1}/{len(todo)} files, {nbytes / 1e9:.2f} GB, {el / 60:.0f} min", flush=True)
(RAW / "failed.json").write_text(json.dumps(failed, indent=1))
print(f"download done: {got} files, {nbytes / 1e9:.2f} GB, failed {len(failed)}", flush=True)
