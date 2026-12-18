#!/usr/bin/env python3
"""
Recordist and site for every recording in the training data (25,140 rows), for a split that keeps
each recordist (and site) on one side.

  xeno-canto rows (source xenocanto, and InsectSet459 files taken from xeno-canto): API v3, one
    query per class (gen + sp, 500 per page), keeping recordist, latitude, longitude, locality, and
    date. One request per second; key read from ~/.config/xeno-canto/api_key, never printed.
  iNaturalist rows (InsectSet459 files named _IN<observation>_): api.inaturalist.org/v1/observations,
    200 IDs per request, one request per second; observer login and name, coordinates, date, and
    whether the location is obscured.
  InsectSet459's own annotation CSV gives a contributor for every InsectSet file, as a fallback.
Output: experiments/split/group_meta.json (metadata only).
"""
import csv
import json
import os
import re
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "experiments/split/group_meta.json"
KEY = open(os.path.expanduser("~/.config/xeno-canto/api_key")).read().strip()
UA = {"User-Agent": "chirpkit-eval/0.1"}
classes = json.loads((ROOT / "experiments/labels/class_list.json").read_text())["classes"]
man = list(csv.DictReader(open(ROOT / "data/manifests/combined_manifest.csv")))
meta = json.loads(OUT.read_text()) if OUT.exists() else {"xc": {}, "inat": {}, "errors": []}


def get(url, params, attempts=4):
    for a in range(attempts):
        try:
            r = requests.get(url, params=params, headers=UA, timeout=60)
            if r.ok:
                return r.json()
        except Exception:
            pass
        time.sleep(5 * (a + 1))
    raise RuntimeError(url.split("?")[0] + " " + str(params.get("query", ""))[:80])


# ---- xeno-canto
need_xc = {r["xc_id"] for r in man if r["xc_id"]}
if not meta["xc"]:
    for k, c in enumerate(classes):
        gen, sp = c.split()[:2]
        page, pages = 1, 1
        while page <= pages:
            try:
                j = get("https://xeno-canto.org/api/3/recordings",
                        {"query": f"gen:{gen} sp:{sp}", "page": page, "key": KEY, "per_page": 500})
            except RuntimeError as e:
                meta["errors"].append(str(e))
                break
            pages = int(j.get("numPages", 1))
            for r in j.get("recordings", []):
                if r["id"] in need_xc:
                    meta["xc"][r["id"]] = {"rec": r.get("rec"), "lat": r.get("lat"), "lon": r.get("lon") or r.get("lng"),
                                           "loc": r.get("loc"), "cnt": r.get("cnt"), "date": r.get("date")}
            page += 1
            time.sleep(1)
        if k % 25 == 0:
            print(f"xeno-canto {k}/{len(classes)} classes, {len(meta['xc'])} of {len(need_xc)} IDs", flush=True)
    OUT.write_text(json.dumps(meta, ensure_ascii=False))
print(f"xeno-canto: {len(meta['xc'])} of {len(need_xc)} IDs found", flush=True)

# ---- iNaturalist
obs = sorted({m.group(1) for r in man if (m := re.search(r"_IN(\d+)_", r["path"]))})
todo = [o for o in obs if o not in meta["inat"]]
for k in range(0, len(todo), 200):
    ids = todo[k:k + 200]
    try:
        j = get("https://api.inaturalist.org/v1/observations", {"id": ",".join(ids), "per_page": 200})
    except RuntimeError as e:
        meta["errors"].append(str(e))
        continue
    for o in j.get("results", []):
        u = o.get("user") or {}
        loc = (o.get("location") or ",").split(",")
        meta["inat"][str(o["id"])] = {"login": u.get("login"), "name": u.get("name"),
                                      "lat": loc[0] or None, "lon": loc[1] if len(loc) > 1 else None,
                                      "obscured": bool(o.get("obscured")), "place": o.get("place_guess"),
                                      "date": o.get("observed_on")}
    for i in ids:
        meta["inat"].setdefault(i, None)  # not returned (deleted or private)
    if (k // 200) % 10 == 0:
        print(f"iNaturalist {k + len(ids)}/{len(todo)}", flush=True)
        OUT.write_text(json.dumps(meta, ensure_ascii=False))
    time.sleep(1)
OUT.write_text(json.dumps(meta, ensure_ascii=False))
print(f"iNaturalist: {sum(v is not None for v in meta['inat'].values())} of {len(obs)} observations found; "
      f"errors {len(meta['errors'])}")
