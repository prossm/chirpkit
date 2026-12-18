#!/usr/bin/env python3
"""
Metadata only, no audio: the 2026 iNaturalist candidates from inat2026_count.py (research grade,
with sound, uploaded on or after 2026-01-01, not in training), with observer, sound files, and
licences, to plan a fair test.

Observers are compared with every person in the training data (grouped_split.csv recordist keys:
xeno-canto names, iNaturalist logins and names, and InsectSet459 contributors) after removing
accents, case, spaces, and punctuation, as in build_split.py. One request per second.
Writes experiments/split/inat2026_obs.json (git-ignored: names and places) and inat2026_plan.json.
"""
import csv
import json
import re
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "experiments/split"
UA = {"User-Agent": "chirpkit-eval/0.1"}
cnt = json.loads((HERE / "inat2026_count.json").read_text())
train_obs = {m.group(1) for r in csv.DictReader(open(ROOT / "data/manifests/combined_manifest.csv"))
             if (m := re.search(r"_IN(\d+)_", r["path"]))}


def norm(s):
    s = unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]", "", s)


people = {r["recordist_key"] for r in csv.DictReader(open(HERE / "grouped_split.csv")) if r["recordist_key"]}
meta = json.loads((HERE / "group_meta.json").read_text())
for v in meta["inat"].values():
    if v:
        people |= {norm(v["login"]), norm(v["name"])} - {""}

f = HERE / "inat2026_obs.json"
obs = json.loads(f.read_text()) if f.exists() else {}
for c, v in cnt["species"].items():
    if not v["not_in_training"] or any(o["class"] == c for o in obs.values()):
        continue
    page = 1
    while True:
        for a in range(4):
            try:
                r = requests.get("https://api.inaturalist.org/v1/observations", headers=UA, timeout=60,
                                 params={"taxon_id": v["taxon_id"], "sounds": "true", "quality_grade": "research",
                                         "created_d1": "2026-01-01", "per_page": 200, "page": page})
                if r.ok:
                    break
            except Exception:
                pass
            time.sleep(5 * (a + 1))
        j = r.json()
        for o in j["results"]:
            if str(o["id"]) in train_obs:
                continue
            u = o.get("user") or {}
            snd = o.get("sounds") or []
            obs[str(o["id"])] = {
                "class": c, "inat_taxon": (o.get("taxon") or {}).get("name"), "login": u.get("login"), "name": u.get("name"),
                "observed_on": o.get("observed_on"), "created_at": (o.get("created_at") or "")[:10],
                "obs_license": o.get("license_code"), "place": o.get("place_guess"), "obscured": bool(o.get("obscured")),
                "sounds": [{"id": s.get("id"), "license": s.get("license_code"),
                            "ext": (s.get("file_url") or "").split("?")[0].rsplit(".", 1)[-1].lower(),
                            "content_type": s.get("file_content_type")} for s in snd]}
        time.sleep(1)
        if page * 200 >= j["total_results"] or not j["results"]:
            break
        page += 1
    f.write_text(json.dumps(obs, ensure_ascii=False))
print(f"{len(obs)} observations listed")

tax = {r["label"]: r for r in csv.DictReader(open(ROOT / "experiments/perch/taxonomy_252.csv"))}
fam = lambda c: (tax.get(c) or {}).get("family", "?")  # noqa: E731
seen = lambda o: bool({norm(o["login"]), norm(o["name"])} & people)  # noqa: E731
by_sp = Counter(o["class"] for o in obs.values())
new_obs = [o for o in obs.values() if not seen(o)]
lic = Counter((o["sounds"][0]["license"] or "none (all rights reserved)") if o["sounds"] else "no sound" for o in obs.values())
ext = Counter(s["ext"] for o in obs.values() for s in o["sounds"][:1])
plan = {
    "observations": len(obs), "observers": len({o["login"] for o in obs.values()}),
    "observers_in_training": len({o["login"] for o in obs.values() if seen(o)}),
    "observations_by_observers_in_training": len(obs) - len(new_obs),
    "observations_by_new_observers": len(new_obs), "new_observers": len({o["login"] for o in new_obs}),
    "species": len(by_sp), "species_with_new_observers": len({o["class"] for o in new_obs}),
    "sounds_per_observation": Counter(len(o["sounds"]) for o in obs.values()).most_common(5),
    "first_sound_licence": dict(lic), "first_sound_format": dict(ext),
    "by_family": dict(Counter(fam(o["class"]) for o in obs.values()).most_common()),
    "by_family_new_observers": dict(Counter(fam(o["class"]) for o in new_obs).most_common()),
    "top_species": by_sp.most_common(15),
    "capped_sizes": {f"cap {k}": sum(min(v, k) for v in Counter(o["class"] for o in new_obs).values()) for k in (10, 20, 30, 50)},
    "species_with_5plus_new_observer_obs": sum(v >= 5 for v in Counter(o["class"] for o in new_obs).values()),
    "taxon_differs": sorted({(o["class"], o["inat_taxon"]) for o in obs.values() if o["inat_taxon"] and o["inat_taxon"] != " ".join(o["class"].split()[:2])}),
}
(HERE / "inat2026_plan.json").write_text(json.dumps(plan, indent=1, ensure_ascii=False))
print(json.dumps(plan, indent=1, ensure_ascii=False))
