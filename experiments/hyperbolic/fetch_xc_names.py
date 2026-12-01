#!/usr/bin/env python3
"""
Recover xeno-canto's scientific names for ChirpKit's English-name labels.

Why: the xenocanto_metadata.json on disk was rebuilt from filenames by
scripts/rebuild_xenocanto_metadata.py, which copies the English name into
'scientific_name'. So it can't map English labels to species. Each record still
has its xeno-canto recording ID, and the recording page's title reads
"XC<id> - <English name> - <Genus species> - <sound type> :: xeno-canto".

For every label that appears in the metadata, this fetches up to --per-label
recording pages and records the scientific name xeno-canto gives. Labels whose
recordings disagree are reported. Output is a JSON list in the same shape as
xenocanto_metadata.json, so it plugs straight into build_taxonomy.py:

    python experiments/hyperbolic/fetch_xc_names.py \
        --xc-metadata /path/to/data/raw/xenocanto/audio/xenocanto_metadata.json
    python experiments/hyperbolic/build_taxonomy.py \
        --xc-metadata experiments/hyperbolic/xc_names.json

Standard library only. Responses are cached in xc_page_cache.json.
"""
from __future__ import annotations

import argparse
import json
import re
import time
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
TITLE = re.compile(r"<title>\s*XC\d+\s+-\s+(.*?)\s+-\s+([A-Z][a-z]+ [a-z][a-z-]+(?: [a-z][a-z-]+)?)\s+(?:-|::)")


def norm(name: str) -> str:
    name = name.replace("’", "'").replace("‘", "'").replace("_", " ")
    return re.sub(r"\s+", " ", name).strip().lower()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--xc-metadata", type=Path, required=True)
    p.add_argument("--metadata", type=Path, default=Path("data/embeddings/combined/metadata.json"))
    p.add_argument("--per-label", type=int, default=12)
    p.add_argument("--out", type=Path, default=HERE / "xc_names.json")
    p.add_argument("--cache", type=Path, default=HERE / "xc_page_cache.json")
    p.add_argument("--pause", type=float, default=1.0)
    args = p.parse_args()

    labels = json.loads(args.metadata.read_text())["species"]
    wanted = {norm(lab): lab for lab in labels}
    ids = defaultdict(list)
    for rec in json.loads(args.xc_metadata.read_text()):
        key = norm(rec.get("species", ""))
        if key in wanted and rec.get("xc_id"):
            ids[key].append(rec["xc_id"])

    cache = json.loads(args.cache.read_text()) if args.cache.exists() else {}
    out, problems = [], []
    for n, (key, xc_ids) in enumerate(sorted(ids.items()), 1):
        names = Counter()
        for xc_id in sorted(xc_ids, key=int, reverse=True)[:args.per_label]:
            if xc_id not in cache:
                req = urllib.request.Request(f"https://xeno-canto.org/{xc_id}",
                                             headers={"User-Agent": "taxonomy-lookup/0.1"})
                try:
                    with urllib.request.urlopen(req, timeout=30) as r:
                        html = r.read().decode("utf-8", "replace")
                    m = TITLE.search(html)
                    cache[xc_id] = {"english": m.group(1), "scientific": m.group(2)} if m else None
                except Exception as e:  # leave it uncached so a rerun retries
                    print(f"\n  XC{xc_id}: {e}")
                    continue
                args.cache.write_text(json.dumps(cache, indent=1))
                time.sleep(args.pause)
            if cache[xc_id]:
                names[cache[xc_id]["scientific"]] += 1
        print(f"\r  {n}/{len(ids)} labels", end="", flush=True)
        label = wanted[key]
        if len(names) != 1:
            problems.append((label, dict(names)))
            continue
        sci = next(iter(names))
        out.append({"species": label, "scientific_name": sci, "xc_ids": sorted(xc_ids, key=int)[-args.per_label:]})
    print()
    args.out.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(f"Wrote {args.out}: {len(out)} labels with one consistent scientific name")
    for label, names in problems:
        print(f"  CHECK {label!r}: {names or 'no name found'}")


if __name__ == "__main__":
    main()
