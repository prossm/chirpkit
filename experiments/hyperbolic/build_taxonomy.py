#!/usr/bin/env python3
"""
Build taxonomy.csv for ChirpKit's classes: order, family, and genus for every label.

ChirpKit's 231 labels are a mix of scientific names (from InsectSet459) and English
names (from xeno-canto). This script turns every label into a scientific name, then
asks GBIF's free taxonomy API for its order, family, and genus.

How each label is resolved, in order:
  1. manual_names.csv, if you pass one (label,scientific_name)
  2. xeno-canto: the English name looked up in xenocanto_metadata.json, which
     scripts/download_xenocanto.py saved next to the audio
  3. GBIF name match, treating the label itself as a scientific name
  4. GBIF vernacular (common name) search, flagged for review

It also flags labels that turn out to be the same species, like
"Roesel's Bush-cricket" and "Roeseliana roeselii".

Usage (from the chirpkit repo root):
    python experiments/hyperbolic/build_taxonomy.py \
        --xc-metadata /path/to/data/raw/xenocanto/audio/xenocanto_metadata.json

Only uses the Python standard library. Responses are cached, so reruns are instant.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
GBIF = "https://api.gbif.org/v1"
BACKBONE = "d7dddbf4-2cf0-4f39-9b2a-bb099caae36c"  # GBIF Backbone Taxonomy dataset
FIELDS = ["label", "scientific_name", "source", "rank", "order", "family", "genus",
          "accepted_species", "species_key", "gbif_match", "gbif_confidence",
          "duplicate_group", "needs_review"]


def norm(name: str) -> str:
    """Normalise names for lookups: case, underscores, curly apostrophes, spaces."""
    name = name.replace("’", "'").replace("‘", "'").replace("_", " ")
    return re.sub(r"\s+", " ", name).strip().lower()


class Gbif:
    def __init__(self, cache_path: Path, pause: float = 0.1):
        self.cache_path, self.pause = cache_path, pause
        self.cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}

    def get(self, path: str, **params) -> dict:
        url = f"{GBIF}/{path}?{urllib.parse.urlencode(params)}"
        if url not in self.cache:
            req = urllib.request.Request(url, headers={"User-Agent": "chirpkit-taxonomy/0.1"})
            for attempt in range(3):
                try:
                    with urllib.request.urlopen(req, timeout=30) as r:
                        self.cache[url] = json.loads(r.read().decode())
                    break
                except Exception as e:  # network hiccup: back off and retry
                    if attempt == 2:
                        raise RuntimeError(f"GBIF request failed: {url}\n{e}")
                    time.sleep(2 * (attempt + 1))
            self.cache_path.write_text(json.dumps(self.cache))
            time.sleep(self.pause)
        return self.cache[url]

    def match(self, name: str) -> dict:
        return self.get("species/match", name=name, kingdom="Animalia", **{"class": "Insecta"})

    def vernacular(self, name: str) -> dict | None:
        res = self.get("species/search", q=name, qField="VERNACULAR", rank="SPECIES",
                       datasetKey=BACKBONE, limit=10)
        hits = [r for r in res.get("results", []) if r.get("class") == "Insecta"]
        hits.sort(key=lambda r: r.get("taxonomicStatus") != "ACCEPTED")
        return hits[0] if hits else None


def accept_match(m: dict, label: str) -> bool:
    """Exact matches only, plus genus-level labels like 'Gryllus species'."""
    if m.get("class") != "Insecta":
        return False
    if m.get("matchType") == "EXACT":
        return True
    genus_label = label.split()[-1].lower() in {"species", "sp", "sp.", "spp", "spp."}
    return m.get("matchType") == "HIGHERRANK" and m.get("rank") == "GENUS" and genus_label


def genus_only_match(m: dict, label: str) -> bool:
    """A binomial GBIF doesn't know as a species (e.g. 'Ephippiger ramburi'), but whose
    genus it does know. Order, family, and genus are still right, so keep the label as
    its own species under that genus. Compares with the genus name GBIF matched, not
    the accepted one, so a genus synonym (Pseudogryllus, now Tafalisca) still counts."""
    words = label.split()
    return (m.get("class") == "Insecta" and m.get("matchType") == "HIGHERRANK"
            and m.get("rank") == "GENUS" and len(words) == 2 and words[0] == m.get("canonicalName"))


def row_from_match(label, sci, source, m, review=False) -> dict:
    return {
        "label": label, "scientific_name": sci, "source": source,
        "rank": m.get("rank", ""), "order": m.get("order", ""), "family": m.get("family", ""),
        "genus": m.get("genus", ""), "accepted_species": m.get("species", ""),
        "species_key": m.get("speciesKey", m.get("usageKey", "")),
        "gbif_match": m.get("matchType", ""), "gbif_confidence": m.get("confidence", ""),
        "duplicate_group": "", "needs_review": "yes" if review else "",
    }


def load_xc_map(path: Path | None) -> dict:
    """English name -> most common scientific name, from xenocanto_metadata.json."""
    if not path:
        return {}
    votes = defaultdict(Counter)
    for rec in json.loads(path.read_text()):
        en, sci = rec.get("species", ""), (rec.get("scientific_name") or "").strip()
        if en and sci:
            votes[norm(en)][sci] += 1
    return {en: c.most_common(1)[0][0] for en, c in votes.items()}


def load_manual(path: Path | None) -> dict:
    if not path:
        return {}
    with path.open() as f:
        return {norm(r["label"]): r["scientific_name"].strip() for r in csv.DictReader(f)
                if r.get("scientific_name", "").strip()}


def resolve(label: str, gbif: Gbif, xc: dict, manual: dict) -> dict:
    key = norm(label)
    if key in manual:
        m = gbif.match(manual[key])
        return row_from_match(label, manual[key], "manual", m, review=not accept_match(m, label))
    if key in xc:
        m = gbif.match(xc[key])
        if accept_match(m, xc[key]):
            return row_from_match(label, xc[key], "xeno-canto", m)
        if genus_only_match(m, xc[key]):
            return row_from_match(label, xc[key], "xeno-canto (genus only in GBIF)", m)
        # xeno-canto's name is authoritative for these labels; don't swap in a
        # common-name guess, just flag it
        return row_from_match(label, xc[key], "xeno-canto (not in GBIF)", m, review=True)
    m = gbif.match(label)
    if accept_match(m, label):
        return row_from_match(label, label, "scientific", m)
    if genus_only_match(m, label):
        return row_from_match(label, label, "scientific (genus only in GBIF)", m)
    v = gbif.vernacular(label)
    if v:
        sci = v.get("species") or v.get("canonicalName", "")
        m = gbif.match(sci)
        if m.get("class") == "Insecta":
            return row_from_match(label, sci, "gbif-common-name", m, review=True)
    empty = {k: "" for k in FIELDS}
    empty.update(label=label, source="unresolved", needs_review="yes")
    return empty


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--metadata", default="data/embeddings/combined/metadata.json",
                   help="metadata.json saved with the embeddings (its 'species' list is the label order)")
    p.add_argument("--xc-metadata", type=Path, default=None,
                   help="xenocanto_metadata.json from your download (data/raw/xenocanto/audio/)")
    p.add_argument("--manual", type=Path, default=None, help="optional CSV: label,scientific_name")
    p.add_argument("--out", type=Path, default=HERE / "taxonomy.csv")
    p.add_argument("--cache", type=Path, default=HERE / "gbif_cache.json")
    args = p.parse_args()

    labels = json.loads(Path(args.metadata).read_text())["species"]
    xc, manual = load_xc_map(args.xc_metadata), load_manual(args.manual)
    if not args.xc_metadata:
        print("Note: no --xc-metadata given, so English names fall back to GBIF's common-name "
              "search (slower to review).", file=sys.stderr)
    gbif = Gbif(args.cache)

    rows = []
    for i, label in enumerate(labels, 1):
        rows.append(resolve(label, gbif, xc, manual))
        print(f"\r  {i}/{len(labels)} resolved", end="", flush=True)
    print()

    # same species under two labels
    groups = defaultdict(list)
    for r in rows:
        if r["species_key"] and r["rank"] in ("SPECIES", "SUBSPECIES"):
            groups[r["species_key"]].append(r)
    dups = [g for g in groups.values() if len(g) > 1]
    for g in dups:
        for r in g:
            r["duplicate_group"] = g[0]["accepted_species"]

    with args.out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)

    src = Counter(r["source"] for r in rows)
    print(f"\nWrote {args.out} ({len(rows)} labels)")
    print("  resolved via: " + ", ".join(f"{k} {v}" for k, v in src.most_common()))
    print(f"  orders: {len({r['order'] for r in rows if r['order']})}, "
          f"families: {len({r['family'] for r in rows if r['family']})}, "
          f"genera: {len({r['genus'] for r in rows if r['genus']})}")
    if dups:
        print(f"\n{len(dups)} species appear under more than one label:")
        for g in dups:
            print(f"  {g[0]['accepted_species']}: " + " | ".join(r["label"] for r in g))
    review = [r for r in rows if r["needs_review"]]
    if review:
        print(f"\n{len(review)} labels to check by hand (fix them in a manual CSV and rerun):")
        for r in review:
            print(f"  {r['label']!r} -> {r['scientific_name'] or '???'} ({r['source']})")


if __name__ == "__main__":
    main()
