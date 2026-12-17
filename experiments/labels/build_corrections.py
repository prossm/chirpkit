#!/usr/bin/env python3
"""
Work out the right species for every recording in the manifest, with the evidence.

Why: data/xenocanto_species_mapping.json was hand-written and gives many xeno-canto English
names the wrong scientific name, and those names became training labels.

Evidence, strongest first:
  recording   xeno-canto's page for this exact recording (xc_lookups.json)
  name        every looked-up recording under the same English name is this one species
  insectset   InsectSet459's own filename (its files were labelled correctly)
English names with more than one species need a page lookup for every recording.

Species are compared by GBIF accepted name, so a synonym is never counted as an error.
Writes data/manifests/label_corrections.csv (one row per manifest path) and
corrections_summary.json. The original labels and embeddings are not touched.
"""
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "hyperbolic"))
from build_taxonomy import Gbif, accept_match  # noqa: E402

MIN = 30
# Species kept out of the class list (Patrick, Dec 17, 2026): no training recordings, so
# nothing to learn. Their rows and flags stay in the corrections file so they can return.
NOT_IN_CLASS_LIST = {"Gryllus vocalis": "no training recordings", "Natula pallidula": "no training recordings"}
MAN = Path("data/manifests")


def main():
    rows = list(csv.DictReader((MAN / "combined_manifest.csv").open()))
    look = json.loads((HERE / "xc_lookups.json").read_text())
    mapping = json.loads(Path("data/xenocanto_species_mapping.json").read_text())
    tax = {r["label"]: r for r in csv.DictReader((HERE.parent / "hyperbolic/taxonomy.csv").open())}
    gbif = Gbif(HERE / "gbif_cache.json")

    def key(name):
        m = gbif.match(name)
        if accept_match(m, name) and m.get("speciesKey"):
            return m["speciesKey"], m["species"]
        return name, name

    def english(r):
        return " ".join(Path(r["path"]).stem.split("_")[1:-1])

    votes = defaultdict(Counter)
    for r in rows:
        if r["source"] == "xenocanto" and look.get(r["xc_id"], {}).get("sci"):
            votes[english(r)][look[r["xc_id"]]["sci"]] += 1

    unresolved, fixes = [], []
    for r in rows:
        if r["source"] == "insectset459":
            r["name"], r["evidence"], r["evidence_detail"] = r["label"], "insectset", "InsectSet459 filename"
            r["kind"] = "ok"
        else:
            en, v = english(r), votes[english(r)]
            r["english"] = en
            own = look.get(r["xc_id"], {}).get("sci")
            if own:
                r["name"], r["evidence"], r["evidence_detail"] = own, "recording", f"xeno-canto.org/{r['xc_id']}"
            elif len(v) == 1:
                r["name"] = next(iter(v))
                r["evidence"], r["evidence_detail"] = "name", f"{sum(v.values())} of {sum(v.values())} looked-up recordings named '{en}'"
            else:
                unresolved.append((en, r["xc_id"], dict(v)))
                r["name"], r["evidence"], r["evidence_detail"] = r["label"], "unresolved", str(dict(v))
            r["kind"] = "english" if mapping.get(en, {}).get("mapping_type") == "pattern_mapping" else "mapped"
        r["key"], r["accepted"] = key(r["name"])

    # one display name per species: InsectSet459's name, else xeno-canto's most common
    names = defaultdict(Counter)
    for r in rows:
        names[r["key"]][r["name"]] += 1000 if r["source"] == "insectset459" else 1
    show = {k: c.most_common(1)[0][0] for k, c in names.items()}
    for r in rows:
        r["corrected_label"] = show[r["key"]]
        if r["kind"] == "mapped":
            same = r["label"] == r["name"] or key(r["label"])[0] == r["key"]
            r["change"] = ("none" if r["label"] == r["corrected_label"] else "synonym") if same else "wrong_species"
        elif r["kind"] == "english":
            listed = tax[r["label"]]["scientific_name"]
            r["change"] = "english_name" if key(listed)[0] == r["key"] else "wrong_species"
            if r["label"].endswith(" species") and r["name"].split()[0] == r["label"].split()[0]:
                r["change"] = "genus_label"  # 'Gryllus species' was right, just not specific
        else:
            r["change"] = "none" if r["label"] == r["corrected_label"] else "synonym"

    n = Counter(r["corrected_label"] for r in rows)
    for r in rows:
        r["species_recordings"] = n[r["corrected_label"]]  # below MIN is flagged, never dropped here
        r["in_class_list"] = int(r["corrected_label"] not in NOT_IN_CLASS_LIST)

    # the same recording in both sources, named differently
    ids = defaultdict(dict)
    for r in rows:
        if r["xc_id"]:
            ids[r["xc_id"]][r["source"]] = r
    clash = [(x, d["insectset459"]["corrected_label"], d["xenocanto"]["corrected_label"], d["xenocanto"]["evidence"])
             for x, d in ids.items() if len(d) == 2 and d["insectset459"]["key"] != d["xenocanto"]["key"]]

    # group the wrong labels
    by = defaultdict(list)
    for r in rows:
        by[r["label"]].append(r)
    where = defaultdict(set)
    for r in rows:
        where[r["key"]].add(r["label"])
    groups = {"only_misnamed": [], "new_duplicate": [], "mixed": []}
    for lab, rs in sorted(by.items()):
        bad = [r for r in rs if r["change"] == "wrong_species"]
        if not bad:
            continue
        sp = Counter(r["corrected_label"] for r in rs)
        if len(sp) > 1:
            g = "mixed"
        elif where[rs[0]["key"]] - {lab}:
            g = "new_duplicate"
        else:
            g = "only_misnamed"
        groups[g].append({"label": lab, "recordings": len(rs), "corrections": len(bad), "species": dict(sp.most_common()),
                          "also_labelled": sorted(where[rs[0]["key"]] - {lab}) if g != "mixed" else []})

    cols = ["path", "xc_id", "split", "row", "label", "corrected_label", "gbif_accepted", "change",
            "evidence", "evidence_detail", "species_recordings", "in_class_list"]
    with (MAN / "label_corrections.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["path", "xc_id", "split", "row", "original_label"] + cols[5:])
        for r in rows:
            r["gbif_accepted"] = r["accepted"]
            w.writerow([r[c] for c in cols])

    lumped = {show[k]: dict(c) for k, c in names.items() if len(c) > 1}
    small = {k: v for k, v in sorted(n.items(), key=lambda x: -x[1]) if v < MIN}
    summary = {
        "recordings": len(rows), "changes": dict(Counter(r["change"] for r in rows)),
        "evidence_for_wrong_species": dict(Counter(r["evidence"] for r in rows if r["change"] == "wrong_species")),
        "groups": {g: {"labels": len(v), "recordings": sum(x["recordings"] for x in v),
                       "corrections": sum(x["corrections"] for x in v), "detail": v} for g, v in groups.items()},
        "classes_before": len(by), "classes_after": len(n), "classes_at_or_above_minimum": sum(v >= MIN for v in n.values()),
        "below_minimum": {k: {"recordings": v, "train": sum(r["split"] == "train" for r in rows if r["corrected_label"] == k),
                              "val": sum(r["split"] == "val" for r in rows if r["corrected_label"] == k),
                              "was_labelled": dict(Counter(r["label"] for r in rows if r["corrected_label"] == k))}
                          for k, v in small.items()}, "recordings_below_minimum": sum(small.values()),
        "names_treated_as_one_species": lumped, "mixed_english_names": {k: dict(v) for k, v in votes.items() if len(v) > 1},
        "unresolved": unresolved, "sources_disagree": clash,
        "rubratibialis_split": dict(Counter(r["split"] for r in rows if r["corrected_label"] == "Chorthippus rubratibialis")),
        "not_found_in_gbif": sorted({r["name"] for r in rows if r["key"] == r["name"]}),
    }
    classes = sorted({r["corrected_label"] for r in rows if r["in_class_list"]})
    (HERE / "class_list.json").write_text(json.dumps({
        "decided": "2026-12-17: every corrected species is its own class, including those under the 30-recording "
                   "minimum (not grouped by genus); no 'Gryllus species' catch-all",
        "left_out": NOT_IN_CLASS_LIST, "n_classes": len(classes), "classes": classes}, indent=1, ensure_ascii=False))
    summary["class_list"] = {"n_classes": len(classes), "left_out": NOT_IN_CLASS_LIST,
                             "rows_left_out": sum(not r["in_class_list"] for r in rows)}
    (HERE / "corrections_summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    print(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
