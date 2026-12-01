# Hyperbolic head experiment for ChirpKit

This tests whether swapping ChirpKit's last layer for a hyperbolic head helps, compared with a flat head of the same size. Along the way it measures two other things: whether backing off to genus or family cuts confident mistakes, and how many errors come from the same species having two labels.

## The short version

- **Run it on your laptop.** You don't need Kaggle or Runpod. The slow part, extracting BirdNET embeddings (10.2 hours), is already done, and the results are saved in your repo. What's left is training small networks on 1,024-number vectors. The full run took 3 minutes on a 2-core test machine with stand-in data, and real data should take a similar few minutes.
- **You don't need the audio.** From the hard drive you only need one small file, `xenocanto_metadata.json`, which lists the xeno-canto recording ID behind each English name. It's in `data/raw/xenocanto/audio/` in whichever copy of the repo ran the downloads.
- **You might also need the embeddings from the drive**, but only if `git lfs pull` doesn't get them (see step 0).

## Step 0. Set up (about 5 minutes)

From your local ChirpKit clone, with its Python environment active:

```bash
git pull
git lfs install
git lfs pull --include="data/embeddings/combined/*"
ls -lh data/embeddings/combined/
```

`X_train_embeddings.npy` should be about 69 MB. If it's only 133 bytes, LFS didn't download it, so copy `data/embeddings/combined/` from the hard drive instead.

Check that the released models are there:

```bash
ls models/trained/chirpkit-ensemble/
```

If `ensemble_model_1.pth` is missing:

```bash
curl -L -o ens.zip https://github.com/prossm/chirpkit/releases/download/v0.2.0/chirpkit-ensemble.zip
unzip ens.zip -d models/trained/
```

Put the experiment files in the repo:

```bash
mkdir -p experiments/hyperbolic
# copy lorentzkit.py, build_taxonomy.py, compare_heads.py, and HOWTO.md into it
```

There's nothing new to install. The scripts use torch and numpy, which ChirpKit already depends on, plus the standard library.

## Step 1. Build the taxonomy (about 10 minutes, mostly checking)

```bash
python experiments/hyperbolic/fetch_xc_names.py \
  --xc-metadata "/Volumes/YOUR_DRIVE/path/to/data/raw/xenocanto/audio/xenocanto_metadata.json"
python experiments/hyperbolic/build_taxonomy.py \
  --xc-metadata experiments/hyperbolic/xc_names.json \
  --manual experiments/hyperbolic/manual_names.csv
```

The first command is needed because the `xenocanto_metadata.json` on disk was rebuilt from filenames by `scripts/rebuild_xenocanto_metadata.py`, which copies the English name into `scientific_name`. So it can't map names on its own. `fetch_xc_names.py` takes 12 recording IDs per English label, reads the scientific name from each recording's page title on xeno-canto.org (about 1,000 requests at one per second, cached in `xc_page_cache.json`), and writes `xc_names.json` in the same format. Labels whose recordings disagree are left out and printed for a decision. Two did ("Eisentraut's Bow-winged grasshopper" and "Macedonian Bright Bush-cricket"); their choices are in `manual_names.csv`.

Don't use `data/xenocanto_species_mapping.json` or `data/processed/xenocanto/processed_files.csv` for this. Their names are hand-made or pattern-guessed. For example, they map "Italian Bow-winged Grasshopper" to *Chorthippus italicus*, but xeno-canto lists *Chorthippus rubratibialis*.

This writes `experiments/hyperbolic/taxonomy.csv`, with an order, family, and genus for every one of the 231 labels. It makes about 300 requests to GBIF's free taxonomy API, which takes a minute or two, and caches them so reruns are instant.

Why this step is needed: 82 of the 231 labels are English names from xeno-canto, such as "Balkan Saw Bush-cricket". `map_xenocanto_names.py` passed them through unchanged rather than converting them, so they've never had scientific names.

When it finishes, it prints two lists:

1. **Species that appear under more than one label.** GBIF already confirms one: "Roesel's Bush-cricket" is *Roeseliana roeselii*, which is also its own class. Going by the names, these four are probably also duplicates of existing classes: Field grasshopper (*Chorthippus brunneus*), Meadow grasshopper (*Pseudochorthippus parallelus*), Common Green grasshopper (*Omocestus viridulus*), and Eisentraut's Bow-winged grasshopper (*Chorthippus eisentrauti*). The script will confirm or rule them out.
2. **Labels to check by hand.** These are anything matched only by common name or not matched at all. For each one, add a row to a `manual_names.csv` file:

```
label,scientific_name
Roesel's Bush-cricket,Roeseliana roeselii
```

Then rerun with `--manual experiments/hyperbolic/manual_names.csv`. For each label, use the scientific name xeno-canto lists for that species.

Without `--xc-metadata` the script still runs, but it falls back to GBIF's common-name search for all 82 English labels, so there's more to check by hand.

## Step 2. Run the comparison (a few minutes per run)

```bash
python experiments/hyperbolic/compare_heads.py --retrain
python experiments/hyperbolic/compare_heads.py --retrain --merge-duplicates
```

**Sanity check first:** line A should report about **77.0%** species accuracy, which is the released model's own number. If it's near 0.4%, the labels and embeddings don't line up, so stop there.

What each variant is:

| Variant | What it is |
|---|---|
| A production | `ensemble_model_1.pth` exactly as released |
| B swap hyperbolic | A's trained layers frozen, only the last layer replaced by a hyperbolic head (8, 16, and 32 dims) |
| C swap flat | Same as B with a flat head of the same size. This is the control. |
| D retrain hyperbolic | Whole network trained from scratch with a hyperbolic head |
| E retrain softmax | Whole network trained from scratch with your production recipe |

Results print as a table and save to `experiments/hyperbolic/results.json`.

## Step 3. Read the results

- **Does hyperbolic earn its place?** Only if B beats C at the same size, especially at 8 dims, or on genus and family accuracy, or on the backoff column. If B and C are about equal, the geometry doesn't help with BirdNET features, and that's still a useful answer.
- **The backoff column** shows how many exact-species answers each model gives while keeping wrong answers at or under 5%. Everything else either backs off to a coarser answer that's still right, like "Barbitistes" or "Tettigoniidae", or gives no answer. Compare it with A's plain species accuracy. Backoff needs no retraining: the script adds up species probabilities by genus, family, and order, so it works with the production model as it is.
- **The duplicates line** counts how many of the production model's errors are just two names for one species. If `--merge-duplicates` raises A noticeably, merging those labels in the next training run is free accuracy.
- **Single models vs the ensemble:** everything here compares single models (77%). The 7-model ensemble adds about 2.5 points on top, and it would do the same for any of these variants.

## If you'd rather run it on Kaggle

You already have the embeddings uploaded there as `chirpkit-birdnet-embeddings`. Add the three `.py` files and `taxonomy.csv` to a notebook, plus `ensemble_model_1.pth`, and point `--embeddings`, `--checkpoint`, and `--taxonomy` at their paths. A CPU notebook is enough. Build the taxonomy on your laptop first, though, because it needs the xeno-canto file and internet access.

## Files

- `lorentzkit.py`: the hyperbolic geometry and heads
- `build_taxonomy.py`: labels to order, family, and genus via GBIF, plus duplicate detection
- `compare_heads.py`: the experiment
- `fetch_xc_names.py`: scientific names for the English labels, read from xeno-canto recording pages
- `xc_names.json`, `manual_names.csv`, `taxonomy.csv`: the inputs and output of step 1
- `results.json`, `results_merged.json`, `run_separate.log`, `run_merged.log`: the two step 2 runs (December 2026)
