# Model card: ChirpKit 7.0

## What it is
A classifier that names the insect species in an audio recording: 252 species of crickets, katydids, grasshoppers, and cicadas. It is 7 small neural networks (1,536 → 512 → 256 → 128 → 252) on embeddings from Google's Perch 2.0 bioacoustics model. Their log-probabilities are averaged.

- **Version:** ChirpKit 0.3.0, model 7.0 (December 2026). Replaces model 6.0 (BirdNET backbone, 231 labels).
- **Input:** any audio file. It is mixed to mono, resampled to 32 kHz, and cut into non-overlapping 5-second windows. A final window under 1 second is dropped unless it is the only one; a short final window is zero-padded. The 1,536-number Perch embedding of each window is averaged.
- **Output:** the top species with confidences, plus genus and family.
- **Precision:** FP32 throughout, as in training.

## Training data
- 17,598 training recordings from InsectSet459 and xeno-canto, the same split as model 6.0 ([data/manifests/combined_manifest.csv](data/manifests/combined_manifest.csv)).
- Species labels corrected in December 2026 from xeno-canto's own recording pages. 4,256 of 25,140 recordings (17%) had been labelled as the wrong species ([experiments/labels/](experiments/labels/)).
- 252 classes. 21 species have fewer than 30 recordings and are kept as their own classes. *Gryllus vocalis* and *Natula pallidula* have no training recordings and are not classes.
- Recipe: AdamW (lr 1e-3, weight decay 1e-4), batch 512, label smoothing 0.1, learning rate halved on plateau, early stopping on validation accuracy (patience 20). Seeds 42, 123, 456, 789, 2024, 3141, and 5678 ([experiments/perch/train_release.py](experiments/perch/train_release.py)).

## Evaluation
7,128 validation recordings: the 7,542 in the validation split, minus 412 that are also in training (the same xeno-canto recording, or identical audio, in both sources) and the 2 of species not in the class list.

| Metric | Model 7.0 (Perch) | BirdNET, same recipe and labels |
|---|---|---|
| Species accuracy, 7-model ensemble | 89.3% | 80.9% |
| Species accuracy, single model (mean of 7) | 87.8% | 77.8% |
| Top-5 accuracy | 97.0% | 93.0% |
| Genus / family / order accuracy | 92.4% / 98.2% / 99.6% | 85.2% / 95.9% / 98.4% |
| Exact species with wrong answers capped at 5% (backing off to genus or family) | 81.4% | 65.8% |
| InsectSet459 / xeno-canto recordings | 87.7% / 90.8% | 79.1% / 82.5% |

## Limitations and caveats
- **Perch may have heard these recordings.** Perch 2.0 trained on xeno-canto and iNaturalist, so some validation recordings may be in its training data, which could flatter both Perch alone and model 7.0. A test on xeno-canto recordings uploaded in 2026 is a planned follow-up.
- **Optimistic in the usual way:** early stopping used the validation set, as for every ChirpKit model.
- **Rare species:** about half the validation recordings of the 21 species under 30 recordings are identified correctly, from 37 recordings. Treat answers for these as tentative.
- **Coverage:** mostly European Orthoptera, plus cicadas and some North American and Asian species. Insects outside the 252 classes, birds, and other sounds will still get one of the 252 answers. Low confidence is the signal to treat an answer with caution.
- **Labels:** checked against xeno-canto's identifications, which are the recordists' and community's, not a specimen check.

## Licences and attribution
- **Perch 2.0 weights:** Copyright Google LLC, Apache License 2.0 (`google/bird-vocalization-classifier`, Perch v2). Used in the PyTorch conversion [perch-v2-pytorch](https://github.com/matijama/perch-v2-pytorch) (Apache 2.0), which changes only the storage format. Licence and NOTICE: [third_party/perch-v2/](third_party/perch-v2/), also included with the model files.
- **Training audio:** InsectSet459 (CC BY 4.0) and xeno-canto (per-recording Creative Commons licences, some non-commercial). The trained weights are ChirpKit's.
- **Citation:** van Merriënboer, Dumoulin, Hamer, Harrell, Burns, and Denton. "Perch 2.0: The Bittern Lesson for Bioacoustics." arXiv:2508.04665, 2025.
