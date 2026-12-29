#!/usr/bin/env python3
"""Download the published model as a new user would, and identify real recordings with it.

    CHIRPKIT_MODEL_DIR=<empty folder> python selfheal/recordings.py      # CHIRPKIT_BACKBONE=birdnet for model 6.0

Uses the installed chirpkit, so run it from outside the repo. Exit 0 means every check passed.
"""
import sys
import time
from pathlib import Path

from chirpkit import InsectClassifier

FOLDER = Path(__file__).resolve().parent.parent / "tests/recordings"
EXPECTED = {
    "common-true-katydid.wav": "Pterophylla camellifolia",
    "dog-day-cicada.mp3": "Neotibicen canicularis",
    "great-green-bush-cricket.mp3": "Tettigonia viridissima",
}
# Both models score each of these at 0.93 or more.
MIN_CONFIDENCE = 0.80
MAX_SECONDS = 60


def main():
    classifier = InsectClassifier(auto_download=True, device="cpu")
    if not classifier.load_model():
        print("FAIL  the model didn't load")
        return 1
    print(f"ok    model loaded, {classifier.n_classes} species")
    failed = 0
    for name, species in EXPECTED.items():
        start = time.time()
        result = classifier.predict(str(FOLDER / name))
        seconds = time.time() - start
        found = (result.get("scientific_name") or "").replace("_", " ")
        confidence = result.get("confidence") or 0
        good = result.get("success") and found == species and confidence >= MIN_CONFIDENCE and seconds <= MAX_SECONDS
        failed += not good
        print(f"{'ok  ' if good else 'FAIL'}  {name}: {found or result.get('error')} ({confidence:.2f}, {seconds:.1f} s), "
              f"expected {species}")
    result = classifier.predict(__file__)  # not audio: a clear failure, not a crash or an answer
    good = not result.get("success") and result.get("error")
    failed += not good
    print(f"{'ok  ' if good else 'FAIL'}  a file that isn't audio is refused")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
