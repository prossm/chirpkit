"""English names cover only species the model knows, and fall back to the scientific name."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from chirpkit.classifier import COMMON_NAMES, get_common_name  # noqa: E402


def test_names_match_model_classes():
    classes = json.loads((ROOT / "models/trained/chirpkit-perch-ensemble/classes.json").read_text())
    assert set(COMMON_NAMES) <= {c["label"] for c in classes}


def test_lookup_and_fallback():
    assert get_common_name("Pterophylla_camellifolia") == "Common True Katydid"
    assert get_common_name("Cicada barbara") == "Cicada barbara"
