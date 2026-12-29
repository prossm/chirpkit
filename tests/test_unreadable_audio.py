"""A file that can't be read gets an error, never a species."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from chirpkit import InsectClassifier  # noqa: E402


def test_all_zero_embedding_is_not_classified():
    class Unreadable:
        def extract_embeddings_from_audio(self, path, aggregate="mean"):
            return np.zeros(1024, dtype=np.float32)

    classifier = InsectClassifier(backbone="birdnet", device="cpu")
    classifier.is_initialized = True
    classifier.birdnet_extractor = Unreadable()
    result = classifier.predict("notes.txt")
    assert result["success"] is False and result["species"] is None
    assert "no usable audio" in result["error"]
