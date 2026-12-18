"""The 7-model classifier on Perch embeddings (ChirpKit model 7.0, 252 species)."""
import json
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch

from .._version import __version__
from ..models.chirpkit_ensemble import DeepMLPClassifier


class PerchEnsembleClassifier:
    """Same network as the BirdNET ensemble, with 1,536 inputs. Models are combined the way
    they were evaluated: the mean of their log-probabilities (a geometric mean).

    If ensemble_info.json has a "calibration" block (model 7.1 on), its whole-recording
    temperature is applied to the probabilities, and each result says whether the top score
    clears the species cut-off ("confident"), chosen for at most 3% wrong on cross-validation.
    Below it, an app should hedge ("Likely", with the top 3). Model 7.0 has no such block and
    behaves as before."""

    def __init__(self, model_dir, device=None):
        self.model_dir = Path(model_dir)
        self.device = torch.device(device or "cpu")
        self.models, self.classes, self.info = [], [], {}
        self.temperature, self.species_cutoff = 1.0, None

    def load_models(self):
        info_path = self.model_dir / "ensemble_info.json"
        if not info_path.exists():
            raise FileNotFoundError(
                f"Perch ensemble not found at {self.model_dir}. Download with: "
                "python -m chirpkit.model_downloader download chirpkit-perch-ensemble")
        self.info = json.loads(info_path.read_text())
        rec = (self.info.get("calibration") or {}).get("recording") or {}
        self.temperature = float(rec.get("temperature", 1.0))
        self.species_cutoff = rec.get("top1")
        self.classes = json.loads((self.model_dir / "classes.json").read_text())
        assert [c["index"] for c in self.classes] == list(range(len(self.classes)))
        for k in range(1, self.info["num_models"] + 1):
            ck = torch.load(self.model_dir / f"ensemble_model_{k}.pth", map_location=self.device, weights_only=True)
            m = DeepMLPClassifier(n_classes=len(self.classes), embedding_dim=self.info["embedding_dim"],
                                  hidden_dims=self.info["hidden_dims"], dropout=self.info["dropout"])
            m.load_state_dict(ck["model_state_dict"])
            self.models.append(m.to(self.device).eval())

    @property
    def n_classes(self):
        return len(self.classes)

    @torch.inference_mode()
    def probabilities(self, embedding: np.ndarray) -> torch.Tensor:
        x = torch.as_tensor(np.asarray(embedding, dtype=np.float32), device=self.device)
        x = x[None] if x.dim() == 1 else x
        logp = torch.stack([m(x).log_softmax(1) for m in self.models]).mean(0)
        return (logp / self.temperature).softmax(1).cpu()

    def predict(self, embedding: np.ndarray, top_k: int = 5) -> Dict[str, Any]:
        p = self.probabilities(embedding)[0]
        conf, idx = p.topk(min(top_k, len(p)))
        preds = []
        for rank, (c, i) in enumerate(zip(conf.tolist(), idx.tolist()), 1):
            k = self.classes[i]
            preds.append({"species": k["label"], "scientific_name": k["scientific_name"],
                          "genus": k["genus"], "family": k["family"], "confidence": c, "rank": rank})
        return {"top_prediction": preds[0], "predictions": preds, "mode": "ensemble",
                "num_models": len(self.models), "tta_rounds": 0, "package_version": __version__,
                "model_version": self.info.get("model_version"), "backbone": "perch-v2",
                "calibration": None if self.species_cutoff is None else {
                    "temperature": self.temperature, "species_cutoff": self.species_cutoff,
                    "confident": preds[0]["confidence"] >= self.species_cutoff}}
