"""Perch 2.0 encoder (embeddings only, FP32), the backbone of ChirpKit model 7.0."""
from pathlib import Path

import numpy as np
import torch

from .audio import frame, load

# Files the encoder needs; they sit in <model dir>/perch-v2/ (see model_downloader).
ENCODER_FILES = ("encoder.safetensors", "labels.csv")


class PerchEmbeddingExtractor:
    """Turns an audio file into one 1,536-dim embedding: the mean over its 5-second windows.

    Matches how the training embeddings were made (experiments/perch/extract_perch.py): same
    loading, windowing, and FP32 weights. Loads the 41 MB encoder only, never the classifier.
    """

    EMBEDDING_DIM = 1536

    def __init__(self, weights_dir=None, device="cpu", batch=8, threads=None):
        from perchv2_pytorch import PerchV2

        if threads:
            torch.set_num_threads(threads)
        source = str(weights_dir) if weights_dir and Path(weights_dir).exists() else None
        if source is None:
            raise FileNotFoundError(
                f"Perch encoder not found at {weights_dir}. It needs {', '.join(ENCODER_FILES)}; "
                "download with: python -m chirpkit.model_downloader download perch-v2")
        self.device, self.batch = torch.device(device), batch
        self.model = PerchV2.from_pretrained(source, embeddings_only=True, device=self.device,
                                             channels_last=self.device.type == "cuda")

    @torch.inference_mode()
    def embed_windows(self, windows: torch.Tensor) -> np.ndarray:
        out = [self.model.embed(windows[i:i + self.batch].to(self.device))[2].float().cpu()
               for i in range(0, len(windows), self.batch)]
        return torch.cat(out).mean(0).numpy()

    def extract_embeddings_from_audio(self, audio_path, aggregate="mean") -> np.ndarray:
        if aggregate != "mean":
            raise ValueError("the Perch backbone was trained on mean window embeddings only")
        return self.embed_windows(frame(load(audio_path)))
