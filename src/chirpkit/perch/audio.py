"""
Audio loading and windowing for the Perch backbone.

This is the code that produced the training embeddings (experiments/perch/extract_perch.py
imports it from here), so inference and training cut audio the same way:
  - decode with perch-v2-pytorch's load_audio: libsndfile (WAV, FLAC, OGG, MP3), with ffmpeg
    for anything else (M4A/AAC, WebM/Opus, 3GP, ...); mixed to mono, resampled to 32 kHz with soxr
  - non-overlapping 5-second windows; a final window under 1 second is dropped unless it is the
    only one; a short final window is zero-padded
"""
import torch

SAMPLE_RATE = 32000
WINDOW_SAMPLES = 160000  # 5 s


def load(path) -> torch.Tensor:
    """Decode any audio file to a mono float32 waveform at 32 kHz."""
    from perchv2_pytorch import load_audio
    return load_audio(path, SAMPLE_RATE)


def frame(audio: torch.Tensor) -> torch.Tensor:
    """Cut a 32 kHz mono waveform into [n, 160000] windows (see module docstring)."""
    if audio.dim() != 1 or len(audio) == 0:
        raise ValueError(f"expected a non-empty mono waveform, got shape {tuple(audio.shape)}")
    chunks = []
    for i in range(0, len(audio), WINDOW_SAMPLES):
        c = audio[i:i + WINDOW_SAMPLES]
        if len(c) >= SAMPLE_RATE or (not chunks and i == 0):
            chunks.append(torch.nn.functional.pad(c, (0, WINDOW_SAMPLES - len(c))))
    return torch.stack(chunks)


def n_windows(seconds: float) -> int:
    """How many windows frame() makes for a recording this long."""
    full, rest = divmod(seconds, 5.0)
    return max(1, int(full) + (rest >= 1.0))
