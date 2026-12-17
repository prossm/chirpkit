"""Perch 2.0 backbone for ChirpKit (model 7.0). Needs the optional extra: pip install chirpkit[perch]."""
from .audio import SAMPLE_RATE, WINDOW_SAMPLES, frame, load, n_windows

__all__ = ["SAMPLE_RATE", "WINDOW_SAMPLES", "frame", "load", "n_windows"]
