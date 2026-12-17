"""
Tests for the Perch backbone (ChirpKit model 7.0).

Needs the perch extra (pip install chirpkit[perch]). Tests that need the model files skip
when they are absent: models/perch-v2/ and models/trained/chirpkit-perch-ensemble/.
"""
import json
import os
import re
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("CHIRPKIT_BACKBONE", "perch")

from chirpkit.perch.audio import SAMPLE_RATE, WINDOW_SAMPLES, frame, n_windows  # noqa: E402

ENSEMBLE = ROOT / "models/trained/chirpkit-perch-ensemble"
ENCODER = ROOT / "models/perch-v2"
have_models = pytest.mark.skipif(not (ENSEMBLE / "ensemble_model_7.pth").exists()
                                 or not (ENCODER / "encoder.safetensors").exists(), reason="model files not present")


def clip(seconds):
    return torch.linspace(-0.5, 0.5, int(round(seconds * SAMPLE_RATE)))


def test_half_second_clip_is_kept_and_zero_padded():
    a = clip(0.5)
    w = frame(a)
    assert w.shape == (1, WINDOW_SAMPLES)
    assert torch.equal(w[0, :len(a)], a)
    assert torch.count_nonzero(w[0, len(a):]) == 0


def test_five_point_two_second_clip_drops_the_short_tail():
    a = clip(5.2)
    w = frame(a)
    assert w.shape == (1, WINDOW_SAMPLES)  # the 0.2 s tail is under 1 s and not the only window
    assert torch.equal(w[0], a[:WINDOW_SAMPLES])


@pytest.mark.parametrize("seconds,expected", [(0.5, 1), (1.0, 1), (5.0, 1), (5.2, 1), (5.99, 1), (6.0, 2),
                                              (10.0, 2), (10.5, 2), (11.0, 3), (61.0, 13)])
def test_window_counts(seconds, expected):
    assert len(frame(clip(seconds))) == expected == n_windows(seconds)


def test_last_window_is_zero_padded():
    a = clip(7.0)  # 5 s + 2 s
    w = frame(a)
    assert w.shape == (2, WINDOW_SAMPLES)
    assert torch.equal(w[1, :2 * SAMPLE_RATE], a[WINDOW_SAMPLES:])
    assert torch.count_nonzero(w[1, 2 * SAMPLE_RATE:]) == 0


def test_extraction_script_uses_the_package_code():
    src = (ROOT / "experiments/perch/extract_perch.py").read_text()
    assert "from chirpkit.perch.audio import frame, load as load_32k" in src


@have_models
def test_class_names_are_all_scientific():
    classes = json.loads((ENSEMBLE / "classes.json").read_text())
    names = [c["scientific_name"] for c in classes]
    assert len(classes) == 252 and len(set(names)) == 252
    assert all(re.fullmatch(r"[A-Z][a-z]+ [a-z-]+", n) for n in names), [n for n in names if " " not in n]
    assert set(names) == set(json.loads((ROOT / "experiments/labels/class_list.json").read_text())["classes"])
    assert all(c["genus"] and c["family"] for c in classes)


@have_models
def test_perch_backbone_never_loads_tensorflow_or_birdnet(tmp_path):
    wav = tmp_path / "tone.wav"
    import numpy as np
    import soundfile as sf
    sf.write(wav, (0.1 * np.sin(np.arange(3 * 48000) * 2 * np.pi * 4000 / 48000)).astype("float32"), 48000)
    code = textwrap.dedent(f"""
        import sys, json
        import chirpkit
        c = chirpkit.InsectClassifier(device="cpu")
        assert c.load_model()
        r = c.predict({str(wav)!r})
        print(json.dumps({{"ok": r["success"], "n": c.n_classes, "backbone": r["model_info"]["backbone"],
                          "tf": "tensorflow" in sys.modules,
                          "birdnet": any(m.startswith("birdnet_analyzer") for m in sys.modules)}}))
    """)
    env = {**os.environ, "CHIRPKIT_BACKBONE": "perch", "PYTHONPATH": os.pathsep.join(
        [str(ROOT / "src"), os.environ.get("PYTHONPATH", "")])}
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr[-3000:]
    res = json.loads(out.stdout.strip().splitlines()[-1])
    assert res == {"ok": True, "n": 252, "backbone": "perch", "tf": False, "birdnet": False}
