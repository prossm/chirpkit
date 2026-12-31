"""Perch is the default; BirdNET only when asked for, and never needed otherwise."""
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from chirpkit import InsectClassifier, ModelDownloader  # noqa: E402


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch, tmp_path):
    for name in ("CHIRPKIT_BACKBONE", "CHIRPKIT_ROOT_DIR", "CHIRPKIT_MODEL_DIR", "CHIRPKIT_PERCH_ENSEMBLE_DIR",
                 "CHIRPKIT_PERCH_WEIGHTS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)


def test_default_is_perch():
    assert InsectClassifier().backbone == "perch"


def test_birdnet_when_asked_for(monkeypatch):
    assert InsectClassifier(backbone="birdnet").backbone == "birdnet"
    assert InsectClassifier(birdnet_model_path="/models/birdnet.tflite").backbone == "birdnet"
    monkeypatch.setenv("CHIRPKIT_BACKBONE", "birdnet")
    assert InsectClassifier().backbone == "birdnet"


@pytest.mark.parametrize("how", ["argument", "environment"])
def test_model_root_is_used(how, tmp_path, monkeypatch):
    if how == "environment":
        monkeypatch.setenv("CHIRPKIT_ROOT_DIR", str(tmp_path / "root"))
    c = InsectClassifier(**({"model_root": str(tmp_path / "root")} if how == "argument" else {}))
    assert Path(c.model_path) == tmp_path / "root/trained/chirpkit-perch-ensemble"
    assert Path(c.perch_weights) == tmp_path / "root/perch-v2"


@pytest.mark.parametrize("backbone,expected", [(None, ["chirpkit-perch-ensemble", "perch-v2"]),
                                               ("birdnet", ["chirpkit-ensemble", "birdnet"])])
def test_download_all_fetches_only_what_the_backbone_needs(backbone, expected, monkeypatch):
    if backbone:
        monkeypatch.setenv("CHIRPKIT_BACKBONE", backbone)
    fetched = []
    monkeypatch.setattr(ModelDownloader, "download_model", lambda name, **kwargs: fetched.append(name))
    assert ModelDownloader.download_all_models() and fetched == expected


def test_birdnet_without_its_packages_says_what_to_install(tmp_path):
    code = ("import sys; sys.modules['tensorflow'] = None\n"
            "import chirpkit; assert not chirpkit.InsectClassifier(backbone='birdnet', device='cpu').load_model()")
    done = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True, timeout=120,
                          env={"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin", "HOME": str(tmp_path)})
    assert done.returncode == 0, done.stderr[-2000:]
    assert 'pip install "chirpkit[birdnet] @ git+https://github.com/prossm/chirpkit.git"' in done.stdout + done.stderr


def test_web_ui_builds_and_answers(monkeypatch):
    pytest.importorskip("gradio")
    monkeypatch.syspath_prepend(str(ROOT))
    import simple_ui

    class Fake:
        backbone, n_classes, species_labels = "perch", 1, ["Gryllus_campestris"]

        def predict(self, path, top_k=5):
            if path == "bad":
                return {"success": False, "error": "not audio"}
            p = {"rank": 1, "common_name": "Field Cricket", "scientific_name": "Gryllus campestris", "confidence": 0.9,
                 "description": "", "wikipedia_url": "", "image_url": ""}
            return {"success": True, "top_predictions": [p], "model_info": {"model_version": "7.0", "num_models": 7}}

    monkeypatch.setattr(simple_ui, "classifier", Fake())
    simple_ui.create_interface()
    text, image = simple_ui.predict_and_display("good")
    assert "Field Cricket" in text and "90.0%" in text and image is None
    assert "not audio" in simple_ui.predict_and_display("bad")[0]
