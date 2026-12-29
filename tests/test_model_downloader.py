"""Every published model can be downloaded, listed, and unpacked where the classifier looks for it."""
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from chirpkit import model_downloader  # noqa: E402
from chirpkit.model_downloader import ModelDownloader  # noqa: E402


@pytest.mark.parametrize("name", list(ModelDownloader.MODELS))
def test_release_download_unpacks_every_model(name, tmp_path, monkeypatch):
    def fake_release(url, target, progress=None):
        folder = ModelDownloader.get_model_path(name, tmp_path).name
        with zipfile.ZipFile(target, "w") as z:
            for file in ModelDownloader.MODELS[name]["files"]:
                z.writestr(f"{folder}/{file}", "x")

    monkeypatch.setattr(model_downloader.urllib.request, "urlretrieve", fake_release)
    monkeypatch.setattr(ModelDownloader, "_download_via_git_lfs", lambda *a: pytest.fail("fell back to Git LFS"))
    assert ModelDownloader.download_model(name, cache_dir=tmp_path).is_dir()
    assert ModelDownloader.check_model_exists(name, tmp_path)


def test_listing_covers_every_model(capsys):
    ModelDownloader.list_available_models()
    out = capsys.readouterr().out
    assert all(name in out for name in ModelDownloader.MODELS)


@pytest.mark.parametrize("name", ["chirpkit-perch-ensemble", "perch-v2"])
def test_perch_models_do_not_claim_a_git_lfs_copy(name, tmp_path):
    with pytest.raises(RuntimeError, match="only published as a GitHub release"):
        ModelDownloader._download_via_git_lfs(name, tmp_path)


@pytest.mark.parametrize("own_encoder", [False, True])
def test_auto_download_fetches_missing_perch_models(own_encoder, tmp_path, monkeypatch):
    from chirpkit import InsectClassifier

    fetched = []
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CHIRPKIT_MODEL_DIR", str(tmp_path / "models"))
    monkeypatch.delenv("CHIRPKIT_PERCH_ENSEMBLE_DIR", raising=False)
    monkeypatch.delenv("CHIRPKIT_PERCH_WEIGHTS", raising=False)
    if own_encoder:
        monkeypatch.setenv("CHIRPKIT_PERCH_WEIGHTS", str(tmp_path / "mine"))
    monkeypatch.setattr(ModelDownloader, "download_model", lambda name, **kwargs: fetched.append(name))
    InsectClassifier(backbone="perch", auto_download=True, device="cpu").load_model()  # fails: nothing is really fetched
    assert fetched == ["chirpkit-perch-ensemble"] + ([] if own_encoder else ["perch-v2"])

    fetched.clear()
    InsectClassifier(backbone="perch", device="cpu").load_model()
    assert fetched == []
