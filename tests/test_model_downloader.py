"""Every published model can be downloaded, listed, and unpacked where the classifier looks for it."""
import hashlib
import shutil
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
    """The zips as published: BirdNET's has no folder inside, and lacks the labels."""
    info = dict(ModelDownloader.MODELS[name])
    release, folder = tmp_path / "release.zip", ModelDownloader.FOLDERS[name].split("/")[-1]
    labels = tmp_path / "labels.txt"
    labels.write_text("x")
    with zipfile.ZipFile(release, "w") as z:
        for file in info["files"]:
            if file not in info.get("extra_files", {}):
                z.writestr(f"{folder}/{file}" if info.get("has_folder", True) else file, "x")
    info["sha256"] = hashlib.sha256(release.read_bytes()).hexdigest()
    if "extra_files" in info:
        info["extra_files"] = {f: (url, hashlib.sha256(b"x").hexdigest()) for f, (url, _) in info["extra_files"].items()}
    monkeypatch.setitem(ModelDownloader.MODELS, name, info)
    monkeypatch.setattr(model_downloader.urllib.request, "urlretrieve",
                        lambda url, target, progress=None: shutil.copyfile(release if url.endswith(".zip") else labels, target))
    monkeypatch.setattr(ModelDownloader, "_download_via_git_lfs", lambda *a: pytest.fail("fell back to Git LFS"))
    folder = ModelDownloader.download_model(name, cache_dir=tmp_path / "models")
    assert all((folder / file).is_file() for file in info["files"])
    assert ModelDownloader.check_model_exists(name, tmp_path / "models")


@pytest.mark.parametrize("name", list(ModelDownloader.MODELS))
def test_a_changed_download_is_not_unpacked(name, tmp_path, monkeypatch):
    def tampered(url, target, progress=None):
        with zipfile.ZipFile(target, "w") as z:
            z.writestr("evil.joblib", "x")

    monkeypatch.setattr(model_downloader.urllib.request, "urlretrieve", tampered)
    with pytest.raises(ValueError, match="checksum"):
        ModelDownloader._download_from_github_release(name, ModelDownloader.MODELS[name], tmp_path / "models" / name)
    assert not (tmp_path / "models").exists()


@pytest.mark.parametrize("backbone", ["perch", "birdnet"])
def test_models_in_the_current_folder_are_ignored(backbone, tmp_path, monkeypatch):
    """Model files can run code when they're loaded, so an unrelated folder must not supply them."""
    from chirpkit import InsectClassifier

    for name, info in ModelDownloader.MODELS.items():
        folder = tmp_path / "models" / ModelDownloader.FOLDERS[name]
        folder.mkdir(parents=True)
        for file in info["files"]:
            (folder / file).write_text("planted")
    (tmp_path / "species_cache.json").write_text("{}")
    monkeypatch.chdir(tmp_path)
    for variable in ("CHIRPKIT_MODEL_DIR", "CHIRPKIT_ROOT_DIR", "CHIRPKIT_HOME", "CHIRPKIT_PERCH_ENSEMBLE_DIR",
                     "CHIRPKIT_PERCH_WEIGHTS"):
        monkeypatch.delenv(variable, raising=False)
    c = InsectClassifier(backbone=backbone, device="cpu")
    for path in (c.model_path, c.perch_weights if backbone == "perch" else c.model_path, c.cache_file):
        assert Path(path).is_absolute() and tmp_path not in Path(path).parents


def test_checkout_models_need_their_real_files(tmp_path, monkeypatch):
    """Perch weights aren't in git, and Git LFS leaves text stand-ins: neither counts as a model."""
    monkeypatch.setattr(model_downloader, "__file__", str(tmp_path / "src/chirpkit/model_downloader.py"))
    folder = tmp_path / "models/trained/chirpkit-ensemble"
    folder.mkdir(parents=True)
    files = ModelDownloader.MODELS["chirpkit-ensemble"]["files"]
    for file in files[1:]:
        (folder / file).write_text("weights")
    assert model_downloader.checkout_model("chirpkit-ensemble") is None
    (folder / files[0]).write_text("version https://git-lfs.github.com/spec/v1\noid sha256:0\n")
    assert model_downloader.checkout_model("chirpkit-ensemble") is None
    (folder / files[0]).write_text("weights")
    assert model_downloader.checkout_model("chirpkit-ensemble") == folder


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
    monkeypatch.setattr("chirpkit.classifier.checkout_model", lambda name: None)  # no models in this checkout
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
