"""The limits on what the weekly self-heal may publish."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import selfheal  # noqa: E402


@pytest.mark.parametrize("path,is_new,allowed", [
    ("src/chirpkit/classifier.py", False, True),
    ("src/chirpkit/utils/logging_setup.py", False, True),
    ("README.md", False, True),
    ("tests/test_new_thing.py", True, True),
    ("tests/test_perch.py", False, False),
    ("tests/conftest.py", True, False),
    ("src/chirpkit/perch/ensemble.py", False, False),
    ("src/chirpkit/models/chirpkit_ensemble.py", False, False),
    ("src/chirpkit/model_downloader.py", False, False),
    ("src/chirpkit/_version.py", False, False),
    ("setup.py", False, False),
    ("selfheal/selfheal.py", False, False),
    (".github/workflows/self-heal-check.yml", False, False),
    ("src/chirpkit/../../setup.py", False, False),
])
def test_what_may_change(path, is_new, allowed):
    assert selfheal.may_edit(path, is_new) is allowed


@pytest.fixture
def repo(tmp_path):
    clone = tmp_path / "clone"
    (clone / "src/chirpkit").mkdir(parents=True)
    (clone / "tests").mkdir()
    (clone / "src/chirpkit/cli.py").write_text("a = 1\n")
    (clone / "setup.py").write_text("setup()\n")
    for args in (["init", "-q"], ["add", "-A"], ["-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-qm", "x"]):
        subprocess.run(["git", *args], cwd=clone, check=True)
    edited = tmp_path / "edited"
    shutil.copytree(clone, edited, ignore=shutil.ignore_patterns(".git"))
    return clone, edited


def test_small_edit_is_taken(repo, monkeypatch):
    clone, edited = repo
    monkeypatch.setattr(selfheal, "SHOWN", ["src", "setup.py"])
    (edited / "src/chirpkit/cli.py").write_text("a = 2\n")
    assert selfheal.take_edits(edited, clone) is None
    assert (clone / "src/chirpkit/cli.py").read_text() == "a = 2\n"


@pytest.mark.parametrize("break_it,reason", [
    (lambda e: (e / "setup.py").write_text("evil()\n"), "needs a person"),
    (lambda e: (e / "setup.py").unlink(), "deleted"),
    (lambda e: (e / "src/chirpkit/x.py").symlink_to("/etc/passwd"), "link"),
    (lambda e: (e / "src/chirpkit/cli.py").write_text("a = 1\n" * 400), "lines"),
])
def test_anything_else_is_refused(repo, monkeypatch, break_it, reason):
    clone, edited = repo
    monkeypatch.setattr(selfheal, "SHOWN", ["src", "setup.py"])
    break_it(edited)
    assert reason in selfheal.take_edits(edited, clone)
    assert not subprocess.run(["git", "status", "--porcelain"], cwd=clone, capture_output=True, text=True).stdout


def test_report_names_vulnerabilities_and_failed_scans(tmp_path):
    (tmp_path / "perch").mkdir()
    (tmp_path / "perch/audit.json").write_text(json.dumps({"dependencies": [
        {"name": "numpy", "version": "2.0", "vulns": []},
        {"name": "pillow", "version": "13.0.0", "vulns": [{"id": "CVE-1", "fix_versions": []}]}]}))
    found, failed = selfheal.audits(tmp_path)
    assert found == ["pillow 13.0.0: CVE-1, no fixed version yet (installed with perch)"]
    assert len(failed) == 1 and "birdnet" in failed[0]
    assert selfheal.headline({"audits": found}) == "working, with 1 known vulnerability"
    assert selfheal.headline({"audits": []}) == "all good"
    report = {"attention": [], "done": ["a fix"], "suggestions": [], "audits": found, "notes": []}
    assert "pillow" in selfheal.write_report(report, None) and "published to main" in selfheal.write_report(report, None)
    assert "not published" in selfheal.write_report(report, None, dry_run=True)
