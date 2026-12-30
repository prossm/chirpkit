#!/usr/bin/env python3
"""ChirpKit's weekly self-heal. Runs on the Distiller; selfheal/README.md explains it.

    selfheal.py              check, fix, review, publish to main, and report
    selfheal.py --dry-run    everything except publishing (prints the report)

Standard library only. Uses the machine's own GitHub login (gh) and a Claude token in CLAUDE_ENV.
"""
import argparse
import datetime
import fcntl
import fnmatch
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

REPO = "prossm/chirpkit"
# ChirpKit is public, so reports (which can describe unfixed security problems) go to a private repo.
REPORT_REPO = "prossm/soundcurious"
HOME = Path.home()
ROOT = HOME / "chirpkit-selfheal"
CLONE, WORK = ROOT / "repo", ROOT / "work"
CLAUDE_ENV = HOME / ".config/soundcurious-selfheal/claude.env"  # one token serves both self-heals
HERE = Path(__file__).resolve().parent

SHOWN = ["src", "tests", "selfheal", "README.md", "MODEL_CARD.md", "setup.py", "requirements.txt", "simple_ui.py"]
MAY_EDIT = ["README.md", "simple_ui.py", "src/chirpkit/*.py"]
# What decides the answers, where models come from, and the version need a person.
NEVER = ["src/chirpkit/perch/*", "src/chirpkit/models/*", "src/chirpkit/model_downloader.py", "src/chirpkit/_version.py"]
MAX_FILES, MAX_LINES = 10, 300

LIST = {"type": "array", "items": {"type": "string"}}
RESULT = {"type": "object", "additionalProperties": False, "required": ["changes", "suggestions"], "properties": {
    "changes": {**LIST, "description": "One plain-language line per change made"},
    "suggestions": {**LIST, "description": "Problems found but not fixed, each with where and why it matters"}}}
VERDICT = {"type": "object", "additionalProperties": False, "required": ["approve", "reason"],
           "properties": {"approve": {"type": "boolean"}, "reason": {"type": "string"}}}


class Stop(Exception):
    """The run can't go on; the message goes in the report."""


class ClaudeUnavailable(Exception):
    pass


def log(message):
    print(f"{datetime.datetime.now():%H:%M:%S} {message}", flush=True)


def run(*cmd, cwd=None, check=True, timeout=600):
    done = subprocess.run([str(c) for c in cmd], cwd=cwd, capture_output=True, text=True, timeout=timeout)
    if check and done.returncode:
        raise Stop(f"`{' '.join(map(str, cmd[:4]))}` failed: {(done.stderr or done.stdout).strip()[-600:]}")
    return done


def git(*args, cwd=None, **kwargs):
    return run("git", *args, cwd=cwd or CLONE, **kwargs).stdout.strip()


def run_checks(day, evidence, minutes=60):
    """Push HEAD to heal/<day>, wait for the checks on GitHub, and download what they recorded."""
    sha = git("rev-parse", "HEAD")
    # A commit that was already checked under this name gets no new run, so always start fresh.
    git("push", "origin", "--delete", f"heal/{day}", check=False)
    started = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(seconds=60)
    git("push", "--force", "origin", f"HEAD:refs/heads/heal/{day}")
    log(f"checking {sha[:7]}")
    deadline, seen = time.time() + minutes * 60, None
    while time.time() < deadline:
        time.sleep(20)
        listed = run("gh", "run", "list", "-R", REPO, "-c", sha, "-b", f"heal/{day}", "-w", "self-heal-check.yml", "-L", "1",
                     "--created", f">={started:%Y-%m-%dT%H:%M:%SZ}", "--json", "databaseId,status,conclusion,url",
                     check=False)
        runs = json.loads(listed.stdout) if listed.returncode == 0 and listed.stdout.strip() else []
        if runs:
            seen = runs[0]
            if seen["status"] == "completed":
                break
    else:
        raise Stop(f"the checks didn't finish in {minutes} minutes ({seen['url'] if seen else 'they never started'})")
    shutil.rmtree(evidence, ignore_errors=True)
    evidence.mkdir(parents=True)
    run("gh", "run", "download", seen["databaseId"], "-R", REPO, "-D", evidence, check=False)
    log(f"checks: {seen['conclusion']} {seen['url']}")
    return seen["conclusion"] == "success", seen["url"]


def ask_claude(folder, prompt, schema, tools):
    """One headless session that sees only `folder`: no shell, no network tools, no credentials but
    its own, and none of this machine's other projects."""
    if not CLAUDE_ENV.exists():
        raise ClaudeUnavailable(f"no token in {CLAUDE_ENV}")
    home = folder / ".home"
    home.mkdir(exist_ok=True)
    cmd = ["systemd-run", "--user", "--wait", "--pipe", "--collect", "--quiet",
           "-p", "ProtectHome=tmpfs", "-p", "PrivateTmp=yes", "-p", "NoNewPrivileges=yes", "-p", "ProtectSystem=strict",
           "-p", f"BindReadOnlyPaths={HOME / '.local/share/claude'}", "-p", f"BindPaths={folder}",
           "-p", f"WorkingDirectory={folder}", "-p", f"EnvironmentFile={CLAUDE_ENV}", "-p", "RuntimeMaxSec=2700",
           "-E", f"HOME={home}", str((HOME / ".local/bin/claude").resolve()), "-p", "--restricted",
           "--strict-mcp-config", "--tools", ",".join(tools), "--permission-mode", "acceptEdits",
           "--no-session-persistence", "--model", "opus", "--output-format", "json", "--json-schema", json.dumps(schema)]
    try:
        done = subprocess.run(cmd, input=prompt, capture_output=True, text=True, timeout=2800)
        reply = json.loads(done.stdout)
        if isinstance(reply, list):
            reply = reply[-1]
    except (subprocess.TimeoutExpired, ValueError, IndexError) as e:
        raise ClaudeUnavailable(f"no usable answer ({type(e).__name__})") from e
    if reply.get("is_error") or not reply.get("structured_output"):
        raise ClaudeUnavailable(str(reply.get("result", "no answer"))[:300])
    return reply["structured_output"]


def may_edit(path, is_new):
    if path.startswith("/") or ".." in Path(path).parts:
        return False
    if path.startswith("tests/"):
        return is_new and fnmatch.fnmatch(path, "tests/test_*.py")
    return any(fnmatch.fnmatch(path, p) for p in MAY_EDIT) and not any(fnmatch.fnmatch(path, p) for p in NEVER)


def take_edits(edited, clone=None):
    """Copy Claude's changes into the clone, all or nothing. Returns why not, or None."""
    clone = clone or CLONE
    changed = []
    for folder, dirs, files in os.walk(edited):
        for name in files + [d for d in dirs if (Path(folder) / d).is_symlink()]:
            source = Path(folder) / name
            path = source.relative_to(edited).as_posix()
            target = clone / path
            if source.is_symlink():
                return f"it made a link ({path})"
            if target.is_file() and target.read_bytes() == source.read_bytes():
                continue
            if not may_edit(path, is_new=not target.exists()):
                return f"it changed {path}, which needs a person"
            changed.append((source, target))
    missing = [p for p in git("ls-files", "-z", "--", *SHOWN, cwd=clone).split("\0") if p and not (edited / p).exists()]
    if missing:
        return f"it deleted {missing[0]}"
    if len(changed) > MAX_FILES:
        return f"it changed {len(changed)} files (limit {MAX_FILES})"
    for source, target in changed:
        shutil.copyfile(source, target)
    git("add", "-A", cwd=clone)
    lines = sum(int(n) for row in git("diff", "--cached", "--numstat", cwd=clone).splitlines()
                for n in row.split("\t")[:2] if n.isdigit())
    if lines > MAX_LINES:
        git("reset", "--hard", cwd=clone)
        return f"it changed {lines} lines (limit {MAX_LINES})"
    return None


def workspace(prefix, evidence):
    """A temporary folder with a copy of the code and the evidence, and nothing else."""
    folder = Path(tempfile.mkdtemp(prefix=prefix, dir=WORK))
    (folder / "repo").mkdir()
    archive = subprocess.run(["git", "archive", "HEAD", *SHOWN], cwd=CLONE, capture_output=True, check=True).stdout
    subprocess.run(["tar", "x", "-C", str(folder / "repo")], input=archive, check=True)
    shutil.copytree(evidence, folder / "evidence")
    (folder / "evidence/history.txt").write_text(git("log", "-15", "--stat", "--format=%h %ad %s", "--date=short"))
    return folder


def claude_edits(evidence, passed):
    folder = workspace("claude-", evidence)
    try:
        task = (HERE / ("prompt-improve.md" if passed else "prompt-repair.md")).read_text()
        result = ask_claude(folder, (HERE / "prompt-rules.md").read_text() + "\n" + task, RESULT,
                            ["Read", "Grep", "Glob", "Edit", "Write"])
        refused = take_edits(folder / "repo")
        if refused:
            result["suggestions"].append(f"Fixes were set aside because {refused}. Intended: " + "; ".join(result["changes"]))
            return result, False
        return result, bool(git("status", "--porcelain"))
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def claude_reviews(base, evidence):
    """A second, separate session judges the first one's changes."""
    folder = workspace("review-", evidence)
    try:
        (folder / "change.diff").write_text(git("diff", base, "HEAD"))
        verdict = ask_claude(folder, (HERE / "prompt-review.md").read_text(), VERDICT, ["Read", "Grep", "Glob"])
        return verdict["approve"], verdict["reason"]
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def heal(base, day, report):
    """Check main, let Claude fix it, and check again. Returns the commit to publish, or None."""
    evidence = WORK / "evidence"
    healthy, report["checks"] = run_checks(day, evidence)
    report["audits"], unscanned = audits(evidence)
    report["attention"] += unscanned
    ok, fixed, done = healthy, None, []
    try:
        for _ in range(2):  # a failed repair gets one more try, with the new failure as evidence
            result, changed = claude_edits(evidence, passed=ok)
            report["suggestions"] = result["suggestions"]
            if not changed:
                break
            git("add", "-A")
            git("commit", "-m", "Weekly fixes\n\n" + "\n".join(f"- {c}" for c in result["changes"]))
            done += result["changes"]
            ok, url = run_checks(day, evidence)
            if ok:
                approved, reason = claude_reviews(base, evidence)
                if approved:
                    fixed, report["checks"] = git("rev-parse", "HEAD"), url
                    report["done"] += done
                else:
                    report["notes"].append(f"A second review turned down this week's fixes: {reason}")
                break
            if healthy:
                report["notes"].append(f"Fixes that failed the checks were dropped: {url}")
                break
    except ClaudeUnavailable as e:
        report["attention"].append(f"Claude couldn't run, so nothing was reviewed or fixed ({e}). To renew its login, see "
                                   "\"Claude's login\" in SoundCurious's `selfheal/README.md`.")
    if not healthy and not fixed:
        raise Stop(f"ChirpKit's checks fail with the newest packages, and it couldn't be repaired: {report['checks']}")
    return fixed


def audits(evidence):
    """Known vulnerabilities in the packages ChirpKit installs, and the scans that failed."""
    found, failed = {}, []
    for backbone in ("perch", "birdnet"):
        try:
            packages = json.loads((evidence / backbone / "audit.json").read_text())["dependencies"]
            if not packages:
                raise ValueError("nothing was scanned")
            for p in packages:
                for v in p.get("vulns", []):
                    fix = f"fixed in {', '.join(v['fix_versions'])}" if v["fix_versions"] else "no fixed version yet"
                    found.setdefault(f"{p['name']} {p['version']}: {v['id']}, {fix}", []).append(backbone)
        except (OSError, ValueError, KeyError, TypeError) as e:
            failed.append(f"The vulnerability scan of the {backbone} install failed ({type(e).__name__})")
    return [f"{what} (installed with {' and '.join(where)})" for what, where in found.items()], failed


def publish(fixed, base):
    """Fast-forward main. Servers aren't affected: SoundCurious pins an exact ChirpKit commit."""
    git("fetch", "origin")
    if git("rev-parse", "origin/main") != base:
        raise Stop("main changed during the run, so the fixes weren't published; next week's run starts from it")
    git("push", "origin", f"{fixed}:refs/heads/main")


def write_report(report, problem, dry_run=False):
    def section(title, items):
        return f"### {title}\n" + "\n".join(f"- {i}" for i in items) + "\n\n" if items else ""
    text = section("Needs you", ([problem] if problem else []) + report["attention"])
    text += section("Fixed, but not published (trial run)" if dry_run else "Fixed and published to main", report["done"]) + section("Noticed, not changed", report["suggestions"])
    text += section("Known vulnerabilities in the packages it installs", report["audits"]) + section("Notes", report["notes"])
    return (text + (f"[Checks]({report['checks']})" if report.get("checks") else ""))[:60000]


def headline(report):
    n = len(report["audits"])
    return f"working, with {n} known {'vulnerability' if n == 1 else 'vulnerabilities'}" if n else "all good"


def send_report(title, text, ok):
    """Through SoundCurious's report workflow, so GitHub emails it; failing that, as a plain issue."""
    sent = run("gh", "workflow", "run", "self-heal-report.yml", "-R", REPORT_REPO, "-f", f"title={title}",
               "-f", f"body={text}", "-f", f"ok={'true' if ok else 'false'}", check=False)
    if sent.returncode:
        run("gh", "issue", "create", "-R", REPORT_REPO, "--title", title, "--body", text)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="don't publish fixes or send the report")
    dry_run = parser.parse_args().dry_run
    WORK.mkdir(parents=True, exist_ok=True)
    lock = open(ROOT / "lock", "w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

    day = f"{datetime.date.today()}"
    report = {"attention": [], "done": [], "suggestions": [], "audits": [], "notes": []}
    problem = None
    try:
        for leftover in list(WORK.glob("claude-*")) + list(WORK.glob("review-*")):
            shutil.rmtree(leftover, ignore_errors=True)
        git("fetch", "--prune", "origin")
        base = git("rev-parse", "origin/main")
        git("checkout", "--force", "-B", "candidate", base)
        git("clean", "-fdq")
        # GitHub turns off scheduled workflows in public repos after 60 quiet days.
        run("gh", "workflow", "enable", "self-heal-check.yml", "-R", REPO, check=False)
        fixed = heal(base, day, report)
        if fixed and not dry_run:
            publish(fixed, base)
        git("push", "origin", "--delete", f"heal/{day}", check=False)
    except Stop as e:
        problem = f"This week's run stopped: {e}"
    except Exception:  # anything unforeseen still has to reach the report
        problem = f"This week's run crashed:\n```\n{traceback.format_exc()[-1500:]}\n```"
    if problem and report["done"]:
        report["notes"] += [f"Fixed but not published: {d}" for d in report["done"]]
        report["done"] = []
    ok = not (problem or report["attention"])
    title = f"ChirpKit weekly maintenance, {day}: " + ("needs you" if not ok else headline(report))
    text = write_report(report, problem, dry_run)
    print(f"\n{title}\n\n{text}", flush=True)
    if not dry_run:
        send_report(title, text, ok)
    return 1 if problem else 0


if __name__ == "__main__":
    sys.exit(main())
