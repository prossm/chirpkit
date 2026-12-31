# Weekly self-heal

Every Monday at 2 am (New York time) ChirpKit checks and repairs itself, then sends a report. It runs on the Distiller
(a small home server) and GitHub Actions; no laptop is involved. SoundCurious has its own, on Sundays.

1. **Check** (`.github/workflows/self-heal-check.yml`): installs ChirpKit on a clean machine with the newest packages
   that are at least 7 days old, runs the tests, downloads the published models, identifies three real recordings, and
   scans for known vulnerabilities. Both backbones are checked.
2. **Fix**: Claude reads the results, repairs failures, and fixes up to three small problems (regressions, security, and
   usability). The checks run again, and a second Claude session must approve the change.
3. **Publish**: approved fixes go to `main`. Nothing else does.
4. **Report**: an issue in the private SoundCurious repo, because it can describe unfixed security problems.

ChirpKit doesn't lock its dependencies, so a new install already gets the newest packages. "Updating" here means finding
out each week whether those still work, and adapting the code when they don't.

## What it won't do

- Change anything on a server. SoundCurious pins an exact ChirpKit commit; moving that pin needs a person.
- Touch the model code, model downloads, version, `setup.py`, CI, these scripts, or existing tests (`MAY_EDIT` and
  `NEVER` in `selfheal.py`). It suggests those changes in the report instead.
- Train or publish models.

## On the Distiller

    systemctl --user list-timers chirpkit-selfheal.timer      # next run
    systemctl --user start --no-block chirpkit-selfheal       # run now
    journalctl _SYSTEMD_USER_UNIT=chirpkit-selfheal.service -f  # watch
    systemctl --user disable --now chirpkit-selfheal.timer    # turn it off
    python3 ~/chirpkit-selfheal/runner/selfheal/selfheal.py --dry-run

Install: clone the repo to `~/chirpkit-selfheal/repo`, then run `selfheal/install.sh`. Each run uses the scripts on
`main`, so changes to them need no reinstall (changes to the timer or service do). It shares SoundCurious's Claude token
(`~/.config/soundcurious-selfheal/claude.env`). Without the token, the checks still run and report.

## When it doesn't run

The checks also run by themselves each Wednesday, and fail if the Distiller hasn't run that week. GitHub emails about
failed scheduled runs.
