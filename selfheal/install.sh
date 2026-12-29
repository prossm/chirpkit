#!/usr/bin/env bash
# Install or update the weekly self-heal. Run on the Distiller, as the distiller user (no sudo):
#   ~/chirpkit-selfheal/repo/selfheal/install.sh
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
units="$HOME/.config/systemd/user"
mkdir -p "$units"
cp "$here/chirpkit-selfheal.service" "$here/chirpkit-selfheal.timer" "$units/"
systemctl --user daemon-reload
systemctl --user enable --now chirpkit-selfheal.timer
systemctl --user list-timers chirpkit-selfheal.timer --no-pager
