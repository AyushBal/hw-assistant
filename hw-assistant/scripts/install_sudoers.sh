#!/usr/bin/env bash
# One-time, optional: allow the assistant's user to run EXACTLY `dmidecode -t memory` as root, nothing else.
# Without it the assistant still works but cannot see RAM slots / max capacity (it says so honestly).
set -euo pipefail
USER_NAME="${1:-$(id -un)}"
HERE="$(cd "$(dirname "$0")/.." && pwd)"
TMP="$(mktemp)"
trap 'rm -f "$TMP"' EXIT
PYTHONPATH="$HERE" python3 -m hwa --print-sudoers "$USER_NAME" > "$TMP"
echo "Proposed /etc/sudoers.d/hw-assistant:"; cat "$TMP"
sudo visudo -cf "$TMP"                                   # syntax-check BEFORE installing
sudo install -m 0440 -o root -g root "$TMP" /etc/sudoers.d/hw-assistant
echo "Installed. Verify with: python3 -m hwa --doctor"
