#!/usr/bin/env bash
# MOVES THE FINGERS of one Wuji hand (quick per-joint health check). Dexmate venv. Arguments: deploy/hw/hand_check.py --help
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
dexmate="${DEXMATE:-$HOME/Desktop/Dexmate}"
exec "$dexmate/.venv/bin/python" "$here/hand_check.py" --dexmate "$dexmate" "$@"
