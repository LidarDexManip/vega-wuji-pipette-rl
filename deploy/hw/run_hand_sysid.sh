#!/usr/bin/env bash
# MOVES THE FINGERS of both Wuji hands (step responses for deploy/hand_sysid_analyse.py). Dexmate venv. Arguments: deploy/hw/hand_sysid.py --help
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
dexmate="${DEXMATE:-$HOME/Desktop/Dexmate}"
exec "$dexmate/.venv/bin/python" "$here/hand_sysid.py" --dexmate "$dexmate" "$@"
