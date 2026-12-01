#!/usr/bin/env bash
# MOVES THE ARMS (small tracking test, deploy/hw/arm_track.py). Dexmate venv.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
dexmate="${DEXMATE:-$HOME/Desktop/Dexmate}"
export ROBOT_NAME="${ROBOT_NAME:-dm/vgce08fed0a4-1u}"
export ZENOH_CONFIG="${ZENOH_CONFIG:-$dexmate/dm_vgce08fed0a4-1u.dzcfg}"
exec "$dexmate/.venv/bin/python" "$here/arm_track.py" "$@"
