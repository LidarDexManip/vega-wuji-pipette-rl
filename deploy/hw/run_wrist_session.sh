#!/usr/bin/env bash
# MOVES THE FINGERS (wrist-camera session: hold poses, record wrist depth + joints; deploy/hw/wrist_session.py). Dexmate venv.
# Needs the stream on the Jetson: deploy/hw/run_d405_stream.sh
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
dexmate="${DEXMATE:-$HOME/Desktop/Dexmate}"
export ROBOT_NAME="${ROBOT_NAME:-dm/vgce08fed0a4-1u}"
export ZENOH_CONFIG="${ZENOH_CONFIG:-$dexmate/dm_vgce08fed0a4-1u.dzcfg}"
exec "$dexmate/.venv/bin/python" "$here/wrist_session.py" --dexmate "$dexmate" "$@"
