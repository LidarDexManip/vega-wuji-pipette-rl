#!/usr/bin/env bash
# Read-only head-camera capture for deploy/zed_calib.py (Dexmate venv). Usage: deploy/hw/run_head_capture.sh [OUT.npz] [--frames 30]
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
dexmate="${DEXMATE:-$HOME/Desktop/Dexmate}"
export ROBOT_NAME="${ROBOT_NAME:-dm/vgce08fed0a4-1u}"
export ZENOH_CONFIG="${ZENOH_CONFIG:-$dexmate/dm_vgce08fed0a4-1u.dzcfg}"
exec "$dexmate/.venv/bin/python" "$here/head_capture.py" "$@"
