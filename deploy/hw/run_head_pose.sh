#!/usr/bin/env bash
# MOVES THE HEAD slowly to the task camera pose (Dexmate venv). Usage: deploy/hw/run_head_pose.sh [--dry-run] [--target j1 j2 j3] [--speed 0.15]
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
dexmate="${DEXMATE:-$HOME/Desktop/Dexmate}"
export ROBOT_NAME="${ROBOT_NAME:-dm/vgce08fed0a4-1u}"
export ZENOH_CONFIG="${ZENOH_CONFIG:-$dexmate/dm_vgce08fed0a4-1u.dzcfg}"
exec "$dexmate/.venv/bin/python" "$here/head_pose.py" "$@"
