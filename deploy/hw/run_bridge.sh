#!/usr/bin/env bash
# Robot bridge in the Dexmate venv (dexcontrol / dexcomm / wuji_sdk). Arguments go to deploy/hw/bridge.py (--help).
#   deploy/hw/run_bridge.sh --arms --hands               read-only: reports the real state, sends nothing
#   deploy/hw/run_bridge.sh --arms --hands --execute     commands the robot (only what the runner asks, within the bridge's limits)
#   deploy/hw/run_bridge.sh --fake                       no robot
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
dexmate="${DEXMATE:-$HOME/Desktop/Dexmate}"
export ROBOT_NAME="${ROBOT_NAME:-dm/vgce08fed0a4-1u}"
export ZENOH_CONFIG="${ZENOH_CONFIG:-$dexmate/dm_vgce08fed0a4-1u.dzcfg}"
exec "$dexmate/.venv/bin/python" "$here/bridge.py" --dexmate "$dexmate" "$@"
