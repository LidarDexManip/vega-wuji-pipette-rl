#!/usr/bin/env bash
# Start the read-only wrist D405 stream on the robot's Jetson (copies deploy/hw/d405_stream.py there first). Ctrl-C stops it.
# Needs ~/pipette_rs/env on the Jetson (Python 3.10 conda env with pyrealsense2 2.59.2, numpy, pillow).
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
jetson="${JETSON:-dexmate@192.168.50.20}"
scp -q "$here/d405_stream.py" "$here/d405_capture.py" "$jetson:pipette_rs/"
exec ssh -t "$jetson" "cd ~/pipette_rs && exec env/bin/python d405_stream.py $*"
