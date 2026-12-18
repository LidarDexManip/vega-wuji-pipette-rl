#!/bin/bash
# retarget on the final pipette track (pip_world4.npz): 20 chunks (warm 10) -> rchunks4/ret_*.npz -> ret_dual.npz
cd "$(dirname "$0")"; PY=/home/jren313/Projects/vega-wuji-pipette-rl/.venv-rl-head/bin/python; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl
log() { echo "[$(date +%T)] $*"; }
mkdir -p rchunks4; log "retarget"
for s in $(seq 0 83 1649); do e=$((s+83)); [ $e -gt 1650 ] && e=1650
  [ -f rchunks4/ret_$s.npz ] || $PY retarget_dual.py hand_world.npz pip_world4.npz rchunks4/ret_$s.npz --frames $s:$e --warm 10 > rchunks4/ret_$s.log 2>&1 &
done; wait
n=$(ls rchunks4/ret_*.npz 2>/dev/null | wc -l); log "retarget done: $n/20 chunks"; [ "$n" -eq 20 ] || { log "FAILED retarget"; exit 1; }
log "merge"; $PY merge_ret.py 'rchunks4/ret_*.npz' ret_dual.npz > merge_ret.log 2>&1 || { log "FAILED merge"; exit 1; }
log "ALL DONE"
