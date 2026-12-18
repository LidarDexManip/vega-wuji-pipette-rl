#!/bin/bash
# third retarget pass: wrist prior + finger prior (smoothed pass-2 fingers), press pass tied to the touch solution -> rchunks6 -> ret_dual3.npz
cd "$(dirname "$0")"; PY=/home/jren313/Projects/vega-wuji-pipette-rl/.venv-rl-head/bin/python; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl
log() { echo "[$(date +%T)] $*"; }
mkdir -p rchunks6; log "retarget pass 3"
for s in $(seq 0 83 1649); do e=$((s+83)); [ $e -gt 1650 ] && e=1650
  [ -f rchunks6/ret_$s.npz ] || $PY retarget_dual3.py hand_world.npz pip_world4.npz rchunks6/ret_$s.npz --frames $s:$e --warm 3 --wrist-prior wrist_prior3.npz --w-wr 1.0 --finger-prior finger_prior.npz --w-q 5 > rchunks6/ret_$s.log 2>&1 &
done; wait
n=$(ls rchunks6/ret_*.npz 2>/dev/null | wc -l); log "retarget done: $n/20 chunks"; [ "$n" -eq 20 ] || { log "FAILED retarget"; exit 1; }
log "merge"; $PY merge_ret.py 'rchunks6/ret_*.npz' ret_dual3.npz > merge_ret3.log 2>&1 || { log "FAILED merge"; exit 1; }
log "ALL DONE"
