#!/bin/bash
# second retarget pass with the wrist prior (make_wrist_prior.py on ret_dual.npz): 20 chunks (warm 5) -> rchunks5/ret_*.npz -> ret_dual2.npz
cd "$(dirname "$0")"; PY=/home/jren313/Projects/vega-wuji-pipette-rl/.venv-rl-head/bin/python; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl
log() { echo "[$(date +%T)] $*"; }
mkdir -p rchunks5; log "retarget pass 2"
for s in $(seq 0 83 1649); do e=$((s+83)); [ $e -gt 1650 ] && e=1650
  [ -f rchunks5/ret_$s.npz ] || $PY retarget_dual2.py hand_world.npz pip_world4.npz rchunks5/ret_$s.npz --frames $s:$e --warm 5 --wrist-prior wrist_prior.npz --w-wr 1.0 > rchunks5/ret_$s.log 2>&1 &
done; wait
n=$(ls rchunks5/ret_*.npz 2>/dev/null | wc -l); log "retarget done: $n/20 chunks"; [ "$n" -eq 20 ] || { log "FAILED retarget"; exit 1; }
log "merge"; $PY merge_ret.py 'rchunks5/ret_*.npz' ret_dual2.npz > merge_ret2.log 2>&1 || { log "FAILED merge"; exit 1; }
log "ALL DONE"
