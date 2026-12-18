#!/bin/bash
# (12-15) The three retarget passes with retarget2.py (object distance as one solid on a grid, analytic Jacobian, palm contact in every frame).
# Replaces run.sh's ret1 / ret2 / ret3 stages + palm_rerun.sh: ~1 min per pass on a 60 s take instead of 10-20.
#   retarget_fast.sh WORK [PROCS=24]      needs in WORK: extr.npz rec.txt take.json wilor_*.npz hand_world.npz pip_world.npz
#   RET_PALM  the palm options of every pass (default: palm plate on the surface in every frame); RET_PALM=" " = no palm term
#   ret1  free pass   ->  wrist_prior.npz (smooth human-palm -> Wuji-wrist relation)   ->  ret2  wrist prior
#   ->  finger_prior.npz (smoothed fingers)  ->  ret3 = ret_dual.npz
set -u
C="$(cd "$(dirname "$0")" && pwd)"; ROOT="$(cd "$C/../.." && pwd)"; WORK="$(realpath "$1")"; P="${2:-24}"; cd "$WORK" || exit 1
PY="$ROOT/.venv-rl-head/bin/python"; PALM="${RET_PALM:---w-ptouch 600 --palm-part plate --palm-always}"
export DUAL_WORK="$WORK" MUJOCO_GL=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
N=$("$PY" -c "import numpy as np; print(len(np.load('hand_world.npz')['frames']))"); CH=$(((N+P-1)/P)); NCH=$(((N+CH-1)/CH))
log() { echo "[$(date +%T)] $*" | tee -a run.log; }; die() { log "FAILED: $*"; exit 1; }
"$PY" -c "import sys; sys.path.insert(0, '$C'); import pip_model as pm; pm.make_sdf_grid()" || die "distance grid"   # built once per object model, then read from the cache by every chunk
retpass() { local dir=$1 out=$2 warm=$3; shift 3; mkdir -p "$dir"; [ -f "$out" ] && return
  for s in $(seq 0 $CH $((N-1))); do e=$((s+CH)); [ $e -gt $N ] && e=$N
    [ -f "$dir/ret_$s.npz" ] || "$PY" "$C/retarget2.py" hand_world.npz pip_world.npz "$dir/ret_$s.npz" --frames $s:$e --warm $warm "$@" > "$dir/ret_$s.log" 2>&1 &
  done; wait
  [ "$(ls "$dir"/ret_*.npz 2>/dev/null | wc -l)" -eq "$NCH" ] || die "$dir chunks (see $WORK/$dir/*.log)"
  "$PY" "$C/merge_ret.py" "$dir/ret_*.npz" "$out" > "${out%.npz}_merge.log" 2>&1 || die "merge $out"; }
log "retarget_fast: $N frames, $NCH chunks of $CH, palm: $PALM"
log "ret1"; retpass ret1 ret1.npz 10 $PALM
"$PY" "$C/make_wrist_prior.py" ret1.npz wrist_prior.npz > priors.log 2>&1 || die wrist_prior
log "ret2"; retpass ret2 ret2.npz 5 --wrist-prior wrist_prior.npz --w-wr 1.0 $PALM
"$PY" "$C/make_finger_prior.py" ret1.npz ret2.npz wrist_prior.npz finger_prior.npz >> priors.log 2>&1 || die finger_prior
"$PY" -c "import numpy as np; W = dict(np.load('wrist_prior.npz')); W['q'] = np.load('finger_prior.npz')['q']; np.savez_compressed('wrist_prior3.npz', **W)" || die wrist_prior3
log "ret3"; retpass ret3 ret_dual.npz 3 --wrist-prior wrist_prior3.npz --w-wr 1.0 --finger-prior finger_prior.npz --w-q 5 $PALM
log "retarget_fast done"
