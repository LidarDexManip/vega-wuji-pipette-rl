#!/bin/bash
# (12-15) Retarget passes 2-3 again WITH the palm contact term (retarget.py --w-ptouch): the palm side of the Wuji hand (palm plate + the four
# fingers' base links) is pulled onto the object wherever the human palm skin touches it. Needs in WORK: extr.npz, rec.txt, take.json, wilor_*.npz,
# hand_world.npz, pip_world.npz, ret1.npz, wrist_prior.npz (from pass 1).   palm_rerun.sh WORK CHUNK
#   ret2a  wrist prior weak (w_wr 0.1) + palm term: the wrist is free to bring the palm side onto the surface (it may hop; smoothed next)
#   wrist_prior_p.npz = make_wrist_prior.py on ret2a: the smooth palm-to-wrist relation now contains the palm contact
#   ret2   that prior at full weight + palm term;   ret3 -> ret_dual.npz  finger prior as in run.sh + palm term
set -u
C="$(cd "$(dirname "$0")" && pwd)"; ROOT="$(cd "$C/../.." && pwd)"; WORK="$(realpath "$1")"; CH="$2"; cd "$WORK" || exit 1
PY="$ROOT/.venv-rl-head/bin/python"; WP="${W_PTOUCH:-600} --palm-part ${PALM_PART:-side}"   # PALM_PART: side (plate or finger base links, whichever is nearer), plate (the palm plate itself), both
export DUAL_WORK="$WORK" MUJOCO_GL=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
N=$("$PY" -c "import numpy as np; print(len(np.load('hand_world.npz')['frames']))"); NCH=$(((N+CH-1)/CH))
log() { echo "[$(date +%T)] $*" | tee -a run.log; }; die() { log "FAILED: $*"; exit 1; }
retpass() { local dir=$1 out=$2 warm=$3; shift 3; mkdir -p "$dir"; [ -f "$out" ] && return
  for s in $(seq 0 $CH $((N-1))); do e=$((s+CH)); [ $e -gt $N ] && e=$N
    [ -f "$dir/ret_$s.npz" ] || "$PY" "$C/retarget.py" hand_world.npz pip_world.npz "$dir/ret_$s.npz" --frames $s:$e --warm $warm "$@" --tol 1e-4 > "$dir/ret_$s.log" 2>&1 &
  done; wait
  [ "$(ls "$dir"/ret_*.npz 2>/dev/null | wc -l)" -eq "$NCH" ] || die "$dir chunks"
  "$PY" "$C/merge_ret.py" "$dir/ret_*.npz" "$out" > "${out%.npz}_merge.log" 2>&1 || die "merge $out"; }
log "palm rerun: $N frames, $NCH chunks of $CH, w_ptouch $WP"
log "ret2a"; retpass ret2a ret2a.npz 5 --wrist-prior wrist_prior.npz --w-wr 0.1 --w-ptouch $WP
"$PY" "$C/make_wrist_prior.py" ret2a.npz wrist_prior_p.npz > priors.log 2>&1 || die wrist_prior_p
log "ret2"; retpass ret2 ret2.npz 5 --wrist-prior wrist_prior_p.npz --w-wr 1.0 --w-ptouch $WP
"$PY" "$C/make_finger_prior.py" ret1.npz ret2.npz wrist_prior_p.npz finger_prior.npz >> priors.log 2>&1 || die finger_prior
"$PY" -c "import numpy as np; W = dict(np.load('wrist_prior_p.npz')); W['q'] = np.load('finger_prior.npz')['q']; np.savez_compressed('wrist_prior3.npz', **W)" || die wrist_prior3
log "ret3"; retpass ret3 ret_dual.npz 3 --wrist-prior wrist_prior3.npz --w-wr 1.0 --finger-prior finger_prior.npz --w-q 5 --w-ptouch $WP
log "ALL DONE"
