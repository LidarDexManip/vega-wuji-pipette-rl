#!/bin/bash
# Re-run the three retarget passes on a frame window and splice the result into the chunk files - after the hand (hand_world.npz) or the
# pipette track (pip_world.npz) was repaired on a few frames, or the solver went wrong there. Much cheaper than re-running whole chunks:
# ~17 s per frame for the three passes on one process.
#   cd WORK && reret.sh A:B      B exclusive; start a few frames before the trouble and run to where it is clearly over
# Each pass: retarget.py on A:B (same options as run.sh) -> splice_ret.py -> merge; the priors are rebuilt from the merged passes; then the
# check report and segments are written again. The first original of every touched chunk file stays in retN/bak/.
set -e
C="$(cd "$(dirname "$0")" && pwd)"; PY="${PY:-$C/../../.venv-rl-head/bin/python}"; [ $# -eq 1 ] || { sed -n 2,8p "$0"; exit 2; }
A=${1%:*}; B=${1#*:}; export DUAL_WORK="$PWD" MUJOCO_GL=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1; mkdir -p reret check
[ -f ret_dual.npz ] && [ -f hand_world.npz ] && [ -f pip_world.npz ] || { echo "run this in a finished work folder"; exit 1; }
pass() { local dir=$1 out=$2 warm=$3; shift 3
  "$PY" "$C/retarget.py" hand_world.npz pip_world.npz reret/${dir}_$A.npz --frames $A:$B --warm $warm "$@" ${DUAL_RET_OPTS:---tol 1e-4} > reret/${dir}_$A.log 2>&1
  "$PY" "$C/splice_ret.py" $dir reret/${dir}_$A.npz; "$PY" "$C/merge_ret.py" "$dir/ret_*.npz" $out > ${out%.npz}_merge.log 2>&1; echo "[$(date +%T)] $dir $A:$B done"; }
pass ret1 ret1.npz 10
"$PY" "$C/make_wrist_prior.py" ret1.npz wrist_prior.npz > priors.log 2>&1
pass ret2 ret2.npz 5 --wrist-prior wrist_prior.npz --w-wr 1.0
"$PY" "$C/make_finger_prior.py" ret1.npz ret2.npz wrist_prior.npz finger_prior.npz >> priors.log 2>&1
"$PY" -c "import numpy as np; W = dict(np.load('wrist_prior.npz')); W['q'] = np.load('finger_prior.npz')['q']; np.savez_compressed('wrist_prior3.npz', **W)"
pass ret3 ret_dual.npz 3 --wrist-prior wrist_prior3.npz --w-wr 1.0 --finger-prior finger_prior.npz --w-q 5
"$PY" "$C/check.py" "$PWD" > check/report.txt 2>&1; "$PY" "$C/segment.py" ret_dual.npz pip_world.npz segments.json >> check/report.txt 2>&1; echo "[$(date +%T)] check/report.txt rewritten"
