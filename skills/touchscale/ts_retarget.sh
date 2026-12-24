#!/bin/bash
# (12-18) The three retarget passes of skills/dual_rgbd/retarget_fast.sh with ts_retarget.py on a TouchScale work folder, as ONE chunk (a short
# window: ~0.3 s per frame and pass; one chunk has no chunk-boundary finger hops).
#   ts_retarget.sh WORK OUTDIR [ts_retarget.py options for every pass, e.g. --w-ptouch 600 --palm-part plate --palm-ramp 7,11 | --tactile tactile.npz]
#   -> OUTDIR/ret1.npz, wrist_prior.npz, ret2.npz, finger_prior.npz, ret.npz (= the final retarget), *.log
set -u
C="$(cd "$(dirname "$0")" && pwd)"; ROOT="$(cd "$C/../.." && pwd)"; WORK="$(realpath "$1")"; OUT="$(realpath -m "$2")"; shift 2; cd "$WORK" || exit 1; mkdir -p "$OUT"
PY="$ROOT/.venv-rl-head/bin/python"; DR="$ROOT/skills/dual_rgbd"
export DUAL_WORK="$WORK" MUJOCO_GL=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
die() { echo "FAILED: $*"; exit 1; }
"$PY" -I "$C/ts_retarget.py" hand_cam.npz pip_cam.npz "$OUT/ret1.npz" "$@" > "$OUT/ret1.log" 2>&1 || die ret1
"$PY" -I "$DR/make_wrist_prior.py" "$OUT/ret1.npz" "$OUT/wrist_prior.npz" > "$OUT/priors.log" 2>&1 || die wrist_prior
"$PY" -I "$C/ts_retarget.py" hand_cam.npz pip_cam.npz "$OUT/ret2.npz" --wrist-prior "$OUT/wrist_prior.npz" --w-wr 1.0 "$@" > "$OUT/ret2.log" 2>&1 || die ret2
"$PY" -I "$DR/make_finger_prior.py" "$OUT/ret1.npz" "$OUT/ret2.npz" "$OUT/wrist_prior.npz" "$OUT/finger_prior.npz" >> "$OUT/priors.log" 2>&1 || die finger_prior
"$PY" -I -c "import numpy as np; W = dict(np.load('$OUT/wrist_prior.npz')); W['q'] = np.load('$OUT/finger_prior.npz')['q']; np.savez_compressed('$OUT/wrist_prior3.npz', **W)" || die wrist_prior3
"$PY" -I "$C/ts_retarget.py" hand_cam.npz pip_cam.npz "$OUT/ret.npz" --wrist-prior "$OUT/wrist_prior3.npz" --w-wr 1.0 --finger-prior "$OUT/finger_prior.npz" --w-q 5 "$@" > "$OUT/ret3.log" 2>&1 || die ret3
echo "done: $OUT/ret.npz"
