#!/bin/bash
# (12-17) End-swap repair for takes where the pipette turns over (DUAL_ANY_TILT=1): the tracker can hold the axis upside down (tip up in
# the image, tip down in the model) for a stretch. Every frame is refitted from its current pose AND from that pose turned 180 deg about
# the body's x axis through the body centre (ends swapped), with the tracker's own fit (refine_pose.py); those candidates join the existing
# ones in a Viterbi merge (merge_pip2.py), then the roll is estimated again as in track_tex.sh.
# RESULT on 20261217_153031 (12-17): it made things worse - the fit prefers "nozzle down" also where the tip is up (checked by eye);
# kept as a starting point, do not use its output without an end detector.
#   endswap.sh WORK TEX.npz [PROCS=5]   needs track_tex.sh's outputs (pip_ref.npz, refine/). Writes pip_world_sw.npz (+ pip_ref_sw.npz, swap/);
#   does not touch pip_world.npz.
set -u
C="$(cd "$(dirname "$0")" && pwd)"; ROOT="$(cd "$C/../.." && pwd)"; TEX="$(realpath "$2")"; P="${3:-5}"; WORK="$(realpath "$1")"; cd "$WORK" || exit 1
PY="$ROOT/.venv-rl-head/bin/python"; export DUAL_WORK="$WORK" DUAL_SDF_GRID=1 MUJOCO_GL=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p swap/c
"$PY" -c "
import sys; sys.path.insert(0, '$C'); import numpy as np, pip_model as pm
from scipy.spatial.transform import Rotation as R
z = np.load('pip_ref.npz'); x = z['x_raw']; Rw = R.from_rotvec(x[:, :3]); Rs = Rw*R.from_euler('x', 180, degrees=True)
t = x[:, 3:]+Rw.apply(pm.CTR)-Rs.apply(pm.CTR); np.savez('swap/start_swap.npz', x_raw=np.c_[Rs.as_rotvec(), t], frames=z['frames'])
print('swapped starts', len(x))" || exit 1
[ -f swap/cand_200000.npz ] || "$PY" "$C/refine_pose.py" swap/cand_200000.npz pip_ref.npz:x_raw swap/start_swap.npz:x_raw --tex "$TEX" --procs $P > swap/refine.log 2>&1 || { echo "refine failed (swap/refine.log)"; exit 1; }
for f in refine/cand_*.npz; do ln -sf "$(realpath $f)" swap/c/$(basename $f); done; ln -sf "$(realpath swap/cand_200000.npz)" swap/c/cand_200000.npz
"$PY" "$C/merge_pip2.py" 'swap/c/cand_*.npz' pip_ref_sw.npz > swap/merge.log 2>&1 || { echo "merge failed (swap/merge.log)"; exit 1; }
"$PY" "$C/roll_hmm.py" pip_ref_sw.npz roll_free_sw.npz --key x_raw --evidence roll_ev_sw.npz --procs $P > swap/roll.log 2>&1 || exit 1
"$PY" "$C/roll_colour.py" pip_ref_sw.npz:x_raw col_ev_sw.npz --tex-file "$TEX" --merge roll_ev_sw.npz --w-col 1 --out-merged ev_sw.npz --procs $P >> swap/roll.log 2>&1 || exit 1
"$PY" "$C/roll_vit.py" ev_sw.npz pip_ref_sw.npz:x_raw pip_world_sw.npz --win 180 --w 5 --sigma 2.5 --huber 6 >> swap/roll.log 2>&1 || exit 1
"$PY" -c "
import numpy as np; from scipy.spatial.transform import Rotation as R
up = lambda f: R.from_rotvec(np.load(f)['x'][:, :3]).apply([0, 0, 1.]); a, b = up('pip_world.npz'), up('pip_world_sw.npz'); d = np.degrees(np.arccos(np.clip((a*b).sum(1), -1, 1)))
m = d > 90; r = [(int(q[0]), int(q[-1])) for q in np.split(np.flatnonzero(m), np.flatnonzero(np.diff(np.flatnonzero(m)) > 3)+1)] if m.any() else []
print('ends swapped against pip_world.npz on %d frames %s' % (m.sum(), r[:30]))
for nm, u in (('old', a), ('new', b)): print(nm, 'tilt every 15th', np.degrees(np.arccos(np.clip(u[::15, 2], -1, 1))).round().astype(int).tolist())"
