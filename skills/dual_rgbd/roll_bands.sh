#!/bin/bash
# Roll stage for a take whose pipette carries the printed colour bands (perception/calib_boards/pipette_roll_bands_A4_12.5mm.pdf).
#   cd WORK && roll_bands.sh [ROUNDS=3]      needs pip_flip.npz; writes pip_world.npz (final), pip_world_std.npz (the standard, depth-only
#   roll, kept for comparison), tex_final.npz (learned band texture), roll_bands.txt + check/roll_cmp.jpg (where the two disagree).
# The standard roll reads only the depth of the hook / button region; the body is near-symmetric, so per frame that evidence is ~180 deg
# ambiguous on a quarter of the frames and the +-60 deg window around pip_flip inherits pip_flip's errors. Here: learn the bands' colour per
# model point from the current poses, score 60 roll offsets per frame by colour in both cameras, add that to the depth evidence, Viterbi
# with an open window (+-180), relearn the texture from the result, repeat. Depth keeps the absolute roll honest (colour alone drifted
# 100 deg over 45 frames on the 12-11 evening take), colour removes the 180 deg ambiguity. Converges in 2-3 rounds (~1 min each).
set -e
C="$(cd "$(dirname "$0")" && pwd)"; PY="${PY:-$C/../../.venv-rl-head/bin/python}"; PROCS=${PROCS:-20}; N=${1:-3}
export DUAL_WORK="${DUAL_WORK:-$PWD}" MUJOCO_GL=${MUJOCO_GL:-egl} OMP_NUM_THREADS=1
[ -f pip_flip.npz ] || { echo "no pip_flip.npz in $PWD"; exit 1; }
[ -f roll_ev.npz ] || "$PY" "$C/roll_hmm.py" pip_flip.npz roll_free.npz --key x_raw --evidence roll_ev.npz --procs $PROCS > roll.log 2>&1
"$PY" "$C/roll_vit.py" roll_ev.npz pip_flip.npz:x_raw pip_world_std.npz --win 60 --w 5 --sigma 2.5 --huber 6 >> roll.log 2>&1
prev=pip_world_std.npz
for k in $(seq 1 $N); do
  "$PY" "$C/roll_colour.py" pip_flip.npz:x_raw col_ev$k.npz --tex $prev:x_raw --save-tex tex$k.npz --merge roll_ev.npz --w-col 1 --out-merged ev_m$k.npz --procs $PROCS > col$k.log 2>&1
  "$PY" "$C/roll_vit.py" ev_m$k.npz pip_flip.npz:x_raw pip_col$k.npz --win 180 --w 5 --sigma 2.5 --huber 6 >> roll.log 2>&1
  prev=pip_col$k.npz
done
cp $prev pip_world.npz; cp tex$N.npz tex_final.npz; mkdir -p check
"$PY" "$C/roll_bands_report.py" $N | tee roll_bands.txt
