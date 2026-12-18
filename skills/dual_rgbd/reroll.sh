#!/bin/bash
# (12-17) Redo the FINAL roll of a track_tex.sh run with the colour evidence taken only outside the WiLoR hand silhouette (roll_colour.py
# --hand-dil 9) and weighted 10x against the depth evidence of the top region. Why: fingers lying on the body pass the depth occlusion test
# and their skin was scored as band colour (20261217_152943 frames 69-76: roll 160 deg off with the colour weighted up; fine with the mask);
# with the mask the colour can be trusted more, which fixes fast in-hand spins the depth evidence gets 180 deg wrong (20261217_152233, e.g.
# frame 170, checked by the hook in the ZED view).
#   reroll.sh WORK TEX.npz [PROCS=8]   needs pip_ref.npz + roll_ev_2.npz (track_tex.sh). Keeps the previous final as pip_world_roll1.npz.
#   Prints the frames where the roll changed by > 30 deg; exit 0 = changed (the retarget must be redone), 3 = unchanged.
set -u
C="$(cd "$(dirname "$0")" && pwd)"; ROOT="$(cd "$C/../.." && pwd)"; TEX="$(realpath "$2")"; P="${3:-8}"; WORK="$(realpath "$1")"; cd "$WORK" || exit 1
PY="$ROOT/.venv-rl-head/bin/python"; export DUAL_WORK="$WORK" DUAL_SDF_GRID=1 OMP_NUM_THREADS=1
[ -f pip_world_roll1.npz ] || cp pip_world.npz pip_world_roll1.npz
"$PY" "$C/roll_colour.py" pip_ref.npz:x_raw col_ev_hm.npz --tex-file "$TEX" --hand-dil 9 --merge roll_ev_2.npz --w-col 10 --out-merged ev_hm.npz --procs $P > reroll.log 2>&1 || { echo "roll_colour failed (reroll.log)"; exit 1; }
"$PY" "$C/roll_vit.py" ev_hm.npz pip_ref.npz:x_raw pip_world_hm.npz --win 180 --w 5 --sigma 2.5 --huber 6 >> reroll.log 2>&1 || { echo "roll_vit failed (reroll.log)"; exit 1; }
"$PY" - <<'PYE' | tee -a reroll.log
import numpy as np, shutil, sys
df = lambda a, b: np.abs((a-b+180) % 360-180); runs = lambda m: [(int(q[0]), int(q[-1])) for q in np.split(np.flatnonzero(m), np.flatnonzero(np.diff(np.flatnonzero(m)) > 3)+1)] if m.any() else []
a = np.load('pip_world_roll1.npz')['roll_offset']; b = np.load('pip_world_hm.npz')['roll_offset']; d = df(a, b)
E = np.load('col_ev_hm.npz')['E']; off = np.load('col_ev_hm.npz')['offsets']; S = np.nansum(E-np.nanmin(E, 1, keepdims=True), 2); ok = np.isfinite(E).any(2).any(1)
best = off[np.argmin(np.where(np.isfinite(S), S, np.inf), 1)]; c = df(best, b)[ok]
print('reroll: changed by > 30 deg on %d frames %s | masked colour per-frame best vs new final: within 15 deg %.0f %%, off by > 90 deg %.0f %% %s' % ((d > 30).sum(), runs(d > 30)[:12], (c <= 15).mean()*100, (c > 90).mean()*100, runs(np.where(ok, df(best, b) > 90, False))[:12]))
shutil.copy('pip_world_hm.npz', 'pip_world.npz'); sys.exit(0 if (d > 30).any() else 3)
PYE
