#!/bin/bash
# (12-17) Object track of a take whose pipette carries the colour bands, with a FINISHED full-circle band texture (band_texture.py) instead of one
# learned from the take's own poses: replaces run.sh's track / flip / roll stages. Afterwards: run.sh REC WORK --from ret1.
#   track_tex.sh WORK TEX.npz [PROCS=24]          needs prep .. fuse (run.sh --to fuse); env DUAL_BLUE_RS, DUAL_ANY_TILT as for run.sh
#   1  tracker with the colour in the fit (--w-col .3) and in the score   -> track/*.npz, pip_track.npz (= pip_flip.npz: no 180 deg repair needed)
#   2  roll per frame from depth + band colour, open window               -> pip_r1.npz
#   3  refit of every frame from the corrected pose, Viterbi over all     -> pip_ref.npz
#   4  roll once more on that                                             -> pip_world.npz = final object track
# Why: on the 12-17 takes two of seven short ones had the pipette turned by 180 deg in part of the frames; the texture learned from those poses
# confirmed them. With the cameras only 50 deg apart both see the same side, so depth alone cannot tell the two rolls apart.
set -u
C="$(cd "$(dirname "$0")" && pwd)"; ROOT="$(cd "$C/../.." && pwd)"; TEX="$(realpath "$2")"; P="${3:-24}"; WORK="$(realpath "$1")"; cd "$WORK" || exit 1
PY="$ROOT/.venv-rl-head/bin/python"; export DUAL_WORK="$WORK" DUAL_SDF_GRID=1 MUJOCO_GL=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
log() { echo "[$(date +%T)] $*" | tee -a run.log; }; die() { log "FAILED: $*"; exit 1; }
N=$("$PY" -c "import numpy as np; print(len(np.load('hand_world.npz')['frames']))"); MINCH=${MINCH:-60}; NCH=$((N/MINCH)); [ $NCH -lt 1 ] && NCH=1; [ $NCH -gt $P ] && NCH=$P; CH=$(((N+NCH-1)/NCH)); NCH=$(((N+CH-1)/CH))
log "track_tex: $N frames, $NCH chunks of $CH, texture $TEX"; mkdir -p track
if [ ! -f pip_track.npz ]; then
  for s in $(seq 0 $CH $((N-1))); do e=$((s+CH+6)); [ $e -gt $N ] && e=$N
    [ -f track/track_$s.npz ] || "$PY" "$C/track_pip2.py" hand_world.npz track/track_$s.npz --frames $s:$e --tol 1e-4 --reinit 2.0 --tex "$TEX" --w-col .3 --w-cols 1 > track/track_$s.log 2>&1 & done; wait
  # every expected chunk must exist; extra candidate files (a repair's track/track_7000.npz etc.) are allowed and merged with the rest
  for s in $(seq 0 $CH $((N-1))); do [ -f track/track_$s.npz ] || die "track chunk $s (track/track_$s.log)"; done
  "$PY" "$C/merge_pip2.py" 'track/track_*.npz' pip_track.npz > track_merge.log 2>&1 || die "merge (track_merge.log)"; fi
cp pip_track.npz pip_flip.npz; log "tracked"
roll() {   # roll IN.npz OUT.npz TAG
  "$PY" "$C/roll_hmm.py" $1 roll_free_$3.npz --key x_raw --evidence roll_ev_$3.npz --procs $P > roll_$3.log 2>&1 || die "roll_hmm (roll_$3.log)"
  "$PY" "$C/roll_colour.py" $1:x_raw col_ev_$3.npz --tex-file "$TEX" --merge roll_ev_$3.npz --w-col 1 --out-merged ev_$3.npz --procs $P >> roll_$3.log 2>&1 || die "roll_colour (roll_$3.log)"
  "$PY" "$C/roll_vit.py" ev_$3.npz $1:x_raw $2 --win 180 --w 5 --sigma 2.5 --huber 6 >> roll_$3.log 2>&1 || die "roll_vit (roll_$3.log)"; }
roll pip_track.npz pip_r1.npz 1; log "roll 1"
mkdir -p refine; "$PY" "$C/refine_pose.py" refine/cand_100000.npz pip_r1.npz:x_raw pip_track.npz:x_raw --tex "$TEX" --procs $P > refine/refine.log 2>&1 || die "refine (refine/refine.log)"
for f in track/track_*.npz; do ln -sf "../$f" refine/cand_"$(basename "$f" | tr -dc 0-9)".npz; done
"$PY" "$C/merge_pip2.py" 'refine/cand_*.npz' pip_ref.npz > refine_merge.log 2>&1 || die "merge (refine_merge.log)"; log "refitted"
roll pip_ref.npz pip_world.npz 2; log "roll 2"
"$PY" - <<'PYE' | tee track_tex.txt | tee -a run.log
import numpy as np
from scipy.spatial.transform import Rotation as R
df = lambda a, b: np.abs((a-b+180) % 360-180); L = lambda f: np.load(f)['roll_offset']; runs = lambda m: [(int(q[0]), int(q[-1])) for q in np.split(np.flatnonzero(m), np.flatnonzero(np.diff(np.flatnonzero(m)) > 3)+1)] if m.any() else []
o1, o2 = L('pip_r1.npz'), L('pip_world.npz'); z = lambda f: R.from_rotvec(np.load(f)['x_raw'][:, :3]).apply([0, 0, 1.]); a = np.degrees(np.arccos(np.clip((z('pip_ref.npz')*z('pip_track.npz')).sum(1), -1, 1)))
print('roll the tracker had wrong by > 30 deg:', runs(df(o1, 0) > 30), '| left after the refit:', runs(df(o2, 0) > 30), '| refit moved the axis by > 3 deg:', runs(a > 3))
E = np.load('col_ev_2.npz')['E']; off = np.load('col_ev_2.npz')['offsets']
for nm, e in (('colour, both cameras', E), ('colour, RealSense', E[:, :, :1]), ('colour, ZED', E[:, :, 1:])):
    b = off[np.argmin(np.nansum(e-np.nanmin(e, 1, keepdims=True), 2), 1)]; c = df(b, o2); print('%-21s per-frame best vs final: p50 %.0f p90 %.0f deg, within 15 deg %.0f %%, off by > 90 deg %.0f %% %s' % (nm, np.median(c), np.percentile(c, 90), (c <= 15).mean()*100, (c > 90).mean()*100, runs(c > 90)[:12]))
PYE
