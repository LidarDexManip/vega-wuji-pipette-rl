#!/bin/bash
# RL references from a finished run.sh work folder.
#   skills/dual_rgbd/build_refs.sh WORK NAME label:a:b [label:a:b ...]        e.g.  ... runs/dual_rgbd/20261211_140035_dual dual slide:0:470 rot_ccw:500:965
# -> skills/data/video_<NAME>_<label>_{ref,start,goal}.npz ; inputs, logs and open-loop replays in skills/data/video_<NAME>_src/
# Per segment: skills/build_video_ref.py --wrist video --pip-cam pip_world.npz --pip-world (start at the recorded tilt, wrist motion from the
# video, arm IK, settled start state). The deliverable is the KINEMATIC reference (user, 12-11: "a good reference without physics engine is
# enough"); REPLAY=1 adds the open-loop physics replay at voc 0 and 1 as an extra diagnostic (off by default).
# If the arm cannot follow the wrist path from the default start (arm IK error >
# IK_MAX_MM, default 2 mm: the wrist joints sit at their limits), the start place + heading are searched (8 places x 17 headings in parallel,
# no replay) and the segment is rebuilt from the best one. The places are for the arm of tasks/task_p01L4vtecG_left_take4_rp and the tasks made from it.
# Task (object) and recorded hand come from WORK/take.json (run.sh); a left-hand take is built without the right-to-left mirror.
# SETTLE_FADE (s, default 0.5 = the pre-hold): the start settle shifts the pipette in the hand by 0-4 mm (11 mm once); carried through the clip, as
# build_video_ref.py does by default, that shift lifts the palm plate off the surface in every frame (12-15: plate within 1 mm on 41 % of a clip
# whose retarget had 93 %). With the fade the reference returns to the retargeted relation during the pre-hold. SETTLE_FADE=0 = the old behaviour.
# The same search runs when the default start gives no start at all (build_video_ref.py stops). Only files written by THIS run count: an older
# reference with the same label is never reported as the new result (12-12: a rebuilt window silently kept the previous window's file).
set -u
C="$(cd "$(dirname "$0")" && pwd)"; ROOT="$(cd "$C/../.." && pwd)"; [ $# -ge 3 ] || { sed -n 2,9p "$0"; exit 2; }
WORK="$(realpath "$1")"; NAME="$2"; shift 2; cd "$ROOT" || exit 1
PY="${PY:-$ROOT/.venv-rl-head/bin/python}"; IK_MAX_MM="${IK_MAX_MM:-2}"; REPLAY="${REPLAY:-0}"; export MUJOCO_GL=egl OMP_NUM_THREADS=2
take() { "$PY" -c "import json, sys; print(json.load(open(sys.argv[1])).get(sys.argv[2], sys.argv[3]))" "$WORK/take.json" "$1" "$2" 2>/dev/null || echo "$2"; }   # run.sh's take.json: task (object) and recorded hand
TASK="${DUAL_TASK:-$(take task tasks/task_p01L4vtecG_left_take4_onilab)}"; HAND="$(take hand right)"
SRC="skills/data/video_${NAME}_src"; mkdir -p "$SRC/search"; STAMP="$SRC/.stamp_$$"; : > "$STAMP"; trap 'rm -f "$STAMP"' EXIT
for f in ret_dual.npz pip_world.npz; do [ -f "$WORK/$f" ] || { echo "missing $WORK/$f (run.sh not finished?)"; exit 1; }; cp "$WORK/$f" "$SRC/$f"; done
[ -f "$WORK/segments.json" ] && cp "$WORK/segments.json" "$SRC/"
PIPW="$SRC/pip_world.npz"
if [ "$HAND" = left ]; then   # build_video_ref.py mirrors the camera world (a right-hand video onto the scene's physical left hand). A left-hand take is used as
  PIPW="$SRC/pip_world_premirror.npz"   # recorded (retarget.py did not mirror it either): hand it the poses mirrored once more, so that its mirror gives back the recorded ones
  "$PY" -c "
import sys, numpy as np; from scipy.spatial.transform import Rotation as R
z = dict(np.load(sys.argv[1], allow_pickle=True)); Mx, Mp = np.diag([-1., 1., 1.]), np.diag([1., -1., 1.]); x = z['x']
z['x'] = np.c_[R.from_matrix(Mx@R.from_rotvec(x[:, :3]).as_matrix()@Mp).as_rotvec(), x[:, 3:]@Mx]; np.savez_compressed(sys.argv[2], **z)" "$SRC/pip_world.npz" "$PIPW" || exit 1; fi
echo "task $TASK | recorded hand $HAND$([ "$HAND" = left ] && echo ' (not mirrored)')"
# (12-18) start checks, on by default: TABLE_CLEAR (mm, default 1) = the start search keeps the arm out of the table / racks along the whole
# wrist path; START_CHECK (default 4,5,6,3) = the settled start must agree with the retarget (relation mm / deg, fingers deg, frame-0 penetration
# mm), else the next candidate is settled. Set either to "" to switch it off. PASS also needs the arm within TABLE_CLEAR of the table / racks
# at the search and along the reference arm path (12-18 evening; before that a start 4 mm in the table could PASS). A FAILED start check from
# the default start runs the start place search below, like a high arm IK error; "start check: ... FAILED" still in the final log = no start
# place / heading passed at this start frame: try later start frames (runs/dual_rgbd/hf_1218/fix/fix_search.py does that search).
CHK=""; [ -n "${TABLE_CLEAR-1}" ] && CHK="--table-clear ${TABLE_CLEAR-1}"; [ -n "${START_CHECK-4,5,6,3}" ] && CHK="$CHK --start-check ${START_CHECK-4,5,6,3}"
B="$PY -I skills/build_video_ref.py $TASK $SRC/ret_dual.npz"; V="--wrist video --pip-cam $PIPW --pip-world --settle-fade ${SETTLE_FADE:-0.5} $CHK"
ik() { [ "$1" -nt "$STAMP" ] || return 0; "$PY" -I -c "import json, sys, numpy as np; m = json.loads(str(np.load(sys.argv[1], allow_pickle=True)['meta'])); print(m['wrist']['ik_max_mm'], *m['start']['place'], m['start']['heading_deg'], int(m['start'].get('check', {}).get('passed', True)))" "$1" 2>/dev/null; }   # ik x y z heading passed
build() {   # build LABEL A B [extra build_video_ref.py arguments]
  local l=$1 a=$2 b=$3 rp=""; shift 3; [ "$REPLAY" = 1 ] && rp="--replay --voc 0 1 --save-replay $SRC/replay_$l.npz"
  $B "skills/data/video_${NAME}_$l" --frames $a:$b $V $rp "$@" > "$SRC/build_$l.log" 2>&1; }
for seg in "$@"; do IFS=: read -r l a b <<< "$seg"; build $l $a $b & done; wait
# headings searched: the whole circle at 7.5 deg (12-17: the takes with the cameras 49 deg apart need -150..-90 deg; the old 45..165 range found
# no start at all for them). SEARCH_YAWS="45,52.5,..." restricts it.
YAWS="${SEARCH_YAWS:-$("$PY" -c "print(','.join('%g' % (-180+7.5*i) for i in range(48)))")}"
for seg in "$@"; do IFS=: read -r l a b <<< "$seg"; out="skills/data/video_${NAME}_$l"; r=($(ik "${out}_ref.npz"))
  if [ ${#r[@]} -lt 1 ] || [ "${r[5]:-1}" = 0 ] || "$PY" -c "import sys; sys.exit(0 if float('${r[0]}') > float('$IK_MAX_MM') else 1)"; then
    if [ ${#r[@]} -lt 1 ]; then echo "$l: no result from the default start ($(tail -n 1 "$SRC/build_$l.log" | cut -c1-120)) -> searching the start place"
    elif [ "${r[5]:-1}" = 0 ]; then echo "$l: start check $(grep -m 1 '^start check' "$SRC/build_$l.log" | sed 's/.*| FAILED/FAILED/' | cut -c1-160) from the default start -> searching the start place"
    else echo "$l: arm IK error ${r[0]} mm from the default start -> searching the start place"; fi; i=0
    for v in "0.307 -0.163 0.868|0.10 0.10 0.08" "0.357 -0.213 0.908|0.05 0.05 0.04" "0.407 -0.263 0.948|0.05 0.05 0.04" "0.357 -0.213 0.788|0.05 0.05 0.04" "0.257 -0.213 0.868|0.05 0.05 0.04" "0.457 -0.163 0.868|0.05 0.05 0.04" "0.357 -0.063 0.868|0.05 0.05 0.04" "0.357 -0.363 0.868|0.05 0.05 0.04"; do
      i=$((i+1)); $B "$SRC/search/${l}_s$i" --frames $a:$b $V --place ${v%%|*} --place-search ${v#*|} --yaws="$YAWS" > "$SRC/search/${l}_s$i.log" 2>&1 &
    done; wait
    best=$(for i in 1 2 3 4 5 6 7 8; do s=($(ik "$SRC/search/${l}_s${i}_ref.npz")); [ ${#s[@]} -ge 6 ] && echo "$((1-s[5])) ${s[*]}"; done | sort -k1,1g -k2,2g | head -n 1 | cut -d' ' -f2-); s=($best)   # passed first, then the lowest arm IK error
    [ ${#s[@]} -ge 6 ] || { echo "$l: BUILD FAILED: no start place found (see $SRC/build_$l.log and $SRC/search/${l}_s*.log)"; continue; }
    [ "${s[5]}" = 1 ] || echo "$l: no searched start place passed the start check -> keeping the lowest arm IK error; try later start frames"
    echo "$l: best start place ${s[1]} ${s[2]} ${s[3]} heading ${s[4]} -> arm IK error ${s[0]} mm; rebuilding"
    build $l $a $b --place ${s[1]} ${s[2]} ${s[3]} --place-search 0 0 0 --yaws=${s[4]} --start-tries 1; r=($(ik "${out}_ref.npz"))   # one place + heading: all candidates are the same
  fi
  [ ${#r[@]} -ge 1 ] || { echo "$l: BUILD FAILED (see $SRC/build_$l.log)"; tail -n 3 "$SRC/build_$l.log"; continue; }
  echo "== $l (frames $a:$b): arm IK error max ${r[0]} mm"; grep -E "^start|^settled|^wrist|replay voc|DROP|held" "$SRC/build_$l.log" | cut -c1-330
  "$PY" "$C/ref_diag.py" "$out" 2>/dev/null | tail -n 4 | cut -c1-330
done
