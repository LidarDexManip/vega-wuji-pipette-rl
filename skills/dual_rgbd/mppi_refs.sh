#!/bin/bash
# (12-12) Physically feasible versions of a take's kinematic references, by MPPI with an annealed virtual assist (mppi_chain.sh / mppi_ref.py).
#   mppi_refs.sh WORK NAME label[:order] ...       e.g.  mppi_refs.sh runs/dual_rgbd/20261211_231025_dual tube3 to_fist1 to_cap1:early,late
# For each label: skills/data/video_<NAME>_<label>  ->  skills/data/video_<NAME>_<label>_mppi_{ref,start,goal}.npz
#
# Two variants of the curriculum exist because neither is right for every motion (12-12, the tube regrasps):
#   late   the hold cost (the hand keeps two contacts on the object) counts only in the weak-assist and the real passes. Right when the motion
#          needs a loose grip early (cap pinch -> fist: the tube pivots in the pinch). With the hold cost from the start that segment ended 14 mm off.
#   early  the hold cost counts in every pass. Right when a grip has to be found that carries the object (fist -> cap pinch: the tube ends hanging
#          from the fingertips). With "late" that segment ended 34 mm off, and with no hold cost at all MPPI juggled the tube.
# The variants are tried in the given order (default late,early); the first that passes the acceptance test is kept, else the better one:
#   accepted = object never lost, end error <= 8 mm and <= 8 deg, fewer than two hand links on the object on <= 3 % of the steps.
# Working files in WORK/mppi/: <label>_open_* (reference commands played open loop), <label>__<variant>[_a<k>]_* (every pass of every variant
# tried), <label>_* (the kept result: _ref _start _goal, _rec.npz for the renderer, _log.json, _robust.json), <label>.variant, <label>.log.
# A label whose kept result exists is skipped. env: MPPI_ASSIST, MPPI_OPTS (see mppi_chain.sh), PY. About 11 min per variant for a 7 s segment.
set -u
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; C="$ROOT/skills/dual_rgbd"; PY="${PY:-$ROOT/.venv-rl-head/bin/python}"; export PY
[ $# -ge 3 ] || { sed -n 2,16p "$0"; exit 2; }
WORK="$(cd "$1" && pwd)"; NAME=$2; shift 2; D="$ROOT/skills/data"; M="$WORK/mppi"; mkdir -p "$M"; BASE="${MPPI_OPTS:---K 256 --H .4}"
TASK="${DUAL_TASK:-$("$PY" -c "import json,sys; print(json.load(open(sys.argv[1])).get('task','tasks/task_p01L4vtecG_left_take4_onilab'))" "$WORK/take.json" 2>/dev/null || echo tasks/task_p01L4vtecG_left_take4_onilab)}"
vopts() { case "$1" in late) echo "--hold-below 5";; early) echo "--hold-below 1000";; nohold) echo "--w-hold 0";; *) echo "unknown variant $1" >&2; exit 2;; esac; }
score() {   # -> "<accepted 0|1> <score>": score = end mm + end deg + half the p95 mm + 2 x the percentage of steps with fewer than two links (+1000 when lost)
    "$PY" - "$1" <<'PYEOF'
import json, sys
s = json.load(open(sys.argv[1]+'_log.json'))['summary']; c, x = s['centre_mm'], s['axis_deg']; u = 100.*s['steps_under2_links']/s['steps']
print(int((not s['dropped']) and c['end'] <= 8. and x['end'] <= 8. and u <= 3.), round(c['end']+x['end']+.5*c['p95']+2.*u+1000.*s['dropped'], 1))
PYEOF
}
echo "task $TASK | take $NAME | labels: $*"
for item in "$@"; do
    l="${item%%:*}"; order="late,early"; [ "$item" != "$l" ] && order="${item#*:}"; pre="$D/video_${NAME}_$l"
    [ -f "${pre}_ref.npz" ] || { echo "$l: no ${pre}_ref.npz"; continue; }
    [ -f "$M/${l}_ref.npz" ] && [ -f "$M/${l}_robust.json" ] && { echo "$l: done already ($(cat "$M/$l.variant" 2>/dev/null))"; continue; }
    echo "=== $l (variants: $order)"; best=""; bests=""
    "$PY" "$C/mppi_ref.py" "$TASK" "$pre" "$M/${l}_open" --open-loop --quiet > "$M/${l}_open.out" 2>&1 || { echo "$l: open-loop replay failed ($M/${l}_open.out)"; continue; }
    for v in ${order//,/ }; do
        if [ ! -f "$M/${l}__${v}_log.json" ]; then
            MPPI_OPTS="$BASE $(vopts "$v")" "$C/mppi_chain.sh" "$TASK" "$pre" "$M/${l}__$v" > "$M/${l}__$v.chain.log" 2>&1 || { echo "$l: variant $v failed ($M/${l}__$v.chain.log)"; continue; }
        fi
        echo "--- variant $v"; cat "$M/${l}__$v.chain.log"; read -r ok sc < <(score "$M/${l}__$v"); echo "variant $v: score $sc, $([ "$ok" = 1 ] && echo accepted || echo 'not accepted')"
        if [ -z "$best" ] || "$PY" -c "import sys; sys.exit(0 if float(sys.argv[1]) < float(sys.argv[2]) else 1)" "$sc" "$bests"; then best=$v; bests=$sc; fi
        [ "$ok" = 1 ] && { best=$v; break; }
    done
    [ -n "$best" ] || { echo "$l: no variant ran"; continue; }
    for e in _ref.npz _start.npz _goal.npz _rec.npz _log.json; do cp "$M/${l}__${best}$e" "$M/${l}$e"; done; echo "$best" > "$M/$l.variant"; echo "kept: $best"
    "$PY" "$C/mppi_robust.py" "$TASK" "$M/$l" --kin "$pre" > "$M/${l}_robust.txt" 2>&1; tail -1 "$M/${l}_robust.txt"
    for s in ref start goal; do cp "$M/${l}_$s.npz" "${pre}_mppi_$s.npz"; done
done
