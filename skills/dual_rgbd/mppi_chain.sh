#!/bin/bash
# (12-12) Physically feasible version of one kinematic reference: MPPI passes with a virtual assist on the object that is weakened to zero
# (mppi_ref.py; each pass starts from the residual of the one before). The last pass (assist 0) is real physics and is verified by an
# open-loop replay.
#   mppi_chain.sh TASK PREFIX OUT        PREFIX = skills/data/video_<NAME>_<label>   ->  OUT_{ref,start,goal}.npz, OUT_rec.npz, OUT_log.json
# env: MPPI_ASSIST (spring stiffness per pass, N/m, must end with 0; default "100 20 4 0"), MPPI_OPTS (mppi_ref.py options of the assisted
#      passes; default "--K 256 --H .4"), MPPI_LAST_OPTS (options of the last pass; default = MPPI_OPTS), PY.
set -u
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; C="$ROOT/skills/dual_rgbd"; PY="${PY:-$ROOT/.venv-rl-head/bin/python}"
[ $# -ge 3 ] || { sed -n 2,8p "$0"; exit 2; }
TASK=$1; PRE=$2; OUT=$3; ASSIST="${MPPI_ASSIST:-100 20 4 0}"; OPTS="${MPPI_OPTS:---K 256 --H .4}"; LAST="${MPPI_LAST_OPTS:-$OPTS}"; prev=""; t0=$(date +%s)
case "$ASSIST" in *" 0"|0) ;; *) echo "MPPI_ASSIST must end with 0 (the physical pass)"; exit 2;; esac
for k in $ASSIST; do
    if [ "$k" = 0 ]; then o="$OUT"; opt="$LAST"; else o="${OUT}_a$k"; opt="$OPTS"; fi
    "$PY" -u "$C/mppi_ref.py" "$TASK" "$PRE" "$o" $opt --assist "$k" ${prev:+--init "$prev"} --quiet > "$o.out" 2>&1 || { echo "pass with assist $k failed, see $o.out"; exit 1; }
    "$PY" - "$o" "$k" <<'PYEOF'
import json, sys
s = json.load(open(sys.argv[1]+'_log.json'))['summary']; c, x, r, f = s['centre_mm'], s['axis_deg'], s['roll_deg'], s['assist_force_in_object_weights']
print('assist %5s N/m | %s | centre p50 %5.1f p95 %5.1f end %5.1f mm | axis p50 %5.1f p95 %5.1f end %5.1f deg | roll p50 %5.1f end %6.1f deg | assist force p50 %.2f p95 %.2f x weight | links min %d, < 2 on %d steps | residual rms %.3f rad | %.0f s' % (
    sys.argv[2], 'LOST (> 60 mm off) at %.2f s' % s['drop_s'] if s['dropped'] else 'held', c['p50'], c['p95'], c['end'], x['p50'], x['p95'], x['end'], r['p50'], r['end'], f['p50'], f['p95'], s['links_min'], s['steps_under2_links'], s['residual_rad']['rms'], s['wall_s']), flush=True)
PYEOF
    prev="$o"
done
"$PY" "$C/mppi_ref.py" "$TASK" "$OUT" --verify; echo "total $(( $(date +%s)-t0 )) s"
