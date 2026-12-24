#!/bin/bash
# eval_quick.sh RUN STEPS GPU : the two evaluations that define the goal - 136 clips x 12 nominal + randomised (the run's own gate, original DR ranges) -> runs/RUN/eval_STEPS/summary_quick.txt
RUN=$1; N=$2; G=$3; RR=/data/jren313/vega-wuji-pipette-rl; D=$RR/tracker/runs/$RUN; O=$D/eval_$N; mkdir -p $O; source /data/jren313/env_rl.sh; cd $RR; PY=.venv-rl-head/bin/python
[ -f $D/model_$N.pt ] || { echo "no checkpoint $D/model_$N.pt"; exit 1; }
$PY -I /data/jren313/tmp/evalg/mk_eval_cfg.py $RUN $O || exit 1
ev() { CUDA_VISIBLE_DEVICES=$G $PY -I skills/eval_ihg.py $1 --per-goal $2 --voc 0 $3 --ckpt $D/model_$N.pt --record $4.npz > $4.log 2>&1; echo "$(basename $4) exit $?"; }
ev $O/cfg136.json 12 "" $O/nom; ev $O/cfg136.json 12 --dr $O/dr
{ echo "== $RUN checkpoint $N"; $PY -I /data/jren313/tmp/evalg/tab136.py $O/nom.npz $O/dr.npz; } > $O/summary_quick.txt 2>&1; cat $O/summary_quick.txt; echo EVAL FINISHED
