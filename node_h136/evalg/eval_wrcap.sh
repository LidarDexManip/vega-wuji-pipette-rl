#!/bin/bash
# eval_wrcap.sh RUN STEPS GPU SCALE_RAD SCALE_M : TEST ONLY - the goal's two evaluations (136 clips x 12, nominal + randomised) with the wrist offset scale changed at evaluation
# (spec.wrist_action.scale_rad / scale_m; the run's own values are 0.075 rad / 0.015 m: the same policy output then gives a smaller wrist offset) -> runs/RUN/eval_STEPS/wrcap_<rad>_<m>/summary.txt
RUN=$1; N=$2; G=$3; SR=$4; SM=$5; RR=/data/jren313/vega-wuji-pipette-rl; D=$RR/tracker/runs/$RUN; O=$D/eval_$N/wrcap_${SR}_${SM}; mkdir -p $O; source /data/jren313/env_rl.sh; cd $RR; PY=.venv-rl-head/bin/python
[ -f $D/model_$N.pt ] || { echo "no checkpoint $D/model_$N.pt"; exit 1; }
$PY -I /data/jren313/tmp/evalg/mk_eval_cfg.py $RUN $O || exit 1
$PY -I -c "
import json; c=json.load(open('$O/cfg136.json')); w=c['ihg']['spec']['wrist_action']; print('wrist_action before', w); w['scale_rad']=float('$SR'); w['scale_m']=float('$SM'); print('after', w); json.dump(c, open('$O/cfg136.json','w'), indent=1)"
ev() { CUDA_VISIBLE_DEVICES=$G $PY -I skills/eval_ihg.py $1 --per-goal 12 --voc 0 $2 --ckpt $D/model_$N.pt --record $3.npz > $3.log 2>&1; echo "$(basename $3) exit $?"; }
ev $O/cfg136.json "" $O/nom; ev $O/cfg136.json --dr $O/dr
{ echo "== $RUN checkpoint $N | TEST: wrist offset scale at evaluation $SR rad / $SM m (trained with 0.075 / 0.015)"; $PY -I /data/jren313/tmp/evalg/tab136.py $O/nom.npz $O/dr.npz; } > $O/summary.txt 2>&1; cat $O/summary.txt; echo EVAL FINISHED
