#!/bin/bash
# eval_run.sh RUN STEPS GPU : evaluate checkpoint model_STEPS.pt of tracker/runs/RUN on GPU (VOC 0): the 136 clips x 12 nominal + randomised, and the 53-member takes 10-15
# family (8 per member without noise, 48 per member with the training noise 0.03). Records + summary.txt in runs/RUN/eval_STEPS/.
RUN=$1; N=$2; G=$3; RR=/data/jren313/vega-wuji-pipette-rl; D=$RR/tracker/runs/$RUN; O=$D/eval_$N; mkdir -p $O; source /data/jren313/env_rl.sh; cd $RR; PY=.venv-rl-head/bin/python
[ -f $D/model_$N.pt ] || { echo "no checkpoint $D/model_$N.pt"; exit 1; }
$PY -I /data/jren313/tmp/evalg/mk_eval_cfg.py $RUN $O || exit 1
ev() { CUDA_VISIBLE_DEVICES=$G $PY -I skills/eval_ihg.py $1 --per-goal $2 --voc 0 $3 --ckpt $D/model_$N.pt --record $4.npz > $4.log 2>&1; echo "$(basename $4) exit $?"; }
ev $O/cfg136.json 12 "" $O/nom; ev $O/cfg136.json 12 --dr $O/dr; ev $O/cfgfe.json 8 "" $O/fe_n0; ev $O/cfgfe.json 48 "--act-noise 0.03" $O/fe_n003
{ echo "== $RUN checkpoint $N"; $PY -I /data/jren313/tmp/evalg/tab136.py $O/nom.npz $O/dr.npz; $PY -I /data/jren313/tmp/evalg/tabfe.py $O/fe_n0.npz $O/fe_n003.npz; } > $O/summary.txt 2>&1; cat $O/summary.txt; echo EVAL FINISHED
