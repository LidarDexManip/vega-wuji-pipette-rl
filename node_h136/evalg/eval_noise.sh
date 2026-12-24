#!/bin/bash
# eval_noise.sh RUN STEPS GPU : eval_quick.sh (136 clips x 12, nominal + randomised, no action noise = the standard) + the nominal evaluation WITH the training noise 0.03
# -> runs/RUN/eval_STEPS/summary_noise.txt
RUN=$1; N=$2; G=$3; RR=/data/jren313/vega-wuji-pipette-rl; D=$RR/tracker/runs/$RUN; O=$D/eval_$N; mkdir -p $O; source /data/jren313/env_rl.sh; cd $RR; PY=.venv-rl-head/bin/python
[ -f $D/model_$N.pt ] || { echo "no checkpoint $D/model_$N.pt"; exit 1; }
$PY -I /data/jren313/tmp/evalg/mk_eval_cfg.py $RUN $O || exit 1
ev() { CUDA_VISIBLE_DEVICES=$G $PY -I skills/eval_ihg.py $1 --per-goal $2 --voc 0 $3 --ckpt $D/model_$N.pt --record $4.npz > $4.log 2>&1; echo "$(basename $4) exit $?"; }
ev $O/cfg136.json 12 "" $O/nom; ev $O/cfg136.json 12 --dr $O/dr; ev $O/cfg136.json 12 "--act-noise 0.03" $O/nom_n003
{ echo "== $RUN checkpoint $N"; $PY -I /data/jren313/tmp/evalg/tab136.py $O/nom.npz $O/dr.npz; echo "-- nominal WITH action noise 0.03:"; $PY -I /data/jren313/tmp/evalg/tab136.py $O/nom_n003.npz; } > $O/summary_noise.txt 2>&1; cat $O/summary_noise.txt; echo EVAL FINISHED
