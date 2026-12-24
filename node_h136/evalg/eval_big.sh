#!/bin/bash
# eval_big.sh RUN STEPS GPU SEED N : the goal's two evaluations again with another random seed and N worlds per clip (136 clips, nominal + randomised; the run's own gate, original DR ranges)
# -> runs/RUN/eval_STEPS/big_s<SEED>_n<N>/summary_big.txt
RUN=$1; N=$2; G=$3; SEED=$4; PG=$5; RR=/data/jren313/vega-wuji-pipette-rl; D=$RR/tracker/runs/$RUN; O=$D/eval_$N/big_s${SEED}_n$PG; mkdir -p $O; source /data/jren313/env_rl.sh; cd $RR; PY=.venv-rl-head/bin/python
[ -f $D/model_$N.pt ] || { echo "no checkpoint $D/model_$N.pt"; exit 1; }
$PY -I /data/jren313/tmp/evalg/mk_eval_cfg.py $RUN $O || exit 1
ev() { CUDA_VISIBLE_DEVICES=$G $PY -I skills/eval_ihg.py $1 --per-goal $PG --seed $SEED --voc 0 $2 --ckpt $D/model_$N.pt --record $3.npz > $3.log 2>&1; echo "$(basename $3) exit $?"; }
ev $O/cfg136.json "" $O/nom; ev $O/cfg136.json --dr $O/dr
{ echo "== $RUN checkpoint $N | seed $SEED | $PG worlds per clip"; $PY -I /data/jren313/tmp/evalg/tab136.py $O/nom.npz $O/dr.npz; } > $O/summary_big.txt 2>&1; cat $O/summary_big.txt; echo EVAL FINISHED
