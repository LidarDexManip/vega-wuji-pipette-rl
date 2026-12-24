#!/bin/bash
# eval_var.sh RUN STEPS GPU NAME 'DR_JSON' [PERTURB] : the 136-clip evaluation (12 worlds per clip, seed 7) of a checkpoint under a CUSTOM condition: the evaluation config's `dr` is replaced by
# DR_JSON (only the keys given are randomised / switched on; '{}' is not allowed - use eval_quick.sh for nominal), wrist pushes only when PERTURB = 1.
# -> runs/RUN/eval_STEPS/var_NAME/{cfg.json, rec.npz, summary.txt}. RUN = full folder name.
RUN=$1; N=$2; G=$3; NAME=$4; DRJ=$5; PERT=${6:-0}; RR=/data/jren313/vega-wuji-pipette-rl; D=$RR/tracker/runs/$RUN; O=$D/eval_$N/var_$NAME; mkdir -p $O; source /data/jren313/env_rl.sh; cd $RR; PY=.venv-rl-head/bin/python
[ -f $D/model_$N.pt ] || { echo "no checkpoint $D/model_$N.pt"; exit 1; }
[ -f $D/eval_$N/cfg136.json ] || $PY -I /data/jren313/tmp/evalg/mk_eval_cfg.py $RUN $D/eval_$N || exit 1
DRJ="$DRJ" PERT=$PERT $PY -I - $D/eval_$N/cfg136.json $O/cfg.json <<'P'
import json, os, sys
c = json.load(open(sys.argv[1])); c['dr'] = json.loads(os.environ['DRJ']); assert c['dr'], 'empty dr'
if os.environ['PERT'] != '1': c['extras'].pop('perturb', None)
json.dump(c, open(sys.argv[2], 'w'), indent=1); print('dr', c['dr'], '| pushes', 'perturb' in c['extras'])
P
CUDA_VISIBLE_DEVICES=$G $PY -I skills/eval_ihg.py $O/cfg.json --per-goal 12 --voc 0 --dr --ckpt $D/model_$N.pt --record $O/rec.npz > $O/rec.log 2>&1; echo "eval exit $?"
{ echo "== $RUN checkpoint $N | condition $NAME: dr $DRJ pushes $PERT"; $PY -I /data/jren313/tmp/evalg/tab136.py $O/rec.npz; } > $O/summary.txt 2>&1; cat $O/summary.txt; echo EVAL FINISHED
