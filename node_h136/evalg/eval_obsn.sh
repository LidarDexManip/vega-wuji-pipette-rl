#!/bin/bash
# eval_obsn.sh RUN STEPS GPU NAME 'OBS_NOISE_JSON' : the standard evaluation (136 clips x 12 worlds, seed 7, nominal + randomised) of a checkpoint with keys of ihg.spec.obs_noise replaced by
# OBS_NOISE_JSON (merged over the run's evaluation config), e.g. '{"ref_obj": true, "wrist_mm": 2, "wrist_deg": 2}' = the two reference channels noisy (an older teacher under the new
# condition), or '{"ref_obj": false, "wrist_mm": 0, "wrist_deg": 0}' = noise-free channels (a new teacher under the old condition).
# -> runs/RUN/eval_STEPS/obsn_NAME/{cfg.json, nom.npz, dr.npz, summary.txt}. RUN = full folder name.
RUN=$1; N=$2; G=$3; NAME=$4; OJ=$5; RR=/data/jren313/vega-wuji-pipette-rl; D=$RR/tracker/runs/$RUN; O=$D/eval_$N/obsn_$NAME; mkdir -p $O; source /data/jren313/env_rl.sh; cd $RR; PY=.venv-rl-head/bin/python
[ -f $D/model_$N.pt ] || { echo "no checkpoint $D/model_$N.pt"; exit 1; }
[ -f $D/eval_$N/cfg136.json ] || $PY -I /data/jren313/tmp/evalg/mk_eval_cfg.py $RUN $D/eval_$N || exit 1
OJ="$OJ" $PY -I - $D/eval_$N/cfg136.json $O/cfg.json <<'P'
import json, os, sys
c = json.load(open(sys.argv[1])); sp = c['ihg']['spec']; sp['obs_noise'] = {**(sp.get('obs_noise') or {}), **json.loads(os.environ['OJ'])}
json.dump(c, open(sys.argv[2], 'w'), indent=1); print('obs_noise', sp['obs_noise'])
P
ev() { CUDA_VISIBLE_DEVICES=$G $PY -I skills/eval_ihg.py $O/cfg.json --per-goal 12 --voc 0 $1 --ckpt $D/model_$N.pt --record $2.npz > $2.log 2>&1; echo "$(basename $2) exit $?"; }
ev "" $O/nom; ev --dr $O/dr
{ echo "== $RUN checkpoint $N | obs_noise override $NAME: $OJ"; $PY -I /data/jren313/tmp/evalg/tab136.py $O/nom.npz $O/dr.npz; } > $O/summary.txt 2>&1; cat $O/summary.txt; echo EVAL FINISHED
