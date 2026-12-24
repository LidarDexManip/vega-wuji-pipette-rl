#!/bin/bash
# launch_cont.sh NEW SRC GPU SRC_PID : when the training process SRC_PID of run SRC has ended (it reached its step limit), fork run NEW from SRC's final save and start it on GPU with a waiter.
# Short names (i3, h5, ...). Only a GPU whose compute processes all belong to this user is used.
NEW=$1; SRC=$2; g=$3; SP=$4; RR=/data/jren313/vega-wuji-pipette-rl; source /data/jren313/env_rl.sh; cd $RR; PY=.venv-rl-head/bin/python; N=kin_p01L4ihgH136WM; D=${N}${NEW}_left_g3
[ -f tracker/configs/$D.json ] || { echo "no config $D"; exit 1; }
while ps -p $SP > /dev/null; do sleep 20; done; echo "$SRC ended at $(date +%H:%M:%S)"; sleep 10
$PY -I /data/jren313/tmp/fork_final.py ${N}${SRC}_left_g3 $D || { echo "fork failed"; exit 1; }
U=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F', ' -v g=$g '$1==g{print $2}'); bad=0
for p in $(nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader | awk -F', ' -v u=$U '$2==u{print $1}'); do [ "$(ps -o user= -p $p | tr -d ' ')" = "jren313" ] || bad=1; done
[ $bad = 1 ] && { echo "GPU $g has another user's process - $NEW NOT started"; exit 1; }
cd $RR/tracker; CUDA_VISIBLE_DEVICES=$g setsid nohup ../.venv-rl-head/bin/python -I train_tracker.py configs/$D.json > runs/$D/train.log 2>&1 < /dev/null & P=$!; cd $RR
setsid nohup bash /data/jren313/tmp/evalg/after_run.sh $D $P $g > tracker/runs/$D/eval_last.log 2>&1 < /dev/null &
echo "$NEW started on GPU $g pid $P waiter $!"; echo LAUNCH DONE
