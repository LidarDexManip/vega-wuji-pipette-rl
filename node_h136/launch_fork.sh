#!/bin/bash
# launch_fork.sh NEW SRC GPU STOP_PID : fork run NEW from the RUNNING run SRC (last consistent 5-minute save), stop the training process STOP_PID (its waiter then evaluates its last
# checkpoint), start NEW on GPU with a waiter. Short names (h5, h2, ...). Only a GPU whose compute processes all belong to this user is used.
NEW=$1; SRC=$2; g=$3; STOP=$4; RR=/data/jren313/vega-wuji-pipette-rl; source /data/jren313/env_rl.sh; cd $RR; PY=.venv-rl-head/bin/python; N=kin_p01L4ihgH136WM; D=${N}${NEW}_left_g3
[ -f tracker/configs/$D.json ] || { echo "no config $D"; exit 1; }
$PY -I /data/jren313/tmp/fork_live.py ${N}${SRC}_left_g3 $D || { echo "fork failed"; exit 1; }
if [ -n "$STOP" ]; then kill $STOP; echo "stopped $STOP at $(date +%H:%M:%S)"; for i in $(seq 60); do sleep 3; kill -0 $STOP 2>/dev/null || break; done; sleep 5; fi
U=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F', ' -v g=$g '$1==g{print $2}'); bad=0
for p in $(nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader | awk -F', ' -v u=$U '$2==u{print $1}'); do [ "$(ps -o user= -p $p | tr -d ' ')" = "jren313" ] || bad=1; done
[ $bad = 1 ] && { echo "GPU $g has another user's process - $NEW NOT started"; exit 1; }
cd $RR/tracker; CUDA_VISIBLE_DEVICES=$g setsid nohup ../.venv-rl-head/bin/python -I train_tracker.py configs/$D.json > runs/$D/train.log 2>&1 < /dev/null & P=$!; cd $RR
setsid nohup bash /data/jren313/tmp/evalg/after_run.sh $D $P $g > tracker/runs/$D/eval_last.log 2>&1 < /dev/null &
echo "$NEW started on GPU $g pid $P waiter $!"; echo LAUNCH DONE
