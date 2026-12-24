#!/bin/bash
# auto_eval.sh RUN PID GPU FROM : while the training process PID lives, run eval_quick.sh on every checkpoint model_<steps>.pt of RUN (full folder name) with steps >= FROM that has no eval_<steps>
# folder yet, one after another on GPU (only if every compute process on that GPU is this user's); stops after the process ended and nothing is left.
RUN=$1; P=$2; G=$3; FROM=$4; D=/data/jren313/vega-wuji-pipette-rl/tracker/runs/$RUN; cd /data/jren313/tmp/evalg
while true; do
  todo=""; for f in $(ls $D | grep -E '^model_[0-9]+\.pt$' | sed 's/model_//;s/\.pt//' | sort -n); do [ $f -ge $FROM ] && [ ! -d $D/eval_$f ] && { todo=$f; break; }; done
  if [ -n "$todo" ]; then
    U=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F', ' -v g=$G '$1==g{print $2}'); bad=0
    for p in $(nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader | awk -F', ' -v u=$U '$2==u{print $1}'); do [ "$(ps -o user= -p $p | tr -d ' ')" = "jren313" ] || bad=1; done
    if [ $bad = 1 ]; then echo "$(date +%H:%M:%S) GPU $G has another user's process - waiting"; sleep 120; continue; fi
    echo "$(date +%H:%M:%S) evaluating $todo"; bash eval_quick.sh $RUN $todo $G > $D/eval_$todo.log 2>&1
  else kill -0 $P 2>/dev/null || { echo "$(date +%H:%M:%S) training ended, nothing left"; break; }; sleep 60; fi
done
