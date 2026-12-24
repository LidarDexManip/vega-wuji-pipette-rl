#!/bin/bash
# auto_eval2.sh RUN PID GPU FROM STRIDE : as auto_eval.sh (eval_quick.sh on the checkpoints of RUN, full folder name, while the training process PID lives), but only the first
# checkpoint at or after each multiple of STRIDE steps (and >= FROM) is evaluated. A file runs/RUN/eval_stride, if present, overrides STRIDE (read on every pass), so the spacing can
# be changed while it runs. After the training ended the last checkpoint is evaluated too, then the script stops. Only a GPU whose compute processes all belong to this user is used.
RUN=$1; P=$2; G=$3; FROM=$4; ST=$5; D=/data/jren313/vega-wuji-pipette-rl/tracker/runs/$RUN; cd /data/jren313/tmp/evalg
while true; do
  [ -f $D/eval_stride ] && ST=$(cat $D/eval_stride)
  all=$(ls $D | grep -E '^model_[0-9]+\.pt$' | sed 's/model_//;s/\.pt//' | sort -n)
  alive=1; kill -0 $P 2>/dev/null || alive=0
  cand=$(echo "$all" | awk -v st=$ST -v from=$FROM 'BEGIN{p=0} NF{ if ($1>=from && int($1/st)>int(p/st)) print $1; p=$1 }')
  [ $alive = 0 ] && cand="$cand $(echo "$all" | tail -1)"
  todo=""; for f in $cand; do [ ! -d $D/eval_$f ] && { todo=$f; break; }; done
  if [ -n "$todo" ]; then
    U=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F', ' -v g=$G '$1==g{print $2}'); bad=0
    for p in $(nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader | awk -F', ' -v u=$U '$2==u{print $1}'); do [ "$(ps -o user= -p $p | tr -d ' ')" = "jren313" ] || bad=1; done
    if [ $bad = 1 ]; then echo "$(date +%H:%M:%S) GPU $G has another user's process - waiting"; sleep 120; continue; fi
    echo "$(date +%H:%M:%S) evaluating $todo"; bash eval_quick.sh $RUN $todo $G > $D/eval_$todo.log 2>&1
  else [ $alive = 0 ] && { echo "$(date +%H:%M:%S) training ended, nothing left"; break; }; sleep 60; fi
done
