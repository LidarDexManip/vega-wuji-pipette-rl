#!/bin/bash
# after_run.sh RUN PID GPU : when the training process PID of tracker/runs/RUN has ended, evaluate its last checkpoint on the same GPU (eval_run.sh); log in runs/RUN/eval_last.log
RUN=$1; PID=$2; G=$3; D=/data/jren313/vega-wuji-pipette-rl/tracker/runs/$RUN
while ps -p $PID > /dev/null; do sleep 30; done
N=$(ls $D | grep -oE '^model_[0-9]+' | cut -d_ -f2 | sort -n | tail -1); echo "run ended, last checkpoint $N, status $(cat $D/done.marker 2>/dev/null)" > $D/eval_last.log
/data/jren313/tmp/evalg/eval_run.sh $RUN $N $G >> $D/eval_last.log 2>&1
