#!/bin/bash
# launch_scratch.sh NAME GPU [FROM STRIDE] : start run NAME (short name: kin_p01L4ihgH136WM<NAME>_left_g3) FROM SCRATCH on GPU with an auto_eval2.sh evaluator (first evaluation at FROM
# steps, then every STRIDE; defaults 4e8 / 2e8). Refuses if the run folder already holds a state (no accidental resume) or if another user's process is on the GPU.
NEW=$1; g=$2; FROM=${3:-400000000}; ST=${4:-200000000}; RR=/data/jren313/vega-wuji-pipette-rl; source /data/jren313/env_rl.sh; cd $RR; D=kin_p01L4ihgH136WM${NEW}_left_g3
[ -f tracker/configs/$D.json ] || { echo "no config $D"; exit 1; }
if [ -e tracker/runs/$D/state.json ] || [ -e tracker/runs/$D/latest.pt ]; then echo "run folder $D already has a state - NOT started"; exit 1; fi
U=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F', ' -v g=$g '$1==g{print $2}'); bad=0
for p in $(nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader | awk -F', ' -v u=$U '$2==u{print $1}'); do [ "$(ps -o user= -p $p | tr -d ' ')" = "jren313" ] || bad=1; done
[ $bad = 1 ] && { echo "GPU $g has another user's process - $NEW NOT started"; exit 1; }
mkdir -p tracker/runs/$D; cd $RR/tracker
CUDA_VISIBLE_DEVICES=$g setsid nohup ../.venv-rl-head/bin/python -I train_tracker.py configs/$D.json > runs/$D/train.log 2>&1 < /dev/null & P=$!
setsid nohup bash /data/jren313/tmp/evalg/auto_eval2.sh $D $P $g $FROM $ST > runs/$D/auto_eval.log 2>&1 < /dev/null & A=$!
echo "$NEW started FROM SCRATCH on GPU $g pid $P evaluator $A at $(date '+%m-%d %H:%M:%S')"; echo LAUNCH DONE
