#!/bin/bash
# launch_resume.sh NAME GPU FROM STRIDE : RESUME the stopped run NAME (short name: kin_p01L4ihgH136WM<NAME>_left_g3) in place from its kept state (same config, same folder) on GPU,
# with an auto_eval2.sh evaluator (first evaluation at FROM steps, then every STRIDE). Refuses if the folder has no state, if a training process of this run is alive, or if another
# user's process is on the GPU. The old train.log is kept as train_part<k>.log.
NEW=$1; g=$2; FROM=$3; ST=$4; RR=/data/jren313/vega-wuji-pipette-rl; source /data/jren313/env_rl.sh; cd $RR; D=kin_p01L4ihgH136WM${NEW}_left_g3
[ -f tracker/configs/$D.json ] || { echo "no config $D"; exit 1; }
[ -e tracker/runs/$D/state.json ] && [ -e tracker/runs/$D/latest.pt ] || { echo "run folder $D has no state - NOT started"; exit 1; }
for p in $(ps -u jren313 -o pid=); do tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null | grep -q "train_tracker.py configs/$D.json" && { echo "run $D is alive (pid $p) - NOT started"; exit 1; }; done
U=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F', ' -v g=$g '$1==g{print $2}'); bad=0
for p in $(nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader | awk -F', ' -v u=$U '$2==u{print $1}'); do [ "$(ps -o user= -p $p | tr -d ' ')" = "jren313" ] || bad=1; done
[ $bad = 1 ] && { echo "GPU $g has another user's process - $NEW NOT started"; exit 1; }
cd $RR/tracker; k=1; while [ -e runs/$D/train_part$k.log ]; do k=$((k+1)); done; cp -p runs/$D/train.log runs/$D/train_part$k.log; cp -p runs/$D/auto_eval.log runs/$D/auto_eval_part$k.log 2>/dev/null
CUDA_VISIBLE_DEVICES=$g setsid nohup ../.venv-rl-head/bin/python -I train_tracker.py configs/$D.json > runs/$D/train.log 2>&1 < /dev/null & P=$!
setsid nohup bash /data/jren313/tmp/evalg/auto_eval2.sh $D $P $g $FROM $ST > runs/$D/auto_eval.log 2>&1 < /dev/null & A=$!
echo "$NEW RESUMED in place on GPU $g pid $P evaluator $A at $(date '+%m-%d %H:%M:%S')"; echo LAUNCH DONE
