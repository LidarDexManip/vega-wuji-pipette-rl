#!/bin/bash
# switch_fsnq.sh : stage switch of the noisy-channel teacher (user 12-23: "let it finish. No need for further training"). Waits until the stage-1 trainer of H136WMfsn (pid 783000)
# has ended; if it ended COMPLETE at its step budget (done.marker), starts stage 2 H136WMfsnq (quiet action noise) on GPU 5 from its final save (launch_cont.sh -> fork_final.py), then
# replaces the end-of-run waiter by ONE periodic evaluator (auto_eval2.sh, every 1e8 steps from 6.5e9). Otherwise it starts nothing. Log: /data/jren313/tmp/switch_fsnq.log
SP=783000; R=/data/jren313/vega-wuji-pipette-rl/tracker/runs; S=$R/kin_p01L4ihgH136WMfsn_left_g3; D=kin_p01L4ihgH136WMfsnq_left_g3
echo "armed at $(date +%H:%M:%S), waiting for $SP"
while ps -p $SP > /dev/null; do sleep 20; done; echo "trainer $SP ended at $(date +%H:%M:%S)"; sleep 15
ok=$(python3 -c "
import json
try:
    d = json.load(open('$S/done.marker')); print('yes' if d.get('status') == 'complete' and d.get('env_steps', 0) >= 6.4e9 else 'no: %s' % d)
except Exception as e: print('no: %r' % e)")
[ "$ok" = yes ] || { echo "stage 1 did not end complete at its budget ($ok) - NOTHING started"; exit 1; }
o=$(bash /data/jren313/tmp/launch_cont.sh fsnq fsn 5 $SP 2>&1); echo "$o"
echo "$o" | grep -q "LAUNCH DONE" || { echo "LAUNCH FAILED"; exit 1; }
P=$(echo "$o" | sed -n 's/.*started on GPU 5 pid \([0-9]*\) waiter \([0-9]*\).*/\1/p'); W=$(echo "$o" | sed -n 's/.*started on GPU 5 pid \([0-9]*\) waiter \([0-9]*\).*/\2/p')
[ -n "$P" ] && [ -n "$W" ] || { echo "could not read the pids - waiter NOT replaced"; exit 1; }
sleep 5; kill -- -$W 2>/dev/null; sleep 2; ps -p $W > /dev/null && echo "waiter $W still alive" || echo "waiter group $W stopped"
setsid nohup bash /data/jren313/tmp/evalg/auto_eval2.sh $D $P 5 6500000000 100000000 > $R/$D/auto_eval.log 2>&1 < /dev/null &
echo "evaluator $! attached to $D (trainer $P) at $(date +%H:%M:%S)"; echo SWITCH DONE
