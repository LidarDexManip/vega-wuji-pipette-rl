#!/bin/bash
# three conditions on fs1q 2,402,156,544 (GPU 2), one after the other
R=kin_p01L4ihgH136WMfs1q_left_g3; S=2402156544; E=/data/jren313/tmp/evalg/eval_var.sh
bash $E $R $S 2 lag '{"arm_delay_ticks": [3, 6], "arm_tau_j34": [0.025, 0.05], "arm_tau_other": [0.15, 0.45], "arm_ff_j34": [0.85, 1.0], "arm_ff_other": [0.58, 0.75]}'
bash $E $R $S 2 tors034 '{"torsion_hand_object": [0.034, 0.034]}'
bash $E $R $S 2 lag_tors034 '{"arm_delay_ticks": [3, 6], "arm_tau_j34": [0.025, 0.05], "arm_tau_other": [0.15, 0.45], "arm_ff_j34": [0.85, 1.0], "arm_ff_other": [0.58, 0.75], "torsion_hand_object": [0.034, 0.034]}'
echo ALL VARIANTS DONE
