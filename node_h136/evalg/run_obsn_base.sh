#!/bin/bash
# run_obsn_base.sh GPU : the finished teachers under the NEW condition (the two reference channels noisy), standard evaluation (136 x 12, nominal + randomised), one after the other.
# n2 final + fs2q final with both channels noisy; n2 also with each channel alone. -> runs/<RUN>/eval_<STEPS>/obsn_<NAME>/summary.txt
G=$1; cd /data/jren313/tmp/evalg
U=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F', ' -v g=$G '$1==g{print $2}')
[ -n "$(nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader | awk -F', ' -v u=$U '$2==u{print $1}')" ] && { echo "GPU $G is in use - NOT started"; exit 1; }
BOTH='{"ref_obj": true, "wrist_mm": 2, "wrist_deg": 2}'
bash eval_obsn.sh kin_p01L4ihgH136WMn2_left_g3 8004698112 $G refnoise "$BOTH"
bash eval_obsn.sh kin_p01L4ihgH136WMfs2q_left_g3 3404070912 $G refnoise "$BOTH"
bash eval_obsn.sh kin_p01L4ihgH136WMn2_left_g3 8004698112 $G relonly '{"ref_obj": true, "wrist_mm": 0, "wrist_deg": 0}'
bash eval_obsn.sh kin_p01L4ihgH136WMn2_left_g3 8004698112 $G wristonly '{"ref_obj": false, "wrist_mm": 2, "wrist_deg": 2}'
echo ALL DONE
