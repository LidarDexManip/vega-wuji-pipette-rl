"""(11-17) Real-Wuji finger servo model in a task scene (layer: TASK EXPORT; edits scene.xml in place).

Measured on the real hands (user, 11-17; 20 joints, 1 kHz feedback, 1.0 A): over-damped, no overshoot, 4-7 ms latency; time to 63 % of a step
22-29 ms at the runtime default kp 4.0 / kd 0.085 and 55-77 ms at kp 1.5 / kd 0.1 (the firmware gains are in the sim's units); small 0.05 rad
steps stop short (right hand 89-98 % reached at kp 4). The old training sim (kp 2 / kv 0.06 x DR 2.1-4.2, passive damping 0.02, armature
5e-4) took ~100 ms. Fitted here (index / thumb joints, sim steps from a half-open pose): passive damping 0.005, armature x0.5 (2.5e-4) ->
25 ms at kp 4 / kd 0.085 and 70 ms at kp 1.5 / kd 0.1; joint stiction frictionloss 0.01-0.035 Nm with solreffriction 0.005 -> 89-98 %
of a 0.05 rad step at kp 4 (DR key frictionloss_hand in rl/vega_res_env.py; the nominal here must be > 0, constraint rows are allocated from it).

  python tracker/hand_model_patch.py TASK_DIR [--kp 4 --kv 0.085 --damping 0.005 --armature 0.00025 --frictionloss 0.02 --solreffriction "0.005 1"]"""
import argparse, re
from pathlib import Path

ap = argparse.ArgumentParser(); ap.add_argument('task', type=Path); ap.add_argument('--kp', type=float, default=4.); ap.add_argument('--kv', type=float, default=.085)
ap.add_argument('--damping', type=float, default=.005); ap.add_argument('--armature', type=float, default=.00025); ap.add_argument('--frictionloss', type=float, default=.02)
ap.add_argument('--solreffriction', default='0.005 1'); a = ap.parse_args()
p = a.task/'scene.xml'; s = p.read_text(); nj = na = 0
FINGER = re.compile(r'name="[rl]_(thumb|index_finger|middle_finger|ring_finger|pinky)_[a-z_]+"')

def joint(mo):
    global nj
    t = mo.group(0)
    if not FINGER.search(t): return t
    t = re.sub(r'damping="[^"]*"', f'damping="{a.damping:g}"', t); t = re.sub(r'armature="[^"]*"', f'armature="{a.armature:g}"', t)
    t = re.sub(r'\s*frictionloss="[^"]*"', '', t); t = re.sub(r'\s*solreffriction="[^"]*"', '', t)
    t = t.replace(' />', f' frictionloss="{a.frictionloss:g}" solreffriction="{a.solreffriction}" />', 1) if t.endswith(' />') else t.replace('/>', f' frictionloss="{a.frictionloss:g}" solreffriction="{a.solreffriction}"/>', 1)
    nj += 1; return t

def actuator(mo):
    global na
    t = mo.group(0)
    if not FINGER.search(t): return t
    t = re.sub(r'\bkp="[^"]*"', f'kp="{a.kp:g}"', t); t = re.sub(r'\bkv="[^"]*"', f'kv="{a.kv:g}"', t); na += 1; return t

s = re.sub(r'<joint [^>]*/>', joint, s); s = re.sub(r'<position [^>]*/>', actuator, s); p.write_text(s)
print(f'{p}: {nj} finger joints (damping {a.damping}, armature {a.armature}, frictionloss {a.frictionloss}, solreffriction {a.solreffriction}), {na} finger actuators (kp {a.kp}, kv {a.kv})')
