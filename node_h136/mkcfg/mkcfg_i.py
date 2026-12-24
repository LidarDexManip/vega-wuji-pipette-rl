"""Round i configs (12-22): the noise-0.03 lines (H136WMh2 / h5) are the only ones whose frontier of takes 10-15 moves (first successes from the true start in training at 6.6e9:
t15 13 %, t12 6 %, t13 2-6 %); the quiet lines (h1, h4) stay at the cliffs. Round i = four runs of that line."""
import json, sys
sys.path.insert(0, '/dev/shm/rlq/g'); sys.path.insert(0, '/data/jren313/tmp')
P = '/home/jren313/Projects/vega-wuji-pipette-rl/tracker/configs/'
def make(name, parent, key, note, edit, max_steps, how):
    c = json.load(open(P+'kin_p01L4ihgH136WM%s_left_g3.json' % parent)); D = 'kin_p01L4ihgH136WM%s_left_g3' % name; c['out'] = '../runs/'+D; c['wandb']['name'] = D; c['max_env_steps'] = max_steps
    c['wandb']['tags'] = [t for t in c['wandb']['tags'] if t not in (parent, 'round_h')]+['round_i', name]; edit(c)
    c['_note'] = ('H136WM%s = H136WM%s continued from %s (fork by resume: policy, optimizer, curriculum + sampler state, world model; the exact step is in the run\'s '
                  'state.json "forked_from") to %.1fe9 steps. Changes: %s Before that: ' % (name, parent, how, max_steps/1e9, note))+c['_note']
    json.dump(c, open(P+D+'.json', 'w'), indent=1); print(D, '|', key)
def strong(c): c['ihg']['adapt']['chain']['floor'] = .1; c['ihg']['adapt']['cls_boost'] = {'to_pinch': 2.5}
def noise04(c): c['min_action_std'] = .04
def none(c): pass
LIVE = 'its running state (its 5-minute save)'; FIN = 'its final state at 6.8e9'
ARMS = {
 'i1': ('h5', 'h5 + more worlds at the frontier of takes 10-15: chain floor 0.1, grasp-to-pinch prior x 2.5',
        'sampler only: adapt.chain.floor 0.25 -> 0.1 (starts whose next later starts do not work yet get 10 % weight instead of 25 %), adapt.cls_boost to_pinch 1.5 -> 2.5. Action noise stays 0.03.', strong, LIVE),
 'i2': ('h5', 'h5 + action noise floor 0.04 (from 0.03)',
        'min_action_std 0.03 -> 0.04 (the learned std sits on the floor, so this is the noise level). Reason: noise 0.03 moves the frontier, 0.012 does not; is more noise faster still?', noise04, LIVE),
 'i3': ('h5', 'h5 continued unchanged', 'none (the run only gets more steps).', none, FIN),
 'i4': ('h5', 'h5 + action noise 0.02 (from 0.03)',
        'min_action_std 0.03 -> 0.02 and max_action_std 0.5 -> 0.02 (the std is fixed at 0.02). Reason: with i2 (0.04) and i3 (0.03) a three-point sweep of the noise level from the same parent: '
        'noise 0.03 moves the frontier of takes 10-15 and 0.012 does not; the final policy has to work without noise, so the lowest level that still explores is wanted.', lambda c: c.update(min_action_std=.02, max_action_std=.02), FIN),
}
# ---- round j (12-22 03:35 EST): i1 at 6.85e9 does takes 12-15 from the true start in training (31-56 %) and is the best evaluated checkpoint (90.9 / 90.2; takes 10-15 13.9 / 36.1)
ARMS['j1'] = ('i1', 'i1 + action noise 0.03 -> 0.012 (quiet)',
              'min_action_std 0.03 -> 0.01, max_action_std 0.5 -> 0.012 (as g5: the std ends at 0.012). Reason: the evaluation is without noise; with noise 0.03 the same checkpoint does takes 10-15 '
              'at 34.7 % nominal, without at 13.9 %.', lambda c: c.update(min_action_std=.01, max_action_std=.012), LIVE)
ARMS['j2'] = ('i1', 'i1 + the six true starts of takes 10-15 sampled 8 times more often',
              "sampler only: adapt.boost [['t1[0-5]_grasp_to_pinch_\\d+$', 8]] (new option: weight x 8 for the members whose label matches). Reason: the backward curriculum has reached the true "
              'starts, but they got only ~4 % of the takes-10-15 episodes (132 of 3400); the evaluation uses only them.', lambda c: c['ihg']['adapt'].update(boost=[['t1[0-5]_grasp_to_pinch_\\d+$', 8.]]), LIVE)
# ---- round k (12-22 04:00 EST): j1 (quiet) at 7.00e9 = 92.0 / 93.1, DR all categories >= 85 (to_pinch 87.5), nominal to_pinch 79.2 (take 18 94.0, takes 10-15 44.4: t11 and t15 0 of 12 at nominal torsion)
def boost8(c): c['ihg']['adapt'].update(boost=[['t1[0-5]_grasp_to_pinch_\\d+$', 8.]])
def boost8_nom(c): boost8(c); c['dr']['torsion_hand_object_nom_frac'] = .5
ARMS['k1'] = ('j1', 'j1 + the six true starts of takes 10-15 sampled 8 times more often',
              "sampler only: adapt.boost [['t1[0-5]_grasp_to_pinch_\\d+$', 8]] (as j2, which has the best takes 10-15 at nominal: 59.7 %). Quiet noise 0.012 stays.", boost8, LIVE)
ARMS['k2'] = ('j1', 'j1 + true-start weight x8 + nominal-torsion share of the worlds 30 % -> 50 %',
              "adapt.boost as k1, and dr.torsion_hand_object_nom_frac 0.3 -> 0.5: half of the worlds get the nominal torsional friction 0.15 (the top of the randomised range and the value of the "
              'nominal evaluation, where t11 / t15 and two take-18 clips still fail while they pass under randomisation).', boost8_nom, LIVE)
# ---- round n (12-22 04:25 EST): k1 / k2 at 7.151e9 are the first checkpoints with every category >= 85 in BOTH evaluations (to_pinch 87.1 / 91.2 and 86.2 / 91.2);
# j2 (noise 0.03 + true starts x 8) at 7.151e9 has the best to_pinch at nominal (92.5; take 10 works from the true start) but slide_up 82.9 under randomisation.
def quiet(c): c.update(min_action_std=.01, max_action_std=.012)
def quiet_wz(c): quiet(c); c['ihg']['spec']['rew'].update(in_wrist_mm=12., in_wrist_deg=12., in_tau_wrist_mm=2., in_tau_wrist_deg=2.)
ARMS['n1'] = ('j2', 'j2 + action noise 0.03 -> 0.012 (quiet)',
              'min_action_std 0.03 -> 0.01, max_action_std 0.5 -> 0.012 (as j1 was to i1). The true-start weight x 8 stays. Reason: j2 is the line that found take 10 from the true start; '
              'the quiet step made i1 precise without noise (to_pinch 75.8 -> 79.2 nominal, 80.0 -> 87.5 randomised in 9e7 steps).', quiet, LIVE)
ARMS['n2'] = ('j2', 'j2 + quiet noise 0.012 + the success zone also asks for the wrist (12 mm / 12 deg)',
              'noise as n1, and spec.rew in_wrist_mm 12, in_wrist_deg 12, in_tau_wrist_mm 2, in_tau_wrist_deg 2: the success-zone term (weight 50) is multiplied by '
              'sigmoid((12 mm - wrist position error) / 2 mm) x sigmoid((12 deg - wrist rotation error) / 2 deg). Reason: the success test also asks for the wrist within 15 mm / 15 deg; clips 7 '
              '(slide up; 0 of 12 in every evaluation of this line) and 53 / 58 / 57 / 67 / 70 (rotation, under randomisation) end with the pipette right (1-2 mm) and the wrist 15-20 mm off. '
              'Found 12-22: in the final hold the policy slowly adds wrist rotation, arm joint 7 reaches the joint-limit margin of the real robot (5.7 deg away in clip 7), the other joints '
              'still move their share and the wrist drifts 7 mm/s.', quiet_wz, LIVE)
# ---- (12-22 04:10 EST, not used by any run yet) the closed-gate term
def gatex(c): c['ihg']['spec']['rew'].update(w_gate_x=8., gate_x_cap=3.)
NOTE_GX = ('new reward term gate_x, weight 8: - 8 x min(D - 1, 3)+ per step while the gate is closed, D = the gate\'s errors as a deficit (main progress gap, for takes 10-15 also twist and sideways error; '
           '(error - lower tolerance) / (upper - lower); the largest), so rate = 1 - clamp(D, 0, 1) and D - 1 = how far past the closing limit (1 = 8 mm / 20 deg). Found 12-22 in the nominal evaluation of j1 7.00e9: '
           'take 15 stops with the sideways error at 17 mm (limit 16), the gate closed, every tracking term x 0, and the policy without noise holds perfectly still for 2.5 s until the stall time-out; '
           'all closed states pay the same, so there was nothing to learn there. The term only subtracts, only while closed, and shrinks as the pipette comes back.')
if __name__ == '__main__':
    for a in sys.argv[1:]: make(a, ARMS[a][0], ARMS[a][1], ARMS[a][2], ARMS[a][3], 8.0e9 if a[0] >= 'n' else 7.6e9, ARMS[a][4])   # round n on: to 8.0e9
