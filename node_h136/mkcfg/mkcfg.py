"""H136WMg1..g4: forks of H136WMf at its final 5.6e9 checkpoint (see NOTE). Writes tracker/configs/kin_p01L4ihgH136WMg<i>_left_g3.json + a smoke config each."""
import json, copy, sys
P = '/home/jren313/Projects/vega-wuji-pipette-rl/tracker/configs/'; B = json.load(open(P+'kin_p01L4ihgH136WMf_left_g3.json'))
TIP = dict(w_obj_tip=30., tipo_lin_mm=60., tipo_s_mm=12.); GX = dict(match='t1[0-5]_grasp_to_pinch', tol_deg=[20., 40.], tol_mm=[8., 16.]); AD = dict(floor=.2, power=1., decay=.9, prior=.5, pseudo=2.)
V = {'g1': dict(tip=1, gx=1, ad=1, tors=1, sharp=1, key='finger-place tracking + twist / sideways gate on takes 10-15 + failure-rate sampling + 30 % nominal torsion + sharper final-goal kernel'),
     'g2': dict(tip=0, gx=0, ad=1, tors=1, sharp=1, key='failure-rate sampling + 30 % nominal torsion + sharper final-goal kernel only (no finger-place term, no extra gate)'),
     'g3': dict(tip=1, gx=1, ad=1, tors=0, sharp=0, key='finger-place tracking + twist / sideways gate on takes 10-15 + failure-rate sampling only'),
     'g4': dict(tip=1, gx=0, ad=1, tors=1, sharp=1, key='as g1 without the twist / sideways gate')}
for n, v in V.items():
    c = copy.deepcopy(B); D = 'kin_p01L4ihgH136WM%s_left_g3' % n; c['out'] = '../runs/'+D; c['wandb']['name'] = D; c['max_env_steps'] = 6.4e9; I = c['ihg']; R = I['spec']['rew']; ch = []
    if v['tip']: R.update(TIP); ch.append('(a) finger-place tracking reward obj_tip: weight 30, per finger the distance of its distal + middle pad centres IN THE PIPETTE FRAME to the reference frame of now, linear 60 mm + fine 12 mm, paid with the gate rate (skills/ihg_spec.py)')
    if v['gx']: I['gate']['extra'] = GX; ch.append('(b) for the 51 grasp-to-pinch members of takes 10-15 the reference also waits for the twist (20-40 deg) and the sideways place (8-16 mm) of the pipette, as errors to the frame asked next (gate.extra)')
    if v['ad']: I['adapt'] = AD; ch.append('(c) members are drawn by failure rate: p ~ old draw x (0.2 + 0.8 x (1 - training success of the member)), counts decayed 0.9 per real iteration (ihg.adapt)')
    if v['tors']: c['dr']['torsion_hand_object_nom_frac'] = .3; ch.append('(d) 30 % of the worlds get the scene torsion 0.15 (the nominal evaluation value, the top of the log-uniform draw 0.005-0.15) instead of a draw')
    if v['sharp']: R['s_goal_mm'] = 3.; R['s_goal_deg'] = 5.; ch.append('(e) fine layer of the final-goal pose kernel 6 mm / 10 deg -> 3 mm / 5 deg (the success tolerance is 6 mm / 10 deg; the wide layer 40 mm / 30 deg is unchanged)')
    c['wandb']['tags'] = c['wandb']['tags']+['round_g', n]
    c['_note'] = ('H136WM%s = H136WMf continued from its final 5.6e9 checkpoint (fork by resume: policy, optimizer, curriculum state, world model) to 6.4e9 steps. User 12-21: "do whatever you can ... to make [grasp-to-pinch] success rate to 85%% and all other categories >= 85%%"; round g = four parallel forks (g1 all changes, g2 without a + b, g3 without d + e, g4 without b). Found before: in takes 10-15 the reference fingertips come round the pipette to its flank, the policy keeps them hooked on the far side and drags the pipette round (twist +50..86 deg, 50-80 mm off); the other categories fail by a few mm / deg at the scene torsion 0.15 only (96-100 %% at 0.034). Changes here: %s. Reference family video_h136e, gate, success standard unchanged. Before that: ' % (n, '; '.join(ch)))+B['_note']
    json.dump(c, open(P+D+'.json', 'w'), indent=1)
    s = copy.deepcopy(c); s['out'] = '../runs/_smoke_H136WM'+n; s['wandb']['mode'] = 'disabled'; s['max_env_steps'] = 5.6e9+2.6e7; json.dump(s, open(P+'_smoke_H136WM%s.json' % n, 'w'), indent=1)
    print(D, '|', v['key'])
