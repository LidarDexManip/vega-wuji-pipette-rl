"""H136WMg5 / g6: forks of the RUNNING H136WMg1 at its 5-minute save near 5.9e9 env steps, with a lower action noise only."""
import json, copy
P = '/home/jren313/Projects/vega-wuji-pipette-rl/tracker/configs/'; B = json.load(open(P+'kin_p01L4ihgH136WMg1_left_g3.json'))
for n, lo, hi in (('g5', .01, .012), ('g6', .005, .006)):
    c = copy.deepcopy(B); D = 'kin_p01L4ihgH136WM%s_left_g3' % n; c['out'] = '../runs/'+D; c['wandb']['name'] = D; c['min_action_std'] = lo; c['max_action_std'] = hi
    c['wandb']['tags'] = [t for t in c['wandb']['tags'] if t != 'g1']+[n, 'quiet_noise']
    c['_note'] = ('H136WM%s = H136WMg1 continued from its running state near 5.9e9 env steps (fork by resume from g1\'s 5-minute save: policy, optimizer, curriculum + sampler state, world model; '
                  'the exact step is in the run\'s state.json "forked_from") to 6.4e9 steps with ONE change: the policy\'s action noise (std) is held at %.3f instead of 0.03 (std range [%.3f, %.3f]; '
                  'g1 sits on its floor 0.03 in all 26 outputs). Found 12-22: evaluated without action noise (the reported standard) the policy stops 7-10 mm short of the goal where the same '
                  'policy with its training noise 0.03 ends at 4-6 mm (takes 10-15 mid-reference starts: 0 %% without noise vs 40-90 %% with it) - it relies on the noise to creep; '
                  'training at a noise close to the evaluation makes the policy do that by itself. Before that: ' % (n, hi, lo, hi))+B['_note']
    json.dump(c, open(P+D+'.json', 'w'), indent=1); print(D, lo, hi)
