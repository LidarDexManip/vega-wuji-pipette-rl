"""Round h configs: forks of the running H136WMg1 (or a named parent) with the dense mid-reference starts of takes 10-15 (family video_h136f) and the backward-curriculum sampler."""
import json, copy, sys
P = '/home/jren313/Projects/vega-wuji-pipette-rl/tracker/configs/'
def make(name, parent, key, note, edit, max_steps):
    c = json.load(open(P+'kin_p01L4ihgH136WM%s_left_g3.json' % parent)); D = 'kin_p01L4ihgH136WM%s_left_g3' % name; c['out'] = '../runs/'+D; c['wandb']['name'] = D; c['max_env_steps'] = max_steps
    c['wandb']['tags'] = [t for t in c['wandb']['tags'] if t not in (parent,)]+['round_h', name]; edit(c)
    c['_note'] = ('H136WM%s = H136WM%s continued from its running state (fork by resume from its 5-minute save: policy, optimizer, curriculum + sampler state, world model; the exact step is in the run\'s '
                  'state.json "forked_from") to %.1fe9 steps. Changes: %s Before that: ' % (name, parent, max_steps/1e9, note))+c['_note']
    json.dump(c, open(P+D+'.json', 'w'), indent=1); print(D, '|', key)
def dense(c):
    I = c['ihg']
    for k in ('starts', 'goals', 'ref', 'stab_ref'): I[k] = I[k].replace('video_h136e', 'video_h136f')
    I['adapt'] = {**I['adapt'], 'chain': {'floor': .25, 'power': .5, 'look': 3}, 'group': [['t18_grasp_to_pinch', .35]], 'cls_boost': {'to_pinch': 1.5}}
NOTE_DENSE = ('(a) reference family video_h136f = video_h136e (223 members, bit-identical, same order) + 117 members that start inside the grasp-to-pinch clips of takes 10-15 every 4 frames (0.08 s) '
              'from frame 29 up to the latest existing start (skills/video_mid_starts.py); found 12-22: every take has a "cliff" - a start a few frames later works (t14 from frame 63: 40-80 %, from 50: 0 %), '
              'and with the finger-place term + twist gate the working start moves earlier by 6-13 frames per 2e8 steps; (b) backward-curriculum sampler adapt.chain: a member\'s weight is also x '
              '(0.25 + 0.75 sqrt(best training success among the 3 next later starts of the same clip)), so the worlds go to the starts just before the part that already works; (c) adapt.group: the take-18 '
              'grasp-to-pinch members keep 35 % of the class prior (they are 56 of 224 members now); (d) adapt.cls_boost: grasp-to-pinch prior x 1.5.')
def dense_strong(c):
    dense(c); c['ihg']['adapt']['chain']['floor'] = .1; c['ihg']['adapt']['cls_boost'] = {'to_pinch': 2.5}
ARMS = {
 'h1': ('g5', 'g5 + dense starts every 4 frames for takes 10-15 + backward-curriculum sampler', NOTE_DENSE, dense),
 'h2': ('g1', 'g1 + dense starts every 4 frames for takes 10-15 + backward-curriculum sampler (action noise stays 0.03)', NOTE_DENSE, dense),
 'h3': ('g5', 'g5 + dense starts + backward-curriculum sampler, stronger: chain floor 0.1, grasp-to-pinch prior x 2.5', NOTE_DENSE+' (e) stronger than h1: chain floor 0.1 (h1 0.25), cls_boost to_pinch 2.5 (h1 1.5).', dense_strong),
}
def zone(c): c['ihg']['spec']['rew'].update(w_fg_in=50., in_mm=5., in_deg=8., in_tau_mm=1., in_tau_deg=1.7)
NOTE_ZONE = ('new reward term fg_in (the success zone), weight 50: g(k) sigmoid((5 mm - final position error) / 1 mm) sigmoid((8 deg - final rotation error) / 1.7 deg), g(k) = the same ramp '
             'as fg_pose. Found 12-22 in the evaluations of H136WMf 5.6e9 and round g: most failed worlds of every category stop 1-4 mm / 2-8 deg outside the success tolerance '
             '(6 mm / 10 deg) and stay there (steady); there the final-goal kernels are nearly flat (3 mm layer dead, 40 mm layer flat) and the reach bonus is worth one step. '
             'Everything else as H136WMh1 (which already has: ')
ARMS['h4'] = ('h1', 'h1 + success-zone reward term (weight 50, steep between 4 and 7 mm / 6 and 11 deg of final error)', NOTE_ZONE+NOTE_DENSE+')', zone)
ARMS['h5'] = ('h2', 'h2 + success-zone reward term (weight 50): the noise-0.03 line, whose frontier of takes 10-15 moves fastest, with the term that pays only inside the success tolerance',
              NOTE_ZONE.replace('Everything else as H136WMh1', 'Everything else as H136WMh2 (action noise 0.03)')+NOTE_DENSE+')', zone)
if __name__ == '__main__':
    import sys
    for a in sys.argv[1:]: make(a, ARMS[a][0], ARMS[a][1], ARMS[a][2], ARMS[a][3], 6.8e9)
