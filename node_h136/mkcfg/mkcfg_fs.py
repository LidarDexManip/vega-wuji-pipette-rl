"""From-scratch configs (12-22, user: "could you train from scratch to reach this?"): the final setup of the H136 line (the config of H136WMn2) from step 0.
  python3 mkcfg_fs.py fs1 fs2          stage 1 (exploration noise), from scratch
  python3 mkcfg_fs.py fs1q             stage 2 (quiet noise), a fork by resume of its stage-1 run (name = parent + 'q')
The source of every value is tracker/configs/kin_p01L4ihgH136WMn2_left_g3.json; only the keys named in the note differ."""
import json, sys
P = '/home/jren313/Projects/vega-wuji-pipette-rl/tracker/configs/'
import os
if not os.path.isdir(P): P = '/data/jren313/vega-wuji-pipette-rl/tracker/configs/'
SRC = 'n2'; SEED = {'fs1': 921, 'fs2': 922, 'fs3': 923}; MAX1 = 6.4e9
SETUP = ('reference family video_h136f (340 members = the 136 clips + starts in the middle of the reference for grasp-to-pinch takes 10-15, every 4 frames, + take-18 copies), success 6 mm / 10 deg '
         '(+ wrist 15 mm / 15 deg), rewards incl. finger-place obj_tip 30, sideways 20, final-goal fine kernel 3 mm / 5 deg, success zone 50 with its wrist part 12 mm / 12 deg, spike-only acceleration 30, '
         'gate + gate.extra (twist / sideways for takes 10-15), sampler adapt (failure rate, backward chain floor 0.1, take-18 group 35 %, to_pinch x 2.5, true starts x 8), randomisation with 30 % '
         'nominal-torsion worlds, world-model Dyna (16384 real + 16384 imagined worlds, k = 12, 12 warm-up iterations), assist force to 0 between 5e7 and 2e8 steps, 26-output actor')


def stage1(name):
    c = json.load(open(P+'kin_p01L4ihgH136WM%s_left_g3.json' % SRC)); D = 'kin_p01L4ihgH136WM%s_left_g3' % name; old = c['_note']
    c['out'] = '../runs/'+D; c['wandb']['name'] = D; c['max_env_steps'] = MAX1; c['seed'] = SEED[name]
    c['wandb']['tags'] = [t for t in dict.fromkeys(c['wandb']['tags']) if t != SRC]+['final_setup_from_scratch', 'stage1_explore', name]
    c['min_action_std'] = .03; c['max_action_std'] = .5
    c['_note'] = ('H136WM%s = the FINAL SETUP of the H136 line (the config of H136WMn2, whose final checkpoint 8,004,698,112 has every category >= 94 %% in the nominal and the randomised '
                  'evaluation) trained FROM SCRATCH: fresh policy, optimizer, curriculum + sampler state and world model, step 0, no parent checkpoint, seed %d (user 12-22: "could you train from '
                  'scratch to reach this?"). Two stages, as the line itself went. Stage 1 = this config = exploration: action-std floor 0.03, cap 0.5 (the values of the original from-scratch run '
                  'H136WM and of the lines that learned takes 10-15 from the true start; the quiet lines did not move that frontier). Stage 2 = a fork by resume named H136WM%sq with the noise '
                  'lowered to 0.01-0.012 (n2\'s values), started once the standard evaluation (deterministic policy, 136 clips x 12 worlds, nominal + randomised) shows takes 10-15 working from '
                  'the true start; up to %.1fe9 steps are allowed for stage 1. Differences of this config from n2\'s: min_action_std 0.01 -> 0.03, max_action_std 0.012 -> 0.5, seed, max_env_steps, '
                  'out, wandb name / tags. Everything else is n2\'s: %s. The history of the setup follows (NOT a parent of this run; n2\'s note): '
                  % (name, SEED[name], name, MAX1/1e9, SETUP))+old
    json.dump(c, open(P+D+'.json', 'w'), indent=1); print(D, '| the final setup (n2) from scratch, exploration noise 0.03, seed', SEED[name])


def stage2(name, max_steps=None, steps_note=''):
    par = name[:-1]; c = json.load(open(P+'kin_p01L4ihgH136WM%s_left_g3.json' % par)); D = 'kin_p01L4ihgH136WM%s_left_g3' % name; old = c['_note']
    c['out'] = '../runs/'+D; c['wandb']['name'] = D
    if max_steps: c['max_env_steps'] = max_steps
    c['wandb']['tags'] = [t for t in c['wandb']['tags'] if t not in (par, 'stage1_explore')]+['stage2_quiet', name]
    c['min_action_std'] = .01; c['max_action_std'] = .012
    c['_note'] = ('H136WM%s = stage 2 of the from-scratch run H136WM%s: continued from its running state (its 5-minute save; fork by resume: policy, optimizer, curriculum + sampler state, world '
                  'model; the exact step is in the run\'s state.json "forked_from") to %.2fe9 steps with ONE change: action noise quiet, min_action_std 0.03 -> 0.01, max_action_std 0.5 -> 0.012 '
                  '(exactly n2\'s config now, but for seed / names / steps).%s Before that: ' % (name, par, c['max_env_steps']/1e9, (' '+steps_note) if steps_note else ''))+old
    json.dump(c, open(P+D+'.json', 'w'), indent=1); print(D, '|', par, '+ quiet action noise 0.012')


if __name__ == '__main__':
    for n in sys.argv[1:]:
        if n.endswith('q'): stage2(n, *( [float(os.environ['MAXQ'])] if os.environ.get('MAXQ') else [] ), steps_note=os.environ.get('NOTEQ', ''))
        else: stage1(n)
