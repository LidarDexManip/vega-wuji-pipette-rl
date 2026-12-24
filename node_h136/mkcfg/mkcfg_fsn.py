"""Configs of the from-scratch teacher with NOISY reference channels (12-23). User 12-23, "sure" to: "要我加一个配置开关，让老师的那两个观测通道（相对位姿误差和手腕目标）
也带 2 mm / 2° 的噪声，然后按两阶段流程在 SD1 的 GPU 5 上从头再训一个老师吗（约 8 小时）？"
  python3 mkcfg_fsn.py fsn            stage 1 (exploration noise 0.03), from scratch; base = the config of H136WMfs2 (seed 922, the from-scratch run that reached the goal)
  MAXQ=3.4e9 NOTEQ="..." python3 mkcfg_fsn.py fsnq     stage 2 (quiet noise 0.01-0.012), a fork by resume of H136WMfsn
  MAXQ=3.4e9 NOTEQ="..." python3 mkcfg_fsn.py fsne     the same stage-2 settings as an EARLY parallel fork of H136WMfsn (a probe; the parent keeps training)
  MAXQ=4.4e9 NOTEQ="..." python3 mkcfg_fsn.py fs2qn    a THIRD stage on top of the finished noise-free teacher H136WMfs2q: its config + the noisy channels (quiet noise kept), fork by resume
The ONE difference from H136WMfs2 / fs2q: ihg.spec.obs_noise gets ref_obj true, wrist_mm 2, wrist_deg 2 (skills/ihg_spec.py header)."""
import json, os, sys
P = '/home/jren313/Projects/vega-wuji-pipette-rl/tracker/configs/'
if not os.path.isdir(P): P = '/data/jren313/vega-wuji-pipette-rl/tracker/configs/'
ON = {'ref_obj': True, 'wrist_mm': 2.0, 'wrist_deg': 2.0}
WHAT = ('the two reference-relative blocks of the actor observation are computed from ESTIMATES instead of the true state (ihg.spec.obs_noise ref_obj true, wrist_mm 2, wrist_deg 2): for each of '
        'the 4 preview offsets the relation error (reference pipette pose vs now, 6 numbers) is taken from the same noisy pipette estimate as the object block (2 mm / 2 deg per axis, one sample per '
        'control step), and the wrist target in the current wrist frame (9 numbers) is seen from a wrist-pose estimate with 2 mm / 2 deg Gaussian noise per axis (one sample per step). The critic '
        'keeps the noise-free blocks. Until now these 60 actor inputs were noise-free in every run of the line (found 12-23 by the RL student session: H136WMn2 falls from 96.8 / 97.0 % to '
        '81.6 / 88.0 % when the relation error gets the noise). Not changed: the roll-error block (its own independent 2 deg noise, as before), the reference gate (reads the true pipette pose), '
        'rewards, sampler, randomisation, world-model Dyna, seed 922. The evaluation of this run uses the same noisy blocks (mk_eval_cfg.py copies obs_noise)')


def stage1(name='fsn'):
    c = json.load(open(P+'kin_p01L4ihgH136WMfs2_left_g3.json')); D = 'kin_p01L4ihgH136WM%s_left_g3' % name; old = c['_note']
    c['out'] = '../runs/'+D; c['wandb']['name'] = D; c['ihg']['spec']['obs_noise'] = dict(ON)
    c['wandb']['tags'] = [t for t in c['wandb']['tags'] if t != 'fs2']+['ref_channels_noisy', name]
    c['_note'] = ('H136WM%s = H136WMfs2 (the final setup of the H136 line trained from scratch, stage 1 = exploration noise 0.03, seed 922) with ONE change, trained FROM SCRATCH again (fresh policy, '
                  'optimizer, curriculum + sampler state and world model, step 0, no parent checkpoint): %s. Stage 2 = a fork by resume named H136WM%sq with the action noise lowered to 0.01-0.012, '
                  'started by the same rule as H136WMfs2q (takes 10-15 from the true start >= 85 %% nominal in the standard evaluation and all six succeeding from the true start in training). '
                  'Differences of this config from H136WMfs2\'s: ihg.spec.obs_noise, out, wandb name / tags. Before that (NOT a parent of this run; the note of H136WMfs2): ' % (name, WHAT, name))+old
    json.dump(c, open(P+D+'.json', 'w'), indent=1); print(D, '| fs2 + noisy reference channels, from scratch, exploration noise 0.03, seed', c['seed'])


def stage2(name, max_steps=None, steps_note='', par=None, probe=False):
    par = par or name[:-1]; c = json.load(open(P+'kin_p01L4ihgH136WM%s_left_g3.json' % par)); D = 'kin_p01L4ihgH136WM%s_left_g3' % name; old = c['_note']
    assert c['ihg']['spec']['obs_noise'] == ON
    c['out'] = '../runs/'+D; c['wandb']['name'] = D
    if max_steps: c['max_env_steps'] = max_steps
    c['wandb']['tags'] = [t for t in c['wandb']['tags'] if t not in (par, 'stage1_explore')]+['stage2_quiet', name]+(['probe'] if probe else [])
    c['min_action_std'] = .01; c['max_action_std'] = .012
    head = ('an EARLY quiet-noise fork of H136WM%s (a parallel PROBE started before the switch rule was met; the parent keeps training in its exploration stage)' if probe else 'stage 2 of H136WM%s') % par
    c['_note'] = ('H136WM%s = %s: continued from its running state (its 5-minute save; fork by resume: policy, optimizer, curriculum + sampler state, world model; the exact step '
                  'is in the run\'s state.json "forked_from") to %.2fe9 steps with ONE change: action noise quiet, min_action_std 0.03 -> 0.01, max_action_std 0.5 -> 0.012 (the config of H136WMfs2q '
                  'plus the noisy reference channels).%s Before that: ' % (name, head, c['max_env_steps']/1e9, (' '+steps_note) if steps_note else ''))+old
    json.dump(c, open(P+D+'.json', 'w'), indent=1); print(D, '|', par, '+ quiet action noise 0.012')


def stage3(name='fs2qn', max_steps=None, steps_note=''):
    par = name[:-1]; c = json.load(open(P+'kin_p01L4ihgH136WM%s_left_g3.json' % par)); D = 'kin_p01L4ihgH136WM%s_left_g3' % name; old = c['_note']
    assert not (c['ihg']['spec'].get('obs_noise') or {}).get('ref_obj') and c['min_action_std'] == .01 and c['max_action_std'] == .012 and max_steps and max_steps > c['max_env_steps']
    c['out'] = '../runs/'+D; c['wandb']['name'] = D; c['max_env_steps'] = max_steps; c['ihg']['spec']['obs_noise'] = dict(ON)
    c['wandb']['tags'] = [t for t in c['wandb']['tags'] if t != par]+['ref_channels_noisy', 'stage3_noisy', name]
    c['_note'] = ('H136WM%s = a THIRD stage on top of H136WM%s (the noise-free teacher trained from scratch in two stages): continued from its FINAL save (fork by resume: policy, optimizer, '
                  'curriculum + sampler state, world model; the exact step is in the run\'s state.json "forked_from") to %.2fe9 steps with ONE change: %s. The action noise stays quiet '
                  '(0.01-0.012).%s Differences of this config from H136WM%s\'s: ihg.spec.obs_noise, max_env_steps, out, wandb name / tags. Before that: '
                  % (name, par, max_steps/1e9, WHAT, (' '+steps_note) if steps_note else '', par))+old
    json.dump(c, open(P+D+'.json', 'w'), indent=1); print(D, '|', par, 'final + noisy reference channels, quiet action noise, to %.2fe9' % (max_steps/1e9))


def smoke(name='fsn'):
    c = json.load(open(P+'kin_p01L4ihgH136WM%s_left_g3.json' % name)); c.update(num_envs=1024, max_env_steps=3e6, ckpt_steps=1e6, wall_hours=.15, out='/data/jren313/tmp/smoke_%s_1223' % name)
    c['wandb'].update(mode='disabled', name='_smoke_H136WM'+name); c['wm'].update(fit_steps=40, k=3, n_imag=1024, warm_its=2); c['_note'] = 'smoke test of H136WM%s (small, wandb off)' % name
    json.dump(c, open(P+'_smoke_H136WM%s.json' % name, 'w'), indent=1); print('_smoke_H136WM'+name)


if __name__ == '__main__':
    for n in sys.argv[1:]:
        if n == 'smoke': smoke()
        elif n == 'fs2qn': stage3(n, float(os.environ['MAXQ']), steps_note=os.environ.get('NOTEQ', ''))
        elif n == 'fsne': stage2(n, *([float(os.environ['MAXQ'])] if os.environ.get('MAXQ') else []), steps_note=os.environ.get('NOTEQ', ''), par='fsn', probe=True)
        elif n.endswith('q'): stage2(n, *([float(os.environ['MAXQ'])] if os.environ.get('MAXQ') else []), steps_note=os.environ.get('NOTEQ', ''))
        else: stage1(n)
