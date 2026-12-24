"""mk_eval_cfg.py RUN OUTDIR : evaluation configs for a run of the H136 line. Base = the H136WMb config (136 clips video_h136b, the original randomisation ranges, success
6 mm / 10 deg + wrist 15 mm / 15 deg) with THIS run's reference gate (the gate is part of how the reference is fed to the policy). cfg136.json = the 136 clips,
cfgfe.json = the 53-member takes 10-15 family (/data/jren313/eval_fam/fe)."""
import json, sys, copy
RR = '/data/jren313/vega-wuji-pipette-rl/'; run, out = sys.argv[1], sys.argv[2]
B = json.load(open(RR+'tracker/configs/kin_p01L4ihgH136WMb_left_g3.json')); C = json.load(open(RR+'tracker/configs/%s.json' % run))
B['task'] = RR+'tasks/task_p01L4vtecG_left_take4_onilab_rl_soft_lean'; B['wandb']['mode'] = 'disabled'; I = B['ihg']; I['gate'] = C['ihg']['gate']
for k in ('encoder', 'series', 'skills8', 'ref', 'goals', 'stab_ref', 'starts'):
    if not I[k].startswith('/'): I[k] = RR+I[k]
assert C['task'].endswith('task_p01L4vtecG_left_take4_onilab_rl_soft_lean') and 'video_h136b' in I['ref']
for k in ('achieve', 'success'): assert C['ihg'][k] == I[k], k
assert C['ihg']['spec']['wrist_action'] == I['spec']['wrist_action'] and C['tracker']['timefree'] == B['tracker']['timefree'] and C['ihg'].get('ref_pad_s') == I.get('ref_pad_s')
on = C['ihg']['spec'].get('obs_noise')   # (12-23) a run trained with its own observation-noise settings (noisy reference channels) is evaluated with them
if on: I['spec']['obs_noise'] = on
json.dump(B, open(out+'/cfg136.json', 'w'), indent=1)
F = copy.deepcopy(B); J = F['ihg']; J['ref'], J['goals'], J['stab_ref'], J['starts'] = ['/data/jren313/eval_fam/fe/fam_%s.npz' % x for x in ('ref', 'goal', 'vol', 'start')]
json.dump(F, open(out+'/cfgfe.json', 'w'), indent=1); print('eval configs for', run, '| gate', I['gate'], '| obs_noise', I['spec'].get('obs_noise'))
