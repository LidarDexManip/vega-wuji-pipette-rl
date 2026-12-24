"""(12-06) Evaluate the in-hand goal setting (skills/inhand_goal.py) in physics: every world gets one goal (per class), runs one episode with
zero action (no --ckpt: the start command held) or a trained policy (--ckpt), and reports per goal class: held (no drop), success (relation +
wrist within the success tolerances at the time-out), goal reached during the episode, end relation / wrist errors, the largest wrist excursion,
the palm + 5 distal contacts at the end, and (--trace) the wrist / relation error over time.
   .venv-rl-head/bin/python -I skills/eval_ihg.py tracker/configs/kin_p01L4ihg1_left_g3.json --per-class 32 [--voc 1] [--dr] [--ckpt PATH] [--record REC.npz]"""
import argparse, json, sys
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT/'tracker'), str(ROOT/'deps_from_g1ps/tools/rl'), str(ROOT/'skills')]
import tracker_env as E, inhand_goal as IH

p = argparse.ArgumentParser(); p.add_argument('config', type=Path); p.add_argument('--per-class', type=int, default=32); p.add_argument('--voc', type=float, default=0.)
p.add_argument('--dr', action='store_true'); p.add_argument('--ckpt', type=Path); p.add_argument('--seed', type=int, default=7); p.add_argument('--goals')
p.add_argument('--out', type=Path); p.add_argument('--record', type=Path); p.add_argument('--trace', action='store_true')
p.add_argument('--act-noise', type=float, default=0., help='(12-13, test) Gaussian exploration noise of this std added to the policy action'); p.add_argument('--noise-hold', type=int, default=1, help='steps one noise sample is held (1 = white, as in training)')
p.add_argument('--per-goal', type=int, help='(12-08) every goal of the file this many times (instead of --per-class random picks)')
p.add_argument('--set-act', help='(12-22, test) fix policy output slots to values, e.g. "6=0,7=0,8=0,9=0" (slot = index in the policy output: 0-5 wrist, 6-25 the 20 finger joints in actuator order)'); a = p.parse_args()
C = json.loads(a.config.read_text()); rel = lambda x: (Path(x) if Path(x).is_absolute() else (a.config.parent/x)).resolve()
X = json.loads(json.dumps(C['extras']))
if not a.dr: X.pop('perturb', None)
TR = C.get('tracker', {}); IC = dict(C['ihg'])
if a.goals: IC['goals'] = a.goals
kw = dict(dr=C['dr'] if a.dr else None, extras=X, reward_scale=C['reward_scale'], voc_scale=a.voc, voc_kp=TR.get('voc_kp', 400.), voc_kd=TR.get('voc_kd', 40.), voc_free_frac=0., timefree=TR.get('timefree'))
if C.get('group_scale'): kw['group_scale'] = C['group_scale']
if C.get('deployable'): kw['obs_mode'] = 'deployable'   # (12-11) asymmetric actor / critic (ihg.spec)
for k_ in ('plunger_weight', 'thumb_press_scale'):
    if C.get(k_) is not None: kw[k_] = C[k_]
Gz = np.load(IC['goals'] if Path(IC['goals']).is_absolute() else ROOT/IC['goals']); cl, CN = IH.goal_classes(Gz, IC)
rng = np.random.default_rng(a.seed); pick = np.concatenate([rng.choice(np.flatnonzero(cl == c), a.per_class, replace=int((cl == c).sum()) < a.per_class) for c in range(len(CN)) if (cl == c).any()])   # (12-07) few goals (ref mode: 1): repeated
if a.per_goal: pick = np.repeat(np.arange(len(cl)), a.per_goal)
N = len(pick)
env = E.BimanualGpuEnv(rel(C['task']), N, device='cuda:0', seed=a.seed, nconmax=C.get('nconmax', 200), njmax=C.get('njmax', 1600), naconmax_per_world=C.get('naconmax_per_world', 400), starts=C['starts'], **kw)
B = IH.InHandGoal(env, IC); B.fixed = torch.as_tensor(pick, device=env.device); B._tf_apply(torch.arange(N, device=env.device)); env._launch(env.g_kin); env.obs = env._observe()
if getattr(B, 'spec', None) is not None and B.spec.obs: B.spec.observe()
orig = env._reward_and_termination; TRc = {'w': [], 'c': [], 'r': [], 'q': [], 'wc': [], 'cm': [], 'cp': [], 'cv': [], 'ph': []}
def rt(r_):
    out = orig(r_); B.step_reward(out[3])
    if a.trace or a.record: TRc['w'].append(B.last[:, 2].cpu().numpy()); TRc['c'].append(B.last[:, 0].cpu().numpy()); TRc['r'].append(B.last[:, 1].cpu().numpy())
    if a.record: TRc['q'].append(env.qpos.float().cpu().numpy())
    if a.record and getattr(B, 'gate', None) is not None: TRc['ph'].append(torch.stack([B.phf, B.g_rate], 1).float().cpu().numpy())   # (12-16) gated reference: each world's reference index + rate
    if a.record and getattr(getattr(B, 'spec', None), 'wa_on', False): TRc['wc'].append(torch.cat([B.spec.dp, B.spec.dr], 1).float().cpu().numpy())   # (12-14) the policy's wrist offset in effect (m, rad)
    if a.record and B.gV is not None:   # (12-16, user: "for 3d visualizer view, could you also add the contact point volumn") the reward's own contact points of the
        import vega_extras as XE, contact_volume as CV   # holding hand's links on the pipette (force > force_alpha x weight, force-weighted mean, pipette frame) and their hull volume (w_stab)
        cu_, pt_ = XE.contacts(env)[:2]; cu_, pt_ = cu_[:, B.rh], pt_[:, B.rh]; TRc['cm'].append(cu_.cpu().numpy()); TRc['cp'].append(pt_.to(torch.float16).cpu().numpy())
        TRc['cv'].append(CV.hull_volume(pt_*100., cu_, K=int(B.cfg['stab_K'])).float().cpu().numpy())
    return out
env._reward_and_termination = rt
pol = None
if a.ckpt:
    import gpu_train as GT
    from types import SimpleNamespace
    ga = SimpleNamespace(steps_per_env=24, lr=3e-4, init_std=.1, entropy_coef=0., no_value_clip=True, deployable=bool(C.get('deployable')))
    venv, runner = GT.make_runner(env, ga, None); runner.load(str(a.ckpt), map_location=env.device); pol = runner.get_inference_policy(device=env.device)
_ns = 0; _nz = None
first = torch.full((N,), -1, dtype=torch.long, device=env.device); held = torch.zeros(N, dtype=torch.bool, device=env.device); endm = torch.zeros(N, 6, device=env.device)
reached = torch.zeros(N, dtype=torch.bool, device=env.device); wmax = torch.zeros(N, device=env.device); T = int(env.tf_T.max()); prog = torch.zeros(N, 2, device=env.device)
with torch.inference_mode():
    for t in range(T+2):
        act = pol(env.get_observations()) if pol is not None else torch.zeros(N, env.nu, device=env.device)
        if a.set_act and pol is not None:
            for kv_ in a.set_act.split(','): act[:, int(kv_.split('=')[0])] = float(kv_.split('=')[1])
        if a.act_noise > 0:
            if _ns % max(1, a.noise_hold) == 0: _nz = torch.randn_like(act)
            act = act+a.act_noise*_nz; _ns += 1
        rch, wm_, pr_ = B.reached.clone(), B.wmax.clone(), torch.stack([B.prog, B.pmax], 1); obs, rew, done, ex = env.step(venv.full(act) if pol is not None else act)
        new = done & (first < 0)
        if bool(new.any()): first[new] = t+1; held[new] = ex['success'][new]; endm[new] = B.last[new]; reached[new] = (rch | B.reached)[new]; wmax[new] = torch.maximum(wm_, B.wmax)[new]; prog[new] = pr_[new]
        if bool((first >= 0).all()): break
S = B.cfg['success']; pt, rt = B._tol(S); pt, rt = pt.cpu().numpy()*1e3, np.degrees(rt.cpu().numpy())
first, held, endm, reached, wmax, prog = first.cpu().numpy(), held.cpu().numpy(), endm.cpu().numpy(), reached.cpu().numpy(), wmax.cpu().numpy(), prog.cpu().numpy()
ok = held & (endm[:, 0] < pt) & (endm[:, 1] < rt) & (endm[:, 2] < S['wrist_mm']) & (endm[:, 3] < S['wrist_deg'])
tall = (endm[:, 5] >= 5) & ((endm[:, 4] >= 6) if (B.tips or {}).get('palm') else True)   # (12-07) all 5 fingertips (+ palm) touching at the end
if B.tips is not None and B.tips['success']: ok = ok & tall
c_ = cl[pick]; rows = []
print('ihg eval: %s | %s | voc %.2f | %s | %d worlds' % (a.config.name, 'policy '+str(a.ckpt) if a.ckpt else 'zero action', a.voc, 'DR + pushes' if a.dr else 'nominal', N))
for c, nm in enumerate(CN):
    s_ = c_ == c
    if not s_.any(): continue
    h = held[s_]; e_ = endm[s_][h] if h.any() else np.full((1, 6), np.nan)
    row = dict(cls=nm, n=int(s_.sum()), held=float(h.mean()), success=float(ok[s_].mean()), reached=float(reached[s_].mean()), drop_s_p50=float(np.median(first[s_][~h]*.02)) if (~h).any() else None,
               end_rel_mm=float(np.median(e_[:, 0])), end_rel_deg=float(np.median(e_[:, 1])), end_wrist_mm=float(np.median(e_[:, 2])), end_wrist_deg=float(np.median(e_[:, 3])),
               max_wrist_mm_p50=float(np.median(wmax[s_])), end_contacts_p50=float(np.median(e_[:, 4])), all6_contacts=float((e_[:, 4] >= 6).mean()) if h.any() else 0., tips5_all=float(tall[s_][h].mean()) if h.any() else 0.)
    if nm.startswith('ax'): row.update(prog_end_p50=float(np.median(prog[s_][h, 0])) if h.any() else None, prog_max_p50=float(np.median(prog[s_][h, 1])) if h.any() else None,
                         prog_end_ge50=float((prog[s_][:, 0] >= .5).mean()), prog_end_ge80=float((prog[s_][:, 0] >= .8).mean()))
    rows.append(row); print('%-5s n %3d | held %3.0f %% success %3.0f %% reached %3.0f %% | drop p50 %s s | end rel %5.1f mm %5.1f deg | wrist end %5.1f mm %5.1f deg, max %5.1f mm | contacts p50 %.0f, all 6 %3.0f %%, all 5 tips %3.0f %%' % (
        nm, row['n'], 100*row['held'], 100*row['success'], 100*row['reached'], '-' if row['drop_s_p50'] is None else '%.1f' % row['drop_s_p50'], row['end_rel_mm'], row['end_rel_deg'],
        row['end_wrist_mm'], row['end_wrist_deg'], row['max_wrist_mm_p50'], row['end_contacts_p50'], 100*row['all6_contacts'], 100*row['tips5_all']))
    if nm.startswith('ax') and row.get('prog_end_p50') is not None: print('      axial progress (slide done / asked, held worlds): end p50 %4.0f %%, best p50 %4.0f %% | end >= 50 %%: %3.0f %% of worlds, >= 80 %%: %3.0f %%' % (
        100*row['prog_end_p50'], 100*row['prog_max_p50'], 100*row['prog_end_ge50'], 100*row['prog_end_ge80']))
gv = np.asarray(Gz['value'], float)[pick]
if len(np.unique(gv)) > 1 and len(np.unique(gv)) <= 24:   # (12-08) per goal value (e.g. the axial family's +-10..30 mm)
    print('per goal value:')
    for v in np.unique(gv):
        s_ = gv == v; h = held[s_]; e_ = endm[s_][h] if h.any() else np.full((1, 6), np.nan)
        print('  %+6.1f n %3d | held %3.0f %% success %3.0f %% reached %3.0f %% | end rel p50 %5.1f mm %5.1f deg (tol %.1f mm) | wrist end %4.1f mm | progress end p50 %4.0f %% best %4.0f %% | all 5 tips %3.0f %%' % (
            v, s_.sum(), 100*h.mean(), 100*ok[s_].mean(), 100*reached[s_].mean(), np.median(e_[:, 0]), np.median(e_[:, 1]), np.median(pt[s_]), np.median(e_[:, 2]),
            100*np.median(prog[s_][h, 0]) if h.any() else np.nan, 100*np.median(prog[s_][h, 1]) if h.any() else np.nan, 100*tall[s_][h].mean() if h.any() else 0.))
if a.trace:
    Wt = np.stack(TRc['w']); Ct = np.stack(TRc['c']); Rt = np.stack(TRc['r'])
    for t in (0, 25, 50, 100, 200, 300, 399):
        if t < len(Wt): print('t %4.1f s: wrist err p50/p90 %5.1f / %5.1f mm | relation err p50 %5.1f mm %5.1f deg' % (t*.02, np.median(Wt[t]), np.percentile(Wt[t], 90), np.median(Ct[t]), np.median(Rt[t])))
if a.record:
    np.savez_compressed(a.record, qpos=np.stack(TRc['q']).astype(np.float32), wrist=np.stack(TRc['w']), rel_mm=np.stack(TRc['c']), rel_deg=np.stack(TRc['r']), pick=pick, cls=c_, cls_names=np.array(CN), prog=prog, first=first,
                        held=held, ok=ok, tips_all=tall, end_contacts=endm[:, 4], end_tips=endm[:, 5], goalL=Gz['L'][pick], goal_q=Gz['q'][pick], start_j=Gz['j'][pick], tol_mm=pt, tol_deg=rt, ckpt=str(a.ckpt), voc=a.voc, dr=a.dr, **({'wrist_cmd': np.stack(TRc['wc'])} if TRc['wc'] else {}), **({'ph': np.stack(TRc['ph'])} if TRc['ph'] else {}),
                        **({'ct_mask': np.stack(TRc['cm']), 'ct_pts': np.stack(TRc['cp']), 'ct_vol': np.stack(TRc['cv']), 'ct_links': np.array([env.x_link_names[int(i)] for i in B.rh]), 'ct_vgoal': B.gV[B.fixed].cpu().numpy(), 'ct_K': int(B.cfg['stab_K'])} if TRc['cm'] else {}))
    print('recorded', a.record)
if a.out: a.out.write_text(json.dumps(dict(rows=rows, pick=pick.tolist()), indent=1))
