"""(11-27) Evaluation of a TIME-FREE pickup policy (tracker_env timefree mode: clock frozen at the start frame, fixed base command, episodes of
timefree.horizon_s; tracker/make_timefree_start.py start state). Same physics / no DR / deterministic actor mean as eval_pickup.py, from the
start state, for the whole horizon. Per world:
  end_ok     no failure (state-based: pipette > drop_dist from the wrist, etc.) during the horizon
  lifted     the pipette rose >= 8 cm above its rest height at some point; t_lift5_s = first time it is >= 5 cm up
  held_end   at the end the pipette is >= 5 cm up and within the goal's held distance of the wrist
  tilt_deg   final tilt from vertical; success = end_ok & held_end & tilt <= 10 deg (the user's standard: no real drop + final tilt <= 10)
  goal_*     final state vs extras.goal.target (mirrored v15): pipette in the wrist (mm / deg), wrist in the world (mm / deg), fingers (deg)
  along_mm   final wrist position along the pipette axis (+ = toward the plunger; demos' hold p50 -11, mirrored v15 +75)
--rec REC.npz also writes the trajectory of --rec-worlds worlds for render_pickup_row.py: frame = k0 + step x frame_step (the reference column then
plays the take from k0 in real time, for comparing the pace).
--rsi-s T starts every world from the reference state at T s (as the training RSI does) instead of the table pinch.
  cd rl; python -I eval_timefree.py CONFIG.json --ckpt TEACHER.pt [--n 64] [--rsi-s T] [--out OUT.json] [--dump-worlds W.npz] [--rec REC.npz --rec-worlds 0 1 2]"""
import argparse, json, math, sys, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np, torch
HERE = Path(__file__).resolve().parent
import os as _os
ROOT = Path(_os.environ.get('G1PS_ROOT', str(HERE.parent/'deps_from_g1ps')))
sys.path[:0] = [str(HERE), str(HERE.parent/'tracker'), str(ROOT/'tools/rl')]
import tracker_env as TE
import vega_res_env as E
import gpu_train as GT

p = argparse.ArgumentParser(); p.add_argument('config', type=Path); p.add_argument('--ckpt', type=Path); p.add_argument('--n', type=int, default=64)
p.add_argument('--out', type=Path); p.add_argument('--dump-worlds', type=Path); p.add_argument('--rec', type=Path); p.add_argument('--rec-worlds', type=int, nargs='+', default=[0, 1, 2])
p.add_argument('--horizon-s', type=float, help='default: the config\'s timefree.horizon_s')
p.add_argument('--rsi-s', type=float, help='(11-28) start every world from the take-4 reference state at this time (s) instead of the table pinch')
a0 = p.parse_args(); t_start = time.time()
C = json.loads(a0.config.read_text()); rel = lambda x: (Path(x) if Path(x).is_absolute() else (a0.config.parent/x)).resolve()
task = rel(C['task']); TR = C.get('tracker', {}); tf = dict(TR['timefree']); N = a0.n
if a0.horizon_s: tf['horizon_s'] = a0.horizon_s
tf.pop('rsi', None)   # (11-28) evaluation starts from the table pinch, or with --rsi-s from one in-hand reference state
if a0.rsi_s is not None: tf['rsi'] = {'from_s': a0.rsi_s, 'to_s': a0.rsi_s, 'every_s': .1, 'frac': 1.}
ex = {k_: v_ for k_, v_ in C.get('extras', {}).items() if k_ != 'perturb'}
kw = dict(dr=None, extras=ex, reward_scale=C.get('reward_scale', .01))
for k in ('arm_scale', 'finger_scale', 'group_scale', 'thumb_press_scale', 'plunger_weight'):
    if C.get(k) is not None: kw[k] = C[k]
env = TE.BimanualGpuEnv(task, N, seed=123, nconmax=200, njmax=1600, naconmax_per_world=400, terminate=False, auto_reset=False, starts=C['starts'],
                        timefree=tf, voc_scale=0., **kw)
policy = None
if a0.ckpt:
    a = SimpleNamespace(steps_per_env=C.get('steps_per_env', 24), lr=3e-4, init_std=C.get('init_std', .1), no_value_clip=True, deployable=False)
    venv, runner = GT.make_runner(env, a, None); runner.load(str(a0.ckpt), map_location=env.device); pol = runner.get_inference_policy(device=env.device)
    policy = lambda: pol(env.get_observations())
dev = env.device; m = env.mjm; k0 = env.tf_k0 if a0.rsi_s is None else int(round(a0.rsi_s*100)); T = env.tf_T
env.reset_envs(torch.ones(N, dtype=torch.bool, device=dev)); env._launch(env.g_kin); env.obs = env._observe()
r = np.load(task/'reference.npz'); nfr = len(r['timestamps']); z_rest = float(np.asarray(r['pipette_rest'])[2, 3])
G = (C.get('extras') or {}).get('goal') or {}; held_d = float(G.get('held_dist_m', .14))
first_fail = torch.full((N,), -1, dtype=torch.long, device=dev); fail_reason = torch.zeros(N, 2, dtype=torch.long, device=dev)
zmax = torch.zeros(N, device=dev); t5 = torch.full((N,), -1., device=dev)
RW = [w for w in a0.rec_worlds if w < N]; qs = [env.qpos[RW].cpu().numpy().copy()] if a0.rec else None
for i in range(T):
    with torch.inference_mode():
        act = policy().clamp(-1, 1) if policy is not None else torch.zeros(N, env.nu, device=dev)
        obs, rew, done, ex_ = env.step(act)
    live = first_fail < 0; f_any = (ex_['reasons'] > 0).any(1); newly = f_any & live
    first_fail[newly] = i+1; fail_reason[newly] = ex_['reasons'][newly].long()
    W, O = env._poses('right'); lz = O[:, 2, 3]-z_rest; zmax = torch.maximum(zmax, lz)
    t5 = torch.where((t5 < 0) & (lz >= .05), torch.full_like(t5, (i+1)*TE.CONTROL_DT), t5)
    if a0.rec: qs.append(env.qpos[RW].cpu().numpy().copy())
W, O = env._poses('right'); loc = E.rinv(W)@O; c = lambda x: x.cpu().numpy()
tilt = c(torch.rad2deg(torch.arccos(O[:, 2, 2].clamp(-1, 1)))); lz = c(O[:, 2, 3]-z_rest); dist = c((O[:, :3, 3]-W[:, :3, 3]).norm(dim=-1))
along = c(-(loc[:, :3, 3]*loc[:, :3, 2]).sum(-1))*1e3   # wrist in the pipette frame, along the pipette axis: -(R^T p) . e_z = -(p . z_axis_in_wrist)
gx = getattr(env, 'x_goal', None); goal = {}
if gx is not None and 'W' in gx:
    Tg, Wt = gx['T'], gx['W']
    goal = {'goal_inhand_mm': c((loc[:, :3, 3]-Tg[None, :3, 3]).norm(dim=-1))*1e3, 'goal_inhand_deg': np.degrees(c(E.rot_angle(loc[:, :3, :3], Tg[None, :3, :3].expand(N, 3, 3)))),
            'goal_wrist_mm': c((W[:, :3, 3]-Wt[None, :3, 3]).norm(dim=-1))*1e3, 'goal_wrist_deg': np.degrees(c(E.rot_angle(W[:, :3, :3], Wt[None, :3, :3].expand(N, 3, 3)))),
            'goal_fingers_deg': np.degrees(c((env.qpos[:, env.aq][:, gx['ai']]-gx['q']).abs().mean(1)))}
end_ok = c(first_fail < 0); lifted = c(zmax >= .08); held_end = (lz >= .05) & (dist <= held_d); succ = end_ok & held_end & (tilt <= 10.)
q3 = lambda x: [round(float(np.percentile(x, v)), 1) for v in (10, 50, 90)] if len(x) else None
from collections import Counter
ff = c(first_fail); fr = c(fail_reason)
reasons = Counter(','.join(('pipette:' if j == 0 else 'tube:')+E.FAILURES[fr[w, j]-1] for j in (0, 1) if fr[w, j] > 0) for w in range(N) if ff[w] >= 0)
t5n = c(t5)
res = {'config': str(a0.config), 'task': str(task), 'policy': str(a0.ckpt or 'zero residual'), 'n': N, 'k0': k0, 'horizon_s': T*TE.CONTROL_DT,
       'success': int(succ.sum()), 'end_ok': int(end_ok.sum()), 'lifted_8cm': int(lifted.sum()), 'held_end': int(held_end.sum()), 'tilt_le10': int((tilt <= 10.).sum()),
       'first_fail_s_p10_50_90': q3(ff[ff >= 0]*TE.CONTROL_DT), 'fail_reasons': reasons.most_common(6),
       't_lift5_s_p10_50_90': q3(t5n[t5n >= 0]), 'never_lift5': int((t5n < 0).sum()), 'lift_max_mm_p10_50_90': q3(c(zmax)*1e3),
       'tilt_deg_p10_50_90': q3(tilt), 'along_mm_p10_50_90': q3(along), **{k_+'_p10_50_90': q3(v_) for k_, v_ in goal.items()}, 'wall_s': round(time.time()-t_start, 1)}
print(json.dumps(res, indent=1))
if a0.out: a0.out.parent.mkdir(parents=True, exist_ok=True); a0.out.write_text(json.dumps(res, indent=1)+'\n')
if a0.dump_worlds:
    np.savez(a0.dump_worlds, end_ok=end_ok, held_end=held_end, success=succ, first_fail_step=ff, reason=fr, tilt_deg=tilt, lift_mm=lz*1e3, lift_max_mm=c(zmax)*1e3,
             t_lift5_s=t5n, along_mm=along, **goal)
if a0.rec:
    Q = np.stack(qs, 0); nst = len(Q); FR = np.minimum(k0+np.arange(nst)*env.frame_step, nfr-1)[:, None].repeat(len(RW), 1)
    ffr = np.array([int(min(k0+ff[w]*env.frame_step, nfr-1)) if ff[w] >= 0 else -1 for w in RW])
    np.savez_compressed(a0.rec, qpos=Q, frame=FR, first_fail=ffr, task=str(task), worlds=np.array(RW)); print('wrote', a0.rec, Q.shape)
