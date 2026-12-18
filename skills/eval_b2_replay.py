"""(12-04) B2 references in physics: every world plays one reference (skills/b2_residual.py env, tracker_env time-free) for one episode, with
the policy's residual = 0 (no --ckpt: open-loop replay of the reference command) or a trained B2 policy (--ckpt), and reports per start class
(tail / roll offset): held to the end (no drop), when the drops happen, the end state vs v15m (in-hand mm / deg, roll, tilt).
   .venv-rl-head/bin/python -I skills/eval_b2_replay.py tracker/configs/kin_p01L4b2roll_left_g3.json --per-class 64 [--voc 1] [--dr] [--ckpt PATH]"""
import argparse, json, math, sys
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT/'tracker'), str(ROOT/'deps_from_g1ps/tools/rl'), str(ROOT/'skills')]
import tracker_env as E, b2_residual as B2m

p = argparse.ArgumentParser(); p.add_argument('config', type=Path); p.add_argument('--per-class', type=int, default=64); p.add_argument('--voc', type=float, default=0.)
p.add_argument('--dr', action='store_true', help='the config physics DR + pushes (default: nominal, no pushes)'); p.add_argument('--ckpt', type=Path); p.add_argument('--seed', type=int, default=7)
p.add_argument('--out', type=Path); p.add_argument('--record', type=Path, help='(12-05) npz of per-step qpos / goal distance E / end metrics for videos (skills/render_b2_policy.py)'); a = p.parse_args()
C = json.loads(a.config.read_text()); rel = lambda x: (Path(x) if Path(x).is_absolute() else (a.config.parent/x)).resolve()
X = json.loads(json.dumps(C['extras']))
if not a.dr: X.pop('perturb', None)
TR = C.get('tracker', {})
kw = dict(dr=C['dr'] if a.dr else None, extras=X, reward_scale=C['reward_scale'], voc_scale=a.voc, voc_kp=TR.get('voc_kp', 400.), voc_kd=TR.get('voc_kd', 40.), voc_free_frac=0., timefree=TR.get('timefree'))
if C.get('group_scale'): kw['group_scale'] = C['group_scale']
for k_ in ('plunger_weight', 'thumb_press_scale'):
    if C.get(k_) is not None: kw[k_] = C[k_]
R = np.load(ROOT/C['b2']['refs']); ro = np.asarray(R['roll_off'], float); kind = np.asarray(R['kind']).astype(str); rng = np.random.default_rng(a.seed)
keys = ['tail']+sorted({float(x) for x in ro[np.isfinite(ro)]}); pick = []
for k in keys:
    mm = np.flatnonzero(kind == 'tail') if k == 'tail' else np.flatnonzero(ro == k); pick += list(rng.choice(mm, min(a.per_class, len(mm)), replace=False))
pick = np.array(pick); N = len(pick)
env = E.BimanualGpuEnv(rel(C['task']), N, device='cuda:0', seed=a.seed, nconmax=C.get('nconmax', 200), njmax=C.get('njmax', 1600), naconmax_per_world=C.get('naconmax_per_world', 400), starts=C['starts'], **kw)
B = B2m.B2Ref(env, C['b2']); B.fixed = torch.as_tensor(pick, device=env.device); B._tf_apply(torch.arange(N, device=env.device)); env._launch(env.g_kin); env.obs = env._observe()
orig = env._reward_and_termination
REC = {'qpos': [], 'E': [], 'last': []}
def rt(r_):
    out = orig(r_); B.step_reward(out[3])
    if a.record:   # (12-05) state before the resets of this step's finished worlds
        W_, O_, Lp_, LR_, _ = B._state(); REC['qpos'].append(env.qpos.float().cpu().numpy()); REC['last'].append(B.last.cpu().numpy())
        REC['E'].append((B._goal(W_, O_, Lp_, LR_)[0] if B.dx else torch.zeros(N, device=env.device)).cpu().numpy())
    return out
env._reward_and_termination = rt
pol = None
if a.ckpt:
    import gpu_train as GT
    from types import SimpleNamespace
    ga = SimpleNamespace(steps_per_env=24, lr=3e-4, init_std=.1, entropy_coef=0., no_value_clip=True, deployable=False)
    venv, runner = GT.make_runner(env, ga, None); runner.load(str(a.ckpt), map_location=env.device); pol = runner.get_inference_policy(device=env.device)
first = torch.full((N,), -1, dtype=torch.long, device=env.device); succ = torch.zeros(N, dtype=torch.bool, device=env.device); endm = torch.zeros(N, 4, device=env.device)
T = int(B.len[B.fixed].max()); obs = env.obs
with torch.inference_mode():
    for t in range(T+2):
        act = pol(env.get_observations()) if pol is not None else torch.zeros(N, env.nu, device=env.device)
        last = B.last.clone(); obs, rew, done, ex = env.step(act)
        new = done & (first < 0)
        if bool(new.any()): first[new] = t+1; succ[new] = ex['success'][new]; endm[new] = B.last[new]
        if bool((first >= 0).all()): break
first, succ, endm = first.cpu().numpy(), succ.cpu().numpy(), endm.cpu().numpy(); L = np.asarray(R['len'])[pick]
cls = np.array([0 if kind[j] == 'tail' else keys.index(ro[j]) for j in pick]); rows = []
print('replay: %s | %s | voc %.2f | %s | %d worlds' % (a.config.name, 'policy '+str(a.ckpt) if a.ckpt else 'zero residual', a.voc, 'DR + pushes' if a.dr else 'nominal', N))
for c, k in enumerate(keys):
    s_ = cls == c; h = succ[s_]; fr = (first[s_]/np.maximum(L[s_]-1, 1))[~h]
    e_ = endm[s_][h] if h.any() else np.full((1, 4), np.nan)
    row = dict(cls=str(k), n=int(s_.sum()), held=float(h.mean()), drop_at_frac_p50=float(np.median(fr)) if len(fr) else None, end_inhand_mm=float(np.median(e_[:, 0])),
               end_inhand_deg=float(np.median(e_[:, 1])), end_roll_deg=float(np.median(e_[:, 2])), end_tilt_deg=float(np.median(e_[:, 3])), len_s=float(np.median(L[s_]))*.02)
    rows.append(row); print('%-6s n %3d | held %3.0f %% | drops at p50 %s of the reference | end (held): in-hand %5.1f mm %5.1f deg, roll %5.1f deg, tilt %5.1f deg | length p50 %.1f s' % (
        row['cls'], row['n'], 100*row['held'], '-' if row['drop_at_frac_p50'] is None else '%.0f %%' % (100*row['drop_at_frac_p50']), row['end_inhand_mm'], row['end_inhand_deg'], row['end_roll_deg'], row['end_tilt_deg'], row['len_s']))
if a.record:
    np.savez_compressed(a.record, qpos=np.stack(REC['qpos']).astype(np.float32), E=np.stack(REC['E']).astype(np.float32), last=np.stack(REC['last']).astype(np.float32), pick=pick,
                        first=first, succ=succ, cls=cls, keys=np.array([str(k) for k in keys]), refs=str(C['b2']['refs']), ckpt=str(a.ckpt), voc=a.voc, dr=a.dr, qpos0=np.asarray(R['qpos'])[pick])
    print('recorded', a.record, flush=True)
if a.out: a.out.write_text(json.dumps(dict(rows=rows, pick=pick.tolist(), first=first.tolist(), succ=succ.tolist()), indent=1))
