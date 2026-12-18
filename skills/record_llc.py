"""(12-03, user: "do you have a video of the current checkpoint") Record rollouts of the skill-conditioned LLC (skills/skill_llc.py) from chosen
start states, deterministic actor mean, no resets, no random clip switching, for rendering with skills/render_llc.py.

Start choice: --starts K1 K2 ... (indices into skills/data/skill_starts.npz), or --per-label N (N starts per demo segment label, longest
remaining clip first). Saved per step: qpos, the demo frame each world is at (ptr + 1 = the frame its state corresponds to), the
commanded z, the consistency / object / grip rewards; per world: start index, take, label, first failure step.
   cd tracker; MUJOCO_GL=egl ../.venv-rl-head/bin/python -I ../skills/record_llc.py configs/kin_p01L4skllc2_left_g3.json runs/kin_p01L4skllc2_left_g3/latest.pt OUT.npz"""
import argparse, json, sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np, torch

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path[:0] = [str(ROOT/'tracker'), str(ROOT/'rl'), str(HERE), str(ROOT/'deps_from_g1ps/tools/rl')]
import tracker_env as TE, gpu_train as GT, skill_llc as SKm

p = argparse.ArgumentParser(); p.add_argument('config', type=Path); p.add_argument('ckpt', type=Path); p.add_argument('out', type=Path)
p.add_argument('--starts', type=int, nargs='+'); p.add_argument('--per-label', type=int, default=1); p.add_argument('--labels', default='gait_step,regrasp,reorient,transport,lift,press')
p.add_argument('--seconds', type=float, default=6.); p.add_argument('--switch', action='store_true', help='keep the random clip switching of training')
a = p.parse_args()
C = json.loads(a.config.read_text()); rel = lambda x: (Path(x) if Path(x).is_absolute() else (a.config.parent/x)).resolve()
B = np.load(ROOT/C['skill'].get('starts', 'skills/data/skill_starts.npz'))
S = np.load(ROOT/C['skill'].get('series', 'skills/data/skill_series.npz'))
if a.starts: js = list(a.starts)
else:   # per label: the starts with the most clip left (long demo continuation), from different takes when possible
    rem = (S['starts'][B['seq']]+S['lens'][B['seq']])-(S['starts'][B['seq']]+B['frame']); js = []
    for lab in a.labels.split(','):
        ix = [int(i) for i in np.argsort(-rem) if B['label'][i] == lab]; seen = set()
        for i in ix:
            if len([j for j in js if B['label'][j] == lab]) >= a.per_label: break
            if B['take'][i] in seen: continue
            js.append(i); seen.add(B['take'][i])
N = len(js); print('starts', [(j, str(B['take'][j]), str(B['label'][j])) for j in js], flush=True)
TR = C.get('tracker', {}); kw = dict(dr=C.get('dr'), extras=C['extras'], reward_scale=C.get('reward_scale', .01))
if C.get('group_scale'): kw['group_scale'] = C['group_scale']
for k_ in ('plunger_weight', 'thumb_press_scale'):
    if C.get(k_) is not None: kw[k_] = C[k_]
tf = dict(TR['timefree']); tf['horizon_s'] = max(float(tf.get('horizon_s', 4.)), a.seconds+1.)
env = TE.BimanualGpuEnv(rel(C['task']), N, seed=123, nconmax=C.get('nconmax', 200), njmax=C.get('njmax', 1600), naconmax_per_world=C.get('naconmax_per_world', 400),
                        terminate=False, auto_reset=False, starts=C['starts'], voc_scale=0., voc_kp=TR.get('voc_kp', 400.), voc_kd=TR.get('voc_kd', 40.), timefree=tf, **kw)
sk = dict(C['skill']); sk['switch_hz'] = sk.get('switch_hz', .2) if a.switch else 0.
SK = SKm.SkillLLC(env, sk); dev = env.device
ids = torch.arange(N, device=dev); SK._tf_apply(ids, j=torch.as_tensor(js, device=dev)); env._launch(env.g_kin); SK.cnt[:] = 0; SK.prev = None; SK.after_step(); env.obs = env._observe()
ar = SimpleNamespace(steps_per_env=24, lr=3e-4, init_std=.1, entropy_coef=0., no_value_clip=True, deployable=False); venv, runner = GT.make_runner(env, ar, None)
runner.load(str(a.ckpt), map_location=dev); pol = runner.get_inference_policy(device=dev)
T = int(round(a.seconds/.02)); qs, fr, zs = [env.qpos.cpu().numpy().copy()], [(SK.ptr).cpu().numpy().copy()], []; R = {'rc': [], 'ro': [], 'rg': [], 'f': []}
orig = env._reward_and_termination
def wrapped(r_):   # as train_tracker: the skill hook runs inside the env step (z advances before the next observation)
    out_ = orig(r_); R['f'].append((SK.ptr+1).cpu().numpy().copy()); rs, rc, ok, ro, rg, okt = SK.step_reward()
    R['rc'].append(torch.where(ok, rc, torch.full_like(rc, float('nan'))).cpu().numpy()); R['ro'].append(torch.where(okt, ro, torch.full_like(ro, float('nan'))).cpu().numpy())
    R['rg'].append(torch.where(okt, rg, torch.full_like(rg, float('nan'))).cpu().numpy()); return out_
env._reward_and_termination = wrapped
ff = np.full(N, -1)
for t in range(T):
    with torch.inference_mode():
        act = pol(env.get_observations()); zs.append(SK.zc.cpu().numpy().copy())
        _, _, done, ex = env.step(act)
    f = (ex['reasons'] > 0).any(1).cpu().numpy(); ff = np.where((ff < 0) & f, t+1, ff)
    qs.append(env.qpos.cpu().numpy().copy()); fr.append(R['f'][-1])
    with torch.inference_mode(): SK.after_step()
info = {'config': str(a.config), 'ckpt': str(a.ckpt), 'starts': js, 'seconds': a.seconds, 'switch': a.switch}
np.savez_compressed(a.out, qpos=np.array(qs), demo_frame=np.array(fr), z=np.array(zs), first_fail=ff, r_cons=np.array(R['rc']), r_obj=np.array(R['ro']), r_grip=np.array(R['rg']), start=np.array(js), take=B['take'][js], label=B['label'][js],
                    seq=B['seq'][js], frame0=B['frame'][js], task=str(rel(C['task'])), info=json.dumps(info))
print('wrote', a.out, 'steps', T, 'first fail', ff.tolist(), flush=True)
