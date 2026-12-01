"""(11-27, user: "let's also do one without time information, for this can we start with the moment when the finger's already grab the pipette
while it's on the table") Start state for the time-free mode of tracker_env (timefree.start_state).

The take-4 reference has no such moment: the index finger hooks the pipette and lifts one end at 3.1-3.3 s (1-2 links touching), and the thumb
only joins at 4.0 s with the pipette 13 mm up. So the grasp on the table is SYNTHESISED in the training physics (MuJoCo Warp, tracker_env with
the clock frozen at the start frame k0, VOC 0): the arm holds the reference command of k0, the right-finger commands ramp (ramp_s) from k0's to
the reference command of the grip frame kg, then hold (hold_s); the pipette lies free on the table. Per (k0, kg) pair the end state of world 0
is scored: hand-pipette contact links (thumb included?), pipette lift / slide / tilt change, max penetration (CPU mj_forward on the end
qpos). --out saves the chosen pair: qpos (nq), cmd (nu, the base command = k0's arm + kg's fingers), k0, kg, metrics.

  cd tracker; ../.venv-rl-head/bin/python -I make_timefree_start.py CONFIG.json --pairs 330:440 300:440 ... [--out START.npz --pick K0:KG]"""
import argparse, json, sys
from pathlib import Path
import numpy as np, torch, mujoco
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent/'rl'))
import tracker_env as TE

p = argparse.ArgumentParser(); p.add_argument('config', type=Path); p.add_argument('--pairs', nargs='+', required=True, help='K0:KG frame pairs (100 Hz)')
p.add_argument('--ramp-s', type=float, default=.6); p.add_argument('--hold-s', type=float, default=.8); p.add_argument('--n', type=int, default=4)
p.add_argument('--out', type=Path); p.add_argument('--pick', help='K0:KG pair to save (default: the best score)')
a = p.parse_args()
C = json.loads(a.config.read_text()); rel = lambda x: (Path(x) if Path(x).is_absolute() else (a.config.parent/x)).resolve()
task = rel(C['task']); m = mujoco.MjModel.from_xml_path(str(task/'scene.xml')); d = mujoco.MjData(m)
r = np.load(task/'reference.npz'); z_rest = float(np.asarray(r['pipette_rest'])[2, 3])
hand = {g for g in range(m.ngeom) if (m.geom(g).name or '').startswith('collision_hand_right')}
pip = {m.body(n).id for n in ('right_object', 'plunger_carrier', 'pipette_plunger')}; ob = m.body('right_object').id


def score(q):
    d.qpos[:] = q; mujoco.mj_forward(m, d); links = set(); pen = 0.
    for i in range(d.ncon):
        c = d.contact[i]; g1, g2 = int(c.geom1), int(c.geom2)
        if (g1 in hand and m.geom_bodyid[g2] in pip) or (g2 in hand and m.geom_bodyid[g1] in pip):
            links.add(m.body(m.geom_bodyid[g1 if g1 in hand else g2]).name.replace('right_', '')); pen = min(pen, float(c.dist))
    return sorted(links), pen*1e3, d.xpos[ob].copy(), d.xmat[ob].reshape(3, 3).copy()


kw = dict(dr=None, extras=C.get('extras', {}), reward_scale=C.get('reward_scale', .01))
for k in ('arm_scale', 'finger_scale', 'group_scale', 'thumb_press_scale', 'plunger_weight'):
    if C.get(k) is not None: kw[k] = C[k]
res = {}; keep = {}
for pr in a.pairs:
    k0, kg = map(int, pr.split(':'))
    env = TE.BimanualGpuEnv(task, a.n, seed=123, nconmax=200, njmax=1600, naconmax_per_world=400, terminate=False, auto_reset=False, starts=[k0],
                            timefree={'horizon_s': a.ramp_s+a.hold_s+1.}, voc_scale=0., **kw)
    dev = env.device; fi = torch.as_tensor([i for i, n_ in enumerate(env.action_names) if n_.startswith('r_')], device=dev)
    b0 = env.tf_cmd0.clone(); cg = env.ctrl_sim_t[min(kg*env.per_frame, len(env.ctrl_sim_t)-1)]
    O0 = env._poses('right')[1][0].clone(); nst = int(round((a.ramp_s+a.hold_s)/TE.CONTROL_DT))
    for i in range(nst):
        al = min(1., (i+1)*TE.CONTROL_DT/a.ramp_s); env.tf_base[:, fi] = (1-al)*b0[fi]+al*cg[fi]
        with torch.inference_mode(): env.step(torch.zeros(a.n, env.nu, device=dev))
    q = env.qpos[0].cpu().numpy().astype(np.float64); links, pen, po, Ro = score(q); O1 = env._poses('right')[1][0]
    lift = (po[2]-z_rest)*1e3; slide = float((O1[:2, 3]-O0[:2, 3]).norm())*1e3; dtilt = float(torch.rad2deg(torch.arccos((O1[:3, 2]*O0[:3, 2]).sum().clamp(-1, 1))))
    thumb = any(l_.startswith('thumb') for l_ in links); nfing = len({l_.split('_')[0] for l_ in links})
    sc = 10*thumb+3*nfing+len(links)-max(0., lift-5.)-max(0., slide-10.)/2-max(0., -pen-5.)
    res[pr] = {'links': links, 'fingers': nfing, 'thumb': thumb, 'lift_mm': round(lift, 1), 'slide_mm': round(slide, 1), 'axis_change_deg': round(dtilt, 1),
               'max_pen_mm': round(pen, 1), 'score': round(sc, 1), 'worlds_lift_mm': [round(float(x), 1) for x in ((env._poses('right')[1][:, 2, 3]-z_rest)*1e3).tolist()]}
    keep[pr] = (q, env.tf_base[0].cpu().numpy().astype(np.float64), k0, kg)
    print(pr, json.dumps(res[pr]), flush=True)
    del env; torch.cuda.empty_cache()
best = a.pick or max(res, key=lambda k_: res[k_]['score']); print('best', best, res[best])
if a.out:
    q, cmd, k0, kg = keep[best]; a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, qpos=q, cmd=cmd, k0=k0, kg=kg, ramp_s=a.ramp_s, hold_s=a.hold_s, metrics=json.dumps(res[best]), task=str(task))
    a.out.with_suffix('.json').write_text(json.dumps({'pick': best, 'all': res}, indent=1)+'\n'); print('wrote', a.out)
