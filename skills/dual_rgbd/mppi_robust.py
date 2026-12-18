#!/usr/bin/env python
"""(12-12) How nominal is an MPPI reference (mppi_ref.py)? Replay its stored commands open loop with the physics changed a little and
report whether the object is still held and how far it ends from the kinematic reference. The result of mppi_ref.py is one command
sequence found for the nominal scene; this shows what happens next to it (no feedback - a policy would correct).
   mppi_robust.py TASK OUT_PREFIX [--kin KINEMATIC_PREFIX]"""
import argparse, json
from pathlib import Path
import numpy as np, mujoco

ROOT = Path(__file__).resolve().parents[2]
p = argparse.ArgumentParser(); p.add_argument('task', type=Path); p.add_argument('prefix'); p.add_argument('--kin', default=''); a = p.parse_args()
task = a.task if a.task.is_absolute() else ROOT/a.task; pre = a.prefix if Path(a.prefix).is_absolute() else str(ROOT/a.prefix)
R = np.load(pre+'_ref.npz', allow_pickle=True); St = np.load(pre+'_start.npz'); meta = json.loads(str(R['meta'])); kin = a.kin or meta['kinematic']; kin = kin if Path(kin).is_absolute() else str(ROOT/kin)
K = np.load(kin+'_ref.npz', allow_pickle=True); T = len(R['cmd']); Lref = np.tile(np.eye(4), (T, 1, 1)); Lref[:, :3, :3] = K['LR']; Lref[:, :3, 3] = K['Lp']
OBJ = json.loads((task/'object.json').read_text()) if (task/'object.json').exists() else None
CZ = .5*float(np.asarray(OBJ['profile'])[:, 0].max()) if OBJ and OBJ.get('kind') == 'revolve' else .06


def run(name, edit, noise=0., seed=0):
    m = mujoco.MjModel.from_xml_path(str(task/'scene.xml')); d = mujoco.MjData(m); wb, ob = m.body('right_wrist').id, m.body('right_object').id
    names = [m.actuator(i).name for i in range(m.nu)]; act = [names.index(str(n)) for n in R['act_names']]; fin = [i for i in act if names[i].startswith('r_')]
    og = {g for g in range(m.ngeom) if m.geom_bodyid[g] == ob}; prs = [i for i in range(m.npair) if m.pair_geom1[i] in og or m.pair_geom2[i] in og]
    edit(m, dict(ob=ob, pairs=prs, fin=fin)); rng = np.random.default_rng(seed)
    mujoco.mj_resetData(m, d); d.qpos[:] = St['qpos'][0]; d.ctrl[:] = St['cmd'][0]; mujoco.mj_forward(m, d); E = []
    for t in range(T):
        d.ctrl[act] = R['cmd'][t].astype(float)
        if noise: d.ctrl[fin] += rng.normal(scale=noise, size=len(fin))
        for _ in range(8): mujoco.mj_step(m, d)
        W = np.eye(4); W[:3, :3] = d.xmat[wb].reshape(3, 3); W[:3, 3] = d.xpos[wb]; O = np.eye(4); O[:3, :3] = d.xmat[ob].reshape(3, 3); O[:3, 3] = d.xpos[ob]; L = np.linalg.inv(W)@O
        E.append((np.linalg.norm(L[:3, 3]+CZ*L[:3, 2]-Lref[t][:3, 3]-CZ*Lref[t][:3, 2])*1e3, np.degrees(np.arccos(np.clip(L[:3, 2]@Lref[t][:3, 2], -1, 1)))))
    E = np.array(E); drop = np.flatnonzero(E[:, 0] > 60.)
    print('%-34s %-16s centre p50 %5.1f p95 %5.1f end %5.1f mm | axis p50 %5.1f p95 %5.1f end %5.1f deg' % (
        name, 'DROP at %.2f s' % (drop[0]*.02) if len(drop) else 'held', np.median(E[:, 0]), np.percentile(E[:, 0], 95), E[-1, 0], np.median(E[:, 1]), np.percentile(E[:, 1], 95), E[-1, 1]), flush=True)
    return dict(name=name, held=not len(drop), centre_end_mm=round(float(E[-1, 0]), 2), axis_end_deg=round(float(E[-1, 1]), 2), centre_p95_mm=round(float(np.percentile(E[:, 0], 95)), 2))


def fric(s):
    def f(m, I): m.pair_friction[I['pairs'], :2] *= s
    return f
def mass(s):
    def f(m, I): m.body_mass[I['ob']] *= s; m.body_inertia[I['ob']] *= s
    return f
def kp(s):
    def f(m, I): m.actuator_gainprm[I['fin'], 0] *= s; m.actuator_biasprm[I['fin'], 1] *= s
    return f
print(Path(pre).name, '- open-loop replay of the stored commands, physics changed:')
out = [run('nominal', lambda m, I: None), run('hand-object friction x 0.8', fric(.8)), run('hand-object friction x 1.2', fric(1.2)), run('object mass x 1.5', mass(1.5)), run('object mass x 0.7', mass(.7)),
       run('finger kp x 0.9', kp(.9)), run('finger kp x 1.1', kp(1.1))]
out += [run('finger command noise 0.01 rad #%d' % i, lambda m, I: None, noise=.01, seed=i) for i in range(3)]
json.dump(out, open(pre+'_robust.json', 'w'), indent=1); print('held in %d of %d changed runs' % (sum(o['held'] for o in out[1:]), len(out)-1))
