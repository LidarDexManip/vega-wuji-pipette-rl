"""(11-18 j) Plan B (user: "do B"; keep the v16 approach; no hook; "the reference motion doesn't need physics for now"): KINEMATIC reference
  A  [0, a]             the v16 reference unchanged (ready pose, approach, hover, align-then-descend gate, v16 grasp) up to its lift (a = 6.417 s)
  B  human turn         the v5 reference's human-demo lift-and-turn (v5 = the HF demo's path with a physical pinch grasp; the pipette slides
                        and turns in the hand like the human's until the settled human-like grip at v5 6.71 s), slowed locally so the right-arm
                        command stays <= --cap rad/s; the first --blend-s blend from the v16 state (grasp relation 6.6 deg / 11 mm apart)
  C  arm to final pose  min-jerk (<= cap) from the end of B to the v16 FINAL arm pose (where the user's grip csv holds the pipette vertical);
                        fingers and the in-hand pose stay in the human-like grip (the pipette tilts on the way)
  D  finger regrasp     arms LOCKED; the pipette-in-wrist pose interpolated (smoothstep, SE(3)) from the human-like grip to the user's grip
                        (v16 final), fingers from the human-like grip to the grip csv with a mid-way opening (--open rad) plus a per-finger
                        opening wherever a finger would penetrate the pipette; KINEMATIC (no physics yet)
  E  hold               the v16 final frame (the user's grip), --hold-s
Per-frame task arrays (phase, gates, plunger, contact refs) come from v16 at the matching phase (A identity; B <- v16 lift/turn [a, 10.25];
C <- [10.25, 11.5]; D <- [11.5, 15.93]; E <- [15.93, end]). Arm command = the IK / interpolated joints, NON-verbatim: run rl/bake_arm_comp.py.
   human_turn_regrasp.py --base tasks/task_p01_pickup_v16 --human tasks/task_p01_pickup_v5 --scene tasks/task_p01_pickup_v17nh --out tasks/_v18pre"""
import argparse, json, shutil, sys
from pathlib import Path
import numpy as np, mujoco, torch
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.spatial.transform import Rotation as Rot, Slerp
HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE.parent/'rl'), str(HERE.parent/'common')]
import build_kin_task as BK

p = argparse.ArgumentParser(); p.add_argument('--base', type=Path, required=True); p.add_argument('--human', type=Path, required=True)
p.add_argument('--scene', type=Path, required=True); p.add_argument('--out', type=Path, required=True)
p.add_argument('--a', type=float, default=6.417); p.add_argument('--h0', type=float, default=2.6); p.add_argument('--h1', type=float, default=6.71)
p.add_argument('--cap', type=float, default=.35); p.add_argument('--blend-s', type=float, default=1.); p.add_argument('--regrasp-s', type=float, default=4.)
p.add_argument('--hold-s', type=float, default=2.5); p.add_argument('--open', type=float, default=.35); p.add_argument('--min-move-s', type=float, default=2.)
A = p.parse_args(); FPS = 100; dt = 1/FPS
r6 = dict(np.load(A.base/'reference.npz')); r5 = dict(np.load(A.human/'reference.npz')); tj = json.loads((A.base/'task.json').read_text())
m = mujoco.MjModel.from_xml_path(str(A.scene/'scene.xml')); d = mujoco.MjData(m); n6 = len(r6['timestamps']); t6 = np.arange(n6)*dt
an = [str(x) for x in r6['actuator_names']]; assert an == [str(x) for x in r5['actuator_names']]
iR = [i for i, n in enumerate(an) if n.startswith('R_arm')]; iF = [i for i, n in enumerate(an) if n.startswith('r_')]
qa = lambda i: int(m.jnt_qposadr[m.actuator_trnid[i, 0]]); qR = [qa(i) for i in iR]; qF = [qa(i) for i in iF]
wb, ob = m.body('right_wrist').id, m.body('right_object').id; oa = int(m.jnt_qposadr[m.joint('right_object_joint').id])
pcp = [int(m.jnt_qposadr[m.joint(n).id]) for n in ('pc_x', 'pc_y', 'pc_z')]; pcr = [int(m.jnt_qposadr[m.joint(n).id]) for n in ('pc_rx', 'pc_ry', 'pc_rz')]
def pose(q, b):
    d.qpos[:] = q; mujoco.mj_kinematics(m, d); T = np.eye(4); T[:3, :3] = d.xmat[b].reshape(3, 3); T[:3, 3] = d.xpos[b]; return T
inv = np.linalg.inv
def se3_pow(D, s):   # fraction s of the rigid motion D
    X = np.eye(4); X[:3, :3] = Rot.from_rotvec(Rot.from_matrix(D[:3, :3]).as_rotvec()*s).as_matrix(); X[:3, 3] = D[:3, 3]*s; return X
sm = lambda x: x*x*x*(10-15*x+6*x*x)
ka, kend6 = int(round(A.a*FPS)), n6-1; Q6, Q5 = r6['qpos_ref'].astype(float), r5['qpos_ref'].astype(float); C6, C5 = r6['controls'].astype(float), r5['controls'].astype(float)
# ---- B: the human turn, slowed where the v5 right-arm command is faster than cap
k50, k51 = int(round(A.h0*FPS)), int(round(A.h1*FPS)); tau = np.arange(k50, k51+1)*dt
v = np.abs(np.gradient(gaussian_filter1d(C5[:, iR], 2, axis=0), dt, axis=0)).max(1)[k50:k51+1]
f = np.maximum(1., v/A.cap); f = np.maximum(1., gaussian_filter1d(maximum_filter1d(f, 51), 4))
tb = np.r_[0., np.cumsum(.5*(f[1:]+f[:-1])*dt)]; Tb = float(tb[-1])          # new time since a for each v5 frame
# ---- IK
from vega_extras import _IK
ik = _IK(m, 'cpu'); tt = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32)
qa6 = Q6[ka, qR]; Tfk = ik.fk('R', tt(qa6)[None])[0].numpy(); W6a = pose(Q6[ka], wb)
print(f'IK frame check at a: |FK - mujoco wrist| {np.linalg.norm(Tfk[:3, 3]-W6a[:3, 3])*1e3:.2f} mm')
O6a = pose(Q6[ka], ob); rel6a = inv(W6a)@O6a; W5_0, O5_0 = pose(Q5[k50], wb), pose(Q5[k50], ob); rel5_0 = inv(W5_0)@O5_0
Cb = O6a@inv(O5_0); Db = inv(rel5_0)@rel6a
nB = int(np.floor(Tb*FPS)); tauB = np.interp(np.arange(nB+1)*dt, tb, tau)    # v5 time of each new B frame
def q5_at(x):   # v5 qpos at v5 time x (linear; free-joint quats renormalised later via poses)
    return np.stack([np.interp(x, np.arange(len(Q5))*dt, Q5[:, j]) for j in range(Q5.shape[1])], -1)
QB5 = q5_at(tauB); CB5 = np.stack([np.interp(tauB, np.arange(len(C5))*dt, C5[:, i]) for i in range(C5.shape[1])], -1)
WB, OB, qfB = [], [], []
for i in range(nB+1):
    s = sm(min(1., i*dt/A.blend_s)); q5 = QB5[i]; q5[oa+3:oa+7] /= np.linalg.norm(q5[oa+3:oa+7])
    W5, O5 = pose(q5, wb), pose(q5, ob); rel5 = inv(W5)@O5
    O = se3_pow(Cb, 1-s)@O5 if s < 1 else O5; O = Cb@O5 if s == 0 else O
    rel = rel5@se3_pow(Db, 1-s); WB.append(O@inv(rel)); OB.append(O); qfB.append((1-s)*Q6[ka, qF]+s*q5[qF])
WB, OB, qfB = np.array(WB), np.array(OB), np.array(qfB)
qRB = np.zeros((nB+1, 7)); q = tt(qa6)[None]; qnom = q.clone(); errs = []
for i in range(nB+1):
    q = ik.solve('R', tt(WB[i])[None], q, qnom, iters=30, margin=.01)[0]; qRB[i] = q[0].numpy()
    Tq = ik.fk('R', q)[0].numpy(); errs.append((np.linalg.norm(Tq[:3, 3]-WB[i][:3, 3])*1e3, np.degrees(Rot.from_matrix(Tq[:3, :3].T@WB[i][:3, :3]).magnitude())))
errs = np.array(errs); print(f'B (human turn): {Tb:.2f} s (v5 {A.h0}-{A.h1} s slowed x{Tb/(A.h1-A.h0):.2f}); IK error max {errs[:, 0].max():.1f} mm / {errs[:, 1].max():.1f} deg, p95 {np.percentile(errs[:, 0], 95):.1f} mm')
# ---- C: arm to the final pose
qRf = Q6[kend6, qR]; dq = qRf-qRB[-1]; Tc = max(A.min_move_s, float(np.ceil(1.875*np.abs(dq).max()/A.cap*10)/10)); nC = int(round(Tc*FPS))
rel5f = inv(WB[-1])@OB[-1]; qf5f = qfB[-1]
# ---- D: finger regrasp, arm locked
nD = int(round(A.regrasp_s*FPS)); Wf = pose(Q6[kend6], wb); Of6 = pose(Q6[kend6], ob); rel6f = inv(Wf)@Of6; qf6f = Q6[kend6, qF]
nE = int(round(A.hold_s*FPS))
# ---- timeline and the v16 phase map (for gates, phase, plunger, contact refs, left side ...)
kn = np.array([0., A.a, A.a+Tb, A.a+Tb+Tc, A.a+Tb+Tc+A.regrasp_s, A.a+Tb+Tc+A.regrasp_s+A.hold_s]); ko = np.array([0., A.a, 10.25, 11.5, 15.93, t6[-1]])
nn = int(round(kn[-1]*FPS))+1; tn = np.arange(nn)*dt; tk = np.clip(np.interp(tn, kn, ko), 0, t6[-1]); idx = np.clip(np.round(tk*FPS).astype(int), 0, n6-1)
out = {}
for key, x in r6.items():
    if not isinstance(x, np.ndarray) or x.ndim == 0 or x.shape[0] != n6: out[key] = x; continue
    out[key] = (np.stack([np.interp(tk, t6, c) for c in x.reshape(n6, -1).T], 1).reshape((nn,)+x.shape[1:]).astype(x.dtype) if x.dtype.kind in 'fc' else x[idx])
out['timestamps'] = tn
Q = Q6[idx].copy(); Cc = C6[idx].copy(); Q[:ka+1] = Q6[:ka+1]; Cc[:ka+1] = C6[:ka+1]
sqz5 = lambda i: CB5[i][iF]-QB5[i][qF]; sqz6a = C6[ka, iF]-Q6[ka, qF]; sqz6f = C6[kend6, iF]-Q6[kend6, qF]
Wn, On = np.zeros((nn, 4, 4)), np.zeros((nn, 4, 4)); qFd = None
fingers = {nm: [j for j, i in enumerate(iF) if an[i].startswith('r_'+nm)] for nm in ('thumb', 'index', 'middle', 'ring', 'pinky')}
flex = [j for j, i in enumerate(iF) if not an[i].endswith('_abd')]
pip_bodies = {ob}|{b for b in range(m.nbody) if m.body(b).name in ('pipette_plunger', 'plunger_carrier')}
pg = [g for g in range(m.ngeom) if m.geom_bodyid[g] in pip_bodies and m.geom_contype[g]+m.geom_conaffinity[g] > 0]
fg = {nm: [g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name.startswith('right_'+nm) and m.geom_contype[g]+m.geom_conaffinity[g] > 0] for nm in fingers}
def min_d(g1, g2):
    best = 1.
    for a_ in g1:
        for b_ in g2:
            dd = mujoco.mj_geomDistance(m, d, a_, b_, .02, None)
            if dd < best: best = dd
    return best
lo = np.array([m.jnt_range[m.actuator_trnid[i, 0]][0] for i in iF]); hi = np.array([m.jnt_range[m.actuator_trnid[i, 0]][1] for i in iF])
openq = np.clip(np.zeros(len(iF)), lo, hi)   # straight fingers = open
def set_obj(q, O, prev):
    q[oa:oa+3] = O[:3, 3]; x = Rot.from_matrix(O[:3, :3]).as_quat()[[3, 0, 1, 2]]
    if prev is not None and x@prev[oa+3:oa+7] < 0: x = -x
    q[oa+3:oa+7] = x; q[pcp] = O[:3, 3]; e_ = Rot.from_matrix(O[:3, :3]).as_euler('XYZ')
    if prev is not None: pv = prev[pcr]; e_ = pv+(e_-pv+np.pi) % (2*np.pi)-np.pi
    q[pcr] = e_
kB0, kC0, kD0, kE0 = ka, ka+nB, ka+nB+nC, ka+nB+nC+nD
opened = np.zeros(nD+1)
for k in range(ka, nn):
    q = Q[k]; prev = Q[k-1] if k > 0 else None
    if k <= kC0:   # B
        i = k-ka; q[qR] = qRB[i]; q[qF] = qfB[i]; O = pose(q, wb)@inv(WB[i])@OB[i]; s = sm(min(1., i*dt/A.blend_s))   # pipette from the IK wrist (<= 5 mm off WB)
        Cc[k, iR] = qRB[i]; Cc[k, iF] = qfB[i]+(1-s)*sqz6a+s*sqz5(i)
    elif k <= kD0:   # C
        s = sm((k-kC0)/nC); q[qR] = qRB[-1]+dq*s; q[qF] = qf5f; Cc[k, iR] = q[qR]; Cc[k, iF] = qf5f+sqz5(nB)
        d.qpos[:] = q; mujoco.mj_kinematics(m, d); O = pose(q, wb)@rel5f
    elif k <= kE0:   # D
        s = sm((k-kD0)/nD); q[qR] = qRf; rel = rel5f@se3_pow(inv(rel5f)@rel6f, s); O = Wf@rel
        qf = qf5f+(qf6f-qf5f)*s; qf[flex] = qf[flex]+(openq[flex]-qf[flex])*A.open*np.sin(np.pi*s)/max(A.open, 1e-6)*min(1., A.open)
        q[qF] = qf; Cc[k, iR] = qRf; Cc[k, iF] = qf+(1-s)*sqz5(nB)+s*sqz6f
    else:   # E
        q[:] = Q6[kend6]; q[qR] = qRf; O = Of6; Cc[k] = C6[kend6]
    set_obj(q, O, prev); Q[k] = q
# per-finger opening where a finger penetrates the pipette (D), then smoothed
for k in range(kD0, kE0+1):
    q = Q[k].copy(); d.qpos[:] = q; mujoco.mj_forward(m, d); extra = 0.
    for nm, js in fingers.items():
        jf = [j for j in js if j in flex]; a_ = 0.
        while min_d(fg[nm], pg) < -.001 and a_ < 1.:
            a_ += .1; q[[qF[j] for j in jf]] = Q[k, [qF[j] for j in jf]]+(openq[jf]-Q[k, [qF[j] for j in jf]])*a_; d.qpos[:] = q; mujoco.mj_forward(m, d)
        extra = max(extra, a_)
    opened[k-kD0] = extra; Q[k] = q
Q[kD0:kE0+1][:, qF] = gaussian_filter1d(Q[kD0:kE0+1][:, qF], 6, axis=0, mode='nearest')
print(f'C (arm to the final pose): {Tc:.1f} s | D (finger regrasp): {A.regrasp_s:.1f} s, extra opening needed on {int((opened > 0).sum())} of {nD+1} frames (max {opened.max():.1f} of the way open)')
for k in range(nn): Wn[k], On[k] = pose(Q[k], wb), pose(Q[k], ob)
# penetration report (pipette vs the right hand incl. palm) in D after smoothing
pen = []
hand_g = [g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name.startswith(('right_', 'r_')) and m.geom_bodyid[g] not in pip_bodies and m.geom_contype[g]+m.geom_conaffinity[g] > 0]
for k in range(kD0, kE0+1, 10):
    d.qpos[:] = Q[k]; mujoco.mj_forward(m, d); pen.append(min_d(hand_g, pg))
pen = np.array(pen)*1e3
out['qpos_ref'] = Q.astype(r6['qpos_ref'].dtype); out['qvel_ref'] = BK.qvel_from_qpos(m, Q, dt); out['controls'] = Cc.astype(r6['controls'].dtype)
per = len(r6['ctrl_sim'])//(n6-1); sdt = float(r6['sim_dt']); ts = np.arange((nn-1)*per)*sdt; out['sim_times'] = ts
out['ctrl_sim'] = np.stack([np.interp(ts, tn, Cc[:, i]) for i in range(len(an))], 1).astype(r6['ctrl_sim'].dtype)
out['ctrl_sim'][:ka*per] = r6['ctrl_sim'][:ka*per]   # A keeps v16's own sim-rate command (the arm compensation is re-baked over the whole task next)
out['ctrl_sim_verbatim'] = np.array(False); out.pop('arm_lag_comp', None)
if A.out.exists(): shutil.rmtree(A.out)
shutil.copytree(A.scene, A.out, ignore=shutil.ignore_patterns('valid_starts*', 'audit*', 'regrasp_report.json', 'reference.npz', 'wrist_targets.npz', 'contact_ref*'))
np.savez_compressed(A.out/'reference.npz', **out)
wt = dict(np.load(A.base/'wrist_targets.npz')); wt.update(t=tn, right=Wn, pipette=On, demo_time=np.interp(tk, t6, wt['demo_time']) if 'demo_time' in wt else tn)
np.savez_compressed(A.out/'wrist_targets.npz', **wt)
if (A.base/'contact_ref.npz').exists():
    z = dict(np.load(A.base/'contact_ref.npz', allow_pickle=True))
    for key, x in list(z.items()):
        if isinstance(x, np.ndarray) and x.ndim and x.shape[0] == n6: z[key] = x[idx]
    np.savez_compressed(A.out/'contact_ref.npz', **z)
    if (A.base/'contact_ref.json').exists(): shutil.copy2(A.base/'contact_ref.json', A.out/'contact_ref.json')
warp = lambda x: float(np.interp(x, ko, kn))
tj2 = json.loads((A.scene/'task.json').read_text()); tj2.pop('fixed_arm_regrasp', None)
for key in ('touch_s', 'lift_s', 'hold_from_s'):
    if key in tj.get('pickup', {}): tj2.setdefault('pickup', {})[key] = round(warp(tj['pickup'][key]), 3)
if isinstance(tj.get('phases'), dict): tj2['phases'] = {key: (round(warp(x), 3) if isinstance(x, (int, float)) else x) for key, x in tj['phases'].items()}
if 'final_grip' in tj: tj2['final_grip'] = dict(tj['final_grip'], blend_s=[round(kn[3], 3), round(kn[4], 3)])
tj2['frames_100hz'] = nn; tj2['ctrl_rows'] = len(ts); tj2['window_ref_s'] = [0., round(tn[-1], 2)]
tilt = lambda T: round(float(np.degrees(np.arccos(min(1., abs(T[2, 2]))))), 1)
tj2['human_turn_regrasp'] = {'base': str(A.base), 'human': str(A.human), 'segments_new_s': {'A_v16': [0, A.a], 'B_human_turn': [A.a, round(kn[2], 2)], 'C_arm_to_final': [round(kn[2], 2), round(kn[3], 2)],
    'D_finger_regrasp_arm_locked': [round(kn[3], 2), round(kn[4], 2)], 'E_hold': [round(kn[4], 2), round(kn[5], 2)]}, 'cap_rad_s': A.cap, 'human_window_v5_s': [A.h0, A.h1],
    'knots_new_s': kn.round(3).tolist(), 'knots_v16_s': ko.round(3).tolist(), 'ik_err_mm_max': round(float(errs[:, 0].max()), 2), 'regrasp_open': A.open,
    'pen_hand_pipette_D_mm': {'min': round(float(pen.min()), 1), 'p10': round(float(np.percentile(pen, 10)), 1)},
    'pipette_tilt_deg': {str(round(t, 2)): tilt(On[min(int(round(t*FPS)), nn-1)]) for t in (A.a, kn[2], kn[3], (kn[3]+kn[4])/2, kn[4], kn[5])},
    'note': '(11-18 j) KINEMATIC plan-B reference (no physics yet); arm command non-verbatim: rl/bake_arm_comp.py next'}
tj2['mode'] = 'kinematic plan B: v16 approach + v5 human turn + arm to the final pose + arm-locked finger regrasp to the user grip csv; no hook'
(A.out/'task.json').write_text(json.dumps(tj2, indent=1, default=float)+'\n')
print(f'{A.out}: {tn[-1]:.2f} s ({nn} frames) | segments {tj2["human_turn_regrasp"]["segments_new_s"]} | pipette tilt {tj2["human_turn_regrasp"]["pipette_tilt_deg"]} | hand-pipette min distance in D {pen.min():.1f} mm (p10 {np.percentile(pen, 10):.1f})')
