"""(11-18 g) Finger-only regrasp (user: "after the pipette is lifted up and is vertical, use pure finger motion to make it to the final pose,
fixing the entire wrist and arm"; variant chosen: the arm goes to its FINAL pose first, then stays fixed). From a pickup task (v16):
  old [0, a]          unchanged (approach, grasp, lift, upright to ~vertical)
  new [a, a+Ta]       both arms min-jerk from the command / joints at old a to those at old final_s (arm speed <= cap: Ta from the largest joint
                      change); fingers and the pipette-in-hand pose follow old [a, b0] (a hold in v16: fingers unchanged, in-hand < 0.3 deg)
  new [a+Ta, ...]     arms FIXED at the final pose; fingers / in-hand pose / gates follow old [b0, end], with old [s0, s1] (the in-hand
                      reorientation, done by the arm swing in v16) stretched by k so the fingers do it slower
The pipette's world pose after a = the new wrist pose x the old in-hand pose (wrist frame) at the mapped old time. Output is NON-verbatim on the
arm (ctrl_sim arm = the new 100 Hz command, fingers = the old sim-rate rows warped): run rl/bake_arm_comp.py on it, then rl/audit_starts.py.
task.json gets 'fixed_arm_regrasp' with the time warp (old -> new) for mapping config times.
   fixed_arm_regrasp.py SRC DST --a 10.25 --b0 11.5 --stretch 13.25 15.25 2.0 --final-s 16.5 --cap 0.35"""
import argparse, json, shutil, sys
from pathlib import Path
import numpy as np, mujoco
from scipy.spatial.transform import Rotation as Rot
HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE.parent/'rl')]
import build_kin_task as BK

p = argparse.ArgumentParser(); p.add_argument('src', type=Path); p.add_argument('dst', type=Path)
p.add_argument('--a', type=float, default=10.25); p.add_argument('--b0', type=float, default=11.5); p.add_argument('--stretch', type=float, nargs=3, default=[13.25, 15.25, 2.])
p.add_argument('--final-s', type=float, default=16.5); p.add_argument('--cap', type=float, default=.35); p.add_argument('--min-move-s', type=float, default=2.)
A = p.parse_args()
r = dict(np.load(A.src/'reference.npz')); tj = json.loads((A.src/'task.json').read_text()); nf = len(r['timestamps']); FPS = 100; dt = 1/FPS
m = mujoco.MjModel.from_xml_path(str(A.src/'scene.xml')); d = mujoco.MjData(m); sdt = float(r['sim_dt']); per = len(r['ctrl_sim'])//(nf-1)
an = [str(x) for x in r['actuator_names']]; arm = [i for i, n in enumerate(an) if n.startswith(('R_arm', 'L_arm'))]
aq = [int(m.jnt_qposadr[m.actuator_trnid[i, 0]]) for i in arm]
t_old = np.arange(nf)*dt; T_end = t_old[-1]; a, b0 = A.a, A.b0; s0, s1, k = A.stretch; kf = int(round(A.final_s*FPS)); ka = int(round(a*FPS))
Ca, Cf = r['controls'][ka, arm].astype(float), r['controls'][kf, arm].astype(float)
Ta = max(A.min_move_s, 1.875*float(np.abs(Cf-Ca).max())/A.cap); Ta = float(np.ceil(Ta*10)/10)   # min-jerk peak speed = 1.875 x mean
kn = np.array([0., a, a+Ta, a+Ta+(s0-b0), a+Ta+(s0-b0)+k*(s1-s0)]); kn = np.r_[kn, kn[-1]+(T_end-s1)]; ko = np.array([0., a, b0, s0, s1, T_end])
nn = int(np.floor(kn[-1]*FPS+1e-6))+1; tn = np.arange(nn)*dt; tk = np.interp(tn, kn, ko)
warp = lambda t: float(np.interp(t, ko, kn)); idx = np.clip(np.round(tk*FPS).astype(int), 0, nf-1)
out = {}
for key, x in r.items():   # time warp of every per-frame array (floats interpolated, the rest nearest)
    if not isinstance(x, np.ndarray) or x.ndim == 0 or x.shape[0] != nf: out[key] = x; continue
    out[key] = (np.stack([np.interp(tk, t_old, c) for c in x.reshape(nf, -1).T], 1).reshape((nn,)+x.shape[1:]).astype(x.dtype) if x.dtype.kind in 'fc' else x[idx])
out['timestamps'] = tn
sm = lambda x: x*x*x*(10-15*x+6*x*x); s_ = sm(np.clip((tn-a)/Ta, 0, 1))[:, None]; after = tn >= a
C = out["controls"].astype(float); C[np.ix_(after, arm)] = (Ca+(Cf-Ca)*s_[after]); out['controls'] = C.astype(r['controls'].dtype)
Qw = out['qpos_ref'].astype(float)   # warped old (old arm, old object): the in-hand pose source
for j in range(m.njnt):
    if m.jnt_type[j] in (mujoco.mjtJoint.mjJNT_FREE, mujoco.mjtJoint.mjJNT_BALL):
        o = int(m.jnt_qposadr[j])+(3 if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE else 0); Qw[:, o:o+4] /= np.linalg.norm(Qw[:, o:o+4], axis=1, keepdims=True)
Qn = Qw.copy(); qa, qf = r['qpos_ref'][ka, aq].astype(float), r['qpos_ref'][kf, aq].astype(float)
Qn[np.ix_(after, aq)] = qa+(qf-qa)*s_[after]
wb, ob = m.body('right_wrist').id, m.body('right_object').id; oa = int(m.jnt_qposadr[m.joint('right_object_joint').id])
def pose(q, b):
    d.qpos[:] = q; mujoco.mj_kinematics(m, d); T = np.eye(4); T[:3, :3] = d.xmat[b].reshape(3, 3); T[:3, 3] = d.xpos[b]; return T
Wn, Pn = np.zeros((nn, 4, 4)), np.zeros((nn, 4, 4))
pcp = [int(m.jnt_qposadr[m.joint(n_).id]) for n_ in ('pc_x', 'pc_y', 'pc_z')]; pcr = [int(m.jnt_qposadr[m.joint(n_).id]) for n_ in ('pc_rx', 'pc_ry', 'pc_rz')]
for i in range(nn):
    if after[i]:
        Wo, Oo, Wi = pose(Qw[i], wb), pose(Qw[i], ob), pose(Qn[i], wb); On = Wi@np.linalg.inv(Wo)@Oo
        Qn[i, oa:oa+3] = On[:3, 3]; qx = Rot.from_matrix(On[:3, :3]).as_quat()[[3, 0, 1, 2]]
        if i and qx@Qn[i-1, oa+3:oa+7] < 0: qx = -qx
        Qn[i, oa+3:oa+7] = qx
        # the plunger carrier (6 joints from the world: pipette position + intrinsic XYZ Euler, as tracker/pickup_regrasp.py) follows the pipette
        Qn[i, pcp] = On[:3, 3]; e_ = Rot.from_matrix(On[:3, :3]).as_euler('XYZ'); pv_ = Qn[i-1, pcr]
        Qn[i, pcr] = pv_+(e_-pv_+np.pi) % (2*np.pi)-np.pi
    Wn[i], Pn[i] = pose(Qn[i], wb), pose(Qn[i], ob)
out['qpos_ref'] = Qn.astype(r['qpos_ref'].dtype); out['qvel_ref'] = BK.qvel_from_qpos(m, Qn, dt)
ts = np.arange((nn-1)*per)*sdt; out['sim_times'] = ts; tks = np.interp(ts, kn, ko); ts_old = np.arange(len(r['ctrl_sim']))*sdt
cs = np.stack([np.interp(tks, ts_old, r['ctrl_sim'][:, i]) for i in range(len(an))], 1)   # fingers etc.: the old sim-rate command, warped
for i in arm: cs[:, i] = np.interp(ts, tn, out['controls'][:, i])                          # arms: the new 100 Hz command (bake_arm_comp next)
out['ctrl_sim'] = cs.astype(r['ctrl_sim'].dtype); out['ctrl_sim_verbatim'] = np.array(False); out.pop('arm_lag_comp', None)
if A.dst.exists(): shutil.rmtree(A.dst)
shutil.copytree(A.src, A.dst, ignore=shutil.ignore_patterns('valid_starts*', 'audit*', 'regrasp_report.json'))
np.savez_compressed(A.dst/'reference.npz', **out)
wt = dict(np.load(A.src/'wrist_targets.npz')); wt.update(t=tn, right=Wn, pipette=Pn, demo_time=np.interp(tk, t_old, wt['demo_time']) if 'demo_time' in wt else tn)
np.savez_compressed(A.dst/'wrist_targets.npz', **wt)
if (A.src/'contact_ref.npz').exists():
    z = dict(np.load(A.src/'contact_ref.npz', allow_pickle=True))
    for key, x in list(z.items()):
        if isinstance(x, np.ndarray) and x.ndim and x.shape[0] == nf: z[key] = x[idx]
    np.savez_compressed(A.dst/'contact_ref.npz', **z)
pk = tj.get('pickup', {})
for key in ('touch_s', 'lift_s', 'hold_from_s'):
    if key in pk: pk[key] = round(warp(pk[key]), 3)
if isinstance(tj.get('phases'), dict): tj['phases'] = {key: (round(warp(x), 3) if isinstance(x, (int, float)) else x) for key, x in tj['phases'].items()}
if 'final_grip' in tj: tj['final_grip']['blend_s'] = [round(warp(x), 3) for x in tj['final_grip']['blend_s']]
if 'physical_reference' in tj and 'regrasp_frames' in tj['physical_reference']: tj['physical_reference']['regrasp_frames'] = [int(round(warp(x*dt)*FPS)) for x in tj['physical_reference']['regrasp_frames']]
tj.pop('arm_lag_comp', None); tj['frames_100hz'] = nn; tj['ctrl_rows'] = len(ts); tj['window_ref_s'] = [0., round(tn[-1], 2)]
g = np.arange(0, T_end+1e-9, .05)
tilt = lambda T: float(np.degrees(np.arccos(min(1., abs(T[2, 2])))))
tj['fixed_arm_regrasp'] = {'from': str(A.src), 'a_s': a, 'b0_s': b0, 'stretch_old_s': [s0, s1], 'stretch': k, 'final_old_s': A.final_s, 'cap_rad_s': A.cap,
    'arm_move_new_s': [a, round(a+Ta, 2)], 'arm_fixed_from_new_s': round(a+Ta, 2), 'old_s': round(T_end, 2), 'new_s': round(tn[-1], 2),
    'knots_new_s': kn.round(3).tolist(), 'knots_old_s': ko.round(3).tolist(), 'warp_old_s': g.round(2).tolist(), 'warp_new_s': [round(warp(x), 3) for x in g],
    'pipette_tilt_deg_at_new_s': {str(round(t, 2)): round(tilt(Pn[int(round(t*FPS))]), 1) for t in (a, a+Ta, warp(s0), warp(s1), warp(15.93), tn[-1])},
    'note': '(11-18 g) non-verbatim arm command: rl/bake_arm_comp.py next, then rl/audit_starts.py; map config times with warp_old_s -> warp_new_s'}
tj['mode'] = tj.get('mode', '')+'; (11-18 g) finger-only regrasp: arms fixed at the final pose from %.2f s (tracker/fixed_arm_regrasp.py)' % (a+Ta)
(A.dst/'task.json').write_text(json.dumps(tj, indent=1, default=float)+'\n')
print(f'{A.dst}: {T_end:.2f} s -> {tn[-1]:.2f} s ({nf} -> {nn} frames); arm move {a:.2f} -> {a+Ta:.2f} s (largest joint change {np.abs(Cf-Ca).max():.3f} rad), '
      f'fixed from {a+Ta:.2f} s; in-hand reorientation old {s0}-{s1} -> new {warp(s0):.2f}-{warp(s1):.2f} s; pipette tilt: {tj["fixed_arm_regrasp"]["pipette_tilt_deg_at_new_s"]}')
