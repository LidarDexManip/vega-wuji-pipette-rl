"""(12-14, user: "I feel like the wrist motion is a little too big, limit the wrist velocity. The wrist motion is allowed, but shouldn't be
this much amplitude") Limit the WRIST motion of a time-indexed video reference (skills/build_video_ref.py --wrist video: Wd (T, 4, 4) =
W(start)^-1 W(k), the arm joints in cmd / qarm). The in-hand part (fingers qf / cmd, pipette-in-hand Lp / LR, contact) is not touched.

  --vmax M --wmax R   velocity limit (m/s, rad/s): the new wrist path FOLLOWS the recorded one at a capped speed (slew-rate limit, linear and
                      angular separately): slow parts are unchanged, fast parts lag and catch up later; the end pose is the recorded end when
                      the final hold is long enough (the lag at the last frame is printed). 0 = no limit
  --scale S           amplitude: the wrist displacement from the start pose x S (translation x S, rotation vector x S), applied before the
                      velocity limit. 1 = unchanged
The arm joints are re-solved by IK for the new path (damped least squares from the previous frame, pulled toward the recorded joint path in
the null space); the new Wd is the FK of the solved joints.
   wrist_limit_ref.py IN_ref.npz START.npz OUT_ref.npz [--vmax .05] [--wmax .6] [--scale 1]"""
import argparse, json
from pathlib import Path
import numpy as np, mujoco
from scipy.spatial.transform import Rotation as Rot

ROOT = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser(); ap.add_argument('ref'); ap.add_argument('start'); ap.add_argument('out')
ap.add_argument('--vmax', type=float, default=0.); ap.add_argument('--wmax', type=float, default=0.); ap.add_argument('--scale', type=float, default=1.)
A = ap.parse_args(); DT = .02
Z = dict(np.load(A.ref, allow_pickle=True)); meta = json.loads(str(Z['meta'])); assert Z['cmd'].ndim == 2 and 'Wd' in Z, 'a single reference with wrist motion'
m = mujoco.MjModel.from_xml_path(str(ROOT/meta['task']/'scene.xml')); d = mujoco.MjData(m); wb = m.body('right_wrist').id
an = [str(x) for x in Z['act_names']]; ai = [i for i, n in enumerate(an) if not n.startswith('r_')]
jid = [int(m.actuator_trnid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, an[i]), 0]) for i in ai]
qa = [int(m.jnt_qposadr[j]) for j in jid]; da = [int(m.jnt_dofadr[j]) for j in jid]; lo, hi = m.jnt_range[jid].T
q0 = np.asarray(np.load(A.start, allow_pickle=True)['qpos'][0], float); assert len(q0) == m.nq


def fk(q):
    d.qpos[:] = q0; d.qpos[qa] = q; mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d); W = np.eye(4); W[:3, :3] = d.xmat[wb].reshape(3, 3); W[:3, 3] = d.xpos[wb]; return W


def rv(Ra, Rb): return Rot.from_matrix(Ra@np.swapaxes(Rb, -1, -2)).as_rotvec()   # rotation vector of Ra Rb^T


def speeds(p, R): return np.linalg.norm(np.diff(p, axis=0), axis=1)/DT, np.linalg.norm(rv(R[1:], R[:-1]), axis=1)/DT


Q = Z['cmd'][:, ai].astype(float); T = len(Q); W0 = fk(Q[0]); Wd = Z['Wd'].astype(float); p, R = Wd[:, :3, 3].copy(), Wd[:, :3, :3].copy()
if A.scale != 1.: p = A.scale*p; R = Rot.from_rotvec(A.scale*Rot.from_matrix(R).as_rotvec()).as_matrix()
ps, Rs = p.copy(), R.copy()   # the path asked for before the velocity limit
if A.vmax > 0. or A.wmax > 0.:
    for k in range(1, T):
        if A.vmax > 0.: dl = ps[k]-p[k-1]; n = np.linalg.norm(dl); p[k] = p[k-1]+dl*min(1., A.vmax*DT/max(n, 1e-12))
        if A.wmax > 0.: r = rv(Rs[k], R[k-1]); n = np.linalg.norm(r); R[k] = Rot.from_rotvec(r*min(1., A.wmax*DT/max(n, 1e-12))).as_matrix()@R[k-1]

# ---- arm IK along the new path
S = np.zeros_like(Q); q = Q[0].copy(); jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv)); err = np.zeros((T, 2)); I7 = np.eye(len(ai))
for k in range(T):
    Tg = W0.copy(); Tg[:3, :3] = W0[:3, :3]@R[k]; Tg[:3, 3] = W0[:3, 3]+W0[:3, :3]@p[k]
    for it in range(200):
        W = fk(q); e = np.r_[Tg[:3, 3]-W[:3, 3], rv(Tg[:3, :3], W[:3, :3])]
        if np.linalg.norm(e[:3]) < 1e-6 and np.linalg.norm(e[3:]) < 1e-5: break
        mujoco.mj_jacBody(m, d, jp, jr, wb); J = np.r_[jp[:, da], jr[:, da]]; Jp = J.T@np.linalg.inv(J@J.T+1e-8*np.eye(6))
        q = np.clip(q+Jp@e+(I7-Jp@J)@(.2*(Q[k]-q)), lo, hi)
    W = fk(q); err[k] = 1e3*np.linalg.norm(Tg[:3, 3]-W[:3, 3]), np.degrees(np.linalg.norm(rv(Tg[:3, :3], W[:3, :3]))); S[k] = q
Wn = np.array([fk(x) for x in S]); Wdn = np.einsum('ij,kjl->kil', np.linalg.inv(Wn[0]), Wn)

# ---- report + write
v0, o0 = speeds(Wd[:, :3, 3], Wd[:, :3, :3]); v1, o1 = speeds(Wdn[:, :3, 3], Wdn[:, :3, :3]); mf = int(Z['motion_frames'])
lag = 1e3*np.linalg.norm(Wdn[:, :3, 3]-ps, axis=1); lga = np.degrees(np.linalg.norm(rv(Wdn[:, :3, :3], Rs), axis=1))
rep = dict(vmax=A.vmax, wmax=A.wmax, scale=A.scale, source=str(A.ref),
           speed_max=[round(float(v0.max()), 3), round(float(v1.max()), 3)], ang_speed_max=[round(float(o0.max()), 2), round(float(o1.max()), 2)],
           path_mm=[round(1e3*float(v0.sum())*DT), round(1e3*float(v1.sum())*DT)], turning_deg=[round(float(np.degrees(o0.sum()*DT))), round(float(np.degrees(o1.sum()*DT)))],
           excursion_mm=[round(1e3*float(np.linalg.norm(Wd[:, :3, 3], axis=1).max()), 1), round(1e3*float(np.linalg.norm(Wdn[:, :3, 3], axis=1).max()), 1)],
           angle_from_start_deg=[round(float(np.degrees(np.linalg.norm(Rot.from_matrix(Wd[:, :3, :3]).as_rotvec(), axis=1).max())), 1), round(float(np.degrees(np.linalg.norm(Rot.from_matrix(Wdn[:, :3, :3]).as_rotvec(), axis=1).max())), 1)],
           lag_max=[round(float(lag.max()), 1), round(float(lga.max()), 1)], lag_motion_end=[round(float(lag[min(mf, T-1)]), 2), round(float(lga[min(mf, T-1)]), 2)],
           lag_last=[round(float(lag[-1]), 2), round(float(lga[-1]), 2)], ik_err_max=[round(float(err[:, 0].max()), 3), round(float(err[:, 1].max()), 3)])
print('wrist of %s: scale %g, limit %g m/s %g rad/s  (recorded -> new)' % (Path(A.ref).name, A.scale, A.vmax, A.wmax))
print('  speed max %.3f -> %.3f m/s (p90 %.3f -> %.3f) | angular max %.2f -> %.2f rad/s (p90 %.2f -> %.2f)' % (v0.max(), v1.max(), np.percentile(v0, 90), np.percentile(v1, 90), o0.max(), o1.max(), np.percentile(o0, 90), np.percentile(o1, 90)))
print('  path %d -> %d mm | total turning %d -> %d deg | max excursion from the start %.1f -> %.1f mm, %.1f -> %.1f deg' % (*rep['path_mm'], *rep['turning_deg'], *rep['excursion_mm'], *rep['angle_from_start_deg']))
print('  lag behind the asked path: max %.1f mm %.1f deg | at the motion end %.2f mm %.2f deg | at the last frame %.2f mm %.2f deg' % (*rep['lag_max'], *rep['lag_motion_end'], *rep['lag_last']))
print('  arm IK error max %.3f mm %.3f deg | arm joint speed max rad/s %s -> %s | joint-limit margin min rad %s' % (*rep['ik_err_max'], np.round(np.abs(np.diff(Q, axis=0)).max(0)/DT, 2).tolist(), np.round(np.abs(np.diff(S, axis=0)).max(0)/DT, 2).tolist(), np.round(np.minimum(S-lo, hi-S).min(0), 2).tolist()))
assert err[:, 0].max() < .5 and err[:, 1].max() < .2, 'arm IK did not follow the new wrist path'
Z['cmd'] = Z['cmd'].copy(); Z['cmd'][:, ai] = S.astype(np.float32); Z['Wd'] = Wdn.astype(np.float32)
if 'qarm' in Z: Z['qarm'] = S.astype(np.float32)
meta['wrist_limit'] = rep; Z['meta'] = np.array(json.dumps(meta)); np.savez_compressed(A.out, **Z); print('wrote', A.out)
