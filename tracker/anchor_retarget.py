"""(11-23, user: "redo the retarget so the fingers follow the human hand", "anchor human hand pose on sim reference every 0.2 s")
Finger re-retarget of the p01 v1 task from the human hand keypoints of the HF demo (pipette_pickup_01_depth, source_hand), with the robot's
wrist and the pipette kept where v1 has them.
  anchors     every --every-s of DEMO time over the window v1 uses (1.233-4.8 s): the 20 right-finger joints are solved (scipy least squares,
              joint-range bounds, warm start = previous anchor) so that every finger segment of the robot (keypoint sites right_baseline_kp_k:
              thumb 1-2-3-4, index 5-6-7-8, ...) points the same way, in the wrist frame, as the human's (direction only: the robot hand is
              larger), with a penetration penalty on the hand-pipette contact pairs (MuJoCo collision at the v1 pipette pose) and a weak pull
              toward the previous anchor. The human keypoints are taken into the HF robot wrist frame (wrist_pose) and from there into ours.
  between     PCHIP interpolation of the anchor angles in demo time, mapped onto v1's clock (build_pickup_task.ease_clock); qpos_ref and
              controls (= finger commands; equal to qpos_ref in v1) get the new finger angles; ctrl_sim (4 rows per frame) likewise.
Writes DST (copy of SRC without contact_ref / valid_starts) and DST/anchor_retarget.json (per-anchor residuals, curl comparison).
   anchor_retarget.py SRC_TASK DST_TASK --hf HF_VARIANT_DIR [--every-s 0.2 --w-pen 1.0 --pen-mm 1.0 --w-prev 0.1]"""
import argparse, json, shutil
from pathlib import Path
import numpy as np, mujoco
from scipy.optimize import least_squares
from scipy.interpolate import PchipInterpolator

p = argparse.ArgumentParser(); p.add_argument('src', type=Path); p.add_argument('dst', type=Path); p.add_argument('--hf', type=Path, required=True)
p.add_argument('--every-s', type=float, default=.2); p.add_argument('--w-pen', type=float, default=1.); p.add_argument('--pen-mm', type=float, default=1.)
p.add_argument('--w-prev', type=float, default=.1); p.add_argument('--clear-mm', type=float, default=.5); A = p.parse_args()
CH = {'thumb': (1, 2, 3, 4), 'index': (5, 6, 7, 8), 'middle': (9, 10, 11, 12), 'ring': (13, 14, 15, 16), 'pinky': (17, 18, 19, 20)}
SEG = [(c[k], c[k+1]) for c in CH.values() for k in range(3)]

z = np.load(A.hf/'trajectory.npz', allow_pickle=True); th = z['timestamps']; Hw = z['source_hand']; Wh = z['wrist_pose']; jn = [str(x) for x in z['joint_names']]
r = dict(np.load(A.src/'reference.npz')); tj = json.loads((A.src/'task.json').read_text())
m = mujoco.MjModel.from_xml_path(str(A.src/'scene.xml')); d = mujoco.MjData(m); n = len(r['qpos_ref']); qn = [str(x) for x in r['qpos_joint_names']]
fq = np.array([m.jnt_qposadr[m.joint(j).id] for j in jn]); lo, hi = m.jnt_range[[m.joint(j).id for j in jn]].T
kp = np.array([m.site(f'right_baseline_kp_{k}').id for k in range(21)]); wb = m.body('right_wrist').id
hand_g = {g for g in range(m.ngeom) if (m.geom(g).name or '').startswith('collision_hand_right')}
pip_b = {m.body(b).id for b in ('right_object', 'plunger_carrier', 'pipette_plunger')}

# v1 clock: demo time tau(t) (build_pickup_task.ease_clock with the build's clock parameters)
bd = eval(tj['build']) if isinstance(tj['build'], str) else tj['build']; ck = bd['clock']
t0, t1 = ck['demo_span_s']; L, sl, pre = ck['ease_s'], float(bd['args']['slow']), ck['pre_s']
mj_ = lambda u: 10*u**3-15*u**4+6*u**5; u = np.linspace(0, 1, 2001); s_ = mj_(u); I = np.r_[0, np.cumsum((s_[1:]+s_[:-1])/2*np.diff(u))]
lin0, lin1 = t0+L/2/sl, t1-L/2/sl; Tl = (lin1-lin0)*sl; tau = np.empty(n)
for i in range(n):
    t = i/100
    if t < pre: tau[i] = t0
    elif t < pre+L: tau[i] = t0+L/sl*np.interp((t-pre)/L, u, I)
    elif t < pre+L+Tl: tau[i] = lin0+(t-pre-L)/sl
    elif t < pre+2*L+Tl: uu = (t-pre-L-Tl)/L; tau[i] = lin1+L/sl*(uu-np.interp(uu, u, I))
    else: tau[i] = t1
tau = np.minimum(tau, t1)

def human_in_sim(i_hf, k):   # human keypoints: HF world -> HF robot wrist -> our wrist (at v1 frame k), world coordinates
    Wi = Wh[i_hf]; Hl = (Hw[i_hf]-Wi[:3, 3])@Wi[:3, :3]
    d.qpos[:] = r['qpos_ref'][k]; mujoco.mj_kinematics(m, d); return d.xpos[wb]+Hl@d.xmat[wb].reshape(3, 3).T

def dirs(P): v = np.array([P[b]-P[a] for a, b in SEG]); return v/np.linalg.norm(v, axis=1, keepdims=True)

PAIRS = [(int(m.pair_geom1[j]), int(m.pair_geom2[j])) for j in range(m.npair)
         if (int(m.pair_geom1[j]) in hand_g and m.geom_bodyid[m.pair_geom2[j]] in pip_b) or (int(m.pair_geom2[j]) in hand_g and m.geom_bodyid[m.pair_geom1[j]] in pip_b)]
_ft = np.zeros(6)
def pen(q, k, clear=0.):   # per hand-pipette pair: max(0, clear - signed distance) [m] (mj_geomDistance: smooth also when separated)
    d.qpos[:] = r['qpos_ref'][k]; d.qpos[fq] = q; mujoco.mj_kinematics(m, d)
    return np.array([max(0., clear-mujoco.mj_geomDistance(m, d, a, b, .01, _ft)) for a, b in PAIRS])

def robot_kp(q, k):
    d.qpos[:] = r['qpos_ref'][k]; d.qpos[fq] = q; mujoco.mj_kinematics(m, d); return d.site_xpos[kp].copy()

anchors = np.arange(t0, t1+1e-9, A.every_s); anchors[-1] = min(anchors[-1], t1)
if anchors[-1] < t1-1e-6: anchors = np.r_[anchors, t1]
Q = []; rep = []; prev = None
for ta in anchors:
    i = int(np.argmin(np.abs(th-ta))); k = min(int(np.searchsorted(tau, th[i])), n-1)
    dh = dirs(human_in_sim(i, k)); q0 = r['qpos_ref'][k, fq] if prev is None else prev
    q_hf = r['qpos_ref'][k, fq]; ref = q0 if prev is not None else q_hf
    def res(q):
        e = (dirs(robot_kp(q, k))-dh).ravel(); pp = A.w_pen*pen(q, k, A.clear_mm*1e-3)/(A.pen_mm*1e-3)
        return np.r_[e, pp, A.w_prev*(q-ref)]
    flex = np.array(['abd' not in j for j in jn])
    starts = [q0, q_hf, q0+.3*flex, .5*(q0+q_hf)]   # previous anchor, the HF pose, a more curled pose, their mean
    sols = [least_squares(res, np.clip(x, lo+1e-4, hi-1e-4), bounds=(lo, hi), diff_step=1e-3, max_nfev=300) for x in starts]
    sol = min(sols, key=lambda x: x.cost)
    q = sol.x; prev = q; Q.append(q)
    ang0 = np.degrees(np.arccos(np.clip((dirs(robot_kp(r['qpos_ref'][k, fq], k))*dh).sum(1), -1, 1))); ang1 = np.degrees(np.arccos(np.clip((dirs(robot_kp(q, k))*dh).sum(1), -1, 1)))
    rep.append({'demo_t': round(float(th[i]), 3), 'v1_frame': k, 'seg_angle_err_deg_old': round(float(ang0.mean()), 1), 'seg_angle_err_deg_new': round(float(ang1.mean()), 1),
                'pen_mm_old': round(float(pen(r['qpos_ref'][k, fq], k).max()*1e3), 2), 'pen_mm_new': round(float(pen(q, k).max()*1e3), 2), 'start': int(np.argmin([x.cost for x in sols]))})
    print(json.dumps(rep[-1]), flush=True)
Q = np.array(Q); f = PchipInterpolator(anchors, Q, axis=0)
qnew = f(np.clip(tau, anchors[0], anchors[-1])); qnew = np.clip(qnew, lo, hi)

if A.dst.exists(): shutil.rmtree(A.dst)
shutil.copytree(A.src, A.dst, ignore=shutil.ignore_patterns('valid_starts*', 'audit*', 'contact_ref*'))
an = [str(x) for x in r['actuator_names']]; ai = np.array([an.index(j) for j in jn]); qi = np.array([qn.index(j) for j in jn])
dq = qnew-r['qpos_ref'][:, qi]
r['qpos_ref'][:, qi] = qnew; r['controls'][:, ai] = r['controls'][:, ai]+dq
per = len(r['ctrl_sim'])//(n-1); rows = np.minimum(np.arange(len(r['ctrl_sim']))//per, n-1); r['ctrl_sim'][:, ai] = r['ctrl_sim'][:, ai]+dq[rows]
np.savez_compressed(A.dst/'reference.npz', **r)
tj['anchor_retarget'] = {'from': str(A.src), 'hf': str(A.hf), 'every_s': A.every_s, 'anchors_demo_s': [round(float(x), 3) for x in anchors], 'w_pen': A.w_pen, 'pen_mm': A.pen_mm, 'w_prev': A.w_prev,
                         'note': '(11-23) fingers re-retargeted to the human keypoints (segment directions in the wrist frame), anchors every every_s of demo time, PCHIP between'}
(A.dst/'task.json').write_text(json.dumps(tj, indent=1)+'\n'); (A.dst/'anchor_retarget.json').write_text(json.dumps(rep, indent=1)+'\n')
print('mean segment angle error over anchors: old %.1f deg -> new %.1f deg; max penetration old %.1f -> new %.1f mm' % (
    np.mean([x['seg_angle_err_deg_old'] for x in rep]), np.mean([x['seg_angle_err_deg_new'] for x in rep]), max(x['pen_mm_old'] for x in rep), max(x['pen_mm_new'] for x in rep)))
