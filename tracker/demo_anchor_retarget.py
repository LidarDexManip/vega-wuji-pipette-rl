"""(11-23, user: "use this as new human demonstration and anchor upon this to get sim ref" - phone video PXL_20261123_183837015.mp4)
Finger reference from a monocular human video: WiLoR 3D hand keypoints per frame (scratchpad run_wilor.py -> J.npz: j3d (F, 21, 3), OpenPose
order) + frame times, anchored every --every-s of DEMO time onto the sim reference SRC (whose wrist / pipette motion is kept).
  hand frame    from the keypoints of each frame: x = wrist -> middle MCP, z = x cross (index MCP - pinky MCP), y = z cross x. The fixed rotation
                from this hand frame to the robot's wrist frame is calibrated on the HF demo (--hf trajectory.npz: human keypoints source_hand
                + the robot wrist pose fitted to them), chordal mean over its frames. The human segment directions are then expressed in the
                robot wrist frame, independent of the (moving) phone camera. Keypoints are smoothed in time (Gaussian, --smooth-s).
  time map      --map "sim_s:demo_s,..." piecewise linear sim time -> demo time (flat = finger pose held, slope 1 = human finger speed);
                anchor a (demo time) is solved at the first sim frame whose demo time reaches it.
  solve         per anchor: 20 right-finger joints, segment directions vs the human's (wrist frame), signed-distance clearance on every
                hand-pipette pair at that sim frame, weak pull to the previous anchor, 4 starts (anchor_retarget.py); PCHIP over demo time.
qpos_ref / controls / ctrl_sim finger columns are replaced from --from-s on (the reference's own fingers before it); a per-frame penetration
check over the whole new reference goes to DST/demo_anchor.json.
   demo_anchor_retarget.py SRC DST --wilor J.npz --times T.npy --hf HF_TRAJ.npz --map "0:0,3.3:0,4.0:0.7,..." [--every-s 0.2]"""
import argparse, json, shutil
from pathlib import Path
import numpy as np, mujoco
from scipy.optimize import least_squares
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d

p = argparse.ArgumentParser(); p.add_argument('src', type=Path); p.add_argument('dst', type=Path); p.add_argument('--wilor', type=Path, required=True)
p.add_argument('--times', type=Path, required=True); p.add_argument('--hf', type=Path, required=True); p.add_argument('--map', required=True)
p.add_argument('--every-s', type=float, default=.2); p.add_argument('--smooth-s', type=float, default=.05); p.add_argument('--from-s', type=float, default=0.)
p.add_argument('--w-pen', type=float, default=1.); p.add_argument('--pen-mm', type=float, default=1.); p.add_argument('--clear-mm', type=float, default=.5)
p.add_argument('--w-prev', type=float, default=.1); p.add_argument('--proj-step', type=int, default=5)
p.add_argument('--keep-contacts', type=Path, help='(11-23) contact_ref.npz of a physical reference (normally SRC/contact_ref.npz): every right-hand link in contact there at a frame is pulled onto the pipette (distance / --contact-mm, weight --w-contact)')
p.add_argument('--w-contact', type=float, default=1.); p.add_argument('--contact-mm', type=float, default=1.); A = p.parse_args()
CH = {'thumb': (1, 2, 3, 4), 'index': (5, 6, 7, 8), 'middle': (9, 10, 11, 12), 'ring': (13, 14, 15, 16), 'pinky': (17, 18, 19, 20)}
SEG = [(c[k], c[k+1]) for c in CH.values() for k in range(3)]

def hand_frame(P):
    x = P[9]-P[0]; x /= np.linalg.norm(x); z = np.cross(x, P[5]-P[17]); z /= np.linalg.norm(z); return np.stack([x, np.cross(z, x), z], 1)
# calibration: hand frame -> robot wrist frame (HF demo: human keypoints + fitted robot wrist)
hf = np.load(A.hf, allow_pickle=True); Ms = [hand_frame(P).T@W[:3, :3] for P, W, v in zip(hf['source_hand'], hf['wrist_pose'], hf['valid']) if v]
U, _, Vt = np.linalg.svd(np.sum(Ms, 0)); R_off = U@Vt
spread = np.degrees([np.arccos(np.clip((np.trace(R_off.T@M)-1)/2, -1, 1)) for M in Ms])

J = np.load(A.wilor); P = J['j3d']; td = np.load(A.times); ok = J['ok'].astype(bool)
P = gaussian_filter1d(P, A.smooth_s/np.median(np.diff(td)), axis=0, mode='nearest') if A.smooth_s > 0 else P
def human_dirs(tq):   # segment directions in the robot wrist frame at demo time tq (linear between frames)
    i = int(np.clip(np.searchsorted(td, tq)-1, 0, len(td)-2)); a = (tq-td[i])/(td[i+1]-td[i]); Pq = (1-a)*P[i]+a*P[i+1]
    Rw = hand_frame(Pq)@R_off; v = np.array([Pq[b]-Pq[a_] for a_, b in SEG])@Rw; return v/np.linalg.norm(v, axis=1, keepdims=True)

r = dict(np.load(A.src/'reference.npz')); tj = json.loads((A.src/'task.json').read_text()); n = len(r['qpos_ref'])
m = mujoco.MjModel.from_xml_path(str(A.src/'scene.xml')); d = mujoco.MjData(m); qn = [str(x) for x in r['qpos_joint_names']]
jn = [j for j in qn if j.startswith('r_') and j != 'right_object_joint']; assert len(jn) == 20, jn
fq = np.array([m.jnt_qposadr[m.joint(j).id] for j in jn]); lo, hi = m.jnt_range[[m.joint(j).id for j in jn]].T
kp = np.array([m.site(f'right_baseline_kp_{k}').id for k in range(21)]); wb = m.body('right_wrist').id
hand_g = {g for g in range(m.ngeom) if (m.geom(g).name or '').startswith('collision_hand_right')}
pip_b = {m.body(b).id for b in ('right_object', 'plunger_carrier', 'pipette_plunger')}
PAIRS = [(int(m.pair_geom1[j]), int(m.pair_geom2[j])) for j in range(m.npair)
         if (int(m.pair_geom1[j]) in hand_g and m.geom_bodyid[m.pair_geom2[j]] in pip_b) or (int(m.pair_geom2[j]) in hand_g and m.geom_bodyid[m.pair_geom1[j]] in pip_b)]
_ft = np.zeros(6)
def setq(q, k): d.qpos[:] = r['qpos_ref'][k]; d.qpos[fq] = q; mujoco.mj_kinematics(m, d)
def pen(q, k, clear=0.): setq(q, k); return np.array([max(0., clear-mujoco.mj_geomDistance(m, d, a, b, .01, _ft)) for a, b in PAIRS])
LG = {}   # link body name -> its hand-pipette pairs
for a_, b_ in PAIRS:
    g = a_ if a_ in hand_g else b_; LG.setdefault(m.body(m.geom_bodyid[g]).name, []).append((a_, b_))
CR = np.load(A.keep_contacts, allow_pickle=True) if A.keep_contacts else None
CL = [i for i, l in enumerate(CR['links']) if str(l) in LG] if CR is not None else []
def keep(q, k):   # distance of the reference's contacting links to the pipette [m] (0 for links not in contact there)
    if CR is None: return np.zeros(0)
    setq(q, k); out = np.zeros(len(CL))
    for j_, i in enumerate(CL):
        if CR['mask'][k, i]: out[j_] = max(0., min(mujoco.mj_geomDistance(m, d, a_, b_, .03, _ft) for a_, b_ in LG[str(CR['links'][i])]))
    return out
def robot_dirs(q, k):
    setq(q, k); Rw = d.xmat[wb].reshape(3, 3); Pk = d.site_xpos[kp]; v = np.array([Pk[b]-Pk[a] for a, b in SEG])@Rw; return v/np.linalg.norm(v, axis=1, keepdims=True)

kn = np.array([[float(x) for x in s.split(':')] for s in A.map.split(',')]); ts = np.arange(n)/100; tau = np.interp(ts, kn[:, 0], kn[:, 1])
anchors = np.arange(0, td[-1]+1e-9, A.every_s)
if anchors[-1] < td[-1]-1e-6: anchors = np.r_[anchors, td[-1]]
Q, rep, prev = [], [], None
for ta in anchors:
    k = int(np.clip(np.searchsorted(tau, ta-1e-9), 0, n-1)); dh = human_dirs(ta); q_ref = r['qpos_ref'][k, fq]; q0 = q_ref if prev is None else prev
    def res(q): return np.r_[(robot_dirs(q, k)-dh).ravel(), A.w_pen*pen(q, k, A.clear_mm*1e-3)/(A.pen_mm*1e-3), A.w_contact*keep(q, k)/(A.contact_mm*1e-3), A.w_prev*(q-q0)]
    flex = np.array(['abd' not in j for j in jn])
    sols = [least_squares(res, np.clip(x, lo+1e-4, hi-1e-4), bounds=(lo, hi), diff_step=1e-3, max_nfev=300) for x in (q0, q_ref, q0+.3*flex, .5*(q0+q_ref))]
    sol = min(sols, key=lambda x: x.cost); q = sol.x; prev = q; Q.append(q)
    err = np.degrees(np.arccos(np.clip((robot_dirs(q, k)*dh).sum(1), -1, 1))); err0 = np.degrees(np.arccos(np.clip((robot_dirs(q_ref, k)*dh).sum(1), -1, 1)))
    rep.append({'demo_t': round(float(ta), 2), 'sim_t': round(k/100, 2), 'seg_err_deg_vs_old_ref': round(float(err0.mean()), 1), 'seg_err_deg_new': round(float(err.mean()), 1),
                'per_finger_err_deg': {f: round(float(err[3*i:3*i+3].mean()), 1) for i, f in enumerate(CH)}, 'pen_mm': round(float(pen(q, k).max()*1e3), 2), 'kept_contact_gap_mm_max': round(float(keep(q, k).max()*1e3), 1) if CR is not None and len(CL) else None})
    print(json.dumps(rep[-1]), flush=True)
Q = np.array(Q); qnew = np.clip(PchipInterpolator(anchors, Q, axis=0)(np.clip(tau, anchors[0], anchors[-1])), lo, hi)
w = np.clip((ts-A.from_s)/.3, 0, 1)[:, None] if A.from_s > 0 else np.ones((n, 1))   # blend in from --from-s over 0.3 s
qi = np.array([qn.index(j) for j in jn]); an = [str(x) for x in r['actuator_names']]; ai = np.array([an.index(j) for j in jn])
qnew = w*qnew+(1-w)*r['qpos_ref'][:, qi]
# projection pass (between anchors the interpolated fingers can enter the pipette: descent onto it, the pipette moving in the hand): every
# --proj-step frames, a frame whose penetration exceeds 0.2 mm gets the smallest finger change that restores --clear-mm; corrections PCHIP'd
ks = np.arange(0, n, A.proj_step); corr = np.zeros((len(ks), 20)); nproj = 0
for j, k in enumerate(ks):
    if pen(qnew[k], k).max() < 2e-4 and (CR is None or keep(qnew[k], k).max() < 1e-3): continue
    q_i = qnew[k]; nproj += 1
    sol = least_squares(lambda q: np.r_[A.w_pen*pen(q, k, A.clear_mm*1e-3)/(A.pen_mm*1e-3), A.w_contact*keep(q, k)/(A.contact_mm*1e-3), .3*(q-q_i)], np.clip(q_i, lo+1e-4, hi-1e-4), bounds=(lo, hi), diff_step=1e-3, max_nfev=200)
    corr[j] = sol.x-q_i
qnew = np.clip(qnew+PchipInterpolator(ks, corr, axis=0)(np.arange(n)), lo, hi); dq = qnew-r['qpos_ref'][:, qi]
pen_frames = np.array([pen(qnew[k], k).max() for k in range(0, n, 5)])*1e3
gap_frames = np.array([keep(qnew[k], k).max() if CR is not None and len(CL) else 0. for k in range(0, n, 5)])*1e3

if A.dst.exists(): shutil.rmtree(A.dst)
shutil.copytree(A.src, A.dst, ignore=shutil.ignore_patterns('valid_starts*', 'audit*', 'contact_ref*'))
r['qpos_ref'][:, qi] = qnew; r['controls'][:, ai] = r['controls'][:, ai]+dq
per = len(r['ctrl_sim'])//(n-1); rows = np.minimum(np.arange(len(r['ctrl_sim']))//per, n-1); r['ctrl_sim'][:, ai] = r['ctrl_sim'][:, ai]+dq[rows]
np.savez_compressed(A.dst/'reference.npz', **r)
info = {'projected_frames': nproj, 'from': str(A.src), 'wilor': str(A.wilor), 'every_s': A.every_s, 'map_sim_to_demo': kn.tolist(), 'calib_spread_deg_p50_p90': [round(float(np.percentile(spread, 50)), 1), round(float(np.percentile(spread, 90)), 1)],
        'mean_seg_err_deg_old_ref': round(float(np.mean([x['seg_err_deg_vs_old_ref'] for x in rep])), 1), 'mean_seg_err_deg_new': round(float(np.mean([x['seg_err_deg_new'] for x in rep])), 1),
        'penetration_mm_all_frames_p99_max': [round(float(np.percentile(pen_frames, 99)), 2), round(float(pen_frames.max()), 2)],
        'penetration_frames_over_1mm_s': [round(k*5/100, 2) for k in np.where(pen_frames > 1)[0]][:40],
        'kept_contact_gap_mm_p90_max': [round(float(np.percentile(gap_frames, 90)), 2), round(float(gap_frames.max()), 2)], 'anchors': rep}
tj['demo_anchor_retarget'] = {k: v for k, v in info.items() if k != 'anchors'}; (A.dst/'task.json').write_text(json.dumps(tj, indent=1)+'\n')
(A.dst/'demo_anchor.json').write_text(json.dumps(info, indent=1)+'\n'); print(json.dumps({k: v for k, v in info.items() if k != 'anchors'}))
