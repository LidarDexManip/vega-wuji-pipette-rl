"""(11-23, user: "use this data as the ground truth reference motion, and anchor the pipette with the video for this trajectory based on the
ground truth hand motion")
Pipette 6-D pose per frame of a glove-fusion bundle (format of right_pippite_1: reference_trajectory.npz, aligned_observations.npz,
disparity/, masks/{right,tool}/; README.md there), the hand (glove skeleton + fitted wrist) taken as ground truth.

  model      the sim pipette's visual meshes (body + cap, plunger at 0) sampled densely (KD-tree, normals) in the right_object body frame
  per frame  least squares over the 6 pose DOFs (pseudo-Huber residuals, family weights below):
               data      SAM3 tool-mask pixels (eroded, glove pixels removed) with stereo depth -> world points; point-to-plane distance to the
                         model surface (sigma 3 mm); weight scaled down when fewer than 1000 points are seen (the hand hides the pipette)
               contain   every model point must project inside the tool OR glove mask (the glove may hide it; sigma 4 px, distance transform):
                         fixes the slide along the axis that point-to-plane alone leaves free
               table     no model point below the table plane (RANSAC on the depth of four frames)
               prior     toward the prediction below (sigma 5 mm / 6 deg, weight = the data's)
  first      frame of the window: axis from PCA of the points (the pipette lies on the table), 12 spins x 2 flips, best kept = REST
  rest       the pipette stays exactly at REST until that pose stops explaining the seen points (median surface distance > --move-mm on 3
             consecutive frames; occlusion by the hand alone does not raise it)
  carried    from then on the prediction is the previous pose moved with the GLOVE WRIST (W_k W_{k-1}^-1 P_{k-1}: the pipette rigid in the
             ground-truth hand); the fit corrects it for slip / regrasp, by at most --max-step-deg / --max-step-mm per frame (else the
             prediction is kept: the pipette cannot flip end over end between two frames, which the axis-symmetric point fit would allow)
  anchoring  (the hand is the reference) in the carried phase the pose is expressed in the glove wrist frame, T_wp = W^-1 P, and averaged per anchor every --every-s (window
             +-every/2, weights = fit quality), PCHIP between anchors (positions; rotations as rotation vectors about the anchor mean),
             P = W T_wp; in 'rest' the robust mean world pose
Writes OUT (npz): t, idx, frame, P_raw, P (anchored), T_wp, phase, quality per frame, table plane, model name; and OUT.json (summary).
   glove_pipette_track.py BUNDLE OUT.npz --t0 11.5 --t1 20.3 [--scene tasks/task_p01_pickup_v21tr/scene.xml --every-s 0.2]"""
import argparse, json
from pathlib import Path
import numpy as np, cv2, mujoco
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot
from scipy.interpolate import PchipInterpolator

p = argparse.ArgumentParser(); p.add_argument('bundle', type=Path); p.add_argument('out', type=Path)
p.add_argument('--t0', type=float, required=True); p.add_argument('--t1', type=float, required=True)
p.add_argument('--scene', type=Path, default=Path('tasks/task_p01_pickup_v21tr/scene.xml')); p.add_argument('--every-s', type=float, default=.2)
p.add_argument('--max-pts', type=int, default=600); p.add_argument('--move-mm', type=float, default=4.)
p.add_argument('--max-step-deg', type=float, default=20.); p.add_argument('--max-step-mm', type=float, default=30.); A = p.parse_args()
W_FAM = dict(data=1., contain=.5, table=.5, prior=1.); SIG = dict(data=.003, contain=4., table=.001, prior_p=.005, prior_r=np.radians(6.))
D = A.bundle; z = np.load(D/'reference_trajectory.npz'); o = np.load(D/'aligned_observations.npz')
t_all = z['t_capture']-z['t_capture'][0]; idx = np.flatnonzero((t_all >= A.t0) & (t_all <= A.t1)); t = t_all[idx]; fr = z['frame'][idx]
Wg = z['T_world_wrist_right'][idx]; Cw = z['T_world_camera'][idx]; K = o['K']; fx = K[0, 0]; bl = float(o['baseline_m']); dsc = float(o['disparity_scale'])
H, Wd = 480, 640; vv, uu = np.mgrid[0:H, 0:Wd]

# ---- model points (right_object body frame)
m = mujoco.MjModel.from_xml_path(str(A.scene)); d = mujoco.MjData(m); a_ = m.jnt_qposadr[m.joint('right_object_joint').id]
d.qpos[a_:a_+7] = [0, 0, 0, 1, 0, 0, 0]; mujoco.mj_forward(m, d)   # pipette at the origin = where the plunger carrier is with pc_* = 0 (cap on the pipette)
ob = m.body('right_object').id; Rb, pb = d.xmat[ob].reshape(3, 3), d.xpos[ob]; P_l, N_l, A_l = [], [], []
for g in range(m.ngeom):
    if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or m.geom_contype[g] or m.geom_conaffinity[g]: continue
    if m.body(int(m.geom_bodyid[g])).name not in ('right_object', 'pipette_plunger'): continue
    mid = m.geom_dataid[g]; V = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid]+m.mesh_vertnum[mid]]
    F = m.mesh_face[m.mesh_faceadr[mid]:m.mesh_faceadr[mid]+m.mesh_facenum[mid]]
    Vb = ((V@d.geom_xmat[g].reshape(3, 3).T+d.geom_xpos[g])-pb)@Rb; a, b, c = Vb[F[:, 0]], Vb[F[:, 1]], Vb[F[:, 2]]
    n = np.cross(b-a, c-a); ar = np.linalg.norm(n, axis=1)/2; P_l.append((a, b, c)); N_l.append(n/np.maximum(2*ar, 1e-12)[:, None]); A_l.append(ar)
ar = np.concatenate(A_l); tri = [np.concatenate([x[k] for x in P_l]) for k in range(3)]; nrm = np.concatenate(N_l); rng = np.random.default_rng(0)
def sample(n):
    f = rng.choice(len(ar), n, p=ar/ar.sum()); u, v = rng.random(n), rng.random(n); fl = u+v > 1; u[fl], v[fl] = 1-u[fl], 1-v[fl]
    return tri[0][f]+u[:, None]*(tri[1][f]-tri[0][f])+v[:, None]*(tri[2][f]-tri[0][f]), nrm[f]
MD, MN = sample(40000); tree = cKDTree(MD); MC, _ = sample(500)
ax_c = np.array([-.00775, 0.]); zr = (MD[:, 2].min(), MD[:, 2].max())
print('model: %d triangles, z %.0f..%.0f mm' % (len(ar), zr[0]*1e3, zr[1]*1e3), flush=True)

# ---- table plane (world): RANSAC on non-mask depth of four frames of the whole take
def depth_pts(i_all, mask):
    f = z['frame'][i_all]; dp = cv2.imread(str(D/f'disparity/{f:06d}.png'), -1).astype(float); ok = mask & (dp > 0); Zc = fx*bl*dsc/dp[ok]
    P = np.stack([(uu[ok]-K[0, 2])*Zc/fx, (vv[ok]-K[1, 2])*Zc/K[1, 1], Zc], 1); C = z['T_world_camera'][i_all]; return P@C[:3, :3].T+C[:3, 3]
def masks(f):
    mt = cv2.imread(str(D/f'masks/tool/{f:06d}.png'), -1) > 0; mh = cv2.imread(str(D/f'masks/right/{f:06d}.png'), -1) > 0; return mt, mh
TP = []
for i in np.linspace(0, len(t_all)-1, 4).astype(int):
    mt, mh = masks(z['frame'][i]); sel = ~(mt | mh); sel &= (np.indices(sel.shape).sum(0) % 7 == 0); TP.append(depth_pts(i, sel))
TP = np.concatenate(TP); best = (0, None)
for _ in range(400):
    a, b, c = TP[rng.choice(len(TP), 3, replace=False)]; n = np.cross(b-a, c-a)
    if np.linalg.norm(n) < 1e-9: continue
    n /= np.linalg.norm(n); k = int((np.abs((TP-a)@n) < .005).sum())
    if k > best[0]: best = (k, n, a)
_, n, a = best; inl = TP[np.abs((TP-a)@n) < .005]; c0 = inl.mean(0); tn = np.linalg.svd(inl-c0, full_matrices=False)[2][2]; tn = tn if tn[2] > 0 else -tn; th = float(c0@tn)
print('table: normal', tn.round(3), 'offset %.4f, inliers %d' % (th, len(inl)), flush=True)

# ---- per-frame observations
OBS = []
for k, f in enumerate(fr):
    mt, mh = masks(f); me = cv2.erode(mt.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    me &= ~(cv2.dilate(mh.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0); X = depth_pts(idx[k], me)
    if len(X) > 10:
        Xc = (X-Cw[k, :3, 3])@Cw[k, :3, :3]; med = np.median(Xc[:, 2]); X = X[np.abs(Xc[:, 2]-med) < .08]
    n_seen = len(X)
    if len(X) > A.max_pts: X = X[rng.choice(len(X), A.max_pts, replace=False)]
    un = cv2.dilate((mt | mh).astype(np.uint8), np.ones((5, 5), np.uint8)); dt = cv2.distanceTransform((1-un).astype(np.uint8), cv2.DIST_L2, 5)
    OBS.append((X, dt, n_seen))
print('observations: pipette points seen per frame p10/50/90', np.percentile([x[2] for x in OBS], [10, 50, 90]), flush=True)

rho = lambda e: np.sign(e)*np.sqrt(2*(np.sqrt(1+e*e)-1))
def pose(x, T0): R = Rot.from_rotvec(x[:3]).as_matrix()@T0[:3, :3]; T = np.eye(4); T[:3, :3] = R; T[:3, 3] = T0[:3, 3]+x[3:]; return T
def bilin(img, u, v):
    u = np.clip(u, 0, Wd-1.001); v = np.clip(v, 0, H-1.001); u0, v0 = u.astype(int), v.astype(int); a, b = u-u0, v-v0
    return (img[v0, u0]*(1-a)*(1-b)+img[v0, u0+1]*a*(1-b)+img[v0+1, u0]*(1-a)*b+img[v0+1, u0+1]*a*b)
def terms(T, k):
    X, dt, n_seen = OBS[k]; out = {}
    if len(X):
        Xb = (X-T[:3, 3])@T[:3, :3]; _, j = tree.query(Xb); e = ((Xb-MD[j])*MN[j]).sum(1)/SIG['data']
        out['data'] = rho(e)*np.sqrt(W_FAM['data']*min(1., n_seen/1000)/len(X))
    Mw = MC@T[:3, :3].T+T[:3, 3]; Xc = (Mw-Cw[k, :3, 3])@Cw[k, :3, :3]
    uv = Xc[:, :2]/np.maximum(Xc[:, 2:], .05)*[fx, K[1, 1]]+K[:2, 2]; ein = bilin(dt, uv[:, 0], uv[:, 1])+np.maximum(0, -uv[:, 0])+np.maximum(0, uv[:, 0]-Wd)+np.maximum(0, -uv[:, 1])+np.maximum(0, uv[:, 1]-H)
    out['contain'] = rho(ein/SIG['contain'])*np.sqrt(W_FAM['contain']/len(MC))
    h = Mw@tn-th; out['table'] = rho(np.minimum(0, h+.0005)/SIG['table'])*np.sqrt(W_FAM['table']/len(MC)); return out
def fit(T0, k, Tp=None, nfev=60):
    def res(x):
        T = pose(x, T0); tt = terms(T, k); r = [tt[f] for f in ('data', 'contain', 'table') if f in tt]
        if Tp is not None:
            dr = Rot.from_matrix(T[:3, :3]@Tp[:3, :3].T).as_rotvec(); r.append(np.sqrt(W_FAM['prior'])*np.r_[(T[:3, 3]-Tp[:3, 3])/SIG['prior_p'], dr/SIG['prior_r']])
        return np.concatenate(r)
    s = least_squares(res, np.zeros(6), x_scale=np.r_[[.02]*3, [.005]*3], max_nfev=nfev, method='trf'); T = pose(s.x, T0)
    tt = terms(T, k); obs = sum(float((v**2).sum()) for v in tt.values()); return T, obs, s.cost

def quality(T, k):
    X, dt, n_seen = OBS[k]; Xb = (X-T[:3, 3])@T[:3, :3] if len(X) else np.zeros((0, 3)); dd = tree.query(Xb)[0] if len(X) else np.zeros(0)
    Mw = MC@T[:3, :3].T+T[:3, 3]; Xc = (Mw-Cw[k, :3, 3])@Cw[k, :3, :3]; uv = Xc[:, :2]/Xc[:, 2:]*[fx, K[1, 1]]+K[:2, 2]
    inside = float((bilin(dt, uv[:, 0], uv[:, 1]) < 3).mean())
    return [n_seen, float(np.median(dd))*1e3 if len(dd) else np.nan, inside]

# ---- first frame: PCA on the lying pipette, spins x flips
X0 = OBS[0][0]; c = X0.mean(0); u = np.linalg.svd(X0-c, full_matrices=False)[2][0]; u -= (u@tn)*tn; u /= np.linalg.norm(u); best = None
for flip in (1., -1.):
    zb = flip*u
    for sp in np.radians(np.arange(0, 360, 30)):
        xb = np.cross(tn, zb); xb /= np.linalg.norm(xb); yb = np.cross(zb, xb); R0 = np.stack([xb, yb, zb], 1)@Rot.from_rotvec([0, 0, sp]).as_matrix()
        T0 = np.eye(4); T0[:3, :3] = R0; T0[:3, 3] = c-R0@np.r_[ax_c, (zr[0]+zr[1])/2]
        T, obs, _ = fit(T0, 0, None, 80)
        if best is None or obs < best[1]: best = (T, obs)
REST = best[0]; print('frame 0: cost %.3f, quality' % best[1], np.round(quality(REST, 0), 2), flush=True)
# rest: the pipette exactly at REST while that pose explains the seen points; it has left when the median surface distance of the seen points
# exceeds --move-mm on 3 consecutive frames (occlusion by the hand alone does not raise it)
Ps, Q, bad = [REST], [quality(REST, 0)+[0]], 0
for k in range(1, len(fr)):
    q = quality(REST, k); bad = bad+1 if (q[0] >= 80 and q[1] > A.move_mm) else 0
    if bad >= 3: break
    Ps.append(REST); Q.append(q+[0])
k_mv = len(Ps)-2 if bad >= 3 else len(fr); Ps, Q = Ps[:k_mv], Q[:k_mv]
print('pipette leaves its rest pose at %.2f s (frame %d)' % (t[min(k_mv, len(t)-1)], k_mv), flush=True)
# carried: prediction = previous pose moved with the glove wrist; the fit may correct it (slip, regrasp) but never by more than
# --max-step-deg / --max-step-mm in one frame (else the prediction is kept: a pipette cannot flip between two frames)
nkeep = 0
for k in range(k_mv, len(fr)):
    Tp = Wg[k]@np.linalg.inv(Wg[k-1])@Ps[-1]; T, obs, _ = fit(Tp, k, Tp)
    if np.degrees(Rot.from_matrix(T[:3, :3]@Tp[:3, :3].T).magnitude()) > A.max_step_deg or np.linalg.norm(T[:3, 3]-Tp[:3, 3]) > A.max_step_mm*1e-3: T = Tp; nkeep += 1
    Ps.append(T); Q.append(quality(T, k)+[1])
    if k % 30 == 0: print('%.2fs  n %4d  med %.1f mm  inside %.2f' % (t[k], *Q[-1][:3]), flush=True)
Ps = np.array(Ps); Q = np.array(Q)

# ---- anchoring to the hand
Tr = np.linalg.inv(Wg)@Ps; phase = (np.arange(len(fr)) >= k_mv).astype(int)
wq = np.clip(Q[:, 0]/1000, .05, 1)*np.clip(Q[:, 2], .05, 1)
an_t = np.arange(t[k_mv], t[-1]+1e-9, A.every_s); an_t[-1] = min(an_t[-1], t[-1])
if an_t[-1] < t[-1]-1e-3: an_t = np.r_[an_t, t[-1]]
AP, AR = [], []
for j, ta in enumerate(an_t):
    if j == 0: Ta = np.linalg.inv(Wg[k_mv])@REST; AP.append(Ta[:3, 3]); AR.append(Rot.from_matrix(Ta[:3, :3])); continue   # leaves the table from rest
    sel = np.flatnonzero((np.abs(t-ta) <= A.every_s/2+1e-6) & (phase == 1)); w = wq[sel]/wq[sel].sum()
    AP.append((Tr[sel, :3, 3]*w[:, None]).sum(0)); AR.append(Rot.from_matrix(Tr[sel, :3, :3]).mean(weights=w))
AP = np.array(AP); Rm = Rot.concatenate(AR); rv = np.array([(Rm[i]*Rm[0].inv()).as_rotvec() for i in range(len(Rm))])
for i in range(1, len(rv)):                                     # keep the rotation vectors continuous
    if np.linalg.norm(rv[i]-rv[i-1]) > np.pi: rv[i] = rv[i]-2*np.pi*rv[i]/np.linalg.norm(rv[i])
fp, fr_ = PchipInterpolator(an_t, AP, axis=0), PchipInterpolator(an_t, rv, axis=0); Pa = Ps.copy(); Twp = Tr.copy()
for k in range(len(fr)):
    if phase[k] == 0: Pa[k] = REST; Twp[k] = np.linalg.inv(Wg[k])@REST; continue
    T = np.eye(4); T[:3, :3] = (Rot.from_rotvec(fr_(t[k]))*Rm[0]).as_matrix(); T[:3, 3] = fp(t[k]); Twp[k] = T; Pa[k] = Wg[k]@T
dev = np.linalg.norm(Pa[:, :3, 3]-Ps[:, :3, 3], axis=1)*1e3; devr = np.degrees((Rot.from_matrix(Pa[:, :3, :3])*Rot.from_matrix(Ps[:, :3, :3]).inv()).magnitude())
tilt = np.degrees(np.arccos(np.clip(Pa[:, :3, 2]@tn, -1, 1)))
rep = {'bundle': str(D), 'window_s': [A.t0, A.t1], 'frames': len(fr), 'every_s': A.every_s, 'pipette_leaves_rest_s': round(float(t[k_mv]), 2),
       'anchors': len(an_t), 'carried_steps_kept_prediction': nkeep, 'table_normal': tn.round(4).tolist(), 'table_offset': th,
       'quality': {'points_p10_50_90': np.percentile(Q[:, 0], [10, 50, 90]).round(0).tolist(), 'surface_dist_mm_p50_p90': np.nanpercentile(Q[:, 1], [50, 90]).round(2).tolist(),
                   'inside_mask_p10_p50': np.percentile(Q[:, 2], [10, 50]).round(2).tolist(), 'carried_frames': int(Q[:, 3].sum())},
       'tilt_from_vertical_deg_p10_50_90_held': np.percentile(np.degrees(np.arccos(np.clip(Pa[phase == 1, :3, 2]@tn, -1, 1))), [10, 50, 90]).round(1).tolist() if phase.any() else None,
       'anchored_vs_raw': {'pos_mm_p50_p90_max': np.percentile(dev, [50, 90, 100]).round(1).tolist(), 'rot_deg_p50_p90_max': np.percentile(devr, [50, 90, 100]).round(1).tolist()},
       'tilt_from_vertical_deg_at_end': round(float(tilt[-1]), 1),
       'T_wp_anchor_spread': {'pos_mm': (np.ptp(AP[1:], 0)*1e3).round(1).tolist() if len(AP) > 2 else None}}
np.savez_compressed(A.out, t=t, idx=idx, frame=fr, P_raw=Ps, P=Pa, T_wp=Twp, W_glove=Wg, phase=phase, quality=Q, anchors_t=an_t, table=np.r_[tn, th],
                    rest=REST, scene=str(A.scene))
A.out.with_suffix('.json').write_text(json.dumps(rep, indent=1)+'\n'); print(json.dumps(rep, indent=1))
