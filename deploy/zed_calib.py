"""Real-robot runtime (layer: HEAD CAMERA CALIBRATION + START ESTIMATE). The head ZED X Mini's depth against the task scene.

From one capture (deploy/hw/head_capture.py: ~1 s of head depth frames, the left image, the IMU, the measured neck / arm joints):
  1 the table plane, fitted in the CAMERA frame (no kinematics involved): camera height above the table, the optical axis' depression
    below the table plane, roll about the optical axis; the same three for the task scene's camera at the MEASURED neck angles
    -> dh = real - sim height. The head and both arms sit on the torso above the Lift, so dh is the robot (shoulders) vs table height
    difference the arms will see (unless the head kinematics / mount are off: the tilt / roll differences tell); recommended
    `tracker/build_demo_task.py ... -- ... --base-z dh` (+ = robot higher), or set the Lift so that dh = 0.
  2 the table's near edge in the robot frame (x along the robot's forward, task scene world) and its yaw vs the scene's edge;
    `tracker/move_table.py --near-dx` is the scene's knob.
  3 the depth noise on the table: temporal per-pixel std and the plane residual, as disparity std (px) for the stereo noise model of
    perception/ego_holders.NOISE (assumed 0.08 px white + 0.12 px correlated).
  4 the holder / tube estimate (perception/ego_holders.estimate, unchanged) with the real intrinsics and the camera pose corrected by
    step 1 (pitch / roll / height from the table plane, assuming a level table), -> measurement.json for deploy/run_student.py, and an
    overlay picture: the estimated stand / rack footprints (green), the nominal ones (red), the near edge (yellow).

  .venv-rl-head/bin/python -I deploy/zed_calib.py analyse CAPTURE.npz [--task tasks/task_d02_straight_v3_desk] [--out DIR]
  MUJOCO_GL=egl .venv-rl-head/bin/python -I deploy/zed_calib.py selftest      (synthetic capture from the scene with known errors)

Intrinsics: the head camera's factory left-camera calibration at 960 x 600 (deploy/calib/head_zed_SN55808760.json, read from the
Jetson's /usr/local/zed/settings/SN55808760.conf). The SDK's rectified K is not exposed by dexsensor; it differs by well under 1 %.
"""
from __future__ import annotations

import argparse, json, math, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'perception')]
from deploy import scene as S          # noqa: E402
S.patch_training_loaders()
import ego_holders as EH               # noqa: E402

TASK = ROOT/'tasks/task_d02_straight_v3_desk'
CALIB = Path(__file__).resolve().parent/'calib'/'head_zed_SN55808760.json'


def load_K(path=CALIB):
    c = json.loads(Path(path).read_text()); K = np.array(c['K_opencv'], float); return K, c


def K_for_eh(K):
    """ego_holders back-projects pixel (u, v) at (u + 0.5 - cx) / fx: shift an OpenCV K (pixel centres at integers) by half a pixel"""
    K2 = K.copy(); K2[0, 2] += .5; K2[1, 2] += .5; return K2


# ---------------------------------------------------------------------------------------------------------------- geometry helpers
def cam_points(z, K, stride=2):
    v, u = np.nonzero(z[::stride, ::stride] > 0); v, u = v*stride, u*stride; zz = z[v, u]
    return np.stack([(u-K[0, 2])/K[0, 0]*zz, (v-K[1, 2])/K[1, 1]*zz, zz], 1), np.stack([v, u], 1)


def fit_plane(P, rng, iters=500, tol=.004, up_hint=None, max_tilt_deg=40.):
    """largest plane (RANSAC + least squares) whose normal is within max_tilt of up_hint; normal oriented toward the camera"""
    best, bn = None, -1; n_pts = len(P)
    for _ in range(iters):
        i = rng.choice(n_pts, 3, replace=False); a, b, c = P[i]; n = np.cross(b-a, c-a); nn = np.linalg.norm(n)
        if nn < 1e-9: continue
        n = n/nn
        if up_hint is not None and abs(n@up_hint) < math.cos(math.radians(max_tilt_deg)): continue
        k = int((np.abs((P-a)@n) < tol).sum())
        if k > bn: bn, best = k, (n, a)
    n, a = best; inl = np.abs((P-a)@n) < tol
    for _ in range(3):   # refine: total least squares on the inliers
        Q = P[inl]; c = Q.mean(0); _, _, vt = np.linalg.svd(Q-c, full_matrices=False); n = vt[2]
        inl = np.abs((P-c)@n) < tol
    if n@(-c) < 0: n = -n            # normal toward the camera (camera at the origin)
    return n, c, inl


def plane_view(n_c, c_c):
    """camera above a plane given in the camera frame (OpenCV: x right, y down, z forward): height, depression of the optical axis
    below the plane (deg, + = looking down), roll about the optical axis (deg, + = image rotated clockwise)"""
    h = float(n_c@(-c_c))                                                        # n points to the camera side
    dep = math.degrees(math.asin(np.clip(-n_c[2], -1, 1)))
    roll = math.degrees(math.atan2(n_c[0], -n_c[1]))
    return h, dep, roll


def world_to_cam(T_wc, n_w, p_w):
    R, t = T_wc[:3, :3], T_wc[:3, 3]; return R.T@n_w, R.T@(p_w-t)


def correction(n_real_c, n_sim_c):
    """rotation (camera frame) taking the measured table normal onto the scene's (the minimal one: about the axis n_real x n_sim)"""
    a, b = n_real_c/np.linalg.norm(n_real_c), n_sim_c/np.linalg.norm(n_sim_c); v = np.cross(a, b); s = np.linalg.norm(v); c = a@b
    if s < 1e-12: return np.eye(3)
    K_ = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]); return np.eye(3)+K_+K_@K_*((1-c)/s**2)


# ---------------------------------------------------------------------------------------------------------------- scene side
class Scene:
    def __init__(self, task, neck):
        import mujoco
        self.task = Path(task); self.m = EH.build_model(task, neck=tuple(neck)); self.d = mujoco.MjData(self.m)
        r = np.load(self.task/'reference.npz'); self.d.qpos[:] = r['qpos_ref'][0]; mujoco.mj_forward(self.m, self.d)
        self.T_wc = EH.cam_pose(self.m, self.d)
        m, d = self.m, self.d
        t0 = m.geom('furn_table_0').id; self.z_table = float(d.geom_xpos[t0, 2]+m.geom_size[t0, 2])
        R = d.geom_xmat[t0].reshape(3, 3); half = m.geom_size[t0]; corners = np.array([[sx*half[0], sy*half[1]] for sx in (-1, 1) for sy in (-1, 1)])
        xy = corners@R[:2, :2].T+d.geom_xpos[t0, :2]; self.table_x = (float(xy[:, 0].min()), float(xy[:, 0].max())); self.table_y = (float(xy[:, 1].min()), float(xy[:, 1].max()))
        base = m.body('base_link').id; self.base_xy = d.xpos[base, :2].copy(); self.forward = -d.xmat[base].reshape(3, 3)[:2, 0] if False else None
        sh = {s: m.body(f'{s}_arm_l1').id for s in 'LR'}
        self.shoulder_z = {s: float(d.xpos[b, 2]) for s, b in sh.items()}
        j1 = {s: m.joint(f'{s}_arm_j1').id for s in 'LR'}
        self.shoulder_axis_z = {s: float((d.xanchor[j1[s]])[2]) for s in 'LR'}


# ---------------------------------------------------------------------------------------------------------------- analysis
def analyse(cap, task=TASK, out=None, K=None, orient='auto', seed=0, quiet=False):
    rng = np.random.default_rng(seed); K = load_K()[0] if K is None else K
    Z = cap['depth']                                                            # (N, H, W) metres, 0 invalid
    valid = (Z > 0).sum(0); zmed = np.where(valid >= max(1, Z.shape[0]//2), np.median(np.where(Z > 0, Z, np.nan), 0), 0.); zmed = np.nan_to_num(zmed)
    neck = [float(x) for x in cap['head_q']]
    sc = Scene(task, neck)
    # ---- 1 table plane in the camera frame
    Pc, vu = cam_points(zmed, K)
    up_c = sc.T_wc[:3, :3].T@np.array([0, 0, 1.])                              # the scene's up in this camera frame (prior for the search)
    near = Pc[:, 2] < 2.0; Pn = Pc[near]
    n_c, c_c, inl = fit_plane(Pn, rng, up_hint=up_c)
    h, dep, roll = plane_view(n_c, c_c)
    ns, cs = world_to_cam(sc.T_wc, np.array([0, 0, 1.]), np.array([sc.T_wc[0, 3], sc.T_wc[1, 3], sc.z_table]))
    h_s, dep_s, roll_s = plane_view(ns, cs)
    dh = h-h_s
    # residual / temporal noise on the table, as disparity std (f B = fx x baseline)
    fB = K[0, 0]*load_K()[1]['baseline_m']
    Pin = Pn[inl]; zt = Pin[:, 2]; res = (Pin-c_c)@n_c
    vv, uu = vu[near][inl].T
    Zt = Z[:, vv, uu]; okt = (Zt > 0).all(0); tstd = Zt[:, okt].std(0) if Z.shape[0] > 2 else np.zeros(1)
    zt_ok = zt[okt] if len(tstd) == okt.sum() else zt
    noise = {'table_points': int(inl.sum()), 'plane_residual_mm_std': float(res.std()*1e3), 'temporal_std_mm_median': float(np.median(tstd)*1e3),
             'mean_depth_m': float(zt.mean()), 'plane_residual_disparity_px_std': float(np.std(res*fB/zt**2)),
             'temporal_disparity_px_median': float(np.median(tstd*fB/zt_ok**2)) if len(tstd) > 1 else None,
             'fill_rate_frame': float((Z > 0).mean()), 'model_assumed_px': {'white': EH.NOISE['white_px'], 'corr': EH.NOISE['corr_px']}}
    # ---- camera orientation. 'imu' (default with IMU data): pitch / roll from the ZED's own gravity (accelerometer, expressed in the
    # camera's image frame by the ZED's factory IMU-camera calibration; 11-12: |a| 9.79, agrees with the kinematics to 0.14 deg pitch),
    # yaw from the kinematics. 'table': the table assumed level. 'fk': the kinematics as is.
    up_imu = None
    if 'imu_acc' in cap and len(cap['imu_acc']) >= 10:
        g = np.mean(cap['imu_acc'], 0); up_imu = g/np.linalg.norm(g)
    if orient == 'auto': orient = 'imu' if up_imu is not None else 'fk'
    if orient == 'imu' and up_imu is None: raise SystemExit('orient imu: the capture has no IMU samples')
    R_corr = {'imu': lambda: correction(up_imu, up_c), 'table': lambda: correction(n_c, ns), 'fk': lambda: np.eye(3)}[orient]()
    T_cal = sc.T_wc.copy(); T_cal[:3, :3] = sc.T_wc[:3, :3]@R_corr          # R_corr a = b (a measured up, b the kinematics' up)
    # table plane in the robot frame (= scene world) and its height where the holders are (what the hands meet)
    Pw = Pn[inl]@T_cal[:3, :3].T+T_cal[:3, 3]; Pw_all = Pn@T_cal[:3, :3].T+T_cal[:3, 3]
    A = np.c_[Pw[:, :2], np.ones(len(Pw))]; pl = np.linalg.lstsq(A, Pw[:, 2], rcond=None)[0]   # z = a x + b y + c
    M = EH.Model(task)
    z_at = {nm: float(pl[0]*M.c[nm][0]+pl[1]*M.c[nm][1]+pl[2]) for nm in EH.HOLDERS}
    dz = float(np.mean([z_at[nm]-sc.z_table for nm in EH.HOLDERS]))       # < 0: the real table is lower under the holders (robot frame)
    slope = {'along_robot_forward_deg': float(math.degrees(math.atan(-pl[0]))), 'along_robot_left_deg': float(math.degrees(math.atan(-pl[1])))}
    T_est = T_cal.copy(); T_est[2, 3] -= dz                                 # the estimate's frame: the real table at the scene's table height
    h_all = Pw_all[:, 2]-(A_all := np.c_[Pw_all[:, :2], np.ones(len(Pw_all))])@pl
    # ---- 2 near edge (the robot looks along -x: the table's near edge is its +x side); bins hidden by the arms are dropped
    edge = near_edge(Pw, vu[near][inl], zmed.shape, zimg=zmed)
    edge_sim = sc.table_x[1]
    view = lambda u: plane_view(u, np.zeros(3)-u)[1:]                       # (depression, roll) of the optical axis for an 'up' vector
    grav = {'fk': dict(zip(('depression_deg', 'roll_deg'), view(up_c)))}
    if up_imu is not None:
        grav['imu'] = dict(zip(('depression_deg', 'roll_deg'), view(up_imu)))
        grav['head_kinematics_error_deg'] = {k: grav['imu'][k]-grav['fk'][k] for k in grav['fk']}
        grav['table_tilt_vs_gravity_deg'] = float(math.degrees(math.acos(np.clip(abs(n_c@up_imu), -1, 1))))
    # ---- 4 holder / tube estimate (the table plane searched where it is in the estimate's frame)
    z_tab_meas = float(np.median(Pw[:, 2]-dz))
    t0 = time.time(); est = EH.estimate(zmed, K_for_eh(K), T_est, M, np.random.default_rng(seed)); t_est = time.time()-t0
    rep = {'capture': {k: (cap[k].tolist() if hasattr(cap[k], 'tolist') else cap[k]) for k in ('head_q', 'head_q_std', 'arm_q') if k in cap},
           'frames': int(Z.shape[0]),
           'camera_vs_table': {'real': {'height_m': h, 'depression_deg': dep, 'roll_deg': roll},
                               'scene_at_measured_neck': {'height_m': h_s, 'depression_deg': dep_s, 'roll_deg': roll_s},
                               'dh_m': dh, 'd_depression_deg': dep-dep_s, 'd_roll_deg': roll-roll_s},
           'orientation_source': orient, 'camera_vs_gravity': grav,
           'robot_vs_table': {'table_z_at_holders_real_m': z_at, 'table_z_scene_m': sc.z_table, 'dz_table_m': dz, 'table_slope': slope,
                              'shoulder_axis_above_table_scene_m': {s_: v-sc.z_table for s_, v in sc.shoulder_axis_z.items()},
                              'shoulder_axis_above_table_real_m': {s_: v-sc.z_table-dz for s_, v in sc.shoulder_axis_z.items()},
                              'recommended_base_z_m': -dz,
                              'note': 'the table height under the holders in the robot frame (camera pose: kinematics position, orientation from '
                                      '`orientation_source`). recommended_base_z > 0: the real robot sits higher above the table than in the scene; '
                                      'rebuild the task with --base-z (tracker/build_demo_task.py; README "Open items" 1) or lower the Lift by it.'},
           'near_edge': {'real_x_m': edge.get('x0'), 'real_yaw_deg': edge.get('yaw_deg'), 'scene_x_m': edge_sim,
                         'dx_m (real - scene)': (edge['x0']-edge_sim) if edge.get('x0') is not None else None, **{k: v for k, v in edge.items() if k not in ('x0', 'yaw_deg')}},
           'depth_noise': noise, 'K_opencv': K.tolist(), 'T_wc_fk': sc.T_wc.tolist(), 'T_wc_corrected': T_cal.tolist(), 'T_wc_estimate': T_est.tolist(),
           'table_z_in_corrected_frame_m': z_tab_meas, 'scene_table_z_m': sc.z_table,
           'estimate': est, 'estimate_s': t_est}
    # ---- plausibility: never hand a wrong table / holder fit to the runner
    warn, fatal = [], []
    dn = np.abs(np.asarray(neck)-np.asarray(EH.NECK)).max()
    if dn > .03: warn.append(f'neck {np.round(neck, 3).tolist()} is {dn:.3f} rad from the calibrated pose {EH.NECK} (the estimator error model the '
                             f'student was trained with assumes that pose): move the head (deploy/hw/run_head_pose.sh)')
    tilt = math.degrees(math.acos(np.clip(abs(n_c@ns), -1, 1)))
    if tilt > 6: fatal.append(f'the fitted plane is {tilt:.1f} deg from the scene table: not the table (is the table in view?)')
    if abs(dh) > .12: fatal.append(f'camera height vs table differs by {dh*100:+.1f} cm from the scene: implausible, check the head pose / table')
    if inl.sum() < 5000: fatal.append(f'only {int(inl.sum())} table points')
    if up_imu is not None and max(abs(v) for v in grav['head_kinematics_error_deg'].values()) > 1.:
        warn.append(f"IMU vs kinematics camera tilt differ by {grav['head_kinematics_error_deg']} deg: check the neck / mount (IMU used)")
    for nm in ('stand', 'rack'):
        if float(est[nm].get('score') or 0) <= .005: fatal.append(f'{nm} not found (score {est[nm].get("score")})')
    if not (est.get('tube_fit') or {}).get('hole'): fatal.append('tube / pick hole not found')
    if not edge.get('visible'): warn.append('the near table edge is not visible (x is only a bound)')
    rep['warnings'], rep['fatal'] = warn, fatal
    if up_imu is not None:
        g = np.mean(cap['imu_acc'], 0); rep['imu'] = {'acc_mean_camera_frame': g.tolist(), 'acc_norm': float(np.linalg.norm(g)), 'samples': int(len(cap['imu_acc']))}
    if out is not None:
        out = Path(out); out.mkdir(parents=True, exist_ok=True)
        (out/'report.json').write_text(json.dumps(rep, indent=1, default=float))
        overlay(zmed, K, T_est, M, est, edge, out/'overlay.png', rgb=cap.get('rgb'), inliers=(vu[near][inl]))
        mp = out/'measurement.json'
        if fatal: mp.unlink(missing_ok=True)
        else:
            meas = measurement_from_estimate(est, task); meas['calib_report'] = str(out/'report.json'); meas['warnings'] = warn
            mp.write_text(json.dumps(meas, indent=1, default=float))
    if not quiet: summary(rep)
    return rep


def measurement_from_estimate(est, task):
    """the Measurement fields (deploy/student_core.Measurement) from an estimate, without loading the policy: as Measurement.from_estimate"""
    import mujoco
    m = S.load_model(task); r = np.load(Path(task)/'reference.npz'); qr = r['qpos_ref'][0]
    ar = int(m.jnt_qposadr[m.joint('right_object_joint').id]); al = int(m.jnt_qposadr[m.joint('left_object_joint').id])
    M_ = EH.Model.__new__(EH.Model); d = mujoco.MjData(m); d.qpos[:] = qr; mujoco.mj_forward(m, d)
    g = np.array([i for i in range(m.ngeom) if m.geom_bodyid[i] == 0 and (m.geom(i).name or '').startswith(EH.HOLDERS['stand'])])
    c = d.geom_xpos[g].mean(0); st = est['stand']; th = st['dth']; R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    p = qr[ar:ar+3].astype(float); pm = p.copy(); pm[:2] = R@(p[:2]-c[:2])+c[:2]+np.asarray(st['d'])
    hole = (est.get('tube_fit') or {}).get('hole')
    left = (np.asarray(est['tube'])-qr[al:al+3]).tolist()+[0.] if 'tube' in est else None
    return {'stand': [st['d'][0], st['d'][1], th], 'rack': [est['rack']['d'][0], est['rack']['d'][1], est['rack']['dth']],
            'obj_right': (pm-p).tolist()+[th], 'obj_left': left, 'pick_hole': hole, 'place_hole': hole,
            'scores': {'stand': est['stand'].get('score'), 'rack': est['rack'].get('score')}, 'tube_points': (est.get('tube_fit') or {}).get('n')}


def near_edge(Pw, vu, shape, zimg=None, bin_m=.02):
    """the table's +x boundary (toward the robot): per y-bin the 99th-percentile x of the table points, a robust line x = x0 + b y.
    A bin counts only if its boundary is a real edge: in the image, just below the boundary pixels (toward the robot) nothing is closer
    to the camera than the table (the arms / hands hide the near part of the table; beyond a real edge the depth jumps AWAY to the floor,
    or there is none), and the boundary is not on the image
    border. 'visible' needs >= 5 such bins; x0 is then the edge, else None."""
    y = Pw[:, 1]; x = Pw[:, 0]; bins = np.arange(-.45, .45+1e-9, bin_m); xs, ys, why = [], [], {'border': 0, 'occluded': 0, 'no_floor': 0}
    H, W = shape
    for lo in bins[:-1]:
        s = (y >= lo) & (y < lo+bin_m)
        if s.sum() < 30: continue
        q = np.percentile(x[s], 99)
        top = s & (x >= q-.005); v, u = vu[top].T
        if float(((v >= H-6) | (u <= 5) | (u >= W-6)).mean()) >= .5: why['border'] += 1; continue
        if zimg is not None:   # image space: just below the boundary pixels (toward the robot), is something CLOSER than the table?
            zb = zimg[v, u]; vs = np.clip(v[:, None]+np.arange(3, 16)[None], 0, H-1); zn = zimg[vs, u[:, None]]
            closer = (zn > 0) & (zn < zb[:, None]-.03)
            if closer.any(1).mean() > .3: why['occluded'] += 1; continue
        xs.append(q); ys.append(lo+bin_m/2)
    if len(xs) < 5: return {'x0': None, 'yaw_deg': None, 'visible': False, 'bins': len(xs), 'dropped_bins': why}
    xs, ys = np.array(xs), np.array(ys); keep = np.ones(len(xs), bool)
    for _ in range(3):
        A = np.c_[np.ones(keep.sum()), ys[keep]]; coef = np.linalg.lstsq(A, xs[keep], rcond=None)[0]; r = xs-(coef[0]+coef[1]*ys)
        keep = np.abs(r) < max(.004, 2.5*np.std(r[keep]))
    return {'x0': float(coef[0]), 'yaw_deg': float(math.degrees(math.atan(coef[1]))), 'visible': True, 'bins': int(keep.sum()), 'dropped_bins': why,
            'fit_rms_mm': float(np.std(r[keep])*1e3), 'y_span_m': [float(ys[keep].min()), float(ys[keep].max())]}


def overlay(z, K, T_wc, M, est, edge, path, rgb=None, inliers=None):
    from PIL import Image, ImageDraw
    zz = np.clip((z-.3)/1.2, 0, 1); im = (255*np.stack([zz, 1-np.abs(zz-.5)*2, 1-zz], -1)).astype(np.uint8); im[z <= 0] = 0
    if inliers is not None: v, u = inliers.T; im[v, u] = (im[v, u]*.5+np.array([0, 0, 120])).astype(np.uint8)
    img = Image.fromarray(im); dr = ImageDraw.Draw(img); Ti = np.linalg.inv(T_wc)
    def proj(X):
        Xc = X@Ti[:3, :3].T+Ti[:3, 3]; ok = Xc[:, 2] > .05; return np.stack([K[0, 0]*Xc[ok, 0]/Xc[ok, 2]+K[0, 2], K[1, 1]*Xc[ok, 1]/Xc[ok, 2]+K[1, 2]], 1)
    for nm in EH.HOLDERS:
        P2 = M.maps[nm]['P'][::20]; H2 = M.maps[nm]['h'][::20]
        for (dd, th), col in (((np.zeros(2), 0.), (255, 60, 60)), ((np.asarray(est[nm]['d']), est[nm]['dth']), (60, 255, 60))):
            X = (np.c_[P2, np.zeros(len(P2))]@EH._rz(th).T)+M.c[nm]+np.r_[dd, 0.]; X[:, 2] = M.z_table+H2
            for u_, v_ in proj(X): dr.point((u_, v_), fill=col)
    if edge.get('x0') is not None:
        ys = np.linspace(-.45, .45, 50); X = np.c_[edge['x0']+np.tan(math.radians(edge['yaw_deg']))*ys, ys, np.full(50, M.z_table)]
        P2 = proj(X); dr.line([tuple(p) for p in P2], fill=(255, 230, 0), width=2)
    if 'tube' in est:
        a = np.linspace(0, 2*np.pi, 40); t = est['tube']; X = np.c_[t[0]+M.tube_r*np.cos(a), t[1]+M.tube_r*np.sin(a), np.full(40, t[2]+M.tube_top)]
        dr.line([tuple(p) for p in proj(X)], fill=(60, 255, 60), width=2)
    dr.rectangle([0, 0, 960, 16], fill=(0, 0, 0))
    dr.text((4, 2), 'red: nominal holders   green: estimate   yellow: near table edge   blue tint: table plane inliers', fill=(255, 255, 255))
    tiles = [np.asarray(img)]
    if rgb is not None and np.asarray(rgb).shape[:2] == z.shape: tiles.append(np.asarray(rgb, np.uint8))
    Image.fromarray(np.concatenate(tiles, 1)).save(path)


def summary(rep):
    c = rep['camera_vs_table']; r, s = c['real'], c['scene_at_measured_neck']
    print(f"camera above table: real {r['height_m']*100:.1f} cm, scene {s['height_m']*100:.1f} cm  -> dh {c['dh_m']*100:+.1f} cm")
    print(f"depression: real {r['depression_deg']:.2f} deg, scene {s['depression_deg']:.2f} deg ({c['d_depression_deg']:+.2f}); roll real {r['roll_deg']:+.2f}, scene {s['roll_deg']:+.2f} ({c['d_roll_deg']:+.2f})")
    g = rep.get('camera_vs_gravity', {})
    if 'imu' in g: print(f"camera vs gravity: IMU {g['imu']['depression_deg']:.2f} deg down, roll {g['imu']['roll_deg']:+.2f}; kinematics {g['fk']['depression_deg']:.2f}, {g['fk']['roll_deg']:+.2f}; table tilted {g['table_tilt_vs_gravity_deg']:.2f} deg vs gravity")
    rt = rep['robot_vs_table']
    print(f"table under the holders (robot frame): {np.round(list(rt['table_z_at_holders_real_m'].values()), 4)} m vs scene {rt['table_z_scene_m']:.3f} m; slope {({k: round(v, 2) for k, v in rt['table_slope'].items()})}")
    print('shoulder axis above table: scene', {k: round(v, 3) for k, v in rt['shoulder_axis_above_table_scene_m'].items()}, 'real', {k: round(v, 3) for k, v in rt['shoulder_axis_above_table_real_m'].items()},
          f"-> recommended --base-z {rt['recommended_base_z_m']*100:+.1f} cm")
    e = rep['near_edge']
    print(f"near edge: real x {e['real_x_m']}, yaw {e['real_yaw_deg']}, scene x {e['scene_x_m']:.3f}, visible {e.get('visible')}")
    n = rep['depth_noise']; print(f"table noise: plane residual {n['plane_residual_mm_std']:.2f} mm ({n['plane_residual_disparity_px_std']:.3f} px), temporal {n['temporal_std_mm_median']:.2f} mm, at {n['mean_depth_m']:.2f} m")
    est = rep['estimate']
    print(f"estimate: stand d {np.round(np.array(est['stand']['d'])*1e3, 1)} mm, yaw {math.degrees(est['stand']['dth']):+.2f} deg (score {est['stand'].get('score', 0):.3f}); "
          f"rack d {np.round(np.array(est['rack']['d'])*1e3, 1)} mm, yaw {math.degrees(est['rack']['dth']):+.2f} deg (score {est['rack'].get('score', 0):.3f}); "
          f"tube hole {est.get('tube_fit', {}).get('hole')}  ({rep['estimate_s']:.1f} s)")
    for w in rep.get('warnings', []): print('WARNING:', w)
    for f in rep.get('fatal', []): print('NOT USABLE:', f)
    if rep.get('fatal'): print('-> no measurement.json written')


# ---------------------------------------------------------------------------------------------------------------- selftest
def selftest(task=TASK, out=None):
    """A synthetic capture rendered from the scene with KNOWN errors: the head 3 cm higher (= robot vs table), the neck pitched 0.4 deg,
    holders moved; stereo noise on. analyse() must recover them."""
    import mujoco
    neck = EH.NECK; dz, dpitch = .03, math.radians(.4); K = load_K()[0]
    m_true = EH.build_model(task, neck=(neck[0], neck[1], neck[2]+dpitch))
    m_true.body_pos[m_true.body('head_l1').id, 2] += dz                       # = a world-z shift of the camera (checked: 0, 0, 30 mm)
    d = mujoco.MjData(m_true); M = EH.Model(task)
    sample = {'stand': [.012, -.018, math.radians(4.)], 'rack': [-.02, .015, math.radians(-3.)], 'hole': 'r0c2', 'pip_slack': [0, 0, 0], 'tube_slack': [0, 0, 0]}
    M.place(m_true, d, sample); mujoco.mj_forward(m_true, d)
    W_, H_ = 960, 600; m_true.vis.global_.offwidth = W_; m_true.vis.global_.offheight = H_
    cid = m_true.camera('ego').id; m_true.cam_fovy[cid] = math.degrees(2*math.atan(H_/2/K[1, 1]))
    r = mujoco.Renderer(m_true, H_, W_); o = mujoco.MjvOption(); o.geomgroup[:] = [1, 1, 1, 1, 0, 0]
    r.update_scene(d, camera='ego', scene_option=o); r.enable_depth_rendering(); z = r.render().copy(); r.disable_depth_rendering()
    # MuJoCo renders a centred principal point with fy = fx: re-express in the real K by resampling is overkill here; use that K
    f = H_/2/math.tan(math.radians(m_true.cam_fovy[cid])/2); Ks = np.array([[f, 0, W_/2-.5], [0, f, H_/2-.5], [0, 0, 1.]])
    frames = np.stack([EH.stereo_noise(z, K_for_eh(Ks), np.random.default_rng(i)) for i in range(6)])
    T_true = EH.cam_pose(m_true, d)
    up_true = T_true[:3, :3].T@np.array([0, 0, 1.])                          # the ZED IMU's specific force, camera (image) frame
    imu = 9.81*up_true[None]+np.random.default_rng(1).normal(0, .03, (200, 3))
    cap = {'depth': frames.astype(np.float32), 'head_q': np.array(neck), 'head_q_std': np.zeros(3), 'arm_q': np.zeros(14), 'imu_acc': imu}
    rep = analyse(cap, task, out, K=Ks)
    sc = Scene(task, neck); h_true = T_true[2, 3]-sc.z_table; h_nom = sc.T_wc[2, 3]-sc.z_table
    dep = lambda T: math.degrees(math.asin(-T[2, 2]))                         # optical axis (OpenCV z) below the horizontal
    dep_true = dep(T_true)-dep(sc.T_wc)
    est = rep['estimate']; c = rep['camera_vs_table']
    checks = {'dh_cm (true %.2f)' % ((h_true-h_nom)*100): c['dh_m']*100,
              'd_depression_deg (true %.3f)' % dep_true: c['d_depression_deg'],
              'stand_err_mm': float(np.hypot(*(np.array(est['stand']['d'])-sample['stand'][:2]))*1e3), 'stand_yaw_err_deg': math.degrees(est['stand']['dth']-sample['stand'][2]),
              'rack_err_mm': float(np.hypot(*(np.array(est['rack']['d'])-sample['rack'][:2]))*1e3), 'rack_yaw_err_deg': math.degrees(est['rack']['dth']-sample['rack'][2]),
              'hole': est.get('tube_fit', {}).get('hole'), 'recommended_base_z_cm (true 3.00)': rep['robot_vs_table']['recommended_base_z_m']*100,
              'edge_x (scene 0.517)': rep['near_edge']['real_x_m']}
    print('SELFTEST', json.dumps(checks, indent=1))
    ok = abs(c['dh_m']-(h_true-h_nom)) < .004 and abs(c['d_depression_deg']-dep_true) < .15 and checks['stand_err_mm'] < 6 and checks['rack_err_mm'] < 6 \
        and abs(checks['stand_yaw_err_deg']) < 2 and abs(checks['rack_yaw_err_deg']) < 1 and checks['hole'] == 'r0c2' \
        and abs(rep['robot_vs_table']['recommended_base_z_m']-.03) < .004 and rep['near_edge']['real_x_m'] is not None and abs(rep['near_edge']['real_x_m']-.517) < .01
    print('SELFTEST', 'OK' if ok else 'FAILED'); return 0 if ok else 1


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); sub = p.add_subparsers(dest='cmd', required=True)
    a1 = sub.add_parser('analyse'); a1.add_argument('capture'); a1.add_argument('--task', default=str(TASK)); a1.add_argument('--out', default=None)
    a1.add_argument('--orient', choices=('auto', 'imu', 'table', 'fk'), default='auto', help='camera orientation source (auto: imu if captured)')
    a2 = sub.add_parser('selftest'); a2.add_argument('--task', default=str(TASK)); a2.add_argument('--out', default=None)
    a = p.parse_args()
    if a.cmd == 'selftest': return selftest(a.task, a.out)
    z = dict(np.load(a.capture, allow_pickle=True)); out = a.out or str(Path(a.capture).with_suffix(''))+'_calib'
    analyse(z, a.task, out, orient=a.orient); print('wrote', out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
