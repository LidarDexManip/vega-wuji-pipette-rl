"""Two-camera extrinsic calibration from a rigid target moved to several placements (used by dual_cam_view.py's Calibrate mode).
Targets (both rigid, planar, known geometry):
  AprilTag   one tag, pupil_apriltags (default family tagStandard41h12); tag size = edge of the detection square (for 41h12 the inner
             white square, 5 of the 9 cells); corners in pupil's order (ccw from bottom-left, image y down) = cv2 IPPE_SQUARE order.
  ChArUco    cv2.aruco CharucoBoard (perception/make_charuco.py prints the default 7 x 9, 25.4 mm, DICT_5X5_100 board).
Each camera: PnP of the target per frame. A placement becomes a sample when the target has been still in BOTH views for still_s
(pose spread < 1.5 mm / 0.3 deg), with the image points averaged over that window. Auto mode adds it if the target moved > min_move or
turned > min_rot from every earlier sample.
Solve: bundle adjustment over all samples - unknowns T_rs_zed + the target pose of each sample in the ZED frame - minimising the reprojection
of every target point in both images (soft-L1, px), started from the mean of the per-sample T_rs_tag . T_zed_tag^-1. Reported: RMS
reprojection per camera, per-sample spread, leave-one-out change of T_rs_zed (the honest error bar), target scale implied by each
camera's depth (catches a wrong tag / square size or a rescaled print), and a ZED-depth vs RealSense-depth cloud check.
World frame = the target at the FIRST sample, z flipped (if needed) to point out of the table towards the cameras.
Convention: T_a_b maps points in frame b to frame a (T_rs_zed: ZED camera frame -> RealSense colour camera frame), metres."""
import time
from collections import deque
import numpy as np, cv2


def ang(R): return float(np.degrees(np.arccos(np.clip((np.trace(R)-1)/2, -1, 1))))


def rot_mean(Rs):
    U, _, Vt = np.linalg.svd(np.sum(Rs, 0)); D = np.diag([1, 1, np.sign(np.linalg.det(U@Vt))]); return U@D@Vt


def mk(R, t): T = np.eye(4); T[:3, :3] = R; T[:3, 3] = np.ravel(t); return T


def pnp(obj, img, K, dist, square=False):
    ok, rv, tv = cv2.solvePnP(obj, img, K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE if square else cv2.SOLVEPNP_IPPE)
    if not ok: return None
    rv, tv = cv2.solvePnPRefineLM(obj, img, K, dist, rv, tv)
    return mk(cv2.Rodrigues(rv)[0], tv)


class AprilTagTarget:
    def __init__(s, family='tagStandard41h12', size=0.0539, tag_id=-1):
        import pupil_apriltags as pa
        s.det = pa.Detector(families=family, nthreads=2, quad_decimate=1.0, refine_edges=1); s.family, s.size, s.tag_id = family, size, tag_id
        h = size/2; s.obj = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], np.float64); s.square = True
        s.center = np.zeros(3); s.outline = s.obj; s.axis_len = 1.5*size; s.name = f'AprilTag {family} {size*1e3:.1f} mm'

    def detect(s, gray):
        ds = [d for d in s.det.detect(gray) if d.decision_margin > 15 and (s.tag_id < 0 or d.tag_id == s.tag_id)]
        if not ds: return None
        d = min(ds, key=lambda d: d.tag_id)
        return np.arange(4)+4*d.tag_id, s.obj.copy(), np.asarray(d.corners, np.float64)

    def describe(s): return dict(type='apriltag', family=s.family, tag_size_m=s.size, tag_id=s.tag_id,
                                 note='tag size = edge of the detection square (tagStandard41h12: the inner white square, 5 of 9 cells)')


class CharucoTarget:
    def __init__(s, cols=7, rows=9, square=0.0254, marker=0.01905, dict_name='DICT_5X5_100'):
        s.board = cv2.aruco.CharucoBoard((cols, rows), square, marker, cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dict_name)))
        s.det = cv2.aruco.CharucoDetector(s.board); s.obj_all = np.asarray(s.board.getChessboardCorners(), np.float64).reshape(-1, 3)
        s.cfg = dict(type='charuco', cols=cols, rows=rows, square_m=square, marker_m=marker, dict=dict_name, opencv=cv2.__version__)
        s.square_len = square; s.square = False; s.center = np.array([cols*square/2, rows*square/2, 0.])
        s.outline = np.array([[0, 0, 0], [cols*square, 0, 0], [cols*square, rows*square, 0], [0, rows*square, 0]], np.float64)
        s.axis_len = 3*square; s.name = f'ChArUco {cols}x{rows} {square*1e3:.1f} mm {dict_name}'

    def detect(s, gray):
        cc, ci, _, _ = s.det.detectBoard(gray)
        if ci is None or len(ci) < 6: return None
        ids = ci.ravel().astype(int); o = np.argsort(ids); ids = ids[o]; obj = s.obj_all[ids]
        if np.linalg.svd(obj[:, :2]-obj[:, :2].mean(0), compute_uv=False)[1] < .5*s.square_len: return None   # (nearly) collinear corners
        return ids, obj, cc.reshape(-1, 2).astype(np.float64)[o]

    def describe(s): return s.cfg


def depth_scale_ratio(obj, img, depth_m, K):
    """Plane fit of the depth inside the target's image hull, image points cut onto that plane, pairwise distances vs the target model:
    median ratio (> 1: the real target is bigger than configured)."""
    if depth_m is None or len(img) < 4: return np.nan
    m = np.zeros(depth_m.shape, np.uint8); hull = cv2.convexHull(img.astype(np.float32)); c = hull.reshape(-1, 2).mean(0)
    cv2.fillConvexPoly(m, np.round(c+.9*(hull.reshape(-1, 2)-c)).astype(np.int32), 1)
    v, u = np.nonzero((m > 0) & (depth_m > .1) & (depth_m < 3.))
    if len(v) < 50: return np.nan
    Ki = np.linalg.inv(K); P = (Ki@np.stack([u, v, np.ones_like(u)]).astype(np.float64)).T*depth_m[v, u][:, None]
    for _ in range(3):
        c0 = P.mean(0); n = np.linalg.svd(P-c0, full_matrices=False)[2][2]; r = np.abs((P-c0)@n); P = P[r < max(3*np.median(r), 1e-3)]
    c0 = P.mean(0); n = np.linalg.svd(P-c0, full_matrices=False)[2][2]; d = n@c0
    rays = (Ki@np.c_[img, np.ones(len(img))].T).T; X = rays*(d/(rays@n))[:, None]
    i, j = np.triu_indices(len(img), 1); do = np.linalg.norm(obj[i]-obj[j], axis=1); k = do > 1e-6
    return float(np.median(np.linalg.norm(X[i]-X[j], axis=1)[k]/do[k]))


class Collector:
    def __init__(s, target, still_s=.6, min_move=.04, min_rot=12., auto=True):
        s.tg, s.still_s, s.min_move, s.min_rot, s.auto = target, still_s, min_move, min_rot, auto
        s.hist = {'rs': deque(), 'zed': deque()}; s.samples = []; s.msg = ''; s.last = {'rs': None, 'zed': None}

    def update(s, cam, t, det, K, dist):
        """Feed one frame's detection (or None). Returns the frame pose T_cam_target or None."""
        h = s.hist[cam]
        if det is None: h.clear(); s.last[cam] = None; return None
        ids, obj, img = det; T = pnp(obj, img, K, dist, s.tg.square)
        if T is None: h.clear(); s.last[cam] = None; return None
        if h:   # moved vs the start of the still window (pose only: ChArUco edge corners flicker in and out frame to frame)
            T0 = h[0][3]
            if np.linalg.norm(T[:3, 3]-T0[:3, 3]) > .002 or ang(T0[:3, :3].T@T[:3, :3]) > .5: h.clear()
        h.append((ids, obj, img, T, t))
        while h and t-h[0][4] > 2*s.still_s: h.popleft()
        s.last[cam] = (ids, obj, img, T); return T

    def progress(s, cam):
        h = s.hist[cam]; return 0. if len(h) < 2 else min(1., (h[-1][4]-h[0][4])/s.still_s)

    def ready(s): return all(s.progress(c) >= 1. and len(s.hist[c]) >= 6 for c in ('rs', 'zed'))

    def novelty(s, T_zed):
        if not s.samples: return np.inf, np.inf
        d = [(np.linalg.norm(T_zed[:3, 3]-x['zed']['T'][:3, 3]), ang(x['zed']['T'][:3, :3].T@T_zed[:3, :3])) for x in s.samples]
        return min(x[0] for x in d), min(x[1] for x in d)

    def try_add(s, Ks, dists, depths, manual=False):
        """Make a sample from the still window if ready (and new enough unless manual). Returns True if added."""
        if not s.ready(): return False
        smp = {}
        for c in ('rs', 'zed'):
            h = list(s.hist[c]); acc, objm = {}, {}
            for ids_f, obj_f, img_f, _, _ in h:
                for i, o, q in zip(ids_f, obj_f, img_f): acc.setdefault(int(i), []).append(q); objm[int(i)] = o
            keep = sorted(i for i, v in acc.items() if len(v) >= .7*len(h))   # points seen in >= 70 % of the still window, averaged
            if len(keep) < 4: return False
            ids = np.array(keep); obj = np.array([objm[i] for i in keep]); img = np.array([np.mean(acc[i], 0) for i in keep])
            T = pnp(obj, img, Ks[c], dists[c], s.tg.square)
            if T is None: return False
            smp[c] = dict(ids=ids.tolist(), obj=obj, img=img, T=T, scale=depth_scale_ratio(obj, img, depths.get(c), Ks[c]), n=len(h))
        dm, dr = s.novelty(smp['zed']['T'])
        if not manual and (dm < s.min_move and dr < s.min_rot):
            s.msg = f'same place as a sample ({dm*1e3:.0f} mm / {dr:.0f} deg): move the target > {s.min_move*1e3:.0f} mm or turn it > {s.min_rot:.0f} deg'; return False
        smp['t'] = time.time(); s.samples.append(smp); s.hist['rs'].clear(); s.hist['zed'].clear()
        s.msg = f'sample {len(s.samples)} added - move the target to a new place / angle (both cameras must see it)'; return True

    def quick(s):
        """Mean of the per-sample T_rs_zed and its spread (before the bundle adjustment)."""
        if not s.samples: return None
        Xs = np.array([x['rs']['T']@np.linalg.inv(x['zed']['T']) for x in s.samples]); R = rot_mean(Xs[:, :3, :3]); t = Xs[:, :3, 3].mean(0)
        return mk(R, t), max(ang(R.T@X[:3, :3]) for X in Xs), max(np.linalg.norm(X[:3, 3]-t) for X in Xs)


def _ba(samples, Ks, X0, Tz0):
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation as Ro

    def unpack(x):
        X = mk(Ro.from_rotvec(x[:3]).as_matrix(), x[3:6]); Tz = [mk(Ro.from_rotvec(x[6+6*k:9+6*k]).as_matrix(), x[9+6*k:12+6*k]) for k in range(len(samples))]
        return X, Tz

    def proj(K, T, P):
        Q = P@T[:3, :3].T+T[:3, 3]; q = Q@K.T; return q[:, :2]/q[:, 2:3]

    def fun(x):
        X, Tz = unpack(x); r = []
        for smp, T in zip(samples, Tz):
            r.append((proj(Ks['zed'], T, smp['zed']['obj'])-smp['zed']['img']).ravel()); r.append((proj(Ks['rs'], X@T, smp['rs']['obj'])-smp['rs']['img']).ravel())
        return np.concatenate(r)

    x0 = np.concatenate([Ro.from_matrix(X0[:3, :3]).as_rotvec(), X0[:3, 3]]+[np.r_[Ro.from_matrix(T[:3, :3]).as_rotvec(), T[:3, 3]] for T in Tz0])
    sol = least_squares(fun, x0, loss='soft_l1', f_scale=1., x_scale='jac'); X, Tz = unpack(sol.x)
    rz, rr = [], []
    for smp, T in zip(samples, Tz):
        rz.append(np.linalg.norm(proj(Ks['zed'], T, smp['zed']['obj'])-smp['zed']['img'], axis=1)); rr.append(np.linalg.norm(proj(Ks['rs'], X@T, smp['rs']['obj'])-smp['rs']['img'], axis=1))
    return X, Tz, rr, rz


def solve(samples, Ks):
    n = len(samples); assert n >= 1, 'no samples'
    Xs = [x['rs']['T']@np.linalg.inv(x['zed']['T']) for x in samples]; X0 = mk(rot_mean(np.array([X[:3, :3] for X in Xs])), np.mean([X[:3, 3] for X in Xs], 0))
    X, Tz, rr, rz = _ba(samples, Ks, X0, [x['zed']['T'] for x in samples])
    loo = []
    if n >= 3:
        for k in range(n):
            keep = [i for i in range(n) if i != k]; Xk = _ba([samples[i] for i in keep], Ks, X, [Tz[i] for i in keep])[0]
            loo.append((ang(X[:3, :3].T@Xk[:3, :3]), float(np.linalg.norm(X[:3, 3]-Xk[:3, 3]))))
    per = [dict(rot_dev_deg=ang(X[:3, :3].T@Xi[:3, :3]), trans_dev_mm=float(np.linalg.norm(Xi[:3, 3]-X[:3, 3])*1e3), rms_rs_px=float(np.sqrt(np.mean(a**2))),
                rms_zed_px=float(np.sqrt(np.mean(b**2))), n_pts_rs=len(a), n_pts_zed=len(b), depth_scale_rs=samples[i]['rs']['scale'], depth_scale_zed=samples[i]['zed']['scale'])
           for i, (Xi, a, b) in enumerate(zip(Xs, rr, rz))]
    T0 = Tz[0]; F = np.diag([1., -1., -1., 1.]) if np.linalg.inv(T0)[2, 3] < 0 else np.eye(4)   # world z towards the cameras (out of the table)
    T_zed_w = T0@F; T_w_zed = np.linalg.inv(T_zed_w); T_w_rs = T_w_zed@np.linalg.inv(X)
    allr, allz = np.concatenate(rr), np.concatenate(rz)
    return dict(T_rs_zed=X, T_zed_rs=np.linalg.inv(X), T_world_rs=T_w_rs, T_world_zed=T_w_zed, n_samples=n,
                rms_rs_px=float(np.sqrt(np.mean(allr**2))), rms_zed_px=float(np.sqrt(np.mean(allz**2))),
                loo_rot_max_deg=max([l[0] for l in loo], default=np.nan), loo_trans_max_mm=max([l[1] for l in loo], default=np.nan)*1e3,
                loo_rot_rms_deg=float(np.sqrt(np.mean([l[0]**2 for l in loo]))) if loo else np.nan,
                loo_trans_rms_mm=float(np.sqrt(np.mean([l[1]**2 for l in loo]))*1e3) if loo else np.nan,
                depth_scale_rs=float(np.nanmedian([p['depth_scale_rs'] for p in per])), depth_scale_zed=float(np.nanmedian([p['depth_scale_zed'] for p in per])),
                per_sample=per, T_zed_target=[T.tolist() for T in Tz])


def cloud_check(T_rs_zed, K_rs, dep_rs_m, K_z, dep_z_m):
    """ZED depth points moved into the RealSense frame vs RealSense depth at the same pixel: (median |dz| mm, median dz mm, % within 10 mm, n)."""
    if dep_rs_m is None or dep_z_m is None: return None
    v, u = np.nonzero((dep_z_m > .15) & (dep_z_m < 2.5)); v, u = v[::4], u[::4]
    P = (np.linalg.inv(K_z)@np.stack([u, v, np.ones_like(u)]).astype(np.float64)).T*dep_z_m[v, u][:, None]
    Pr = P@T_rs_zed[:3, :3].T+T_rs_zed[:3, 3]; q = Pr@K_rs.T; h, w = dep_rs_m.shape
    uu, vv = np.round(q[:, 0]/q[:, 2]).astype(int), np.round(q[:, 1]/q[:, 2]).astype(int); ok = (Pr[:, 2] > .1) & (uu >= 0) & (uu < w) & (vv >= 0) & (vv < h)
    zr = np.zeros(len(ok)); zr[ok] = dep_rs_m[vv[ok], uu[ok]]; ok &= zr > .1
    if ok.sum() < 100: return None
    dz = Pr[ok, 2]-zr[ok]; return float(np.median(np.abs(dz))*1e3), float(np.median(dz)*1e3), float(np.mean(np.abs(dz) < .01)*100), int(ok.sum())
