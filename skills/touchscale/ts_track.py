"""(12-18) Pipette 6D pose per head frame of a TouchScale work folder: a single-view port of skills/dual_rgbd/track_pip2.py (same terms, one
moving RGB-D camera; every pose is pipette -> head camera of that frame).
What differs from track_pip2.py:
 - one view; the table comes from plane.npz (ts_plane.py) per frame instead of a fixed world (priors: body centre above the table, axis
   within 60 deg of the table normal); the hand mask / hand depth from the fused hand (hand_cam.npz) projected with the camera matrix;
 - the blue samples are the parts that are blue on THIS pipette in the head video (checked by eye 12-18): plunger cap, eject button and the
   lower shaft (base, flare, flange, shaft, nose); the hook pad reads grey;
 - tracking starts at --init-frame (a frame where the pipette is clear of the stand and the second pipette standing in it) and runs
   backward to the first and forward to the last frame of the window; no Viterbi merge (one pass each way);
 - no colour-texture option;
 - --hook-cam: the roll from the side the hook is seen on. With one head view the score cannot tell a pose from its 180 deg roll (hook and
   eject button stick out on opposite sides of the top; b092291d: all four 90 deg roll alternatives within 10 % of each other) and the
   track turned the hook to the wrong side during the regrasp (frames ~152-160). The hook was seen pointing image-right wherever visible.
   cd WORK && .venv-rl-head/bin/python -I <repo>/skills/touchscale/ts_track.py pip_cam.npz --frames 108:222 --init-frame 118 --hook-cam 108:222:1,0,0"""
import argparse, sys, time
from pathlib import Path
import numpy as np, cv2, mujoco
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'dual_rgbd'))
import ts as T, pip_model as pm

p = argparse.ArgumentParser(); p.add_argument('out'); p.add_argument('--frames', default=''); p.add_argument('--init-frame', required=True, help='one frame, or several comma-separated: a full track (both ways) from each, merged per frame by a Viterbi over the candidates (unary = score, transition = rotation / 3 deg + position / 4 mm)'); p.add_argument('--radius', type=float, default=.17)
p.add_argument('--flip-every', type=int, default=10); p.add_argument('--w-t', type=float, default=1.); p.add_argument('--w-blue', type=float, default=1.); p.add_argument('--w-b2d', type=float, default=1.)
p.add_argument('--palm-max', type=float, default=.20); p.add_argument('--uv-gate', type=float, default=30., help='px: blue pixels this close to the projected model blue samples pull on them (track_pip2.py: 30)'); p.add_argument('--nfev', type=int, default=30); p.add_argument('--outer', type=int, default=2); p.add_argument('--tol', type=float, default=1e-4)
p.add_argument('--hook-cam', default='', help='"a:b:vx,vy,vz[;...]": on head frames a..b-1 the hook direction (pipette +x) has a positive component (cosine > 0.2, hinge) along this camera-frame vector. A single view cannot tell the roll from its 180 deg flip (hook and eject button stick out on opposite sides of the top); set it from the side the hook is SEEN on in the video')
p.add_argument('--blue-hsv', default='100,125,40,40', help='hue lo, hue hi, sat min, val min (OpenCV HSV) of the blue parts in the head video'); p.add_argument('--verbose', action='store_true'); a = p.parse_args()
BLUE = tuple(int(v) for v in a.blue_hsv.split(','))
HOOK = [(int(q.split(':')[0]), int(q.split(':')[1]), np.array([float(v) for v in q.split(':')[2].split(',')])/np.linalg.norm([float(v) for v in q.split(':')[2].split(',')])) for q in filter(None, a.hook_cam.split(';'))]
_sdf = pm.make_sdf_grid(skip_nozzle=True)


def sdf(X): return _sdf(X)


def sample_parts(n, seed, names):   # surface samples of the named display parts (object frame)
    m = mujoco.MjModel.from_xml_path(str(pm.TASK/'scene.xml')); d = mujoco.MjData(m); mujoco.mj_kinematics(m, d); ob = m.body('right_object').id; rng = np.random.default_rng(seed); Tr, A = [], []
    for g in range(m.ngeom):
        if m.geom_bodyid[g] != ob or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or m.geom_group[g] != 1 or m.geom(g).name not in names: continue
        mi = m.geom_dataid[g]; v = m.mesh_vert[m.mesh_vertadr[mi]:m.mesh_vertadr[mi]+m.mesh_vertnum[mi]]; f = m.mesh_face[m.mesh_faceadr[mi]:m.mesh_faceadr[mi]+m.mesh_facenum[mi]]
        R = np.zeros(9); mujoco.mju_quat2Mat(R, m.geom_quat[g]); v = v@R.reshape(3, 3).T+m.geom_pos[g]; t_ = v[f]; Tr.append(t_); A.append(.5*np.linalg.norm(np.cross(t_[:, 1]-t_[:, 0], t_[:, 2]-t_[:, 0]), axis=1))
    Tr = np.concatenate(Tr); A = np.concatenate(A); k = rng.choice(len(Tr), n, p=A/A.sum()); u = rng.random((n, 2)); fl = u.sum(1) > 1; u[fl] = 1-u[fl]
    return Tr[k, 0]+u[:, :1]*(Tr[k, 1]-Tr[k, 0])+u[:, 1:]*(Tr[k, 2]-Tr[k, 0])


P0, LAB = pm.sample(3500); keep = LAB != 2; PM = P0[keep]; NPM = len(PM)
PB = sample_parts(4000, 1, {'onilab_plunger_cap', 'onilab_eject_button', 'onilab_base', 'onilab_flare', 'onilab_flange', 'onilab_shaft', 'onilab_nose'})
TB = cKDTree(PB); PB2 = PB[::2]
print('object', pm.NAME, pm.TASK.name, '| model samples', NPM, '| blue samples', len(PB), flush=True)
H = dict(np.load(T.S/'hand_cam.npz')); PL = dict(np.load(T.S/'plane.npz')); HFR = [int(f) for f in H['frames']]
fr = [i for i in (HFR if not a.frames else range(*[int(q) for q in a.frames.split(':')])) if i in HFR]
NZ_Z = np.array([-.135, -.115, -.035, -.014]); NZ_R = np.array([.0028, .0030, .0044, .013])


def nozzle_dist(L):
    z = L[:, 2]; rad = np.hypot(L[:, 0]-pm.C_X, L[:, 1]); out = rad-np.interp(z, NZ_Z, NZ_R); out[(z < -.135) | (z > -.03)] = np.nan; return out


def T_of(x): M = np.eye(4); M[:3, :3] = Rot.from_rotvec(x[:3]).as_matrix(); M[:3, 3] = x[3:6]; return M


_BW = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1/3, 1/3, 1/3], [.5, .5, 0], [.5, 0, .5], [0, .5, .5], [2/3, 1/6, 1/6], [1/6, 2/3, 1/6], [1/6, 1/6, 2/3]])


def hand_mask_depth(V, dil=9, ker=5):
    uv, z = T.project(V); Wd, Hd = T.SIZE; mk = np.zeros((Hd, Wd), np.uint8); cv2.fillPoly(mk, list(np.round(uv[H['faces']]).astype(np.int32)), 1)
    X = np.einsum('kj,fjd->fkd', _BW, V[H['faces']]).reshape(-1, 3); uv, z = T.project(X); ui, vi = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
    ok = (ui >= 0) & (ui < Wd) & (vi >= 0) & (vi < Hd) & (z > .1); zb = np.full(Hd*Wd, np.inf, np.float32); np.minimum.at(zb, vi[ok]*Wd+ui[ok], z[ok].astype(np.float32))
    return cv2.dilate(mk, np.ones((dil, dil), np.uint8)) > 0, cv2.erode(zb.reshape(Hd, Wd), np.ones((ker, ker), np.uint8))


def observe(i):
    k = HFR.index(i); V = H['verts'][k]; J = H['joints'][k]; palm = J[[0, 5, 9, 13, 17]].mean(0); tree = cKDTree(V); fa = J[0]-J[9]; fa /= np.linalg.norm(fa)
    n_, d_ = PL['n'][k], PL['d'][k]; dm = T.depth(i); hm, hd = hand_mask_depth(V); hv = next((v_ for a0, b0, v_ in HOOK if a0 <= i < b0), None)
    hsv = cv2.cvtColor(T.frame(i), cv2.COLOR_BGR2HSV); bm = (hsv[..., 0] >= BLUE[0]) & (hsv[..., 0] <= BLUE[1]) & (hsv[..., 1] > BLUE[2]) & (hsv[..., 2] > BLUE[3])
    hand_px = hm & ~(dm < np.where(np.isfinite(hd), hd, 0.)-.018)
    P, v, u = T.backproject(dm, ~hand_px, stride=2); bl = bm[v, u]
    s = (np.linalg.norm(P-palm, axis=1) < a.radius) & (P@n_+d_ > .012)
    rel = P-J[0]; al = rel@fa; rad = np.linalg.norm(rel-al[:, None]*fa, axis=1); s &= ~((al > .02) | ((al > -.01) & (rad < .07)))   # the forearm
    P, bl = P[s], bl[s]; s = tree.query(P)[0] > .010; P, bl = P[s], bl[s]
    if len(P) > 4000: sub = np.linspace(0, len(P)-1, 4000).astype(int); P, bl = P[sub], bl[sub]
    bm &= ~hand_px; vb, ub = np.nonzero(bm & (dm > .1)); Pb = (np.linalg.inv(T.K)@np.stack([ub, vb, np.ones_like(ub)]).astype(float)).T*dm[vb, ub][:, None]
    sb = (np.linalg.norm(Pb-palm, axis=1) < .15) & (Pb@n_+d_ > .03); UVB = np.c_[ub[sb], vb[sb]].astype(float)
    if len(UVB) > 400: UVB = UVB[np.linspace(0, len(UVB)-1, 400).astype(int)]
    keep = np.zeros_like(bm); keep[vb[sb], ub[sb]] = True; DT = np.minimum(cv2.distanceTransform((~keep).astype(np.uint8), cv2.DIST_L2, 5), 40.)
    return (P, dm, bl, hm, UVB, DT, hd), palm, J, (n_, d_, hv)


def bil(img, uv):
    Hd, Wd = img.shape; u = np.clip(uv[:, 0], 0, Wd-1.001); v = np.clip(uv[:, 1], 0, Hd-1.001); u0, v0 = u.astype(int), v.astype(int); fu, fv = u-u0, v-v0
    return (img[v0, u0]*(1-fu)+img[v0, u0+1]*fu)*(1-fv)+(img[v0+1, u0]*(1-fu)+img[v0+1, u0+1]*fu)*fv


def zbuffer_visible(X, cell=3):
    uv, z = T.project(X); Wd, Hd = T.SIZE; ui, vi = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
    ok = np.flatnonzero((ui >= 0) & (ui < Wd) & (vi >= 0) & (vi < Hd) & (z > .1)); key = (vi[ok]//cell)*10000+ui[ok]//cell
    o = np.lexsort((z[ok], key)); idx, key = ok[o], key[o]; first = np.r_[True, key[1:] != key[:-1]]
    zf = z[idx][np.maximum.accumulate(np.where(first, np.arange(len(idx)), 0))]; return idx[z[idx] < zf+.006]


def blue_vis(Mx, hd):
    Xa = np.r_[PM, PB2]@Mx[:3, :3].T+Mx[:3, 3]; vi = zbuffer_visible(Xa); vi = vi[vi >= NPM]-NPM
    if not len(vi): return vi
    uv, z = T.project(PB2[vi]@Mx[:3, :3].T+Mx[:3, 3]); Wd, Hd = T.SIZE; ui, vv = np.clip(uv[:, 0].astype(int), 0, Wd-1), np.clip(uv[:, 1].astype(int), 0, Hd-1)
    return vi[z < hd[vv, ui]+.005]


def proj_res(dm, hm, Xv):
    uv, z = T.project(Xv); Wd, Hd = T.SIZE
    inside = (uv[:, 0] >= 1) & (uv[:, 0] <= Wd-2) & (uv[:, 1] >= 1) & (uv[:, 1] <= Hd-2) & (z > .05)
    ui, vi = np.clip(np.round(uv[:, 0]).astype(int), 0, Wd-1), np.clip(np.round(uv[:, 1]).astype(int), 0, Hd-1); do = dm[vi, ui]; inh = hm[vi, ui]
    diff = do-z; w = np.where(inh, 1./(1.+np.exp(-(diff+.012)/.003)), np.where(diff > 0, 1., .5))*(do > .1)*inside
    return w*np.clip(diff, -.03, .05)/.004


def priors(x, palm, pl):
    Mx = T_of(x); ctr = Mx[:3, :3]@pm.CTR+Mx[:3, 3]; ax = Mx[:3, 2]; rel = palm-ctr; dax = np.linalg.norm(rel-(rel@ax)*ax); n_, d_, hv = pl
    return np.r_[max(0., pm.PRI['z_ctr_min']-(ctr@n_+d_))/.002, max(0., dax-.06)/.003, max(0., np.linalg.norm(rel)-a.palm_max)/.003, max(0., pm.PRI['up_min']-ax@n_)/.05,
                 0. if hv is None else max(0., .2-Mx[:3, 0]@hv)/.005]


def make_res(obs, x_ref, xprev, palm, pl):
    T0 = T_of(x_ref); (Pw, dm, bl, hm, UVB, DT, hd) = obs; g = {}
    vb = blue_vis(T0, hd)
    if len(vb) and len(UVB): uvm, _ = T.project(PB2[vb]@T0[:3, :3].T+T0[:3, 3]); g['uv'] = UVB[cKDTree(uvm).query(UVB)[0] < a.uv_gate]
    else: g['uv'] = UVB[:0]
    loc = (Pw-T0[:3, 3])@T0[:3, :3]; sd = sdf(loc); g['p'] = Pw[np.abs(sd) < .015]; nd = nozzle_dist(loc); g['n'] = Pw[np.abs(np.nan_to_num(nd, nan=1.)) < .012]; g['b'] = Pw[bl & (np.abs(sd) < .03)]
    vis = zbuffer_visible(PM@T0[:3, :3].T+T0[:3, 3])

    def res(x):
        Mx = T_of(x); r = []
        if a.w_b2d > 0 and len(vb) > 5 and len(UVB) > 10:
            uvm, _ = T.project(PB2[vb]@Mx[:3, :3].T+Mx[:3, 3]); r.append(a.w_b2d*bil(DT, uvm)/3.*min(1., np.sqrt(150./len(vb))))
            if len(g['uv']): r.append(a.w_b2d*np.minimum(cKDTree(uvm).query(g['uv'])[0], a.uv_gate)/3.*min(1., np.sqrt(150./len(g['uv']))))
        if len(g['p']): r.append(sdf((g['p']-Mx[:3, 3])@Mx[:3, :3])/.003*min(1., np.sqrt(400./len(g['p']))))
        if len(g['n']): r.append(np.nan_to_num(nozzle_dist((g['n']-Mx[:3, 3])@Mx[:3, :3]), nan=.012)/.002*min(1., np.sqrt(150./len(g['n']))))
        if len(g['b']) > 5: r.append(a.w_blue*np.minimum(TB.query((g['b']-Mx[:3, 3])@Mx[:3, :3])[0], .03)/.004*min(1., np.sqrt(150./len(g['b']))))
        Xv = PM[vis]@Mx[:3, :3].T+Mx[:3, 3]; r.append(proj_res(dm, hm, Xv)*min(1., np.sqrt(300./max(len(Xv), 1))))
        r.append(priors(x, palm, pl))
        if xprev is not None: r.append(a.w_t*(x-xprev)*np.r_[np.full(3, 1/np.radians(3.)), np.full(3, 1/.004)])
        return np.concatenate(r)
    return res


def score(obs, x, palm, pl):
    Mx = T_of(x); (Pw, dm, bl, hm, UVB, DT, hd) = obs; s = 0.; vb = blue_vis(Mx, hd)
    if a.w_b2d > 0 and len(UVB) > 10:
        if len(vb) > 5:
            uvm, _ = T.project(PB2[vb]@Mx[:3, :3].T+Mx[:3, 3]); s += a.w_b2d*(np.sum(np.minimum(bil(DT, uvm), 15.)**2)/9.*min(1., 150./len(vb))+np.sum(np.minimum(cKDTree(uvm).query(UVB)[0], 15.)**2)/9.*min(1., 150./len(UVB)))
        else: s += a.w_b2d*2*150*25.
    loc = (Pw-Mx[:3, 3])@Mx[:3, :3]; dd = np.minimum(np.abs(sdf(loc)), np.abs(np.nan_to_num(nozzle_dist(loc), nan=1.)))
    s += np.sum(np.minimum(dd, .015)**2)/.003**2*min(1., 400./max(len(Pw), 1))
    if bl.sum() > 5: s += a.w_blue*np.sum(np.minimum(TB.query(loc[bl])[0], .015)**2)/.004**2*min(1., 150./bl.sum())
    Xv = PM[zbuffer_visible(PM@Mx[:3, :3].T+Mx[:3, 3])]@Mx[:3, :3].T+Mx[:3, 3]; r = proj_res(dm, hm, Xv); s += np.sum(np.minimum(r**2, 25.))*min(1., 300./max(len(Xv), 1))
    return s+np.sum(priors(x, palm, pl)**2)


def fit(obs, x0, xprev, palm, pl, nfev=None, outer=None):
    x = x0.copy()
    for _ in range(a.outer if outer is None else outer):
        x = least_squares(make_res(obs, x, xprev, palm, pl), x, loss='soft_l1', f_scale=1.5, max_nfev=a.nfev if nfev is None else nfev, ftol=a.tol, xtol=a.tol, x_scale=np.r_[np.full(3, .05), np.full(3, .005)]).x
    return x


def rolled(x, deg):
    R = Rot.from_rotvec(x[:3]); ctr = R.apply(pm.CTR)+x[3:]; Rf = R*Rot.from_euler('z', deg, degrees=True); return np.r_[Rf.as_rotvec(), ctr-Rf.apply(pm.CTR)]


def init_pose(obs, palm, pl):
    P = obs[0]; P = P[np.linalg.norm(P-palm, axis=1) < .14]; n_ = pl[0]; rng = np.random.default_rng(0); best = None
    for _ in range(600):
        p1, p2 = P[rng.choice(len(P), 2, replace=False)]; d = p2-p1; L = np.linalg.norm(d)
        if L < .04: continue
        d /= L
        if abs(d@n_) < .7: continue
        rel = P-p1; rad = np.linalg.norm(rel-np.outer(rel@d, d), axis=1); sc = np.sum(rad < .02)
        if best is None or sc > best[0]: best = (sc, p1, d)
    _, p1, d = best; inl = P[np.linalg.norm((P-p1)-np.outer((P-p1)@d, d), axis=1) < .02]
    c = inl.mean(0); d = np.linalg.svd(inl-c)[2][0]; d = d if d@n_ > 0 else -d; al = (inl-c)@d; top = c+al.max()*d
    Ra = Rot.align_vectors([d], [[0, 0, 1.]])[0]; best = None
    for roll in np.arange(0, 360, 15.):
        for dz in (-.024, -.012, 0., .012):
            R = Ra*Rot.from_euler('z', roll, degrees=True); x = fit(obs, np.r_[R.as_rotvec(), top+dz*d-R.apply(pm.TOP)], None, palm, pl, nfev=10, outer=1); sc = score(obs, x, palm, pl)
            if best is None or sc < best[1]: best = (x, sc, roll, dz)
    print('init: axis tilt to the table normal %.1f deg, %d inliers | best roll %.0f dz %.3f score %.0f' % (np.degrees(np.arccos(d@n_)), len(inl), best[2], best[3], best[1]), flush=True)
    return fit(obs, best[0], None, palm, pl, nfev=60, outer=3)


def track(order, x_start):
    X = {}; Sc = {}; xp = xpp = None; hist = []
    for k, i in enumerate(order):
        obs, palm, J, pl = observe(i)
        if xp is None:
            x = fit(obs, x_start if x_start is not None else init_pose(obs, palm, pl), None, palm, pl); sc = score(obs, x, palm, pl)
            for deg in (90, 180, 270):   # the start pose: also its roll alternatives
                xf = fit(obs, rolled(x, deg), None, palm, pl); sf = score(obs, xf, palm, pl)
                if sf < sc: print(f'start frame {i}: roll {deg} deg better ({sc:.0f} -> {sf:.0f})', flush=True); x, sc = xf, sf
        else:
            xg = xp if xpp is None else np.r_[(Rot.from_rotvec(xp[:3])*Rot.from_rotvec(.5*(Rot.from_rotvec(xpp[:3]).inv()*Rot.from_rotvec(xp[:3])).as_rotvec())).as_rotvec(), 1.5*xp[3:]-.5*xpp[3:]]
            x = fit(obs, xg, xp, palm, pl); sc = score(obs, x, palm, pl); ref = np.median(hist[-20:]) if len(hist) >= 5 else np.inf
            if sc > 1.35*ref:
                cands = [(x, sc)]; x2 = fit(obs, xp, None, palm, pl, nfev=40); cands.append((x2, score(obs, x2, palm, pl)))
                for deg in (90, 180, 270): x3 = fit(obs, rolled(x2, deg), None, palm, pl); cands.append((x3, score(obs, x3, palm, pl)))
                if min(c[1] for c in cands) > 2.*ref: x4 = init_pose(obs, palm, pl); cands.append((x4, score(obs, x4, palm, pl)))
                xb_, sb_ = min(cands, key=lambda c: c[1]); print(f'frame {i}: degraded (score {sc:.0f}, ref {ref:.0f}) -> best candidate {sb_:.0f} (#{[c[1] for c in cands].index(sb_)})', flush=True); x, sc = xb_, sb_
            elif a.flip_every and k % a.flip_every == 0:
                for deg in (90, 180, 270):
                    xf = fit(obs, rolled(x, deg), None, palm, pl); sf = score(obs, xf, palm, pl)
                    if sf < .85*sc: print(f'frame {i}: roll {deg} deg better (score {sc:.0f} -> {sf:.0f})', flush=True); x, sc = xf, sf
        X[i] = x; Sc[i] = sc; xpp, xp = xp, x; hist.append(sc)
        if k % 10 == 0 or a.verbose:
            up = T_of(x)[:3, 2]@pl[0]; print(f'frame {i}: score {sc:.0f} | tilt to the table normal {np.degrees(np.arccos(np.clip(up, -1, 1))):.1f} deg | pos {np.round(x[3:]*1e3, 0)} mm | {time.time()-t0:.0f} s', flush=True)
    return X, Sc


t0 = time.time(); INITS = [int(q) for q in a.init_frame.split(',')]; assert all(i in fr for i in INITS); TR = []
for i0 in INITS:
    Xf, Sf = track([i for i in fr if i >= i0], None); Xb, Sb = track([i for i in fr if i <= i0][::-1], Xf[i0]); TR.append(({**Xb, **Xf}, {**Sb, **Sf}))
C = np.array([[tr[0][i] for tr in TR] for i in fr]); U = np.array([[tr[1][i] for tr in TR] for i in fr]); nf, nc = U.shape


def trans(x0, x1): return np.degrees((Rot.from_rotvec(x0[:3]).inv()*Rot.from_rotvec(x1[:3])).magnitude())/3.+np.linalg.norm(x1[3:]-x0[3:])/.004


u = U/np.median(U)*25.; acc = u[0].copy(); bp = np.zeros((nf, nc), int)   # unary: the score scaled so that a median frame costs 25 (= 15 deg of jump)
for k in range(1, nf):
    tc = np.array([[acc[p_]+trans(C[k-1, p_], C[k, q_])**2/25. for p_ in range(nc)] for q_ in range(nc)]); bp[k] = tc.argmin(1); acc = tc.min(1)+u[k]
pick = np.zeros(nf, int); pick[-1] = int(acc.argmin())
for k in range(nf-1, 0, -1): pick[k-1] = bp[k, pick[k]]
X = C[np.arange(nf), pick]; Sc = U[np.arange(nf), pick]
for j in range(nc): print('track from frame', INITS[j], ': chosen on', int((pick == j).sum()), 'frames', flush=True)
if nc > 1:
    dr = [np.degrees((Rot.from_rotvec(C[k, 0, :3]).inv()*Rot.from_rotvec(C[k, 1, :3])).magnitude()) for k in range(nf)]; print('tracks 1 vs 2: rotation apart (deg) per frame every 6:', [f'{fr[k]}:{dr[k]:.0f}' for k in range(0, nf, 6)])
Q = Rot.from_rotvec(X[:, :3]).as_quat()   # smoothed copy (sigma 1 frame): quaternions with continuous sign
for k in range(1, nf): Q[k] *= np.sign(Q[k]@Q[k-1]) or 1.
from scipy.ndimage import gaussian_filter1d
Qs = gaussian_filter1d(Q, 1., axis=0, mode='nearest'); Qs /= np.linalg.norm(Qs, axis=1, keepdims=True); Xs = np.c_[Rot.from_quat(Qs).as_rotvec(), gaussian_filter1d(X[:, 3:], 1., axis=0, mode='nearest')]
np.savez_compressed(T.S/a.out, frames=np.array(fr), x=Xs, x_raw=X, score=Sc, cand=C, cand_score=U, pick=pick, inits=np.array(INITS), args=str(vars(a)),
                    note='x = rotvec + t: pipette (task right_object frame) -> head camera of the same frame, smoothed (sigma 1 frame); x_raw = the merged track; ts_track.py')
print('wrote', a.out, '| %.1f s/frame' % ((time.time()-t0)/len(fr)/len(INITS)))
