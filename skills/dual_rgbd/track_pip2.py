"""Object 6D pose in the world per RealSense frame from BOTH RGB-D views (v2 of track_pip.py). Written for the pipette; since 12-12 the object comes
from pip_model.py (the take's task scene): a round object such as the 50 mL tube has no nozzle term, no roll search and no roll checks - its pose is
kept roll-free (pip_model.pose_noroll) and its coloured part (the blue cap) plays the role of the pipette's blue parts.
Changes vs v1 (v1 lost the pipette at frames 330-480: it escaped below the table where every model point is 'occluded' and every gate empty,
cost 0, and roll flipped by 180 deg at chunk overlaps):
 - colour: blue pixels (hook top / button / ejector, HSV) carry a flag; blue observed points are pulled to the model's blue samples only
   (hook and ejector sit on opposite sides -> resolves the near-symmetric 180 deg roll)
 - projective depth term: outside the (dilated) WiLoR hand mask a depth mismatch is penalised in BOTH directions (nothing but the hand may
   occlude the pipette); inside the mask only free space is penalised (v1 rule)
 - hinge priors: body centre above the table, pipette axis within 6 cm of the palm
 - hypotheses (init grid, roll checks, fwd vs bwd) are compared with a gate-free truncated score: every observed point near the palm
   costs min(|d|, 15 mm)^2 (d = distance to body or nozzle), plus the two-sided projective term; an empty gate can no longer win
 - roll check every --flip-every frames: roll +90 / 180 / 270 deg about the axis, refit, keep the best score
 - --tex TEX.npz (EXPERIMENTAL, not used by run.sh; colour bands on the body): a per-camera learned Lab texture of the model surface
   (roll_colour.py --save-tex, tex_final.npz of a band take) adds a colour term to the fit (--w-col; texture points at colour edges / off
   the body colour, sampled from the blurred Lab image) and to the gate-free score (--w-cols). Without --tex nothing changes.
   Tested 12-12 on the three hardest chunks of the first band take, texture learned from other frames: the forward pass gets the roll
   right (wrong by > 30 deg on 1-3 of 96 frames instead of 29-86), but --w-col 1 pulls tilt / position off (tilt p50 2 deg instead of
   0.3), and with any weight, even score-only, the pose goes wrong where the hand covers most of the pipette (frames 617-635: 10 deg,
   20 mm; the model hook locks onto the thumb) and stays wrong. The band roll stage (roll_bands.sh) already fixes the roll after the
   tracker in 5 min, so this was left switched off.
 - --tol (ftol = xtol of every fit) and --reinit (when a degraded frame gets the full 72-fit re-init): run.sh passes --tol 1e-4 --reinit 2.0
   (12-12: track stage 51 -> 19 min on the band take, same glitch frames; see references/pipeline.md of the dual-rgbd-retarget skill).
   .venv-rl-head/bin/python track_pip2.py HAND.npz OUT.npz [--frames a:b] [--init-from PREV.npz]"""
import argparse, os, time
import numpy as np, cv2, mujoco
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull, cKDTree
from scipy.spatial.transform import Rotation as Rot
import dual as D, pip_model as pm

p = argparse.ArgumentParser(); p.add_argument('hand'); p.add_argument('out'); p.add_argument('--frames', default=''); p.add_argument('--radius', type=float, default=.17)
p.add_argument('--flip-every', type=int, default=10); p.add_argument('--w-t', type=float, default=1.); p.add_argument('--w-blue', type=float, default=1.); p.add_argument('--w-b2d', type=float, default=1.)
p.add_argument('--palm-max', type=float, default=.20, help='hinge: body centre within this distance (m) of the palm. Was .10 until 12-11: with the hand at the lower end of the body it dragged the model down the axis')
p.add_argument('--tex', default='', help='learned band texture (keys pts, rs, zed, wl): colour term in the fit and the score')
p.add_argument('--w-col', type=float, default=1., help='colour weight in the fit (0 = colour in the score only)'); p.add_argument('--w-cols', type=float, default=1., help='colour weight in the score')
p.add_argument('--col-k', type=int, default=300, help='colour points per camera in the fit')
p.add_argument('--no-bwd', action='store_true', help='forward pass only (x_bwd = x_fwd in the output)'); p.add_argument('--nfev', type=int, default=30); p.add_argument('--outer', type=int, default=2)
p.add_argument('--tol', type=float, default=1e-8, help='ftol = xtol of every fit. 1e-4: 38 %% of the residual evaluations of 1e-8 (scipy default), pose change p50 0.00 deg / 0.01 mm, max 1.0 deg / 1.0 mm (39 frames, 12-12)')
p.add_argument('--reinit', type=float, default=1.35, help='degraded frame: full re-init (72 short fits) only if every other candidate scores above this x the recent median. At 1.35 the 12-11 band take made 44 re-inits; 23 won, all by < 5 %% of the score')
p.add_argument('--sdf-grid', action='store_true', help='(12-15) the object distance from pip_model.make_sdf_grid (one solid on a 0.5 mm grid, cached) instead of the minimum over the convex pieces: with the 102 ONiLAB pieces the piece distance was 87 %% of the tracker time')
p.add_argument('--verbose', action='store_true'); a = p.parse_args()

# ---------------- model (pip_model.py: the take's object): signed distance + visible-surface samples
_sdf = pm.make_sdf_grid(skip_nozzle=True) if a.sdf_grid or os.environ.get('DUAL_SDF_GRID') == '1' else pm.make_sdf(skip_nozzle=True)   # (the env switch also reaches flipfix.py / roll_hmm.py / retrack_seg.py, which run this file's first part)
# pipette: convex pieces without the nozzle (it has its own radius-profile term below); a round object: analytic


def sdf(X): return _sdf(X)


P0, LAB = pm.sample(3500); keep = LAB != 2; PM, LM = P0[keep], LAB[keep]
PB, LB = pm.sample(9000, seed=1)
if pm.NAME == 'pipette':
    PB = PB[(LB == 1) & (PB[:, 2] < pm.Z_BB)]   # real pipette: plunger button is grey, not blue
    _hk = PB[:, 0] > 0; _key = np.round(PB[:, 0]/.002).astype(int)*1000+np.round(PB[:, 1]/.002).astype(int); _zt = {}
    for kk_, z_ in zip(_key[_hk], PB[_hk, 2]): _zt[kk_] = max(_zt.get(kk_, -1.), z_)
    PB = PB[~_hk | (PB[:, 2] >= np.array([_zt.get(kk_, 9.) for kk_ in _key])-.003)]   # hook: only its top surface is blue (teal strip)
else: PB = PB[LB == 1]   # the coloured part as the object file gives it (the tube: its blue cap)
TB = cKDTree(PB); PB2 = PB[::2]; NPM = len(PM)   # PB2: 2D blue term samples   # dense blue samples (local frame)
print('object', pm.NAME, '| convex pieces (no nozzle):', getattr(_sdf, 'pieces', 'analytic'), '| model samples', len(PM), '| blue samples', len(PB), flush=True)
COL = None   # optional colour term: per-camera Lab texture of the model surface + its informative points
if a.tex:
    _t = np.load(a.tex); COL = dict(P=_t['pts'].astype(np.float64), wl=float(_t['wl'])); _nb = cKDTree(COL['P']).query_ball_point(COL['P'], .006)
    for _c in ('rs', 'zed'):
        _T = _t[_c].astype(np.float64); _ok = np.isfinite(_T[:, 0]); _d = np.nan_to_num(np.linalg.norm(_T-np.nanmedian(_T, 0), axis=1))
        with np.errstate(all='ignore'): _e = np.nan_to_num(np.array([np.nanmax(np.linalg.norm(_T[n_]-_T[i_], axis=1)) if _ok[i_] else 0. for i_, n_ in enumerate(_nb)]))
        COL[_c] = (_T, np.flatnonzero(_ok & ((_d > 15.) | (_e > 20.))))   # informative = off the body's median colour, or at a colour edge (a neighbour within 6 mm differs)
    COL['N'] = pm.normals(COL['P'])
    print('colour term: texture', a.tex, '| informative points rs', len(COL['rs'][1]), 'zed', len(COL['zed'][1]), flush=True)
HJ = dict(np.load(a.hand)); HFR = list(HJ['frames'])
n = D.N['rs']; fr = [i for i in (range(n) if not a.frames else range(*[int(q) for q in a.frames.split(':')])) if i in HFR]
NZ_Z = np.array([-.135, -.115, -.035, -.014]); NZ_R = np.array([.0028, .0030, .0044, .013])   # nozzle radius profile (model), tip extended


def nozzle_dist(L):
    if not pm.HAS_NOZZLE: return np.full(len(L), np.nan)   # no nozzle on this object: the nozzle terms drop out
    z = L[:, 2]; rad = np.hypot(L[:, 0]-pm.C_X, L[:, 1]); out = rad-np.interp(z, NZ_Z, NZ_R); out[(z < -.135) | (z > -.03)] = np.nan; return out


def T_of(x): T = np.eye(4); T[:3, :3] = Rot.from_rotvec(x[:3]).as_matrix(); T[:3, 3] = x[3:6]; return T


WIL = {'rs': dict(np.load(D.S/'wilor_rs.npz')), 'zed': dict(np.load(D.S/'wilor_zed.npz'))}


def hand_mask(c, k, dil):
    Z = WIL[c]; Wd, Hd = D.SIZE[c]; P = Z['verts'][k]+Z['cam_t'][k]; f = float(Z['focal'])
    uv = np.stack([f*P[:, 0]/P[:, 2]+Wd/2., f*P[:, 1]/P[:, 2]+Hd/2.], 1); mk = np.zeros((Hd, Wd), np.uint8)
    cv2.fillPoly(mk, list(np.round(uv[Z['faces']]).astype(np.int32)), 1)
    return cv2.dilate(mk, np.ones((dil, dil), np.uint8)) > 0


BLUE_HSV = {'rs': (92, 104, 100, 90), 'zed': (100, 118, 150, 60)}   # hue lo/hi, sat min, val min: RS teal; ZED dark blue only (its white balance makes the grey body lavender)
for _c, _v in pm.OBJ.get('colour', {}).get('hsv', {}).items(): BLUE_HSV[_c] = tuple(_v)   # another object's coloured part (object.json)
for _c in BLUE_HSV:   # per-take override, e.g. DUAL_BLUE_RS=96,104,100,95 when colour bands are on the body: their printed green reads as teal (RS hue 88-95)
    if os.environ.get('DUAL_BLUE_'+_c.upper()): BLUE_HSV[_c] = tuple(int(v) for v in os.environ['DUAL_BLUE_'+_c.upper()].split(','))


def _blue_raw(c, k):
    h = cv2.cvtColor(D.frame(c, k), cv2.COLOR_BGR2HSV); lo, hi, sm, vm = BLUE_HSV[c]
    return (h[..., 0] >= lo) & (h[..., 0] <= hi) & (h[..., 1] > sm) & (h[..., 2] > vm)


_BG = {}; DROP_STATIC = bool(pm.OBJ.get('colour', {}).get('drop_static', False)); BLUE_IN_HAND = bool(pm.OBJ.get('colour', {}).get('in_hand', False))


def _static_blue(c):
    """background of the coloured part's own colour: pixels that are blue in more than half of 40 frames spread over the take, with their median
    depth there. (12-12 tube take: a blue tube rack stands behind the hand in the RealSense view, 9-13 cm from the palm and as high as the cap;
    its pixels pulled the model's cap over and tilted the tube by 25 deg.)"""
    if c not in _BG:
        ks = np.linspace(0, D.N[c]-1, 40).astype(int); B = np.array([_blue_raw(c, k) for k in ks]); st = B.mean(0) > .5; dmed = np.zeros(st.shape, np.float32)
        if st.any():
            Z = np.array([D.depth(c, k)[st] for k in ks], np.float32); Z[(Z < .1) | ~B[:, st]] = np.nan
            with np.errstate(all='ignore'): dmed[st] = np.nan_to_num(np.nanmedian(Z, 0), nan=0.)
        _BG[c] = (st, dmed)
    return _BG[c]


def blue_mask(c, k):
    bm = _blue_raw(c, k)
    if DROP_STATIC:   # a static blue pixel is dropped unless something is clearly (3 cm) in front of where that background usually is
        st, dmed = _static_blue(c); dm = D.depth(c, k); bm &= ~(st & ((dm < .1) | (dm > dmed-.03)))
    return bm


_BW = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1/3, 1/3, 1/3], [.5, .5, 0], [.5, 0, .5], [0, .5, .5], [2/3, 1/6, 1/6], [1/6, 2/3, 1/6], [1/6, 1/6, 2/3]])


def hand_depth(c, V, ker):
    """z-buffer depth (m) of the fused hand mesh in camera c (inf = no hand), from dense face samples + a min filter."""
    F = HJ['faces']; X = np.einsum('kj,fjd->fkd', _BW, V[F]).reshape(-1, 3); uv, z = D.project(c, X); Wd, Hd = D.SIZE[c]
    ui, vi = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int); ok = (ui >= 0) & (ui < Wd) & (vi >= 0) & (vi < Hd) & (z > .1)
    zb = np.full(Hd*Wd, np.inf, np.float32); np.minimum.at(zb, vi[ok]*Wd+ui[ok], z[ok].astype(np.float32))
    return cv2.erode(zb.reshape(Hd, Wd), np.ones((ker, ker), np.uint8))


class Obs(dict): pass   # per camera (points, depth, blue flags, hand mask, blue pixels, their distance map, hand depth); .col = per camera (blurred Lab image, hand pixels)


HFRONT = {'rs': .018, 'zed': .018}   # m in front of the fused hand surface for a pixel inside the hand silhouette to count as object
for _kv in filter(None, os.environ.get('DUAL_HAND_FRONT', '').split(',')): HFRONT[_kv.split(':')[0]] = float(_kv.split(':')[1])   # (12-17) e.g. "zed:1": no ZED pixel inside the hand silhouette counts - for a take whose fused hand sits 1-2 cm behind the ZED's view of it (20261217_152203: the palm's depth pulled the lower body over)


def observe(i):
    j, _ = D.zed_for_rs(i); k = HFR.index(i); V = HJ['verts'][k]; J = HJ['joints'][k]; palm = J[[0, 5, 9, 13, 17]].mean(0); tree = cKDTree(V); obs = Obs(); obs.col = {}
    fa = J[0]-J[9]; fa /= np.linalg.norm(fa)
    for c, kk, st, dil in (('rs', i, 2, 9), ('zed', j, 3, 13)):
        dm = D.depth(c, kk); hm = hand_mask(c, kk, dil); bm = blue_mask(c, kk); hd = hand_depth(c, V, 5 if c == 'rs' else 7)
        hand_px = hm & ~(dm < np.where(np.isfinite(hd), hd, 0.)-HFRONT[c])   # inside the hand silhouette: keep only what is clearly in front of the fused hand surface
        if BLUE_IN_HAND: hand_px &= ~bm   # ... and what has the coloured part's colour: skin is never blue (the tube's cap sits between the fingertips)
        Pw, v, u = D.backproject(c, dm, ~hand_px, stride=st); bl = bm[v, u]
        s = (np.linalg.norm(Pw-palm, axis=1) < a.radius) & (Pw[:, 2] > .012)
        rel = Pw-J[0]; al = rel@fa; rad = np.linalg.norm(rel-al[:, None]*fa, axis=1); s &= ~((al > .02) | ((al > -.01) & (rad < .07)))
        Pw, bl = Pw[s], bl[s]; s = tree.query(Pw)[0] > .010
        if BLUE_IN_HAND: s |= bl
        Pw, bl = Pw[s], bl[s]
        if len(Pw) > 4000: sub = np.linspace(0, len(Pw)-1, 4000).astype(int); Pw, bl = Pw[sub], bl[sub]   # speed: residuals are count-normalised
        s = np.ones(len(Pw), bool)
        bm &= ~hand_px; vb, ub = np.nonzero(bm & (dm > .1)); Pb = (np.linalg.inv(D.K[c])@np.stack([ub, vb, np.ones_like(ub)]).astype(float)).T*dm[vb, ub][:, None]
        Pb = Pb@D.T_wc[c][:3, :3].T+D.T_wc[c][:3, 3]; sb = (np.linalg.norm(Pb-palm, axis=1) < pm.PRI['blue_rad']) & (Pb[:, 2] > pm.PRI['blue_zmin']); UVB = np.c_[ub[sb], vb[sb]].astype(float)
        if len(UVB) > 400: UVB = UVB[np.linspace(0, len(UVB)-1, 400).astype(int)]
        keep = np.zeros_like(bm); keep[vb[sb], ub[sb]] = True; DT = np.minimum(cv2.distanceTransform((~keep).astype(np.uint8), cv2.DIST_L2, 5), 40.)
        obs[c] = (Pw[s], dm, bl[s], hm, UVB, DT, hd)
        if COL is not None:
            Lb = cv2.cvtColor(D.frame(c, kk).astype(np.float32)/255., cv2.COLOR_BGR2Lab); Lb[..., 0] *= COL['wl']; obs.col[c] = (cv2.GaussianBlur(Lb, (0, 0), 1.5 if c == 'rs' else 2.5), hand_px)
    return obs, palm, J


def bil(img, uv):
    Hd, Wd = img.shape; u = np.clip(uv[:, 0], 0, Wd-1.001); v = np.clip(uv[:, 1], 0, Hd-1.001); u0, v0 = u.astype(int), v.astype(int); fu, fv = u-u0, v-v0
    return (img[v0, u0]*(1-fu)+img[v0, u0+1]*fu)*(1-fv)+(img[v0+1, u0]*(1-fu)+img[v0+1, u0+1]*fu)*fv


def bil3(img, uv):
    Hd, Wd = img.shape[:2]; u = np.clip(uv[:, 0], 0, Wd-1.001); v = np.clip(uv[:, 1], 0, Hd-1.001); u0, v0 = u.astype(int), v.astype(int); fu, fv = (u-u0)[:, None], (v-v0)[:, None]
    return (img[v0, u0]*(1-fu)+img[v0, u0+1]*fu)*(1-fv)+(img[v0+1, u0]*(1-fu)+img[v0+1, u0+1]*fu)*fv


def col_vis(c, T, dm, hpx, k=0):
    """informative texture points usable in camera c at pose T: visible (z-buffer against the body), inside the image, nothing more than
    10 mm in front of them in the depth map, not on a hand pixel; at most k of them (0 = all)."""
    inf = COL[c][1]; Xa = np.r_[PM, COL['P'][inf]]@T[:3, :3].T+T[:3, 3]; vi = zbuffer_visible(c, Xa); vi = vi[vi >= NPM]
    vi = vi[pm.facing(COL['N'][inf[vi-NPM]], T, Xa[vi], D.T_wc[c][:3, 3])]   # (12-17) only faces turned to the camera
    if not len(vi): return inf[:0]
    uv, z = D.project(c, Xa[vi]); Wd, Hd = D.SIZE[c]; u, v = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
    ok = (u >= 1) & (u < Wd-1) & (v >= 1) & (v < Hd-1); vi, u, v, z = vi[ok], u[ok], v[ok], z[ok]; do = dm[v, u]
    vi = vi[~((do > .1) & (do < z-.010)) & ~hpx[v, u]]-NPM
    if k and len(vi) > k: vi = vi[np.linspace(0, len(vi)-1, k).astype(int)]
    return inf[vi]


def blue_vis(c, T, hd):
    """model blue samples (PB2) visible to camera c (z-buffer against the body, not behind the fused hand surface)."""
    Xa = np.r_[PM, PB2]@T[:3, :3].T+T[:3, 3]; vi = zbuffer_visible(c, Xa); vi = vi[vi >= NPM]-NPM
    if not len(vi): return vi
    uv, z = D.project(c, PB2[vi]@T[:3, :3].T+T[:3, 3]); Wd, Hd = D.SIZE[c]; ui, vv = np.clip(uv[:, 0].astype(int), 0, Wd-1), np.clip(uv[:, 1].astype(int), 0, Hd-1)
    return vi[z < hd[vv, ui]+.005]


def zbuffer_visible(c, Xw, cell=3):
    uv, z = D.project(c, Xw); Wd, Hd = D.SIZE[c]; ui, vi = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
    ok = np.flatnonzero((ui >= 0) & (ui < Wd) & (vi >= 0) & (vi < Hd) & (z > .1)); key = (vi[ok]//cell)*10000+ui[ok]//cell
    o = np.lexsort((z[ok], key)); idx, key = ok[o], key[o]; first = np.r_[True, key[1:] != key[:-1]]
    zf = z[idx][np.maximum.accumulate(np.where(first, np.arange(len(idx)), 0))]; return idx[z[idx] < zf+.006]


def proj_res(c, dm, hm, Xv):
    """two-sided outside the hand mask, free-space-only inside it (something in front there = the hand)."""
    uv, z = D.project(c, Xv); Wd, Hd = D.SIZE[c]
    inside = (uv[:, 0] >= 1) & (uv[:, 0] <= Wd-2) & (uv[:, 1] >= 1) & (uv[:, 1] <= Hd-2) & (z > .05)   # a model point outside the image has no observation (12-11: it was clamped
    ui, vi = np.clip(np.round(uv[:, 0]).astype(int), 0, Wd-1), np.clip(np.round(uv[:, 1]).astype(int), 0, Hd-1); do = dm[vi, ui]; inh = hm[vi, ui]   # to the border pixel, whose far depth pushed the model back into view)
    diff = do-z; w = np.where(inh, 1./(1.+np.exp(-(diff+.012)/.003)), np.where(diff > 0, 1., .5))*(do > .1)*inside
    return w*np.clip(diff, -.03, .05)/.004


def priors(x, palm):
    T = T_of(x); ctr = T[:3, :3]@pm.CTR+T[:3, 3]; ax = T[:3, 2]; rel = palm-ctr; dax = np.linalg.norm(rel-(rel@ax)*ax)
    return np.r_[max(0., pm.PRI['z_ctr_min']-ctr[2])/.002, max(0., dax-.06)/.003, max(0., np.linalg.norm(rel)-a.palm_max)/.003, max(0., pm.PRI['up_min']-ax[2])/.05]   # above table, axis near the palm, body centre within --palm-max of the palm, axis within 60 deg of vertical (pipette; pm.PRI per object)


def make_res(obs, x_ref, xprev, palm):
    T0 = T_of(x_ref); gate = {}; vis = {}
    for c, (Pw, dm, bl, hm, UVB, DT, hd) in obs.items():
        vis[c+'_b'] = blue_vis(c, T0, hd)
        if len(vis[c+'_b']) and len(UVB):
            uvm, _ = D.project(c, PB2[vis[c+'_b']]@T0[:3, :3].T+T0[:3, 3]); gate[c+'_uv'] = UVB[cKDTree(uvm).query(UVB)[0] < 30]
        else: gate[c+'_uv'] = UVB[:0]
        loc = (Pw-T0[:3, 3])@T0[:3, :3]; sd = sdf(loc); gate[c] = Pw[np.abs(sd) < .015]; nd = nozzle_dist(loc); gate[c+'_n'] = Pw[np.abs(np.nan_to_num(nd, nan=1.)) < .012]
        gate[c+'_b'] = Pw[bl & (np.abs(sd) < .03)]
        vis[c] = zbuffer_visible(c, PM@T0[:3, :3].T+T0[:3, 3])
        if COL is not None and a.w_col > 0: vis[c+'_c'] = col_vis(c, T0, dm, obs.col[c][1], a.col_k)

    def res(x):
        T = T_of(x); r = []
        for c, (Pw, dm, bl, hm, UVB, DT, hd) in obs.items():
            vb = vis[c+'_b']
            if a.w_b2d > 0 and len(vb) > 5 and len(UVB) > 10:
                uvm, _ = D.project(c, PB2[vb]@T[:3, :3].T+T[:3, 3]); r.append(a.w_b2d*bil(DT, uvm)/3.*min(1., np.sqrt(150./len(vb))))
                G2 = gate[c+'_uv']
                if len(G2): r.append(a.w_b2d*np.minimum(cKDTree(uvm).query(G2)[0], 30.)/3.*min(1., np.sqrt(150./len(G2))))
            G = gate[c]
            if len(G): r.append(sdf((G-T[:3, 3])@T[:3, :3])/.003*min(1., np.sqrt(400./len(G))))
            Gn = gate[c+'_n']
            if len(Gn): r.append(np.nan_to_num(nozzle_dist((Gn-T[:3, 3])@T[:3, :3]), nan=.012)/.002*min(1., np.sqrt(150./len(Gn))))
            Gb = gate[c+'_b']
            if len(Gb) > 5: r.append(a.w_blue*np.minimum(TB.query((Gb-T[:3, 3])@T[:3, :3])[0], .03)/.004*min(1., np.sqrt(150./len(Gb))))
            Xv = PM[vis[c]]@T[:3, :3].T+T[:3, 3]; r.append(proj_res(c, dm, hm, Xv)*min(1., np.sqrt(300./max(len(Xv), 1))))
            if COL is not None and a.w_col > 0 and len(vis[c+'_c']) >= 20:   # colour: the blurred Lab image under each texture point against the texture (3 residuals per point, 6 Lab units = 1)
                vc = vis[c+'_c']; uvc, _ = D.project(c, COL['P'][vc]@T[:3, :3].T+T[:3, 3]); r.append(a.w_col*((bil3(obs.col[c][0], uvc)-COL[c][0][vc])/6.).ravel())
        r.append(priors(x, palm))
        if xprev is not None: r.append(a.w_t*(x-xprev)*np.r_[np.full(3, 1/np.radians(3.)), np.full(3, 1/.004)])
        return np.concatenate(r)
    return res


def score(obs, x, palm):
    """gate-free comparison score (lower = better): truncated point-to-model distance of every observed point, blue points to blue samples,
    two-sided projective term, priors."""
    T = T_of(x); s = 0.
    for c, (Pw, dm, bl, hm, UVB, DT, hd) in obs.items():
        vb = blue_vis(c, T, hd)
        if a.w_b2d > 0 and len(UVB) > 10:
            if len(vb) > 5:
                uvm, _ = D.project(c, PB2[vb]@T[:3, :3].T+T[:3, 3]); s += a.w_b2d*(np.sum(np.minimum(bil(DT, uvm), 15.)**2)/9.*min(1., 150./len(vb))
                                                                                     + np.sum(np.minimum(cKDTree(uvm).query(UVB)[0], 15.)**2)/9.*min(1., 150./len(UVB)))
            else: s += a.w_b2d*2*150*25.
        loc = (Pw-T[:3, 3])@T[:3, :3]; d = np.minimum(np.abs(sdf(loc)), np.abs(np.nan_to_num(nozzle_dist(loc), nan=1.)))
        s += np.sum(np.minimum(d, .015)**2)/.003**2*min(1., 400./max(len(Pw), 1))
        if bl.sum() > 5: s += a.w_blue*np.sum(np.minimum(TB.query(loc[bl])[0], .015)**2)/.004**2*min(1., 150./bl.sum())
        Xv = PM[zbuffer_visible(c, PM@T[:3, :3].T+T[:3, 3])]@T[:3, :3].T+T[:3, 3]; r = proj_res(c, dm, hm, Xv); s += np.sum(np.minimum(r**2, 25.))*min(1., 300./max(len(Xv), 1))
        if COL is not None:   # colour: mean truncated Lab distance of the usable texture points (independent of how many are visible); too few points = a neutral cost,
            vc = col_vis(c, T, dm, obs.col[c][1])   # between a good fit (1-3) and a wrong stripe (15-25), so that hiding the bands cannot win
            if len(vc) >= 40: uvc, _ = D.project(c, COL['P'][vc]@T[:3, :3].T+T[:3, 3]); s += a.w_cols*a.col_k*np.mean(np.minimum(np.linalg.norm(bil3(obs.col[c][0], uvc)-COL[c][0][vc], axis=1)/8., 5.)**2)
            else: s += a.w_cols*a.col_k*8.
    return s+np.sum(priors(x, palm)**2)


def fit(obs, x0, xprev, palm, nfev=None, outer=None):
    x = x0.copy(); nfev = a.nfev if nfev is None else nfev; outer = a.outer if outer is None else outer
    for _ in range(outer):
        s = least_squares(make_res(obs, x, xprev, palm), x, loss='soft_l1', f_scale=1.5, max_nfev=nfev, ftol=a.tol, xtol=a.tol, x_scale=np.r_[np.full(3, .05), np.full(3, .005)]); x = s.x
    return pm.pose_noroll(x) if pm.SYM else x   # a round object: nothing in the data holds the roll, keep the roll-free pose (the roll stage adds it)


def rolled(x, deg):
    R = Rot.from_rotvec(x[:3]); ctr = R.apply(pm.CTR)+x[3:]; Rf = R*Rot.from_euler('z', deg, degrees=True)
    return np.r_[Rf.as_rotvec(), ctr-Rf.apply(pm.CTR)]


VMIN = 0. if pm.ANY_TILT else .3 if pm.SYM else .7   # RANSAC keeps lines at least this upright (|z component|)


def init_pose(obs, palm, J):
    P = np.concatenate([o[0] for o in obs.values()]); P = P[np.linalg.norm(P-palm, axis=1) < .14]; rng = np.random.default_rng(0); best = None
    for _ in range(600):
        p1, p2 = P[rng.choice(len(P), 2, replace=False)]; d = p2-p1; L = np.linalg.norm(d)
        if L < .04: continue
        d /= L
        if abs(d[2]) < VMIN: continue
        rel = P-p1; rad = np.linalg.norm(rel-np.outer(rel@d, d), axis=1); sc = np.sum(rad < .02)
        if best is None or sc > best[0]: best = (sc, p1, d)
    _, p1, d = best; inl = P[np.linalg.norm((P-p1)-np.outer((P-p1)@d, d), axis=1) < .02]
    c = inl.mean(0); d = np.linalg.svd(inl-c)[2][0]; d = d if d[2] > 0 else -d; al = (inl-c)@d
    Ra = Rot.align_vectors([d], [[0, 0, 1.]])[0]; best = None; top = c+al.max()*d; bot = c+al.min()*d
    if pm.SYM:   # round object: no roll to search; the hand may cover either end, so anchor the model at the top and at the bottom of the inliers, +-30 mm along the axis
        cands = [(Ra, 0., dz, e_+dz*d-Ra.apply(o_)) for e_, o_ in ((top, pm.TOP), (bot, pm.BOT)) for dz in (-.03, -.015, 0., .015, .03)]
    else: cands = [(Ra*Rot.from_euler('z', roll, degrees=True), roll, dz, None) for roll in np.arange(0, 360, 15.) for dz in (-.012, 0., .012)]
    cands = [(*q, d, top) for q in cands]
    if pm.ANY_TILT and not pm.SYM:   # which end is up is not known: the turned-over pose too
        Rb = Rot.align_vectors([-d], [[0, 0, 1.]])[0]; cands += [(Rb*Rot.from_euler('z', roll, degrees=True), roll, dz, None, -d, bot) for roll in np.arange(0, 360, 15.) for dz in (-.012, 0., .012)]
    for R, roll, dz, t_, d, top in cands:
            x = fit(obs, np.r_[R.as_rotvec(), top+dz*d-R.apply(pm.TOP) if t_ is None else t_], None, palm, nfev=10, outer=1)
            sc = score(obs, x, palm)
            if best is None or sc < best[1]: best = (x, sc, roll, dz, d)
    print('init: axis tilt %.1f deg, %d inliers | best roll %.0f dz %.3f score %.0f' % (np.degrees(np.arccos(best[4][2])), len(inl), best[2], best[3], best[1]), flush=True)
    return fit(obs, best[0], None, palm, nfev=60, outer=3)


OBS = {}


def get_obs(i):   # small cache only (observe is ~0.07 s; a full cache is ~17 MB/frame)
    if i not in OBS:
        if len(OBS) >= 4: OBS.pop(next(iter(OBS)))
        OBS[i] = observe(i)
    return OBS[i]


def track(order, x_start):
    X = {}; S = {}; xp = xpp = None; hist = []
    for k, i in enumerate(order):
        obs, palm, J = get_obs(i)
        if xp is None: x = fit(obs, x_start if x_start is not None else init_pose(obs, palm, J), None, palm); sc = score(obs, x, palm)
        else:
            xg = xp if xpp is None else np.r_[(Rot.from_rotvec(xp[:3])*Rot.from_rotvec(.5*(Rot.from_rotvec(xpp[:3]).inv()*Rot.from_rotvec(xp[:3])).as_rotvec())).as_rotvec(), 1.5*xp[3:]-.5*xpp[3:]]   # damped motion guess
            x = fit(obs, xg, xp, palm); sc = score(obs, x, palm)
            ref = np.median(hist[-20:]) if len(hist) >= 5 else np.inf
            if sc > 1.35*ref:   # lost / degraded: candidates = refit from the previous pose without prior, roll alternatives, full re-init
                cands = [(x, sc)]; x2 = fit(obs, xp, None, palm, nfev=40); cands.append((x2, score(obs, x2, palm)))
                for deg in (() if pm.SYM else (90, 180, 270)): x3 = fit(obs, rolled(x2, deg), None, palm); cands.append((x3, score(obs, x3, palm)))
                if min(c[1] for c in cands) > a.reinit*ref: x4 = init_pose(obs, palm, J); cands.append((x4, score(obs, x4, palm)))
                xb_, sb_ = min(cands, key=lambda c: c[1])
                print(f'frame {i}: degraded (score {sc:.0f}, ref {ref:.0f}) -> best candidate {sb_:.0f} (#{[c[1] for c in cands].index(sb_)})', flush=True); x, sc = xb_, sb_
            elif a.flip_every and k % a.flip_every == 0 and not pm.SYM:
                for deg in (90, 180, 270):
                    xf = fit(obs, rolled(x, deg), None, palm); sf = score(obs, xf, palm)
                    if sf < .85*sc: print(f'frame {i}: roll {deg} deg better (score {sc:.0f} -> {sf:.0f})', flush=True); x, sc = xf, sf
        X[i] = x; S[i] = sc; xpp, xp = xp, x; hist.append(sc)
        if k % 25 == 0 or a.verbose:
            up = Rot.from_rotvec(x[:3]).apply([0, 0, 1.])[2]
            print(f'{"fwd" if order[0] < order[-1] else "bwd"} frame {i}: score {sc:.0f} | tilt {np.degrees(np.arccos(np.clip(up, -1, 1))):.1f} deg | pos {np.round(x[3:]*1e3, 0)} mm | {time.time()-t0:.0f} s', flush=True)
    return X, S


t0 = time.time(); Xf, Sf = track(fr, None); Xb, Sb = (Xf, Sf) if a.no_bwd else track(fr[::-1], Xf[fr[-1]])
np.savez_compressed(a.out, frames=np.array(fr), x_fwd=np.array([Xf[i] for i in fr]), x_bwd=np.array([Xb[i] for i in fr]), s_fwd=np.array([Sf[i] for i in fr]),
                    s_bwd=np.array([Sb[i] for i in fr]), note='x = rotvec + t: pipette (task right_object frame) -> world (board, z up); s = gate-free score')
print('wrote', a.out, '| %.1f s/frame' % ((time.time()-t0)/len(fr)/(1 if a.no_bwd else 2)))
