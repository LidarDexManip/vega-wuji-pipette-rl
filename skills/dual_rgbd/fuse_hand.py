"""Hand in the world per RealSense frame from both views: WiLoR (RS + ZED, the ZED interpolated to the RS capture time) 2D keypoints and the
MANO mesh vs both depth maps.
The cameras face each other (~172 deg), so 2D keypoints pin the two directions across the camera-camera line and the depth maps pin the
along-line one. Per frame: shape = the two WiLoR hands (world-oriented, Procrustes-averaged); unknowns = a rotation correction, translation and
per-joint offsets (prior 6 mm); residuals: 2D reprojection in both views (soft-L1, 5 px), visible mesh vertices (z-buffer) vs each depth map
(soft-L1, 6 mm, gated 40 mm), offsets. Warm start; Gaussian smoothing afterwards.
v2 fix: the offsets are zero-mean (a common shift must go through the rigid translation) and the mesh follows them (vertex weights from the
distance to each joint, sigma 15 mm) - in v1 the mesh and the joints drifted apart by ~5 cm (offset prior under soft-L1 too weak), so the
depth maps never constrained the joints and the mesh sat on the pipette.
   .venv-rl-head/bin/python fuse_hand.py OUT.npz [--frames a:b]"""
import argparse, time
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot
from scipy.ndimage import gaussian_filter1d
import dual as D

p = argparse.ArgumentParser(); p.add_argument('out'); p.add_argument('--frames', default=''); p.add_argument('--s2d', type=float, default=5.)
p.add_argument('--sd', type=float, default=.006); p.add_argument('--sdelta', type=float, default=.006); p.add_argument('--smooth', type=float, default=1.); p.add_argument('--warm', type=int, default=0); a = p.parse_args()
W = {'rs': dict(np.load(D.S/'wilor_rs.npz')), 'zed': dict(np.load(D.S/'wilor_zed.npz'))}; FACES = W['rs']['faces']
n = D.N['rs']; fr = np.arange(n) if not a.frames else np.arange(*[int(q) for q in a.frames.split(':')]); fr_warm = np.arange(max(fr[0]-a.warm, 0), fr[0])


def procrustes(A, B):   # rotation R minimising |R A - B| (rows = points, centred)
    U, _, Vt = np.linalg.svd(B.T@A); S = np.diag([1, 1, np.sign(np.linalg.det(U@Vt))]); return U@S@Vt


def world_shape(cam, k):
    J, V = W[cam]['joints'][k], W[cam]['verts'][k]; R = D.T_wc[cam][:3, :3]; return (J-J[0])@R.T, (V-J[0])@R.T


def vnormals(V):
    fn = np.cross(V[FACES[:, 1]]-V[FACES[:, 0]], V[FACES[:, 2]]-V[FACES[:, 0]]); N = np.zeros_like(V)
    for c in range(3): np.add.at(N, FACES[:, c], fn)
    return N/np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)


def visible_samples(cam, Vw, dmap, cell=3):
    """mesh vertices facing the camera and in front in a coarse z-buffer, with the observed depth at their pixel (gated 40 mm)."""
    uv, z = D.project(cam, Vw); Wd, Hd = D.SIZE[cam]; cpos = D.T_wc[cam][:3, 3]; N = vnormals(Vw)
    face = np.einsum('ij,ij->i', N, cpos-Vw) > 0; ui, vi = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
    ok = face & (ui >= 0) & (ui < Wd) & (vi >= 0) & (vi < Hd) & (z > .1)
    idx = np.flatnonzero(ok); key = (vi[idx]//cell)*10000+ui[idx]//cell; o = np.lexsort((z[idx], key)); idx, key = idx[o], key[o]
    first = np.r_[True, key[1:] != key[:-1]]; zmin = np.maximum.accumulate(np.where(first, np.arange(len(idx)), 0)); zf = z[idx][zmin]
    idx = idx[z[idx] < zf+.012]   # within 12 mm of the front-most vertex of the cell
    do = dmap[vi[idx], ui[idx]]; g = (do > .1) & (do-z[idx] > -.010) & (do-z[idx] < .04)   # observed > 1 cm in front = occluder (the pipette): no information
    return idx[g], do[g]


def solve_frame(i, x0):
    j0, j1, w = D.zed_interp(i); jz = j1 if w > .5 else j0
    Jr, Vr = world_shape('rs', i); Jz, Vz = world_shape('zed', jz)
    Rz = procrustes(Jz, Jr); S = .5*(Jr+Jz@Rz.T); SV = .5*(Vr+Vz@Rz.T)
    Wv = np.exp(-np.sum((SV[:, None]-S[None])**2, 2)/(2*.015**2)); Wv /= Wv.sum(1, keepdims=True)   # vertex <- joint offset weights
    kp = {'rs': W['rs']['kp2d'][i], 'zed': (1-w)*W['zed']['kp2d'][j0]+w*W['zed']['kp2d'][j1]}
    dm = {c: D.depth(c, i if c == 'rs' else jz) for c in ('rs', 'zed')}

    def pose(x): return Rot.from_rotvec(x[:3]).as_matrix(), x[3:6]
    if x0 is None:   # translation: depth at the RS palm keypoints, lateral from both views (DLT)
        A = []
        for c in ('rs', 'zed'):
            P = D.K[c]@D.T_cw[c][:3]
            for jj in (0, 5, 9, 13, 17): u, v = kp[c][jj]; A += [u*P[2]-P[0], v*P[2]-P[1]]
        X = np.linalg.svd(np.array(A))[2][-1]; t0 = X[:3]/X[3]-S[[0, 5, 9, 13, 17]].mean(0); x0 = np.r_[np.zeros(3), t0, np.zeros(63)]
    vis = {}

    def refresh(x):
        R, t = pose(x); dl = x[6:].reshape(21, 3); Vw = SV@R.T+t+Wv@(dl-dl.mean(0))
        for c in ('rs', 'zed'): vis[c] = visible_samples(c, Vw, dm[c])
    x0 = x0.copy(); x0[6:] = (x0[6:].reshape(21, 3)-x0[6:].reshape(21, 3).mean(0)).ravel()
    refresh(x0)

    def res(x):
        R, t = pose(x); dl = x[6:].reshape(21, 3); dl = dl-dl.mean(0); X = S@R.T+t+dl; Vw = SV@R.T+t+Wv@dl; r = []
        for c in ('rs', 'zed'):
            uv, _ = D.project(c, X); r.append(((uv-kp[c])/a.s2d).ravel())
            idx, do = vis[c]
            if len(idx): _, z = D.project(c, Vw[idx]); r.append((z-do)/a.sd*min(1., np.sqrt(150./len(idx))))
        r.append((dl/a.sdelta).ravel()); return np.concatenate(r)
    s = least_squares(res, x0, loss='soft_l1', f_scale=2., max_nfev=40, x_scale=np.r_[np.full(3, .1), np.full(3, .01), np.full(63, .005)])
    refresh(s.x); s = least_squares(res, s.x, loss='soft_l1', f_scale=2., max_nfev=40, x_scale=np.r_[np.full(3, .1), np.full(3, .01), np.full(63, .005)])
    R, t = pose(s.x); dl = s.x[6:].reshape(21, 3); dl = dl-dl.mean(0); s.x[6:] = dl.ravel(); X = S@R.T+t+dl; Vw = SV@R.T+t+Wv@dl
    e2d = {c: np.linalg.norm(D.project(c, X)[0]-kp[c], axis=1) for c in ('rs', 'zed')}
    ed = {c: (np.median(np.abs(D.project(c, Vw[vis[c][0]])[1]-vis[c][1]))*1e3 if len(vis[c][0]) else np.nan, len(vis[c][0])) for c in ('rs', 'zed')}
    return s.x, X, Vw, dict(e2d_rs=np.median(e2d['rs']), e2d_zed=np.median(e2d['zed']), ed_rs=ed['rs'][0], ed_zed=ed['zed'][0], nv_rs=ed['rs'][1], nv_zed=ed['zed'][1],
                           rot_rs_zed=np.degrees(np.linalg.norm(Rot.from_matrix(Rz).as_rotvec())), off_ms=(D.T_ZED[jz]-D.T_RS[i])*1e3)


J = np.zeros((n, 21, 3)); V = np.zeros((n, 778, 3)); XS = np.zeros((n, 69)); info = []; x = None; t0 = time.time()
for i in fr_warm: x = solve_frame(i, x)[0]   # warm start (not saved)
for i in fr:
    x, J[i], V[i], inf = solve_frame(i, x); XS[i] = x; info.append([inf[k] for k in ('e2d_rs', 'e2d_zed', 'ed_rs', 'ed_zed', 'nv_rs', 'nv_zed', 'rot_rs_zed', 'off_ms')])
    if i % 50 == 0: print(f"frame {i}: 2D px rs {inf['e2d_rs']:.1f} zed {inf['e2d_zed']:.1f} | depth |e| mm rs {inf['ed_rs']:.1f} ({inf['nv_rs']}) zed {inf['ed_zed']:.1f} ({inf['nv_zed']}) | "
                          f"WiLoR rs-vs-zed shape rot {inf['rot_rs_zed']:.0f} deg | {time.time()-t0:.0f} s", flush=True)
info = np.array(info); Js = J.copy(); Vs = V.copy()
Js[fr] = gaussian_filter1d(J[fr], a.smooth, axis=0, mode='nearest'); Vs[fr] = gaussian_filter1d(V[fr], a.smooth, axis=0, mode='nearest')
np.savez_compressed(a.out, joints=Js[fr], verts=Vs[fr], joints_raw=J[fr], verts_raw=V[fr], x=XS[fr], frames=fr, info=info, faces=FACES,
                    info_cols=np.array(['e2d_rs_px', 'e2d_zed_px', 'depth_rs_mm', 'depth_zed_mm', 'nvis_rs', 'nvis_zed', 'wilor_rot_rs_zed_deg', 'zed_offset_ms']))
print('wrote', a.out, '| p50 over frames:', dict(zip(['e2d_rs', 'e2d_zed', 'ed_rs', 'ed_zed', 'nv_rs', 'nv_zed', 'rot', 'off_ms'], np.nanmedian(info, 0).round(1))))
