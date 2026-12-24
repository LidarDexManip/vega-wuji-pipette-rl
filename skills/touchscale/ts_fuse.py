"""(12-18) Single-view version of skills/dual_rgbd/fuse_hand.py for a TouchScale work folder: per head frame one MANO hand in the head
camera frame from WiLoR's 2D keypoints + the mesh against the registered head depth.
Per frame: shape = WiLoR's joints / vertices (camera-oriented, as WiLoR gives them); unknowns = a rotation correction, a translation and
zero-mean per-joint offsets (prior 6 mm) that the mesh follows (vertex weights from the joint distance, sigma 15 mm); residuals = 2D
reprojection (soft-L1, 5 px), visible mesh vertices vs the depth map (soft-L1, 6 mm; observed depth more than 1 cm in front of the mesh =
an occluder, no information), offsets. Frames without a usable detection (no box, or the box > --jump px from the running median of the
box centres = the other hand) are left out and filled by interpolation of the solved frames. Gaussian smoothing over time afterwards.
   cd WORK && .venv-rl-head/bin/python -I <repo>/skills/touchscale/ts_fuse.py hand_cam.npz [--frames a:b]"""
import argparse, sys, time
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot
from scipy.ndimage import gaussian_filter1d, median_filter
sys.path.insert(0, str(Path(__file__).resolve().parent)); import ts as T

p = argparse.ArgumentParser(); p.add_argument('out'); p.add_argument('--frames', default=''); p.add_argument('--s2d', type=float, default=5.); p.add_argument('--sd', type=float, default=.006)
p.add_argument('--sdelta', type=float, default=.006); p.add_argument('--smooth', type=float, default=1.); p.add_argument('--jump', type=float, default=150.); p.add_argument('--wilor', default='wilor_head.npz'); a = p.parse_args()
W = dict(np.load(T.S/a.wilor)); FACES = W['faces']; wf = np.array([int(Path(str(f)).stem) for f in W['frames']])
fr = T.FRAMES if not a.frames else np.arange(*[int(q) for q in a.frames.split(':')])
ki = {int(f): k for k, f in enumerate(wf)}
bc = .5*(W['box'][:, :2]+W['box'][:, 2:]); ok = W['ok'].astype(bool).copy(); med = bc.copy()
good = np.flatnonzero(ok); med[good] = np.stack([median_filter(bc[good, c], 15, mode='nearest') for c in (0, 1)], 1)
ok &= np.linalg.norm(bc-med, axis=1) < a.jump
print('frames without a usable left-hand detection:', [int(wf[k]) for k in np.flatnonzero(~ok) if int(wf[k]) in set(fr.tolist())])


def vnormals(V):
    fn = np.cross(V[FACES[:, 1]]-V[FACES[:, 0]], V[FACES[:, 2]]-V[FACES[:, 0]]); N = np.zeros_like(V)
    for c in range(3): np.add.at(N, FACES[:, c], fn)
    return N/np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)


def visible_samples(V, dmap, cell=3):
    uv, z = T.project(V); Wd, Hd = T.SIZE; N = vnormals(V)
    face = np.einsum('ij,ij->i', N, -V) > 0; ui, vi = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
    okv = face & (ui >= 0) & (ui < Wd) & (vi >= 0) & (vi < Hd) & (z > .1)
    idx = np.flatnonzero(okv); key = (vi[idx]//cell)*10000+ui[idx]//cell; o = np.lexsort((z[idx], key)); idx, key = idx[o], key[o]
    first = np.r_[True, key[1:] != key[:-1]]; zmin = np.maximum.accumulate(np.where(first, np.arange(len(idx)), 0)); zf = z[idx][zmin]
    idx = idx[z[idx] < zf+.012]
    do = dmap[vi[idx], ui[idx]]; g = (do > .1) & (do-z[idx] > -.010) & (do-z[idx] < .04)
    return idx[g], do[g]


def solve_frame(i, x0):
    k = ki[i]; J, V = W['joints'][k], W['verts'][k]; S = J-J[0]; SV = V-J[0]; kp = W['kp2d'][k]; dm = T.depth(i)
    Wv = np.exp(-np.sum((SV[:, None]-S[None])**2, 2)/(2*.015**2)); Wv /= Wv.sum(1, keepdims=True)
    if x0 is None:   # translation: median depth around the palm keypoints, lifted 1 cm (the camera sees the back of the hand)
        P = []
        for jj in (0, 5, 9, 13, 17):
            u, v = np.round(kp[jj]).astype(int); win = dm[max(v-6, 0):v+7, max(u-6, 0):u+7]; z = np.median(win[win > .1]) if (win > .1).any() else np.nan
            P.append(np.linalg.inv(T.K)@np.r_[kp[jj], 1.]*(z+.01))
        P = np.array(P); P = P[np.isfinite(P).all(1)]; t0 = P.mean(0)-S[[0, 5, 9, 13, 17]].mean(0); x0 = np.r_[np.zeros(3), t0, np.zeros(63)]
    vis = {}

    def pose(x): return Rot.from_rotvec(x[:3]).as_matrix(), x[3:6]

    def refresh(x):
        R, t = pose(x); dl = x[6:].reshape(21, 3); vis['v'] = visible_samples(SV@R.T+t+Wv@(dl-dl.mean(0)), dm)
    x0 = x0.copy(); x0[6:] = (x0[6:].reshape(21, 3)-x0[6:].reshape(21, 3).mean(0)).ravel(); refresh(x0)

    def res(x):
        R, t = pose(x); dl = x[6:].reshape(21, 3); dl = dl-dl.mean(0); X = S@R.T+t+dl; Vw = SV@R.T+t+Wv@dl
        uv, _ = T.project(X); r = [((uv-kp)/a.s2d).ravel()]; idx, do = vis['v']
        if len(idx): _, z = T.project(Vw[idx]); r.append((z-do)/a.sd*min(1., np.sqrt(150./len(idx))))
        r.append((dl/a.sdelta).ravel()); return np.concatenate(r)
    xs = np.r_[np.full(3, .1), np.full(3, .01), np.full(63, .005)]
    s = least_squares(res, x0, loss='soft_l1', f_scale=2., max_nfev=40, x_scale=xs); refresh(s.x); s = least_squares(res, s.x, loss='soft_l1', f_scale=2., max_nfev=40, x_scale=xs)
    R, t = pose(s.x); dl = s.x[6:].reshape(21, 3); dl = dl-dl.mean(0); s.x[6:] = dl.ravel(); X = S@R.T+t+dl; Vw = SV@R.T+t+Wv@dl
    e2d = np.linalg.norm(T.project(X)[0]-kp, axis=1); idx, do = vis['v']
    ed = np.median(np.abs(T.project(Vw[idx])[1]-do))*1e3 if len(idx) else np.nan
    return s.x, X, Vw, [np.median(e2d), ed, len(idx)]


n = len(fr); J = np.full((n, 21, 3), np.nan); V = np.full((n, 778, 3), np.nan); info = np.full((n, 3), np.nan); x = None; t0 = time.time(); solved = np.zeros(n, bool)
for j, i in enumerate(fr):
    if i not in ki or not ok[ki[i]]: continue
    x, J[j], V[j], info[j] = solve_frame(int(i), x); solved[j] = True
    if j % 20 == 0: print(f'frame {i}: 2D px {info[j, 0]:.1f} | depth |e| mm {info[j, 1]:.1f} ({info[j, 2]:.0f} vertices) | {time.time()-t0:.0f} s', flush=True)
sj = np.flatnonzero(solved)
for arr in (J, V):   # fill the frames without a detection
    for j in np.flatnonzero(~solved):
        if j < sj[0]: arr[j] = arr[sj[0]]
        elif j > sj[-1]: arr[j] = arr[sj[-1]]
        else: k1 = sj[np.searchsorted(sj, j)]; k0 = sj[np.searchsorted(sj, j)-1]; w = (j-k0)/(k1-k0); arr[j] = (1-w)*arr[k0]+w*arr[k1]
Js = gaussian_filter1d(J, a.smooth, axis=0, mode='nearest'); Vs = gaussian_filter1d(V, a.smooth, axis=0, mode='nearest')
np.savez_compressed(T.S/a.out, joints=Js, verts=Vs, joints_raw=J, verts_raw=V, frames=fr, info=info, solved=solved, faces=FACES, info_cols=np.array(['e2d_px', 'depth_mm', 'nvis']))
print('wrote', a.out, '| solved', solved.sum(), '/', n, '| p50 2D px %.1f depth mm %.1f vertices %.0f' % tuple(np.nanmedian(info, 0)))
