"""Pipette ROLL (about its body axis) from the top region only, as a 1-D HMM over the sequence; the tracker's axis and position are kept.
Why: track_pip2.py's roll lags through the fast ~90 deg finger flicks of this demo and is biased by +-15..30 deg (its blue-colour terms; checked
against the hook arm's 3D points seen by both cameras). The top (hook arm 35 mm, ejector block, button) sits above the hand and pins the roll.
Per frame, for every roll offset (--step deg) of the tracked pose, two symmetric terms per camera, both means (mm), truncated at --trunc:
  model -> image: visible model top points (z-buffer) vs the depth at their pixel (behind = free space; in front on a hand pixel = skipped)
  image -> model: observed top points (hand removed, no depth discontinuity within 5x5) -> distance to the model surface
and optionally the same over axial shifts (--axial) at the tracked roll first (the top leaves the RealSense image for ~90 frames).
Viterbi over the offsets: unary --w x evidence, transition Huber((roll change in the world) / --sigma).
   python roll_hmm.py IN.npz OUT.npz [--key x] [--evidence CACHE.npz]"""
import sys, argparse, time
import numpy as np, cv2
from multiprocessing import Pool
from scipy.spatial.transform import Rotation as Rot
from scipy.ndimage import gaussian_filter1d

ap = argparse.ArgumentParser(); ap.add_argument('inp'); ap.add_argument('out'); ap.add_argument('--key', default='x'); ap.add_argument('--procs', type=int, default=22)
ap.add_argument('--step', type=float, default=6.); ap.add_argument('--trunc', type=float, default=.025); ap.add_argument('--w', type=float, default=5.); ap.add_argument('--sigma', type=float, default=4.)
ap.add_argument('--huber', type=float, default=8.); ap.add_argument('--axial', type=float, nargs='*', default=[]); ap.add_argument('--evidence', default=''); ap.add_argument('--ztop', type=float, default=.072)
ap.add_argument('--frames', default=''); A = ap.parse_args()
src = (__import__('pathlib').Path(__file__).resolve().parent/'track_pip2.py').read_text().split('\nOBS = {}')[0]; sys.argv = ['track_pip2.py', 'hand_world.npz', '/dev/null']; exec(src)   # the tracker's model, observation, fit and score (run from the work folder: hand_world.npz)
OFF = np.arange(0., 360., A.step); NO = len(OFF); AX = np.array([pm.C_X, 0., 0.])
PA, LA = pm.sample(14000, seed=5); PTOP = PA[(LA != 2) & (PA[:, 2] > A.ztop)]


def rz(P, deg):   # rotate local points about the body axis
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg)); Q = P-AX; return np.c_[c*Q[:, 0]-s*Q[:, 1], s*Q[:, 0]+c*Q[:, 1], Q[:, 2]]+AX


def views(i, x):
    """per camera: depth, hand-pixel mask, observed top points in the tracked pose's local frame."""
    T = T_of(x); top = T[:3, :3]@np.array([pm.C_X, 0, .10])+T[:3, 3]; k = HFR.index(i); V = HJ['verts'][k]; tree = cKDTree(V); out = {}
    for c, kk, hw, dil in (('rs', i, 105, 9), ('zed', D.zed_for_rs(i)[0], 150, 13)):
        dm = D.depth(c, kk); hm = hand_mask(c, kk, dil); hd = hand_depth(c, V, 5 if c == 'rs' else 7); hand_px = hm & ~(dm < np.where(np.isfinite(hd), hd, 0.)-.018)
        uv, _ = D.project(c, top[None]); u0, v0 = uv[0].astype(int); box = np.zeros_like(hm); box[max(v0-hw, 0):max(v0+hw, 0), max(u0-hw, 0):max(u0+hw, 0)] = True
        val = dm > .1; ker = np.ones((5, 5), np.uint8); rng_ = cv2.dilate(np.where(val, dm, 0.).astype(np.float32), ker)-cv2.erode(np.where(val, dm, 9.).astype(np.float32), ker)
        Pw, v, u = D.backproject(c, dm, ~hand_px & box & val & (rng_ < .012)); L = (Pw-T[:3, 3])@T[:3, :3]
        if len(L): s = (tree.query(Pw)[0] > .010) & (L[:, 2] > A.ztop-.03) & (L[:, 2] < .16) & (np.hypot(L[:, 0]-pm.C_X, L[:, 1]) < .065); L = L[s]
        if len(L) > 1500: L = L[np.linspace(0, len(L)-1, 1500).astype(int)]
        out[c] = (dm, hand_px, L)
    return T, out


def evidence(T, V, off, dz=0.):
    """mean truncated mismatch (mm), both directions, both cameras; a camera without enough data contributes its neutral value."""
    e = 0.; Pl = rz(PTOP, off)+np.array([0, 0, dz]); Xw = Pl@T[:3, :3].T+T[:3, 3]; parts = []
    for c, (dm, hand_px, L) in V.items():
        Wd, Hd = D.SIZE[c]; vi = zbuffer_visible(c, Xw, cell=2); uv, z = D.project(c, Xw[vi]); u, v = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
        ok = (u >= 2) & (u < Wd-2) & (v >= 2) & (v < Hd-2); u, v, z = u[ok], v[ok], z[ok]; do = dm[v, u]; diff = do-z
        use = (do > .1) & ~((diff < -.010) & hand_px[v, u]); m2o = np.minimum(np.abs(diff[use]), A.trunc).mean()*1e3 if use.sum() >= 60 else np.nan
        Lz = L[L[:, 2] > A.ztop+dz] if len(L) else L
        o2m = np.minimum(np.abs(sdf(rz(Lz-np.array([0, 0, dz]), -off))), A.trunc).mean()*1e3 if len(Lz) >= 40 else np.nan
        parts += [m2o, o2m]
    return parts


def job(args):
    i, x = args; T, V = views(i, x); dz = 0.
    if len(A.axial):   # axial shift at the tracked roll and its 3 quarter turns: the best mean evidence
        ea = np.array([np.nanmean([evidence(T, V, o, s) for o in (0., 90., 180., 270.)], axis=0) for s in A.axial]); com = np.isfinite(ea).all(0)   # terms present at every shift
        dz = float(A.axial[int(np.argmin(ea[:, com].sum(1)))]) if com.any() else 0.
    E = np.array([evidence(T, V, o, dz) for o in OFF]); return i, E, dz, [len(V[c][2]) for c in ('rs', 'zed')]


def huber(d): d = np.abs(d)/A.sigma; h = A.huber/A.sigma; return np.where(d <= h, d**2, 2*h*d-h**2)


def roll_of(xa, xb):   # roll of pose b relative to a about a's axis (deg)
    Ra, Rb = Rot.from_rotvec(xa[:3]), Rot.from_rotvec(xb[:3]); za = Ra.apply([0, 0, 1.]); xa_, xb_ = Ra.apply([1., 0, 0]), Rb.apply([1., 0, 0]); xb_ = xb_-(xb_@za)*za
    return np.degrees(np.arctan2(np.cross(xa_, xb_)@za, xa_@xb_))


if __name__ == '__main__':
    X0 = np.load(A.inp)[A.key].copy(); n = len(X0); t0 = time.time()
    if A.evidence and __import__('os').path.exists(A.evidence): Z = np.load(A.evidence); E, DZ, NP = Z['E'], Z['dz'], Z['npts']
    else:
        with Pool(A.procs) as pool: res = sorted(pool.map(job, [(i, X0[i]) for i in range(n)], chunksize=4), key=lambda r: r[0])
        E = np.array([r[1] for r in res]); DZ = np.array([r[2] for r in res]); NP = np.array([r[3] for r in res])   # (n, NO, 4)
        if A.evidence: np.savez_compressed(A.evidence, E=E, dz=DZ, npts=NP, offsets=OFF)
        print(f'evidence {time.time()-t0:.0f} s', flush=True)
    # per frame and term: subtract the minimum over offsets (terms without data are NaN -> 0); unary = w x sum
    with np.errstate(all='ignore'):
        import warnings; warnings.simplefilter('ignore')
        Ef = np.where(np.isfinite(E), E, np.nanmax(E, axis=1, keepdims=True))   # a term missing at some offsets only: as bad as its worst offset
        Ez = Ef-np.nanmin(Ef, axis=1, keepdims=True)
    Ez = np.nan_to_num(Ez, nan=0.); U = A.w*Ez.sum(2)
    have = np.isfinite(E).all(1); print('frames with terms [rs m2o, rs o2m, zed m2o, zed o2m]:', have.sum(0).tolist(), '| axial shift != 0 on %d frames' % (DZ != 0).sum())
    dtr = np.r_[0., [roll_of(X0[i-1], X0[i]) for i in range(1, n)]]   # the tracker's own roll change
    dOff = OFF[None, :]-OFF[:, None]; acc = U[0].copy(); back = []
    for i in range(1, n):
        d = (dtr[i]+dOff+180.) % 360.-180.; tr = acc[:, None]+huber(d); b = tr.argmin(0); back.append(b); acc = tr[b, np.arange(NO)]+U[i]
    st = [int(acc.argmin())]
    for b in back[::-1]: st.append(int(b[st[-1]]))
    st = np.array(st[::-1])
    # sub-bin refinement (parabola through the chosen bin and its neighbours)
    k0, km, kp = st, (st-1) % NO, (st+1) % NO; ar = np.arange(n); den = U[ar, km]-2*U[ar, k0]+U[ar, kp]; sub = np.where(den > 1e-6, .5*(U[ar, km]-U[ar, kp])/np.maximum(den, 1e-6), 0.); sub = np.clip(sub, -.5, .5)
    off = OFF[st]+sub*A.step; best = OFF[U.argmin(1)]
    wrap = lambda a_: (a_+180.) % 360.-180.
    print('roll correction (deg) |.| p50 %.1f p90 %.1f | > 20: %d, > 60: %d, > 120: %d frames | chosen vs per-frame best |diff| p50 %.1f p90 %.1f' % (
        np.median(np.abs(wrap(off))), np.percentile(np.abs(wrap(off)), 90), (np.abs(wrap(off)) > 20).sum(), (np.abs(wrap(off)) > 60).sum(), (np.abs(wrap(off)) > 120).sum(),
        np.median(np.abs(wrap(OFF[st]-best))), np.percentile(np.abs(wrap(OFF[st]-best)), 90)))
    X = np.array([rolled(X0[i], off[i]) for i in range(n)])
    for i in np.flatnonzero(DZ != 0): X[i, 3:] += Rot.from_rotvec(X[i, :3]).apply([0, 0, DZ[i]])
    wr = np.cumsum(np.r_[0., [roll_of(X[i-1], X[i]) for i in range(1, n)]]); dw = np.abs(np.diff(wr))
    print('world roll: total travel %.0f deg, net %.0f deg | frame-to-frame |d| p50 %.1f p95 %.1f p99 %.1f max %.1f deg' % (dw.sum(), wr[-1]-wr[0], np.median(dw), np.percentile(dw, 95), np.percentile(dw, 99), dw.max()))
    q = Rot.from_rotvec(X[:, :3]).as_quat()
    for k in range(1, n):
        if np.dot(q[k], q[k-1]) < 0: q[k] *= -1
    qs = gaussian_filter1d(q, 1., axis=0, mode='nearest'); qs /= np.linalg.norm(qs, axis=1, keepdims=True); Xs = np.c_[Rot.from_quat(qs).as_rotvec(), gaussian_filter1d(X[:, 3:], 1., axis=0, mode='nearest')]
    np.savez_compressed(A.out, x=Xs, x_raw=X, frames=np.arange(n), roll_offset=off, world_roll=wr, dz=DZ, unary=U.astype(np.float32),
                        note='x = rotvec + t: pipette (task right_object frame) -> world; axis + position from track_pip2 (merged), roll from roll_hmm.py (top-region evidence + Viterbi); smoothed sigma 1')
    print('wrote', A.out, f'{time.time()-t0:.0f} s')
