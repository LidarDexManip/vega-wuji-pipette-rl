"""Resolve the 180 deg roll ambiguity of the merged pipette track with a learned per-point APPEARANCE (colour) model.
The hook top and the ejector are both blue, so the tracker's blue term cannot tell a pose from its 180 deg roll; the full appearance can
(white hook arm, teal ejector block, grey body, display window).
  1. texture: per camera, per model surface point, the median Lab colour over all frames where the point is visible (z-buffer) and not
     covered (observed depth not > 10 mm in front of it); the median tolerates the minority of flipped frames
  2. per frame: colour score of the pose H and of its 180 deg roll F (about the body axis), mean truncated Lab distance over the usable points
  3. Viterbi over {H, F} per frame (switch cost), frames that change -> refit with the tracker's own fit from the flipped pose
  4. repeat once with the texture rebuilt from the fixed track
--offsets: the roll hypotheses (default 0,180). More (every 30 deg) was tried for the tracker's 60-90 deg roll drifts and dropped: slow, and the
smaller roll errors are handled better by roll_hmm.py + roll_vit.py (top-region depth evidence, windowed around this flip-free track).
   python flipfix.py IN.npz OUT.npz [--iters 3] [--offsets 0,180]"""
import sys, argparse, time
import numpy as np, cv2
from multiprocessing import Pool
from scipy.spatial.transform import Rotation as Rot
from scipy.ndimage import gaussian_filter1d

ap = argparse.ArgumentParser(); ap.add_argument('inp'); ap.add_argument('out'); ap.add_argument('--iters', type=int, default=3); ap.add_argument('--switch', type=float, default=400., help='cap of the transition cost')
ap.add_argument('--procs', type=int, default=20); ap.add_argument('--offsets', default='0,180'); A = ap.parse_args()
OFF = [float(o) for o in A.offsets.split(',')]; NO = len(OFF)
src = (__import__('pathlib').Path(__file__).resolve().parent/'track_pip2.py').read_text().split('\nOBS = {}')[0]; sys.argv = ['track_pip2.py', 'hand_world.npz', '/dev/null']; exec(src)   # the tracker's model, observation, fit and score (run from the work folder: hand_world.npz)
PT, LT = pm.sample(8000, seed=3); PT = PT[LT != 2]; NT = len(PT); NPT_ = pm.normals(PT) if pm.HAS_NOZZLE else None
CAP = 40.


def lab(img): return cv2.cvtColor(img.astype(np.float32)/255., cv2.COLOR_BGR2Lab)


def samples(i, x):
    """per camera: indices of usable model points and their observed Lab colours."""
    T = T_of(x); Xw = PT@T[:3, :3].T+T[:3, 3]; out = {}
    for c in ('rs', 'zed'):
        kk = i if c == 'rs' else D.zed_for_rs(i)[0]; dm = D.depth(c, kk); L = lab(D.frame(c, kk)); vi = zbuffer_visible(c, Xw, cell=2)
        if NPT_ is not None: vi = vi[pm.facing(NPT_[vi], T, Xw[vi], D.T_wc[c][:3, 3])]   # (12-17) only faces turned to the camera
        uv, z = D.project(c, Xw[vi]); Wd, Hd = D.SIZE[c]; u, v = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
        ok = (u >= 0) & (u < Wd) & (v >= 0) & (v < Hd); vi, u, v, z = vi[ok], u[ok], v[ok], z[ok]; do = dm[v, u]
        ok = ~((do > .1) & (do < z-.010)); out[c] = (vi[ok], L[v[ok], u[ok]])
    return out


def job_collect(args):
    i, x = args; s = samples(i, x); return i, {c: (vi.astype(np.int32), col.astype(np.float16)) for c, (vi, col) in s.items()}


def build_texture(X, frames):
    with Pool(A.procs) as pool: res = pool.map(job_collect, [(i, X[i]) for i in frames], chunksize=8)
    tex = {}
    for c in ('rs', 'zed'):
        buf = [[] for _ in range(NT)]
        for _, s in res:
            vi, col = s[c]
            for k, cc in zip(vi, col): buf[k].append(cc)
        tex[c] = np.array([np.median(np.array(b, np.float32), 0) if len(b) >= 5 else np.full(3, np.nan) for b in buf])
        print(f'texture {c}: {np.isfinite(tex[c][:, 0]).mean()*100:.0f}% of points coloured', flush=True)
    return tex


def job_score(args):
    i, xs = args; r = []
    for x in xs:
        s = samples(i, x); tot = 0.; n = 0
        for c, (vi, col) in s.items():
            t = TEX[c][vi]; ok = np.isfinite(t[:, 0]); d = np.minimum(np.linalg.norm(col[ok]-t[ok], axis=1), CAP); tot += d.sum(); n += ok.sum()
        r.append((tot/max(n, 1), n))
    return i, r


def job_refit(args):
    i, x = args; obs, palm, J = observe(i); xf = fit(obs, x, None, palm, nfev=40, outer=2); return i, xf, score(obs, xf, palm)


def smooth(X):
    q = Rot.from_rotvec(X[:, :3]).as_quat()
    for k in range(1, len(q)):
        if np.dot(q[k], q[k-1]) < 0: q[k] *= -1
    qs = gaussian_filter1d(q, 1., axis=0, mode='nearest'); qs /= np.linalg.norm(qs, axis=1, keepdims=True)
    return np.c_[Rot.from_quat(qs).as_rotvec(), gaussian_filter1d(X[:, 3:], 1., axis=0, mode='nearest')]


if __name__ == '__main__':
    Z = dict(np.load(A.inp)); X = Z['x_raw'].copy(); n = len(X); t0 = time.time(); TEX = None; changed_all = np.zeros(n, bool)
    for it in range(A.iters):
        TEX = build_texture(X, range(0, n, 2)); print(f'[it {it}] texture built {time.time()-t0:.0f} s', flush=True)
        with Pool(A.procs) as pool: res = dict(pool.map(job_score, [(i, [rolled(X[i], o) for o in OFF]) for i in range(n)], chunksize=8))
        sc = np.array([[res[i][k][0] for k in range(NO)] for i in range(n)]); nv = np.array([res[i][0][1] for i in range(n)])
        # evidence in "colour units x points / 100": unary = mean distance x min(points, 400)/100
        U = sc*np.minimum(nv, 2000)[:, None]/100.; acc = U[0].copy(); back = []
        RH = Rot.from_rotvec(X[:, :3]); RZ = Rot.from_euler('z', np.array(OFF)[:, None], degrees=True); pi_, qi_ = np.meshgrid(np.arange(NO), np.arange(NO), indexing='ij')
        for i in range(1, n):   # transition = the rotation change between hypotheses (5 deg scale, capped): switching where the track jumped is cheap
            rel = RZ[pi_.ravel()].inv()*(RH[i-1].inv()*RH[i])*RZ[qi_.ravel()]
            Tm = np.minimum((np.degrees(rel.magnitude())/5.)**2, A.switch).reshape(NO, NO)
            tr = acc[:, None]+Tm; b = tr.argmin(0); back.append(b); acc = tr[b, np.arange(NO)]+U[i]
        st = [int(acc.argmin())]
        for b in back[::-1]: st.append(int(b[st[-1]]))
        st = np.array(st[::-1]); flip = np.flatnonzero(st != 0); runs = np.split(flip, np.flatnonzero(np.diff(flip) > 1)+1) if len(flip) else []
        print(f'[it {it}] colour score at offset 0 p50 %.1f, best other offset p50 %.1f | frames where another offset is better per frame: %d | Viterbi changes %d frames in %d runs: %s' % (
            np.median(sc[:, 0]), np.median(sc[:, 1:].min(1)), (sc[:, 1:].min(1) < sc[:, 0]).sum(), len(flip), len(runs), [(int(r[0]), int(r[-1]), int(OFF[st[r[0]]])) for r in runs][:40]), flush=True)
        np.savez(A.out.replace('.npz', f'_colour_it{it}.npz'), score=sc, nvis=nv, state=st)
        if not len(flip): break
        with Pool(A.procs) as pool: rf = pool.map(job_refit, [(i, rolled(X[i], OFF[st[i]])) for i in flip], chunksize=2)
        for i, xf, s_ in rf: X[i] = xf
        changed_all[flip] = True
        print(f'[it {it}] refit {len(flip)} frames {time.time()-t0:.0f} s', flush=True)
    R = Rot.from_rotvec(X[:, :3]); dr = np.degrees((R[:-1].inv()*R[1:]).magnitude())
    print('fixed track frame-to-frame rot p50 %.2f p99 %.1f max %.1f deg (at %d) | jumps > 8 deg at %s' % (np.median(dr), np.percentile(dr, 99), dr.max(), dr.argmax(), np.flatnonzero(dr > 8).tolist()[:40]))
    np.savez_compressed(A.out, x=smooth(X), x_raw=X, frames=np.arange(n), flipped=changed_all, tex_rs=TEX['rs'], tex_zed=TEX['zed'],
                        note='x = rotvec + t: pipette (task right_object frame) -> world; merged track with 180 deg roll errors fixed by the appearance model (flipfix.py), smoothed sigma 1')
    print('wrote', A.out, f'{time.time()-t0:.0f} s')
