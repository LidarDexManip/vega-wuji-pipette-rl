"""(12-18) Table plane per head frame of a TouchScale work folder (the head camera moves, so the "world" priors of the tracker - body above the
table, axis near vertical - need the table in every frame). RANSAC on the depth below the image centre, away from the fused hand, then a
least-squares refit on the inliers; the normal points toward the camera. Smoothed over time (the head moves slowly).
Output plane.npz: n (F, 3), d (F,) with height(p) = n . p + d for camera-frame points p (m).
   cd WORK && .venv-rl-head/bin/python -I <repo>/skills/touchscale/ts_plane.py"""
import sys
from pathlib import Path
import numpy as np, cv2
from scipy.ndimage import gaussian_filter1d
sys.path.insert(0, str(Path(__file__).resolve().parent)); import ts as T

H = np.load(T.S/'hand_cam.npz'); rng = np.random.default_rng(0); N = []; Dd = []; info = []
for k, i in enumerate(T.FRAMES):
    dm = T.depth(int(i)); Hd, Wd = dm.shape; mask = np.zeros_like(dm, bool); mask[Hd//2:] = True
    uv, _ = T.project(H['verts'][k]); hm = np.zeros((Hd, Wd), np.uint8); cv2.fillPoly(hm, list(np.round(uv[H['faces']]).astype(np.int32)), 1); mask &= cv2.dilate(hm, np.ones((25, 25), np.uint8)) == 0
    P, v, u = T.backproject(dm, mask & (dm < 1.3), stride=4); P = P[rng.integers(0, len(P), min(len(P), 20000))]; best = None
    for _ in range(300):
        A = P[rng.integers(0, len(P), 3)]; n = np.cross(A[1]-A[0], A[2]-A[0]); L = np.linalg.norm(n)
        if L < 1e-9: continue
        n /= L; d = -n@A[0]; c = np.sum(np.abs(P@n+d) < .008)
        if best is None or c > best[0]: best = (c, n, d)
    _, n, d = best
    for _ in range(3):   # refit on the inliers
        inl = P[np.abs(P@n+d) < .006]; c = inl.mean(0); n = np.linalg.svd(inl-c)[2][-1]; d = -n@c
    if d < 0: n, d = -n, -d   # the camera (origin) is above the table: height(0) = d > 0
    N.append(n); Dd.append(d); info.append([len(inl)/len(P), d])
N = np.array(N); Dd = np.array(Dd); Ns = gaussian_filter1d(N, 2., axis=0, mode='nearest'); Ns /= np.linalg.norm(Ns, axis=1, keepdims=True); Ds = gaussian_filter1d(Dd, 2., mode='nearest')
np.savez_compressed(T.S/'plane.npz', n=Ns, d=Ds, n_raw=N, d_raw=Dd, frames=T.FRAMES, inlier_share=np.array(info)[:, 0])
ang = np.degrees(np.arccos(np.clip((N*Ns).sum(1), -1, 1)))
print('table plane: camera height above the table p50 %.3f m (range %.3f..%.3f) | inlier share p50 %.2f | raw vs smoothed normal p95 %.2f deg | normal turn over the window %.1f deg'
      % (np.median(Dd), Dd.min(), Dd.max(), np.median(np.array(info)[:, 0]), np.percentile(ang, 95), np.degrees(np.arccos(np.clip(Ns[0]@Ns[-1], -1, 1)))))
