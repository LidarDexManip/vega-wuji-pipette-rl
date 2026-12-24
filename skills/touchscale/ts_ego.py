"""(12-18) Head camera motion over a TouchScale window: every frame's depth registered to the first frame's by point-to-plane ICP on the static
scene (table, racks, wall; points within --hand-r of the tracked hand's joints and of the pipette are left out, residuals truncated at 2 cm, so
the moving arm counts little), chained from the previous frame's result. World = a table frame: z = the first frame's table normal (plane.npz),
origin = the camera's foot point on the table, x = the camera's x axis laid on the table.
Output ego.npz: T_w_c (F, 4, 4) camera -> world per frame, rms (F,) point-to-plane rms of the inliers (m), inlier share.
   cd WORK && .venv-rl-head/bin/python -I <repo>/skills/touchscale/ts_ego.py [--frames a:b]"""
import argparse, sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot
sys.path.insert(0, str(Path(__file__).resolve().parent)); import ts as T

p = argparse.ArgumentParser(); p.add_argument('--frames', default=''); p.add_argument('--hand-r', type=float, default=.15); p.add_argument('--step', type=int, default=4); a = p.parse_args()
H = np.load(T.S/'hand_cam.npz'); HF = [int(f) for f in H['frames']]; PL = np.load(T.S/'plane.npz'); PW = np.load(T.S/'pip_cam.npz'); PF = [int(f) for f in PW['frames']]
fr = [i for i in (T.FRAMES if not a.frames else range(*[int(q) for q in a.frames.split(':')])) if i in PF]


def cloud(i, normals=False):
    dm = T.depth(i); s = a.step; d = dm[::s, ::s]; Hd, Wd = d.shape; v, u = np.mgrid[0:Hd, 0:Wd]; u = u*s; v = v*s
    P = (np.linalg.inv(T.K)@np.stack([u.ravel(), v.ravel(), np.ones(u.size)])).T.reshape(Hd, Wd, 3)*d[..., None]
    ok = (d > .15) & (d < 1.6)
    J = H['joints'][HF.index(i)]; x = PW['x'][PF.index(i)]; R = Rot.from_rotvec(x[:3]).as_matrix(); pip = (np.c_[np.zeros(9), np.zeros(9), np.linspace(-.13, .13, 9)]-[.00775, 0, 0])@R.T+x[3:]   # pipette axis
    far = (cKDTree(np.r_[J, pip]).query(P.reshape(-1, 3))[0] > a.hand_r).reshape(Hd, Wd); ok &= far
    if not normals: return P[ok]
    dx = np.zeros_like(P); dy = np.zeros_like(P); dx[:, 1:-1] = P[:, 2:]-P[:, :-2]; dy[1:-1] = P[2:]-P[:-2]; N = np.cross(dx, dy); L = np.linalg.norm(N, axis=-1)
    ok &= (L > 1e-8); ok[[0, -1]] = False; ok[:, [0, -1]] = False; jump = (np.abs(dx[..., 2]) > .03) | (np.abs(dy[..., 2]) > .03); ok &= ~jump
    N = N/np.maximum(L, 1e-12)[..., None]; N[N[..., 2] > 0] *= -1; return P[ok], N[ok]


P0, N0 = cloud(fr[0], True); TR = cKDTree(P0); Tc0 = [np.eye(4)]; rms = [0.]; inl = [1.]; G = np.eye(4)
for i in fr[1:]:
    Q = cloud(i); rng = np.random.default_rng(i); Q = Q[rng.choice(len(Q), min(len(Q), 12000), replace=False)]
    for it in range(25):
        X = Q@G[:3, :3].T+G[:3, 3]; dd, k = TR.query(X); n = N0[k]; r = np.einsum('ij,ij->i', X-P0[k], n); w = (dd < .03) & (np.abs(r) < .02)
        A = np.c_[np.cross(X[w], n[w]), n[w]]; b = -r[w]; dx = np.linalg.lstsq(A, b, rcond=None)[0]
        dT = np.eye(4); dT[:3, :3] = Rot.from_rotvec(dx[:3]).as_matrix(); dT[:3, 3] = dx[3:]; G = dT@G
        if np.linalg.norm(dx) < 1e-6: break
    Tc0.append(G.copy()); rms.append(float(np.sqrt(np.mean(r[w]**2)))); inl.append(float(w.mean()))
Tc0 = np.array(Tc0)   # camera i -> camera of the first frame
n0 = PL['n'][list(PL['frames']).index(fr[0])]; d0 = PL['d'][list(PL['frames']).index(fr[0])]
z = n0; xax = np.array([1., 0, 0])-z*z[0]; xax /= np.linalg.norm(xax); y = np.cross(z, xax); Rw = np.stack([xax, y, z])   # rows: world axes in camera-0 coordinates
T0 = np.eye(4); T0[:3, :3] = Rw; T0[:3, 3] = Rw@(-(-d0*n0))   # world <- camera 0: the camera's foot point on the table = -d0 n0 is the origin
T_w_c = np.einsum('ij,njk->nik', T0, Tc0)
np.savez_compressed(T.S/'ego.npz', T_w_c=T_w_c, frames=np.array(fr), rms=np.array(rms), inlier=np.array(inl))
mv = np.linalg.norm(Tc0[:, :3, 3], axis=1)*1e3; ang = np.degrees([Rot.from_matrix(t[:3, :3]).magnitude() for t in Tc0])
print('head motion vs the first frame: translation max %.0f mm, rotation max %.1f deg | ICP rms p50 %.1f mm, inliers p50 %.2f | camera height above the table %.3f m'
      % (mv.max(), ang.max(), 1e3*np.median(rms[1:]), np.median(inl[1:]), T_w_c[0, 2, 3]))
# check: the table normal of every frame, mapped through the registration, should stay the first frame's
nn = np.array([Tc0[k, :3, :3]@PL['n'][list(PL['frames']).index(i)] for k, i in enumerate(fr)]); print('table normal through the registration vs frame 0: p95 %.2f deg, max %.2f' % tuple(np.percentile(np.degrees(np.arccos(np.clip(nn@n0, -1, 1))), [95, 100])))
