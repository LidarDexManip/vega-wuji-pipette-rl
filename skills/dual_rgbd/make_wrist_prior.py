"""Wrist prior for the second retarget pass. Pass 1 (retarget_dual.py) lets the Wuji wrist hop between local minima (10-30 mm in one frame at ~45
frames) although the human palm moves <= 3 mm / 2 deg per frame. Here: rel_i = (human palm frame)^-1 . (Wuji wrist) per frame from pass 1,
robustly smoothed over time (bad-cost frames dropped, rolling median 41 frames, Gaussian sigma 8) -> target wrist = palm_i . rel_smooth_i.
   python make_wrist_prior.py RET1.npz OUT.npz"""
import sys, numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.ndimage import median_filter, gaussian_filter1d
Z = np.load(sys.argv[1], allow_pickle=True); X = Z['touch']; H = Z['human_j']; C = Z['touch_cost']; n = len(X)


def palm(Hi):
    o = Hi[0]; a = Hi[9]-o; a /= np.linalg.norm(a); b = Hi[17]-Hi[5]; b -= a*(b@a); b /= np.linalg.norm(b); return np.stack([a, b, np.cross(a, b)], 1), o


PR = [palm(H[i]) for i in range(n)]; Rrel = np.stack([PR[i][0].T@R.from_rotvec(X[i, :3]).as_matrix() for i in range(n)]); trel = np.stack([PR[i][0].T@(X[i, 3:6]-PR[i][1]) for i in range(n)])
ok = C < 8.; Rm = R.from_matrix(Rrel[ok]).mean(); lg = (Rm.inv()*R.from_matrix(Rrel)).as_rotvec(); v = np.c_[lg, trel]; ar = np.arange(n)
for k in range(6): v[~ok, k] = np.interp(ar[~ok], ar[ok], v[ok, k])
vs = gaussian_filter1d(median_filter(v, size=(41, 1), mode='nearest'), 8., axis=0, mode='nearest')
Rs = (Rm*R.from_rotvec(vs[:, :3])).as_matrix(); WP = np.stack([np.r_[R.from_matrix(PR[i][0]@Rs[i]).as_rotvec(), PR[i][0]@vs[i, 3:]+PR[i][1]] for i in range(n)])
dr = np.degrees(np.linalg.norm(lg-vs[:, :3], axis=1)); dt = np.linalg.norm(trel-vs[:, 3:], axis=1)*1e3
print('frames dropped (cost > 8): %d | pass-1 wrist vs the smoothed relation: rot p50 %.1f p90 %.1f max %.1f deg, pos p50 %.1f p90 %.1f max %.1f mm' % ((~ok).sum(), np.median(dr), np.percentile(dr[ok], 90), dr[ok].max(), np.median(dt), np.percentile(dt[ok], 90), dt[ok].max()))
print('smoothed relation range: |t| %.0f..%.0f mm, rotation about its mean up to %.0f deg' % (np.linalg.norm(vs[:, 3:], axis=1).min()*1e3, np.linalg.norm(vs[:, 3:], axis=1).max()*1e3, np.degrees(np.linalg.norm(vs[:, :3], axis=1)).max()))
np.savez_compressed(sys.argv[2], x=WP, rel=vs, q=X[:, 6:], ok=ok)
