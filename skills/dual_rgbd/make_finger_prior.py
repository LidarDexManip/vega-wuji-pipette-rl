"""Finger prior for the third retarget pass: per frame the finger joints of pass 2 (wrist prior), or of pass 1 where pass 2 fell into a worse
finger configuration (cost > pass 1 + 3) and the pass-1 wrist is near the wrist prior; then median 5 + Gaussian sigma 1.5 over time.
   python make_finger_prior.py RET1.npz RET2.npz WRIST_PRIOR.npz OUT.npz"""
import sys, numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.ndimage import median_filter, gaussian_filter1d
Z1, Z2, WP = np.load(sys.argv[1], allow_pickle=True), np.load(sys.argv[2], allow_pickle=True), np.load(sys.argv[3])['x']; X1, X2 = Z1['touch'], Z2['touch']; n = len(X1)
dev = np.linalg.norm(X1[:, 3:6]-WP[:, 3:6], axis=1)*1e3; devr = np.degrees((R.from_rotvec(WP[:, :3]).inv()*R.from_rotvec(X1[:, :3])).magnitude())
use1 = (Z2['touch_cost'] > Z1['touch_cost']+3.) & (dev < 15.) & (devr < 15.)
from scipy.ndimage import binary_closing, binary_opening
use1 = binary_opening(binary_closing(use1, np.ones(15, bool)), np.ones(3, bool)); q = np.where(use1[:, None], X1[:, 6:], X2[:, 6:])   # no short switches between the two passes
qs = gaussian_filter1d(median_filter(q, size=(5, 1), mode='nearest'), 1.5, axis=0, mode='nearest')
print('pass-1 fingers used on %d frames %s | raw frame-to-frame max |dq| p50 %.3f p90 %.3f -> prior p50 %.3f p90 %.3f | prior vs raw |diff| max p50 %.3f p90 %.3f rad' % (
    use1.sum(), (np.flatnonzero(use1).min(), np.flatnonzero(use1).max()) if use1.any() else '', np.median(np.abs(np.diff(q, axis=0)).max(1)), np.percentile(np.abs(np.diff(q, axis=0)).max(1), 90),
    np.median(np.abs(np.diff(qs, axis=0)).max(1)), np.percentile(np.abs(np.diff(qs, axis=0)).max(1), 90), np.median(np.abs(qs-q).max(1)), np.percentile(np.abs(qs-q).max(1), 90)))
np.savez_compressed(sys.argv[4], q=qs, q_raw=q, use1=use1)
