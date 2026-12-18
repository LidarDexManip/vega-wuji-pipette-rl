"""Repair hand detections that hop to something else for a few frames, or are missing.   fix_wilor.py [WORK]
run_wilor.py follows the previous box, but when the hand itself is not detected in a frame the only "right hand" left can be another
arm (12-11 evening take: ZED frame 1154 = the forearm resting on the table, 380 px away). fuse_hand.py and retarget.py read the 2D
keypoints of every frame, so that one frame pulled the fused hand 6 cm off for 5 frames and the retarget with it (cost 430).
A frame is bad when its box centre is more than half a box diagonal from the 15-frame rolling median, or when WiLoR found no hand. Bad
frames get the 2D keypoints / box / camera translation interpolated between the nearest good frames and the hand shape of the nearer one.
Rewrites wilor_{rs,zed}.npz in place with a `fixed` mask (`ok` is left as detected); the first original is kept as wilor_*_raw.npz."""
import sys, shutil, numpy as np
from pathlib import Path
from scipy.ndimage import median_filter
W = Path(sys.argv[1] if len(sys.argv) > 1 else '.')
for c in ('rs', 'zed'):
    f = W/f'wilor_{c}.npz'; Z = dict(np.load(f)); b = Z['box'].astype(float); ok = Z['ok'].astype(bool); n = len(ok); idx = np.arange(n); g = np.flatnonzero(ok)
    if len(g) < 2: print(f'  {c}: fewer than 2 detections, nothing to repair'); continue
    ctr = .5*(b[:, :2]+b[:, 2:]); size = np.median(np.hypot(b[g, 2]-b[g, 0], b[g, 3]-b[g, 1])); cf = np.c_[np.interp(idx, g, ctr[g, 0]), np.interp(idx, g, ctr[g, 1])]
    med = np.c_[median_filter(cf[:, 0], 15, mode='nearest'), median_filter(cf[:, 1], 15, mode='nearest')]; hop = ok & (np.linalg.norm(ctr-med, axis=1) > .5*size); bad = hop | ~ok
    if not bad.any() or ('fixed' in Z and (Z['fixed'] == bad).all() and not hop.any()): print(f'  {c}: detections continuous, nothing to repair'); continue
    good = np.flatnonzero(~bad)
    for k in np.flatnonzero(bad):
        lo = good[good < k]; hi = good[good > k]; lo = lo[-1] if len(lo) else None; hi = hi[0] if len(hi) else None; near = hi if lo is None or (hi is not None and hi-k < k-lo) else lo
        w = 0. if hi is None else 1. if lo is None else (k-lo)/(hi-lo); a_, b_ = (near, near) if lo is None or hi is None else (lo, hi)
        for key in ('kp2d', 'box', 'cam_t'): Z[key][k] = (1-w)*Z[key][a_]+w*Z[key][b_]
        for key in ('joints', 'verts', 'go', 'hp', 'betas', 'conf'): Z[key][k] = Z[key][near]
    r = np.flatnonzero(bad); runs = [(int(q[0]), int(q[-1])) for q in np.split(r, np.where(np.diff(r) > 1)[0]+1)]; longest = max(q[1]-q[0]+1 for q in runs)
    if not (W/f'wilor_{c}_raw.npz').exists(): shutil.copy(f, W/f'wilor_{c}_raw.npz')
    np.savez_compressed(f, **{**Z, 'fixed': bad})
    print(f'  {c}: repaired {int(bad.sum())} frames from their neighbours ({int(hop.sum())} hops to another box, {int((~ok).sum())} without a hand): {runs[:12]}' +
          (f' | WARNING: {longest} frames in a row had no usable detection - look at them' if longest > 15 else ''))
