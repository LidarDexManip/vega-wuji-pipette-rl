"""Merge retarget_dual.py chunks into one retarget file (build_video_ref.py input).   merge_ret.py GLOB OUT.npz"""
import glob, sys, json
import numpy as np
from scipy.spatial.transform import Rotation as Rot
fs = sorted(glob.glob(sys.argv[1]), key=lambda f: int(f.split('_')[-1][:-4])); Z = [dict(np.load(f)) for f in fs]
keys = ('touch', 'press', 'touch_cost', 'press_cost', 'contact', 'human_j', 'human_v', 'tip_gap_mm', 'hand_shift', 'frames', 'diag')
cat = {k: np.concatenate([z[k] for z in Z]) for k in keys}; assert (cat['frames'] == np.arange(len(cat['frames']))).all(), 'frames not contiguous'
for tag in ('touch', 'press'):
    X = cat[tag]; R = Rot.from_rotvec(X[:, :3]); dr = np.degrees((R[:-1].inv()*R[1:]).magnitude()); dt = np.linalg.norm(np.diff(X[:, 3:6], axis=0), axis=1)*1e3; dq = np.abs(np.diff(X[:, 6:], axis=0)).max(1)
    b = [int(z['frames'][0])-1 for z in Z[1:]]
    print(f'{tag}: wrist frame-to-frame rot p50 %.2f p99 %.1f deg, pos p50 %.1f p99 %.1f mm, finger max |dq| p99 %.3f rad | at chunk boundaries rot %s pos %s' % (
        np.median(dr), np.percentile(dr, 99), np.median(dt), np.percentile(dt, 99), np.percentile(dq, 99), np.round(dr[b], 1).tolist(), np.round(dt[b], 1).tolist()))
d = cat['diag']; print('touch diag p50: deepest pen %.1f mm | distal gap %s | 2D joints RS %.0f ZED %.0f px | tips RS %.0f ZED %.0f px | Wuji-human tip %.1f mm' % (
    np.median(d[:, 0]), np.median(d[:, 1:6], 0).round(1).tolist(), *np.median(d[:, 6:11], 0)))
print('contact share per finger:', cat['contact'].mean(0).round(2).tolist())
meta = json.loads(str(Z[0]['meta'])); meta['merged_from'] = fs
np.savez_compressed(sys.argv[2], **cat, fps=Z[0]['fps'], noz=Z[0]['noz'], finger_names=Z[0]['finger_names'], meta=json.dumps(meta)); print('wrote', sys.argv[2])
