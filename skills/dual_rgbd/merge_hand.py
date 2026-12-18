"""Merge fuse_hand.py chunks (raw per-frame solutions) and smooth over the whole sequence (sigma 1 frame).   merge_hand.py GLOB OUT.npz"""
import glob, sys
import numpy as np
from scipy.ndimage import gaussian_filter1d
fs = sorted(glob.glob(sys.argv[1]), key=lambda f: int(f.split('_')[-1][:-4])); Z = [dict(np.load(f)) for f in fs]
cat = {k: np.concatenate([z[k] for z in Z]) for k in ('joints_raw', 'verts_raw', 'x', 'frames', 'info')}
assert (cat['frames'] == np.arange(len(cat['frames']))).all(), 'frames not contiguous'
J, V = cat['joints_raw'], cat['verts_raw']; Js = gaussian_filter1d(J, 1., axis=0, mode='nearest'); Vs = gaussian_filter1d(V, 1., axis=0, mode='nearest')
b = [int(z['frames'][0]) for z in Z[1:]]; jump = [np.linalg.norm(J[i]-J[i-1], axis=1).mean()*1e3 for i in b]; typ = np.median(np.linalg.norm(np.diff(J, axis=0), axis=2).mean(1))*1e3
print('chunk boundary joint jumps (mm):', np.round(jump, 1).tolist(), '| typical frame-to-frame %.1f mm' % typ)
print('p50 info', dict(zip([str(c) for c in Z[0]['info_cols']], np.nanmedian(cat['info'], 0).round(1))), '| p90', np.nanpercentile(cat['info'], 90, 0).round(1).tolist())
dl = cat['x'][:, 6:].reshape(-1, 21, 3); print('per-joint offset mm p50 %.1f p90 %.1f' % (np.median(np.linalg.norm(dl, axis=2))*1e3, np.percentile(np.linalg.norm(dl, axis=2), 90)*1e3))
np.savez_compressed(sys.argv[2], joints=Js, verts=Vs, joints_raw=J, verts_raw=V, x=cat['x'], frames=cat['frames'], info=cat['info'], faces=Z[0]['faces'], info_cols=Z[0]['info_cols'])
print('wrote', sys.argv[2])
