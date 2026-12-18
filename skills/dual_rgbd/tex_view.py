"""Look at a roll result through the learned colour texture: per frame and camera  raw crop | texture painted at pose A | at pose B ...
The texture (roll_colour.py --save-tex) is painted point by point at the pose, far points first, points covered by the hand left out.
Where the roll is right the painted stripes sit on the real ones; a roll error shows as stripes shifted sideways.
   python tex_view.py TEX.npz OUT.jpg FRAMES(a,b,c) NAME=POSES.npz:key [NAME=POSES.npz:key ...] [--h 300]      (from the work folder)"""
import sys, numpy as np, cv2
from scipy.spatial.transform import Rotation as Rot
import dual as D
av = sys.argv[1:]; H_ = int(av[av.index('--h')+1]) if '--h' in av else 300; args = [a for i, a in enumerate(av) if not a.startswith('--') and not (i and av[i-1] == '--h')]
Z = np.load(args[0]); P = Z['pts']; wl = float(Z['wl']) if 'wl' in Z.files else 1.; frames = [int(f) for f in args[2].split(',')]
poses = [(a.split('=')[0], np.load(a.split('=')[1].split(':')[0])[a.split(':')[1]]) for a in args[3:]]
BGR = {}
for c in ('rs', 'zed'):
    t = Z[c].astype(np.float32).copy(); ok = np.isfinite(t[:, 0]); t[~ok] = 0; t[:, 0] /= wl
    BGR[c] = (np.clip(cv2.cvtColor(t[None], cv2.COLOR_Lab2BGR)[0], 0, 1)*255).astype(np.uint8); BGR[c][~ok] = (128, 128, 128)
rows = []
for i in frames:
    tiles = []
    for c in ('rs', 'zed'):
        kk = i if c == 'rs' else D.zed_for_rs(i)[0]; img = D.frame(c, kk); dm = D.depth(c, kk); Hh, Ww = img.shape[:2]; box = None; outs = []
        for name, X in poses:
            x = X[i]; R = Rot.from_rotvec(x[:3]).as_matrix(); uv, z = D.project(c, P@R.T+x[3:]); u, v = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
            ok = (u >= 1) & (u < Ww-1) & (v >= 1) & (v < Hh-1) & (z > .1)
            if box is None and ok.sum() > 20:
                s = int(max(np.ptp(u[ok]), np.ptp(v[ok]))*.62)+12; cu, cv_ = int(np.median(u[ok])), int(np.median(v[ok])); box = (max(cv_-s, 0), min(cv_+s, Hh), max(cu-s, 0), min(cu+s, Ww))
            ov = (img*.45).astype(np.uint8); idx = np.flatnonzero(ok); idx = idx[np.argsort(-z[idx])]; do = dm[v[idx], u[idx]]; idx = idx[~((do > .1) & (do < z[idx]-.010))]
            for j in idx: cv2.circle(ov, (int(u[j]), int(v[j])), 2, BGR[c][j].tolist(), -1)
            outs.append((name, ov))
        if box is None: continue
        y0, y1, x0, x1 = box
        for name, im in [(f'{c} {kk} raw', img)]+outs:
            t = cv2.resize(im[y0:y1, x0:x1], (int(H_*(x1-x0)/(y1-y0)), H_), interpolation=cv2.INTER_CUBIC); cv2.putText(t, name, (4, 16), 0, .5, (255, 255, 255), 1, cv2.LINE_AA); tiles.append(t)
    if tiles: rows.append(np.hstack(tiles))
w = max(r.shape[1] for r in rows); cv2.imwrite(args[1], np.vstack([np.pad(r, ((0, 0), (0, w-r.shape[1]), (0, 0))) for r in rows]), [cv2.IMWRITE_JPEG_QUALITY, 88]); print('wrote', args[1])
