"""hook direction relative to the RealSense camera: beta = 0 toward the camera, +90 right (image), 180 away, -90 left.  beta.py NPZ:key ... """
import sys
import numpy as np
from scipy.spatial.transform import Rotation as R
import dual as D
EXP = [(450, 500, 0), (540, 590, -90), (600, 680, 180), (690, 720, 90), (730, 790, 0), (800, 840, -90), (850, 890, 180), (900, 940, 90), (950, 980, 0), (990, 1000, 90), (1010, 1050, 180),
       (1060, 1100, -90), (1110, 1150, 0), (1160, 1190, 90), (1200, 1240, 180), (1250, 1260, -90), (1270, 1280, 0)]
Rc = D.T_cw['rs'][:3, :3]


def beta(X):
    h = R.from_rotvec(X[:, :3]).apply([1., 0, 0])@Rc.T; return np.degrees(np.arctan2(h[:, 0], -h[:, 2]))


if __name__ == '__main__':
    B = {}
    for a in sys.argv[1:]: f, k = a.split(':'); B[a] = beta(np.load(f)[k])
    wrap = lambda d: (d+180) % 360-180
    print('frames      expected | ' + ' | '.join('%-22s' % a[-22:] for a in B))
    for a_, b_, e in EXP:
        row = []
        for nm, b in B.items():
            seg = b[a_:b_+1]; m = np.degrees(np.arctan2(np.sin(np.radians(seg)).mean(), np.cos(np.radians(seg)).mean())); err = np.abs(wrap(seg-e))
            row.append('mean %6.0f err p50 %3.0f max %3.0f' % (m, np.median(err), err.max()))
        print('%4d-%4d   %5d    | ' % (a_, b_, e) + ' | '.join(row))
    for nm, b in B.items():
        allerr = np.concatenate([np.abs(wrap(b[a_:b_+1]-e)) for a_, b_, e in EXP]); print(nm, ': |beta - expected| p50 %.0f p90 %.0f deg, > 60 deg on %d of %d annotated frames' % (np.median(allerr), np.percentile(allerr, 90), (allerr > 60).sum(), len(allerr)))
