"""big overlay of the object model outline (pip_model.py: pipette or the take's other object) on both views.  bigov.py NPZ:key OUT.jpg frame [dz_mm]"""
import sys, numpy as np, cv2
from scipy.spatial.transform import Rotation as Rot
import dual as D, pip_model as pm
f, k = sys.argv[1].split(':'); i = int(sys.argv[3]); dz = float(sys.argv[4])*1e-3 if len(sys.argv) > 4 else 0.
x = np.load(f)[k][i]; R = Rot.from_rotvec(x[:3]).as_matrix(); t = x[3:]+R[:, 2]*dz; P, L = pm.sample(20000, seed=1); zz = np.linspace(-.035, -.127, 60); ROD = np.c_[np.full(60, pm.C_X), np.zeros(60), zz] if pm.HAS_NOZZLE else np.zeros((0, 3))   # the pipette's nozzle rod
tiles = []
for c in ('rs', 'zed'):
    kk = i if c == 'rs' else D.zed_for_rs(i)[0]; img = D.frame(c, kk); H, W = img.shape[:2]; uv, z = D.project(c, np.r_[P, ROD]@R.T+t); m = np.zeros((H, W), np.uint8)
    u, v = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int); ok = (u >= 0) & (u < W) & (v >= 0) & (v < H); m[v[ok], u[ok]] = 255
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)); cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); ov = img.copy(); cv2.drawContours(ov, cs, -1, (0, 255, 255), 1)
    cu, cv_ = uv[:len(P)].mean(0).astype(int); s = 230 if c == 'rs' else 300; y0, x0 = int(np.clip(cv_-s, 0, max(H-2*s, 0))), int(np.clip(cu-s, 0, max(W-2*s, 0))); crop = ov[y0:y0+2*s, x0:x0+2*s]
    crop = cv2.resize(crop, (700, int(700*crop.shape[0]/crop.shape[1]))); cv2.putText(crop, f'{c} {kk} dz {dz*1e3:.0f} mm', (6, 20), 0, .6, (255, 255, 255), 1); tiles.append(crop)
h = min(t_.shape[0] for t_ in tiles); cv2.imwrite(sys.argv[2], np.concatenate([t_[:h] for t_ in tiles], 1), [cv2.IMWRITE_JPEG_QUALITY, 88])
