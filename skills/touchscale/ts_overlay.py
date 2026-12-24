"""(12-18) Check images for a TouchScale work folder: per chosen head frame a crop around the hand with the tracked pipette drawn on it
(display mesh outline in yellow, hook in magenta, eject button in cyan, plunger cap in blue) and the fused hand keypoints.
   cd WORK && .venv-rl-head/bin/python -I <repo>/skills/touchscale/ts_overlay.py PIP.npz OUT.jpg 110,120,130 [--key x_raw] [--cols 4] [--crop 360]"""
import argparse, sys
from pathlib import Path
import numpy as np, cv2, mujoco
from scipy.spatial.transform import Rotation as Rot
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'dual_rgbd'))
import ts as T, pip_model as pm

p = argparse.ArgumentParser(); p.add_argument('pip'); p.add_argument('out'); p.add_argument('frames'); p.add_argument('--key', default='x_raw'); p.add_argument('--cols', type=int, default=4); p.add_argument('--crop', type=int, default=360)
p.add_argument('--hand', default='hand_cam.npz'); a = p.parse_args()
m = mujoco.MjModel.from_xml_path(str(pm.TASK/'scene.xml')); d = mujoco.MjData(m); mujoco.mj_kinematics(m, d); ob = m.body('right_object').id; PARTS = []
for g in range(m.ngeom):
    if m.geom_bodyid[g] != ob or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or m.geom_group[g] != 1: continue
    mi = m.geom_dataid[g]; v = m.mesh_vert[m.mesh_vertadr[mi]:m.mesh_vertadr[mi]+m.mesh_vertnum[mi]]; f = m.mesh_face[m.mesh_faceadr[mi]:m.mesh_faceadr[mi]+m.mesh_facenum[mi]]
    R = np.zeros(9); mujoco.mju_quat2Mat(R, m.geom_quat[g]); nm = m.geom(g).name
    col = (255, 0, 255) if 'hook' in nm else (255, 255, 0) if 'eject_button' in nm else (255, 80, 0) if 'plunger_cap' in nm else (0, 255, 255)
    PARTS.append((nm, v@R.reshape(3, 3).T+m.geom_pos[g], f, col))
PW = dict(np.load(T.S/a.pip)); H = dict(np.load(T.S/a.hand)); pf = [int(f) for f in PW['frames']]; hf = [int(f) for f in H['frames']]
CH = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (0, 9), (9, 10), (10, 11), (11, 12), (0, 13), (13, 14), (14, 15), (15, 16), (0, 17), (17, 18), (18, 19), (19, 20)]
tiles = []; C = a.crop
for i in [int(q) for q in a.frames.split(',')]:
    im = T.frame(i); x = PW[a.key][pf.index(i)]; R = Rot.from_rotvec(x[:3]).as_matrix(); t = x[3:6]; ov = im.copy()
    for nm, v, f, col in PARTS:   # filled silhouette per part, then outlines
        uv, z = T.project(v@R.T+t); mk = np.zeros(im.shape[:2], np.uint8); cv2.fillPoly(mk, list(np.round(uv[f]).astype(np.int32)), 1)
        cs, _ = cv2.findContours(mk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); cv2.drawContours(ov, cs, -1, col, 1)
    J = H['joints'][hf.index(i)]; uv, _ = T.project(J)
    for a_, b_ in CH: cv2.line(ov, tuple(np.round(uv[a_]).astype(int)), tuple(np.round(uv[b_]).astype(int)), (60, 200, 60), 1)
    c = T.project((R@pm.CTR+t)[None])[0][0]; x0 = int(np.clip(c[0]-C//2, 0, T.SIZE[0]-C)); y0 = int(np.clip(c[1]-C//2-C//6, 0, T.SIZE[1]-C))
    tl = np.concatenate([im[y0:y0+C, x0:x0+C], ov[y0:y0+C, x0:x0+C]], 1); cv2.putText(tl, f'{i}  t={i/30:.2f}s', (5, 18), 0, .55, (0, 0, 255), 2); tiles.append(tl)
while len(tiles) % a.cols: tiles.append(np.zeros_like(tiles[0]))
cv2.imwrite(str(Path(a.out).resolve()), np.concatenate([np.concatenate(tiles[r:r+a.cols], 1) for r in range(0, len(tiles), a.cols)], 0), [cv2.IMWRITE_JPEG_QUALITY, 88])
