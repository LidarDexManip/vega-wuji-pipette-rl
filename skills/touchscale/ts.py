"""(12-18) Shared loader for a TouchScale work folder (ts_prep.py). Frame = the head video's frame index; every 3D quantity of the
single-view stages (hand, object, retarget inputs) is in the HEAD CAMERA frame of its own video frame (x right, y down, z forward, m): the
head moves, and the retarget only needs the hand relative to the object, so no world frame is made for it. ego.npz (ts_ego.py), when it
exists, carries the camera pose per frame in a table frame (z up) for whatever needs a world path.
   DUAL_WORK = the work folder (default: the current directory)."""
import json, os
from pathlib import Path
import numpy as np, cv2

S = Path(os.environ.get('DUAL_WORK', '.')).resolve()
TAKE = json.loads((S/'take.json').read_text()); CAM = json.loads((S/'cam.json').read_text())
K = np.array(CAM['K'], float); SIZE = tuple(CAM['size']); REC = Path((S/'rec.txt').read_text().strip())
HAND = TAKE.get('hand', 'left'); MIRROR = HAND == 'right'; M3 = np.diag([1., -1. if MIRROR else 1., 1.])
_dz = np.load(S/'depth.npz'); DEP = _dz['depth']; FRAMES = _dz['frames']; F0 = int(FRAMES[0]); FPS = 30.


def depth(i):
    """depth (m, float32, 0 = no reading) of head frame i"""
    return DEP[i-F0].astype(np.float32)*1e-3


def frame(i, view='head'):
    return cv2.imread(str(S/'frames'/view/f'{i:06d}.jpg'))


def project(P):
    """camera-frame points (n, 3) -> pixels (n, 2), depth (n,)"""
    q = P@K.T; return q[:, :2]/q[:, 2:3], P[:, 2]


def backproject(d, mask=None, stride=1):
    v, u = np.nonzero((d > .1) & (d < 2.) & (True if mask is None else mask))
    if stride > 1: v, u = v[::stride], u[::stride]
    P = (np.linalg.inv(K)@np.stack([u, v, np.ones_like(u)]).astype(np.float64)).T*d[v, u][:, None]
    return P, v, u
