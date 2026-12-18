"""Shared loaders for a dual RealSense D435i + ZED Mini recording (perception/dual_cam_rec.py format: rs_color.mp4, zed_left_color.mp4,
rs_depth/ + zed_left_depth/ uint16-mm PNGs aligned to each colour image, rs_frames.csv, zed_left_frames.csv, meta.json).
Two folders, both from the environment:
   DUAL_WORK  the work folder of one recording (default: the current directory): extr.npz, frames/, wilor_*.npz and every output
   DUAL_REC   the recording folder (default: the path prep.py wrote into DUAL_WORK/rec.txt)
take.json in DUAL_WORK: {task, hand, bands} - which object scene (pip_model.py), which human hand was recorded (HAND / MIRROR / M3 below).
World = the ChArUco board in the recording (prep.py: extr.npz), z up out of the table. Sync = capture time (RS color_time_ms / ZED
image_time_ns, both host epoch). Depth: true = s*obs + b per camera (prep.py fits it on the board plane; the ZED neural depth reads ~11 mm short)."""
import csv, json, os
from pathlib import Path
import numpy as np, cv2

C = Path(__file__).resolve().parent                      # code folder
S = Path(os.environ.get('DUAL_WORK', '.')).resolve()     # work folder (data)
_rec = os.environ.get('DUAL_REC') or ((S/'rec.txt').read_text().strip() if (S/'rec.txt').exists() else '')
if not _rec: raise SystemExit(f'dual.py: no recording: set DUAL_REC, or run prep.py REC {S} first (it writes rec.txt)')
REC = Path(_rec).resolve()
if not (S/'extr.npz').exists(): raise SystemExit(f'dual.py: {S}/extr.npz missing: run prep.py REC {S} first (or set DUAL_WORK / cd into the work folder)')
E = dict(np.load(S/'extr.npz'))
# the take's settings (run.sh writes take.json from DUAL_TASK / DUAL_HAND / DUAL_BANDS on its first run; the environment wins when set)
TAKE = json.loads((S/'take.json').read_text()) if (S/'take.json').exists() else {}
HAND = os.environ.get('DUAL_HAND') or TAKE.get('hand', 'right')   # the recorded human hand
assert HAND in ('right', 'left'), HAND
MIRROR = HAND == 'right'   # the scene's glove hand (right_*) is a physical LEFT hand: a right-hand take is mirrored onto it, a left-hand take is used as it is
M3 = np.diag([1., -1. if MIRROR else 1., 1.])   # human hand in the object frame -> robot hand in the object frame (y -> -y when mirrored)
K = {'rs': E['Krs'], 'zed': E['Kz']}
T_cw = {'rs': E['T_rs_w'], 'zed': E['T_zed_w']}      # camera <- world
T_wc = {'rs': E['T_w_rs'], 'zed': E['T_w_zed']}      # world <- camera
_meta = json.loads((REC/'meta.json').read_text()) if (REC/'meta.json').exists() else {}
_ci = _meta.get('realsense', {}).get('color_intrinsics', {})
SIZE = {'rs': (int(_ci.get('width', 848)), int(_ci.get('height', 480))), 'zed': tuple(int(v) for v in _meta.get('zed', {}).get('size', (1280, 720)))}
_rs = list(csv.DictReader(open(REC/'rs_frames.csv'))); _zd = list(csv.DictReader(open(REC/'zed_left_frames.csv')))
T_RS = np.array([float(r['color_time_ms'])/1e3 for r in _rs]); T_ZED = np.array([int(r['image_time_ns'])/1e9 for r in _zd])
T0 = T_RS[0]
DEPTH = {'rs': [r['depth_png'] for r in _rs], 'zed': [r['depth_png'] for r in _zd]}
N = {'rs': len(_rs), 'zed': len(_zd)}
FPS = float(1./np.median(np.diff(T_RS)))


_bad = json.loads((S/'bad_frames.json').read_text()) if (S/'bad_frames.json').exists() else {}
BAD = {c: np.array(sorted(_bad.get(c, [])), int) for c in ('rs', 'zed')}   # corrupted frames (bad_frames.py; run.sh's prep stage writes the file)
_ZG = np.setdiff1d(np.arange(len(T_ZED)), BAD['zed'])                      # the ZED frames that may be used


def zed_for_rs(i):
    """nearest usable ZED frame to RS frame i (capture time) and the offset (s)."""
    j = int(_ZG[np.argmin(np.abs(T_ZED[_ZG]-T_RS[i]))]); return j, T_ZED[j]-T_RS[i]


def zed_interp(i):
    """usable ZED frames bracketing RS frame i's capture time and the weight of the later one (for interpolating per-frame ZED quantities)."""
    t = T_RS[i]; k = int(np.searchsorted(T_ZED[_ZG], t)); k = min(max(k, 1), len(_ZG)-1); j0, j1 = int(_ZG[k-1]), int(_ZG[k]); w = (t-T_ZED[j0])/(T_ZED[j1]-T_ZED[j0])
    return j0, j1, float(np.clip(w, 0, 1))


# true = s*obs + b (m). extr.npz of prep.py carries the fit of this recording; without it no correction
if any(f'depth_fix_{c}' not in E for c in ('rs', 'zed')): print('WARNING dual.py: extr.npz has no depth_fix_* keys (written before prep.py stored them): NO depth correction is applied; the ZED reads ~12 mm short', flush=True)   # (12-15) this silently shifted a whole track
DEPTH_FIX = {c: tuple(float(v) for v in E.get(f'depth_fix_{c}', (1., 0.))) for c in ('rs', 'zed')}


def depth(cam, i, raw=False):
    d = cv2.imread(str(REC/DEPTH[cam][i]), cv2.IMREAD_UNCHANGED).astype(np.float32)*1e-3; s, b = (1., 0.) if raw else DEPTH_FIX[cam]
    return np.where(d > 0, d*s+b, 0.).astype(np.float32)


def backproject(cam, d, mask=None, stride=1):
    """depth (m) -> world points (n, 3) + pixel (v, u)."""
    v, u = np.nonzero((d > .1) & (d < 2.) & (True if mask is None else mask))
    if stride > 1: v, u = v[::stride], u[::stride]
    P = (np.linalg.inv(K[cam])@np.stack([u, v, np.ones_like(u)]).astype(np.float64)).T*d[v, u][:, None]
    return P@T_wc[cam][:3, :3].T+T_wc[cam][:3, 3], v, u


def project(cam, Pw):
    Pc = Pw@T_cw[cam][:3, :3].T+T_cw[cam][:3, 3]; q = Pc@K[cam].T; return q[:, :2]/q[:, 2:3], Pc[:, 2]


def frame(cam, i):
    return cv2.imread(str(S/'frames'/cam/f'{i:06d}.jpg'))
