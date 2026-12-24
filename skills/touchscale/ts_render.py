"""(12-18) Alignment check of TouchScale retargets: the Wuji glove hand + pipette rendered from the head camera (pipette pose in the camera =
pip_cam.npz; MuJoCo pinhole with the real fy, principal-point offset as an image shift) over the head frame, one column per retarget,
magenta = rendered outline; the palm-side wrist camera frame at the end of the row (not calibrated to the hand: for looking only).
   cd WORK && MUJOCO_GL=egl .venv-rl-head/bin/python -I ts_render.py OUT.jpg 120,150 NAME=RET.npz [NAME=RET.npz ...] [--mp4 OUT.mp4 --range a:b] [--tile 360]"""
import argparse, os, subprocess, shutil, sys
os.environ.setdefault('MUJOCO_GL', 'egl')
from pathlib import Path
import numpy as np, mujoco, cv2
from scipy.spatial.transform import Rotation as Rot
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'dual_rgbd'))
import ts as T, pip_model as pm

p = argparse.ArgumentParser(); p.add_argument('out'); p.add_argument('frames'); p.add_argument('rets', nargs='+'); p.add_argument('--mp4', default=''); p.add_argument('--range', default='')
p.add_argument('--pip', default='pip_cam.npz'); p.add_argument('--tile', type=int, default=360); p.add_argument('--key', default='touch'); p.add_argument('--no-wrist', action='store_true'); a = p.parse_args()
RETS = []
for s in a.rets:
    nm, f = s.split('=', 1); z = np.load(f, allow_pickle=True); RETS.append((nm, z[a.key], [int(v) for v in z['video_frames']]))
PW = np.load(T.S/a.pip); PF = [int(v) for v in PW['frames']]; PX = PW['x']
spec = mujoco.MjSpec.from_file(str(pm.TASK/'scene.xml')); spec.body('right_object').add_camera(name='cv', pos=[0, 0, .3], quat=[1, 0, 0, 0])
spec.visual.global_.offwidth = 1280; spec.visual.global_.offheight = 720; m = spec.compile(); d = mujoco.MjData(m)
ob, wb = m.body('right_object').id, m.body('right_wrist').id; cid = m.camera('cv').id; keep = {ob}
for b in range(m.nbody):
    x = b
    while x not in (0, wb): x = m.body_parentid[x]
    if x == wb: keep.add(b)
m.geom_rgba[[i for i in range(m.ngeom) if m.geom_bodyid[i] not in keep], 3] = 0.
fj = [int(m.actuator(i).trnid[0]) for i in range(7, 27)]; fadr = np.array([m.jnt_qposadr[j] for j in fj]); oq = m.jnt_qposadr[m.body_jntadr[ob]]
Wd, Hd = T.SIZE; REN = (mujoco.Renderer(m, Hd, Wd), mujoco.Renderer(m, Hd, Wd)); REN[1].enable_segmentation_rendering()
opt = mujoco.MjvOption(); opt.geomgroup[:] = [0, 1, 0, 0, 0, 0]; CVMJ = np.diag([1., -1., -1.])


def place(x):
    d.qpos[:] = m.qpos0; d.qpos[fadr] = x[6:]; mujoco.mj_kinematics(m, d); Ww = np.eye(4); Ww[:3, :3] = d.xmat[wb].reshape(3, 3); Ww[:3, 3] = d.xpos[wb]
    Wp = np.eye(4); Wp[:3, :3] = Rot.from_rotvec(x[:3]).as_matrix(); Wp[:3, 3] = x[3:6]; O = Ww@np.linalg.inv(Wp)
    d.qpos[oq:oq+3] = O[:3, 3]; qq = np.zeros(4); mujoco.mju_mat2Quat(qq, O[:3, :3].reshape(-1)); d.qpos[oq+3:oq+7] = qq


def shot(Pv):   # Pv: pipette pose in the head camera (OpenCV axes)
    K = T.K; m.cam_fovy[cid] = np.degrees(2*np.arctan(Hd/2/K[1, 1])); Rp, tp = Pv[:3, :3], Pv[:3, 3]; Rc, tc = Rp.T, -Rp.T@tp
    q = np.zeros(4); mujoco.mju_mat2Quat(q, (Rc@CVMJ).reshape(-1)); m.cam_pos[cid] = tc; m.cam_quat[cid] = q
    mujoco.mj_kinematics(m, d); mujoco.mj_camlight(m, d); r, rs = REN; r.update_scene(d, camera=cid, scene_option=opt); px = r.render().copy()
    rs.update_scene(d, camera=cid, scene_option=opt); fg = rs.render()[..., 0] >= 0; Mt = np.float32([[1, 0, K[0, 2]-Wd/2], [0, 1, K[1, 2]-Hd/2]])
    return cv2.warpAffine(px, Mt, (Wd, Hd)), cv2.warpAffine(fg.astype(np.uint8), Mt, (Wd, Hd)) > 0


CEN = {}


def row(i):
    Pv = np.eye(4); x = PX[PF.index(i)]; Pv[:3, :3] = Rot.from_rotvec(x[:3]).as_matrix(); Pv[:3, 3] = x[3:]; vid = cv2.cvtColor(T.frame(i), cv2.COLOR_BGR2RGB)
    ctr = T.project((Pv[:3, :3]@pm.CTR+Pv[:3, 3])[None])[0][0]; CEN['c'] = ctr if 'c' not in CEN else .85*CEN['c']+.15*ctr; cx, cy = CEN['c']; s = 170
    y0, x0 = int(np.clip(cy-s-40, 0, Hd-2*s)), int(np.clip(cx-s, 0, Wd-2*s)); cut = lambda im: cv2.resize(im[y0:y0+2*s, x0:x0+2*s], (a.tile, a.tile))
    raw = cut(vid); cv2.putText(raw, f'head frame {i}  t={i/30:.2f} s', (6, 20), 0, .55, (255, 255, 255), 2, cv2.LINE_AA); tiles = [raw]
    for nm, X, F in RETS:
        place(X[F.index(i)]); sim, fg = shot(Pv); ov = vid.copy(); ov[fg] = (.35*vid[fg]+.65*sim[fg]).astype(np.uint8); e = cv2.Canny(fg.astype(np.uint8)*255, 50, 150) > 0; ov[e] = (255, 0, 255)
        t_ = cut(ov); cv2.putText(t_, nm, (6, 20), 0, .6, (255, 255, 255), 2, cv2.LINE_AA); tiles.append(t_)
    if not a.no_wrist:
        w = cv2.cvtColor(T.frame(i, 'wrist'), cv2.COLOR_BGR2RGB); w = cv2.resize(w, (int(a.tile*w.shape[1]/w.shape[0]), a.tile)); cv2.putText(w, 'palm-side wrist camera', (6, 20), 0, .55, (255, 255, 255), 2, cv2.LINE_AA); tiles.append(w)
    return np.concatenate(tiles, 1)


frames = [int(q) for q in a.frames.split(',')] if a.frames else []
if frames:
    rows = [row(i) for i in frames]; cv2.imwrite(a.out, cv2.cvtColor(np.concatenate(rows, 0), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 86]); print('wrote', a.out)
if a.mp4:
    rg = [int(q) for q in a.range.split(':')]; tmp = Path(a.mp4).with_suffix('.frames'); tmp.mkdir(exist_ok=True); CEN.clear()
    for k, i in enumerate(range(*rg)): cv2.imwrite(str(tmp/f'{k:05d}.jpg'), cv2.cvtColor(row(i), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', '30', '-i', str(tmp/'%05d.jpg'), '-vf', 'scale=trunc(iw/2)*2:trunc(ih/2)*2', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '23', '-g', '10', '-movflags', '+faststart', a.mp4], check=True)
    shutil.rmtree(tmp); print('wrote', a.mp4)
