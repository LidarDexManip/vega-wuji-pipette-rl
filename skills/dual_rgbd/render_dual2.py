"""Alignment check of the dual-view retarget: the Wuji glove hand + object (kinematic; for a right-hand take mirrored back to the right hand) rendered from the
CALIBRATED RealSense and ZED cameras (pipette pose in camera c = T_c_world . T_world_pipette; MuJoCo pinhole with the real fy, principal-point
offset applied as an image shift) over the recorded frames; magenta = rendered outline.
   MUJOCO_GL=egl .venv-rl-head/bin/python render_dual.py RET.npz PIP.npz OUT.jpg frames(comma) [--mp4 OUT.mp4 --range a:b:step] [--task T]"""
import argparse, os, subprocess, shutil
os.environ.setdefault('MUJOCO_GL', 'egl')
from pathlib import Path
import numpy as np, mujoco, cv2
from scipy.spatial.transform import Rotation as Rot
import dual as D, pip_model as pm

p = argparse.ArgumentParser(); p.add_argument('ret'); p.add_argument('pip'); p.add_argument('out'); p.add_argument('frames'); p.add_argument('--mp4', default='')
p.add_argument('--range', default=''); p.add_argument('--task', default=str(Path(__file__).resolve().parents[2]/'tasks/task_p01L4vtecG_left_take4_rpv') if pm.TASK.name == 'task_p01L4vtecG_left_take4_rp' else str(pm.TASK), help='the _rp pipette: the scene with the recorded pipette\'s short nozzle; another object: the take\'s task')
p.add_argument('--key', default='touch'); p.add_argument('--tile', type=int, default=360); p.add_argument('--raw', action='store_true', help='also the raw crop beside each overlay'); a = p.parse_args()
R_ = np.load(a.ret, allow_pickle=True); X = R_[a.key]; FRM = list(R_['frames']); PX = np.load(a.pip)['x']
spec = mujoco.MjSpec.from_file(str(Path(a.task)/'scene.xml')); spec.body('right_object').add_camera(name='cv', pos=[0, 0, .3], quat=[1, 0, 0, 0])
spec.visual.global_.offwidth = 1280; spec.visual.global_.offheight = 720; m = spec.compile(); d = mujoco.MjData(m)
ob, wb = m.body('right_object').id, m.body('right_wrist').id; cid = m.camera('cv').id
keep = {ob} | {m.body(b_).id for b_ in ('plunger_carrier', 'pipette_plunger') if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b_) >= 0}
for b in range(m.nbody):
    x = b
    while x not in (0, wb): x = m.body_parentid[x]
    if x == wb: keep.add(b)
m.geom_rgba[[i for i in range(m.ngeom) if m.geom_bodyid[i] not in keep], 3] = 0.
fj = [int(m.actuator(i).trnid[0]) for i in range(7, 27)]; fadr = np.array([m.jnt_qposadr[j] for j in fj]); oq = m.jnt_qposadr[m.body_jntadr[ob]]; pc = m.jnt_qposadr[m.joint('pc_x').id] if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, 'pc_x') >= 0 else None   # the pipette's plunger carrier
REN = {c: (mujoco.Renderer(m, D.SIZE[c][1], D.SIZE[c][0]), mujoco.Renderer(m, D.SIZE[c][1], D.SIZE[c][0])) for c in ('rs', 'zed')}
for c in REN: REN[c][1].enable_segmentation_rendering()
opt = mujoco.MjvOption(); opt.geomgroup[:] = [0, 1, 0, 0, 0, 0]
MIR = D.MIRROR; Mr = np.diag([1., -1. if MIR else 1., 1.]); Dx = np.diag([-1. if MIR else 1., 1., 1.]); CVMJ = np.diag([1., -1., -1.])   # a left-hand take: the scene is not a mirror image, no flip


def place(x):
    d.qpos[:] = m.qpos0; d.qpos[fadr] = x[6:]; mujoco.mj_kinematics(m, d); Ww = np.eye(4); Ww[:3, :3] = d.xmat[wb].reshape(3, 3); Ww[:3, 3] = d.xpos[wb]
    Wp = np.eye(4); Wp[:3, :3] = Rot.from_rotvec(x[:3]).as_matrix(); Wp[:3, 3] = x[3:6]; O = Ww@np.linalg.inv(Wp)
    d.qpos[oq:oq+3] = O[:3, 3]; qq = np.zeros(4); mujoco.mju_mat2Quat(qq, O[:3, :3].reshape(-1)); d.qpos[oq+3:oq+7] = qq
    if pc is not None: d.qpos[pc:pc+3] = O[:3, 3]; d.qpos[pc+3:pc+6] = Rot.from_matrix(O[:3, :3]).as_euler('XYZ')


def shot(c, Pv):   # Pv: pipette pose in camera c (right-hand world) -> mirrored camera in the left-hand scene, image flipped back
    Wd, Hd = D.SIZE[c]; K = D.K[c]; m.cam_fovy[cid] = np.degrees(2*np.arctan(Hd/2/K[1, 1]))
    Rp, tp = Pv[:3, :3], Pv[:3, 3]; Rc, tc = Rp.T, -Rp.T@tp; q = np.zeros(4); mujoco.mju_mat2Quat(q, ((Mr@Rc@Dx)@CVMJ).reshape(-1)); m.cam_pos[cid] = Mr@tc; m.cam_quat[cid] = q
    mujoco.mj_kinematics(m, d); mujoco.mj_camlight(m, d); r, rs = REN[c]; r.update_scene(d, camera=cid, scene_option=opt); px = r.render()[:, ::(-1 if MIR else 1)].copy()
    rs.update_scene(d, camera=cid, scene_option=opt); fg = rs.render()[..., 0][:, ::(-1 if MIR else 1)] >= 0
    Mt = np.float32([[1, 0, K[0, 2]-Wd/2], [0, 1, K[1, 2]-Hd/2]])   # principal point offset
    return cv2.warpAffine(px, Mt, (Wd, Hd)), cv2.warpAffine(fg.astype(np.uint8), Mt, (Wd, Hd)) > 0


def x2T(x): M = np.eye(4); M[:3, :3] = Rot.from_rotvec(x[:3]).as_matrix(); M[:3, 3] = x[3:]; return M


CEN = {}


def row(i):
    j = FRM.index(min(FRM, key=lambda q: abs(q-i))); place(X[j]); tiles = []; Tw = x2T(PX[i])
    for c in ('rs', 'zed'):
        k = i if c == 'rs' else D.zed_for_rs(i)[0]; sim, fg = shot(c, D.T_cw[c]@Tw); vid = cv2.cvtColor(D.frame(c, k), cv2.COLOR_BGR2RGB)
        ov = vid.copy(); ov[fg] = (.4*vid[fg]+.6*sim[fg]).astype(np.uint8); e = cv2.Canny(fg.astype(np.uint8)*255, 50, 150) > 0; ov[e] = (255, 0, 255)
        ys, xs = np.nonzero(fg)
        if len(xs): cx, cy = int(np.median(xs)), int(np.median(ys))
        else: cx, cy = D.SIZE[c][0]//2, D.SIZE[c][1]//2
        CEN[c] = np.array([cx, cy], float) if c not in CEN else .92*CEN[c]+.08*np.array([cx, cy]); cx, cy = int(CEN[c][0]), int(CEN[c][1])   # steady crop for videos
        s = 150 if c == 'rs' else 210; H_, W_ = ov.shape[:2]; y0, x0 = int(np.clip(cy-s, 0, H_-2*s)), int(np.clip(cx-s, 0, W_-2*s))
        crop = cv2.resize(ov[y0:y0+2*s, x0:x0+2*s], (a.tile, a.tile)); full = cv2.resize(vid if c == 'rs' else vid, (int(a.tile*W_/H_), a.tile))
        if a.raw: rawc = cv2.resize(vid[y0:y0+2*s, x0:x0+2*s], (a.tile, a.tile)); cv2.putText(rawc, f'{"RealSense" if c == "rs" else "ZED"} frame {k}', (5, 18), 0, .5, (255, 255, 255), 1, cv2.LINE_AA); tiles.append(rawc)
        cv2.putText(crop, 'Wuji retarget overlay' if a.raw else f'{"RealSense" if c == "rs" else "ZED"} {k}', (5, 18), 0, .5, (255, 255, 255), 1, cv2.LINE_AA); tiles.append(crop)
    return np.concatenate(tiles, 1)


frames = [int(q) for q in a.frames.split(',')] if a.frames else []
if frames:
    rows = [row(i) for i in frames]; cols = 2 if len(rows) > 3 else 1; rows += [np.full_like(rows[0], 255)]*((-len(rows)) % cols)
    cv2.imwrite(a.out, cv2.cvtColor(np.concatenate([np.concatenate(rows[k:k+cols], 1) for k in range(0, len(rows), cols)], 0), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88]); print('wrote', a.out)
if a.mp4:
    rg = [int(q) for q in a.range.split(':')] if a.range else [FRM[0], FRM[-1]+1, 1]; tmp = Path(a.mp4).with_suffix('.frames'); tmp.mkdir(exist_ok=True)
    for k, i in enumerate(range(*rg)): cv2.imwrite(str(tmp/f'{k:05d}.jpg'), cv2.cvtColor(row(i), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', str(30/rg[2]), '-i', str(tmp/'%05d.jpg'), '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '23', '-g', '10', '-movflags', '+faststart', a.mp4], check=True); shutil.rmtree(tmp); print('wrote', a.mp4)
