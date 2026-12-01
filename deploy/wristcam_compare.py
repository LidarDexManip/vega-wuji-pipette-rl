"""What the real wrist D405s see of the hands vs what the student's simulated wrist cameras see, at the SAME arm and finger angles.

Simulation: the task scene with the student's two wrist cameras (rl/vega_extras.load_model, extras.student.depth: the 'yaw-23' bracket),
the robot only (furniture / objects hidden: the real cameras do not face the scene's table here), the Wuji hand meshes (assets/wuji),
rendered at 640 x 480 with the D405's focal length. Real: the median depth of a deploy/hw/d405_capture.py burst.
Compared on the NEAR pixels (< --near m: the own hand / fingers): which real camera is which wrist, and the real camera pose on the wrist
that best explains the real depth (render-and-compare: roll / pitch / yaw about the trained camera's own axes, then the position in the
wrist frame) = how the installed mount differs from the trained one (training randomised +-5 mm, +-3 deg).

  MUJOCO_GL=egl .venv-rl-head/bin/python -I deploy/wristcam_compare.py D405.npz ARMS.json HANDS.jsonl [--out DIR]
"""
from __future__ import annotations

import argparse, json, math, sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation as Rot

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'rl')]
from deploy import scene as S          # noqa: E402
S.patch_training_loaders()
import vega_extras as X                # noqa: E402

TASK = ROOT/'tasks/task_d02_straight_v3_desk'
CFG = json.loads((ROOT/'rl/configs/student_d02v3_ego_ft_mount.json').read_text())


class Sim:
    def __init__(self, arm_q, hand_q, W=160, H=120):
        import mujoco
        self.mj = mujoco; m = X.load_model(TASK/'scene.xml', CFG['extras']); self.m = m; self.W, self.H = W, H
        d = mujoco.MjData(m); r = np.load(TASK/'reference.npz'); d.qpos[:] = r['qpos_ref'][0]
        for i in range(7):
            d.qpos[m.jnt_qposadr[m.joint(f'L_arm_j{i+1}').id]] = arm_q['left'][i]; d.qpos[m.jnt_qposadr[m.joint(f'R_arm_j{i+1}').id]] = arm_q['right'][i]
        acts = [m.actuator(i).name for i in range(m.nu)]; jq = m.jnt_qposadr[m.actuator_trnid[:, 0]]
        for side, p in (('left', 'l_'), ('right', 'r_')):
            idx = [i for i, n in enumerate(acts) if n.startswith(p)]; d.qpos[jq[idx]] = hand_q[side]
        for jn in ('right_object_joint', 'left_object_joint'):   # objects out of the way
            a = m.jnt_qposadr[m.joint(jn).id]; d.qpos[a:a+3] = [5, 5, -5]
        mujoco.mj_forward(m, d); self.d = d
        # robot geoms only: bodies under the arm roots (incl. hands)
        roots = {m.body('L_arm_l1').id, m.body('R_arm_l1').id}; keep = set()
        for b in range(m.nbody):
            x = b
            while x > 0 and x not in roots: x = int(m.body_parentid[x])
            if x in roots: keep.add(b)
        for g in range(m.ngeom): m.geom_group[g] = 1 if int(m.geom_bodyid[g]) in keep and m.geom_group[g] in (1, 2) else 5
        self.cam = {s: m.camera(f'wristcam_{s}').id for s in ('right', 'left')}
        self.p0 = {s: m.cam_pos[c].copy() for s, c in self.cam.items()}; self.q0 = {s: m.cam_quat[c].copy() for s, c in self.cam.items()}
        self.fovy = float(m.cam_fovy[self.cam['right']]); m.vis.map.znear = .005/m.stat.extent
        m.vis.global_.offwidth = max(m.vis.global_.offwidth, 640); m.vis.global_.offheight = max(m.vis.global_.offheight, 480)
        self.r = {}; self.opt = mujoco.MjvOption(); self.opt.geomgroup[:] = [0, 1, 0, 0, 0, 0]

    def render(self, side, rpy_deg=(0, 0, 0), dxyz=(0, 0, 0), W=None, H=None):
        """depth (m) of the wrist camera `side` with an extra rotation (roll about the optical axis, pitch about the image horizontal,
        yaw about the image vertical: the vega_extras mount_rand convention) and an offset in the WRIST frame"""
        mj, m = self.mj, self.m; W = W or self.W; H = H or self.H; c = self.cam[side]
        R0 = Rot.from_quat(self.q0[side], scalar_first=True)
        Rx = Rot.from_euler('z', rpy_deg[0], degrees=True)*Rot.from_euler('x', rpy_deg[1], degrees=True)*Rot.from_euler('y', rpy_deg[2], degrees=True)
        m.cam_quat[c] = (R0*Rx).as_quat(scalar_first=True); m.cam_pos[c] = self.p0[side]+np.asarray(dxyz)
        mj.mj_camlight(m, self.d)
        if (W, H) not in self.r: self.r[(W, H)] = mj.Renderer(m, H, W)
        rd = self.r[(W, H)]; rd.update_scene(self.d, camera=c, scene_option=self.opt); rd.enable_depth_rendering(); z = rd.render().copy(); rd.disable_depth_rendering()
        m.cam_quat[c] = self.q0[side]; m.cam_pos[c] = self.p0[side]
        z[z > 5] = 0.; return z


def resize_depth(z, W, H):
    """nearest-valid downsample by block median"""
    h, w = z.shape; by, bx = h//H, w//W; zz = z[:H*by, :W*bx].reshape(H, by, W, bx).transpose(0, 2, 1, 3).reshape(H, W, -1)
    v = np.where(zz > 0, zz, np.nan); o = np.nanmedian(v, -1); return np.nan_to_num(o)


def cost(zr, zs, near):
    a = (zr > 0) & (zr < near); b = (zs > 0) & (zs < near)
    both = a & b; one = a ^ b; n = (a | b).sum()
    if n == 0: return 1.
    return float((np.minimum(np.abs(zr-zs)[both], .05).sum()+.05*one.sum())/n/.05)


def iou(zr, zs, near):
    a = (zr > 0) & (zr < near); b = (zs > 0) & (zs < near); return float((a & b).sum()/max(1, (a | b).sum()))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('d405'); p.add_argument('arms'); p.add_argument('hands'); p.add_argument('--out', default=None); p.add_argument('--near', type=float, default=.35)
    a = p.parse_args(); out = Path(a.out or str(Path(a.d405).with_suffix(''))+'_compare'); out.mkdir(parents=True, exist_ok=True)
    z = np.load(a.d405); meta = json.loads(str(z['meta'])); arms = json.loads(Path(a.arms).read_text())
    hands = {}
    for l in Path(a.hands).read_text().splitlines():
        dd = json.loads(l); hands[dd['side']] = np.array(dd['q_now'])
    sim = Sim({'left': arms['state/arm/left'], 'right': arms['state/arm/right']}, hands)
    real = {}
    for mt in meta:
        sn = mt['serial']; D = z[f'depth_{sn}'].astype(np.float32)*mt['depth_scale']
        Dm = np.nan_to_num(np.where((D > 0).sum(0) >= D.shape[0]//2, np.median(np.where(D > 0, D, np.nan), 0), 0.))
        K = np.array(mt['K_depth']); real[sn] = {'full': Dm, 'small': resize_depth(Dm, sim.W, sim.H), 'K': K, 'color': z[f'color_{sn}']}
    # ---- which camera is which wrist (trained mount; any roll, since one camera is rolled ~90 deg)
    rolls = np.arange(-180, 180, 15)
    assign = {}
    for sn, R in real.items():
        best = None
        for side in ('right', 'left'):
            for rl in rolls:
                c = cost(R['small'], sim.render(side, (rl, 0, 0)), a.near)
                if best is None or c < best[0]: best = (c, side, rl)
        assign[sn] = best; print(f'{sn}: best match {best[1]} wrist camera, roll {best[2]:+.0f} deg (cost {best[0]:.3f})', flush=True)
    res = {}
    for sn, (c0, side, rl) in assign.items():
        R = real[sn]
        # coarse pitch / yaw around the best roll, then a local 6-DoF refinement
        best = (c0, (rl, 0., 0.))
        for pt in range(-20, 21, 5):
            for yw in range(-20, 21, 5):
                for dr in (-10, -5, 0, 5, 10):
                    c = cost(R['small'], sim.render(side, (rl+dr, pt, yw)), a.near)
                    if c < best[0]: best = (c, (rl+dr, float(pt), float(yw)))
        x0 = np.r_[best[1], 0., 0., 0.]
        f = lambda x: cost(R['small'], sim.render(side, x[:3], x[3:]*1e-3), a.near)
        rr = minimize(f, x0, method='Nelder-Mead', options=dict(initial_simplex=np.r_[[x0], x0+np.diag([4, 4, 4, 8, 8, 8])], maxiter=400, xatol=.2, fatol=1e-4))
        x = rr.x; trained = cost(R['small'], sim.render(side), a.near)
        res[sn] = {'wrist': side, 'roll_deg': float(x[0]), 'pitch_deg': float(x[1]), 'yaw_deg': float(x[2]), 'offset_wrist_mm': [float(v) for v in x[3:]],
                   'cost_trained_mount': trained, 'cost_fitted_mount': float(rr.fun), 'near_iou_trained': iou(R['small'], sim.render(side), a.near),
                   'near_iou_fitted': iou(R['small'], sim.render(side, x[:3], x[3:]*1e-3), a.near),
                   'note': 'rotation of the INSTALLED camera vs the trained one, about the trained camera axes: roll = about the viewing axis, pitch = tilt '
                           '(about the image horizontal), yaw = pan (about the image vertical); offset in the wrist frame (x thumb side, y palm normal, z toward the forearm)'}
        print(f'{sn} on the {side} wrist: roll {x[0]:+.1f}, pitch {x[1]:+.1f}, yaw {x[2]:+.1f} deg, offset {np.round(x[3:], 1)} mm; '
              f'near-pixel IoU trained {res[sn]["near_iou_trained"]:.2f} -> fitted {res[sn]["near_iou_fitted"]:.2f}', flush=True)
    (out/'compare.json').write_text(json.dumps(res, indent=1))
    # ---- picture: per camera, real colour | real depth | sim at the trained mount | sim at the fitted mount (same 5-60 cm colour scale)
    from PIL import Image, ImageDraw
    def turbo(x):
        x = np.clip(x, 0, 1); return (255*np.stack([np.clip(1.5-np.abs(4*x-3), 0, 1), np.clip(1.5-np.abs(4*x-2), 0, 1), np.clip(1.5-np.abs(4*x-1), 0, 1)], -1)).astype(np.uint8)
    def col(zz):
        im = turbo((zz-.05)/.55); im[(zz <= 0) | (zz > a.near)] = (im[(zz <= 0) | (zz > a.near)]*.25).astype(np.uint8); im[zz <= 0] = 0; return im
    rows = []
    for sn, r_ in res.items():
        R = real[sn]; side = r_['wrist']
        zt = sim.render(side, W=640, H=480); zf = sim.render(side, (r_['roll_deg'], r_['pitch_deg'], r_['yaw_deg']), np.array(r_['offset_wrist_mm'])*1e-3, W=640, H=480)
        tiles = [R['color'], col(R['full']), col(zt), col(zf)]
        labels = [f'{sn} ({side} wrist): real colour', f'real depth (bright < {a.near:.2f} m)', 'simulation, TRAINED mount', f'simulation, fitted: roll {r_["roll_deg"]:+.0f} pitch {r_["pitch_deg"]:+.0f} yaw {r_["yaw_deg"]:+.0f} deg']
        row = Image.fromarray(np.concatenate([np.asarray(Image.fromarray(np.asarray(t, np.uint8)).resize((640, 480))) for t in tiles], 1)); dr = ImageDraw.Draw(row)
        for i, t in enumerate(labels): dr.rectangle([i*640, 0, i*640+640, 15], fill=(0, 0, 0)); dr.text((i*640+4, 2), t, fill=(255, 255, 255))
        rows.append(np.asarray(row))
    Image.fromarray(np.concatenate(rows, 0)).save(out/'compare.png'); print('wrote', out)


if __name__ == '__main__':
    main()
