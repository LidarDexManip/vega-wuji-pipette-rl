"""Two figures: real vs simulated DEPTH, side by side, same colour scale.
  1 head camera: a deploy/hw/head_capture.py capture vs the task scene rendered from the calibrated camera pose (zed_calib report
    T_wc_estimate) with the real intrinsics and the captured arm angles (fingers at the reference's first frame: not captured)
  2 wrist cameras: a deploy/hw/d405_capture.py burst vs the student's simulated wrist cameras (trained bracket, rl/vega_extras.load_model)
    at the same arm and finger angles, rendered as in training (geom groups 1 and 3)
The robot's arm meshes are not in assets/ (1 mm spheres: the arms are missing from the simulated pictures); the hands are present.

  MUJOCO_GL=egl .venv-rl-head/bin/python -I deploy/depth_figures.py --head CAPTURE.npz --wrist D405.npz ARMS.json HANDS.jsonl --out DIR
"""
import argparse, json, math, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'rl')]
from deploy import scene as S          # noqa: E402
S.patch_training_loaders()
import vega_extras as X                # noqa: E402

TASK = ROOT/'tasks/task_d02_straight_v3_desk'
CFG = json.loads((ROOT/'rl/configs/student_d02v3_ego_ft_mount.json').read_text())


def turbo(x):
    x = np.clip(x, 0, 1); return (255*np.stack([np.clip(1.5-np.abs(4*x-3), 0, 1), np.clip(1.5-np.abs(4*x-2), 0, 1), np.clip(1.5-np.abs(4*x-1), 0, 1)], -1)).astype(np.uint8)


def colour(z, lo, hi):
    im = turbo((z-lo)/(hi-lo)); im[z <= 0] = 0; return im


def colourbar(w, lo, hi, unit='m'):
    from PIL import Image, ImageDraw
    bar = np.repeat(turbo(np.linspace(0, 1, w))[None], 14, 0); img = Image.new('RGB', (w, 32), (255, 255, 255)); img.paste(Image.fromarray(bar), (0, 0)); dr = ImageDraw.Draw(img)
    for f in np.linspace(0, 1, 6):
        x = int(f*(w-1)); dr.line([(x, 12), (x, 18)], fill=(0, 0, 0)); v = lo+f*(hi-lo); dr.text((min(x, w-40), 19), f'{v*100:.0f} cm' if hi < 1.5 else f'{v:.2f} m', fill=(0, 0, 0))
    return np.asarray(img)


def labelled(arr, text):
    from PIL import Image, ImageDraw
    im = Image.fromarray(np.ascontiguousarray(arr)); dr = ImageDraw.Draw(im); dr.rectangle([0, 0, im.width, 17], fill=(0, 0, 0)); dr.text((5, 3), text, fill=(255, 255, 255)); return np.asarray(im)


def pose_model(arm_q, hand_q=None):
    import mujoco
    m = X.load_model(TASK/'scene.xml', CFG['extras']); d = mujoco.MjData(m); r = np.load(TASK/'reference.npz'); d.qpos[:] = r['qpos_ref'][0]
    for i in range(7):
        d.qpos[m.jnt_qposadr[m.joint(f'L_arm_j{i+1}').id]] = arm_q['left'][i]; d.qpos[m.jnt_qposadr[m.joint(f'R_arm_j{i+1}').id]] = arm_q['right'][i]
    if hand_q:
        acts = [m.actuator(i).name for i in range(m.nu)]; jq = m.jnt_qposadr[m.actuator_trnid[:, 0]]
        for side, p in (('left', 'l_'), ('right', 'r_')):
            if side in hand_q: d.qpos[jq[[i for i, n in enumerate(acts) if n.startswith(p)]]] = hand_q[side]
    mujoco.mj_forward(m, d)
    m.vis.global_.offwidth = max(m.vis.global_.offwidth, 960); m.vis.global_.offheight = max(m.vis.global_.offheight, 600); m.vis.map.znear = .005/m.stat.extent
    return m, d


def render(m, d, cam, W, H):
    import mujoco
    rd = mujoco.Renderer(m, H, W); o = mujoco.MjvOption(); o.geomgroup[:] = [0, 1, 0, 1, 0, 0]
    rd.update_scene(d, camera=cam, scene_option=o); rd.enable_depth_rendering(); z = rd.render().copy(); rd.close(); z[z > 8] = 0.; return z


def head_figure(capture, out):
    import mujoco
    from scipy import ndimage
    from PIL import Image
    cap = np.load(capture); rep = json.loads(Path(str(capture).replace('.npz', '_calib/report.json')).read_text())
    K = np.array(rep['K_opencv']); T = np.array(rep['T_wc_estimate']); Z = cap['depth']
    zr = np.nan_to_num(np.where((Z > 0).sum(0) >= Z.shape[0]//2, np.median(np.where(Z > 0, Z, np.nan), 0), 0.)); H, W = zr.shape
    aq = cap['arm_q']; m, d = pose_model({'left': aq[:7], 'right': aq[7:]})
    # a world camera at the calibrated pose (OpenCV -> MuJoCo axes), the real fy; then the real principal point
    sp = S.load_spec(TASK/'scene.xml')
    R = T[:3, :3]@np.diag([1., -1., -1.]); q = np.zeros(4); mujoco.mju_mat2Quat(q, R.ravel())
    m2 = None
    import copy
    spec = X.load_model  # noqa (kept: the wrist cameras do not matter here)
    sp.worldbody.add_camera(name='head_check', pos=T[:3, 3].tolist(), quat=q.tolist(), fovy=math.degrees(2*math.atan(H/2/K[1, 1])))
    m2 = sp.compile()
    for g in range(m2.ngeom):
        if m2.geom_group[g] == 3 and int(m2.geom_bodyid[g]) != 0: m2.geom_group[g] = 4
    d2 = mujoco.MjData(m2); d2.qpos[:] = d.qpos[:m2.nq]; mujoco.mj_forward(m2, d2)
    m2.vis.global_.offwidth = max(m2.vis.global_.offwidth, W); m2.vis.global_.offheight = max(m2.vis.global_.offheight, H); m2.vis.map.znear = .01/m2.stat.extent
    zs = render(m2, d2, 'head_check', W, H); zs = ndimage.shift(zs, (K[1, 2]-(H/2-.5), K[0, 2]-(W/2-.5)), order=0, cval=0.)
    lo, hi = .35, 1.6
    row = np.concatenate([labelled(colour(zr, lo, hi), f'REAL head ZED depth ({Path(capture).stem}), neck {np.round(cap["head_q"], 3).tolist()}'),
                          np.full((H, 8, 3), 255, np.uint8),
                          labelled(colour(zs, lo, hi), 'SIMULATION: task scene from the calibrated camera (arms not rendered: no meshes)')], 1)
    fig = np.concatenate([row, np.pad(colourbar(row.shape[1]//2, lo, hi), ((4, 4), (row.shape[1]//4, row.shape[1]-row.shape[1]//2-row.shape[1]//4), (0, 0)), constant_values=255)], 0)
    Image.fromarray(fig).save(out); return out


def wrist_figure(d405, arms_json, hands_jsonl, compare_json, out):
    from PIL import Image
    z = np.load(d405); meta = json.loads(str(z['meta'])); arms = json.loads(Path(arms_json).read_text())
    hands = {json.loads(l)['side']: np.array(json.loads(l)['q_now']) for l in Path(hands_jsonl).read_text().splitlines()}
    which = {sn: v['wrist'] for sn, v in json.loads(Path(compare_json).read_text()).items()} if compare_json else {}
    m, d = pose_model({'left': arms['state/arm/left'], 'right': arms['state/arm/right']}, hands)
    for jn in ('right_object_joint', 'left_object_joint'): pass
    lo, hi = .05, .6; rows = []
    for mt in meta:
        sn = mt['serial']; side = which.get(sn, '?'); D = z[f'depth_{sn}'].astype(np.float32)*mt['depth_scale']
        zr = np.nan_to_num(np.where((D > 0).sum(0) >= D.shape[0]//2, np.median(np.where(D > 0, D, np.nan), 0), 0.)); H, W = zr.shape
        zs = render(m, d, f'wristcam_{side}', W, H)
        rows.append(np.concatenate([labelled(colour(zr, lo, hi), f'REAL D405 {sn} ({side} wrist)'), np.full((H, 8, 3), 255, np.uint8),
                                    labelled(colour(zs, lo, hi), f'SIMULATION: student {side} wrist camera, trained mount, same arm / finger angles')], 1))
        rows.append(np.full((8, rows[-1].shape[1], 3), 255, np.uint8))
    fig = np.concatenate(rows[:-1], 0); w = fig.shape[1]
    fig = np.concatenate([fig, np.pad(colourbar(w//2, lo, hi), ((4, 4), (w//4, w-w//2-w//4), (0, 0)), constant_values=255)], 0)
    Image.fromarray(fig).save(out); return out


def main():
    p = argparse.ArgumentParser(); p.add_argument('--head'); p.add_argument('--wrist', nargs=3, metavar=('D405_NPZ', 'ARMS_JSON', 'HANDS_JSONL'))
    p.add_argument('--compare', default=None, help='wristcam_compare.py compare.json (which serial is which wrist)'); p.add_argument('--out', required=True)
    a = p.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if a.head: print('wrote', head_figure(a.head, out/'head_real_vs_sim_depth.png'))
    if a.wrist: print('wrote', wrist_figure(*a.wrist, a.compare, out/'wrist_real_vs_sim_depth.png'))


if __name__ == '__main__':
    main()
