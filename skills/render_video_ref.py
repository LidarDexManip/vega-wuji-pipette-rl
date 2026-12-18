"""(12-11, user: "Could you send me the reference in simulation (not the aligned view)") Render an in-hand reference (build_video_ref.py /
build_demo_ref.py format) in the simulation scene, white background, hand + pipette only:
  columns  [reference, view 1 | reference, view 2 | open-loop physics replay, view 1 | replay, view 2]
  reference = kinematic: arm at the settled start (wrist fixed; or the ref's qarm[k] = the arm IK of the video wrist motion, build_video_ref.py
              --wrist video), fingers = qf[k], pipette = W(k) . L_k
  replay    = a recording from build_video_ref.py --save-replay (qpos per 50 Hz frame; the reference command played, no policy)
Views are fixed in the world around the start wrist: view 1 = facing the palm, view 2 = from the thumb side (azimuth offsets --az).
(12-11, user: "could you get videos from both") --replay takes several recordings, each PATH[:WORLD[:LABEL]] (eval_ihg.py --record: qpos (T, N, nq)
+ rel_mm / rel_deg / wrist per step and world); with more than one (or --cols) the layout is rows = views, columns = [reference, recording 1, ...]
and each recording tile prints its live pipette-relation error vs the reference and its wrist error.
   MUJOCO_GL=egl .venv-rl-head/bin/python -I skills/render_video_ref.py TASK PREFIX OUT.mp4 [--replay REC.npz[:w[:label]] ...] [--stride 2]"""
import argparse, json, os, subprocess, shutil
os.environ.setdefault('MUJOCO_GL', 'egl')
from pathlib import Path
import numpy as np, mujoco
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser(); p.add_argument('task', type=Path); p.add_argument('prefix'); p.add_argument('out', type=Path); p.add_argument('--replay', nargs='*', default=[]); p.add_argument('--cols', action='store_true', help='rows = views, columns = reference + recordings'); p.add_argument('--stride', type=int, default=2); p.add_argument('--title', default='', help='(12-12) header of the --cols layout')
p.add_argument('--size', type=int, default=720); p.add_argument('--grid', action='store_true', help='2x2 layout (reference top, replay bottom)'); p.add_argument('--recolor', action='store_true', help='hand light tan, pipette blue, hook / button / ejector orange'); p.add_argument('--az', type=float, nargs=2, default=[0., 90.]); p.add_argument('--el', type=float, default=-20.); p.add_argument('--dist', type=float, default=.42)
a = p.parse_args(); task = a.task if a.task.is_absolute() else ROOT/a.task; pre = a.prefix if Path(a.prefix).is_absolute() else str(ROOT/a.prefix)
R = np.load(pre+'_ref.npz', allow_pickle=True); St = np.load(pre+'_start.npz', allow_pickle=True); meta = json.loads(str(R['meta']))
Lp, LR, qf = R['Lp'], R['LR'], R['qf']; QA = R['qarm'] if 'qarm' in R.files else None; T = len(qf); mf = int(R['motion_frames']); con = R['contact'] if 'contact' in R.files else None
RP = []
for spec_ in a.replay:
    f_, w_, lb_ = (spec_.split(':')+['', ''])[:3]; z_ = dict(np.load(f_, allow_pickle=True)); w_ = int(w_) if w_ else 0
    RP.append(dict(q=z_['qpos'][:, w_], lab=lb_ or Path(f_).stem, rel=z_.get('rel_mm'), reld=z_.get('rel_deg'), wr=z_.get('wrist'), w=w_))
Q = RP[0]['q'] if RP else None; COLS = a.cols or len(RP) > 1
m = mujoco.MjModel.from_xml_path(str(task/'scene.xml')); d = mujoco.MjData(m); wb, ob = m.body('right_wrist').id, m.body('right_object').id
_id = lambda t, n: mujoco.mj_name2id(m, t, n)   # -1 when the scene has no such element ((12-12) a task with another object, e.g. the 50 mL tube: no plunger, no hook)
PLG = {_id(mujoco.mjtObj.mjOBJ_BODY, n) for n in ('plunger_carrier', 'pipette_plunger')}-{-1}; keep = {ob} | PLG
for b in range(m.nbody):
    x = b
    while x not in (0, wb): x = m.body_parentid[x]
    if x == wb: keep.add(b)
m.geom_rgba[[i for i in range(m.ngeom) if m.geom_bodyid[i] not in keep], 3] = 0.
m.vis.global_.offwidth = max(m.vis.global_.offwidth, a.size); m.vis.global_.offheight = max(m.vis.global_.offheight, a.size)
PIPB = {ob} | PLG; GROUPS = [0, 1, 0, 0, 0, 0]
if a.recolor:   # (12-11, user: "make the color between hand and pipette more distinguishable")
    ACC = {_id(mujoco.mjtObj.mjOBJ_GEOM, n) for n in ('pipette_env_01_pipette_visual_4_body', 'pipette_env_01_pipette_visual_4_cap', 'tube50_cap_visual', 'onilab_plunger_cap', 'onilab_eject_button')}-{-1}   # the tube's screw cap is its accent part
    HOOK = {_id(mujoco.mjtObj.mjOBJ_GEOM, f'right_object_{i}') for i in range(26, 36)}-{-1}|{g for g in range(m.ngeom) if 'hook' in m.geom(g).name and m.geom_bodyid[g] == ob}   # (12-14) ONiLAB hook pieces / onilab_hook_pad
    for g in range(m.ngeom):
        b_ = m.geom_bodyid[g]
        if b_ not in keep: continue
        if b_ in PIPB:
            if g in HOOK: m.geom_group[g] = 4; m.geom_matid[g] = -1; m.geom_rgba[g] = (1., .55, .1, 1.)   # hook (collision hulls drawn over the visual)
            elif m.geom_group[g] != 1: continue
            elif g in ACC: m.geom_matid[g] = -1; m.geom_rgba[g] = (1., .55, .1, 1.)                     # button + ejector
            elif m.geom(g).name.endswith(('visual_1', 'visual_3', 'visual_5')): pass                      # nozzle ring / tip / display keep their colour
            else: m.geom_matid[g] = -1; m.geom_rgba[g] = (.25, .55, .95, 1.)                            # body, nozzle, plunger rod
        elif m.geom_group[g] == 1: m.geom_matid[g] = -1; m.geom_rgba[g] = (.88, .74, .6, 1.)             # hand
    GROUPS = [0, 1, 0, 0, 1, 0]
fin = [i for i in range(m.nu) if m.actuator(i).name.startswith('r_')]; fq = np.array([m.jnt_qposadr[m.actuator_trnid[i, 0]] for i in fin])
oq = m.jnt_qposadr[m.body_jntadr[ob]]; aq = np.array([m.jnt_qposadr[m.actuator_trnid[i, 0]] for i in range(m.nu) if m.actuator(i).name.startswith('R_arm')]); pc = m.jnt_qposadr[_id(mujoco.mjtObj.mjOBJ_JOINT, 'pc_x')] if _id(mujoco.mjtObj.mjOBJ_JOINT, 'pc_x') >= 0 else None
q0 = St['qpos'][0].astype(float); d.qpos[:] = q0; mujoco.mj_kinematics(m, d); W0 = np.eye(4); W0[:3, :3] = d.xmat[wb].reshape(3, 3); W0[:3, 3] = d.xpos[wb]
palm_dir = W0[:3, :3]@np.array([0., -1., 0.])   # wrist frame -y ~ palm normal (Wuji); view 1 looks at the palm
az0 = np.degrees(np.arctan2(palm_dir[1], palm_dir[0]))
r = mujoco.Renderer(m, a.size, a.size); rs = mujoco.Renderer(m, a.size, a.size); rs.enable_segmentation_rendering(); opt = mujoco.MjvOption(); opt.geomgroup[:] = GROUPS
fs = max(12, a.size//30); F = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', fs); FB = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', fs+1)
look = .5*(W0[:3, 3]+(W0@np.r_[Lp[0], 1.])[:3])
if QA is not None:   # the moving wrist: look at the middle of the wrist path
    Wd_ = R['Wd']; look = look+.5*(W0[:3, :3]@Wd_[:, :3, 3].mean(0))


def set_ref(k):
    d.qpos[:] = q0; d.qpos[fq] = qf[k]; L = np.eye(4); L[:3, :3] = LR[k]; L[:3, 3] = Lp[k]; Wk = W0
    if QA is not None: d.qpos[aq] = QA[k]; mujoco.mj_kinematics(m, d); Wk = np.eye(4); Wk[:3, :3] = d.xmat[wb].reshape(3, 3); Wk[:3, 3] = d.xpos[wb]
    O = Wk@L
    d.qpos[oq:oq+3] = O[:3, 3]; qq = np.zeros(4); mujoco.mju_mat2Quat(qq, O[:3, :3].reshape(-1)); d.qpos[oq+3:oq+7] = qq
    from scipy.spatial.transform import Rotation as Rot
    if pc is not None: d.qpos[pc:pc+3] = O[:3, 3]; d.qpos[pc+3:pc+6] = Rot.from_matrix(O[:3, :3]).as_euler('XYZ')
    mujoco.mj_kinematics(m, d)


def shot(az):
    cam = mujoco.MjvCamera(); cam.lookat[:] = look; cam.distance = a.dist; cam.azimuth = az0+az; cam.elevation = a.el
    r.update_scene(d, cam, opt); px = r.render().copy(); rs.update_scene(d, cam, opt); px[rs.render()[..., 0] < 0] = 255; return Image.fromarray(px)


def label(im, lines, col=(20, 20, 20)):
    dr = ImageDraw.Draw(im)
    for n_, t in enumerate(lines): dr.text((8, 6+int(fs*1.35)*n_), t, fill=col, font=FB if n_ == 0 else F)
    return im


tmp = a.out.with_suffix('.frames'); tmp.mkdir(parents=True, exist_ok=True); FING = ['thumb', 'index', 'middle', 'ring', 'little']; ncol = 4 if Q is not None else 2; n = 0
TT = max([T]+[len(r_['q']) for r_ in RP])


_oj = json.loads((task/'object.json').read_text()) if (task/'object.json').exists() else {}; ONAME = _oj.get('name', 'pipette')   # (12-12) another object than the pipette
CZR = .5*float(np.asarray(_oj['profile'])[:, 0].max()) if _oj.get('kind') == 'revolve' else None


def mrow(r_, i):   # the recording's live errors at step i: pipette relation vs the reference frame (from the state), wrist vs its target
    g = lambda x: float(np.asarray(x)[min(i, len(x)-1), r_['w']]) if x is not None else float('nan')
    Wn = np.eye(4); Wn[:3, :3] = d.xmat[wb].reshape(3, 3); Wn[:3, 3] = d.xpos[wb]; On = np.eye(4); On[:3, :3] = d.xmat[ob].reshape(3, 3); On[:3, 3] = d.xpos[ob]
    Ln = np.linalg.inv(Wn)@On; kr = min(i, T-1); ep = np.linalg.norm(Ln[:3, 3]-Lp[kr])*1e3; c_ = np.clip((np.trace(LR[kr].T@Ln[:3, :3])-1)/2, -1, 1)
    if CZR is not None: return 'centre err %.1f mm  axis %.1f deg | wrist err %.1f mm' % (np.linalg.norm(Ln[:3, 3]+CZR*Ln[:3, 2]-Lp[kr]-CZR*LR[kr][:, 2])*1e3, np.degrees(np.arccos(np.clip(Ln[:3, 2]@LR[kr][:, 2], -1, 1))), g(r_['wr']))
    return 'track err %.1f mm %.1f deg | wrist err %.1f mm' % (ep, np.degrees(np.arccos(c_)), g(r_['wr']))


def arow(r_, i):   # (12-12) pipette world linear acceleration (second difference of the recorded position, 50 Hz) now and its max so far
    q_ = r_['q']; j = np.arange(2, min(i, len(q_)-2)+1)
    if 'acc' not in r_:
        x = np.asarray(q_)[:, oq:oq+3]; r_['acc'] = np.r_[0., 0., np.linalg.norm(x[2:]-2*x[1:-1]+x[:-2], axis=1)/.02**2]; r_['acc'][:3] = 0.
    A = r_['acc']; now = float(A[min(i, len(A)-1)]); mx = float(A[:min(i, len(A)-1)+1].max())
    return ONAME+' acc %4.1f m/s2 | max so far %4.1f' % (now, mx), now > 6.


for k in range(0, TT, a.stride):
    if COLS:
        kr = min(k, T-1); t = k*.02; ph = 'start hold' if kr < int(round(meta.get('pre_s', .5)/.02)) else ('motion' if kr < mf else 'final hold')
        set_ref(kr); cols = [[label(shot(az), ['REFERENCE view %d' % (j+1), 't %.2f s  %s' % (t, ph)]) for j, az in enumerate(a.az)]]
        for r_ in RP:
            d.qpos[:] = r_['q'][min(k, len(r_['q'])-1)]; mujoco.mj_kinematics(m, d)
            at, hot = arow(r_, k); tiles = []
            for j, az in enumerate(a.az):
                im = label(shot(az), [r_['lab']+' view %d' % (j+1), mrow(r_, k)], col=(0, 70, 140))
                ImageDraw.Draw(im).text((8, 6+int(fs*1.35)*2), at, fill=(200, 0, 0) if hot else (0, 70, 140), font=FB if hot else F); tiles.append(im)
            cols.append(tiles)
        hh = fs+12; fr = Image.new('RGB', (a.size*len(cols), a.size*len(a.az)+hh), 'white')
        for ci, col_ in enumerate(cols):
            for ri, im in enumerate(col_): fr.paste(im, (ci*a.size, hh+ri*a.size))
        ImageDraw.Draw(fr).text((8, 5), a.title or 'video regrasp reference vs policies (voc 0) | %s | motion %.2f s' % (meta.get('video'), meta['motion_s']), fill=(0, 0, 0), font=FB)
        fr.save(tmp/f'{n:05d}.png'); n += 1; continue
    if k >= T: break
    t = k*.02; ph = 'start hold' if k < int(round(meta.get('pre_s', .5)/.02)) else ('motion' if k < mf else 'final hold')
    set_ref(k); tiles = [label(shot(az), ['REFERENCE (kinematic) view %d' % (j+1), 't %.2f s  %s' % (t, ph)] + (['contact: '+' '.join(FING[q] for q in range(5) if con[k][q])] if con is not None and j == 0 else [])) for j, az in enumerate(a.az)]
    if Q is not None:
        d.qpos[:] = Q[min(k, len(Q)-1)]; mujoco.mj_kinematics(m, d)
        tiles += [label(shot(az), ['PHYSICS REPLAY (open loop) view %d' % (j+1), 't %.2f s' % t], col=(0, 70, 140)) for j, az in enumerate(a.az)]
    hh = fs+12
    if a.grid and len(tiles) == 4: fr = Image.new('RGB', (a.size*2, 2*a.size+hh), 'white'); [fr.paste(im, ((j % 2)*a.size, hh+(j//2)*a.size)) for j, im in enumerate(tiles)]
    else: fr = Image.new('RGB', (a.size*ncol, a.size+hh), 'white'); [fr.paste(im, (j*a.size, hh)) for j, im in enumerate(tiles)]
    ImageDraw.Draw(fr).text((8, 5), 'video retarget reference | %s | motion %.2f s x slow %.1f | %s' % (meta.get('video'), meta['motion_s'], meta['slow'], Path(a.task).name), fill=(0, 0, 0), font=FB)
    fr.save(tmp/f'{n:05d}.png'); n += 1
subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', str(50/a.stride), '-i', str(tmp/'%05d.png'), '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '17', '-preset', 'slow', str(a.out)], check=True)
shutil.copy(tmp/'00000.png', a.out.with_suffix('.first.png')); shutil.copy(tmp/f'{n-1:05d}.png', a.out.with_suffix('.last.png')); shutil.rmtree(tmp); print('wrote', a.out, n, 'frames')
