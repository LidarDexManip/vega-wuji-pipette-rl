"""Replay a recorded rollout (record_pickup.py --out REC.npz) as a video: the processed reference (left) | the policy (right), same camera,
one world, plus a half-speed copy (<out>_half.mp4). With no world given, the world with the median final pipette tilt is used.

  cd rl
  MUJOCO_GL=egl ../.venv-rl-head/bin/python replay_video.py CONFIG.json REC.npz OUT.mp4 [--world W] [--label TEXT]
"""
import argparse, json, subprocess, sys
from pathlib import Path
import numpy as np, mujoco
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import vega_extras as X

p = argparse.ArgumentParser(); p.add_argument('config', type=Path); p.add_argument('rec', type=Path); p.add_argument('out', type=Path)
p.add_argument('--world', type=int); p.add_argument('--label', default='policy'); p.add_argument('--size', type=int, nargs=2, default=(480, 360))
a = p.parse_args()
C = json.loads(a.config.read_text()); T = (a.config.parent/C['task']).resolve()
m = X.load_model(T/'scene.xml', C.get('extras', {})); d = mujoco.MjData(m)
for g in range(m.ngeom):   # collision proxies on moving bodies out of the rendered groups
    if m.geom_group[g] == 3 and int(m.geom_bodyid[g]) != 0: m.geom_group[g] = 4
ref = np.load(T/'reference.npz'); ts = ref['timestamps']; qref = ref['qpos_ref']; nf = len(ts)
z = np.load(a.rec); ob = m.body('right_object').id; wr = m.body('right_wrist').id
tilt = []
for q in z['qpos'][-1]: d.qpos[:] = q; mujoco.mj_kinematics(m, d); tilt.append(np.degrees(np.arccos(min(1., abs(d.xmat[ob][8])))))
tilt = np.array(tilt); w = a.world if a.world is not None else int(np.argmin(np.abs(tilt-np.median(tilt))))
ff_ = z['first_fail'][w] if 'first_fail' in z.files else -1
print('final tilt per world (deg):', tilt.round(1), '| first failure frame per world (-1 = none):', z['first_fail'] if 'first_fail' in z.files else 'n/a', '| world', w)
fr = z['frame'][:, w]; Q = z['qpos'][:, w]
W, H = a.size; R = mujoco.Renderer(m, H, W)
v = mujoco.MjvCamera(); v.type = mujoco.mjtCamera.mjCAMERA_FREE; v.distance = .7; v.azimuth = 225; v.elevation = -20
ff = subprocess.Popen(['ffmpeg', '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '%dx%d' % (2*W, H+40), '-r', '50', '-i', '-',
                       '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '20', str(a.out)], stdin=subprocess.PIPE)
look = None; t0 = ts[min(int(fr[0]), nf-1)]
for i in range(len(fr)):
    k = min(int(fr[i]), nf-1)
    d.qpos[:] = qref[k]; mujoco.mj_forward(m, d)
    if look is None: look = .5*(d.xpos[ob]+d.xpos[wr])
    v.lookat[:] = look; R.update_scene(d, camera=v); im_ref = R.render()
    d.qpos[:] = Q[i]; mujoco.mj_forward(m, d); R.update_scene(d, camera=v); im_pol = R.render()
    img = Image.new('RGB', (2*W, H+40)); img.paste(Image.fromarray(np.concatenate([im_ref, im_pol], 1)), (0, 40)); dr = ImageDraw.Draw(img)
    dr.text((6, 4), 'reference time %.2f s | real time %.2f s' % (ts[k], t0+i*.02), fill=(255, 255, 255)); dr.text((6, 22), 'processed reference', fill=(255, 255, 255))
    dr.text((W+6, 4), '%s, world %d' % (a.label, w), fill=(255, 255, 0)); dr.text((W+6, 22), 'final tilt %.1f deg%s' % (tilt[w], '' if ff_ < 0 else ' | failed at frame %d' % ff_), fill=(255, 255, 255))
    ff.stdin.write(np.asarray(img).tobytes())
    if k >= nf-1: break
ff.stdin.close(); ff.wait()
half = a.out.with_name(a.out.stem+'_half.mp4')
subprocess.run(['ffmpeg', '-loglevel', 'error', '-y', '-i', str(a.out), '-filter:v', 'setpts=2.0*PTS', '-r', '50', str(half)])
print('wrote', a.out, 'and', half)
