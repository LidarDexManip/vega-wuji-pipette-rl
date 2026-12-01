"""(11-25) One-row video of a pickup recording (record_pickup.py REC.npz): [reference | world 0 | world 1 | ...] on the reference clock
(each recorded step shows the reference at the same frame). Camera per tile: azimuth 135 / elevation -20 (front-right, looking down),
following the zero-phase smoothed midpoint of the right wrist and the pipette (the pipette offset clipped to 25 cm, so a knocked-away
pipette does not lose the hand). Burned in: time, pipette lift above rest (mm), tilt from vertical (deg); a world's label turns red
from its first trainer failure (first_fail frame) on. Writes OUT.mp4 (real time, 50 Hz) and OUT_half.mp4 (0.5x).
  cd rl; MUJOCO_GL=egl python -I render_pickup_row.py REC.npz OUT.mp4 [--worlds 0 1 2 3] [--px 360] [--title TEXT]"""
import argparse, os, subprocess
from pathlib import Path
os.environ.setdefault('MUJOCO_GL', 'egl')
import numpy as np, mujoco
from scipy.signal import savgol_filter
from PIL import Image, ImageDraw, ImageFont

p = argparse.ArgumentParser(); p.add_argument('rec', type=Path); p.add_argument('out', type=Path); p.add_argument('--worlds', type=int, nargs='+')
p.add_argument('--px', type=int, default=360); p.add_argument('--title', default='')
p.add_argument('--labels', help='";"-separated column labels (reference first), e.g. "v7 as is;current ref"')
p.add_argument('--azimuth', type=float, default=135., help='(11-26) camera azimuth (deg); 225 = the mirrored view for the left-hand tasks')
a = p.parse_args()
z = dict(np.load(a.rec)); task = Path(str(z['task'])); Q, FR, FF = z['qpos'], z['frame'], z['first_fail']
W = a.worlds if a.worlds is not None else list(range(Q.shape[1]))
rz = np.load(task/'reference.npz'); QR, T = rz['qpos_ref'], rz['timestamps']; z_rest = float(np.asarray(rz['pipette_rest'])[2, 3])
m = mujoco.MjModel.from_xml_path(str(task/'scene.xml')); d = mujoco.MjData(m); S = a.px
assert m.nq == Q.shape[2] == QR.shape[1], (m.nq, Q.shape, QR.shape)
r = mujoco.Renderer(m, S, S); opt = mujoco.MjvOption(); opt.geomgroup[:] = [1, 1, 1, 1, 0, 0]
ob, wr = m.body('right_object').id, m.body('right_wrist').id
F = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 14)
n = len(Q)


def track(qs):   # per step: lookat point, lift (mm), tilt (deg)
    L, lift, tilt = [], [], []
    for q in qs:
        d.qpos[:] = q; mujoco.mj_kinematics(m, d); po, pw = d.xpos[ob].copy(), d.xpos[wr].copy(); dv = po-pw; nv = np.linalg.norm(dv)
        L.append(pw+.5*dv*min(1., .25/max(nv, 1e-9))); lift.append((po[2]-z_rest)*1e3); tilt.append(np.degrees(np.arccos(np.clip(d.xmat[ob][8], -1, 1))))
    L = np.array(L); L = savgol_filter(L, min(51, n-(1-n % 2)), 2, axis=0) if n > 7 else L
    return L, np.array(lift), np.array(tilt)


cols = [('reference', QR[FR[:, W[0]]], None, W[0])]+[(f'world {w}', Q[:, w], FF[w], w) for w in W]
if a.labels: cols = [(lb, *c_[1:]) for lb, c_ in zip(a.labels.split(';'), cols)]
TR = [track(c_[1]) for c_ in cols]
fd = a.out.with_suffix(''); fd.mkdir(parents=True, exist_ok=True)
for i in range(n):
    tiles = []
    for (lab, qs, ff, w), (L, lift, tilt) in zip(cols, TR):
        d.qpos[:] = qs[i]; mujoco.mj_kinematics(m, d); c = mujoco.MjvCamera(); c.lookat[:] = L[i]; c.azimuth, c.elevation, c.distance = a.azimuth, -20., .6
        r.update_scene(d, camera=c, scene_option=opt); im = Image.fromarray(r.render()); dr = ImageDraw.Draw(im)
        bad = ff is not None and ff >= 0 and FR[i, w] >= ff
        col = (255, 80, 80) if bad else (255, 255, 255)
        dr.rectangle((0, 0, S, 40), fill=(0, 0, 0)); dr.text((6, 3), lab+('  FAILED' if bad else ''), font=F, fill=col)
        dr.text((6, 21), f'lift {lift[i]:6.1f} mm   tilt {tilt[i]:5.1f} deg', font=F, fill=(220, 220, 220)); tiles.append(im)
    row = Image.new('RGB', (S*len(tiles), S+24)); [row.paste(t_, (k*S, 24)) for k, t_ in enumerate(tiles)]
    ImageDraw.Draw(row).text((6, 4), f't = {T[FR[i, W[0]]]:.2f} s   {a.title}', font=F, fill=(255, 255, 255)); row.save(fd/f'{i:05d}.png')
for out, rate in ((a.out, 50), (a.out.with_name(a.out.stem+'_half.mp4'), 25)):
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', str(rate), '-i', str(fd/'%05d.png'), '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2',
                    '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '23', '-r', str(rate), str(out)], check=True)
subprocess.run(['rm', '-rf', str(fd)]); print('wrote', a.out, 'and the 0.5x version,', n, 'frames')
