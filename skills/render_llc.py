"""(12-03) Video of skill-LLC rollouts (skills/record_llc.py REC.npz): one row per world =
  [human demo (RGB of the clip the world is commanded with, at the matching demo time) | sim, robot-head view | sim, hand close-up]
Burned in: clip (take, label), time, the grip's axial position change (wrist along the pipette axis, mm) and the pipette tilt change (deg)
since the start for the SIM and the DEMO, and the rewards (consistency / object / grip). RGB frames are fetched on demand from the HF release
into ~/Downloads/wuji-glove-demo_hf/<folder>/rgb/. Writes OUT.mp4 (real time, 25 fps) and OUT_half.mp4 (0.5x).
   MUJOCO_GL=egl .venv-rl-head/bin/python -I skills/render_llc.py REC.npz OUT.mp4 [--worlds 0 1 2]"""
import argparse, csv, json, os, subprocess, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
os.environ.setdefault('MUJOCO_GL', 'egl')
import numpy as np, mujoco
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter1d

ROOT = Path(__file__).resolve().parents[1]; BUNDLE = Path(os.path.expanduser('~/Downloads/wuji-glove-demo_hf')); REPO = 'LIDAR-GT/wuji-glove-demo'
p = argparse.ArgumentParser(); p.add_argument('rec', type=Path); p.add_argument('out', type=Path); p.add_argument('--worlds', type=int, nargs='+')
p.add_argument('--series', type=Path, default=ROOT/'skills/data/skill_series.npz'); p.add_argument('--tw', type=int, default=320); p.add_argument('--th', type=int, default=240)
p.add_argument('--title', default='')
a = p.parse_args()
z = dict(np.load(a.rec)); Q, FD = z['qpos'], z['demo_frame']; W = a.worlds if a.worlds is not None else list(range(Q.shape[1]))
S = np.load(a.series); info = json.loads(str(S['info'])); sp = [float(x) for x in info['speeds'].split(',')]; starts = S['starts']
m = mujoco.MjModel.from_xml_path(str(Path(str(z['task']))/'scene.xml')); d = mujoco.MjData(m); ob, wb = m.body('right_object').id, m.body('right_wrist').id
F = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 13); FB = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 14)
TW, TH = a.tw, a.th; r = mujoco.Renderer(m, TH, TW); opt = mujoco.MjvOption()
steps = list(range(0, len(Q), 2))   # 25 fps


def folder(take): return take if take.startswith('cap') else f'left_pipette_{take}'


def demo_time(flat):
    j = int(np.searchsorted(starts, flat, 'right')-1); i = int(flat-starts[j]); pc = info['pieces'][j//len(sp)]
    return str(S['take'][j]), pc['span_s'][0]+i*info['dt']*float(S['speed'][j]), j


ROWS = {}
def rows(take):
    if take not in ROWS:
        R = list(csv.DictReader(open(BUNDLE/folder(take)/'frames.csv'))); ROWS[take] = (np.array([float(x['relative_time_s']) for x in R]), R)
    return ROWS[take]


def rgb_path(take, t):
    tt, R = rows(take); row = R[int(np.argmin(np.abs(tt-t)))]; return BUNDLE/folder(take)/row['rgb_path'], f'{folder(take)}/{row["rgb_path"]}'


need = {}
for w in W:
    for k in steps:
        tk, t, _ = demo_time(int(FD[k, w])); pth, url = rgb_path(tk, t); need[pth] = url
todo = [(p_, u_) for p_, u_ in need.items() if not p_.exists()]
def fetch(pu):
    p_, u_ = pu; p_.parent.mkdir(parents=True, exist_ok=True); urllib.request.urlretrieve(f'https://huggingface.co/datasets/{REPO}/resolve/main/{u_}', p_)
print('demo frames', len(need), 'to fetch', len(todo), flush=True)
with ThreadPoolExecutor(16) as ex: list(ex.map(fetch, todo))


def poses(q):
    d.qpos[:] = q; mujoco.mj_kinematics(m, d)
    return d.xpos[wb].copy(), d.xmat[wb].reshape(3, 3).copy(), d.xpos[ob].copy(), d.xmat[ob].reshape(3, 3).copy()


def grip_ax_tilt(wp, wR, op, oR): return float((oR.T@(wp-op))[2]), float(np.degrees(np.arccos(np.clip(abs(oR[2, 2]), 0, 1))))


def text(img, xy, s, fill='white', font=F):
    dr = ImageDraw.Draw(img); x, y = xy; bb = dr.textbbox((x, y), s, font=font); dr.rectangle([bb[0]-3, bb[1]-2, bb[2]+3, bb[3]+2], fill=(0, 0, 0)); dr.text((x, y), s, fill=fill, font=font)


frames = []
cache = {}
for w in W:
    P = [poses(Q[k, w]) for k in range(len(Q))]
    look = gaussian_filter1d(np.array([.6*pp[0]+.4*pp[2] for pp in P]), 3, axis=0)
    ga0, ti0 = grip_ax_tilt(*P[0]); f0 = int(FD[0, w]); dg0 = grip_ax_tilt(S['wp'][f0], S['wR'][f0], S['op'][f0], S['oR'][f0]); dom0 = bool(S['om'][f0])
    yaw = np.degrees(np.arctan2(P[0][1][1, 2], P[0][1][0, 2]))   # wrist z axis heading: the head view looks along it from behind / above
    tiles = []
    for k in steps:
        tk, t, j = demo_time(int(FD[k, w])); im = Image.open(rgb_path(tk, t)[0]).convert('RGB').resize((TW, TH))
        fl = int(FD[k, w]); dga, dti = grip_ax_tilt(S['wp'][fl], S['wR'][fl], S['op'][fl], S['oR'][fl]); ok = dom0 and bool(S['om'][fl])
        text(im, (4, 4), f'demo {tk}  {t:5.2f} s', font=FB); text(im, (4, TH-40), ('axial %+5.0f mm  tilt %+4.0f deg' % ((dga-dg0[0])*1e3, dti-dg0[1])) if ok else 'pipette pose not confident')
        ga, ti = grip_ax_tilt(*P[k])
        cams = []; d.qpos[:] = Q[k, w]; mujoco.mj_forward(m, d)
        for az, el, dist in ((yaw+180., -50., .55), (yaw+100., -15., .32)):
            cam = mujoco.MjvCamera(); cam.lookat[:] = look[k]; cam.distance = dist; cam.azimuth = az; cam.elevation = el
            r.update_scene(d, camera=cam, scene_option=opt); cams.append(Image.fromarray(r.render()))
        rc, ro, rg = (z[n][min(k, len(z[n])-1), w] if k > 0 else np.nan for n in ('r_cons', 'r_obj', 'r_grip'))
        ff = int(z['first_fail'][w]); col = 'red' if (ff >= 0 and k >= ff) else 'white'
        text(cams[0], (4, 4), f'sim  {k*.02:4.2f} s   start: {z["take"][w]} / {z["label"][w]}', fill=col, font=FB)
        text(cams[0], (4, TH-40), 'axial %+5.0f mm  tilt %+4.0f deg' % ((ga-ga0)*1e3, ti-ti0))
        text(cams[1], (4, 4), 'hand close-up', font=FB)
        text(cams[1], (4, TH-40), 'r cons %s  obj %s  grip %s' % tuple('%.2f' % x if np.isfinite(x) else ' -- ' for x in (rc, ro, rg)))
        row = Image.new('RGB', (3*TW, TH)); [row.paste(x_, (i*TW, 0)) for i, x_ in enumerate([im]+cams)]; tiles.append(row)
    cache[w] = tiles
    print('world', w, 'rendered', flush=True)
H = (TH*len(W))+(28 if a.title else 0); tmp = a.out.with_suffix('.frames'); tmp.mkdir(exist_ok=True)
for i in range(len(steps)):
    fr = Image.new('RGB', (3*TW, H), 'black'); y0 = 0
    if a.title: ImageDraw.Draw(fr).text((6, 6), a.title, fill='white', font=FB); y0 = 28
    for j_, w in enumerate(W): fr.paste(cache[w][i], (0, y0+j_*TH))
    fr.save(tmp/f'{i:05d}.png')
for rate, suf in ((25, ''), (12.5, '_half')):
    o = a.out if not suf else a.out.with_name(a.out.stem+suf+'.mp4')
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', str(rate), '-i', str(tmp/'%05d.png'), '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '22', '-r', '25', str(o)], check=True)
    print('wrote', o, flush=True)
import shutil; shutil.rmtree(tmp)
