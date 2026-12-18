"""(12-08, user: "these reference are terrible" -> "let's examine one by one" -> "from vertical up") Side-by-side check of ONE category reference
(skills/build_cat_refs.py) against its source demo segment, kinematic (no physics), on the demo's own time base (the reference is played back at
its x slow speed mapped onto the demo clock):
  [human RGB (HF take, --rgb-dir) | DEMO on the robot hand: fingers = the release's finger angles q(t) as they are, pipette = the demo's pipette
   in its wrist frame oL(t) (absolute, 1-5 cm registration error possible) | REFERENCE: fingers = qf, pipette = the reference relation |
   time plots: slide along the pipette's own axis and twist (demo vs reference, from the segment start), per-finger flexion sum (demo vs ref)]
Close-ups use one camera fixed in the wrist frame (from the reference start); the window runs --pad s around the segment (grey = outside).
   MUJOCO_GL=egl .venv-rl-head/bin/python -I skills/render_demo_vs_ref.py up OUT.mp4 --rgb-dir DIR [--prefix skills/data/catref]"""
import argparse, csv, json, os, subprocess, shutil
from pathlib import Path
os.environ.setdefault('MUJOCO_GL', 'egl')
import numpy as np, mujoco
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser(); p.add_argument('cat'); p.add_argument('out', type=Path); p.add_argument('--prefix', default='skills/data/catref')
p.add_argument('--series', default='skills/data/skill4obj_series_50hz.npz'); p.add_argument('--hf', default=str(Path.home()/'Downloads/wuji-glove-demo_hf_new'))
p.add_argument('--rgb-dir'); p.add_argument('--task', default='tasks/task_p01L4vtec_left_take4'); p.add_argument('--pad', type=float, default=.6)
p.add_argument('--tw', type=int, default=320); p.add_argument('--th', type=int, default=260); p.add_argument('--playback', type=float, default=.5, help='video speed vs the demo clock')
a = p.parse_args(); R_ = lambda x: Path(x) if Path(x).is_absolute() else ROOT/x
RF = np.load(R_(f'{a.prefix}_{a.cat}_ref.npz')); M = json.loads(str(RF['meta'])); ST = np.load(R_(f'{a.prefix}_{a.cat}_start.npz')); q0 = ST['qpos'][0].astype(np.float64)
Z = np.load(R_(a.series)); i = int(np.flatnonzero((Z['take'] == M['take']) & (Z['speed'] == 1.0))[0]); s0, n = int(Z['starts'][i]), int(Z['lens'][i])
info = json.loads(str(Z['info'])); dfn = info['finger_names']; dfn = eval(dfn) if isinstance(dfn, str) else dfn
f0, f1 = int(round(M['t0']/.02)), int(round(M['t1']/.02)); w0, w1 = max(f0-int(a.pad/.02), 0), min(f1+int(a.pad/.02), n-1)
Dq = Z['q'][s0+w0:s0+w1+1].astype(float); DL = Z['oL'][s0+w0:s0+w1+1].astype(float); Dm = Z['om'][s0+w0:s0+w1+1]
rgb = None
if a.rgb_dir:   # HF frames by relative time
    rows = list(csv.DictReader(open(Path(a.hf)/f"left_pipette_{M['take']}"/'frames.csv'))); rt = np.array([float(r['relative_time_s']) for r in rows]); rp = [Path(r['rgb_path']).name for r in rows]
    rgb = (rt, rp)
spec = mujoco.MjSpec.from_file(str(R_(a.task)/'scene.xml')); spec.body('right_wrist').add_camera(name='cam_side', pos=[0, 0, 0], quat=[1, 0, 0, 0])
m = spec.compile(); d = mujoco.MjData(m); wb, ob = m.body('right_wrist').id, m.body('right_object').id; oq = int(m.jnt_qposadr[m.body('right_object').jntadr[0]])
fn = [str(x) for x in RF['act_names'] if str(x).startswith('r_')]; assert [x[2:] for x in fn] == [x[2:] for x in dfn]
fa = np.array([m.jnt_qposadr[m.actuator(x).trnid[0]] for x in fn])
keep = {ob}|{m.body(x).id for x in ('plunger_carrier', 'pipette_plunger') if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, x) >= 0}
for b in range(m.nbody):
    x = b
    while x not in (0, wb): x = m.body_parentid[x]
    if x == wb: keep.add(b)
rgba0 = m.geom_rgba.copy(); hide = np.array([m.geom_bodyid[k] not in keep for k in range(m.ngeom)])
F = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 12); FB = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 13)
FS = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 10)
TW, TH = a.tw, a.th; rnd = mujoco.Renderer(m, TH, TW); opt = mujoco.MjvOption(); opt.geomgroup[:] = [1, 1, 1, 1, 0, 0]


def text(img, xy, s, fill='white', font=F):
    dr = ImageDraw.Draw(img); x, y = xy; bb = dr.textbbox((x, y), s, font=font); dr.rectangle([bb[0]-3, bb[1]-2, bb[2]+3, bb[3]+2], fill=(0, 0, 0)); dr.text((x, y), s, fill=fill, font=font)


def T(b): X = np.eye(4); X[:3, :3] = d.xmat[b].reshape(3, 3); X[:3, 3] = d.xpos[b]; return X


def pose(fq, L):
    q = q0.copy(); q[fa] = fq; G = W0@L; q[oq:oq+3] = G[:3, 3]; qt = np.zeros(4); mujoco.mju_mat2Quat(qt, G[:3, :3].reshape(-1)); q[oq+3:oq+7] = qt; return q


d.qpos[:] = q0; mujoco.mj_forward(m, d); W0 = T(wb); L0 = np.linalg.inv(W0)@T(ob); u = L0[:3, 2]
tips = np.array([(np.linalg.inv(W0)@np.r_[d.xpos[m.body(x).id], 1.])[:3] for x in ('right_thumb_distal', 'right_index_finger_distal', 'right_middle_finger_distal', 'right_ring_finger_distal', 'right_pinky_distal')])
fist = .5*tips.mean(0); o = L0[:3, 3]; c = o+u*((fist-o)@u); pv = fist-c; pv -= u*(pv@u); pv /= np.linalg.norm(pv); side = np.cross(u, pv); side /= np.linalg.norm(side)
cz = side; cy = u-cz*(u@cz); cy /= np.linalg.norm(cy); cx = np.cross(cy, cz); qt = np.zeros(4); mujoco.mju_mat2Quat(qt, np.stack([cx, cy, cz], 1).reshape(-1))
m.cam_pos[m.camera('cam_side').id] = c+.26*cz; m.cam_quat[m.camera('cam_side').id] = qt


def tile(q):
    d.qpos[:] = q; mujoco.mj_forward(m, d); m.geom_rgba[hide, 3] = 0.; rnd.update_scene(d, camera='cam_side', scene_option=opt); im = Image.fromarray(rnd.render()); m.geom_rgba[:] = rgba0; return im


# curves on the demo clock (window frames); the reference mapped by k = (t - t0) x slow x 50
td = np.arange(w0, w1+1)*.02; slow = float(M['slow']); Kr = len(RF['qf'])
kref = lambda t: int(np.clip(round((t-M['t0'])*slow/.02), 0, int(RF['motion_frames'])-1))
A0 = DL[f0-w0]
def slide_tw(L, A): Rr = A[:3, :3].T@L[:3, :3]; return (A[:3, :3].T@(L[:3, 3]-A[:3, 3]))[2]*1e3, np.degrees(np.arctan2(Rr[1, 0]-Rr[0, 1], Rr[0, 0]+Rr[1, 1]))
dsl = np.array([slide_tw(L, A0) for L in DL]); dsl[~Dm] = np.nan
RL = np.zeros((Kr, 4, 4)); RL[:, :3, :3] = RF['LR']; RL[:, :3, 3] = RF['Lp']; RL[:, 3, 3] = 1.
rsl = np.array([slide_tw(RL[kref(t)], RL[0]) for t in td]); rsl[td < M['t0']] = 0.; rsl[td > M['t1']] = rsl[np.searchsorted(td, M['t1'])]
FING = {'thumb': [0, 2, 3], 'index': [4, 6, 7], 'middle': [8, 10, 11], 'ring': [12, 14, 15], 'pinky': [16, 18, 19]}
dfl = {k: Dq[:, v].sum(1) for k, v in FING.items()}; rq = np.array([RF['qf'][kref(t)] for t in td]); rfl = {k: rq[:, v].sum(1) for k, v in FING.items()}
pan = [('slide along own axis (mm): demo blue, ref orange', dsl[:, 0], rsl[:, 0]), ('twist (deg)', dsl[:, 1], rsl[:, 1])]+[
       (f'{k} flexion sum (rad)', dfl[k]-dfl[k][f0-w0], rfl[k]-rfl[k][f0-w0]) for k in FING]


def plot():
    im = Image.new('RGB', (TW, 2*TH), 'black'); dr = ImageDraw.Draw(im); xl, xr, top, bot = 34, TW-6, 4, 2*TH-14; ph_ = (bot-top)/len(pan); X = lambda t: xl+(xr-xl)*(t-td[0])/(td[-1]-td[0]); sp = []
    for j, (lab, y1, y2) in enumerate(pan):
        y0_, y1_ = top+j*ph_+12, top+(j+1)*ph_-3; sp.append((y0_, y1_)); v = np.concatenate([y1[np.isfinite(y1)], y2, [0.]]); lo, hi = v.min(), v.max(); pad = .1*(hi-lo)+1e-3; lo, hi = lo-pad, hi+pad
        Y = lambda x: y1_-(y1_-y0_)*(x-lo)/(hi-lo); dr.text((xl, y0_-12), lab, fill=(230, 230, 230), font=FS); dr.rectangle([xl, y0_, xr, y1_], outline=(70, 70, 70))
        dr.rectangle([X(M['t0']), y0_+1, X(M['t1']), y1_-1], fill=(30, 30, 45)); dr.line([(xl, Y(0.)), (xr, Y(0.))], fill=(70, 70, 70))
        dr.text((2, y0_), '%.0f' % hi, fill=(150, 150, 150), font=FS); dr.text((2, y1_-10), '%.0f' % lo, fill=(150, 150, 150), font=FS)
        for yy, col in ((y2, (255, 160, 60)), (y1, (77, 163, 255))):
            pts = [(X(t), Y(v_)) for t, v_ in zip(td, yy) if np.isfinite(v_)]
            if len(pts) > 1: dr.line(pts, fill=col, width=2)
    dr.text((xl, bot+1), '%.1f s' % td[0], fill=(150, 150, 150), font=FS); dr.text((xr-40, bot+1), '%.1f s' % td[-1], fill=(150, 150, 150), font=FS); return im, X, sp


pl, X, sp = plot(); tmp = a.out.with_suffix('.frames'); tmp.mkdir(parents=True, exist_ok=True); nf = 0
hd = '%s | demo %s %.2f-%.2f s (%s) | reference: %s x%.1f, played back here on the demo clock' % (a.cat.upper(), M['take'], M['t0'], M['t1'],
     ', '.join('%s %s' % (k, M['demo'][k]) for k in ('slide_mm', 'twist_deg', 'closure_change_rad', 'axis_turn_deg') if k in M['demo']), M['finger_mode'], M['demo_fingers'])
for j, t in enumerate(td):
    ins = M['t0'] <= t <= M['t1']; img = Image.new('RGB', (2*TW+TW+TW, 2*TH+22), 'black'); ImageDraw.Draw(img).text((4, 3), hd[:190], fill=(160, 255, 160), font=F)
    if rgb is not None:
        k_ = int(np.argmin(abs(rgb[0]-t))); im = Image.open(Path(a.rgb_dir)/rgb[1][k_]).convert('RGB').resize((2*TW, int(2*TW*480/640)))
        im = im.crop((0, 0, 2*TW, 2*TH)); text(im, (4, 4), 'HUMAN  t %.2f s %s' % (t, '(segment)' if ins else '(outside)'), font=FB, fill=(120, 255, 160) if ins else (200, 200, 200)); img.paste(im, (0, 22))
    Ld = DL[j] if Dm[j] else None; c2 = tile(pose(Dq[j], Ld if Ld is not None else L0)); text(c2, (4, 4), 'DEMO on robot hand (raw q, demo pipette)', font=FB)
    if Ld is None: text(c2, (4, 22), 'pipette pose not usable', fill=(255, 120, 120))
    kr = kref(t) if t >= M['t0'] else 0; c3 = tile(pose(RF['qf'][kr], RL[kr])); text(c3, (4, 4), 'REFERENCE (CSV grip + gait)', font=FB)
    text(c3, (4, TH-20), 'ref frame %d / %d' % (kr, int(RF['motion_frames'])-1), fill=(255, 220, 120))
    img.paste(c2, (2*TW, 22)); img.paste(c3, (2*TW, 22+TH))
    c4 = pl.copy(); dr = ImageDraw.Draw(c4); xc = X(t); [dr.line([(xc, y0_), (xc, y1_)], fill=(255, 255, 255)) for y0_, y1_ in sp]; img.paste(c4, (3*TW, 22))
    img.save(tmp/f'{nf:05d}.png'); nf += 1
subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', str(50*a.playback), '-i', str(tmp/'%05d.png'), '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '23', '-r', '25', str(a.out)], check=True)
shutil.copy(tmp/f'{nf//2:05d}.png', a.out.with_suffix('.mid.png')); shutil.rmtree(tmp); print('wrote', a.out, flush=True)
