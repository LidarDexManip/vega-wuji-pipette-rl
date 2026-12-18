"""(12-09, user: "for rotate motion, I saw that thumb moves a lot on human, but in the reference, I feel like the thumb barely move") Thumb
close-up comparison of category references against their source demo, kinematic, on the demo clock (half speed). One row per category:
  [human RGB | DEMO on the robot hand (the release's q, demo pipette) | REFERENCE A | REFERENCE B | the 4 thumb joints over time (demo blue,
   A orange, B green)]
The robot tiles use a camera fixed in the wrist frame looking at the thumb (set from the reference start).
   MUJOCO_GL=egl .venv-rl-head/bin/python -I skills/render_thumb_cmp.py OUT.mp4 --cats cw,ccw --refs '{cat}' '{cat}full' --rgb-root DIR"""
import argparse, csv, json, os, subprocess, shutil
from pathlib import Path
os.environ.setdefault('MUJOCO_GL', 'egl')
import numpy as np, mujoco
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser(); p.add_argument('out', type=Path); p.add_argument('--cats', default='cw,ccw'); p.add_argument('--refs', nargs=2, default=['{cat}', '{cat}full'])
p.add_argument('--prefix', default='skills/data/catref'); p.add_argument('--series', default='skills/data/skill4obj_series_50hz.npz')
p.add_argument('--hf', default=str(Path.home()/'Downloads/wuji-glove-demo_hf_new')); p.add_argument('--rgb-root', required=True, help='folder with hf_rgb_<take>/ frame folders')
p.add_argument('--task', default='tasks/task_p01L4vtec_left_take4'); p.add_argument('--pad', type=float, default=.3); p.add_argument('--tw', type=int, default=300); p.add_argument('--th', type=int, default=250)
p.add_argument('--title', default='')
a = p.parse_args(); R_ = lambda x: Path(x) if Path(x).is_absolute() else ROOT/x
Z = np.load(R_(a.series)); info = json.loads(str(Z['info'])); dfn = info['finger_names']; dfn = eval(dfn) if isinstance(dfn, str) else dfn
spec = mujoco.MjSpec.from_file(str(R_(a.task)/'scene.xml')); spec.body('right_wrist').add_camera(name='cam_thumb', pos=[0, 0, 0], quat=[1, 0, 0, 0])
m = spec.compile(); d = mujoco.MjData(m); wb, ob = m.body('right_wrist').id, m.body('right_object').id; oq = int(m.jnt_qposadr[m.body('right_object').jntadr[0]])
fn = ['r_'+x[2:] for x in dfn]; fa = np.array([m.jnt_qposadr[m.actuator(x).trnid[0]] for x in fn])
keep = {ob}|{m.body(x).id for x in ('plunger_carrier', 'pipette_plunger') if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, x) >= 0}
for b in range(m.nbody):
    x = b
    while x not in (0, wb): x = m.body_parentid[x]
    if x == wb: keep.add(b)
rgba0 = m.geom_rgba.copy(); hide = np.array([m.geom_bodyid[k] not in keep for k in range(m.ngeom)])
F = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 12); FB = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 13)
FS = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 10); TW, TH = a.tw, a.th; rnd = mujoco.Renderer(m, TH, TW); opt = mujoco.MjvOption(); opt.geomgroup[:] = [1, 1, 1, 1, 0, 0]


def T(b): X = np.eye(4); X[:3, :3] = d.xmat[b].reshape(3, 3); X[:3, 3] = d.xpos[b]; return X


def text(img, xy, s, fill='white', font=F):
    dr = ImageDraw.Draw(img); x, y = xy; bb = dr.textbbox((x, y), s, font=font); dr.rectangle([bb[0]-3, bb[1]-2, bb[2]+3, bb[3]+2], fill=(0, 0, 0)); dr.text((x, y), s, fill=fill, font=font)


cats = a.cats.split(','); rows = {}; TH_J = [0, 1, 2, 3]
for cat in cats:
    RA, RB = (np.load(R_(f"{a.prefix}_{r.format(cat=cat)}_ref.npz")) for r in a.refs); M = json.loads(str(RA['meta'])); q0 = np.load(R_(f'{a.prefix}_{cat}_start.npz'))['qpos'][0].astype(float)
    d.qpos[:] = q0; mujoco.mj_forward(m, d); W0 = T(wb); Wi = np.linalg.inv(W0); L0 = Wi@T(ob); u = L0[:3, 2]
    tip = (Wi@np.r_[d.xpos[m.body('right_thumb_distal').id], 1.])[:3]; others = np.array([(Wi@np.r_[d.xpos[m.body(n).id], 1.])[:3] for n in ('right_index_finger_distal', 'right_middle_finger_distal', 'right_ring_finger_distal', 'right_pinky_distal')]).mean(0)
    dv = tip-others; dv -= u*(dv@u); dv /= np.linalg.norm(dv); cz = dv*np.cos(np.radians(25))+u*np.sin(np.radians(25)); cz /= np.linalg.norm(cz)
    cy = u-cz*(u@cz); cy /= np.linalg.norm(cy); cx = np.cross(cy, cz); qt = np.zeros(4); mujoco.mju_mat2Quat(qt, np.stack([cx, cy, cz], 1).reshape(-1))
    cid = m.camera('cam_thumb').id; m.cam_pos[cid] = tip+.16*cz; m.cam_quat[cid] = qt

    def pose(fq, L):
        q = q0.copy(); q[fa] = fq; G = W0@L; q[oq:oq+3] = G[:3, 3]; qq = np.zeros(4); mujoco.mju_mat2Quat(qq, G[:3, :3].reshape(-1)); q[oq+3:oq+7] = qq
        d.qpos[:] = q; mujoco.mj_forward(m, d); m.geom_rgba[hide, 3] = 0.; rnd.update_scene(d, camera='cam_thumb', scene_option=opt); im = Image.fromarray(rnd.render()); m.geom_rgba[:] = rgba0; return im
    i = int(np.flatnonzero((Z['take'] == M['take']) & (Z['speed'] == 1.0))[0]); s0 = int(Z['starts'][i]); n = int(Z['lens'][i])
    f0, f1 = int(round(M['t0']/.02)), int(round(M['t1']/.02)); w0, w1 = max(f0-int(a.pad/.02), 0), min(f1+int(a.pad/.02), n-1)
    Dq = Z['q'][s0+w0:s0+w1+1].astype(float); DL = Z['oL'][s0+w0:s0+w1+1].astype(float); Dm = Z['om'][s0+w0:s0+w1+1]; td = np.arange(w0, w1+1)*.02; slow = float(M['slow'])
    kref = lambda R, t: int(np.clip(round((t-M['t0'])*slow/.02), 0, int(R['motion_frames'])-1)) if t >= M['t0'] else 0
    RL = lambda R, k: np.block([[R['LR'][k], R['Lp'][k][:, None]], [np.zeros((1, 3)), np.ones((1, 1))]])
    rows_csv = list(csv.DictReader(open(Path(a.hf)/f"left_pipette_{M['take']}"/'frames.csv'))); rt = np.array([float(r['relative_time_s']) for r in rows_csv]); rp = [Path(r['rgb_path']).name for r in rows_csv]
    cA = np.array([RA['qf'][kref(RA, t)] for t in td]); cB = np.array([RB['qf'][kref(RB, t)] for t in td])
    pl = Image.new('RGB', (TW, TH), 'black'); dr = ImageDraw.Draw(pl); xl, xr, top, bot = 30, TW-6, 4, TH-14; ph = (bot-top)/4; X = lambda t: xl+(xr-xl)*(t-td[0])/(td[-1]-td[0]); sp = []
    for j_, j in enumerate(TH_J):
        y0_, y1_ = top+j_*ph+12, top+(j_+1)*ph-3; sp.append((y0_, y1_)); ys = [np.degrees(Dq[:, j]), np.degrees(cA[:, j]), np.degrees(cB[:, j])]; v = np.concatenate(ys); lo, hi = v.min()-2, v.max()+2
        Y = lambda x: y1_-(y1_-y0_)*(x-lo)/(hi-lo); dr.text((xl, y0_-12), dfn[j][2:]+' (deg)', fill=(230, 230, 230), font=FS); dr.rectangle([xl, y0_, xr, y1_], outline=(70, 70, 70))
        dr.rectangle([X(M['t0']), y0_+1, X(M['t1']), y1_-1], fill=(30, 30, 45)); dr.text((2, y0_), '%.0f' % hi, fill=(150, 150, 150), font=FS); dr.text((2, y1_-10), '%.0f' % lo, fill=(150, 150, 150), font=FS)
        for yy, col in zip(ys, ((77, 163, 255), (255, 160, 60), (120, 220, 120))): dr.line([(X(t), Y(v_)) for t, v_ in zip(td, yy)], fill=col, width=2)
    fr = []
    for j, t in enumerate(td):
        ins = M['t0'] <= t <= M['t1']; row = Image.new('RGB', (5*TW, TH+18), 'black')
        ImageDraw.Draw(row).text((4, 2), '%s | demo %s %.2f-%.2f s | A = %s, B = %s' % (cat.upper(), M['take'], M['t0'], M['t1'], a.refs[0].format(cat=cat), a.refs[1].format(cat=cat)), fill=(160, 255, 160), font=F)
        k_ = int(np.argmin(abs(rt-t))); f = Path(a.rgb_root)/f"hf_rgb_{M['take']}"/rp[k_]
        im = Image.open(f).convert('RGB').resize((TW, int(TW*.75))) if f.exists() else Image.new('RGB', (TW, TH)); c0 = Image.new('RGB', (TW, TH)); c0.paste(im, (0, (TH-im.size[1])//2))
        text(c0, (4, 4), 'HUMAN t %.2f s' % t, font=FB, fill=(120, 255, 160) if ins else (190, 190, 190))
        c1 = pose(Dq[j], DL[j] if Dm[j] else L0); text(c1, (4, 4), 'DEMO on robot (thumb view)', font=FB)
        kA, kB = kref(RA, t), kref(RB, t); c2 = pose(RA['qf'][kA], RL(RA, kA)); text(c2, (4, 4), 'A: ' + a.refs[0].format(cat=cat), font=FB, fill=(255, 160, 60))
        c3 = pose(RB['qf'][kB], RL(RB, kB)); text(c3, (4, 4), 'B: ' + a.refs[1].format(cat=cat), font=FB, fill=(120, 220, 120))
        c4 = pl.copy(); dd = ImageDraw.Draw(c4); [dd.line([(X(t), y0_), (X(t), y1_)], fill=(255, 255, 255)) for y0_, y1_ in sp]
        [row.paste(x_, (i_*TW, 18)) for i_, x_ in enumerate([c0, c1, c2, c3, c4])]; fr.append(row)
    rows[cat] = fr; print('rendered', cat, flush=True)
N = max(len(v) for v in rows.values()); H = (TH+18)*len(cats)+(26 if a.title else 0); tmp = a.out.with_suffix('.frames'); tmp.mkdir(parents=True, exist_ok=True)
for k in range(N):
    img = Image.new('RGB', (5*TW, H), 'black'); y0 = 0
    if a.title: ImageDraw.Draw(img).text((6, 5), a.title, fill='white', font=FB); y0 = 26
    for i_, cat in enumerate(cats): img.paste(rows[cat][min(k, len(rows[cat])-1)], (0, y0+i_*(TH+18)))
    img.save(tmp/f'{k:05d}.png')
subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', '25', '-i', str(tmp/'%05d.png'), '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '23', str(a.out)], check=True)
shutil.copy(tmp/f'{N//2:05d}.png', a.out.with_suffix('.mid.png')); shutil.rmtree(tmp); print('wrote', a.out, flush=True)
