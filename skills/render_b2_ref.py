"""(12-04, user: "could you show an example of these episode?") Video of B2 references (skills/build_b2_refs.py): one row per reference =
  [human demo RGB of the piece being played (glove release; JsctRhf / hold phases: a text panel) | robot, KINEMATIC playback of the reference
   (arm + fingers = the reference command, pipette = the reference pipette pose; no physics) | hand close-up in the pipette frame]
Burned in: reference time, phase (demo take + its time / blend / JsctRhf rollout + its time / hold), goal reward on/off, grip of the playback
(axial = wrist position along the pipette, axis = pipette axis in the hand vs v15m, tilt). Demo phases show the demo's own hand-pipette
relation (glove pose estimate: fingers may sink into the barrel); the residual RL policy has to make it physical.
   MUJOCO_GL=egl .venv-rl-head/bin/python -I skills/render_b2_ref.py skills/data/b2_refs.npz OUT.mp4 --refs 3 17 40"""
import argparse, csv, json, os, subprocess, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
os.environ.setdefault('MUJOCO_GL', 'egl')
import numpy as np, mujoco
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter1d

ROOT = Path(__file__).resolve().parents[1]; BUNDLE = Path(os.path.expanduser('~/Downloads/wuji-glove-demo_hf')); REPO = 'LIDAR-GT/wuji-glove-demo'
p = argparse.ArgumentParser(); p.add_argument('refs', type=Path); p.add_argument('out', type=Path); p.add_argument('--refs', dest='ids', type=int, nargs='+', required=True)
p.add_argument('--tw', type=int, default=320); p.add_argument('--th', type=int, default=260); p.add_argument('--title', default='')
a = p.parse_args()
R = dict(np.load(a.refs)); g = np.load(ROOT/'tracker/grips/p01_left4v_final_v15m.npz'); rel = g['rel']
spec = mujoco.MjSpec.from_file(str(Path(str(R['task']))/'scene.xml')); spec.body('right_object').add_camera(name='pipcam', pos=[0, 0, 0], quat=[1, 0, 0, 0])
m = spec.compile(); d = mujoco.MjData(m); cid = m.camera('pipcam').id; wb, ob = m.body('right_wrist').id, m.body('right_object').id
acts = [m.actuator(i).name for i in range(m.nu)]; qa = np.array([m.jnt_qposadr[m.actuator_trnid[i, 0]] for i in range(m.nu)]); AI = R['act_idx']
oq = int(m.jnt_qposadr[m.body('right_object').jntadr[0]])
keep = {m.body(n).id for n in ('right_object', 'plunger_carrier', 'pipette_plunger')}
for b in range(m.nbody):
    x = b
    while x not in (0, wb): x = m.body_parentid[x]
    if x == wb: keep.add(b)
plg = {m.body(n).id for n in ('plunger_carrier', 'pipette_plunger')}   # the plunger rides on its own joint chain (pc_*), held to the barrel by equality
m.geom_rgba[[i for i in range(m.ngeom) if m.geom_bodyid[i] in plg], 3] = 0.   # constraints in physics: a kinematic playback leaves it behind, so it is hidden
rgba0 = m.geom_rgba.copy(); hide = np.array([m.geom_bodyid[i] not in keep for i in range(m.ngeom)])
F = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 12); FB = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 13)
TW, TH = a.tw, a.th; r = mujoco.Renderer(m, TH, TW); opt = mujoco.MjvOption(); opt.geomgroup[:] = [1, 1, 1, 1, 0, 0]


def folder(take): return take if take.startswith('cap') else f'left_pipette_{take}'


ROWS = {}
def rgb_path(take, t):
    if take not in ROWS:
        rr = list(csv.DictReader(open(BUNDLE/folder(take)/'frames.csv'))); ROWS[take] = (np.array([float(x['relative_time_s']) for x in rr]), rr)
    tt, rr = ROWS[take]; row = rr[int(np.argmin(np.abs(tt-t)))]; return BUNDLE/folder(take)/row['rgb_path'], f'{folder(take)}/{row["rgb_path"]}'


def text(img, xy, s, fill='white', font=F):
    dr = ImageDraw.Draw(img); x, y = xy; bb = dr.textbbox((x, y), s, font=font); dr.rectangle([bb[0]-3, bb[1]-2, bb[2]+3, bb[3]+2], fill=(0, 0, 0)); dr.text((x, y), s, fill=fill, font=font)


def qpos_of(i, k):
    q = R['qpos'][i].copy(); c = R['cmd'][R['off'][i]+k]; q[qa[AI]] = c; po = R['opose'][R['off'][i]+k]; q[oq:oq+3] = po[:3]; q[oq+3:oq+7] = po[3:]; return q


def poses(q):
    d.qpos[:] = q; mujoco.mj_forward(m, d); W = np.eye(4); W[:3, :3] = d.xmat[wb].reshape(3, 3); W[:3, 3] = d.xpos[wb]
    O = np.eye(4); O[:3, :3] = d.xmat[ob].reshape(3, 3); O[:3, 3] = d.xpos[ob]; return W, O


SRC = ['demo', 'blend', 'JsctRhf', 'hold']
need = {}
for i in a.ids:
    o, n = int(R['off'][i]), int(R['len'][i])
    for k in range(0, n, 2):
        if R['src_code'][o+k] <= 1 and not str(R['src_id'][o+k]).startswith('tail'): pth, url = rgb_path(str(R['src_id'][o+k]), float(R['src_t'][o+k])); need[pth] = url
todo = [(p_, u_) for p_, u_ in need.items() if not p_.exists()]
def fetch(pu):
    p_, u_ = pu; p_.parent.mkdir(parents=True, exist_ok=True); urllib.request.urlretrieve(f'https://huggingface.co/datasets/{REPO}/resolve/main/{u_}', p_)
print('demo frames', len(need), 'to fetch', len(todo), flush=True)
with ThreadPoolExecutor(16) as ex: list(ex.map(fetch, todo))
cache = {}; T = max(int(R['len'][i]) for i in a.ids)
for i in a.ids:
    o, n = int(R['off'][i]), int(R['len'][i]); Q = [qpos_of(i, k) for k in range(n)]; P = [poses(q) for q in Q]
    look = gaussian_filter1d(np.array([.5*W[:3, 3]+.5*O[:3, 3] for W, O in P]), 4, axis=0); W0 = P[0][0]; yaw = np.degrees(np.arctan2(W0[1, 2], W0[0, 2]))
    path = ' > '.join(json.loads(str(R['path'][i]))); tiles = []; last = None
    for k in range(0, T, 2):
        kk = min(k, n-1); W, O = P[kk]; sc, sid, st = int(R['src_code'][o+kk]), str(R['src_id'][o+kk]), float(R['src_t'][o+kk])
        if sc <= 1 and not sid.startswith('tail'): im = Image.open(rgb_path(sid, st)[0]).convert('RGB').resize((TW, TH)); text(im, (4, 4), f'human demo  {sid}  {st:5.2f} s', font=FB)
        else:
            im = Image.new('RGB', (TW, TH), (20, 22, 30)); text(im, (6, 6), 'no human demo here', font=FB)
            text(im, (6, 28), ('JsctRhf rollout %s at %.2f s (sim)' % (sid[4:], st)) if sc == 2 else 'blend into the JsctRhf rollout' if sc == 1 else 'hold the v15m command')
        L = np.linalg.inv(W)@O; ax_ = np.linalg.inv(L)[2, 3]*1e3; ang = np.degrees(np.arccos(np.clip(L[:3, 2]@rel[:3, 2], -1, 1))); tl = np.degrees(np.arccos(np.clip(O[2, 2], -1, 1)))
        d.qpos[:] = Q[kk]; mujoco.mj_forward(m, d); cam = mujoco.MjvCamera(); cam.lookat[:] = look[kk]; cam.distance = .62; cam.azimuth = yaw+180.; cam.elevation = -35.
        r.update_scene(d, camera=cam, scene_option=opt); c1 = Image.fromarray(r.render())
        gp = O[:3, :3].T@(W[:3, 3]-O[:3, 3]); phi = np.arctan2(gp[1], gp[0])+np.radians(75.); e = np.array([np.cos(phi), np.sin(phi), 0.])
        cz = e; cy = np.array([0, 0, 1.]); cx = np.cross(cy, cz); qt = np.zeros(4); mujoco.mju_mat2Quat(qt, np.stack([cx, cy, cz], 1).reshape(-1))
        m.cam_pos[cid] = np.array([0, 0, .5*.017+.5*gp[2]])+.30*e; m.cam_quat[cid] = qt; m.geom_rgba[hide, 3] = 0.; mujoco.mj_forward(m, d)
        r.update_scene(d, camera='pipcam', scene_option=opt); c2 = Image.fromarray(r.render()); m.geom_rgba[:] = rgba0
        ph = {0: 'demo %s %.1f s' % (sid, st), 1: 'blend', 2: 'JsctRhf %s %.1f s' % (sid[4:], st), 3: 'hold'}[sc]
        text(c1, (4, 4), 'ref %d  t %4.2f s  %s' % (i, kk*.02, ph), font=FB); text(c1, (4, TH-22), 'goal reward ' + ('ON' if kk >= int(R['goal_from'][i]) else 'off'), fill='lime' if kk >= int(R['goal_from'][i]) else 'white')
        text(c2, (4, 4), 'hand close-up (pipette frame)', font=FB); text(c2, (4, 22), 'plunger hidden (playback)'); text(c2, (4, TH-22), 'axial %+4.0f mm  axis %3.0f deg  tilt %3.0f deg' % (ax_, ang, tl))
        if 'roll' in R: text(c2, (4, TH-42), 'roll vs v15m %+4.0f deg  ' % R["roll"][o+kk], fill=(120, 220, 255))   # (12-04)
        hd = 'start: %s / %s' % (R['take'][i], R['label'][i]) + (' | start roll %+.0f, planned turn %+.0f' % (R['roll0'][i], R['roll_turn'][i]) if 'roll0' in R else '')
        row = Image.new('RGB', (3*TW, TH+18), (0, 0, 0)); ImageDraw.Draw(row).text((4, 2), (hd+' | path: %s' % path)[:170], fill=(255, 210, 120), font=F)
        [row.paste(x_, (j*TW, 18)) for j, x_ in enumerate([im, c1, c2])]; tiles.append(row)
    cache[i] = tiles; print('ref', i, 'rendered', n, 'frames', flush=True)
H = (TH+18)*len(a.ids)+(26 if a.title else 0); tmp = a.out.with_suffix('.frames'); tmp.mkdir(exist_ok=True)
for k in range(len(cache[a.ids[0]])):
    fr = Image.new('RGB', (3*TW, H), 'black'); y0 = 0
    if a.title: ImageDraw.Draw(fr).text((6, 5), a.title, fill='white', font=FB); y0 = 26
    for j_, i in enumerate(a.ids): fr.paste(cache[i][k], (0, y0+j_*(TH+18)))
    fr.save(tmp/f'{k:05d}.png')
for rate, suf in ((25, ''), (12.5, '_half')):
    o_ = a.out if not suf else a.out.with_name(a.out.stem+suf+'.mp4')
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', str(rate), '-i', str(tmp/'%05d.png'), '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '22', '-r', '25', str(o_)], check=True)
    print('wrote', o_, flush=True)
import shutil; shutil.rmtree(tmp)
