"""(12-08, user: "could you provide the reference videos for all categories") Kinematic video of the per-category hand references of
skills/build_cat_refs.py (no physics): every frame = the wrist at the start pose, the fingers at the reference posture (qf), the pipette at
the reference relation (Lp / LR, the demo's pipette motion relative to the hand). One row per category:
  [overview | side close-up (wrist frame) | along-axis close-up | time plots: slide along the pipette's own axis (+ = plunger-ward), twist
   about it (+ = counter-clockwise seen from the plunger end), turn of the long axis, largest finger-joint change]
The close-up cameras are fixed in the wrist frame (the hand stays put); 4 coloured stripes + 10 mm ticks on the barrel show twist and slide.
Shorter references hold their last frame ("hold") until the longest ends.
   MUJOCO_GL=egl .venv-rl-head/bin/python -I skills/render_catref.py skills/data/catref OUT.mp4 --cats up,down,cw,ccw [--title T]"""
import argparse, json, os, subprocess, shutil
from pathlib import Path
os.environ.setdefault('MUJOCO_GL', 'egl')
import numpy as np, mujoco
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser(); p.add_argument('prefix'); p.add_argument('out', type=Path); p.add_argument('--cats', default='up,down,cw,ccw,ungrasp,regrasp,flip_out,flip_in')
p.add_argument('--task', default='tasks/task_p01L4vtec_left_take4'); p.add_argument('--tw', type=int, default=300); p.add_argument('--th', type=int, default=250)
p.add_argument('--stride', type=int, default=2); p.add_argument('--title', default='')
a = p.parse_args(); R_ = lambda x: Path(x) if Path(x).is_absolute() else ROOT/x
cats = a.cats.split(','); RF = {c: np.load(R_(f'{a.prefix}_{c}_ref.npz')) for c in cats}; ST = np.load(R_(f'{a.prefix}_{cats[0]}_start.npz'))
q0 = ST['qpos'][0].astype(np.float64)
BARREL = np.array([-.0077, 0.])   # pipette frame: barrel axis = BARREL + t z (hand_pose_grip.BARREL)
spec = mujoco.MjSpec.from_file(str(R_(a.task)/'scene.xml'))
for nm in ('side', 'axis'): spec.body('right_wrist').add_camera(name='cam_'+nm, pos=[0, 0, 0], quat=[1, 0, 0, 0])
m0 = spec.compile(); ob0 = m0.body('right_object').id; V = []
for g in range(m0.ngeom):   # barrel stripes (4 colours, 90 deg apart) + a tick every 10 mm, from the pipette mesh's outer radius
    if m0.geom_bodyid[g] != ob0 or m0.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH: continue
    mi = m0.geom_dataid[g]; v = m0.mesh_vert[m0.mesh_vertadr[mi]:m0.mesh_vertadr[mi]+m0.mesh_vertnum[mi]]; R0 = np.zeros(9); mujoco.mju_quat2Mat(R0, m0.geom_quat[g]); V.append(v@R0.reshape(3, 3).T+m0.geom_pos[g])
V = np.concatenate(V); rel = V[:, :2]-BARREL; rr = np.linalg.norm(rel, axis=1); ph = np.arctan2(rel[:, 1], rel[:, 0])
cols = [[1., .2, .8, 1.], [.1, .9, 1., 1.], [1., .9, .1, 1.], [1., .5, .1, 1.]]
for k_, phi in enumerate(np.radians([0., 90., 180., 270.])):
    dphi = np.abs((ph-phi+np.pi) % (2*np.pi)-np.pi) < np.radians(25)
    for z in np.arange(-.115, .095, .005):
        s_ = dphi & (np.abs(V[:, 2]-z) < .003)
        if s_.sum() < 3: continue
        rad = rr[s_].max()+.0006; tick = abs(z/.01-round(z/.01)) < 1e-6
        spec.body('right_object').add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[.0006, .0032 if tick else .0011, .0006 if tick else .0026],
                                           pos=[BARREL[0]+rad*np.cos(phi), BARREL[1]+rad*np.sin(phi), z], quat=[np.cos(phi/2), 0, 0, np.sin(phi/2)], rgba=cols[k_], contype=0, conaffinity=0, group=0)
m = spec.compile(); d = mujoco.MjData(m); wb, ob = m.body('right_wrist').id, m.body('right_object').id; assert m.nq == len(q0)
oq = int(m.jnt_qposadr[m.body('right_object').jntadr[0]]); PC = int(m.jnt_qposadr[m.joint('pc_x').id]) if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, 'pc_x') >= 0 else None; fn = [str(x) for x in RF[cats[0]]['act_names'] if str(x).startswith('r_')]
fa = np.array([m.jnt_qposadr[m.actuator(n).trnid[0]] for n in fn])
keep = {ob}|{m.body(n).id for n in ('plunger_carrier', 'pipette_plunger') if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) >= 0}
for b in range(m.nbody):
    x = b
    while x not in (0, wb): x = m.body_parentid[x]
    if x == wb: keep.add(b)
rgba0 = m.geom_rgba.copy(); hide = np.array([m.geom_bodyid[i] not in keep for i in range(m.ngeom)])
dist_ids = [m.body(n).id for n in ('right_thumb_distal', 'right_index_finger_distal', 'right_middle_finger_distal', 'right_ring_finger_distal', 'right_pinky_distal')]
F = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 12); FB = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 13)
FS = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 10)
TW, TH = a.tw, a.th; rnd = mujoco.Renderer(m, TH, TW); opt = mujoco.MjvOption(); opt.geomgroup[:] = [1, 1, 1, 1, 0, 0]


def text(img, xy, s, fill='white', font=F):
    dr = ImageDraw.Draw(img); x, y = xy; bb = dr.textbbox((x, y), s, font=font); dr.rectangle([bb[0]-3, bb[1]-2, bb[2]+3, bb[3]+2], fill=(0, 0, 0)); dr.text((x, y), s, fill=fill, font=font)


def T(b): X = np.eye(4); X[:3, :3] = d.xmat[b].reshape(3, 3); X[:3, 3] = d.xpos[b]; return X


def fwd(q): d.qpos[:] = q; mujoco.mj_forward(m, d)


def look_cam(cid, target, cz, up, dist):
    cz = cz/np.linalg.norm(cz); cy = up-cz*(up@cz); cy /= np.linalg.norm(cy); cx = np.cross(cy, cz); qt = np.zeros(4)
    mujoco.mju_mat2Quat(qt, np.stack([cx, cy, cz], 1).reshape(-1)); m.cam_pos[cid] = target+dist*cz; m.cam_quat[cid] = qt


fwd(q0); W0 = T(wb); Wi = np.linalg.inv(W0); L0 = Wi@T(ob); u = L0[:3, 2]
tips = np.array([(Wi@np.r_[d.xpos[b], 1.])[:3] for b in dist_ids]); fist = .5*tips.mean(0); o = L0[:3, 3]; c = o+u*((fist-o)@u)
pv = fist-c; pv -= u*(pv@u); pv /= np.linalg.norm(pv); side = np.cross(u, pv); side /= np.linalg.norm(side)
look_cam(m.camera('cam_side').id, c, side, u, .24); look_cam(m.camera('cam_axis').id, c, np.cos(np.radians(35))*u+np.sin(np.radians(35))*side, pv, .26)
look = .5*d.xpos[wb]+.5*d.xpos[ob]; az = np.degrees(np.arctan2(W0[1, 2], W0[0, 2]))+180.+90.


def ref_q(R, k):
    k = min(k, len(R['qf'])-1); q = q0.copy(); q[fa] = R['qf'][k]; L = np.eye(4); L[:3, :3] = R['LR'][k]; L[:3, 3] = R['Lp'][k]; G = W0@L
    q[oq:oq+3] = G[:3, 3]; qt = np.zeros(4); mujoco.mju_mat2Quat(qt, G[:3, :3].reshape(-1)); q[oq+3:oq+7] = qt
    if PC is not None:   # (12-09) the plunger carrier rides on the pipette (else it floats at the first start's pose)
        from scipy.spatial.transform import Rotation as Rt; q[PC:PC+3] = G[:3, 3]; q[PC+3:PC+6] = Rt.from_matrix(G[:3, :3]).as_euler('XYZ')
    return q


def tile(q, cam=None):
    fwd(q)
    if cam is None:
        cm = mujoco.MjvCamera(); cm.lookat[:] = look; cm.distance = .62; cm.azimuth = az; cm.elevation = -35.; rnd.update_scene(d, camera=cm, scene_option=opt)
    else: m.geom_rgba[hide, 3] = 0.; rnd.update_scene(d, camera=cam, scene_option=opt)
    im = Image.fromarray(rnd.render()); m.geom_rgba[:] = rgba0; return im


def curves(R):
    Lr = np.zeros((len(R['Lp']), 4, 4)); Lr[:, :3, :3] = R['LR']; Lr[:, :3, 3] = R['Lp']; Lr[:, 3, 3] = 1.; A = Lr[0, :3, :3]
    sl = np.einsum('i,ni->n', A[:, 2], Lr[:, :3, 3]-Lr[0, :3, 3])*1e3; Rr = np.einsum('ji,njk->nik', A, Lr[:, :3, :3])
    tw = np.degrees(np.unwrap(np.arctan2(Rr[:, 1, 0]-Rr[:, 0, 1], Rr[:, 0, 0]+Rr[:, 1, 1]))); turn = np.degrees(np.arccos(np.clip(Rr[:, 2, 2], -1, 1)))
    jm = np.degrees(np.abs(R['qf']-R['qf'][0]).max(1)); return [('slide along own axis (mm)', sl), ('twist about it (deg)', tw), ('long-axis turn (deg)', turn), ('finger max joint change (deg)', jm)]


def plot(R, Tm):
    cv = curves(R); im = Image.new('RGB', (TW, TH), 'black'); dr = ImageDraw.Draw(im); xl, xr, top, bot = 36, TW-8, 4, TH-14; ph_ = (bot-top)/len(cv); tmax = (Tm-1)*.02
    X = lambda tt: xl+(xr-xl)*tt/tmax; spans = []
    for i_, (lab, y) in enumerate(cv):
        y0_, y1_ = top+i_*ph_+12, top+(i_+1)*ph_-4; spans.append((y0_, y1_)); lo, hi = min(y.min(), 0.), max(y.max(), 0.); pad = .1*(hi-lo)+1e-3; lo, hi = lo-pad, hi+pad
        Y = lambda v: y1_-(y1_-y0_)*(v-lo)/(hi-lo); dr.text((xl, y0_-12), lab, fill=(230, 230, 230), font=FS); dr.rectangle([xl, y0_, xr, y1_], outline=(70, 70, 70))
        dr.line([(xl, Y(0.)), (xr, Y(0.))], fill=(70, 70, 70)); dr.text((2, Y(y[-1])-6), '%.0f' % y[-1], fill=(150, 150, 150), font=FS)
        x_mo = X((int(R['motion_frames'])-1)*.02); dr.line([(x_mo, y0_), (x_mo, y1_)], fill=(90, 90, 40))
        dr.line([(X(k*.02), Y(v)) for k, v in enumerate(y)], fill=(255, 160, 60), width=2)
    dr.text((xl, bot+1), '0 s', fill=(150, 150, 150), font=FS); dr.text((xr-30, bot+1), '%.1f s' % tmax, fill=(150, 150, 150), font=FS); return im, X, spans, [v for _, v in cv]


Tm = max(len(RF[c]['qf']) for c in cats); rows = {}
for cat in cats:
    R = RF[cat]; M = json.loads(str(R['meta'])); K = int(R['motion_frames']); pl, X, spans, vals = plot(R, Tm); n = len(R['qf'])
    dm = M['demo']; dd = ', '.join('%s %s' % (k_, dm[k_]) for k_ in ('slide_mm', 'twist_deg', 'closure_change_rad', 'axis_turn_deg') if k_ in dm)
    hd = '%s | demo %s %.2f-%.2f s (%s) x%.0f slower, then %.1f s hold | fingers: %s x%.1f' % (cat.upper(), M['take'], M['t0'], M['t1'], dd, M['slow'], M['hold_s'], M['finger_mode'], M['demo_fingers'])
    fr = []
    for k in range(0, Tm, a.stride):
        kk = min(k, n-1); q = ref_q(R, kk); c1, c2, c3 = tile(q), tile(q, 'cam_side'), tile(q, 'cam_axis'); ph = 'motion' if kk < K-1 else 'hold'
        text(c1, (4, 4), '%s  t %4.2f s  (%s)' % (cat, k*.02, ph), font=FB, fill=(120, 255, 160) if ph == 'motion' else (255, 220, 120))
        text(c2, (4, 4), 'side (wrist frame)', font=FB); text(c3, (4, 4), 'along the axis', font=FB)
        c4 = pl.copy(); dr = ImageDraw.Draw(c4); xc = X(kk*.02)
        for (y0_, y1_), v_ in zip(spans, vals): dr.line([(xc, y0_), (xc, y1_)], fill=(255, 255, 255)); dr.text((TW-52, y0_-12), '%+6.1f' % v_[kk], fill=(255, 160, 60), font=FS)
        row = Image.new('RGB', (4*TW, TH+18), 'black'); ImageDraw.Draw(row).text((4, 2), hd[:200], fill=(160, 255, 160), font=F)
        [row.paste(x_, (i_*TW, 18)) for i_, x_ in enumerate([c1, c2, c3, c4])]; fr.append(row)
    rows[cat] = fr; print('rendered', cat, flush=True)
H = (TH+18)*len(cats)+(26 if a.title else 0); tmp = a.out.with_suffix('.frames'); tmp.mkdir(exist_ok=True, parents=True)
for k in range(len(rows[cats[0]])):
    img = Image.new('RGB', (4*TW, H), 'black'); y0 = 0
    if a.title: ImageDraw.Draw(img).text((6, 5), a.title, fill='white', font=FB); y0 = 26
    for i_, cat in enumerate(cats): img.paste(rows[cat][k], (0, y0+i_*(TH+18)))
    img.save(tmp/f'{k:05d}.png')
subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', str(50/a.stride), '-i', str(tmp/'%05d.png'), '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '23', '-r', '25', str(a.out)], check=True)
shutil.copy(tmp/f'{len(rows[cats[0]])-1:05d}.png', a.out.with_suffix('.last.png')); shutil.copy(tmp/f'{len(rows[cats[0]])//3:05d}.png', a.out.with_suffix('.mid.png'))
shutil.rmtree(tmp); print('wrote', a.out, flush=True)
