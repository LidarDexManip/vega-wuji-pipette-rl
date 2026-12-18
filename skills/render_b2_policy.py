"""(12-05, user: "Do you have a video for DexGO sigma fix branch") Video of a trained B2 policy in physics next to its reference. Input = a recording
from skills/eval_b2_replay.py --record (per-step qpos before the resets, goal distance E to v15m, end metrics, which worlds dropped). One row per
chosen world = [policy rollout (physics, VOC 0) | hand close-up of the policy in the pipette frame | the reference at the same frame (kinematic
playback: arm + fingers = the reference command, pipette = the reference pipette pose; no physics)].
Burned in: start class / reference / planned turn, time, phase of the reference (demo piece / blend / JsctRhf rollout / hold), E to v15m, in-hand
error vs v15m (mm / deg), roll about the pipette axis vs v15m, tilt, and HELD / DROPPED (frozen on the drop frame).
   MUJOCO_GL=egl .venv-rl-head/bin/python -I skills/render_b2_policy.py REC.npz OUT.mp4 --worlds 83 68 48 46 [--title T]"""
import argparse, json, os, subprocess, shutil
from pathlib import Path
os.environ.setdefault('MUJOCO_GL', 'egl')
import numpy as np, mujoco
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter1d

ROOT = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser(); p.add_argument('rec', type=Path); p.add_argument('out', type=Path); p.add_argument('--worlds', type=int, nargs='+', required=True)
p.add_argument('--tw', type=int, default=360); p.add_argument('--th', type=int, default=300); p.add_argument('--title', default='')
a = p.parse_args()
Z = dict(np.load(a.rec)); R = dict(np.load(ROOT/str(Z['refs']))); keys = [str(k) for k in Z['keys']]
spec = mujoco.MjSpec.from_file(str(Path(str(R['task']))/'scene.xml')); spec.body('right_object').add_camera(name='pipcam', pos=[0, 0, 0], quat=[1, 0, 0, 0])
m = spec.compile(); d = mujoco.MjData(m); cid = m.camera('pipcam').id; wb, ob = m.body('right_wrist').id, m.body('right_object').id
assert m.nq == Z['qpos'].shape[2], (m.nq, Z['qpos'].shape)
qa = np.array([m.jnt_qposadr[m.actuator_trnid[i, 0]] for i in range(m.nu)]); AI = R['act_idx']; oq = int(m.jnt_qposadr[m.body('right_object').jntadr[0]])
keep = {m.body(n).id for n in ('right_object', 'plunger_carrier', 'pipette_plunger')}
for b in range(m.nbody):
    x = b
    while x not in (0, wb): x = m.body_parentid[x]
    if x == wb: keep.add(b)
plg = np.array([m.geom_bodyid[i] in {m.body(n).id for n in ('plunger_carrier', 'pipette_plunger')} for i in range(m.ngeom)])
rgba0 = m.geom_rgba.copy(); hide = np.array([m.geom_bodyid[i] not in keep for i in range(m.ngeom)])
F = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 12); FB = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 13)
TW, TH = a.tw, a.th; r = mujoco.Renderer(m, TH, TW); opt = mujoco.MjvOption(); opt.geomgroup[:] = [1, 1, 1, 1, 0, 0]
SRC = {0: 'demo %s %.1f s', 1: 'blend', 2: 'JsctRhf %s %.1f s', 3: 'hold v15m cmd'}


def text(img, xy, s, fill='white', font=F):
    dr = ImageDraw.Draw(img); x, y = xy; bb = dr.textbbox((x, y), s, font=font); dr.rectangle([bb[0]-3, bb[1]-2, bb[2]+3, bb[3]+2], fill=(0, 0, 0)); dr.text((x, y), s, fill=fill, font=font)


def poses(q):
    d.qpos[:] = q; mujoco.mj_forward(m, d); W = np.eye(4); W[:3, :3] = d.xmat[wb].reshape(3, 3); W[:3, 3] = d.xpos[wb]
    O = np.eye(4); O[:3, :3] = d.xmat[ob].reshape(3, 3); O[:3, 3] = d.xpos[ob]; return W, O


def ref_q(j, k):
    q = Z['qpos0'][0].astype(np.float64).copy(); q[:] = R['qpos'][j]; c = R['cmd'][R['off'][j]+k]; q[qa[AI]] = c; po = R['opose'][R['off'][j]+k]; q[oq:oq+3] = po[:3]; q[oq+3:oq+7] = po[3:]
    return q


def overview(q, look, az, plunger=True):
    d.qpos[:] = q; mujoco.mj_forward(m, d); cam = mujoco.MjvCamera(); cam.lookat[:] = look; cam.distance = .62; cam.azimuth = az; cam.elevation = -35.
    if not plunger: m.geom_rgba[plg, 3] = 0.
    r.update_scene(d, camera=cam, scene_option=opt); im = Image.fromarray(r.render()); m.geom_rgba[:] = rgba0; return im


def closeup(q):
    W, O = poses(q); gp = O[:3, :3].T@(W[:3, 3]-O[:3, 3]); phi = np.arctan2(gp[1], gp[0])+np.radians(75.); e = np.array([np.cos(phi), np.sin(phi), 0.])
    cz = e; cy = np.array([0, 0, 1.]); cx = np.cross(cy, cz); qt = np.zeros(4); mujoco.mju_mat2Quat(qt, np.stack([cx, cy, cz], 1).reshape(-1))
    m.cam_pos[cid] = np.array([0, 0, .5*.017+.5*gp[2]])+.30*e; m.cam_quat[cid] = qt; m.geom_rgba[hide, 3] = 0.; mujoco.mj_forward(m, d)
    r.update_scene(d, camera='pipcam', scene_option=opt); im = Image.fromarray(r.render()); m.geom_rgba[:] = rgba0; return im


T = max(int(Z['first'][w]) for w in a.ids) if hasattr(a, 'ids') else max(int(Z['first'][w]) for w in a.worlds)
cache = {}
for w in a.worlds:
    j = int(Z['pick'][w]); o, n = int(R['off'][j]), int(R['len'][j]); f = int(Z['first'][w]); held = bool(Z['succ'][w]); cl = keys[int(Z['cls'][w])]
    Q = Z['qpos'][:f, w].astype(np.float64); P = [poses(q) for q in Q]; look = gaussian_filter1d(np.array([.5*W[:3, 3]+.5*O[:3, 3] for W, O in P]), 4, axis=0)
    RQ = [ref_q(j, min(k+1, n-1)) for k in range(f)]; RP = [poses(q) for q in RQ]; rlook = gaussian_filter1d(np.array([.5*W[:3, 3]+.5*O[:3, 3] for W, O in RP]), 4, axis=0)
    W0 = P[0][0]; az = np.degrees(np.arctan2(W0[1, 2], W0[0, 2]))+180.
    res = 'HELD to the end (%.1f s)' % (f*.02) if held else 'DROPPED at %.1f s' % (f*.02)
    hd = 'class %s | ref %d (%s) | start roll %+.0f vs v15m, planned turn %+.0f | %s' % ('tail (JsctRhf mid-state)' if cl == 'tail' else 'roll %+d' % int(float(cl)), j, R['take'][j], R['roll0'][j], R['roll_turn'][j], res)
    tiles = []
    for k in range(0, T, 2):
        kk = min(k, f-1); sc, sid, st = int(R['src_code'][o+min(kk+1, n-1)]), str(R['src_id'][o+min(kk+1, n-1)]), float(R['src_t'][o+min(kk+1, n-1)])
        ph = (SRC[sc] % ((sid, st) if sc == 0 else (sid[4:], st))) if sc in (0, 2) else SRC[sc]
        c1 = overview(Q[kk], look[kk], az); c2 = closeup(Q[kk]); c3 = overview(RQ[kk], rlook[kk], az, plunger=False)
        E, L = float(Z['E'][kk, w]), Z['last'][kk, w]; over = k >= f-1
        text(c1, (4, 4), 'POLICY (physics, VOC 0)  t %5.2f s' % (kk*.02), font=FB); text(c1, (4, 22), 'E to v15m %5.1f' % E, fill=(120, 220, 255))
        if over: text(c1, (4, TH-22), ('HELD - end' if held else 'DROPPED (frozen)'), fill='lime' if held else 'red', font=FB)
        text(c2, (4, 4), 'policy hand close-up (pipette frame)', font=FB)
        text(c2, (4, TH-40), 'vs v15m: in-hand %4.0f mm %4.0f deg' % (L[0], L[1])); text(c2, (4, TH-22), 'roll %4.0f deg   tilt %3.0f deg' % (L[2], L[3]))
        text(c3, (4, 4), 'REFERENCE (kinematic) %s' % ph, font=FB); text(c3, (4, TH-22), 'ref roll vs v15m %+4.0f deg' % R['roll'][o+min(kk+1, n-1)], fill=(120, 220, 255))
        row = Image.new('RGB', (3*TW, TH+18), (0, 0, 0)); ImageDraw.Draw(row).text((4, 2), hd[:190], fill=(255, 210, 120) if held else (255, 120, 120), font=F)
        [row.paste(x_, (i_*TW, 18)) for i_, x_ in enumerate([c1, c2, c3])]; tiles.append(row)
    cache[w] = tiles; print('world', w, 'ref', j, cl, res, flush=True)
H = (TH+18)*len(a.worlds)+(26 if a.title else 0); tmp = a.out.with_suffix('.frames'); tmp.mkdir(exist_ok=True)
for k in range(len(cache[a.worlds[0]])):
    fr = Image.new('RGB', (3*TW, H), 'black'); y0 = 0
    if a.title: ImageDraw.Draw(fr).text((6, 5), a.title, fill='white', font=FB); y0 = 26
    for i_, w in enumerate(a.worlds): fr.paste(cache[w][k], (0, y0+i_*(TH+18)))
    fr.save(tmp/f'{k:05d}.png')
for rate, suf in ((25, ''), (12.5, '_half')):
    o_ = a.out if not suf else a.out.with_name(a.out.stem+suf+'.mp4')
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', str(rate), '-i', str(tmp/'%05d.png'), '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '23', '-r', '25', str(o_)], check=True)
    print('wrote', o_, flush=True)
shutil.rmtree(tmp)
