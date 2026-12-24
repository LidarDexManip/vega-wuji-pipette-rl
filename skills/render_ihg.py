"""(12-06) Video of the in-hand goal policy (skills/inhand_goal.py). Input = a recording from skills/eval_ihg.py --record (per-step qpos, wrist /
relation errors, goal relation + fingers, which worlds held / succeeded). One row per chosen world:
  [overview (physics) | side close-up, policy | side close-up, GOAL grip | along-axis close-up, policy | along-axis close-up, GOAL grip]
The close-up cameras are fixed in the WRIST frame (set from the first frame), so the hand stays put in them and the pipette's slide / turn in
the hand is what moves; the goal tiles are kinematic (wrist at its start pose, fingers = the goal fit, pipette = the goal relation).
Burned in: goal class + size, time, wrist error vs its start pose, relation error vs the goal, inside-tolerance flag, end result.
(12-11) --bg white (default; segmentation pass, the user asked for white backgrounds 12-10), --ref also takes a multi-goal reference
(skills/gait_family.py _ref.npz: arrays (G, T, ...), the world's goal picks its row), --tag = a label in front of each row's header.
   MUJOCO_GL=egl .venv-rl-head/bin/python -I skills/render_ihg.py REC.npz OUT.mp4 --worlds 3 60 110 150 [--per-class-ok 1] [--title T]"""
import argparse, json, os, subprocess, shutil
from pathlib import Path
os.environ.setdefault('MUJOCO_GL', 'egl')
import numpy as np, mujoco
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter1d

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ['ax_s', 'ax_l', 'ro_s', 'ro_l', 'flip']
p = argparse.ArgumentParser(); p.add_argument('rec', type=Path); p.add_argument('out', type=Path); p.add_argument('--worlds', type=int, nargs='*', default=[])
p.add_argument('--config', type=Path, default=ROOT/'tracker/configs/kin_p01L4ihg1_left_g3.json'); p.add_argument('--goals', default='skills/data/inhand_goals.npz')
p.add_argument('--tw', type=int, default=300); p.add_argument('--th', type=int, default=250); p.add_argument('--title', default=''); p.add_argument('--stride', type=int, default=2)
p.add_argument('--markers', action='store_true', help='paint 4 coloured stripes along the barrel (90 deg apart) with a tick every 10 mm: roll turns the stripes, an axial slide moves the ticks past the fingers')
p.add_argument('--az-offset', type=float, default=0., help='(12-07) overview camera azimuth offset (deg)')
p.add_argument('--ref', help='(12-07) a build_demo_ref.py _ref.npz: the GOAL tiles show the reference frame of the time (kinematic) instead')
p.add_argument('--bg', default='white', choices=['white', 'black']); p.add_argument('--tag', default='')
p.add_argument('--ov', default='hand', choices=['hand', 'scene'], help='(12-11) overview: only the hand + pipette (world-fixed camera) or the whole scene')
p.add_argument('--ov-dist', type=float, default=.27)
p.add_argument('--plot', action='store_true', help='last column = time plot of the pipette motion in the hand (along its axis, twist) and the largest finger-joint change (replaces the along-axis goal tile)')
p.add_argument('--gated', action='store_true', help='(12-18) progress-gated runs (record has ph): the REFERENCE tile shows the frame the gate held for this world at that moment, the along-axis policy tile is replaced by the reference in its own time, and the plot draws both (gated = orange, own time = light orange)')
p.add_argument('--ref-caption', default='REFERENCE the policy was given', help='(12-22) caption of the gated reference tile (goal-only student: it is the evaluator\'s clock, not a policy input)')
a = p.parse_args()
Z = dict(np.load(a.rec, allow_pickle=True)); C = json.loads(a.config.read_text()); task = (a.config.parent/C['task']).resolve()
Gz = np.load(ROOT/a.goals); gi = json.loads(str(Gz['info'])); fn = gi['finger_names']; pick = Z['pick']
BARREL = np.array([-.0077, 0.])   # pipette frame: barrel axis = BARREL + t z (hand_pose_grip.BARREL)
spec = mujoco.MjSpec.from_file(str(task/'scene.xml'))
for nm in ('side', 'axis'): spec.body('right_wrist').add_camera(name='cam_'+nm, pos=[0, 0, 0], quat=[1, 0, 0, 0])
if a.markers:   # outer radius of the pipette per (z, angle) about the barrel axis, from all its mesh vertices
    m0 = spec.compile(); ob0 = m0.body('right_object').id; V = []
    for g in range(m0.ngeom):
        if m0.geom_bodyid[g] != ob0 or m0.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH: continue
        mi = m0.geom_dataid[g]; v = m0.mesh_vert[m0.mesh_vertadr[mi]:m0.mesh_vertadr[mi]+m0.mesh_vertnum[mi]]; R_ = np.zeros(9); mujoco.mju_quat2Mat(R_, m0.geom_quat[g]); V.append(v@R_.reshape(3, 3).T+m0.geom_pos[g])
    V = np.concatenate(V); rel = V[:, :2]-BARREL; rr = np.linalg.norm(rel, axis=1); ph = np.arctan2(rel[:, 1], rel[:, 0])
    cols = [[1., .2, .8, 1.], [.1, .9, 1., 1.], [1., .9, .1, 1.], [1., .5, .1, 1.]]
    for k_, phi in enumerate(np.radians([0., 90., 180., 270.])):
        dphi = np.abs((ph-phi+np.pi) % (2*np.pi)-np.pi) < np.radians(25)
        for z in np.arange(-.115, .095, .005):
            s_ = dphi & (np.abs(V[:, 2]-z) < .003)
            if s_.sum() < 3: continue
            rad = rr[s_].max()+.0006; tick = abs(z/.01-round(z/.01)) < 1e-6
            spec.body('right_object').add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[.0006, .0032 if tick else .0011, .0006 if tick else .0026],
                                               pos=[BARREL[0]+rad*np.cos(phi), BARREL[1]+rad*np.sin(phi), z], quat=[np.cos(phi/2), 0, 0, np.sin(phi/2)],
                                               rgba=cols[k_], contype=0, conaffinity=0, group=0)
m = spec.compile(); d = mujoco.MjData(m); wb, ob = m.body('right_wrist').id, m.body('right_object').id
assert m.nq == Z['qpos'].shape[2], (m.nq, Z['qpos'].shape)
oq = int(m.jnt_qposadr[m.body('right_object').jntadr[0]]); fa = np.array([m.jnt_qposadr[m.actuator(n).trnid[0]] for n in fn])
keep = {ob}|{m.body(n).id for n in ('plunger_carrier', 'pipette_plunger') if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) >= 0}
for b in range(m.nbody):
    x = b
    while x not in (0, wb): x = m.body_parentid[x]
    if x == wb: keep.add(b)
rgba0 = m.geom_rgba.copy(); hide = np.array([m.geom_bodyid[i] not in keep for i in range(m.ngeom)])
dist_ids = [m.body(n).id for n in ('right_thumb_distal', 'right_index_finger_distal', 'right_middle_finger_distal', 'right_ring_finger_distal', 'right_pinky_distal')]
F = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 12); FB = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 13)
TW, TH = a.tw, a.th; r = mujoco.Renderer(m, TH, TW); opt = mujoco.MjvOption(); opt.geomgroup[:] = [1, 1, 1, 1, 0, 0]
WH = a.bg == 'white'; rs = mujoco.Renderer(m, TH, TW) if WH else None   # segmentation pass: background pixels -> white
if rs is not None: rs.enable_segmentation_rendering()
BGC = (255, 255, 255) if WH else (0, 0, 0)


def text(img, xy, s, fill='white', font=F):
    dr = ImageDraw.Draw(img); x, y = xy; bb = dr.textbbox((x, y), s, font=font); dr.rectangle([bb[0]-3, bb[1]-2, bb[2]+3, bb[3]+2], fill=(0, 0, 0)); dr.text((x, y), s, fill=fill, font=font)


def T(b):
    X = np.eye(4); X[:3, :3] = d.xmat[b].reshape(3, 3); X[:3, 3] = d.xpos[b]; return X


def fwd(q):
    d.qpos[:] = q; mujoco.mj_forward(m, d)


def look_cam(cid, target, cz, up, dist):   # camera in the wrist frame at target + dist * cz, looking back at target, image-up ~ up
    cz = cz/np.linalg.norm(cz); cy = up-cz*(up@cz); cy /= np.linalg.norm(cy); cx = np.cross(cy, cz); qt = np.zeros(4)
    mujoco.mju_mat2Quat(qt, np.stack([cx, cy, cz], 1).reshape(-1)); m.cam_pos[cid] = target+dist*cz; m.cam_quat[cid] = qt


def setup_cams(q0):   # from the first frame: fist point, pipette axis and palm side, all in the wrist frame
    fwd(q0); Wi = np.linalg.inv(T(wb)); L = Wi@T(ob); u = L[:3, 2]
    tips = np.array([(Wi@np.r_[d.xpos[b], 1.])[:3] for b in dist_ids]); fist = .5*tips.mean(0)   # between the wrist origin and the finger tips
    o = L[:3, 3]; c = o+u*((fist-o)@u)   # barrel point nearest the fist
    pv = fist-c; pv -= u*(pv@u); pv = pv/np.linalg.norm(pv) if np.linalg.norm(pv) > 1e-6 else np.cross(u, [1, 0, 0])
    side = np.cross(u, pv); side /= np.linalg.norm(side)
    look_cam(m.camera('cam_side').id, c, side, u, .24)
    look_cam(m.camera('cam_axis').id, c, np.cos(np.radians(35))*u+np.sin(np.radians(35))*side, pv, .26)


def tile(q, cam=None, look=None, az=0.):
    fwd(q)
    if cam is None:
        cm = mujoco.MjvCamera(); cm.lookat[:] = look; cm.distance = a.ov_dist if a.ov == 'hand' else .62; cm.azimuth = az; cm.elevation = -35.; cam_ = cm
        if a.ov == 'hand': m.geom_rgba[hide, 3] = 0.
    else:
        m.geom_rgba[hide, 3] = 0.; cam_ = cam
    r.update_scene(d, camera=cam_, scene_option=opt); px = r.render().copy()
    if rs is not None: rs.update_scene(d, camera=cam_, scene_option=opt); seg = rs.render(); px[seg[..., 0] < 0] = 255   # (alpha-0 geoms are left out of the scene, so the hidden ones are background too)
    im = Image.fromarray(px); m.geom_rgba[:] = rgba0; return im


RF = (dict(np.load(a.ref if Path(a.ref).is_absolute() else ROOT/a.ref, allow_pickle=True)) if a.ref else None)
RF_MULTI = RF is not None and RF['qf'].ndim == 3; RF_ALL = RF   # (12-11) multi-goal (gait_family): RF is set per world to its goal's row


def ref_q(q0, k):   # the reference frame k posed kinematically: wrist at its start pose, fingers = the reference posture, pipette = the reference relation
    k = min(k, len(RF['qf'])-1); q = q0.copy(); q[fa] = RF['qf'][k]; fwd(q0); L = np.eye(4); L[:3, :3] = RF['LR'][k]; L[:3, 3] = RF['Lp'][k]; G = T(wb)@L
    q[oq:oq+3] = G[:3, 3]; qt = np.zeros(4); mujoco.mju_mat2Quat(qt, G[:3, :3].reshape(-1)); q[oq+3:oq+7] = qt; return q


def goal_q(q0, w):
    q = q0.copy(); q[fa] = Z['goal_q'][w]; fwd(q0); G = T(wb)@Z['goalL'][w]; q[oq:oq+3] = G[:3, 3]; qt = np.zeros(4); mujoco.mju_mat2Quat(qt, G[:3, :3].reshape(-1)); q[oq+3:oq+7] = qt
    return q


def gidx(w, n):   # (12-18) the gate's reference index of world w for steps 0..n-1, rounded, inside the reference row
    return np.clip(np.rint(Z['ph'][:n, w, 0]).astype(int), 0, len(RF_ALL['Lp'][0] if RF_MULTI else RF_ALL['Lp'])-1)


def motion_plot(Q, w):   # static figure (TW x TH) + a callable mapping time -> cursor x pixel (with .spans = panel y ranges)
    def rel(q): fwd(q); return np.linalg.inv(T(wb))@T(ob)

    def twist(A, B): R_ = A[:3, :3].T@B[:3, :3]; return np.degrees(np.arctan2(R_[1, 0]-R_[0, 1], R_[0, 0]+R_[1, 1]))
    def zf(L): return -(L[:3, 2]@L[:3, 3])*1e3   # (12-07) the hand's position along the pipette axis (pipette frame, mm) = the slide measure of make_inhand_goals / the progress logs
    Ls = [rel(q) for q in Q]; L0 = Ls[0]; Lg = Z['goalL'][w]; t = np.arange(len(Q))*.02
    def unwrap(x): return np.degrees(np.unwrap(np.radians(x)))   # (12-18) cumulative twist: a 280 deg roll no longer folds back at +-180
    along = np.array([zf(L)-zf(L0) for L in Ls]); tw = unwrap([twist(L0, L) for L in Ls]); fq_ = Q[:, fa]; jmax = np.degrees(np.abs(fq_-fq_[0]).max(1))
    g_al, g_tw = float(zf(Lg)-zf(L0)), float(twist(L0, Lg)); g_j = float(np.degrees(np.abs(Z['goal_q'][w]-fq_[0]).max()))
    refs = None; tw_end = tw[-1]
    if RF is not None:   # the reference's own curves (orange), from its first frame
        La = [np.block([[RF['LR'][k], RF['Lp'][k][:, None]], [np.zeros((1, 3)), np.ones((1, 1))]]) for k in range(len(RF['Lp']))]; Lr = La[:len(Q)]
        tw_r = unwrap([twist(La[0], L) for L in La]); tw_end = tw_r[-1]
        refs = (np.array([zf(L)-zf(Lr[0]) for L in Lr]), tw_r[:len(Lr)], np.degrees(np.abs(RF['qf'][:len(Lr)]-RF['qf'][0]).max(1)))
        if a.gated:   # (12-18) the reference at the gate's index of each step (orange) + in its own time (light orange)
            full = (np.array([zf(L)-zf(La[0]) for L in La]), tw_r, np.degrees(np.abs(RF['qf']-RF['qf'][0]).max(1))); ig = gidx(w, len(Q))
            refs_own = refs; refs = tuple(x_[ig] for x_ in full)
    g_tw += 360.*round((tw_end-g_tw)/360.)   # the goal's twist taken on the turn the reference (else the policy) ends on
    ink, sub, line, goal, grid = ((40, 40, 40), (110, 110, 110), (30, 110, 220), (120, 120, 120), (205, 205, 205)) if WH else ((230, 230, 230), (150, 150, 150), (77, 163, 255), (170, 170, 170), (70, 70, 70))
    im = Image.new('RGB', (TW, TH), BGC); dr = ImageDraw.Draw(im); FS = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 10)
    xl, xr, top, bot = 40, TW-8, 6, TH-16; ph = (bot-top)/3; tmax = max(t[-1], .02); X = lambda tt: xl+(xr-xl)*tt/tmax; spans = []
    for i_, (y, gv, lab) in enumerate(zip((along, tw, jmax), (g_al, g_tw, g_j), ('slide in hand (mm)', 'twist in hand (deg)', 'finger max joint change (deg)'))):
        y0_, y1_ = top+i_*ph+14, top+(i_+1)*ph-6; spans.append((y0_, y1_)); lo, hi = min(y.min(), gv, 0., refs[i_].min() if refs is not None else 0., refs_own[i_].min() if a.gated else 0.), max(y.max(), gv, 0., refs[i_].max() if refs is not None else 0., refs_own[i_].max() if a.gated else 0.); pad = .1*(hi-lo+1e-6); lo, hi = lo-pad, hi+pad
        Y = lambda v: y1_-(y1_-y0_)*(v-lo)/(hi-lo)
        dr.text((xl, y0_-13), lab+' | goal %+.1f' % gv, fill=ink, font=FS); dr.rectangle([xl, y0_, xr, y1_], outline=grid)
        dr.line([(xl, Y(0.)), (xr, Y(0.))], fill=grid); [dr.line([(x_, Y(gv)), (min(x_+5, xr), Y(gv))], fill=goal) for x_ in range(xl, xr, 9)]   # dashed goal
        for v_ in (lo+pad, gv) if abs(gv-(lo+pad)) > .15*(hi-lo) else (gv,): dr.text((2, Y(v_)-6), '%.0f' % v_, fill=sub, font=FS)
        if a.gated: dr.line([(X(tt), Y(v)) for tt, v in zip(t, refs_own[i_])], fill=(255, 210, 170), width=1)
        if refs is not None: dr.line([(X(tt), Y(v)) for tt, v in zip(t, refs[i_])], fill=(255, 160, 60), width=2 if a.gated else 1)
        dr.line([(X(tt), Y(v)) for tt, v in zip(t, y)], fill=line, width=2)
    dr.text((xl, bot+2), '0 s', fill=sub, font=FS); dr.text((xr-30, bot+2), '%.0f s' % tmax, fill=sub, font=FS)
    series = (along, tw, jmax)

    class Cur:
        def __call__(self, tt): return X(tt)
    cur = Cur(); cur.spans = spans; cur.vals = series; return im, cur


worlds = list(a.worlds)
if not worlds:   # one succeeded world per class (else the one with the smallest end relation error), axial / roll first
    for c in range(int(Z['cls'].max())+1):
        s = np.flatnonzero(Z['cls'] == c)
        if not len(s): continue
        ok = s[Z['ok'][s]]; f_ = Z['first'][s]-1
        worlds.append(int(ok[0]) if len(ok) else int(s[np.argmin(Z['rel_mm'][np.clip(f_, 0, None), s])]))
Tm = max(int(Z['first'][w]) for w in worlds); cache = {}
for w in worlds:
    g = int(pick[w]); c = int(Z['cls'][w]); kind, val = int(Gz['kind'][g]), float(Gz['value'][g]); f = int(Z['first'][w]); held, ok = bool(Z['held'][w]), bool(Z['ok'][w])
    goal = ('axial %+.0f mm' % val) if kind == 0 else ('roll %+.0f deg' % val) if kind == 1 else 'flip 180 deg'
    if kind == 0 and 'd_part_mm' in Gz.files: goal += ' (fit %+.1f mm)' % float(Gz['d_part_mm'][g])
    elif kind == 1 and 'd_roll_deg' in Gz.files: goal += ' (fit %+.1f deg)' % float(Gz['d_roll_deg'][g])
    if RF_MULTI: RF = {k_: (v_[g] if k_ in ('qf', 'Lp', 'LR', 'cmd') else v_) for k_, v_ in RF_ALL.items()}; goal += ' | %s reference %.1f s' % ('video' if 'Wd' in RF_ALL else 'gait', int(RF_ALL['motion_frames'][g])/50.)   # (12-18) video families (video_family.py) carry Wd
    elif RF is not None: goal += ' | demo reference %s %.2f-%.2f s x%.0f slower' % tuple(json.loads(str(RF['meta']))[k_] for k_ in ('take', 't0', 't1', 'slow'))
    Q = Z['qpos'][:f, w].astype(np.float64); setup_cams(Q[0]); qg = goal_q(Q[0], w)
    looks = []
    for q in Q: fwd(q); looks.append(.5*d.xpos[wb]+.5*d.xpos[ob])
    looks = gaussian_filter1d(np.array(looks), 4, axis=0); fwd(Q[0]); W0 = T(wb); az = np.degrees(np.arctan2(W0[1, 2], W0[0, 2]))+180.+a.az_offset
    e0m, e0d = float(Z['rel_mm'][0, w]), float(Z['rel_deg'][0, w]); SC = {'pos_mm': 6., 'rot_deg': 10., 'frac': .35, 'min_mm': 2., 'min_deg': 3., **C.get('ihg', {}).get('success', {})}
    pt, rt = min(SC['pos_mm'], max(SC['min_mm'], SC['frac']*e0m)), min(SC['rot_deg'], max(SC['min_deg'], SC['frac']*e0d))
    if 'tol_mm' in Z: pt, rt = float(Z['tol_mm'][w]), float(Z['tol_deg'][w])   # (12-18) the eval's own per-world tolerance (eval_ihg --record), not recomputed
    res = ('SUCCESS' if ok else 'held, goal missed') if held else 'DROPPED at %.1f s' % (f*.02)
    hd = ('%s | ' % a.tag if a.tag else '')+'%s | %s | start %d | start error %.0f mm %.0f deg, tolerance %.1f mm %.1f deg | %s' % ((list(Z['cls_names']) if 'cls_names' in Z else CLASSES)[c], goal, int(Gz['j'][g]), e0m, e0d, pt, rt, res)
    gs, ga = tile(qg, 'cam_side'), tile(qg, 'cam_axis'); text(gs, (4, 4), 'GOAL grip (side)', fill=(120, 255, 160), font=FB); text(ga, (4, 4), 'GOAL grip (along the axis)', fill=(120, 255, 160), font=FB)
    if a.plot: ga, cur = motion_plot(Q, w)
    tiles = []
    for k in range(0, Tm, a.stride):
        kk = min(k, f-1); q = Q[kk]; em, ed, ew = float(Z['rel_mm'][kk, w]), float(Z['rel_deg'][kk, w]), float(Z['wrist'][kk, w]); inside = em < pt and ed < rt
        c1 = tile(q, look=looks[kk], az=az); c2 = tile(q, 'cam_side'); c4 = tile(q, 'cam_axis')
        if RF is not None:
            qr = ref_q(Q[0], kk); gs = tile(qr, 'cam_side'); text(gs, (4, 4), 'REFERENCE (%s, kinematic)' % (('retargeted video' if 'Wd' in RF_ALL else 'gait plan') if RF_MULTI else 'demo'), fill=(120, 255, 160), font=FB)
            if a.gated:   # (12-18) gs = the frame the gate held at this step; c4 = the reference in its own time
                kg = int(gidx(w, len(Q))[kk]); NF = int(RF_ALL['frames'][g]); c4 = tile(qr, 'cam_side'); text(c4, (4, 4), 'REFERENCE in its own time', fill=(120, 255, 160), font=FB); text(c4, (4, TH-22), 'frame %d / %d' % (min(kk, NF-1), NF-1), fill=(255, 220, 120))
                gs = tile(ref_q(Q[0], kg), 'cam_side'); text(gs, (4, 4), a.ref_caption, fill=(120, 255, 160), font=FB)
                text(gs, (4, TH-22), 'gated frame %d / %d%s' % (min(kg, NF-1), NF-1, '  (waiting)' if kk > 0 and Z['ph'][kk, w, 1] < .05 else ''), fill=(255, 220, 120))
            if not a.plot: ga = tile(qr, 'cam_axis'); text(ga, (4, 4), 'REFERENCE (along the axis)', fill=(120, 255, 160), font=FB)
        text(c1, (4, 4), ('POLICY, world view  t %4.2f s' if a.ov == 'hand' else 'POLICY (physics, VOC 0)  t %4.2f s') % (kk*.02), font=FB); text(c1, (4, 22), 'wrist off its start: %4.1f mm' % ew, fill=(120, 220, 255))
        text(c2, (4, 4), 'policy (side, wrist frame)', font=FB); text(c2, (4, TH-22), 'to goal: %4.1f mm %5.1f deg' % (em, ed), fill=(120, 255, 160) if inside else (255, 220, 120))
        if not a.gated: text(c4, (4, 4), 'policy (along the axis)', font=FB)
        if k >= f-1: text(c1, (4, TH-22), res if held else 'DROPPED (frozen)', fill='lime' if ok else ('orange' if held else 'red'), font=FB)
        row = Image.new('RGB', (5*TW, TH+18), BGC); ImageDraw.Draw(row).text((4, 2), hd[:230], fill=((0, 120, 40) if ok else (160, 80, 0)) if WH else ((160, 255, 160) if ok else (255, 210, 120)), font=FB if WH else F)
        c5 = ga
        if a.plot:
            c5 = ga.copy(); xc = cur(kk*.02); dr_ = ImageDraw.Draw(c5); [dr_.line([(xc, y0_), (xc, y1_)], fill=(0, 0, 0) if WH else (255, 255, 255), width=1) for y0_, y1_ in cur.spans]
            FS_ = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 10)
            [dr_.text((TW-50, y0_+2), '%+6.1f' % v_[kk], fill=(30, 110, 220) if WH else (77, 163, 255), font=FS_) for (y0_, _), v_ in zip(cur.spans, cur.vals)]
        [row.paste(x_, (i_*TW, 18)) for i_, x_ in enumerate([c1, c2, gs, c4, c5])]; tiles.append(row)
    cache[w] = tiles; print('world', w, hd, flush=True)
H = (TH+18)*len(worlds)+(26 if a.title else 0); tmp = a.out.with_suffix('.frames'); tmp.mkdir(exist_ok=True, parents=True)
for k in range(len(cache[worlds[0]])):
    fr = Image.new('RGB', (5*TW, H), BGC); y0 = 0
    if a.title: ImageDraw.Draw(fr).text((6, 5), a.title, fill=(0, 0, 0) if WH else 'white', font=FB); y0 = 26
    for i_, w in enumerate(worlds): fr.paste(cache[w][k], (0, y0+i_*(TH+18)))
    fr.save(tmp/f'{k:05d}.png')
rate = 50/a.stride
subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', str(rate), '-i', str(tmp/'%05d.png'), '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '23', '-r', '25', str(a.out)], check=True)
shutil.copy(tmp/f'{len(cache[worlds[0]])-1:05d}.png', a.out.with_suffix('.last.png')); shutil.copy(tmp/'00000.png', a.out.with_suffix('.first.png'))
shutil.rmtree(tmp); print('wrote', a.out, flush=True)
