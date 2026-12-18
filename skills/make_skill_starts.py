"""(12-03, step 3 of the spectral-skill plan) In-hand start states for the skill-conditioned low-level controller, from the glove demos.

For candidate demo frames inside HELD-type segments (skills/data/segments.json: lift, transport, reorient, regrasp, gait_step, hold, press) of
the 21 pipette takes (speed-1 series of skills/data/skill_series.npz, confident pipette pose):
  1. grip G = wrist in the pipette frame (demo), fingers q (demo, l_* -> the relabelled scene's r_*)
  2. the pipette is put in the air near the v15m hold place (its demo tilt kept, its heading psi searched about the vertical) and the
     right (= physical left) arm is solved by damped least squares IK for the wrist pose O . G (seed: the v15m arm)
  3. settle in CPU MuJoCo (the training scene): pipette pinned for --pin-s while the fingers (position targets = demo q) push out of the
     barrel (the demos interpenetrate), then free for --free-s with the arm / fingers holding their commands; kept if the pipette stays in
     the hand (drift < --drift-mm / --drift-deg, not on the table)
Output npz: qpos (M, nq) settled state, cmd (M, nu) its motor command, seq / frame (the demo series index -> the z sequence to play), meta.
   .venv-rl-head/bin/python -I skills/make_skill_starts.py tasks/task_p01L4vtec_left_take4 skills/data/skill_starts.npz

(12-04, user: "sure, do these suggestions" = roll about the pipette axis as a controlled start variable) --from-starts + --roll-offsets:
the demo's roll of the hand about the pipette axis is not trustworthy (pipette pose estimate), so every kept grip of an earlier run is
re-made at set rolls. Roll = azimuth of the wrist position about the pipette axis in the pipette frame, as an offset vs v15m (-162 deg). The
target roll = --roll-anchor (JsctRhf's roll after the lift, -67 deg vs v15m: the roll it can take over from) + each offset. The wrist pose and
the arm stay those of the original start (same yaw, same IK); the pipette is turned about its own axis in the hand, the plunger carrier
joints (pc_*) are put on the turned pipette, then the usual pin / free settle and drift filter.
   .venv-rl-head/bin/python -I skills/make_skill_starts.py tasks/task_p01L4vtec_left_take4 skills/data/skill_starts_roll.npz \
       --from-starts skills/data/skill_starts.npz --roll-offsets 0,60,-60,120,-120,180

(12-05, user: "set the hand pose at this basic holding position (you can slightly optimize the grip based on the part of the pipette it is
gripping) when you initialize the grip at the different part of the pipette" + "make sure after you optimize, all fingertip link and palm link
has a contact with the pipette body" + "not just ... the top of the pipette, but other parts (lower part, different yaw orientation,
flipped), but make sure the pipette is going through the hollow part between palm the all fingers") --hand-pose CSV (skills/hand_pose_grip.py):
fingers = the user's basic holding pose, slightly optimised per grip. Grip = (part, roll, flip): part from --hp-parts (pipette z at the
fist centre, mm: top of the handle .. shaft), flip = pipette reversed in the hand, roll = anchor + offset + U(-1, 1) --roll-jitter (yaw
about the pipette's long axis); part / flip are assigned round-robin so every (offset, part, flip) gets the same number of grips
(--hp-reps candidates per grip and offset). Least-squares fit of the pipette pose in the hand (2 shifts, 2 tilts) + the 20 finger joints
near the basic pose: palm + the 5 distal links touch the pipette body, no other link > 1 mm inside, contacts spread around the axis (the
pipette runs through the hollow between the palm and the fingers). Command = fit + --hp-squeeze along each finger's flexion. Wrist pose and
arm = the demo grip's (same yaw, same IK). Kept only if, after the pin / free settle, the palm and all 5 distal links are in MuJoCo contact
with the pipette body and the contacts still cage the axis (largest free angle <= --hp-max-gap).
   .venv-rl-head/bin/python -I skills/make_skill_starts.py tasks/task_p01L4vtec_left_take4 skills/data/skill_starts_hp.npz \
       --from-starts skills/data/skill_starts.npz --roll-offsets 0,60,-60,120,-120,180 --roll-jitter 30 \
       --hand-pose skills/data/wuji_left_hand_pose_20261204_164600.csv"""
import argparse, json, os, sys
from pathlib import Path
from multiprocessing import Pool
import numpy as np, mujoco
sys.path.insert(0, str(Path(__file__).resolve().parent))
from hand_pose_grip import HandFit, load_pose

ROOT = Path(__file__).resolve().parents[1]
HELD = {'lift', 'transport', 'reorient', 'regrasp', 'gait_step', 'hold', 'press'}
V15 = ROOT/'tracker/grips/p01_left4v_final_v15m.npz'
G_M = None   # per-process model / data


def rotz(a):
    c, s = np.cos(a), np.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])


def log_rot(R):
    c = np.clip((np.trace(R)-1)/2, -1, 1); th = np.arccos(c)
    if th < 1e-6: return np.zeros(3)
    return th/(2*np.sin(th))*np.array([R[2, 1]-R[1, 2], R[0, 2]-R[2, 0], R[1, 0]-R[0, 1]])


def quat_xyz(R):   # plunger carrier joints: pc_rx / ry / rz = intrinsic XYZ Euler angles of the pipette rotation (perception/ego_holders.py)
    from scipy.spatial.transform import Rotation as Rot
    return Rot.from_matrix(R).as_euler('XYZ')


def _init(task, hp=None):
    global G_M, V15
    if (Path(task)/'home_grip.npz').exists(): V15 = Path(task)/'home_grip.npz'   # (12-12) a task with another object (skills/make_tube_task.py) brings its own seed state: v15m is the pipette scene's (other nq)
    _id = lambda t, n: mujoco.mj_name2id(m, t, n)   # -1 when the scene has no such element (the tube scene has no plunger)
    m = mujoco.MjModel.from_xml_path(str(Path(task)/'scene.xml')); d = mujoco.MjData(m); r = np.load(Path(task)/'reference.npz'); g = np.load(V15)
    acts = [m.actuator(i).name for i in range(m.nu)]; qa = np.array([m.jnt_qposadr[m.actuator_trnid[i, 0]] for i in range(m.nu)]); va = np.array([m.jnt_dofadr[m.actuator_trnid[i, 0]] for i in range(m.nu)])
    arm = [acts.index(f'R_arm_j{j}') for j in range(1, 8)]; fin = [i for i, n in enumerate(acts) if n.startswith('r_')]
    lo = m.jnt_range[m.actuator_trnid[arm, 0], 0]+.1; hi = m.jnt_range[m.actuator_trnid[arm, 0], 1]-.1
    oj = m.body('right_object').jntadr[0]; G_M = dict(m=m, d=d, acts=acts, qa=qa, va=va, arm=arm, fin=fin, lo=lo, hi=hi, wb=m.body('right_wrist').id, ob=m.body('right_object').id,
                                                    oq=int(m.jnt_qposadr[oj]), ov=int(m.jnt_dofadr[oj]), pc=int(m.jnt_qposadr[_id(mujoco.mjtObj.mjOBJ_JOINT, 'pc_x')]) if _id(mujoco.mjtObj.mjOBJ_JOINT, 'pc_x') >= 0 else None, q0=np.array(g['qpos'], float), ctrl0=np.array(r['ctrl_sim'][0], float),
                                                    hand={k for k in range(m.ngeom) if (m.geom(k).name or '').startswith('collision_hand_right')},
                                                    pip={_id(mujoco.mjtObj.mjOBJ_BODY, n) for n in ('right_object', 'plunger_carrier', 'pipette_plunger')}-{-1},
                                                    z_tab=float(np.asarray(r['pipette_rest'])[2, 3]))
    G_M['hf'] = None
    if hp is not None:   # (12-05) basic holding pose: HandFit + the base fit (pipette in the wrist frame)
        hf = HandFit(m, mujoco.MjData(m), G_M['qa'][fin], [acts[i] for i in fin], hp['base'], squeeze=hp['squeeze'], max_gap=hp['max_gap']); hf.use_arm(G_M['q0'])   # own data
        G_M['hf'] = hf; G_M['hp'] = hp


def ik(T, seed, iters=150):
    M = G_M; m, d = M['m'], M['d']; q = seed.copy(); jp = np.zeros((3, m.nv)); jr = np.zeros((3, m.nv)); dofs = M['va'][M['arm']]; qadr = M['qa'][M['arm']]
    for _ in range(iters):
        d.qpos[:] = q; mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
        p = d.xpos[M['wb']]; R = d.xmat[M['wb']].reshape(3, 3); ep = T[:3, 3]-p; er = log_rot(T[:3, :3]@R.T)
        if np.linalg.norm(ep) < 1e-3 and np.linalg.norm(er) < np.radians(.5): break
        mujoco.mj_jacBody(m, d, jp, jr, M['wb']); J = np.r_[jp[:, dofs], jr[:, dofs]]; e = np.r_[ep, .3*er]; J[3:] *= .3
        dq = J.T@np.linalg.solve(J@J.T+1e-4*np.eye(6), e); q[qadr] = np.clip(q[qadr]+np.clip(dq, -.2, .2), M['lo'], M['hi'])
    d.qpos[:] = q; mujoco.mj_kinematics(m, d); R = d.xmat[M['wb']].reshape(3, 3)
    return q, float(np.linalg.norm(T[:3, 3]-d.xpos[M['wb']])*1e3), float(np.degrees(np.linalg.norm(log_rot(T[:3, :3]@R.T))))


def contacts():
    M = G_M; m, d = M['m'], M['d']; links = set(); pen = 0.
    for i in range(d.ncon):
        c = d.contact[i]; g1, g2 = int(c.geom1), int(c.geom2)
        if (g1 in M['hand'] and m.geom_bodyid[g2] in M['pip']) or (g2 in M['hand'] and m.geom_bodyid[g1] in M['pip']):
            links.add(m.body(m.geom_bodyid[g1 if g1 in M['hand'] else g2]).name); pen = min(pen, float(c.dist))
    return sorted(links), pen*1e3


def job(args):
    """one candidate: (key, G 4x4, demo pipette rotation 3x3, fingers q (20), place xyz, pin_s, free_s, yaw grid deg[, target roll deg = wrist
    azimuth about the pipette axis in the pipette frame])"""
    key, G, Ro, qf, place, pin_s, free_s, yaws = args[:8]; roll = args[8] if len(args) > 8 else None; hpa = args[9] if len(args) > 9 else None
    M = G_M; m, d = M['m'], M['d']; q0 = M['q0']
    best = None
    for yd in yaws:
        O = np.eye(4); O[:3, :3] = rotz(np.radians(yd))@Ro; O[:3, 3] = place; Wt = O@G
        q, ep, er = ik(Wt, q0)
        sc = ep+2*er
        if best is None or sc < best[0]: best = (sc, yd, q, ep, er, O)
    sc, yd, q, ep, er, O = best
    if ep > 6 or er > 4: return dict(key=key, ok=False, why='ik %.1f mm %.1f deg' % (ep, er))
    hpi = None
    if M['hf'] is not None:   # (12-05) basic holding pose: the pipette at the grip's part / flip / roll, fitted into the basic-pose hand
        hf = M['hf']; zp, flip = hpa['part'], hpa['flip']; hf.use_arm(q)
        L0 = hf.place(M['hp']['Lb'], zp, roll if roll is not None else HandFit.roll(np.linalg.inv(G)), flip)
        fo = hf.fit(L0); qf = fo['qf']; dirs = hf.press_dirs(qf, fo['L']); cmd_f = hf.command(qf, fo['L'], dirs); n_palm = hf.palm_dir(fo['L'])
        d.qpos[:] = q; mujoco.mj_kinematics(m, d); Wq = np.eye(4); Wq[:3, :3] = d.xmat[M['wb']].reshape(3, 3); Wq[:3, 3] = d.xpos[M['wb']]; O = Wq@fo['L']
        hpi = dict(part=zp, flip=flip, part_fit=hf.part(fo['L'])[0], x=fo['x'], fit_ok=fo['ok'], touch=fo['touch'], deep_mm=fo['deep']*1e3, gap=fo['gap'],
                   D_must=fo['D'][hf.must]*1e3, cmd_f=cmd_f, q_fit=qf, dirs=dirs, n_palm=n_palm)
    elif roll is not None:   # turn the pipette about its own axis: wrist in the pipette frame G -> Rz(a) G, the wrist pose itself unchanged
        a_ = np.radians(roll)-np.arctan2(G[1, 3], G[0, 3]); O = O.copy(); O[:3, :3] = O[:3, :3]@rotz(-a_)
    q = q.copy(); q[M['qa'][M['fin']]] = qf
    q[M['oq']:M['oq']+3] = O[:3, 3]; quat = np.zeros(4); mujoco.mju_mat2Quat(quat, O[:3, :3].reshape(-1)); q[M['oq']+3:M['oq']+7] = quat
    if roll is not None or hpi is not None: q[M['pc']:M['pc']+3] = O[:3, 3]; q[M['pc']+3:M['pc']+6] = quat_xyz(O[:3, :3])
    ctrl = M['ctrl0'].copy(); ctrl[M['arm']] = q[M['qa'][M['arm']]]; ctrl[M['fin']] = qf if hpi is None else hpi['cmd_f']
    mujoco.mj_resetData(m, d); d.qpos[:] = q; d.qvel[:] = 0; d.ctrl[:] = ctrl; mujoco.mj_forward(m, d); l0, pen0 = contacts()
    n_pin = int(round(pin_s/m.opt.timestep)); n_free = int(round(free_s/m.opt.timestep)); p0 = q[M['oq']:M['oq']+7].copy()
    grasp = None
    if hpi is not None:   # (12-05) close until contact, like a tactile grasp: a distal link without contact presses on along its direction
        hf = M['hf']; must_g = [hf.hand[i] for i in hf.must]; Wd = np.eye(4); Wd[:3, :3] = d.xmat[M['wb']].reshape(3, 3)
        jp = np.zeros((3, m.nv)); jr = np.zeros((3, m.nv)); mujoco.mj_jacBody(m, d, jp, jr, M['wb']); Ja = np.r_[jp, jr][:, M['va'][M['arm']]]
        dn = Wd[:3, :3]@hpi['n_palm']*1e-3; dqa = Ja.T@np.linalg.solve(Ja@Ja.T+1e-6*np.eye(6), np.r_[dn, 0, 0, 0])   # arm step = wrist 1 mm towards the pipette
        grasp = dict(g=must_g, add=np.zeros(5), push=0., dqa=dqa)
    def touching():
        got = np.zeros(6, bool); hf = M['hf']
        for i in range(d.ncon):
            c = d.contact[i]; g1, g2 = int(c.geom1), int(c.geom2)
            for k, gk in enumerate(grasp['g']):
                if (g1 == gk and m.geom_bodyid[g2] in hf.pip_bodies) or (g2 == gk and m.geom_bodyid[g1] in hf.pip_bodies): got[k] = True
        return got
    def close_step(t):   # every 10 ms: a distal link without contact presses on by 0.015 rad along its direction at the current state
        if grasp is None or t % 4: return
        got = touching(); hf = M['hf']
        for f in range(5):
            if not got[1+f] and grasp['add'][f] < hp_close: grasp['add'][f] += .015; d.ctrl[M['fin']] = np.clip(d.ctrl[M['fin']]+.015*hf.press_dir_at(d.qpos, f), hf.lo, hf.hi)
        if not got[0] and grasp['push'] < 5.: grasp['push'] += 1.; d.ctrl[M['arm']] += grasp['dqa']
    hp_close = M['hp'].get('close', .35) if M['hf'] is not None else 0.
    for t_ in range(n_pin):
        mujoco.mj_step(m, d); d.qpos[M['oq']:M['oq']+7] = p0; d.qvel[M['ov']:M['ov']+6] = 0.; close_step(t_)
    mujoco.mj_forward(m, d); W0 = np.eye(4); W0[:3, :3] = d.xmat[M['wb']].reshape(3, 3); W0[:3, 3] = d.xpos[M['wb']]
    O0 = np.eye(4); O0[:3, :3] = d.xmat[M['ob']].reshape(3, 3); O0[:3, 3] = d.xpos[M['ob']]; L0 = np.linalg.inv(W0)@O0; q_pin = d.qpos.copy()
    for t_ in range(n_free): mujoco.mj_step(m, d); close_step(t_)
    ctrl = d.ctrl.copy()
    if not np.isfinite(d.qpos).all(): return dict(key=key, ok=False, why='nonfinite')
    W1 = np.eye(4); W1[:3, :3] = d.xmat[M['wb']].reshape(3, 3); W1[:3, 3] = d.xpos[M['wb']]; O1 = np.eye(4); O1[:3, :3] = d.xmat[M['ob']].reshape(3, 3); O1[:3, 3] = d.xpos[M['ob']]
    L1 = np.linalg.inv(W1)@O1; dp = float(np.linalg.norm(L1[:3, 3]-L0[:3, 3])*1e3); dr = float(np.degrees(np.linalg.norm(log_rot(L1[:3, :3]@L0[:3, :3].T))))
    links, pen = contacts()
    G1 = np.linalg.inv(O1)@W1; roll1 = float(np.degrees(np.arctan2(G1[1, 3], G1[0, 3])))
    if hpi is not None:   # after the settle: palm + the 5 distal links in MuJoCo contact with the pipette body, contacts still caging the axis
        hf = M['hf']; must_g = [hf.hand[i] for i in hf.must]; got = np.zeros(len(must_g), bool)
        for i in range(d.ncon):
            c = d.contact[i]; g1, g2 = int(c.geom1), int(c.geom2)
            for k, gk in enumerate(must_g):
                if (g1 == gk and m.geom_bodyid[g2] in hf.pip_bodies) or (g2 == gk and m.geom_bodyid[g1] in hf.pip_bodies): got[k] = True
        hf.d.qpos[:] = d.qpos; mujoco.mj_kinematics(m, hf.d); D1, P1 = hf.dists(points=True); hpi.update(must_contact=got, gap_settled=hf.cage_gap(L1, D1, P1), D_must_settled=D1[hf.must]*1e3, extra_close=grasp['add'].copy(), palm_push_mm=grasp['push'],
                                                   ok=bool(got.all() and hf.cage_gap(L1, D1, P1) <= hf.max_gap+5))
    return dict(key=key, ok=True, yaw=yd, ik_mm=round(ep, 2), ik_deg=round(er, 2), drift_mm=round(dp, 1), drift_deg=round(dr, 1), z=float(O1[2, 3]), roll=roll1, roll_target=roll,
                links=links, pen_mm=round(pen, 1), pen0_mm=round(pen0, 1), links0=len(l0), qpos=d.qpos.copy(), qpos_pin=q_pin, cmd=ctrl, hp=hpi)


def main():
    p = argparse.ArgumentParser(); p.add_argument('task', type=Path); p.add_argument('out', type=Path)
    p.add_argument('--series', type=Path, default=ROOT/'skills/data/skill_series.npz'); p.add_argument('--segments', type=Path, default=ROOT/'skills/data/segments.json')
    p.add_argument('--every', type=int, default=10, help='50 Hz series frames between candidates'); p.add_argument('--place', type=float, nargs=3, default=None, help='pipette origin (world); default the v15m one')
    p.add_argument('--pin-s', type=float, default=.3); p.add_argument('--free-s', type=float, default=.7); p.add_argument('--drift-mm', type=float, default=15.); p.add_argument('--drift-deg', type=float, default=15.)
    p.add_argument('--yaws', default='-180,-150,-120,-90,-60,-30,0,30,60,90,120,150'); p.add_argument('--procs', type=int, default=max(1, os.cpu_count()-2)); p.add_argument('--limit', type=int)
    p.add_argument('--from-starts', type=Path, help='(12-04) re-make the grips (seq, frame) of this starts file at its yaw instead of scanning the demos')
    p.add_argument('--roll-offsets', default='', help='(12-04) deg, comma list: one candidate per grip and offset; roll = --roll-anchor + offset (vs v15m)')
    p.add_argument('--roll-anchor', type=float, default=-67., help='deg vs v15m: JsctRhf roll after the lift (4.8 s, 64 rollouts p50 -67, p10/90 -74/-60)')
    p.add_argument('--hand-pose', type=Path, help='(12-05) CSV of the basic holding pose (model_joint, angle_rad); fingers = this pose fitted per part')
    p.add_argument('--hp-parts', default='70,45,20,-5,-30,-60,-85', help='mm: parts held (pipette z at the fist centre; handle top 70 .. shaft -85)')
    p.add_argument('--hp-flip', default='0,1', help='flip values used (1 = pipette reversed in the hand)'); p.add_argument('--hp-reps', type=int, default=1)
    p.add_argument('--hp-squeeze', type=float, default=.15, help='rad: command beyond the fitted fingers along their flexion'); p.add_argument('--hp-max-gap', type=float, default=150.)
    p.add_argument('--roll-jitter', type=float, default=0., help='deg: U(-x, x) added to each roll target (offset class kept)'); p.add_argument('--seed', type=int, default=0)
    A = p.parse_args()
    S = np.load(A.series); info = json.loads(str(S['info'])); seg = json.loads(A.segments.read_text())['segments']; sp = [float(x) for x in info['speeds'].split(',')]
    g = np.load(V15); place = np.array(A.place if A.place else np.asarray(g['O'])[:3, 3], float)
    names = info['finger_names']; m = mujoco.MjModel.from_xml_path(str(A.task/'scene.xml')); acts = [m.actuator(i).name for i in range(m.nu)]
    assert [n.replace('l_', 'r_', 1) for n in names] == [n for n in acts if n.startswith('r_')], 'finger order differs between the demos and the scene'
    cands = []; offs = [float(x) for x in A.roll_offsets.split(',')] if A.roll_offsets else [None]
    Gv = np.linalg.inv(np.asarray(g['rel'])); phiv = float(np.degrees(np.arctan2(Gv[1, 3], Gv[0, 3])))
    wrap = lambda x: (x+180.) % 360.-180.
    rng = np.random.default_rng(A.seed); parts = [float(x)*1e-3 for x in A.hp_parts.split(',')]; flips = [int(x) for x in A.hp_flip.split(',')]
    if A.from_starts:
        F = np.load(A.from_starts)
        for b in range(len(F['seq'])):
            j, i, lab = int(F['seq'][b]), int(F['frame'][b]), str(F['label'][b]); f = int(S['starts'][j])+i
            O = np.eye(4); O[:3, :3] = S['oR'][f]; O[:3, 3] = S['op'][f]; W = np.eye(4); W[:3, :3] = S['wR'][f]; W[:3, 3] = S['wp'][f]; G = np.linalg.inv(O)@W
            for oi, o in enumerate(offs):
                for rep_ in range(A.hp_reps if A.hand_pose else 1):
                    rt = None if o is None else wrap(phiv+A.roll_anchor+o+(rng.uniform(-1, 1)*A.roll_jitter if A.roll_jitter else 0.))
                    c_ = ((j, i, lab, b, o), G, S['oR'][f].astype(float), S['q'][f].astype(float), place, A.pin_s, A.free_s, [float(F['yaw'][b])], rt)
                    if A.hand_pose:   # round-robin over parts, then flips: every (offset, part, flip) the same number of grips
                        u = b*A.hp_reps+rep_; c_ = c_+(dict(part=parts[(u+oi) % len(parts)], flip=bool(flips[(u//len(parts)+oi) % len(flips)])),)
                    elif o is None: c_ = c_[:8]
                    cands.append(c_)
    for j in (range(len(S['lens'])) if not A.from_starts else []):
        if S['kind'][j] not in ('pickup', 'rotate', 'vertical') or S['speed'][j] != 1.: continue
        piece = info['pieces'][j//len(sp)]; assert piece['take'] == S['take'][j]; t0 = piece['span_s'][0]; s0, n = int(S['starts'][j]), int(S['lens'][j])
        segs = [r for r in seg if r['take'] == S['take'][j] and r['label'] in HELD]
        for i in range(0, n-40, A.every):
            t = t0+i*info['dt']; lab = next((r['label'] for r in segs if r['t0'] <= t < r['t1']), None); f = s0+i
            if lab is None or not S['om'][f]: continue
            O = np.eye(4); O[:3, :3] = S['oR'][f]; O[:3, 3] = S['op'][f]; W = np.eye(4); W[:3, :3] = S['wR'][f]; W[:3, 3] = S['wp'][f]; G = np.linalg.inv(O)@W
            if np.linalg.norm(G[:3, 3]) > .16: continue
            cands.append(((j, i, lab, -1, None), G, S['oR'][f].astype(float), S['q'][f].astype(float), place, A.pin_s, A.free_s, [float(x) for x in A.yaws.split(',')]))
    if A.limit: cands = cands[:A.limit]
    print('candidates', len(cands), 'procs', A.procs, flush=True)
    hp = None
    if A.hand_pose:   # base fit once: the pipette pose in the wrist frame the basic pose holds best (from v15m's relation)
        _init(str(A.task)); M = G_M; fn = [M['acts'][i] for i in M['fin']]; base = load_pose(A.hand_pose, fn)
        hf = HandFit(M['m'], M['d'], M['qa'][M['fin']], fn, base, squeeze=A.hp_squeeze, max_gap=A.hp_max_gap); hf.use_arm(M['q0'])
        M['d'].qpos[:] = M['q0']; mujoco.mj_kinematics(M['m'], M['d']); L15 = np.linalg.inv(hf.T(M['wb']))@hf.T(M['ob']); fo = hf.fit(L15)
        print('hand pose %s: base fit (from v15m) shift %s mm tilt %s deg | part at the fist %.0f mm | palm + distal links %s mm | deepest %.1f mm | free angle %.0f deg | finger offsets rms %.0f deg' % (
              A.hand_pose.name, (fo['x'][:2]*1e3).round(1), np.degrees(fo['x'][2:4]).round(1), hf.part(fo['L'])[0]*1e3, (fo['D'][hf.must]*1e3).round(1), fo['deep']*1e3, fo['gap'],
              np.degrees(np.sqrt(np.mean(fo['x'][4:]**2)))), flush=True)
        hp = dict(base=base, Lb=fo['L'], squeeze=A.hp_squeeze, max_gap=A.hp_max_gap)
    with Pool(A.procs, initializer=_init, initargs=(str(A.task), hp)) as pool: res = pool.map(job, cands, chunksize=4)
    hp_bad = lambda r: r.get('hp') is not None and not r['hp']['ok']
    ok = [r for r in res if r['ok'] and r['drift_mm'] < A.drift_mm and r['drift_deg'] < A.drift_deg and r['z'] > .75 and not hp_bad(r)]
    from collections import Counter
    why = Counter(r['why'].split(' ')[0] if not r['ok'] else ('drift' if (r['drift_mm'] >= A.drift_mm or r['drift_deg'] >= A.drift_deg) else 'low' if r['z'] <= .75 else
                                                             'contact/cage' if hp_bad(r) else 'kept') for r in res)
    print('result', dict(why), flush=True)
    labs = Counter(r['key'][2] for r in ok); print('kept per label', dict(labs), '| per take', dict(Counter(str(S['take'][r['key'][0]]) for r in ok)))
    if ok:
        print('kept: drift mm p50/90 %.1f/%.1f | pen after settle p50 %.1f mm (before %.1f) | hand links p50 %d' % (np.median([r['drift_mm'] for r in ok]), np.percentile([r['drift_mm'] for r in ok], 90),
              np.median([r['pen_mm'] for r in ok]), np.median([r['pen0_mm'] for r in ok]), np.median([len(r['links']) for r in ok])))
    if ok and ok[0]['roll_target'] is not None:
        e = np.array([wrap(r['roll']-r['roll_target']) for r in ok]); print('roll after settle - target deg p50 |e| %.1f p90 %.1f max %.1f' % (np.median(np.abs(e)), np.percentile(np.abs(e), 90), np.abs(e).max()))
        print('kept per roll offset', dict(sorted(Counter(r['key'][4] for r in ok).items())), 'of', len(ok)//max(1, len(offs))*0+len(cands)//len(offs), 'grips each')
    if hp is not None:
        R_ = [r for r in res if r['ok'] and r.get('hp') is not None]; MN = ['palm', 'thumb', 'index', 'middle', 'ring', 'pinky']
        print('hand pose fit: touch (palm + 5 distal) %d / %d | deepest p90 %.1f mm | free angle p50/90 %.0f/%.0f deg' % (sum(r['hp']['touch'] for r in R_), len(R_),
              np.percentile([r['hp']['deep_mm'] for r in R_], 90), np.median([r['hp']['gap'] for r in R_]), np.percentile([r['hp']['gap'] for r in R_], 90)))
        mc = np.array([r['hp']['must_contact'] for r in R_]); print('after the settle, in contact with the pipette body:', ' '.join('%s %.0f%%' % (n, 100*v) for n, v in zip(MN, mc.mean(0))),
                                                                     '| all six %.0f%% | free angle p50/90 %.0f/%.0f deg' % (100*mc.all(1).mean(), np.median([r['hp']['gap_settled'] for r in R_]), np.percentile([r['hp']['gap_settled'] for r in R_], 90)))
        EC = np.degrees(np.array([r['hp']['extra_close'] for r in R_])); PP = np.array([r['hp']['palm_push_mm'] for r in R_])
        print('close-until-contact during the settle: extra press (deg) p50/p90 per finger', ' '.join('%s %.0f/%.0f' % (n, np.median(EC[:, i]), np.percentile(EC[:, i], 90)) for i, n in enumerate(MN[1:])),
              '| wrist pushed towards the pipette p50/p90 %.0f/%.0f mm' % (np.median(PP), np.percentile(PP, 90)))
        for flip in (False, True):
            for zp in parts:
                k_ = [r for r in R_ if r['hp']['flip'] == flip and abs(r['hp']['part']-zp) < 1e-6]; kk = [r for r in k_ if r in ok]
                if not k_: continue
                X = np.array([r['hp']['x'] for r in k_]); off = np.degrees(np.abs(X[:, 4:]))
                print('  %s part %+4.0f mm: kept %3d / %3d | shift p50 %.1f mm tilt p50 %.0f deg | finger offsets from the basic pose rms p50 %.0f deg, max p50 %.0f deg' % (
                      'flipped' if flip else 'normal ', zp*1e3, len(kk), len(k_), np.median(np.hypot(X[:, 0], X[:, 1]))*1e3, np.degrees(np.median(np.hypot(X[:, 2], X[:, 3]))),
                      np.median(np.sqrt(np.mean(off**2, 1))), np.median(off.max(1))))
    A.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(A.out, qpos=np.array([r['qpos'] for r in ok]), qpos_pin=np.array([r['qpos_pin'] for r in ok]), cmd=np.array([r['cmd'] for r in ok]),
                        seq=np.array([r['key'][0] for r in ok]), frame=np.array([r['key'][1] for r in ok]), label=np.array([r['key'][2] for r in ok]),
                        take=np.array([str(S['take'][r['key'][0]]) for r in ok]), yaw=np.array([r['yaw'] for r in ok]), drift_mm=np.array([r['drift_mm'] for r in ok]),
                        links=np.array([len(r['links']) for r in ok]), place=place, task=str(A.task), src_start=np.array([r['key'][3] for r in ok]),
                        roll_off=np.array([np.nan if r['key'][4] is None else r['key'][4] for r in ok]), roll=np.array([wrap(r['roll']-phiv) for r in ok]),
                        roll_anchor=A.roll_anchor, info=json.dumps({k: (str(v) if isinstance(v, Path) else v) for k, v in vars(A).items()}),
                        **({} if hp is None else dict(hand_pose=hp['base'], hp_L_base=hp['Lb'], part=np.array([r['hp']['part'] for r in ok]), flip=np.array([r['hp']['flip'] for r in ok]),
                                                      part_fit=np.array([r['hp']['part_fit'] for r in ok]), hp_x=np.array([r['hp']['x'] for r in ok]), q_fit=np.array([r['hp']['q_fit'] for r in ok]),
                                                      gap=np.array([r['hp']['gap_settled'] for r in ok]), D_must=np.array([r['hp']['D_must_settled'] for r in ok]),
                                                      roll_target=np.array([wrap(r['roll_target']-phiv) for r in ok]))))
    print('wrote', A.out, len(ok), 'states')


if __name__ == '__main__':
    main()
