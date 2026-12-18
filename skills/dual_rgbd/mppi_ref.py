#!/usr/bin/env python
"""(12-12, user: "Could you run a MPPI for the tube retargeted motion to get physically feasible motion?")
Physically feasible version of a kinematic in-hand reference (build_video_ref.py format) by sampling MPC (MPPI) in MuJoCo.

The kinematic reference gives, per 20 ms: the commands (arm + 20 fingers) and the object's pose in the wrist frame (the "relation").
Played open loop in physics the object does not follow (fingers slide, the grip opens). Here every 20 ms the finger commands get a
residual that is re-planned by MPPI: K sampled residual plans over a horizon of H s (noise at a few knots, linear in between, plus a
per-finger curl direction) are rolled out in parallel (mujoco.rollout, CPU, deterministic), scored by how well the object keeps the
reference relation (centre position, axis direction, weak: roll about the axis), and averaged with exp(-cost) weights. The first
step of the plan is executed in the plain task scene, the plan is shifted, and so on.

The result is ONE open-loop command sequence that is physically consistent in the nominal scene: replaying <out>_ref.npz's cmd from
<out>_start.npz reproduces the stored motion exactly (--verify). It is not robust to other physics parameters by construction.

Assist curriculum (--assist k): without help the object leaves the reference early (a pinch pivots differently, the fast slide ends 10 mm off)
and the rest of the plan is then made around the wrong place. So the first passes hold the object near the reference with soft springs, the
fingers learn their residuals with the contacts in the right places, and the springs are weakened pass by pass to zero.

  mppi_ref.py TASK PREFIX OUT [--K 512 --H .6 --knots 4 --iters 1 --sig-f .06] [--open-loop] [--steps a:b] [--init PREV] [--assist 100]
  mppi_ref.py TASK OUT --verify
Outputs: OUT_ref.npz / OUT_start.npz / OUT_goal.npz (same format as the input; cmd = executed, Lp LR qf Wd qarm contact = achieved),
OUT_rec.npz (qpos per step, for skills/render_video_ref.py --replay), OUT_log.json (per-step errors)."""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, mujoco
from mujoco import rollout

ROOT = Path(__file__).resolve().parents[2]
p = argparse.ArgumentParser(); p.add_argument('task', type=Path); p.add_argument('prefix'); p.add_argument('out', nargs='?')
p.add_argument('--K', type=int, default=512, help='sampled plans per update'); p.add_argument('--H', type=float, default=.6, help='horizon (s)'); p.add_argument('--knots', type=int, default=4)
p.add_argument('--iters', type=int, default=1, help='MPPI updates per control step'); p.add_argument('--iters0', type=int, default=4, help='updates at the first step')
p.add_argument('--sig-f', type=float, default=.06, help='finger command noise at the knots (rad)'); p.add_argument('--sig-a', type=float, default=0., help='arm command noise (rad); 0 = the arm plays the reference')
p.add_argument('--curl', type=float, default=1., help='extra per-finger curl noise (x sig-f, same sign on the three flexion joints)')
p.add_argument('--ess', type=float, default=.05, help='weights = exp(-(J - Jmin) / lam), lam chosen so that the effective sample size is this share of K (a temperature from std J is ruined by the few plans that drop the object)')
p.add_argument('--s-pos', type=float, default=5., help='mm'); p.add_argument('--s-axis', type=float, default=5., help='deg'); p.add_argument('--s-roll', type=float, default=30., help='deg'); p.add_argument('--w-roll', type=float, default=.3)
p.add_argument('--w-u', type=float, default=.1, help='residual size cost (per 0.1 rad, mean over joints)'); p.add_argument('--w-du', type=float, default=.1, help='residual rate cost (per 0.05 rad per step; the first step against the residual just executed)')
p.add_argument('--u-soft', type=float, default=.35, help='a joint residual beyond this (rad) costs w-big per (0.1 rad)^2: a finger must not be parked far from the reference'); p.add_argument('--w-big', type=float, default=.5)
p.add_argument('--w-af', type=float, default=0., help='assisted passes: cost of the assist force, (force / object weight)^2 capped at 4. Off: with stiff springs it punishes an imperfect hold more than no hold at all')
p.add_argument('--w-con', type=float, default=0., help='contact cost (off): a fingertip that touches in the reference (its contact flag, eroded by --con-erode steps) must stay within --con-tol of the surface; per (3 mm)^2 of gap beyond that, capped at 9 mm. It makes the contacts look like the reference but the tube ends 6 to 14 mm off instead of 0.5: pivots and slides need a loose grip, and the flags of a kinematic retarget are not a feasible gait'); p.add_argument('--con-erode', type=int, default=2); p.add_argument('--con-tol', type=float, default=.003)
p.add_argument('--w-hold', type=float, default=5., help='hold cost: fewer than --n-hold contacts between the hand and the object costs this per missing contact squared. Without it MPPI finds juggling: the tube is batted and flies free for a few steps (fist to cap 1: fewer than two links on 47 steps, none on 15, accelerations above g)'); p.add_argument('--n-hold', type=int, default=2)
p.add_argument('--hold-below', type=float, default=5., help='the hold cost counts only in passes whose assist is at or below this (N/m). With stiff springs a hold fights them (cap to fist 1: 19 object weights of spring force), the grip gets firm and the later passes inherit it (end 14 mm off instead of 0.5)')
p.add_argument('--iters-max', type=int, default=0, help='hard moments: repeat the update up to this many times while the best plan costs more than --j-hard per horizon step'); p.add_argument('--j-hard', type=float, default=3.)
p.add_argument('--w-term', type=float, default=3., help='weight of the last horizon step'); p.add_argument('--w-wrist', type=float, default=1., help='wrist path cost (only with --sig-a > 0), scales 5 mm / 3 deg')
p.add_argument('--umax', type=float, default=.6, help='residual clip (rad)'); p.add_argument('--threads', type=int, default=32); p.add_argument('--seed', type=int, default=0)
p.add_argument('--steps', default='', help='a:b control steps only (test)'); p.add_argument('--open-loop', action='store_true', help='no planning: the reference commands as they are (baseline)')
p.add_argument('--init', default='', help='a previous OUT prefix: its residual seeds the plan');
p.add_argument('--assist', type=float, default=0., help='virtual assist: two zero-length springs (N/m each) pull two points of the object axis to where the reference has them (wrist path of the previous pass x reference relation). Run passes with a falling value, each --init from the one before, and end with 0 = real physics'); p.add_argument('--assist-zeta', type=float, default=1.)
p.add_argument('--verify', action='store_true'); p.add_argument('--quiet', action='store_true')
a = p.parse_args(); task = a.task if a.task.is_absolute() else ROOT/a.task
SUB = 8; DT = .02   # 20 ms control step = 8 sim steps of 2.5 ms (as build_video_ref.py --replay)


def quat_axis_z(q): w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]; return np.stack([2*(x*z+w*y), 2*(y*z-w*x), 1-2*(x*x+y*y)], -1)
def quat_cmul(a_, b_):   # conj(a) * b
    aw, ax, ay, az = a_[..., 0], -a_[..., 1], -a_[..., 2], -a_[..., 3]; bw, bx, by, bz = b_[..., 0], b_[..., 1], b_[..., 2], b_[..., 3]
    return np.stack([aw*bw-ax*bx-ay*by-az*bz, aw*bx+ax*bw+ay*bz-az*by, aw*by-ax*bz+ay*bw+az*bx, aw*bz+ax*by-ay*bx+az*bw], -1)
def mat_quat(R): q = np.zeros(4); mujoco.mju_mat2Quat(q, np.asarray(R, float).reshape(9)); return q
def T_of(d, b): M = np.eye(4); M[:3, :3] = d.xmat[b].reshape(3, 3); M[:3, 3] = d.xpos[b]; return M
def rot_deg(R): return float(np.degrees(np.arccos(np.clip((np.trace(R)-1)/2, -1, 1))))


m = mujoco.MjModel.from_xml_path(str(task/'scene.xml')); d = mujoco.MjData(m); assert abs(m.opt.timestep*SUB-DT) < 1e-9
wb, ob = m.body('right_wrist').id, m.body('right_object').id
OBJ = json.loads((task/'object.json').read_text()) if (task/'object.json').exists() else None
CZ = .5*float(np.asarray(OBJ['profile'])[:, 0].max()) if OBJ and OBJ.get('kind') == 'revolve' else .06   # the point on the object z axis whose position is tracked (m)
hand_b = set()
for b in range(m.nbody):
    x = b
    while x not in (0, wb): x = m.body_parentid[x]
    if x == wb: hand_b.add(b)
FING = ['thumb', 'index', 'middle', 'ring', 'pinky']


def touching(dd):
    """-> (links touching the object, distal flags (5), any-link flags (5), deepest contact mm)"""
    links, pen = set(), 0.
    for i in range(dd.ncon):
        c = dd.contact[i]; b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
        if c.dist > 0: continue
        if (b1 == ob and b2 in hand_b) or (b2 == ob and b1 in hand_b): links.add(m.body(b2 if b1 == ob else b1).name); pen = min(pen, float(c.dist))
    return sorted(links), [any(f in l and 'distal' in l for l in links) for f in FING], [any(f in l for l in links) for f in FING], pen*1e3


def replay(q0, c0, act, cmd, rec=None):
    """the plain open-loop integration every result must reproduce"""
    mujoco.mj_resetData(m, d); d.qpos[:] = q0; d.ctrl[:] = c0; mujoco.mj_forward(m, d); Q = []
    for t in range(len(cmd)):
        d.ctrl[act] = cmd[t]
        for _ in range(SUB): mujoco.mj_step(m, d)
        Q.append(d.qpos.copy())
    return np.array(Q)


if a.verify:
    pre = a.prefix; R = np.load(pre+'_ref.npz', allow_pickle=True); St = np.load(pre+'_start.npz'); Rc = np.load(pre+'_rec.npz', allow_pickle=True)
    names = [m.actuator(i).name for i in range(m.nu)]; act = [names.index(str(n)) for n in R['act_names']]
    if json.loads(str(R['meta'])).get('mppi', {}).get('args', {}).get('assist', 0.) > 0: print('verify %s: made WITH the virtual assist - not a physical result' % Path(pre).name); sys.exit(1)
    Q = replay(St['qpos'][0].astype(float), St['cmd'][0].astype(float), act, R['cmd'].astype(float)); dq = np.abs(Q-Rc['qpos'][:, 0].astype(float))
    print('verify %s: open-loop replay of the stored commands vs the stored motion: max |dqpos| %.2e over %d steps (stored as float32)' % (Path(pre).name, dq.max(), len(Q))); sys.exit(0 if dq.max() < 1e-5 else 1)

pre = a.prefix if Path(a.prefix).is_absolute() else str(ROOT/a.prefix); out = a.out if Path(a.out).is_absolute() else str(ROOT/a.out)
R = dict(np.load(pre+'_ref.npz', allow_pickle=True)); St = dict(np.load(pre+'_start.npz', allow_pickle=True)); Gl = dict(np.load(pre+'_goal.npz', allow_pickle=True))
names = [m.actuator(i).name for i in range(m.nu)]; act = np.array([names.index(str(n)) for n in R['act_names']]); narm = sum(str(n).startswith('R_arm') for n in R['act_names'])
arm, fin = act[:narm], act[narm:]; nf = len(fin); fq = m.jnt_qposadr[m.actuator_trnid[fin, 0]]; aq = m.jnt_qposadr[m.actuator_trnid[arm, 0]]
cmd_ref = R['cmd'].astype(float); T = len(cmd_ref); q0, c0 = St['qpos'][0].astype(float), St['cmd'][0].astype(float)
Lref = np.tile(np.eye(4), (T, 1, 1)); Lref[:, :3, :3] = R['LR']; Lref[:, :3, 3] = R['Lp']
Qref = np.array([mat_quat(L[:3, :3]) for L in Lref]); Aref = Lref[:, :3, 2]; Cref = Lref[:, :3, 3]+CZ*Aref
mujoco.mj_resetData(m, d); d.qpos[:] = q0; mujoco.mj_kinematics(m, d); Ws = T_of(d, wb)
Wref = np.stack([Ws@D_ for D_ in R['Wd'].astype(float)]) if 'Wd' in R else np.tile(Ws, (T, 1, 1)); WQref = np.array([mat_quat(W[:3, :3]) for W in Wref])
lo, hi = m.actuator_ctrlrange[act, 0], m.actuator_ctrlrange[act, 1]
t0_, t1_ = (0, T) if not a.steps else [int(x) for x in a.steps.split(':')]

# the same scene with sensors for the rollouts: object in the wrist frame (pos, quat), wrist in the world (pos, quat)
spec = mujoco.MjSpec.from_file(str(task/'scene.xml'))
def sens(tp, obj, ref=None):
    s = spec.add_sensor(); s.type = tp; s.objtype = mujoco.mjtObj.mjOBJ_XBODY; s.objname = obj
    if ref: s.reftype = mujoco.mjtObj.mjOBJ_XBODY; s.refname = ref
sens(mujoco.mjtSensor.mjSENS_FRAMEPOS, 'right_object', 'right_wrist'); sens(mujoco.mjtSensor.mjSENS_FRAMEQUAT, 'right_object', 'right_wrist')
sens(mujoco.mjtSensor.mjSENS_FRAMEPOS, 'right_wrist'); sens(mujoco.mjtSensor.mjSENS_FRAMEQUAT, 'right_wrist')
sn = spec.add_sensor(); sn.type = mujoco.mjtSensor.mjSENS_CONTACT; sn.objtype = mujoco.mjtObj.mjOBJ_BODY; sn.objname = 'right_object'; sn.reftype = mujoco.mjtObj.mjOBJ_XBODY; sn.refname = 'right_wrist'
sn.intprm = [3, 3, 1]   # contacts between the object and the hand subtree: [number found, net force (3)]  (data found + force, reduce netforce, num 1)
tipg = []   # the collision geom of each distal link (thumb .. little)
for f in FING:
    gs = [g for g in range(m.ngeom) if m.geom_bodyid[g] in hand_b and f in m.body(m.geom_bodyid[g]).name and 'distal' in m.body(m.geom_bodyid[g]).name and m.geom_contype[g]+m.geom_conaffinity[g] > 0]
    assert gs, 'no collision geom on the distal link of the '+f; tipg.append(m.geom(gs[0]).name)
objg = [m.geom(g).name for g in range(m.ngeom) if m.geom_bodyid[g] == ob and m.geom_contype[g]+m.geom_conaffinity[g] > 0]; assert 0 < len(objg) <= 6, 'contact cost: written for an object of a few collision geoms (%d here)' % len(objg)
for g in (tipg if a.w_con > 0 else []):
    for o in objg:
        sn = spec.add_sensor(); sn.type = mujoco.mjtSensor.mjSENS_GEOMDIST; sn.objtype = mujoco.mjtObj.mjOBJ_GEOM; sn.objname = g; sn.reftype = mujoco.mjtObj.mjOBJ_GEOM; sn.refname = o; sn.cutoff = .03
ND = 5*len(objg) if a.w_con > 0 else 0; IT = 18; IA = IT+ND   # sensor columns: 14 poses, 4 hand-object contact (count, net force), ND tip distances, then the assist spring lengths
ZA = (.015, .10)   # assist anchor points on the object z axis (m)
if a.assist > 0:
    bm = spec.worldbody.add_body(name='assist', mocap=True); bo = spec.body('right_object'); mo = float(m.body_subtreemass[ob])
    for i, z in enumerate(ZA):
        bm.add_site(name='assist_a%d' % i, pos=[0, 0, z]); bo.add_site(name='assist_o%d' % i, pos=[0, 0, z])
        tn = spec.add_tendon(name='assist_t%d' % i, stiffness=a.assist, damping=a.assist_zeta*float(np.sqrt(2.*a.assist*mo)), springlength=[0, 0]); tn.wrap_site('assist_a%d' % i); tn.wrap_site('assist_o%d' % i)
        sn = spec.add_sensor(); sn.type = mujoco.mjtSensor.mjSENS_TENDONPOS; sn.objtype = mujoco.mjtObj.mjOBJ_TENDON; sn.objname = 'assist_t%d' % i
ms = spec.compile(); assert (ms.nq, ms.nv, ms.nu, ms.ngeom) == (m.nq, m.nv, m.nu, m.ngeom) and ms.nsensordata == IA+(2 if a.assist > 0 else 0) and ms.body('right_object').id == ob and ms.body('right_wrist').id == wb
FULL = mujoco.mjtState.mjSTATE_FULLPHYSICS; NS = mujoco.mj_stateSize(m, FULL); ST = mujoco.mjtState
CS = int(ST.mjSTATE_CTRL | ST.mjSTATE_MOCAP_POS | ST.mjSTATE_MOCAP_QUAT) if a.assist > 0 else int(ST.mjSTATE_CTRL); NC = m.nu+(7 if a.assist > 0 else 0)

H = int(round(a.H/DT)); nk = a.knots; kn = np.linspace(0, H-1, nk); B = np.maximum(0., 1.-np.abs(np.arange(H)[:, None]-kn[None])/(kn[1]-kn[0]))   # (H, nk) hat functions
samp = np.r_[arm, fin] if a.sig_a > 0 else fin; ns_ = len(samp); sig = np.r_[np.full(narm if a.sig_a > 0 else 0, a.sig_a), np.full(nf, a.sig_f)]
fn = [names[i] for i in fin]; curl_ix = []   # per finger: its flexion joints (not the abduction joint)
for f in FING:
    ix = [(narm if a.sig_a > 0 else 0)+j for j, n_ in enumerate(fn) if n_.startswith('r_'+f) and 'abd' not in n_]
    if ix: curl_ix.append(ix)
col = np.array([list(act).index(i) for i in samp])   # columns of the 27-d command that are sampled
G = np.ones(H); G[-1] = a.w_term; WGT = float(m.body_subtreemass[ob])*9.81
CONm = np.asarray(R['contact'], bool).copy()   # must-touch mask: flagged over +-con_erode steps
for k_ in range(1, a.con_erode+1): CONm[k_:] &= np.asarray(R['contact'], bool)[:-k_]; CONm[:-k_] &= np.asarray(R['contact'], bool)[k_:]
CONm = CONm.astype(float)
rng = np.random.default_rng(a.seed)


def cost(SD, t):
    """SD (K, H, 18 [+ tip distances] [+2 assist spring lengths]) sensors at the end of each control step t..t+H-1 -> (cost (K,), [pos mm, axis deg, roll deg] of plan 0 at its first step)"""
    ix = np.minimum(t+np.arange(H), T-1); lp, q = SD[..., :3], SD[..., 3:7]; ax = quat_axis_z(q)
    ep = np.linalg.norm(lp+CZ*ax-Cref[ix], axis=-1); ea2 = ((ax-Aref[ix])**2).sum(-1); qr = quat_cmul(Qref[ix], q); tw2 = qr[..., 3]**2/np.maximum(qr[..., 0]**2+qr[..., 3]**2, 1e-12)
    c = (ep/(a.s_pos*1e-3))**2+ea2/np.radians(a.s_axis)**2+a.w_roll*tw2/np.sin(np.radians(a.s_roll)/2)**2+1e3*(ep > .06)
    if a.sig_a > 0:
        wp_, wq = SD[..., 7:10], SD[..., 10:14]; qw = quat_cmul(WQref[ix], wq)
        c = c+a.w_wrist*(((wp_-Wref[ix][:, :3, 3])**2).sum(-1)/.005**2+4.*(1.-qw[..., 0]**2)/np.radians(3.)**2)
    if a.w_hold > 0 and a.assist <= a.hold_below: c = c+a.w_hold*np.maximum(a.n_hold-SD[..., 14], 0.)**2
    if a.w_con > 0: c = c+a.w_con*(CONm[ix][None]*(np.clip(SD[..., IT:IA].reshape(SD.shape[0], H, 5, -1).min(-1)-a.con_tol, 0., .009)/.003)**2).sum(-1)
    if a.assist > 0 and a.w_af > 0: c = c+a.w_af*np.minimum((a.assist*SD[..., IA:IA+2].sum(-1)/WGT)**2, 4.)
    return (c*G).sum(1)


def weights(J, ess):
    x = J-J.min(); l0, l1 = 1e-7*max(x.max(), 1e-9), 10.*max(x.max(), 1e-9)
    for _ in range(40):
        lam = np.sqrt(l0*l1); w = np.exp(-x/lam)
        if w.sum()**2/(w**2).sum() > ess: l1 = lam
        else: l0 = lam
    w = np.exp(-x/np.sqrt(l0*l1)); return w/w.sum()


def errs(dd, t):
    W, O = T_of(dd, wb), T_of(dd, ob); L = np.linalg.inv(W)@O; ax = L[:3, 2]; Rr = Lref[t][:3, :3].T@L[:3, :3]
    return [float(np.linalg.norm(L[:3, 3]+CZ*ax-Cref[t])*1e3), float(np.degrees(np.arccos(np.clip(ax@Aref[t], -1, 1)))), float(np.degrees(np.arctan2(Rr[1, 0]-Rr[0, 1], Rr[0, 0]+Rr[1, 1]))),
            float(np.linalg.norm(W[:3, 3]-Wref[t][:3, 3])*1e3), rot_deg(Wref[t][:3, :3].T@W[:3, :3]), float(np.linalg.norm(L[:3, 3]-Lref[t][:3, 3])*1e3), rot_deg(Rr)], L, W


# the residual plan over the horizon, (H, ns_); a previous result seeds it
Uinit = np.zeros((T+H, ns_))
if a.init:
    Rp = np.load((a.init if Path(a.init).is_absolute() else str(ROOT/a.init))+'_ref.npz', allow_pickle=True); n_ = min(T, len(Rp['cmd']))
    Uinit[:n_] = (Rp['cmd'][:n_].astype(float)-cmd_ref[:n_])[:, col]; Uinit[n_:] = Uinit[n_-1]
U = Uinit[t0_:t0_+H].copy()
if a.assist > 0:   # where the reference has the object in the world: the wrist path as it is really driven (previous pass, else the open-loop replay) x the reference relation
    if a.init and 'Wd' in Rp.files: Wp = np.stack([Ws@D_ for D_ in Rp['Wd'].astype(float)])
    else:
        mujoco.mj_resetData(m, d); d.qpos[:] = q0; d.ctrl[:] = c0; mujoco.mj_forward(m, d); Wp = []
        for t in range(T):
            d.ctrl[act] = np.float32(cmd_ref[t]).astype(float)
            for _ in range(SUB): mujoco.mj_step(m, d)
            Wp.append(T_of(d, wb))
        Wp = np.array(Wp)
    mujoco.mj_resetData(m, d); d.qpos[:] = q0; mujoco.mj_kinematics(m, d); O0 = T_of(d, ob); Ot = np.concatenate([O0[None], np.einsum('nij,njk->nik', Wp, Lref)]); Oq = np.array([mat_quat(O[:3, :3]) for O in Ot])
    for i in range(1, len(Oq)):
        if Oq[i]@Oq[i-1] < 0: Oq[i] *= -1
    sub = (np.arange(SUB)+1.)/SUB; MP = ((1-sub)[None, :, None]*Ot[:-1, None, :3, 3]+sub[None, :, None]*Ot[1:, None, :3, 3]).reshape(-1, 3)   # per sim step
    MQ = ((1-sub)[None, :, None]*Oq[:-1, None]+sub[None, :, None]*Oq[1:, None]).reshape(-1, 4); MQ /= np.linalg.norm(MQ, axis=1, keepdims=True); MPQ = np.c_[MP, MQ]
    m = ms; d = mujoco.MjData(m)   # an assisted pass is executed in the assisted scene
mujoco.mj_resetData(m, d); d.qpos[:] = q0; d.ctrl[:] = c0
if a.assist > 0: d.mocap_pos[0] = MPQ[0, :3]; d.mocap_quat[0] = MPQ[0, 3:]
mujoco.mj_forward(m, d)
if t0_ > 0:   # test window: play the reference up to its start
    for t in range(t0_):
        d.ctrl[act] = np.float32(cmd_ref[t]).astype(float)
        for j in range(SUB):
            if a.assist > 0: d.mocap_pos[0] = MPQ[t*SUB+j, :3]; d.mocap_quat[0] = MPQ[t*SUB+j, 3:]
            mujoco.mj_step(m, d)
uprev = U[0].copy(); datas = [mujoco.MjData(ms) for _ in range(a.threads)]; ro = rollout.Rollout(nthread=a.threads) if not a.open_loop else None
ctrl = np.zeros((a.K, H*SUB, NC)); ctrl[:, :, :m.nu] = c0; st = np.zeros(NS); CMD, QP, ER, LL, WW, CON, LOG, AF = [], [], [], [], [], [], [], []; tw = time.time(); nroll = 0; nit = 0
for t in range(t0_, t1_):
    if not a.open_loop:
        ix = np.minimum(t+np.arange(H), T-1); base = cmd_ref[ix]; mujoco.mj_getState(m, d, st, FULL)
        if a.assist > 0: ctrl[:, :, m.nu:] = MPQ[np.minimum(t*SUB+np.arange(H*SUB), T*SUB-1)][None]
        for it in range(max(a.iters0 if t == t0_ else a.iters, a.iters_max)):
            eps = rng.normal(size=(a.K, nk, ns_))
            for cix in curl_ix: eps[:, :, cix] += a.curl*rng.normal(size=(a.K, nk, 1))
            eps *= sig*(2.**rng.uniform(-1.5, 1., size=(a.K, 1, 1))); eps[0] = 0.   # plan 0 = the current mean; the others at mixed noise sizes
            dU = np.einsum('hk,nkj->nhj', B, eps); Un = np.clip(U[None]+dU, -a.umax, a.umax); c27 = np.tile(base, (a.K, 1, 1)); c27[:, :, col] += Un; c27 = np.clip(c27, lo, hi)
            ctrl[:, :, act] = np.repeat(c27, SUB, axis=1)
            _, SD = ro.rollout(ms, datas, st[None], ctrl, control_spec=CS, initial_warmstart=d.qacc_warmstart[None]); nroll += a.K
            J = (cost(SD[:, SUB-1::SUB], t)+a.w_u*((Un/.1)**2).mean(2).sum(1)+a.w_big*((np.maximum(np.abs(Un)-a.u_soft, 0.)/.1)**2).sum(2).sum(1)
                 +a.w_du*((np.diff(np.concatenate([np.tile(uprev, (a.K, 1, 1)), Un], 1), axis=1)/.05)**2).mean(2).sum(1))
            w = weights(J, a.ess*a.K); U = np.clip(U+np.einsum('n,nhj->hj', w, Un-U[None]), -a.umax, a.umax); nit += 1
            if it+1 >= (a.iters0 if t == t0_ else a.iters) and J.min() < a.j_hard*G.sum(): break
        u27 = cmd_ref[t].copy(); u27[col] += U[0]; uprev = U[0].copy(); LOG.append((float(J[0]), float(J.min()), float(1./(w**2).sum())))
        U = np.r_[U[1:], U[-1:]+(Uinit[t+H]-Uinit[t+H-1])[None]]
    else: u27 = cmd_ref[t].copy()
    u27 = np.float32(np.clip(u27, lo, hi)).astype(float)   # stored as float32: execute exactly what is stored
    d.ctrl[act] = u27; af = 0.
    for j in range(SUB):
        if a.assist > 0: d.mocap_pos[0] = MPQ[t*SUB+j, :3]; d.mocap_quat[0] = MPQ[t*SUB+j, 3:]
        mujoco.mj_step(m, d)
        if a.assist > 0: af += a.assist*float(d.ten_length[-2:].sum())/SUB
    AF.append(af); e, L, W = errs(d, t); lk, fd, fa, pen = touching(d)
    CMD.append(u27); QP.append(d.qpos.copy()); ER.append(e); LL.append(L); WW.append(W); CON.append((fd, fa, 'right_wrist' in lk or any('palm' in l for l in lk), len(lk), pen))
    if not a.quiet and (t % 25 == 0 or t == t1_-1):
        print('t %4d %5.2fs | centre %5.1f mm axis %5.1f deg roll %6.1f deg | wrist %4.1f mm %4.1f deg | links %d %s | res rms %.3f%s | %.0f s' % (
            t, t*DT, e[0], e[1], e[2], e[3], e[4], len(lk), ''.join('TIMRP'[i] if fd[i] else ('timrp'[i] if fa[i] else '.') for i in range(5)), float(np.sqrt(((u27-cmd_ref[t])**2).mean())),
            ('' if a.open_loop else ' | J %.1f ess %.0f' % (LOG[-1][0], LOG[-1][2]))+(' | assist %.2f N' % af if a.assist > 0 else ''), time.time()-tw), flush=True)
wall = time.time()-tw; CMD, QP, ER, LL, WW = np.array(CMD), np.array(QP), np.array(ER), np.array(LL), np.array(WW); n = len(CMD)
fd_ = np.array([c[0] for c in CON]); fa_ = np.array([c[1] for c in CON]); nl = np.array([c[3] for c in CON]); pen_ = np.array([c[4] for c in CON])
drop = np.flatnonzero(ER[:, 0] > 60.); res = CMD-cmd_ref[t0_:t1_]; dcmd = np.abs(np.diff(CMD[:, narm:], axis=0)); dref = np.abs(np.diff(cmd_ref[t0_:t1_, narm:], axis=0)); d2 = np.abs(np.diff(CMD[:, narm:], 2, axis=0))
AF = np.array(AF); wgt = float(m.body_subtreemass[ob])*9.81
S = dict(steps=n, wall_s=round(wall, 1), rollouts=int(nroll), updates=int(nit), assist_N_per_m=a.assist, assist_force_in_object_weights=dict(p50=round(float(np.median(AF))/wgt, 2), p95=round(float(np.percentile(AF, 95))/wgt, 2), max=round(float(AF.max())/wgt, 2)), dropped=bool(len(drop)), drop_s=float(drop[0]*DT) if len(drop) else None,
         centre_mm=dict(p50=round(float(np.median(ER[:, 0])), 2), p95=round(float(np.percentile(ER[:, 0], 95)), 2), max=round(float(ER[:, 0].max()), 2), end=round(float(ER[-1, 0]), 2)),
         axis_deg=dict(p50=round(float(np.median(ER[:, 1])), 2), p95=round(float(np.percentile(ER[:, 1], 95)), 2), max=round(float(ER[:, 1].max()), 2), end=round(float(ER[-1, 1]), 2)),
         roll_deg=dict(p50=round(float(np.median(np.abs(ER[:, 2]))), 1), p95=round(float(np.percentile(np.abs(ER[:, 2]), 95)), 1), max=round(float(np.abs(ER[:, 2]).max()), 1), end=round(float(ER[-1, 2]), 1)),
         wrist_mm=dict(p50=round(float(np.median(ER[:, 3])), 2), max=round(float(ER[:, 3].max()), 2)), wrist_deg=dict(p50=round(float(np.median(ER[:, 4])), 2), max=round(float(ER[:, 4].max()), 2)),
         links_p50=int(np.median(nl)), links_min=int(nl.min()), steps_under2_links=int((nl < 2).sum()), distal_share=fd_.mean(0).round(2).tolist(), finger_share=fa_.mean(0).round(2).tolist(), deepest_mm=round(float(pen_.min()), 2),
         residual_rad=dict(rms=round(float(np.sqrt((res[:, narm:]**2).mean())), 4), max=round(float(np.abs(res[:, narm:]).max()), 3)),
         cmd_step_rad=dict(p50=round(float(np.median(dcmd)), 4), p99=round(float(np.percentile(dcmd, 99)), 4), max=round(float(dcmd.max()), 3), ref_p99=round(float(np.percentile(dref, 99)), 4)),
         cmd_2nd_diff_rad=dict(p50=round(float(np.median(d2)), 4), p99=round(float(np.percentile(d2, 99)), 4)),
         args={k: v for k, v in vars(a).items() if k not in ('task', 'prefix', 'out')})
print(json.dumps(S, indent=1))
if out:
    meta = json.loads(str(R['meta'])); meta['kinematic'] = str(Path(pre).relative_to(ROOT)) if Path(pre).is_relative_to(ROOT) else pre; meta['mppi'] = S; meta['source'] = 'mppi_ref.py on '+meta.get('source', '?')
    full = (t0_, t1_) == (0, T); ref = dict(R)
    if full:
        Winv = np.linalg.inv(Ws); ref.update(cmd=CMD.astype(np.float32), Lp=LL[:, :3, 3].astype(np.float32), LR=LL[:, :3, :3].astype(np.float32), qf=QP[:, fq].astype(np.float32),
                                           contact=fd_.astype(R['contact'].dtype), meta=json.dumps(meta))
        if 'Wd' in R: ref.update(Wd=np.stack([Winv@W for W in WW]).astype(np.float32), qarm=QP[:, aq].astype(np.float32))
        np.savez_compressed(out+'_ref.npz', **ref); np.savez_compressed(out+'_start.npz', **St)
        gi = json.loads(str(Gl['info'])) if 'info' in Gl else {}; gi['mppi'] = S; Gl.update(L=LL[-1][None], q=QP[-1, fq][None], info=json.dumps(gi)); np.savez_compressed(out+'_goal.npz', **Gl)
    Lg = Lref[-1]; relg = np.array([(np.linalg.norm(L[:3, 3]-Lg[:3, 3])*1e3, rot_deg(Lg[:3, :3].T@L[:3, :3])) for L in LL]); held = not len(drop)
    np.savez_compressed(out+'_rec.npz', qpos=QP.astype(np.float32)[:, None], wrist=ER[:, 3:4], rel_mm=relg[:, :1], rel_deg=relg[:, 1:2], pick=np.array([0]), cls=np.array([0]), cls_names=np.array(['regrasp']),
                        prog=np.zeros((1, 2)), first=np.array([n]), held=np.array([held]), ok=np.array([held and ER[-1, 0] < 6. and ER[-1, 1] < 10.]), goalL=Lg[None], goal_q=R['qf'][-1][None], start_j=np.array([0]),
                        ckpt='open-loop reference replay' if a.open_loop else 'MPPI'+(' (assist %g N/m: not physical)' % a.assist if a.assist > 0 else ''), voc=0., dr=False, steps=np.array([t0_, t1_]))
    json.dump(dict(summary=S, err=ER.round(3).tolist(), err_cols=['centre_mm', 'axis_deg', 'roll_deg', 'wrist_mm', 'wrist_deg', 'origin_mm', 'rot_deg'], links=nl.tolist(), distal=fd_.astype(int).tolist(),
                   finger=fa_.astype(int).tolist(), mppi=LOG, assist_N=AF.round(4).tolist()), open(out+'_log.json', 'w'))
    print('wrote', out+('_ref.npz _start.npz _goal.npz ' if full else ' (window only: no reference files) ')+'_rec.npz _log.json')
