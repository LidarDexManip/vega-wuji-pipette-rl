"""(12-10, user: "find the hand shuffling motion from the beginning and goal pose ... do the optimization from the human demonstration to generate
the reference motion") PROTOTYPE: a finger-gaiting reference from one start grip to one goal grip (wrist fixed).

Facts it is built on: start -> goal every contact (palm + 5 tips) moves ON the pipette by ~the whole slide / turn while the finger joints change
only ~0.2 rad, so the pipette has to pass through a nearly unchanged grip; the HF demo fingers on the robot hand do not touch / stick to the pipette
(scratchpad gait/demo_stance.py), so the contact schedule is planned here and the demo gives the rhythm and the finger grouping only.

Plan ("push - pause - re-place"):
  pipette path   screw L(s) = L_S expm(s log(L_S^-1 L_G)) (pipette in the wrist frame), s 0 -> 1
  M moves        M = ceil(largest tip path / step); move k takes s from k/M to (k+1)/M with ALL 5 tips sticking on their contact points (they carry
                 the pipette, the palm slides), min-jerk in time
  M+1 re-place rounds (pipette still): before every move and after the last one, each finger group in turn (--groups) lifts off by --lift-mm,
                 moves its contact point on the pipette to the next one and presses back: before move k the contact point that puts the tip at its
                 home (start -> goal grip blend) at the MIDDLE of move k; after the last move the goal grip's own contact point. At least the
                 other groups (+ palm) hold while one group is off.
  IK per frame   20 finger joints, least squares: tips (their pad points) on their targets (stance: 0.3 mm inside the surface; swing: on the lifted
                 path), no other link deeper than 0.5 mm, close to the previous frame, weakly close to the start -> goal grip blend
  physics        open-loop replay in MuJoCo (VOC as in the scene, no residual): finger command = IK pose + the start / goal grips' press offset
                 (stance fingers only); reports how far the pipette really goes, drops, tips touching
   gait_ref.py TASK START.npz GOAL.npz GOAL_INDEX OUT.npz [options]"""
import sys, argparse, json, time
from pathlib import Path
import numpy as np, mujoco
from scipy.optimize import least_squares
from scipy.linalg import expm, logm
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT/'skills'))
from hand_pose_grip import HandFit, load_pose, BARREL

p = argparse.ArgumentParser(); p.add_argument('task'); p.add_argument('start'); p.add_argument('goal'); p.add_argument('g', type=int); p.add_argument('out')
p.add_argument('--step-mm', type=float, default=10.); p.add_argument('--lift-mm', type=float, default=4.); p.add_argument('--press-mm', type=float, default=.3)
p.add_argument('--v-mm-s', type=float, default=12., help='tip speed during a move (demo ~25 mm/s, x2 slower)'); p.add_argument('--t-swing', type=float, default=.3)
p.add_argument('--groups', default='thumb;index;middle,ring,pinky'); p.add_argument('--hz', type=float, default=50.); p.add_argument('--hold-s', type=float, default=.5)
p.add_argument('--carry', default='thumb,index', help="fingers that stick and carry the pipette in a move; the others hover --loose-mm off it ('all' = every tip carries)")
p.add_argument('--loose-mm', type=float, default=5.); p.add_argument('--t-loose', type=float, default=.25)
p.add_argument('--release', default='open', choices=['open', 'tip'], help="(12-10) open: the released fingers uncurl in joint space (fraction set by --loose-mm at the tip); tip: tip target --loose-mm off along the surface normal")
p.add_argument('--loose-links-mm', type=float, default=3., help='(12-10) the released fingers\' other links at least this far from the pipette when fully backed off')
p.add_argument('--cycle', default='rp', choices=['rp', 'seq'], help="rp: each period = carriers re-place together + push (12-10 user); seq: the old order (carriers one at a time, extra first / last rounds)")
p.add_argument('--no-physics', action='store_true'); p.add_argument('--contact-dump', type=lambda x: [int(v) for v in x.split(',')], default=None); A = p.parse_args()

m = mujoco.MjModel.from_xml_path(str(ROOT/A.task/'scene.xml')); d = mujoco.MjData(m)
acts = [m.actuator(i).name for i in range(m.nu)]; fin = [i for i, n in enumerate(acts) if n.startswith('r_')]; fn = [acts[i] for i in fin]
fq = np.array([m.jnt_qposadr[m.actuator_trnid[i, 0]] for i in fin])
base = load_pose(ROOT/'skills/data/wuji_left_hand_pose_20261204_164600.csv', fn)
hf = HandFit(m, mujoco.MjData(m), fq, fn, base); hf.set_tip_excl(['right_object_%d' % i for i in range(26, 36)])
FING = ['thumb', 'index', 'middle', 'ring', 'pinky']; jf = np.array([next(k for k, f in enumerate(FING) if f in n) for n in fn])   # joint -> finger
S = np.load(A.start); G = np.load(A.goal, allow_pickle=True); g = A.g; j = int(G['j'][g])
qS, cS, qG, cG = S['qpos'][j].astype(float), S['cmd'][j].astype(float), G['qpos'][g].astype(float), G['ctrl'][g].astype(float)
kind, value = int(G['kind'][g]), float(G['value'][g])
hf.use_arm(qS)


def T(b): X = np.eye(4); X[:3, :3] = d.xmat[b].reshape(3, 3); X[:3, 3] = d.xpos[b]; return X
def rel(q): d.qpos[:] = q; mujoco.mj_kinematics(m, d); return np.linalg.inv(T(hf.wb))@T(hf.ob)


LS, LG = rel(qS), rel(qG); qfS, qfG = qS[fq], qG[fq]
Xs = np.real(logm(np.linalg.inv(LS)@LG)); Lof = lambda s: LS@np.real(expm(s*Xs))
tipb = [int(m.geom_bodyid[hf.hand[t]]) for t in hf.tips]


def contact_info(qf, L):   # per tip: pad point (distal body frame), pipette-frame contact point, wrist-frame tip point, signed distance (mm)
    hf.set(qf, L); D, P = hf.dists(points=True); O = hf.T(hf.ob); Wi = np.linalg.inv(hf.T(hf.wb)); pad, cp, hp = [], [], []
    for t, b in zip(hf.tips, tipb):
        pad.append((np.linalg.inv(hf.T(b))@np.r_[P[t, :3], 1])[:3]); cp.append((np.linalg.inv(O)@np.r_[P[t, 3:], 1])[:3]); hp.append((Wi@np.r_[P[t, :3], 1])[:3])
    return np.array(pad), np.array(cp), np.array(hp), D[hf.tips]*1e3


padS, cpS, hS, dS = contact_info(qfS, LS); padG, cpG, hG, dG = contact_info(qfG, LG)
print('pair: start %d, goal %d (%s %+g), start tips dist %s mm, goal %s' % (j, g, 'axial' if kind == 0 else 'roll', value, np.round(dS, 1).tolist(), np.round(dG, 1).tolist()))


def nrm(c):   # outward surface normal (pipette frame), radial from the barrel axis
    v = c-BARREL; v[2] = 0.; return v/max(np.linalg.norm(v), 1e-9)


home = lambda s: (1-s)*hS+s*hG                      # wrist-frame tip home (start -> goal grip blend)
pad = lambda s: (1-s)*padS+s*padG
path = max(np.linalg.norm((Lof(1.)@np.r_[c, 1])[:3]-(Lof(0.)@np.r_[c, 1])[:3]) for c in cpS)*1e3
M = max(1, int(np.ceil(path/A.step_mm))); groups = [[FING.index(x) for x in gr.split(',')] for gr in A.groups.split(';')]
C = [cpS]+[np.array([(np.linalg.inv(Lof((k+.5)/M))@np.r_[home((k+.5)/M)[f], 1])[:3] for f in range(5)]) for k in range(M)]+[cpG]
print('largest tip path %.1f mm -> %d moves of %.1f mm; contact jumps per round (mm, max over tips): %s' % (
    path, M, path/M, [round(float(np.linalg.norm(C[k+1]-C[k], axis=1).max()*1e3), 1) for k in range(M+1)]))

# ---- timeline: per frame (s, per tip: pipette-frame point (5,3), normal offset mm (5,) (+ = off the surface, - = pressed in), stick (5,) bool, phase)
mj = lambda u: 10*u**3-15*u**4+6*u**5
fr = []; cur = C[0].copy(); s = 0.; off = np.full(5, -A.press_mm); stick = np.ones(5, bool)
nsw = max(2, int(round(A.t_swing*A.hz))); nl = max(2, int(round(A.t_loose*A.hz)))
carry = [FING.index(x) for x in A.carry.split(',')] if A.carry != 'all' else list(range(5)); rest = [f for f in range(5) if f not in carry]
def push(tag, c=None): fr.append((s, (cur if c is None else c).copy(), off.copy(), stick.copy(), tag))
def reloc(gr, target, tag):   # group gr lifts off, moves its contact points on the (still) pipette to target, presses back
    global cur
    if max(np.linalg.norm(target[f]-cur[f]) for f in gr) < 5e-4: return
    a = cur.copy()
    for i in range(1, nsw+1):
        u = i/nsw
        for f in gr: cur[f] = a[f]+(target[f]-a[f])*mj(u); off[f] = A.lift_mm*np.sin(np.pi*u)+(-A.press_mm)*(1-np.sin(np.pi*u)) if 0 < u < 1 else -A.press_mm; stick[f] = u >= 1.
        push(tag)
def loosen(gr, up, tag):   # group gr backs off to +loose (up) or presses back (not up) in place
    for i in range(1, nl+1):
        u = mj(i/nl)
        for f in gr: off[f] = (-A.press_mm+(A.loose_mm+A.press_mm)*u) if up else (A.loose_mm-(A.loose_mm+A.press_mm)*u); stick[f] = (not up) and i == nl
        push(tag)
def move(k, tag):   # carriers stick and carry the pipette from s = k / M to (k + 1) / M; the rest hover still in the hand frame
    global s, cur
    s0 = s; h = {f: (Lof(s0)@np.r_[cur[f], 1])[:3]-home(s0)[f] for f in rest}; nmv = max(2, int(round(path/M/A.v_mm_s*A.hz)))
    for i in range(1, nmv+1):
        s = (k+mj(i/nmv))/M
        for f in rest: cur[f] = (np.linalg.inv(Lof(s))@np.r_[home(s)[f]+h[f], 1])[:3]
        push(tag)
if rest and A.cycle == 'rp':   # (12-10, user: "thumb and index finger could shuffle together, also one period should just be one round of re-place and push")
    # period k = re-place (the carriers TOGETHER lift, move back, press; the others hold) + push (the others back off, the carriers carry the pipette
    # from s = k / M to (k + 1) / M, the others press back). Carrier contact for push k = the point that puts the tip at its home at the END of the
    # push; the last one = the goal grip's own contact point, so no extra re-place after the last push.
    for k in range(M):
        tgt_ = cur.copy()
        for f in carry: tgt_[f] = C[M+1][f] if k == M-1 else (np.linalg.inv(Lof((k+1)/M))@np.r_[home((k+1)/M)[f], 1])[:3]
        reloc(carry, tgt_, 'replace%d' % k)
        loosen(rest, True, 'push%d' % k); move(k, 'push%d' % k); loosen(rest, False, 'push%d' % k)
    M_loop = 0
else: M_loop = M
for g_ in (([[f] for f in carry] if rest else groups) if M_loop else []): reloc(g_, C[1], 'reloc0')
for k in range(M_loop):
    if rest: loosen(rest, True, 'loosen%d' % k)
    move(k, 'move%d' % k)
    if rest: loosen(rest, False, 'regrip%d' % k)
    nxt = C[k+2] if k+1 < M else C[M+1]
    for g_ in ([[f] for f in carry] if rest else groups): reloc(g_, nxt, 'reloc%d' % (k+1))
if rest and M_loop: reloc(rest, C[M+1], 'reloc_rest')
for i in range(int(round(A.hold_s*A.hz))): push('hold')
n = len(fr); print('reference: %d frames = %.2f s (%d moves; carriers %s; hover %.1f mm)' % (n, n/A.hz, M, [FING[f] for f in carry], A.loose_mm))

# ---- IK per frame
lo, hi = hf.lo, hf.hi; other = [i for i in range(len(hf.hand)) if i not in hf.tips and i != hf.palm]
flinks = [[i for i in range(len(hf.hand)) if hf.finger_of[i] == FING[f]] for f in range(5)]; fgap = np.zeros((n, 5))
flexj = np.array([('abd' not in nm_) for nm_ in fn])   # flexion joints (mcp_flex, pip, dip; thumb cmc_flex / mcp / ip)
qopen = np.where(flexj, 0., qfS)                        # (12-10, user: release gap 3-4x bigger) 'open' release = uncurl towards the straight finger
amax = np.ones(5)
if A.release == 'open':
    for f in rest:
        js = jf == f; lo_a, hi_a = 0., 1.
        for _ in range(14):
            a_ = .5*(lo_a+hi_a); q_ = qfS.copy(); q_[js] = qfS[js]+a_*(qopen[js]-qfS[js]); hf.set(q_, LS)
            if hf.dists()[hf.tips[f]]*1e3 >= A.loose_mm: hi_a = a_
            else: lo_a = a_
        amax[f] = hi_a
    print('open release: fraction of the way to the straight finger for a %.0f mm tip gap: %s' % (A.loose_mm, {FING[f]: round(float(amax[f]), 2) for f in rest}))
Q = np.zeros((n, 20)); err = np.zeros((n, 5)); pen = np.zeros(n); x = qfS.copy(); t0 = time.time()
for k, (s, c, ofs, st, tag) in enumerate(fr):
    L = Lof(s); qb = (1-s)*qfS+s*qfG; pk = pad(s)
    tgt = np.array([c[f]+nrm(c[f])*ofs[f]*1e-3 for f in range(5)])
    def res(x_, prev=x.copy()):
        qf = np.clip(x_, lo, hi); hf.set(qf, L); O = hf.T(hf.ob); r = []
        for f, b in enumerate(tipb):
            wo = min(1., max(0., ofs[f]/A.loose_mm)) if (A.release == 'open' and f in rest) else 0.
            pw = (hf.T(b)@np.r_[pk[f], 1])[:3]; tw = (O@np.r_[tgt[f], 1])[:3]; r.append((pw-tw)*1e3*(1. if st[f] else .7)*(1.-wo))
            if wo > 0:
                js = jf == f; r.append(np.zeros(3)); r.append(3.*wo*(x_[js]-(qb[js]+wo*amax[f]*(qopen[js]-qb[js])))/.05)
        D = hf.dists()*1e3; sw = [hf.tips[f] for f in range(5) if ofs[f] > 0]
        # (12-10, user: "the gap between pipette and middle, ring and little fingers could be bigger when they are released") the released fingers'
        # other links clear the pipette too, by loose_links_mm scaled with the tip's own back-off (0 pressed -> full when fully released)
        cl = [5.*max(0., A.loose_links_mm*min(1., ofs[f]/max(A.loose_mm, 1e-6))-D[i]) for f in rest if ofs[f] > 0 for i in flinks[f]]   # every link, the distal one included (its side / nail end touched before)
        return np.r_[np.concatenate(r), 3.*np.maximum(0., -D[other+sw]-.5), np.array(cl, float), .3*(x_-prev)/.05, .1*(x_-qb)/.2]
    sol = least_squares(res, np.clip(x, lo+1e-6, hi-1e-6), bounds=(lo, hi), diff_step=1e-3, x_scale=.1, max_nfev=40); x = sol.x; Q[k] = x
    hf.set(x, L); O = hf.T(hf.ob); D = hf.dists()*1e3; pen[k] = max(0., -D[other].min()); fgap[k] = [D[flinks[f]].min() for f in range(5)]
    err[k] = [np.linalg.norm((hf.T(b)@np.r_[pk[f], 1])[:3]-(O@np.r_[tgt[f], 1])[:3])*1e3 for f, b in enumerate(tipb)]
st_all = np.array([f[3] for f in fr]); ph = [f[4] for f in fr]
print('IK %.0f s | tip error mm p50 / p95 / max: stance %.1f / %.1f / %.1f, swing %.1f / %.1f | other links deepest %.1f mm | joint step max %.3f rad/frame' % (
    time.time()-t0, np.median(err[st_all]), np.percentile(err[st_all], 95), err[st_all].max(), np.median(err[~st_all]) if (~st_all).any() else 0,
    np.percentile(err[~st_all], 95) if (~st_all).any() else 0, pen.max(), np.abs(np.diff(Q, axis=0)).max()))
for tag in sorted(set(ph), key=ph.index):
    ii = [k for k in range(n) if ph[k] == tag]; print('   %-7s frames %3d-%3d  stance tip err max %.1f mm' % (tag, ii[0], ii[-1], max(err[k][st_all[k]].max() for k in ii)))
hv = np.array([[fr[k][2][f] >= A.loose_mm-1e-6 and f in rest for f in range(5)] for k in range(n)])
if hv.any():
    print('released fingers fully backed off: gap to the pipette (whole finger) mm p5 / p50 / min %.1f / %.1f / %.1f' % (np.percentile(fgap[hv], 5), np.median(fgap[hv]), fgap[hv].min()))
    tg = np.array([[0. for _ in range(5)] for _ in range(n)])
    for k in range(n):
        if hv[k].any(): hf.set(Q[k], Lof(fr[k][0])); Dk = hf.dists()*1e3; tg[k] = [Dk[hf.tips[f]] for f in range(5)]
    print('   tip gap mm p50 / min: %s' % {FING[f]: (round(float(np.median(tg[hv[:, f], f])), 1), round(float(tg[hv[:, f], f].min()), 1)) for f in rest})
out = dict(pen=pen, fgap=fgap, q=Q, s=np.array([f[0] for f in fr]), stance=st_all, offset_mm=np.array([f[2] for f in fr]), phase=np.array(ph), L=np.array([Lof(f[0]) for f in fr]),
           err=err, start=j, goal=g, kind=kind, value=value, qS=qS, qG=qG, cS=cS, cG=cG, args=json.dumps(vars(A)))

# ---- physics: open-loop replay
if not A.no_physics:
    offS, offG = cS[fin]-qfS, cG[fin]-qfG; spf = int(round(1./A.hz/m.opt.timestep))
    mujoco.mj_resetData(m, d); d.qpos[:] = qS; d.ctrl[:] = cS; mujoco.mj_forward(m, d)
    pipb = {m.body(nm).id for nm in ('right_object', 'plunger_carrier', 'pipette_plunger')}; HOOK = hf.tip_excl
    Lp = np.zeros((n, 4, 4)); touch = np.zeros((n, 6), bool); QP = np.zeros((n, 20)); TPp = np.zeros((n, 5, 3)); TPh = np.zeros((n, 5, 3))
    for k in range(n):
        s = fr[k][0]; st = fr[k][3]; off = (1-s)*offS+s*offG; off = off*st[jf]
        d.ctrl[fin] = np.clip(Q[k]+off, lo, hi)
        for _ in range(spf): mujoco.mj_step(m, d)
        Lp[k] = np.linalg.inv(T(hf.wb))@T(hf.ob)
        if A.contact_dump and k in A.contact_dump:   # contacts hand link <-> pipette with normal force (N)
            F = {}; f6 = np.zeros(6)
            for i in range(d.ncon):
                c = d.contact[i]; b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
                if (b1 in pipb) == (b2 in pipb): continue
                hb = b2 if b1 in pipb else b1; mujoco.mj_contactForce(m, d, i, f6); nm_ = m.body(hb).name.replace('right_', ''); F[nm_] = F.get(nm_, 0.)+f6[0]
            print('   contacts at frame %d (%s): %s' % (k, fr[k][4], {a_: round(b_, 2) for a_, b_ in sorted(F.items(), key=lambda t: -t[1])}))
        QP[k] = d.qpos[fq]; Wi_ = np.linalg.inv(T(hf.wb)); Oi_ = np.linalg.inv(T(hf.ob)); pk_ = pad(s)
        for f, b in enumerate(tipb): pw_ = T(b)@np.r_[pk_[f], 1]; TPh[k, f] = (Wi_@pw_)[:3]; TPp[k, f] = (Oi_@pw_)[:3]
        for i in range(d.ncon):
            c = d.contact[i]; b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            for f, b in enumerate([hf.wb]+tipb):
                if (b1 == b and b2 in pipb) or (b2 == b and b1 in pipb):
                    pg = c.geom2 if b1 == b else c.geom1
                    if f == 0 or pg not in HOOK: touch[k, f] = True
    # progress along the requested motion, measured like the goal: axial = the hand's position along the pipette axis; roll = twist about it
    if kind == 0:
        zf = lambda L: -(L[:3, 2]@L[:3, 3])*1e3; want = zf(LG)-zf(LS); got = np.array([zf(L) for L in Lp])-zf(LS); req = np.array([zf(Lof(f[0])) for f in fr])-zf(LS)
    else:
        tw = lambda La, Lb: np.degrees(np.arctan2(*(lambda R: (R[1, 0]-R[0, 1], R[0, 0]+R[1, 1]))(La[:3, :3].T@Lb[:3, :3])))
        want = tw(LS, LG); got = np.array([tw(LS, L) for L in Lp]); req = np.array([tw(LS, Lof(f[0])) for f in fr])
    eg = np.linalg.norm(Lp[-1][:3, 3]-LG[:3, 3])*1e3; rg = np.degrees(np.linalg.norm(Rot_ := __import__('scipy.spatial.transform', fromlist=['Rotation']).Rotation.from_matrix(Lp[-1][:3, :3].T@LG[:3, :3]).as_rotvec()))
    unit = 'mm' if kind == 0 else 'deg'
    print('PHYSICS open loop: wanted %+.1f %s, got %+.1f %s at the end (requested path tracked: max lag %.1f %s) | end vs goal pose %.1f mm %.1f deg | palm + tips touching p50 %.0f, min %d, frames with all 5 tips %.0f %%'
          % (want, unit, got[-1], unit, np.max(np.abs(got-req)), unit, eg, rg, np.median(touch.sum(1)), touch.sum(1).min(), 100*touch[:, 1:].all(1).mean()))
    print('   progress every 0.2 s (%s): req %s' % (unit, np.round(req[::10], 1).tolist())); print('                          got %s' % np.round(got[::10], 1).tolist())
    # diagnostics: finger tracking (actual - IK pose), and per move: each tip's motion in the hand frame vs the IK's, and its slip on the pipette
    print('   finger joints actual - IK (rad): mean |.| %.3f, p95 %.3f; command offset used mean |.| %.3f' % (np.abs(QP-Q).mean(), np.percentile(np.abs(QP-Q), 95), np.abs((cS[fin]-qfS)).mean()))
    hIK = np.zeros((n, 5, 3))
    for k in range(n):
        hf.set(Q[k], Lof(fr[k][0])); Wi_ = np.linalg.inv(hf.T(hf.wb)); pk_ = pad(fr[k][0])
        for f, b in enumerate(tipb): hIK[k, f] = (Wi_@hf.T(b)@np.r_[pk_[f], 1])[:3]
    for tag in sorted(set(ph), key=ph.index):
        if not tag.startswith('move'): continue
        ii = [k for k in range(n) if ph[k] == tag]; a_, b_ = ii[0]-1, ii[-1]
        print('   %s: tip moves in the hand frame IK %s mm, actual %s mm | slip on the pipette %s mm | pipette moved %.1f mm' % (tag,
              np.round(np.linalg.norm(hIK[b_]-hIK[a_], axis=1)*1e3, 1).tolist(), np.round(np.linalg.norm(TPh[b_]-TPh[a_], axis=1)*1e3, 1).tolist(),
              np.round(np.linalg.norm(TPp[b_]-TPp[a_], axis=1)*1e3, 1).tolist(), got[b_]-got[a_]))
    out.update(L_phys=Lp, touch=touch, got=got, req=req, q_phys=QP)
np.savez_compressed(A.out, **out); print('wrote', A.out)
