"""(11-19) Quick in-hand regrasp for the p01 pickup (user, on the v16 reference: "at around the 12-second mark, curl the index finger and thumb
inward while extending the other fingers to wrap around and secure the pipette"; then: "the three fingers stretch and wrap at the same moment
as the thumb and index curl in, not sequentially; these motions should be instantaneous"). KINEMATIC reference edit of SRC (v16):
  [t0, t0+dur]      ONE simultaneous finger motion (min-jerk time scaling s):
                      thumb + index         straight joint-space path from the hold pose (SRC at t0) to the final grip (SRC at --final-s)
                      middle / ring / pinky stretch and wrap: a quadratic Bezier in joint space from the hold pose through the open pose
                                            (--open-pose, reached at s = .5) to the final grip
                    the pipette's in-hand pose (wrist frame) goes from the hold pose (SRC at t0) to the final in-hand pose (SRC at --final-s)
                    along the screw (constant-axis rotation + slide along the axis: the SE(3) geodesic)
  [t0+dur, final-s] fingers at the final grip, pipette rigid in the hand at the final in-hand pose; the arms are SRC's, so SRC's arm swing
                    (13.3-15 s in v16, which in SRC turned the pipette in the hand) now carries the already re-grasped pipette to vertical
  [final-s, end]    SRC unchanged
With --fix-arm TA (user, 11-19: "during the grasping the arm and wrist should be fixed in 3D space"; "after fully grasping ... keep it static"):
  [TA, TA+Ta]       the right arm leaves SRC's path at TA (position / velocity continuous: quintic) and goes to q*, found by IK as the
                    smallest change (joints, wrist position) that makes the pipette VERTICAL in the final in-hand pose; Ta from --arm-cap
                    (rad/s peak); the pipette rides in SRC's hold in-hand pose
  [TA+Ta, end]      the right arm FIXED at q* (wrist fixed in 3D through the regrasp); with --static everything is held constant after the
                    regrasp (fingers at the final grip, pipette rigid in the hand, the arm at q*): no motion to the end
  The arm command is non-verbatim from TA (rl/bake_arm_comp.py before training).
Finger commands: the new finger qpos + SRC's command offset (squeeze), the offset blended hold -> final over the window. The plunger carrier
follows the pipette (as tracker/fixed_arm_regrasp.py). contact_ref.npz / valid_starts are NOT rebuilt here: tracker/build_kin_contact_ref.py
and rl/audit_starts.py next.
   quick_regrasp.py SRC DST [--t0 12 --dur .4 --final-s 16.93 --open-pose 0 .1 .05 --opt 40] [--fix-arm 10 --arm-cap .35 --static]"""
import argparse, json, shutil, sys
from pathlib import Path
import numpy as np, mujoco
from scipy.spatial.transform import Rotation as Rot
HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE.parent/'rl')]
import build_kin_task as BK

p = argparse.ArgumentParser(); p.add_argument('src', type=Path); p.add_argument('dst', type=Path)
p.add_argument('--t0', type=float, default=12.); p.add_argument('--dur', type=float, default=.4); p.add_argument('--final-s', type=float, default=16.93)
p.add_argument('--open-pose', type=float, nargs=3, default=[0., .1, .05])   # mcp_flex, pip, dip of the stretched fingers at mid-motion (abduction: the path's)
p.add_argument('--open-at', type=float, default=.5)
p.add_argument('--opt', type=int, default=0)   # CEM iterations over the detour parameters (0: use --params or none)
p.add_argument('--params', type=float, nargs=14)   # pipette bump: dx dy dz (m, wrist frame) rx ry rz (rad); thumb via (4 rad); index via (4 rad)
p.add_argument('--tol-mm', type=float, default=.5); p.add_argument('--seed', type=int, default=0)
p.add_argument('--fix-arm', type=float); p.add_argument('--arm-cap', type=float, default=.35); p.add_argument('--wrist-w', type=float, default=30.); p.add_argument('--wrist-lift', type=float, default=0.)   # IK wrist target: SRC's wrist at TA + lift (m, up); --wrist-final: SRC's final wrist position
p.add_argument('--wrist-final', action='store_true')
p.add_argument('--keep', nargs='*', default=[]); p.add_argument('--keep-mm', type=float, default=.3); p.add_argument('--keep-w', type=float, default=1.); p.add_argument('--keep-project', type=float, help='(11-19 b) then project the --keep fingers onto the pipette every frame of the window: gap -> this (mm, < 0 = squeeze; Gauss-Newton on the finger joints, smoothed in time)'); p.add_argument('--keep-until', type=float, help='projection full until this time (s), then faded out by t0+dur; default t0+dur')   # (11-19 b) fingers that must STAY on the pipette through the regrasp (v20: the thumb left it for 0.5 s with only the index on -> it dropped onto the hook in physics): cost keep_w x (gap - keep_mm)^2 per frame
p.add_argument('--keep-ramp-s', type=float, default=.05, help='(11-26) ramp-in of the --keep-project correction (a kept finger that starts off the barrel, e.g. the glove grip index 3.5 mm away, jumped in 50 ms)')
p.add_argument('--hold-from', type=float); p.add_argument('--static', action='store_true')   # hold-from: SRC's hold (fingers + in-hand pipette pose + finger commands) frozen from there to t0
# (11-20, user on v21: "make the middle, ring and little finger stretch and regrasp the pipette first, before the index and thumb contact the
# higher part of the pipette; the curling of the index and thumb should happen before the three fingers stretch and regrasp") SEQUENTIAL mode:
#   [t0, T1]  CURL     thumb + index curl (a fraction --seq-beta of their hold -> final joint path), kept on the barrel (--keep-project);
#                      the pipette turns a fraction --seq-rot of the screw; middle / ring / pinky stay at the hold
#   [T1, T2]  STRETCH + REGRASP   middle / ring / pinky open (Bezier through --open-pose) and wrap to the final grip; the pipette finishes the
#                      screw in [T1, T1 + --rot-frac (T2-T1)], carried by the thumb-index pinch (kept on the barrel until T2)
#   [T2, T3]  UP       thumb and index leave the barrel and go to the higher part (thumb onto the cap, index under the hook); detours as above
p.add_argument('--seq', type=float, nargs=3, metavar=('T1', 'T2', 'T3')); p.add_argument('--seq-beta', type=float, default=.5)
p.add_argument('--seq-rot', type=float, default=0.); p.add_argument('--rot-frac', type=float, default=.75)
A = p.parse_args()
if A.seq:
    assert A.t0 < A.seq[0] < A.seq[1] < A.seq[2], '--seq T1 < T2 < T3 after t0'
    A.dur = A.seq[2]-A.t0
    if A.keep_until is None: A.keep_until = A.seq[1]
r = dict(np.load(A.src/'reference.npz')); tj = json.loads((A.src/'task.json').read_text()); FPS = 100; dt = 1/FPS
m = mujoco.MjModel.from_xml_path(str(A.src/'scene.xml')); d = mujoco.MjData(m); Q0 = r['qpos_ref'].astype(float); nf = len(Q0); tn = np.arange(nf)*dt
FING = {'thumb': ('r_thumb_cmc_flex', 'r_thumb_cmc_abd', 'r_thumb_mcp', 'r_thumb_ip')}
for f in ('index_finger', 'middle_finger', 'ring_finger', 'pinky'): FING[f] = tuple(f'r_{f}_{j}' for j in ('mcp_flex', 'mcp_abd', 'pip', 'dip'))
QA = {f: [int(m.jnt_qposadr[m.joint(j).id]) for j in js] for f, js in FING.items()}
lead, rest = ('thumb', 'index_finger'), ('middle_finger', 'ring_finger', 'pinky')
k0, k1, kf = (int(round(x*FPS)) for x in (A.t0, A.t0+A.dur, A.final_s))
wb, ob = m.body('right_wrist').id, m.body('right_object').id; oa = int(m.jnt_qposadr[m.joint('right_object_joint').id])
pcp = [int(m.jnt_qposadr[m.joint(n_).id]) for n_ in ('pc_x', 'pc_y', 'pc_z')]; pcr = [int(m.jnt_qposadr[m.joint(n_).id]) for n_ in ('pc_rx', 'pc_ry', 'pc_rz')]


def pose(q, b):
    d.qpos[:] = q; mujoco.mj_kinematics(m, d); T = np.eye(4); T[:3, :3] = d.xmat[b].reshape(3, 3); T[:3, 3] = d.xpos[b]; return T


if A.hold_from is not None:   # extend SRC's hold to t0: fingers and finger commands frozen, the pipette rigid in the hand (in SRC's frame)
    kh = int(round(A.hold_from*FPS)); Ihold = np.linalg.inv(pose(Q0[kh], wb))@pose(Q0[kh], ob); FQ = [j for f in FING for j in QA[f]]
    an_ = [str(x) for x in r['actuator_names']]; FI = [an_.index(j) for js in FING.values() for j in js]; Cs = r['controls'].astype(float); Cs[kh:k0+1, FI] = Cs[kh, FI]
    for k in range(kh, k0+1):
        Q0[k, FQ] = Q0[kh, FQ]; On = pose(Q0[k], wb)@Ihold; Q0[k, oa:oa+3] = On[:3, 3]; qx = Rot.from_matrix(On[:3, :3]).as_quat()[[3, 0, 1, 2]]
        if qx@Q0[k-1, oa+3:oa+7] < 0: qx = -qx
        Q0[k, oa+3:oa+7] = qx; Q0[k, pcp] = On[:3, 3]; e_ = Rot.from_matrix(On[:3, :3]).as_euler('XYZ'); pv_ = Q0[k-1, pcr]; Q0[k, pcr] = pv_+(e_-pv_+np.pi) % (2*np.pi)-np.pi
    r['controls'] = Cs.astype(r['controls'].dtype); ts_ = r['sim_times'] if 'sim_times' in r else np.arange(len(r['ctrl_sim']))*float(r['sim_dt'])
    cs_ = r['ctrl_sim'].astype(float); sh = (ts_ >= tn[kh]) & (ts_ <= tn[k0]); cs_[np.ix_(sh, FI)] = Cs[kh, FI]; r['ctrl_sim'] = cs_.astype(r['ctrl_sim'].dtype)
Ih = np.linalg.inv(pose(Q0[k0], wb))@pose(Q0[k0], ob); If = np.linalg.inv(pose(Q0[kf], wb))@pose(Q0[kf], ob)   # in-hand poses (wrist frame)
D = If@np.linalg.inv(Ih); rv = Rot.from_matrix(D[:3, :3]).as_rotvec(); th = float(np.linalg.norm(rv)); u = rv/th; tr = D[:3, 3]
c = np.linalg.lstsq(np.eye(3)-D[:3, :3], tr-(tr@u)*u, rcond=None)[0]   # a point on the screw axis (hand frame)


def screw(s):   # in-hand pose at fraction s: rotate s*th about the axis through c, slide s*(tr.u) along it
    R = Rot.from_rotvec(s*th*u).as_matrix(); M = np.eye(4); M[:3, :3] = R; M[:3, 3] = c-R@c+s*(tr@u)*u; return M@Ih


mj = lambda x: (lambda v: v*v*v*(10-15*v+6*v*v))(np.clip(x, 0, 1))
H = {f: Q0[k0, QA[f]] for f in FING}; F = {f: Q0[kf, QA[f]] for f in FING}
O = {}
for f in rest:
    mid = (H[f]+F[f])/2; O[f] = np.array([A.open_pose[0], mid[1], A.open_pose[1], A.open_pose[2]])
Qb = Q0.copy(); ARM = {}
if A.fix_arm is not None:   # right arm: quintic from SRC's state at TA to the IK pose q*, then fixed; the pipette rides in SRC's hold in-hand pose
    from scipy.optimize import least_squares
    ra = [int(m.jnt_qposadr[m.joint(f'R_arm_j{i}').id]) for i in range(1, 8)]; rr = np.array([m.jnt_range[m.joint(f'R_arm_j{i}').id] for i in range(1, 8)])
    ka = int(round(A.fix_arm*FPS)); qa0 = Q0[ka, ra].copy(); p0 = pose(Q0[kf if A.wrist_final else ka], wb)[:3, 3]+[0, 0, A.wrist_lift]; va = (Q0[ka+1, ra]-Q0[ka-1, ra])/(2*dt)
    def res(x):
        q = Q0[ka].copy(); q[ra] = x; W = pose(q, wb); z = (W@If)[:3, 2]; return np.r_[30*z[:2], x-qa0, A.wrist_w*(W[:3, 3]-p0)]
    sol = least_squares(res, qa0, bounds=(rr[:, 0], rr[:, 1])); qs = sol.x
    M3 = np.array([[1., 1, 1], [3, 4, 5], [6, 12, 20]]); sg_ = np.linspace(0, 1, 201)
    Ta = max(1., 1.875*float(np.abs(qs-qa0).max())/A.arm_cap); Ta = float(np.ceil(Ta*10)/10)
    while True:   # quintic x(s) = qa0 + va Ta s + c3 s^3 + c4 s^4 + c5 s^5 (SRC's velocity at TA kept); lengthen until the peak speed <= cap
        cf = np.linalg.solve(M3, np.stack([qs-qa0-va*Ta, -va*Ta, 0*va]))
        vpk = float(np.abs(va*Ta+3*np.outer(sg_**2, cf[0])+4*np.outer(sg_**3, cf[1])+5*np.outer(sg_**4, cf[2])).max())/Ta
        if vpk <= A.arm_cap+1e-6 or Ta > 6: break
        Ta = round(Ta+.1, 1)
    kz = ka+int(round(Ta*FPS))
    if tn[kz] > A.t0-.1: print(f'WARNING: the arm arrives at {tn[kz]:.2f} s, after t0-0.1 = {A.t0-.1:.2f} s')
    for k in range(ka, nf):
        sg = min(1., (tn[k]-tn[ka])/Ta); Qb[k, ra] = qa0+va*Ta*sg+cf[0]*sg**3+cf[1]*sg**4+cf[2]*sg**5 if sg < 1 else qs
    for k in range(ka, k0):   # the pipette in SRC's in-hand pose on the new wrist
        On = pose(Qb[k], wb)@np.linalg.inv(pose(Q0[k], wb))@pose(Q0[k], ob); Qb[k, oa:oa+3] = On[:3, 3]; qx = Rot.from_matrix(On[:3, :3]).as_quat()[[3, 0, 1, 2]]
        if qx@Qb[k-1, oa+3:oa+7] < 0: qx = -qx
        Qb[k, oa+3:oa+7] = qx; Qb[k, pcp] = On[:3, 3]; e_ = Rot.from_matrix(On[:3, :3]).as_euler('XYZ'); pv_ = Qb[k-1, pcr]; Qb[k, pcr] = pv_+(e_-pv_+np.pi) % (2*np.pi)-np.pi
    q_ = Qb[kz].copy(); Wz = pose(q_, wb)
    ARM = {'from_s': A.fix_arm, 'arrive_s': round(float(tn[kz]), 2), 'move_s': Ta, 'joint_change_rad': np.round(qs-qa0, 3).tolist(),
           'wrist_move_mm': round(1000*float(np.linalg.norm(Wz[:3, 3]-pose(Q0[ka], wb)[:3, 3])), 1), 'wrist_off_target_mm': round(1000*float(np.linalg.norm(Wz[:3, 3]-p0)), 1), 'wrist_rot_deg': round(float(np.degrees(Rot.from_matrix(pose(Q0[ka], wb)[:3, :3].T@Wz[:3, :3]).magnitude())), 1),
           'final_tilt_deg': round(float(np.degrees(np.arccos(min(1., abs((Wz@If)[2, 2]))))), 2), 'peak_joint_speed_rad_s': round(float(np.abs(np.diff(Qb[ka:kz+1, ra], axis=0)).max()/dt), 3)}
    print('arm:', ARM, flush=True)
RNG = [m.jnt_range[[jj for jj in range(m.njnt) if m.jnt_qposadr[jj] == j][0]] for f in FING for j in QA[f]]; ALLQ = [j for f in FING for j in QA[f]]
LO, HI = np.array([x[0] for x in RNG]), np.array([x[1] for x in RNG])


def build(P, ks):
    """frames ks of the new qpos for detour parameters P (14): the pipette's in-hand pose gets a bump sin(pi s) x (translation P[0:3], rotation
    vector P[3:6], wrist frame, about the pipette origin); thumb / index joints get sin(pi s) x P[6:10] / P[10:14] added to their straight path"""
    out_ = {}
    if A.seq: return build_seq(P, ks)
    for k in ks:
        s = float(mj((tn[k]-A.t0)/A.dur)); b = np.sin(np.pi*s); q = Qb[k].copy()
        q[QA['thumb']] = H['thumb']+s*(F['thumb']-H['thumb'])+b*P[6:10]; q[QA['index_finger']] = H['index_finger']+s*(F['index_finger']-H['index_finger'])+b*P[10:14]
        for f in rest:   # quadratic Bezier through O at s = open_at (control point solved for that)
            a = A.open_at; P1 = (O[f]-(1-a)**2*H[f]-a*a*F[f])/(2*a*(1-a)); q[QA[f]] = (1-s)**2*H[f]+2*s*(1-s)*P1+s*s*F[f]
        q[ALLQ] = np.clip(q[ALLQ], LO, HI)
        M = screw(s); Bm = np.eye(4); Bm[:3, :3] = Rot.from_rotvec(b*np.asarray(P[3:6])).as_matrix(); Bm[:3, 3] = b*np.asarray(P[0:3])
        Mi = M.copy(); Mi[:3, 3] = M[:3, 3]+Bm[:3, 3]; Mi[:3, :3] = Bm[:3, :3]@M[:3, :3]
        out_[k] = (q, pose(q, wb)@Mi)
    return out_


def build_seq(P, ks):
    """--seq: the three phases (curl / stretch + regrasp / up). Thumb and index: H + (beta s1 + (1-beta) s3)(F - H) + sin(pi s3) P[6:14]
    (the barrel projection, --keep-project, holds them on the barrel until T2 and fades out by T3); the pipette: screw fraction
    seq_rot s1 + (1-seq_rot) s2r with the bump sin(pi s_rot) P[0:6]; middle / ring / pinky: the Bezier in [T1, T2]"""
    T1, T2, T3 = A.seq; out_ = {}; Tr = T1+A.rot_frac*(T2-T1)
    for k in ks:
        t = tn[k]; s1 = float(mj((t-A.t0)/(T1-A.t0))); s2 = float(mj((t-T1)/(T2-T1))); s3 = float(mj((t-T2)/(T3-T2))); s2r = float(mj((t-T1)/(Tr-T1)))
        sr = A.seq_rot*s1+(1-A.seq_rot)*s2r; br = np.sin(np.pi*sr); b3 = np.sin(np.pi*s3); q = Qb[k].copy(); st = A.seq_beta*s1+(1-A.seq_beta)*s3
        q[QA['thumb']] = H['thumb']+st*(F['thumb']-H['thumb'])+b3*P[6:10]; q[QA['index_finger']] = H['index_finger']+st*(F['index_finger']-H['index_finger'])+b3*P[10:14]
        for f in rest:
            a = A.open_at; P1 = (O[f]-(1-a)**2*H[f]-a*a*F[f])/(2*a*(1-a)); q[QA[f]] = (1-s2)**2*H[f]+2*s2*(1-s2)*P1+s2*s2*F[f]
        q[ALLQ] = np.clip(q[ALLQ], LO, HI)
        M = screw(sr); Bm = np.eye(4); Bm[:3, :3] = Rot.from_rotvec(br*np.asarray(P[3:6])).as_matrix(); Bm[:3, 3] = br*np.asarray(P[0:3])
        Mi = M.copy(); Mi[:3, 3] = M[:3, 3]+Bm[:3, 3]; Mi[:3, :3] = Bm[:3, :3]@M[:3, :3]
        out_[k] = (q, pose(q, wb)@Mi)
    return out_


coll = lambda g: bool(m.geom_contype[g] or m.geom_conaffinity[g])
pipb = {m.body(n).id for n in ('right_object', 'pipette_plunger', 'plunger_carrier')}; PG = [g for g in range(m.ngeom) if m.geom_bodyid[g] in pipb and coll(g)]
FG = {f: [g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name.startswith('right_'+f) and coll(g)] for f in FING}; ft = np.zeros(6)
og = np.array([m.geom_pos[g] for g in PG]); oq = [m.geom_quat[g] for g in PG]


def clear(q, On, f, others=None):   # min signed distance (m) of finger f to the pipette placed at On (object geoms moved directly)
    d.qpos[:] = q; d.qpos[oa:oa+3] = On[:3, 3]; d.qpos[oa+3:oa+7] = Rot.from_matrix(On[:3, :3]).as_quat()[[3, 0, 1, 2]]; mujoco.mj_kinematics(m, d)
    best = .01
    for g1 in FG[f]:
        for g2 in (others or PG):
            if np.linalg.norm(d.geom_xpos[g1]-d.geom_xpos[g2])-m.geom_rbound[g1]-m.geom_rbound[g2] > best: continue
            best = min(best, mujoco.mj_geomDistance(m, d, g1, g2, best, ft))
    return best


KW = list(range(k0, k1+1))


def cost(P):
    fr = build(P, KW[::2]); c_ = 0.
    for k, (q, On) in fr.items():
        for f in FING: c_ += max(0., -clear(q, On, f)*1000-A.tol_mm)**2
        c_ += max(0., -clear(q, On, 'thumb', FG['index_finger'])*1000)**2
        if A.seq is None or tn[k] <= A.keep_until:   # (--seq: the kept fingers leave the barrel after T2)
            for f in A.keep: c_ += A.keep_w*max(0., clear(q, On, f)*1000-A.keep_mm)**2
    return c_+.5*(np.sum((np.asarray(P[:3])/.01)**2)+np.sum((np.asarray(P[3:6])/.2)**2)+np.sum((np.asarray(P[6:])/.3)**2))


P = np.zeros(14) if A.params is None else np.array(A.params)
if A.opt:
    rng_ = np.random.default_rng(A.seed); mu, sd = P.copy(), np.r_[[.015]*3, [.25]*3, [.35]*8]; best = (cost(mu), mu)
    print('CEM: start cost', round(best[0], 1), flush=True)
    for it in range(A.opt):
        X = mu+sd*rng_.standard_normal((48, 14)); X[0] = best[1]; cs_ = np.array([cost(x) for x in X]); el = X[np.argsort(cs_)[:8]]
        if cs_.min() < best[0]: best = (float(cs_.min()), X[int(np.argmin(cs_))])
        mu, sd = .3*mu+.7*el.mean(0), np.maximum(.3*sd+.7*el.std(0), np.r_[[.002]*3, [.02]*3, [.03]*8])
        if it % 5 == 0 or it == A.opt-1: print(f'  it {it} best {best[0]:.1f}', flush=True)
    P = best[1]
Qn = Qb.copy(); kend = k1+1 if A.static else kf; fr = build(P, range(k0, kend))
if A.keep and A.keep_project is not None:   # (11-19 b) contact projection of the kept fingers; corrections fade to 0 at the window ends
    from scipy.ndimage import gaussian_filter1d
    tg = A.keep_project/1000; KJ = {f: QA[f] for f in A.keep}
    BAR = [g for g in PG if m.geom_bodyid[g] == ob]   # the pipette body only: the plunger / cap is where the thumb ENDS, not what it pinches

    def proj(q, On, f, it=6):
        for _ in range(it):
            g = clear(q, On, f, BAR)
            if abs(g-tg) < 1e-4: break
            J = np.zeros(4)
            for j in range(4):
                q2 = q.copy(); q2[KJ[f][j]] += 1e-3; J[j] = (clear(q2, On, f, BAR)-g)/1e-3
            if not np.isfinite(J).all() or J@J < 1e-8: break
            q[KJ[f]] = np.clip(q[KJ[f]]-(g-tg)*J/(J@J+1e-4), LO[[ALLQ.index(x) for x in KJ[f]]], HI[[ALLQ.index(x) for x in KJ[f]]])
        return q
    ks_ = list(range(k0, k1+1)); ku = int(round((A.keep_until if A.keep_until is not None else A.t0+A.dur)*FPS)); kk = np.array(ks_)
    env_ = np.minimum(np.clip((kk-k0)/max(1., A.keep_ramp_s*FPS), 0, 1), np.where(kk <= ku, 1., 1-mj((kk-ku)/max(1, k1-ku))))   # 50 ms ramp in, full to keep-until, min-jerk out by t0+dur
    for rnd in range(3):
        dq = {f: np.zeros((len(ks_), 4)) for f in A.keep}
        for i, k in enumerate(ks_):
            q, On = fr[k]
            for f in A.keep: q1 = proj(q.copy(), On, f); dq[f][i] = q1[KJ[f]]-q[KJ[f]]
        iu = min(len(ks_)-1, max(0, ku-k0))
        for f in A.keep:
            dq[f][iu+1:] = dq[f][iu]   # after keep-until: the correction at keep-until, faded out (no chasing a receding barrel)
            sm = gaussian_filter1d(dq[f], 1.5 if rnd < 2 else .7, axis=0, mode='nearest')*env_[:, None]
            for i, k in enumerate(ks_): fr[k][0][KJ[f]] += sm[i]
    for k in ks_:
        q, On = fr[k]
        if clear(q, On, 'thumb', FG['index_finger']) < -.0005: print(f'WARNING: thumb into the index at {tn[k]:.2f} s')
for k in range(k0, kend):
    q, On = fr[k]; Qn[k] = q
    Qn[k, oa:oa+3] = On[:3, 3]; qx = Rot.from_matrix(On[:3, :3]).as_quat()[[3, 0, 1, 2]]
    if qx@Qn[k-1, oa+3:oa+7] < 0: qx = -qx
    Qn[k, oa+3:oa+7] = qx; Qn[k, pcp] = On[:3, 3]; e_ = Rot.from_matrix(On[:3, :3]).as_euler('XYZ'); pv_ = Qn[k-1, pcr]
    Qn[k, pcr] = pv_+(e_-pv_+np.pi) % (2*np.pi)-np.pi
# the joint into SRC at final-s: object quaternion sign and carrier Euler branch continuous with SRC
if A.static:   # everything held after the regrasp; the plunger at its t0 depth (11-20: with --seq the window reaches SRC's press at 15.3-16 s)
    Qn[kend:] = Qn[kend-1]; plq = int(m.jnt_qposadr[m.joint('pipette_plunger').id]); Qn[k0:, plq] = Q0[k0, plq]
else: assert np.abs(Qn[kf-1, oa:oa+3]-Q0[kf, oa:oa+3]).max() < .01, 'pipette position jump at final-s'
out = dict(r); out['qpos_ref'] = Qn.astype(r['qpos_ref'].dtype); out['qvel_ref'] = BK.qvel_from_qpos(m, Qn, dt)
an = [str(x) for x in r['actuator_names']]; C0 = r['controls'].astype(float); C = C0.copy(); win = np.arange(k0, kf)
for f in FING:
    for jn, qa in zip(FING[f], QA[f]):
        i = an.index(jn); off = C0[:, i]-Q0[:, qa]; w = mj((tn[win]-A.t0)/A.dur)
        C[win, i] = Qn[win, qa]+(1-w)*off[k0]+w*off[kf]
if A.fix_arm is not None:
    for jn in [f'R_arm_j{i}' for i in range(1, 8)]: i = an.index(jn); C[ka:, i] = Qn[ka:, int(m.jnt_qposadr[m.joint(jn).id])]
if A.static: C[kend:] = C[kend-1]
out['controls'] = C.astype(r['controls'].dtype)
ts = r['sim_times'] if 'sim_times' in r else np.arange(len(r['ctrl_sim']))*float(r['sim_dt']); cs = r['ctrl_sim'].astype(float).copy()
sw = (ts >= tn[k0]) & (ts < tn[kf]); fi = [an.index(j) for js in FING.values() for j in js]
for i in fi: cs[sw, i] = np.interp(ts[sw], tn, C[:, i])
if A.fix_arm is not None:
    # both arms, ALL times: the raw 100 Hz command (as tracker/fixed_arm_regrasp.py); SRC's verbatim (compensated) arm columns are dropped and
    # rl/bake_arm_comp.py re-applies the compensation to the whole arm command
    for jn in [f'{s_}_arm_j{i}' for s_ in 'RL' for i in range(1, 8)]: i = an.index(jn); cs[:, i] = np.interp(ts, tn, C[:, i])
    out['ctrl_sim_verbatim'] = np.array(False); out.pop('arm_lag_comp', None); tj.pop('arm_lag_comp', None)
if A.static: cs[ts >= tn[kend-1]] = C[kend-1]
out['ctrl_sim'] = cs.astype(r['ctrl_sim'].dtype)
if A.dst.exists(): shutil.rmtree(A.dst)
shutil.copytree(A.src, A.dst, ignore=shutil.ignore_patterns('valid_starts*', 'audit*', 'regrasp_report.json'))
np.savez_compressed(A.dst/'reference.npz', **out)
wt = dict(np.load(A.src/'wrist_targets.npz'))
if 'pipette' in wt and len(wt['pipette']) == nf: wt['pipette'] = np.stack([pose(Qn[k], ob) for k in range(nf)])
np.savez_compressed(A.dst/'wrist_targets.npz', **wt)
# report: finger-pipette penetration and pipette tilt
pen = {f: [] for f in FING}; pen['thumb|index'] = []
for k in range(k0-10, k1+30):
    On = pose(Qn[k], ob)
    for f in FING: pen[f].append(clear(Qn[k], On, f))
    pen['thumb|index'].append(clear(Qn[k], On, 'thumb', FG['index_finger']))
rep = {f: {'min_mm': round(1000*min(v), 1), 'at_s': round(tn[k0-10+int(np.argmin(v))], 2), 'frames_below_-2mm': int(sum(x < -.002 for x in v))} for f, v in pen.items()}
hb = set()
for b in range(m.nbody):
    x = b
    while x > 0:
        if x == wb or x in pipb: hb.add(b); break
        x = int(m.body_parentid[x])
HG = [g for g in range(m.ngeom) if coll(g) and m.geom_bodyid[g] in hb]; WG = [g for g in range(m.ngeom) if coll(g) and m.geom_bodyid[g] == 0]


def world_clear(q):
    d.qpos[:] = q; mujoco.mj_kinematics(m, d); best = .1
    for g1 in HG:
        for g2 in WG:
            if np.linalg.norm(d.geom_xpos[g1]-d.geom_xpos[g2])-m.geom_rbound[g1]-m.geom_rbound[g2] > best: continue
            best = min(best, mujoco.mj_geomDistance(m, d, g1, g2, best, ft))
    return best


kc = range(int(round(min(A.t0, A.fix_arm or A.t0)*FPS)), nf, 5); wc = [world_clear(Qn[k]) for k in kc]
rep['hand_pipette_vs_table'] = {'min_mm': round(1000*min(wc), 1), 'at_s': round(float(tn[list(kc)[int(np.argmin(wc))]]), 2)}
tilt = {str(round(t, 1)): round(float(np.degrees(np.arccos(min(1., abs(pose(Qn[int(round(t*FPS))], ob)[2, 2]))))), 1) for t in np.arange(min(A.t0, A.fix_arm or A.t0), tn[-1], .5)}
spd = {f: round(float(np.abs(np.diff(Qn[k0:k1+1][:, QA[f]], axis=0)).max()/dt), 1) for f in FING}
tj['quick_regrasp'] = {'from': str(A.src), 't0_s': A.t0, 'dur_s': A.dur, 'final_s': A.final_s, 'open_pose': A.open_pose, 'open_at': A.open_at,
    'detour_params': [round(float(x), 4) for x in P], 'in_hand_rot_deg': round(float(np.degrees(th)), 1), 'slide_mm': round(1000*float(tr@u), 1), 'penetration': rep, 'pipette_tilt_deg': tilt,
    'peak_finger_joint_speed_rad_s': spd, 'keep': {'fingers': A.keep, 'max_gap_mm': A.keep_mm, 'gap_max_mm': {f: round(1000*max(pen[f][10:10+k1-k0+1]), 1) for f in A.keep}}, 'fix_arm': ARM, 'static_after_regrasp': bool(A.static), 'seq': {'T1_T2_T3': A.seq, 'beta': A.seq_beta, 'rot_in_curl': A.seq_rot, 'rot_frac': A.rot_frac} if A.seq else None,
    'note': '(11-19) kinematic; with fix_arm the right-arm command is non-verbatim (rl/bake_arm_comp.py); rebuild contact_ref (tracker/build_kin_contact_ref.py) and valid starts (rl/audit_starts.py) before training'}
tj['mode'] = tj.get('mode', '')+'; (11-19) quick regrasp at %.1f s: all fingers at once in %.2f s, pipette screwed to the final in-hand pose (tracker/quick_regrasp.py)' % (A.t0, A.dur)
if A.seq: tj['mode'] += '; (11-20) SEQUENTIAL: thumb + index curl %.2f-%.2f s, middle / ring / pinky stretch + regrasp %.2f-%.2f s, thumb + index up to the cap / hook %.2f-%.2f s' % (A.t0, *A.seq[:1], *A.seq[:2], *A.seq[1:])
(A.dst/'task.json').write_text(json.dumps(tj, indent=1, default=float)+'\n')
print(A.dst, json.dumps({k: tj['quick_regrasp'][k] for k in ('in_hand_rot_deg', 'slide_mm', 'penetration', 'pipette_tilt_deg', 'peak_finger_joint_speed_rad_s', 'fix_arm')}))
