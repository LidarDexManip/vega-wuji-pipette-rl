"""(11-14) Grasp synthesis for picking the pipette up from the flat table (tracker/build_pickup_task.py). Layer: TASK EXPORT helper.

The retargeted demo had no table: at the lift its fingers are under the lying pipette, 2 cm inside the table; lifted off the table, the hand
no longer holds anything (only the middle finger touches, the thumb rests near the top; zero residual and a commanded squeeze both leave the
pipette on the table). Here one grasp for the lying pipette is solved: wrist pose (6) + the 20 right-hand joints, starting from the demo's
hand at its grasp frame, minimising
  contact   thumb, index, middle, ring distal links on the pipette surface (signed distance -> -contact_mm)
  below     each contact point below the pipette's axis height by >= below_mm (an upward / wrapping component, not pressing it down)
  oppose    thumb contact on the near (robot) side of the axis, the finger contacts on the far side (>= side_mm from the vertical axial plane)
  table     every hand collision geom >= table_mm above the table
  pen       no hand geom deeper than pen_mm into the pipette
  reg       wrist position / rotation and joint change from the demo (small)
with L-BFGS-B (numerical gradients, joint limits as bounds) from a few wrist-height starts. lift_test() then checks the grasp in physics: the
arm kinematic along hover -> descend -> close -> lift -> hold, the fingers on their servos (command = grasp + squeeze along the contact
normals), the pipette free.
"""
import math
import numpy as np, mujoco
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation as Rot

FING = ('thumb', 'index', 'middle', 'ring', 'pinky')
W = dict(contact=1., below=1., oppose=1., table=30., pen=10., reg_pos=.02, reg_rot=.02, reg_q=.002)


def pair_pipette_geoms(m):
    pp = {int(m.pair_geom1[i]) for i in range(m.npair)} | {int(m.pair_geom2[i]) for i in range(m.npair)}
    return [g for g in range(m.ngeom) if m.body(int(m.geom_bodyid[g])).name in ('right_object', 'pipette_plunger') and g in pp]


def finger_geoms(m):
    G = {f: [g for g in range(m.ngeom) if (m.geom(g).name or '').startswith(f'collision_hand_right_{f}_')] for f in FING}
    G['palm'] = [g for g in range(m.ngeom) if (m.geom(g).name or '').startswith('collision_hand_right_palm')]
    return G


def distal(m, G, f):
    """the finger's distal (tip) collision geoms"""
    return [g for g in G[f] if m.body(int(m.geom_bodyid[g])).name.endswith(('distal', 'tip'))] or G[f][-1:]


class GraspProblem:
    """wrist as a free floating frame: the hand bodies are placed by setting the right arm qpos via IK is too slow, so the wrist pose is
    applied directly to the hand subtree (right_wrist's parent is the arm flange): x = [dp (3, m), drot (3, rotvec), q (20)]"""
    def __init__(s, m, Q0, P, z_table, names, cfg):
        s.m, s.cfg = m, cfg; s.d = mujoco.MjData(m); s.Q0 = Q0.copy(); s.P = P; s.zt = z_table
        s.jq = np.array([int(m.jnt_qposadr[m.joint(n).id]) for n in names]); s.lo = np.array([m.jnt_range[m.joint(n).id][0] for n in names])
        s.hi = np.array([m.jnt_range[m.joint(n).id][1] for n in names]); s.q0 = Q0[s.jq].copy()
        s.G = finger_geoms(m); s.pg = pair_pipette_geoms(m); s.tb = [m.geom('furn_table_0').id]
        s.hand = [g for f in s.G for g in s.G[f]]; s.tip = {f: distal(m, s.G, f) for f in FING}
        a_ = int(m.jnt_qposadr[m.joint('right_object_joint').id]); s.Q0[a_:a_+3] = P[:3, 3]; s.Q0[a_+3:a_+7] = Rot.from_matrix(P[:3, :3]).as_quat(scalar_first=True)   # the pipette at P
        s.wb = m.body('right_wrist').id; s.d.qpos[:] = s.Q0; mujoco.mj_kinematics(m, s.d)
        s.W0 = np.eye(4); s.W0[:3, :3] = s.d.xmat[s.wb].reshape(3, 3); s.W0[:3, 3] = s.d.xpos[s.wb]
        ax = P[:3, 2]; s.ax = ax/np.linalg.norm(ax); s.O = P[:3, 3]
        h = np.cross(s.ax, [0, 0, 1.]); h /= np.linalg.norm(h)
        s.h = h if h[0] > 0 else -h                                     # horizontal, perpendicular to the axis, towards the robot (+x)

    def wrist(s, x):
        T = s.W0.copy(); T[:3, 3] = s.W0[:3, 3]+x[:3]; T[:3, :3] = Rot.from_rotvec(x[3:6]).as_matrix()@s.W0[:3, :3]; return T

    def place(s, x):
        """hand bodies at the wrist pose x[:6] with joints x[6:]: kinematics with the arm at Q0, then the right_wrist subtree moved rigidly"""
        d = s.d; d.qpos[:] = s.Q0; d.qpos[s.jq] = x[6:]; mujoco.mj_kinematics(s.m, d)
        T = s.wrist(x)@np.linalg.inv(s.W0)
        for g in s.hand:
            d.geom_xpos[g] = T[:3, :3]@d.geom_xpos[g]+T[:3, 3]; d.geom_xmat[g] = (T[:3, :3]@d.geom_xmat[g].reshape(3, 3)).ravel()

    def terms(s, x):
        s.place(x); c = s.cfg; d = s.d; m = s.m; e = {}; ft = np.zeros(6)
        con = bel = opp = 0.
        for f in ('thumb', 'index', 'middle', 'ring'):
            best = (1., None)
            for g1 in s.tip[f]:
                for g2 in s.pg:
                    dd = mujoco.mj_geomDistance(m, d, g1, g2, .05, ft)
                    if dd < best[0]: best = (dd, ft[3:].copy())
            dd, cp = best; con += ((dd+c['contact_mm']*1e-3)/.003)**2
            if cp is None: continue
            v = cp-s.O; z_rel = v[2]; bel += max(0., (z_rel+c['below_mm']*1e-3)/.003)**2      # contact below the axis height
            side = v@s.h; want = 1. if f == 'thumb' else -1.; opp += max(0., (c['side_mm']*1e-3-want*side)/.003)**2
        e['contact'], e['below'], e['oppose'] = con, bel, opp
        tab = pen = 0.
        for g in s.hand:
            dt = mujoco.mj_geomDistance(m, d, g, s.tb[0], .02, None); tab += max(0., (c['table_mm']*1e-3-dt)/.002)**2
            for g2 in s.pg:
                dp = mujoco.mj_geomDistance(m, d, g, g2, .005, None); pen += max(0., (-c['pen_mm']*1e-3-dp)/.002)**2
        e['table'], e['pen'] = tab, pen
        e['reg_pos'] = (np.linalg.norm(x[:3])/.01)**2; e['reg_rot'] = (np.linalg.norm(x[3:6])/.1)**2; e['reg_q'] = (np.linalg.norm(x[6:]-s.q0)/.1)**2
        return e

    def f(s, x): e = s.terms(x); return sum(W[k]*v for k, v in e.items())

    def solve(s, starts_dz=(0., .01, .02), iters=150):
        best = None
        for dz in starts_dz:
            x0 = np.r_[0, 0, dz, 0, 0, 0, s.q0]; bnd = [(-.05, .05)]*3+[(-.6, .6)]*3+list(zip(s.lo, s.hi))
            res = minimize(s.f, x0, method='L-BFGS-B', bounds=bnd, options=dict(maxiter=iters, eps=1e-4))
            if best is None or res.fun < best.fun: best = res
        return best.x, best.fun, s.terms(best.x)


def report(gp, x):
    gp.place(x); d, m = gp.d, gp.m; out = {}
    for f in FING+('palm',):
        dp = min(mujoco.mj_geomDistance(m, d, g, g2, .05, None) for g in gp.G[f] for g2 in gp.pg)
        dt = min(mujoco.mj_geomDistance(m, d, g, gp.tb[0], .05, None) for g in gp.G[f]); out[f] = (round(dp*1e3, 1), round(dt*1e3, 1))
    return out


PADS = {'thumb': 'right_thumb_tip_sensor_frame', 'index': 'right_index_finger_tip_sensor_frame', 'middle': 'right_middle_finger_tip_sensor_frame',
        'ring': 'right_ring_finger_tip_sensor_frame', 'pinky': 'right_pinky_tip_sensor_frame'}


def surface_point(m, P, pg, axial, side_dir, z_world, reach=.08):
    """point on the pipette's hand-collision hull at height z_world on the side side_dir (unit, horizontal), at the axial position `axial`
    (m along the pipette axis from its frame origin): a horizontal ray from outside towards the axis, against the pair geoms only"""
    d = mujoco.MjData(m); a = int(m.jnt_qposadr[m.joint('right_object_joint').id]); d.qpos[:] = m.qpos0
    d.qpos[a:a+3] = P[:3, 3]; d.qpos[a+3:a+7] = Rot.from_matrix(P[:3, :3]).as_quat(scalar_first=True); mujoco.mj_kinematics(m, d)
    c = P[:3, 3]+axial*P[:3, 2]; c[2] = z_world; start = c+reach*side_dir; best = None
    for g in pg:
        dist = mujoco.mj_rayMesh(m, d, g, start, -side_dir) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH else -1
        if dist >= 0 and (best is None or dist < best): best = dist
    return None if best is None else start-best*side_dir


class PinchIK:
    """wrist pose (6) + 20 joints so that the pads of `targets` {finger: world point} sit on their points; hand >= table_mm above the table,
    no hand geom deeper than pen_mm in the pipette, joints near the demo's (reg)"""
    def __init__(s, gp, targets, table_mm=2., pen_mm=1., reg_q=.3, reg_p=.05, reg_r=.5):
        s.gp, s.tg = gp, targets; s.table, s.pen, s.rq, s.rp, s.rr = table_mm*1e-3, pen_mm*1e-3, reg_q, reg_p, reg_r
        s.pad = {f: gp.m.body(PADS[f]).id for f in targets}

    def res(s, x):
        gp = s.gp; gp.place(x); d, m = gp.d, gp.m; T = gp.wrist(x)@np.linalg.inv(gp.W0); out = []
        for f, p in s.tg.items(): out += list(((T[:3, :3]@d.xpos[s.pad[f]]+T[:3, 3])-p)/.001)
        for g in gp.hand:
            dt = mujoco.mj_geomDistance(m, d, g, gp.tb[0], .02, None); out.append(max(0., s.table-dt)/.0005)
            dp = min(mujoco.mj_geomDistance(m, d, g, g2, .01, None) for g2 in gp.pg); out.append(max(0., -s.pen-dp)/.0005)
        out += list((x[6:]-gp.q0)/s.rq); out += list(x[:3]/s.rp); out += list(x[3:6]/s.rr)
        return np.array(out)

    def solve(s, x0=None, max_nfev=6000):
        from scipy.optimize import least_squares
        gp = s.gp; x0 = np.r_[np.zeros(6), gp.q0] if x0 is None else x0
        lo = np.r_[[-.08]*3, [-1.2]*3, gp.lo]; hi = np.r_[[.08]*3, [1.2]*3, gp.hi]
        r_ = least_squares(s.res, np.clip(x0, lo+1e-6, hi-1e-6), bounds=(lo, hi), method='trf', diff_step=1e-4, max_nfev=max_nfev)
        return r_.x, r_


def pad_report(ik, x):
    gp = ik.gp; gp.place(x); d = gp.d; T = gp.wrist(x)@np.linalg.inv(gp.W0)
    return {f: round(float(np.linalg.norm((T[:3, :3]@d.xpos[ik.pad[f]]+T[:3, 3])-p))*1e3, 1) for f, p in ik.tg.items()}


BODY = dict(cx=-.00775, a=.0115, b=.0127)   # main body hull (right_object_25) cross-section in the pipette frame: centre x, half-width x, half-height y


def body_contact(P, axial, side, dz, pad_off=.002):
    """pad target on the lying pipette's main body: at `axial` (m along its axis from the frame origin), on side `side` (+1 towards the robot),
    dz below / above the body's axis (m), pad_off outside the surface (elliptic cross-section BODY)"""
    ax = P[:3, 2]; c = P[:3, 3]+BODY['cx']*P[:3, 0]+axial*ax; h = np.cross(ax, [0, 0, 1.]); h /= np.linalg.norm(h); h = h if h[0] > 0 else -h
    off = BODY['a']*math.sqrt(max(0., 1-(dz/BODY['b'])**2)); return c+side*h*(off+pad_off)+np.array([0, 0, dz])


def contact_residuals(gp, x, fingers=('thumb', 'index', 'middle'), below=.003, side=.004, table=.0015, pen=.0015, rq=.5, rp=.08, rr=.8, palm=None, forearm_up_deg=None):
    """least-squares form of GraspProblem: any part of each finger's distal link touching the pipette (signed distance -> -1 mm), the
    contact point >= `below` under the body axis, on the right side (thumb near, fingers far), table / penetration / regularisation"""
    gp.place(x); d, m = gp.d, gp.m; out = []; ft = np.zeros(6)
    ax = gp.P[:3, 2]; c0 = gp.P[:3, 3]+BODY['cx']*gp.P[:3, 0]
    for f in fingers:
        bd = (1., None)
        for g1 in gp.tip[f]:
            for g2 in gp.pg:
                dd = mujoco.mj_geomDistance(m, d, g1, g2, .06, ft)
                if dd < bd[0]: bd = (dd, ft[3:].copy())
        dd, cp = bd; out.append((dd+.001)/.001)
        if cp is None: out += [10., 10.]; continue
        v = cp-c0; v = v-(v@ax)*ax; out.append(max(0., v[2]+below)/.001); want = 1. if f == 'thumb' else -1.; out.append(max(0., side-want*(v@gp.h))/.001)
    if forearm_up_deg is not None:   # the wrist +z (towards the forearm) at least this much above horizontal: keeps the forearm off the table
        Wz = gp.wrist(x)[:3, 2]; out.append(max(0., math.sin(math.radians(forearm_up_deg))-Wz[2])/.02)
    if palm is not None:   # (palm on top of the body: the squeeze pushes the pipette up into it)
        dpl = min(mujoco.mj_geomDistance(m, d, g, g2, .06, None) for g in gp.G['palm'] for g2 in gp.pg); out.append((dpl-palm)/.001)
    for g in gp.hand:
        dt = mujoco.mj_geomDistance(m, d, g, gp.tb[0], .02, None); out.append(max(0., table-dt)/.0005)
        dp = min(mujoco.mj_geomDistance(m, d, g, g2, .01, None) for g2 in gp.pg); out.append(max(0., -pen-dp)/.0005)
    out += list((x[6:]-gp.q0)/rq); out += list(x[:3]/rp); out += list(x[3:6]/rr)
    return np.array(out)


def solve_contact(gp, starts, max_nfev=4000, **kw):
    from scipy.optimize import least_squares
    lo = np.r_[[-.08]*3, [-1.2]*3, gp.lo]; hi = np.r_[[.08]*3, [1.2]*3, gp.hi]; best = None
    for x0 in starts:
        r_ = least_squares(lambda x: contact_residuals(gp, x, **kw), np.clip(x0, lo+1e-6, hi-1e-6), bounds=(lo, hi), method='trf', diff_step=1e-4, max_nfev=max_nfev)
        if best is None or r_.cost < best.cost: best = r_
    return best.x, best
