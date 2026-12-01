"""(11-16) Power-grip synthesis for the pickup task's final hold (user: by the end every finger but the thumb presses on the pipette, with the
distal, middle AND proximal pads of index / middle / ring / pinky, the pipette touches the palm, the fingers go fully around it, the hook rests
on the index, the thumb on the plunger). Layer: TASK EXPORT helper (output = --final-rel file of tracker/pickup_regrasp.py).

Unknowns: the pipette pose in the wrist frame (6: translation, rotation vector about an initial relation) + the 20 right-hand joints.
Least squares (scipy trf, numerical Jacobian, joint limits as bounds) on
  pads      index / middle / ring / pinky: proximal (_0), middle (_1), distal (_4) link each touching the pipette HANDLE hull (signed distance
            -> -pad_mm), the contact on the segment's palmar side (+y of the link frame)
  palm      palm link touching the body (-> -pad_mm)
  hook      the hook (finger rest) resting on the index (distance -> 0), the index contact below the hook along the pipette axis
  thumb     thumb distal link on the plunger cap (-> -0.5 mm), the contact on the cap's top (within cap_mm of the cap site along the axis)
  pen       intended contacts (pads, palm on the body, thumb distal on the cap) no deeper than pad_mm + 0.3, every other hand link >= clear_mm
            from every pipette geom (the hand-pipette contacts are near-rigid: solimp 0.998, 1 mm overlap = ~100 N), any two fingers >= ff_clear_mm apart (physics: touching fingers push each other off)
  reg       abduction near 0 (fingers parallel, at right angles to the pipette)
The pipette is posed by its free joint and the plunger copy joints (pc_*), like the reference builder does.

hold_test(): physics check of a grip: wrist / arm kinematic, fingers on their servos (command = grip + squeeze on the flexion joints),
pipette free, GRAVITY along -pipette axis (= the pipette upright, whatever the wrist pose is), optional sinusoidal wrist shake via a gravity
wobble; reports the drift of the pipette in the hand and the contact force per finger link.

  python tracker/pickup_power_grip.py TASK OUT.npz [--init REL.npz] [--pad-mm 0.7]
"""
import argparse, json, math, sys
from pathlib import Path
import numpy as np, mujoco
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot

HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE)]
import pickup_grasp as PG

FOUR = ('index', 'middle', 'ring', 'pinky'); SEGS = (('proximal', '_0'), ('middle', '_1'), ('distal', '_4'))
HANDLE = ('right_object_25', 'right_object_furn_0')   # the handle hull (z -24 .. 104 mm, 23 x 25 mm section)
HOOK = ('right_object_26', 'right_object_27', 'right_object_28', 'right_object_29', 'right_object_30', 'right_object_31', 'right_object_32',
        'right_object_33', 'right_object_35', 'right_object_39')

ARM_ARMATURE = 20.


class Grip:
    def __init__(s, m, Q0, names, rel0, pad_mm=.7, pen_mm=1.5, ff_clear_mm=.5, cap_mm=4., w_abd=.3, clear_mm=.3, flex_headroom=0., thumb_top=False, perp_w=0., drop=(), like_mid=0., hook_gap=None, hook_pip_w=0., hook_pip_off=0.):
        s.m, s.d = m, mujoco.MjData(m); s.Q0 = Q0.copy(); s.names = names; s.rel0 = rel0.copy()
        s.jq = np.array([int(m.jnt_qposadr[m.joint(n).id]) for n in names]); s.lo = np.array([m.jnt_range[m.joint(n).id][0] for n in names])
        s.hi = np.array([m.jnt_range[m.joint(n).id][1] for n in names]); s.abd = np.array([n.endswith('_abd') and 'thumb' not in n for n in names])
        flex = np.array([n.endswith(('mcp_flex', '_pip', '_dip')) and 'thumb' not in n for n in names]); s.lo = np.where(flex, np.maximum(s.lo, 0.), s.lo)   # no hyperextension
        s.hi = np.where(flex, s.hi-flex_headroom, s.hi); s.thumb_top = thumb_top; s.perp_w = perp_w; s.drop = set(drop); s.like_mid = like_mid; s.hook_gap = hook_gap; s.hook_pip_w = hook_pip_w; s.hook_pip_off = hook_pip_off; s._hookc = None   # hook_pip: hook direction (about the pipette axis) toward the mean PIP-joint direction of index..pinky   # like_mid: index joints ~ middle finger's (weight); hook_gap: hook within this (m) of the index, contact not required   # drop: pads ('pinky_0', ...) left out of the contact objective (still allowed to touch)   # perp_w > 0: pipette axis at 90 deg to the hand long axis (wrist -> middle MCP), 1 unit per 0.01 of cos * perp_w   # headroom: the COMMAND (same range) has to go past q to press (kp 2 Nm/rad)
        s.pad, s.pen, s.ffc, s.cap, s.wabd = pad_mm*1e-3, pen_mm*1e-3, ff_clear_mm*1e-3, cap_mm*1e-3, w_abd
        G = PG.finger_geoms(m); s.G = G; s.hand = [g for f in G for g in G[f]]
        nm = lambda g: m.geom(g).name or ''
        s.seg = {(f, sn): [g for g in G[f] if nm(g).endswith(suf)][0] for f in FOUR for sn, suf in SEGS}
        s.thumb_d = [g for g in G['thumb'] if nm(g).endswith('_4')][0]
        pg = PG.pair_pipette_geoms(m); s.pl = m.body('pipette_plunger').id; s.ob = m.body('right_object').id
        s.body = [g for g in pg if m.geom_bodyid[g] == s.ob]; s.pip = pg; s.cap_g = [m.geom('right_object_plunger_47').id]
        s.handle = [g for g in pg if nm(g) in HANDLE]; s.idx = set(G['index'])
        s.hook = [m.geom(n).id for n in HOOK if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n) >= 0]; s.cap_site = m.site('right_object_cap').id   # (11-21) skip names missing from the model (the ejector flange right_object_39 is removed in v21te / v21tr)
        s.wb = m.body('right_wrist').id; s.ao = int(m.jnt_qposadr[m.joint('right_object_joint').id])
        s.pc = [int(m.jnt_qposadr[m.joint(n).id]) for n in ('pc_x', 'pc_y', 'pc_z', 'pc_rx', 'pc_ry', 'pc_rz')]
        s.ffpairs = [(g1, g2) for i, f1 in enumerate(('thumb',)+FOUR) for f2 in (('thumb',)+FOUR)[i+1:] for g1 in G[f1] for g2 in G[f2]]
        s.ft = np.zeros(6); s.clear = clear_mm*1e-3; s.palm = set(G['palm']); s.hookset = set(s.hook)
        s.pads = set(s.seg.values()) | set(G['palm']) | {g for f in FOUR for g in G[f] if nm(g).endswith('_2')}   # (+ the MCP knuckles may touch)

    def rel(s, x): T = s.rel0.copy(); T[:3, 3] = s.rel0[:3, 3]+x[:3]; T[:3, :3] = Rot.from_rotvec(x[3:6]).as_matrix()@s.rel0[:3, :3]; return T

    def pose(s, x, q=None):
        """hand joints x[6:] (or q), pipette at W @ rel(x); returns the pipette pose P"""
        d, m = s.d, s.m; d.qpos[:] = s.Q0; d.qpos[s.jq] = x[6:] if q is None else q; mujoco.mj_kinematics(m, d)
        W = np.eye(4); W[:3, :3] = d.xmat[s.wb].reshape(3, 3); W[:3, 3] = d.xpos[s.wb]; P = W@s.rel(x)
        set_pipette(m, d.qpos, P, s.ao, s.pc); mujoco.mj_kinematics(m, d); return P

    def dist(s, g1, gs, dmax=.03):
        best = (dmax, None, None)
        for g2 in gs:
            dd = mujoco.mj_geomDistance(s.m, s.d, g1, g2, dmax, s.ft)
            if dd < best[0]: best = (dd, s.ft[:3].copy(), s.ft[3:].copy())
        return best

    def res(s, x, detail=False):
        P = s.pose(x); d, m = s.d, s.m; ax = P[:3, 2]; out = []; info = {}
        for f in FOUR:
            for sn, suf in SEGS:
                if f'{f}_{suf[-1]}' in s.drop: continue
                g = s.seg[(f, sn)]; dd, p1, _ = s.dist(g, s.handle); out.append((dd+s.pad)/.001)   # (the handle hull only: the hook tip is not a pad contact)
                if p1 is None: out.append(10.); info[f'{f}_{sn}'] = None; continue
                b = int(m.geom_bodyid[g]); yax = d.xmat[b].reshape(3, 3)[:, 1]; side = (p1-d.xpos[b])@yax
                if 'side' not in s.drop: out.append(max(0., .002-side)/.001)
                info[f'{f}_{sn}'] = (round(dd*1e3, 2), round(side*1e3, 1))
        dd, _, _ = min((s.dist(g, s.body) for g in s.G['palm']), key=lambda t: t[0]); info['palm'] = round(dd*1e3, 2)
        if 'palm_0' not in s.drop: out.append((dd+s.pad)/.001)
        bh = (1., None, None)
        for g in (s.seg[('index', 'proximal')], s.seg[('index', 'middle')], s.seg[('index', 'distal')]):
            r_ = s.dist(g, s.hook)
            if r_[0] < bh[0]: bh = r_
        if 'hook' not in s.drop: out.append((bh[0]-.0001)/.001)   # resting on the index: the separation direction (index -> hook) along the pipette axis (the hook carries the weight)
        if 'hook' in s.drop: pass
        elif bh[1] is None: out.append(10.)
        else: v_ = (bh[2]-bh[1])*(1. if bh[0] >= 0 else -1.); out.append(max(0., .8-(v_@ax)/max(np.linalg.norm(v_), 1e-5))/.1)
        info['hook_index'] = round(bh[0]*1e3, 2)
        if s.hook_gap is not None: out.append(max(0., bh[0]-s.hook_gap)/.001)
        if getattr(s, 'dip_min', None):   # (11-16, user) fingertip joints flexed at least this much (rad), index..pinky
            for f in (getattr(s, 'dip_fingers', None) or FOUR):
                i_ = s.names.index(f'r_{f}_finger_dip' if f != 'pinky' else 'r_pinky_dip'); out.append(max(0., s.dip_min-x[6+i_])/.05)
        if getattr(s, 'hook_min', None): out.append(max(0., s.hook_min-bh[0])/.001)   # keep the hand this far below the hook
        if s.hook_pip_w:
            Rp_, pp_ = P[:3, :3], P[:3, 3]; ax0 = np.array([-.0077, 0.])
            if s._hookc is None:
                hv = []
                for h in s.hook:
                    vid = m.geom_dataid[h]; v = m.mesh_vert[m.mesh_vertadr[vid]:m.mesh_vertadr[vid]+m.mesh_vertnum[vid]]; hv.append((d.geom_xpos[h]+v@d.geom_xmat[h].reshape(3, 3).T-pp_)@Rp_)
                hc = np.concatenate(hv).mean(0)[:2]-ax0; s._hookc = float(np.arctan2(hc[1], hc[0]))
            u = np.zeros(2)
            for f in FOUR:
                a_ = (d.xanchor[m.joint(f'r_{f}_finger_pip' if f != 'pinky' else 'r_pinky_pip').id]-pp_)@Rp_
                if getattr(s, 'hook_tgt', 'pip') == 'mid': a_ = (a_+(d.xanchor[m.joint(f'r_{f}_finger_dip' if f != 'pinky' else 'r_pinky_dip').id]-pp_)@Rp_)/2   # middle phalanx: PIP-DIP midpoint
                v = a_[:2]-ax0; u += v/np.linalg.norm(v)
            th = (np.degrees(np.arctan2(u[1], u[0])-s._hookc)+180) % 360-180-s.hook_pip_off; out.append(s.hook_pip_w*th/3.); info['hook_pip_deg'] = round(float(th+s.hook_pip_off), 1)
        if s.like_mid:
            q_ = x[6:]; ix = {n.split('_')[-1]: i for i, n in enumerate(s.names) if n.startswith('r_index')}; mx = {n.split('_')[-1]: i for i, n in enumerate(s.names) if n.startswith('r_middle')}
            for k_ in ('flex', 'pip', 'dip'): out.append(s.like_mid*(q_[ix[k_]]-q_[mx[k_]])/.15)
            out.append(getattr(s, 'idx_abd_w', s.like_mid)*q_[ix['abd']]/.1); info['index_vs_middle_deg'] = [round(float(np.degrees(q_[ix[k_]]-q_[mx[k_]])), 0) for k_ in ('flex', 'abd', 'pip', 'dip')]
        dt, pt, pc_ = s.dist(s.thumb_d, s.cap_g, .06); info['thumb_cap'] = round(dt*1e3, 2)
        if 'thumb' not in s.drop:
            out.append((dt+s.pad)/.001); cz = d.site_xpos[s.cap_site]@ax; out.append(10. if pt is None else max(0., (cz-s.cap)-pt@ax)/.001)
        if s.thumb_top:   # the thumb pad ON TOP of the plunger cap (pressing along -axis), not against its side
            if pt is None: out.append(10.)
            else: v_ = (pc_-pt)*(1. if dt >= 0 else -1.); c_ = -(v_@ax)/max(np.linalg.norm(v_), 1e-5); out.append(max(0., .8-c_)/.1); info['thumb_top_cos'] = round(float(c_), 2)
        if s.perp_w:
            la = d.xanchor[m.joint('r_middle_finger_mcp_flex').id]-d.xpos[s.wb]; c_ = float(ax@la/np.linalg.norm(la)); out.append(s.perp_w*(abs(c_)-getattr(s, 'perp_cos', 0.))/.01); info['perp_deg'] = round(float(np.degrees(np.arccos(abs(c_)))), 1)
        npen = 0   # (stiff contacts: any overlap is a large force) the intended contact links down to -(pad + 0.3 mm) on their partner, all else >= clear
        for g in s.hand:
            for g2 in s.pip:
                lim = -(s.pad+.0003) if (g in s.pads and g2 in s.handle) or (g in s.palm and g2 in s.body) or (g == s.thumb_d and g2 in s.cap_g) else (-.0002 if g in s.idx and g2 in s.hookset else s.clear)
                dp = mujoco.mj_geomDistance(m, d, g, g2, .004, None)
                if dp < lim: out.append((lim-dp)/.0002); npen += 1
        nff = 0
        for g1, g2 in s.ffpairs:
            dp = mujoco.mj_geomDistance(m, d, g1, g2, .006, None)
            if dp < s.ffc: out.append((s.ffc-dp)/.0005); nff += 1
        out += [0.]*(400-len(out))   # fixed length (the hinge terms come and go)
        q = x[6:]; out += list(q[s.abd]/s.wabd)
        if detail: info['pen_terms'] = npen; info['ff_terms'] = nff; return np.array(out), info
        return np.array(out)

    def solve(s, x0, max_nfev=300):
        lo = np.r_[[-.04]*3, [-1.5]*3, s.lo]; hi = np.r_[[.04]*3, [1.5]*3, s.hi]
        r_ = least_squares(s.res, np.clip(x0, lo+1e-6, hi-1e-6), bounds=(lo, hi), method='trf', diff_step=2e-4, max_nfev=max_nfev, x_scale=np.r_[[.01]*3, [.1]*3, [.2]*20])
        return r_.x, r_


def set_pipette(m, qpos, P, ao, pc):
    qpos[ao:ao+3] = P[:3, 3]; qpos[ao+3:ao+7] = Rot.from_matrix(P[:3, :3]).as_quat(scalar_first=True)
    qpos[pc[0]:pc[0]+1] = P[0, 3]; qpos[pc[1]] = P[1, 3]; qpos[pc[2]] = P[2, 3]; e = Rot.from_matrix(P[:3, :3]).as_euler('XYZ'); qpos[pc[3]], qpos[pc[4]], qpos[pc[5]] = e


def link_forces(m, d, G, pip):
    """normal contact force (N) on the pipette per hand link name, and the finger-finger forces"""
    g2n = {g: (m.geom(g).name or '').replace('collision_hand_right_', '') for f in G for g in G[f]}; out = {}; ff = {}; f6 = np.zeros(6)
    for c in range(d.ncon):
        C = d.contact[c]; a, b = int(C.geom1), int(C.geom2)
        if a in g2n and (b in pip) or b in g2n and (a in pip):
            mujoco.mj_contactForce(m, d, c, f6); k = g2n[a if a in g2n else b]; out[k] = out.get(k, 0.)+f6[0]
        elif a in g2n and b in g2n:
            mujoco.mj_contactForce(m, d, c, f6); k = '-'.join(sorted((g2n[a].split('_')[0], g2n[b].split('_')[0]))); ff[k] = ff.get(k, 0.)+f6[0]
    return out, ff


def hold_test(m, Q, names, ctrl, secs=2., shake=None, weld_s=0., report_weld=None, g=9.81):
    """Q: full qpos of the grip (pipette in place), ctrl: actuator command. Arm and wrist kinematic (everything except the right fingers,
    the pipette and its plunger copy is reset every step), gravity along -pipette axis. shake = (amp_deg, hz): the gravity direction wobbles
    by amp_deg (~ a wrist rotation of that size). Returns the in-hand drift (mm, deg), forces per link averaged over the last 0.5 s."""
    m = m.__copy__() if hasattr(m, '__copy__') else m
    d = mujoco.MjData(m); d.qpos[:] = Q; mujoco.mj_kinematics(m, d); ob = m.body('right_object').id; wb = m.body('right_wrist').id
    ax0 = d.xmat[ob].reshape(3, 3)[:, 2].copy(); g0 = m.opt.gravity.copy()
    jq = {int(m.jnt_qposadr[m.joint(n).id]) for n in names}; ao = int(m.jnt_qposadr[m.joint('right_object_joint').id])
    jv = {int(m.jnt_dofadr[m.joint(n).id]) for n in names}; dof = int(m.jnt_dofadr[m.joint('right_object_joint').id])
    extra = [m.joint(n).id for n in ('pc_x', 'pc_y', 'pc_z', 'pc_rx', 'pc_ry', 'pc_rz', 'pipette_plunger')]
    fq = jq | set(range(ao, ao+7)) | {int(m.jnt_qposadr[j]) for j in extra}; fv = jv | set(range(dof, dof+6)) | {int(m.jnt_dofadr[j]) for j in extra}
    kq = np.array([i not in fq for i in range(m.nq)]); kv = np.array([i not in fv for i in range(m.nv)])
    m.dof_armature[kv] += ARM_ARMATURE   # kinematic arm. Without this (and the force cancellation below) the arm ACCELERATES inside each step (gravity vs
    #   its servo offsets) and the friction constraints drag the pipette along at a_arm * dt: a steady 3 mm/s slide that jams the hook on the index
    #   (measured 11-15; all earlier hold tests had it). 1e6 makes the solver chatter (conditioning), so: moderate armature + zero smooth force.
    W = np.eye(4); W[:3, :3] = d.xmat[wb].reshape(3, 3); W[:3, 3] = d.xpos[wb]; P = np.eye(4); P[:3, :3] = d.xmat[ob].reshape(3, 3); P[:3, 3] = d.xpos[ob]
    rel0 = np.linalg.inv(W)@P; d.ctrl[:] = ctrl; n = int((secs+weld_s)/m.opt.timestep); acc = {}; accf = {}; na = 0
    G = PG.finger_geoms(m); pip = PG.pair_pipette_geoms(m); e1 = np.cross(ax0, [1., 0, 0]); e1 = e1/np.linalg.norm(e1) if np.linalg.norm(e1) > .1 else np.cross(ax0, [0, 1., 0])
    try:
        for i in range(n):
            gdir = -ax0
            if shake:
                a_ = math.radians(shake[0])*math.sin(2*math.pi*shake[1]*i*m.opt.timestep); gdir = Rot.from_rotvec(e1*a_).apply(-ax0)
            m.opt.gravity[:] = g*gdir
            d.qpos[kq] = Q[kq]; d.qvel[kv] = 0
            if i == 0 or shake: d.qfrc_applied[kv] = 0; mujoco.mj_forward(m, d); d.qfrc_applied[kv] = -d.qfrc_smooth[kv]   # arm dofs: no free acceleration
            if i*m.opt.timestep < weld_s:   # (pipette held at its target pose while the fingers close on it)
                d.qpos[ao:ao+7] = Q[ao:ao+7]; d.qvel[dof:dof+6] = 0; pq = [int(m.jnt_qposadr[j]) for j in extra[:6]]; d.qpos[pq] = Q[pq]
            mujoco.mj_step(m, d)
            if report_weld is not None and weld_s > 0 and abs(i*m.opt.timestep-(weld_s-m.opt.timestep)) < m.opt.timestep/2:
                lf, ff = link_forces(m, d, G, pip); report_weld.update(forces={k: round(v, 2) for k, v in sorted(lf.items())}, finger_finger={k: round(v, 2) for k, v in ff.items()})
            if i >= n-int(.5/m.opt.timestep):
                lf, ff = link_forces(m, d, G, pip); na += 1
                for k, v in lf.items(): acc[k] = acc.get(k, 0.)+v
                for k, v in ff.items(): accf[k] = accf.get(k, 0.)+v
    finally: m.opt.gravity[:] = g0
    mujoco.mj_kinematics(m, d); W = np.eye(4); W[:3, :3] = d.xmat[wb].reshape(3, 3); W[:3, 3] = d.xpos[wb]; P = np.eye(4); P[:3, :3] = d.xmat[ob].reshape(3, 3); P[:3, 3] = d.xpos[ob]
    D = np.linalg.inv(rel0)@np.linalg.inv(W)@P
    return dict(drift_mm=round(float(np.linalg.norm(D[:3, 3]))*1e3, 2), drift_deg=round(float(np.degrees(Rot.from_matrix(D[:3, :3]).magnitude())), 2),
                axial_mm=round(float(D[2, 3])*1e3, 2), forces={k: round(v/max(1, na), 2) for k, v in sorted(acc.items())},
                finger_finger={k: round(v/max(1, na), 2) for k, v in sorted(accf.items())}), d.qpos.copy()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('task', type=Path); ap.add_argument('out', type=Path); ap.add_argument('--init', type=Path)
    ap.add_argument('--pad-mm', type=float, default=.7); ap.add_argument('--nfev', type=int, default=300); ap.add_argument('--sq', type=float, default=.2); ap.add_argument('--w-abd', type=float, default=.08); ap.add_argument('--ff-clear-mm', type=float, default=.5); ap.add_argument('--clear-mm', type=float, default=.3)
    a = ap.parse_args()
    m = mujoco.MjModel.from_xml_path(str(a.task/'scene.xml')); r = np.load(a.task/'reference.npz'); Q0 = r['qpos_ref'][-1].astype(float)
    names = [m.joint(j).name for j in range(m.njnt) if m.joint(j).name.startswith('r_')]
    if a.init: z = np.load(a.init); rel0, q0 = z['rel'], z['q']
    else:
        d = mujoco.MjData(m); d.qpos[:] = Q0; mujoco.mj_kinematics(m, d); wb, ob = m.body('right_wrist').id, m.body('right_object').id
        W = np.eye(4); W[:3, :3] = d.xmat[wb].reshape(3, 3); W[:3, 3] = d.xpos[wb]; P = np.eye(4); P[:3, :3] = d.xmat[ob].reshape(3, 3); P[:3, 3] = d.xpos[ob]
        rel0 = np.linalg.inv(W)@P; q0 = Q0[[int(m.jnt_qposadr[m.joint(n).id]) for n in names]]
    gp = Grip(m, Q0, names, rel0, pad_mm=a.pad_mm, w_abd=a.w_abd, ff_clear_mm=a.ff_clear_mm, clear_mm=a.clear_mm)
    x0 = np.r_[np.zeros(6), q0]; r0, i0 = gp.res(x0, True); print('init cost', round(float(r0@r0/2), 1), json.dumps(i0))
    x, rr = gp.solve(x0, a.nfev); r1, i1 = gp.res(x, True); print('final cost', round(float(r1@r1/2), 1), json.dumps(i1))
    rel = gp.rel(x); q = x[6:]
    np.savez(a.out, rel=rel, q=q, info=json.dumps(i1)); print('wrote', a.out)


if __name__ == '__main__':
    main()
