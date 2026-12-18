"""(12-11) Helpers for the 50 mL screw-cap tube model (assets/tube50/tube50.xml, made by skills/make_tube50.py): set a state, read the
cap's pose in the tube frame, and let the cap go at the end of the thread.

The cap is a free body welded to the tube's thread body (hinge + slide tied as a screw). `Tube50.update(d)` after each step switches the
weld off once the cap has been turned to the end of the thread; from then on it is a loose object. Screwing back on is not modelled.
    tb = Tube50(m); tb.set_state(d, pos, quat, turn=0.)             # capped; turn in rad, + = unscrew (ccw seen from above the cap)
    tb.set_state(d, pos, quat, cap_pose=(p_in_tube, q_in_tube))    # cap already off, at a pose in the tube frame (origin = tube tip)
    mujoco.mj_step(m, d); tb.update(d); tb.cap_in_tube(d) -> dict(pos, quat, turn, lift, lateral, tilt, threaded)"""
import mujoco, numpy as np


class Tube50:
    def __init__(s, m, prefix='tube50'):
        s.m = m; jf, jc, jt, jl = (m.joint(prefix+k) for k in ('_joint', '_cap_joint', '_cap_turn', '_cap_lift'))
        s.qf, s.qc, s.qt, s.ql = (int(j.qposadr[0]) for j in (jf, jc, jt, jl)); s.vf, s.vc, s.vt, s.vl = (int(j.dofadr[0]) for j in (jf, jc, jt, jl))
        s.weld = m.equality(prefix+'_cap_hold').id; s.turn_max = float(m.jnt_range[jt.id, 1]); s.coef = float(m.jnt_range[jl.id, 1])/s.turn_max     # lift per rad
        s.zc = float(m.body(prefix+'_thread').pos[2]); s.tube, s.cap = m.body(prefix).id, m.body(prefix+'_cap').id

    @staticmethod
    def _mul(pa, qa, pb, qb):
        p = np.zeros(3); q = np.zeros(4); mujoco.mju_rotVecQuat(p, np.asarray(pb, float), np.asarray(qa, float)); mujoco.mju_mulQuat(q, np.asarray(qa, float), np.asarray(qb, float)); return p+pa, q

    def set_state(s, d, pos, quat, turn=0., cap_pose=None):
        """tube at (pos, quat) in the world (pos = its tip). Capped at `turn`, or the cap loose at cap_pose = (pos, quat) in the tube frame."""
        pos = np.asarray(pos, float); quat = np.asarray(quat, float)/np.linalg.norm(quat); d.qpos[s.qf:s.qf+3] = pos; d.qpos[s.qf+3:s.qf+7] = quat
        if cap_pose is None:
            turn = float(np.clip(turn, 0, s.turn_max)); cp, cq = (0, 0, s.zc+s.coef*turn), (np.cos(turn/2), 0, 0, np.sin(turn/2)); d.eq_active[s.weld] = 1
        else:
            turn = s.turn_max; cp, cq = cap_pose; d.eq_active[s.weld] = 0
        d.qpos[s.qt] = turn; d.qpos[s.ql] = s.coef*turn; p, q = s._mul(pos, quat, cp, cq); d.qpos[s.qc:s.qc+3] = p; d.qpos[s.qc+3:s.qc+7] = q
        d.qvel[s.vf:s.vf+6] = 0; d.qvel[s.vc:s.vc+6] = 0; d.qvel[s.vt] = 0; d.qvel[s.vl] = 0

    def threaded(s, d): return bool(d.eq_active[s.weld])

    def update(s, d, eps=.02):
        """call after mj_step: lets the cap go when the thread ends. Returns True on the step it is released."""
        if d.eq_active[s.weld] and d.qpos[s.qt] >= s.turn_max-eps: d.eq_active[s.weld] = 0; return True
        return False

    def cap_in_tube(s, d):
        """cap pose in the tube frame + turn about the tube axis (rad, unwrapped by the thread while it is on), lift above the closed
        position, sideways offset of the cap centre (m) and tilt of its axis (rad)."""
        qi = np.zeros(4); mujoco.mju_negQuat(qi, d.xquat[s.tube]); p = np.zeros(3); mujoco.mju_rotVecQuat(p, d.xpos[s.cap]-d.xpos[s.tube], qi)
        q = np.zeros(4); mujoco.mju_mulQuat(q, qi, d.xquat[s.cap]); R = np.zeros(9); mujoco.mju_quat2Mat(R, q); R = R.reshape(3, 3)
        turn = float(np.arctan2(R[1, 0]-R[0, 1], R[0, 0]+R[1, 1])); thr = s.threaded(d)
        if thr: turn = float(d.qpos[s.qt]+(turn-d.qpos[s.qt]+np.pi) % (2*np.pi)-np.pi)
        return dict(pos=p, quat=q, turn=turn, lift=float(p[2]-s.zc), lateral=float(np.hypot(p[0], p[1])), tilt=float(np.arccos(np.clip(R[2, 2], -1, 1))), threaded=thr)
