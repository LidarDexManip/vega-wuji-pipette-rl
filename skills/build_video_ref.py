"""(12-11, user: "get a retargeted reference motion of gloved wuji hand on pipette with the following human demonstration videos ... I will use this
as the reference to train RL") Build the in-hand reference (skills/inhand_goal.py ihg.ref, ref_mode 'track'; the build_demo_ref.py format) from
the object-aware video retarget (scratchpad retarget/retarget_wuji.py: per video frame the Wuji wrist pose in the pipette frame + 20 finger
joints, 'touch' = fingers on the surface, 'press' = the same --press-mm inside = the command that grips).
  relation   pipette in the wrist frame per 50 Hz frame (video time x --slow, Gaussian-smoothed), applied from the SETTLED start:
             L_k = L_start . L_0^-1 . L(t_k)
  fingers    command = press solution, posture target qf = touch solution
  arm        fixed (the start's command): the wrist holds still in the world, the pipette moves in the hand (as in the other in-hand refs);
             --wrist video (12-11, user: "also wrist motion is also part of the output"): the human wrist's motion from the video, relative to its
             start pose (position + orientation), Wd_k = Wc_0^-1 . Wc_k with Wc = the (mirrored) camera pipette pose (--pip-cam, x = rotvec + t per
             video frame) . the retargeted wrist in the pipette frame; smoothed like the relation; the arm command = IK of Ws . Wd_k from the
             settled start wrist Ws (+ the start's command offset); saved as Wd (T, 4, 4) for skills/inhand_goal.py (wrist target W0 . Wd[k]).
             Assumes the camera-frame motion maps to the world by the start alignment (pipette upright at the start in both);
             --pip-world (12-11, dual RGB-D take): the poses are already in a z-up world, so the start keeps the pipette's recorded tilt
  start      the pipette upright (button up, as in the video) at --place (default: the v15m hold place), its heading about the vertical searched
             for the best arm IK of the wrist pose O . W_0, fingers at the frame-0 touch pose, commands = press; settle in CPU MuJoCo: pipette
             pinned --pin-s, then free --free-s (drift reported)
  final grip --final-grip NPZ (12-11, user: "the final holding position should be close to the csv file I uploaded" = the v15 CSV grip;
             scratchpad retarget/fit_final_csv.py: rel_settled, q_fit, cmd): END-POINT WARP over the last --final-blend-s of the motion with a
             smoothstep a(t) 0 -> 1: relation L_k . (L_end^-1 L_grip)^a (rotation slerp + translation lerp of the correction), fingers
             q_k + a (q_grip - q_end), finger command likewise, so the human motion keeps its shape and ends exactly in the CSV grip; the wrist
             motion gets the same kind of warp so the pipette's final tilt from vertical equals the video's (--final-keep-tilt, default on)
Outputs (prefix): <out>_ref.npz, <out>_start.npz, <out>_goal.npz (as build_demo_ref.py). --replay: open-loop physics check (no residual) at each
--voc (gravity compensation of the pipette), --save-replay REC.npz (eval_ihg --record format for render_ihg.py).
   .venv-rl-head/bin/python -I skills/build_video_ref.py tasks/task_p01L4vtecG_left_take4_rp RETARGET.npz skills/data/video_regrasp_c --replay"""
import argparse, json, sys
from pathlib import Path
import numpy as np, mujoco
from scipy.spatial.transform import Rotation as Rot, Slerp
from scipy.ndimage import gaussian_filter1d
sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_skill_starts as MS

ROOT = Path(__file__).resolve().parents[1]


def T_(R, p): M = np.eye(4); M[:3, :3] = R; M[:3, 3] = p; return M


def body_T(m, d, b): return T_(d.xmat[b].reshape(3, 3), d.xpos[b])


def smooth_rot(Rm, s):
    """Gaussian-smoothed rotation vectors of a rotation series. A series that stays clear of the pi wrap goes the rotation-vector way (exactly
    as before); one that turns through pi (12-11 dual RGB-D take: the pipette turns several times in the hand) is smoothed as sign-continuous
    quaternions, because the rotation vector jumps at the wrap and a filter across the jump makes a false spin."""
    rv = Rot.from_matrix(Rm).as_rotvec()
    if len(rv) < 2 or np.linalg.norm(np.diff(rv, axis=0), axis=1).max() < np.pi: return gaussian_filter1d(rv, s, axis=0, mode='nearest')
    q = Rot.from_matrix(Rm).as_quat(); q[1:] *= np.cumprod(np.where(np.einsum('ij,ij->i', q[1:], q[:-1]) < 0, -1., 1.))[:, None]
    q = gaussian_filter1d(q, s, axis=0, mode='nearest'); return Rot.from_quat(q/np.linalg.norm(q, axis=1, keepdims=True)).as_rotvec()


def ik_arm(T, seed, rest, iters=150, k_null=.1):
    """(12-11) MS.ik + a null-space pull toward the rest posture (keeps the 7-dof arm off its limits along a trajectory)"""
    M = MS.G_M; m, d = M['m'], M['d']; q = seed.copy(); jp = np.zeros((3, m.nv)); jr = np.zeros((3, m.nv)); dofs = M['va'][M['arm']]; qadr = M['qa'][M['arm']]
    for _ in range(iters):
        d.qpos[:] = q; mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
        p = d.xpos[M['wb']]; R = d.xmat[M['wb']].reshape(3, 3); ep = T[:3, 3]-p; er = MS.log_rot(T[:3, :3]@R.T)
        mujoco.mj_jacBody(m, d, jp, jr, M['wb']); J = np.r_[jp[:, dofs], .3*jr[:, dofs]]; e = np.r_[ep, .3*er]
        Jp = J.T@np.linalg.inv(J@J.T+1e-4*np.eye(6)); dq = Jp@e+k_null*(np.eye(len(dofs))-Jp@J)@(rest-q[qadr])
        if np.linalg.norm(ep) < 1e-3 and np.linalg.norm(er) < np.radians(.5) and np.linalg.norm(dq) < 1e-3: break
        q[qadr] = np.clip(q[qadr]+np.clip(dq, -.2, .2), M['lo'], M['hi'])
    d.qpos[:] = q; mujoco.mj_kinematics(m, d); R = d.xmat[M['wb']].reshape(3, 3)
    return q, float(np.linalg.norm(T[:3, 3]-d.xpos[M['wb']])*1e3), float(np.degrees(np.linalg.norm(MS.log_rot(T[:3, :3]@R.T))))


def main():
    p = argparse.ArgumentParser(); p.add_argument('task', type=Path); p.add_argument('retarget', type=Path); p.add_argument('out')
    p.add_argument('--frames', default='', help='video frame window a:b (default all)'); p.add_argument('--slow', type=float, default=1.)
    p.add_argument('--pre-s', type=float, default=.5, help='hold the start pose this long before the motion'); p.add_argument('--hold-s', type=float, default=1.5)
    p.add_argument('--smooth', type=float, default=1.5, help='Gaussian sigma (video frames) on the relation and fingers'); p.add_argument('--place', type=float, nargs=3)
    p.add_argument('--yaws', default=','.join(str(y) for y in range(-180, 180, 15))); p.add_argument('--pin-s', type=float, default=.3); p.add_argument('--free-s', type=float, default=.7)
    p.add_argument('--settle-fade', type=float, default=0., help='(12-15, dual RGB-D) s; > 0: the shift of the relation in the start settle is taken out again over the first this many seconds (pre-hold included), so the rest of the clip has the retargeted relation and keeps its contacts. 0 = as before: the settled start relation is carried through the whole clip')
    p.add_argument('--wrist', choices=['fixed', 'video'], default='fixed'); p.add_argument('--pip-cam', type=Path, help='--wrist video: camera-c pipette poses (x: rotvec + t per video frame)')
    p.add_argument('--place-search', type=float, nargs=3, default=[.05, .05, .04], help='--wrist video: start place offsets searched (+-x, +-y, +z m) with the heading so that the whole wrist path is reachable')
    p.add_argument('--pip-world', action='store_true', help='(12-11 dual RGB-D) the --pip-cam poses are in a gravity-aligned WORLD (z up): start the pipette at its real (mirrored) orientation of the first frame, not upright; the heading about the vertical is still searched')
    p.add_argument('--table-clear', type=float, default=None, help='(12-18) mm: the start search penalizes (20 per mm) a candidate whose robot links reach deeper than this into the scene (world-body geoms: table, racks) at the start pose or along the wrist path (every 6th frame), so a clear one wins (none clear: the shallowest). None = not checked (as before)')
    p.add_argument('--start-check', default='', help='(12-18) "MM,DEG,FDEG,PEN": settle the start candidates in search order (at most --start-tries) until the settled start agrees with the retarget: pipette-in-wrist relation within MM / DEG of the RETARGETED one (not of Lpin: the pin phase moves the hand by up to 8 cm when the forearm starts inside the table), every finger within FDEG of the retarget, the reference frame 0 (retarget fingers at the settled relation) at most PEN mm into the pipette; none passes: the smallest excess, meta start.check.passed false. Empty = settle the best candidate only (as before)')
    p.add_argument('--start-tries', type=int, default=40)
    p.add_argument('--final-grip', type=Path); p.add_argument('--final-blend-s', type=float, default=3.); p.add_argument('--no-final-keep-tilt', action='store_true')
    p.add_argument('--replay', action='store_true'); p.add_argument('--voc', type=float, nargs='+', default=[0., 1.]); p.add_argument('--save-replay')
    a = p.parse_args(); task = a.task if a.task.is_absolute() else ROOT/a.task
    Rt = np.load(a.retarget, allow_pickle=True); fps = float(Rt['fps']); n = len(Rt['touch'])
    w0, w1 = (0, n) if not a.frames else [int(q) for q in a.frames.split(':')]
    xt, xp = Rt['touch'][w0:w1].astype(float), Rt['press'][w0:w1].astype(float); con = Rt['contact'][w0:w1]
    # ---- relation (pipette in the wrist frame) per video frame, relative to its first frame, smoothed
    W = np.stack([T_(Rot.from_rotvec(x[:3]).as_matrix(), x[3:6]) for x in xt]); L = np.linalg.inv(W); Ld = np.linalg.inv(L[0])@L
    tr = gaussian_filter1d(Ld[:, :3, 3], a.smooth, axis=0, mode='nearest'); rv = smooth_rot(Ld[:, :3, :3], a.smooth)
    qt = gaussian_filter1d(xt[:, 6:], a.smooth, axis=0, mode='nearest'); qp = gaussian_filter1d(xp[:, 6:], a.smooth, axis=0, mode='nearest')
    # ---- 50 Hz: motion frames over the window x slow, then a hold; a pre-hold of the start pose
    nv = w1-w0; K = int(round((nv-1)/fps*a.slow/.02))+1; u = np.linspace(0, nv-1, K); ar = np.arange(nv)
    tr_k = np.stack([np.interp(u, ar, tr[:, i]) for i in range(3)], 1); rk = Slerp(ar, Rot.from_rotvec(rv))(u).as_matrix()
    qt_k = np.stack([np.interp(u, ar, qt[:, i]) for i in range(20)], 1); qp_k = np.stack([np.interp(u, ar, qp[:, i]) for i in range(20)], 1)
    con_k = np.stack([np.interp(u, ar, con[:, i].astype(float)) > .5 for i in range(5)], 1)
    Dk = None; R0w = np.eye(3)   # the pipette's start orientation in the world (upright unless --pip-world)
    if a.wrist == 'video':   # the wrist's motion relative to its start (left hand: mirror the right-hand camera world by x -> -x)
        assert a.pip_cam is not None, '--wrist video needs --pip-cam'; Pz = np.load(a.pip_cam)['x'][w0:w1].astype(float); assert len(Pz) == w1-w0, (len(Pz), w1-w0)
        Mx, Mp = np.diag([-1., 1., 1.]), np.diag([1., -1., 1.])
        Wc = np.stack([T_(Mx@Rot.from_rotvec(x_[:3]).as_matrix()@Mp, Mx@x_[3:]) for x_ in Pz])@W; D = np.linalg.inv(Wc[0])@Wc
        dt_ = gaussian_filter1d(D[:, :3, 3], a.smooth, axis=0, mode='nearest'); dr_ = smooth_rot(D[:, :3, :3], a.smooth)
        Dk = np.stack([T_(R_, t_) for R_, t_ in zip(Slerp(ar, Rot.from_rotvec(dr_))(u).as_matrix(), np.stack([np.interp(u, ar, dt_[:, i]) for i in range(3)], 1))])
        Dk = np.linalg.inv(Dk[0])@Dk   # exactly the identity at the start
        if a.pip_world: R0w = Mx@Rot.from_rotvec(Pz[0, :3]).as_matrix()@Mp
    FG = None; al = np.zeros(K)
    if a.final_grip is not None:
        FG = np.load(a.final_grip, allow_pickle=True); tk = np.arange(K)*.02; t0_ = tk[-1]-a.final_blend_s; u_ = np.clip((tk-t0_)/max(a.final_blend_s, 1e-6), 0, 1); al = u_*u_*(3-2*u_)
        if Dk is not None and not a.no_final_keep_tilt:   # wrist end warp: the pipette's end axis (world) back to the video's end axis, rotating about the pipette
            Wsa = W[0]; Lva = np.linalg.inv(W[0])@T_(rk[-1], tr_k[-1]); Lf_ = np.asarray(FG['rel_settled'], float)   # pipette upright at the origin = world
            Wend = Wsa@Dk[-1]; Ov, Of = Wend@Lva, Wend@Lf_; a1, a2 = Of[:3, 2], Ov[:3, 2]; ax_ = np.cross(a1, a2); sn = np.linalg.norm(ax_)
            if sn > 1e-9:
                Rc = Rot.from_rotvec(ax_/sn*np.arctan2(sn, a1@a2)).as_matrix(); Tc = T_(Rc, Of[:3, 3]-Rc@Of[:3, 3]); dW = np.linalg.inv(Wend)@Tc@Wend
                rvw, tw = Rot.from_matrix(dW[:3, :3]).as_rotvec(), dW[:3, 3]
                Dk = np.stack([Dk[i]@T_(Rot.from_rotvec(al[i]*rvw).as_matrix(), al[i]*tw) for i in range(K)])
                print('final grip: wrist end warp %.1f deg %.1f mm (pipette end tilt kept as in the video)' % (np.degrees(np.linalg.norm(rvw)), 1e3*np.linalg.norm(tw)))
    Pre, Hold = int(round(a.pre_s/.02)), int(round(a.hold_s/.02)); idx = np.r_[np.zeros(Pre, int), np.arange(K), np.full(Hold, K-1)]
    # ---- start: the pipette upright at the place, heading searched for the arm IK of O . W_0
    MS._init(str(task)); M = MS.G_M; m, d = M['m'], M['d']; acts = M['acts']; fin, arm = M['fin'], M['arm']; fq = M['qa'][fin]; wb, ob = M['wb'], M['ob']
    lo, hi = m.actuator_ctrlrange[fin, 0], m.actuator_ctrlrange[fin, 1]; qt_k = np.clip(qt_k, m.jnt_range[m.actuator_trnid[fin, 0], 0], m.jnt_range[m.actuator_trnid[fin, 0], 1]); qp_k = np.clip(qp_k, lo, hi)
    g = np.load(MS.V15); place = np.array(a.place if a.place else np.asarray(g['O'])[:3, 3], float); W0p = W[0]   # wrist in the pipette frame at the start
    best = None; qa_ = M['qa'][arm]; cands = []
    envg = np.flatnonzero(m.geom_bodyid == 0); robot_b = {b for b in range(m.nbody) if m.body(b).name.startswith(('R_', 'right_', 'r_')) and b not in M['pip']}

    def scene_depth(qq):   # (12-18) deepest robot-link penetration into a world-body geom (table, racks), mm <= 0; kinematics only, uses d
        d.qpos[:] = qq; mujoco.mj_kinematics(m, d); mujoco.mj_collision(m, d); w_ = 0.
        for i_ in range(d.ncon):
            c_ = d.contact[i_]; g1_, g2_ = int(c_.geom1), int(c_.geom2)
            if (g1_ in envg) != (g2_ in envg) and int(m.geom_bodyid[g2_ if g1_ in envg else g1_]) in robot_b: w_ = min(w_, float(c_.dist))
        return w_*1e3
    offs = [np.zeros(3)] if Dk is None else [np.array([x_, y_, z_]) for x_ in (-a.place_search[0], 0., a.place_search[0]) for y_ in (-a.place_search[1], 0., a.place_search[1]) for z_ in (0., a.place_search[2])]
    for off_ in offs:
        for yd in [float(y) for y in a.yaws.split(',')]:
            O = T_(MS.rotz(np.radians(yd))@R0w, place+off_); q, ep, er = MS.ik(O@W0p, M['q0']); sc = ep+2*er; path = (0., 0.); tab = 0.
            if a.table_clear is not None: qq_ = q.copy(); qq_[fq] = qt_k[0]; tab = scene_depth(qq_)
            if Dk is not None:   # the whole wrist path from this start must be reachable (worst frame), arm kept near the start posture
                if sc > 3.: continue
                qs, wst = q.copy(), (0., 0.)
                for i in range(0, K, 6):
                    qs, e1, e2 = ik_arm(O@W0p@Dk[i], qs, q[qa_]); wst = max(wst, (e1, e2), key=lambda t_: t_[0]+2*t_[1])
                    if a.table_clear is not None: qq_ = qs.copy(); qq_[fq] = qt_k[i]; tab = min(tab, scene_depth(qq_))
                path = wst; sc += 4*(wst[0]+2*wst[1])
            if a.table_clear is not None: sc += 20.*max(0., -tab-a.table_clear)
            cands.append((sc, yd, q, ep, er, O, path, off_, tab))
            if best is None or sc < best[0]: best = cands[-1]
    order = sorted(cands, key=lambda c_: c_[0]) if a.start_check else [best]   # sorted() is stable: equal scores keep the search order, so order[0] is best
    lim = [float(v) for v in a.start_check.split(',')] if a.start_check else None
    Lr = np.linalg.inv(W0p); fnm = [acts[i] for i in fin]; fgrp = np.array([next(k_ for k_, f_ in enumerate(['thumb', 'index', 'middle', 'ring', 'pinky']) if f_ in x_) for x_ in fnm])

    def settle(cand):   # the start settle of one candidate (as before 12-18) + how far the settled start is from the retarget
        _, yd, q, ep, er, O, path, off_, tab = cand
        q = q.copy(); q[fq] = qt_k[0]; q[M['oq']:M['oq']+3] = O[:3, 3]; quat = np.zeros(4); mujoco.mju_mat2Quat(quat, O[:3, :3].reshape(-1)); q[M['oq']+3:M['oq']+7] = quat
        if M['pc'] is not None: q[M['pc']:M['pc']+3] = O[:3, 3]; q[M['pc']+3:M['pc']+6] = MS.quat_xyz(O[:3, :3])   # plunger carrier (a scene with another object has none)
        ctrl = M['ctrl0'].copy(); ctrl[arm] = q[M['qa'][arm]]; ctrl[fin] = qp_k[0]
        mujoco.mj_resetData(m, d); d.qpos[:] = q; d.ctrl[:] = ctrl; mujoco.mj_forward(m, d); l0, pen0 = MS.contacts(); p0 = q[M['oq']:M['oq']+7].copy()
        for _ in range(int(round(a.pin_s/m.opt.timestep))): mujoco.mj_step(m, d); d.qpos[M['oq']:M['oq']+7] = p0; d.qvel[M['ov']:M['ov']+6] = 0.
        mujoco.mj_forward(m, d); Lpin = np.linalg.inv(body_T(m, d, wb))@body_T(m, d, ob)
        for _ in range(int(round(a.free_s/m.opt.timestep))): mujoco.mj_step(m, d)
        Ws, Os = body_T(m, d, wb), body_T(m, d, ob); Ls = np.linalg.inv(Ws)@Os; q0, c0 = d.qpos.copy(), d.ctrl.copy(); links, pen = MS.contacts()
        drift = (float(np.linalg.norm(Ls[:3, 3]-Lpin[:3, 3])*1e3), float(np.degrees(np.linalg.norm(MS.log_rot(Ls[:3, :3]@Lpin[:3, :3].T)))))
        rel = (float(np.linalg.norm(Ls[:3, 3]-Lr[:3, 3])*1e3), float(np.degrees(np.linalg.norm(MS.log_rot(Ls[:3, :3]@Lr[:3, :3].T)))))
        dfg = np.degrees(np.abs(q0[fq]-qt_k[0])); fgd = [round(float(dfg[fgrp == k_].max()), 1) for k_ in range(5)]
        d.qpos[:] = q0; d.qpos[fq] = qt_k[0]; mujoco.mj_forward(m, d); pref = MS.contacts()[1]   # reference frame 0: settled relation, retarget fingers
        d.qpos[:] = q0; mujoco.mj_forward(m, d)
        ex4 = -1. if lim is None else max(rel[0]/lim[0], rel[1]/lim[1], max(fgd)/lim[2], -pref/lim[3])-1.
        ex = ex4 if lim is None or a.table_clear is None else max(ex4, -tab/max(a.table_clear, .1)-1.)   # (12-18 eve) arm in the table at the search = not passed either
        chk = dict(rel_vs_retarget_mm=round(rel[0], 1), rel_vs_retarget_deg=round(rel[1], 1), finger_vs_retarget_deg=fgd, ref0_deepest_mm=round(pref, 1), scene_depth_search_mm=round(tab, 1))
        return dict(cand=cand, q0=q0, c0=c0, Ws=Ws, Os=Os, Ls=Ls, links=links, pen=pen, l0=l0, pen0=pen0, drift=drift, chk=chk, ex=ex, ex4=ex4)
    got = None; tried = 0
    for cand in order[:max(1, a.start_tries)]:
        r_ = settle(cand); tried += 1
        if got is None or r_['ex'] < got['ex']: got = r_
        if r_['ex'] <= 0.: break
    _, yd, q, ep, er, O, path, off_, tab = got['cand']; place = place+off_
    q0, c0, Ws, Os, Ls, links, pen, l0, pen0, drift = (got[k_] for k_ in ('q0', 'c0', 'Ws', 'Os', 'Ls', 'links', 'pen', 'l0', 'pen0', 'drift'))
    chk = dict(got['chk'], tries=tried, **({'limits': lim, 'passed': bool(got['ex'] <= 0.)} if lim else {}))
    print('start: pipette %s at %s (offset %s), heading %.0f deg, arm IK error %.1f mm %.1f deg%s' % ('upright' if not a.pip_world else 'at its recorded tilt (%.1f deg)' % np.degrees(np.arccos(np.clip(R0w[2, 2], -1, 1))), place.round(3), off_.round(3), yd, ep, er, '' if Dk is None else ' | wrist path worst IK %.1f mm %.1f deg (search, every 6th frame)' % path))
    print('settled start: drift %.1f mm %.1f deg after %.1f s free | contacts %s, deepest %.1f mm (before settle: %d links, %.1f mm)' % (*drift, a.free_s, links, pen, len(l0), pen0))
    # ---- reference from the settled start
    Lk = np.stack([Ls@T_(rk[i], tr_k[i]) for i in range(K)]); act = arm+fin
    cmd = np.tile(c0[act], (K, 1)); cmd[:, len(arm):] = qp_k; qf = qt_k.copy(); wmeta = dict(mode=a.wrist)
    if Dk is not None:   # arm IK along Ws . Dk (seeded by the previous frame), command = IK + the settled start's command offset (gravity sag)
        off = c0[arm]-q0[qa_]; qs = q0.copy(); IE = []; QA = np.tile(q0[qa_], (K, 1))
        for i in range(K):
            qs, e1, e2 = ik_arm(Ws@Dk[i], qs, q0[qa_]); cmd[i, :len(arm)] = qs[qa_]+off; QA[i] = qs[qa_]; IE.append((e1, e2))
        IE = np.array(IE); lo_a, hi_a = m.actuator_ctrlrange[arm, 0], m.actuator_ctrlrange[arm, 1]; cmd[:, :len(arm)] = np.clip(cmd[:, :len(arm)], lo_a, hi_a)
        TD = []   # (12-18) the reference arm path (every 4th frame, retarget fingers) against the scene
        for i in range(0, K, 4): qq_ = q0.copy(); qq_[qa_] = QA[i]; qq_[fq] = qt_k[i]; TD.append(scene_depth(qq_))
        TD = np.array(TD); wmeta.update(scene_depth_worst_mm=round(float(TD.min()), 1), scene_depth_share_1mm=round(float((TD < -1.).mean()), 2))
        vel = np.linalg.norm(np.diff(Dk[:, :3, 3], axis=0), axis=1)/(.02); ang_ = np.degrees([np.linalg.norm(Rot.from_matrix(D_[:3, :3]).as_rotvec()) for D_ in Dk])
        wmeta.update(travel_max_mm=round(float(np.linalg.norm(Dk[:, :3, 3], axis=1).max()*1e3), 1), travel_end_mm=round(float(np.linalg.norm(Dk[-1, :3, 3])*1e3), 1),
                     rot_max_deg=round(float(ang_.max()), 1), rot_end_deg=round(float(ang_[-1]), 1), speed_p99_mps=round(float(np.percentile(vel, 99)), 3),
                     ik_max_mm=round(float(IE[:, 0].max()), 2), ik_max_deg=round(float(IE[:, 1].max()), 2), pip_cam=str(a.pip_cam), pip_world=bool(a.pip_world), start_tilt_deg=round(float(np.degrees(np.arccos(np.clip(R0w[2, 2], -1, 1)))), 1))
        print('wrist (video): travel max %.0f mm end %.0f mm, turn max %.0f deg end %.0f deg, speed p99 %.2f m/s | arm IK error max %.1f mm %.1f deg | robot in the scene worst %.1f mm (%.0f %% of frames deeper than 1 mm)' % (
            wmeta['travel_max_mm'], wmeta['travel_end_mm'], wmeta['rot_max_deg'], wmeta['rot_end_deg'], wmeta['speed_p99_mps'], wmeta['ik_max_mm'], wmeta['ik_max_deg'], wmeta['scene_depth_worst_mm'], 100*wmeta['scene_depth_share_1mm']))
    else: Dk = np.tile(np.eye(4), (K, 1, 1)); QA = np.tile(q0[qa_], (K, 1))
    why = []   # (12-18 eve) PASS also needs the arm out of the table / racks (TABLE_CLEAR): at the start search and along the reference arm path
    if lim:
        if got['ex4'] > 0.: why.append('the limits %s' % a.start_check)
        if a.table_clear is not None and -tab > a.table_clear: why.append('robot %.1f mm in the scene at the start search' % tab)
        if a.table_clear is not None and 'scene_depth_worst_mm' in wmeta and -wmeta['scene_depth_worst_mm'] > a.table_clear: why.append('reference arm path %.1f mm in the scene' % wmeta['scene_depth_worst_mm'])
        chk['passed'] = not why
    print('start check: relation vs retarget %.1f mm %.1f deg, fingers vs retarget (T I M R L) %s deg, reference frame 0 deepest %.1f mm%s | %d candidate(s) settled%s' % (
        chk['rel_vs_retarget_mm'], chk['rel_vs_retarget_deg'], chk['finger_vs_retarget_deg'], chk['ref0_deepest_mm'], '' if a.table_clear is None else ', robot in the scene %.1f mm (search)' % tab, tried,
        '' if not lim else (' | PASS' if chk['passed'] else ' | FAILED: %s%s' % ('; '.join(why), '' if a.table_clear is None else ' (table clear %g mm)' % a.table_clear))))
    fgm = None
    if FG is not None:   # end-point warp of the relation and the fingers into the CSV grip
        Lf_ = np.asarray(FG['rel_settled'], float); dL = np.linalg.inv(Lk[-1])@Lf_; rvl, tl = Rot.from_matrix(dL[:3, :3]).as_rotvec(), dL[:3, 3]
        Lk = np.stack([Lk[i]@T_(Rot.from_rotvec(al[i]*rvl).as_matrix(), al[i]*tl) for i in range(K)])
        jlo, jhi = m.jnt_range[m.actuator_trnid[fin, 0], 0], m.jnt_range[m.actuator_trnid[fin, 0], 1]
        qf = np.clip(qf+al[:, None]*(np.asarray(FG['q_fit'])-qf[-1]), jlo, jhi); cf = cmd[:, len(arm):]; cmd[:, len(arm):] = np.clip(cf+al[:, None]*(np.asarray(FG['cmd'])-cf[-1]), lo, hi)
        fgm = dict(file=str(a.final_grip), blend_s=a.final_blend_s, relation_change_deg=round(float(np.degrees(np.linalg.norm(rvl))), 1), relation_change_mm=round(float(1e3*np.linalg.norm(tl)), 1),
                   finger_change_mean_deg=round(float(np.degrees(np.abs(np.asarray(FG['q_fit'])-qt_k[-1]).mean())), 1), q_vs_csv_mean_rad=round(float(np.abs(np.asarray(FG['q_fit'])-np.asarray(FG['q_real'])).mean()), 3))
        print('final grip: relation warp %.0f deg %.0f mm, fingers %.0f deg mean, over the last %.1f s' % (fgm['relation_change_deg'], fgm['relation_change_mm'], fgm['finger_change_mean_deg'], a.final_blend_s))
    cmd, Lk, qf, con_k, Dk, QA = cmd[idx], Lk[idx], qf[idx], con_k[idx], Dk[idx], QA[idx]; mf = Pre+K
    if a.settle_fade > 0:   # step 0 stays the settled start; from --settle-fade s on the relation is the retargeted one (retargeted start relation . motion; not Lpin: closing on the pinned pipette already pushes the wrist ~1 mm off)
        dS_ = np.linalg.inv(Ls)@np.linalg.inv(W0p); rvs_, ts_ = Rot.from_matrix(dS_[:3, :3]).as_rotvec(), dS_[:3, 3]; af_ = np.clip(np.arange(len(Lk))*.02/a.settle_fade, 0, 1); af_ = af_*af_*(3-2*af_); Li_ = np.linalg.inv(Ls)
        Lk = np.stack([Ls@T_(Rot.from_rotvec(af_[j]*rvs_).as_matrix(), af_[j]*ts_)@Li_@Lk[j] for j in range(len(Lk))])
    zw = np.array([-(L_[:3, 2]@L_[:3, 3]) for L_ in Lk]); ang = np.degrees([np.linalg.norm(MS.log_rot(Ls[:3, :3].T@L_[:3, :3])) for L_ in Lk])
    twd = np.degrees([np.arctan2(R_[1, 0]-R_[0, 1], R_[0, 0]+R_[1, 1]) for R_ in np.einsum('ji,njk->nik', Ls[:3, :3], Lk[:, :3, :3])])
    Og = Ws@Dk[-1]@Lk[-1]; tilt_end = float(np.degrees(np.arccos(np.clip(Og[2, 2], -1, 1))))
    meta = dict(source='build_video_ref.py', video=json.loads(str(Rt['meta'])).get('video'), retarget=str(a.retarget), window=[w0, w1], fps=fps, slow=a.slow, pre_s=a.pre_s, hold_s=a.hold_s,
                motion_s=round((K-1)*.02, 2), frames=int(len(idx)), axial_mm=round(float((zw[-1]-zw[0])*1e3), 1), axial_range_mm=[round(float((zw-zw[0]).min()*1e3), 1), round(float((zw-zw[0]).max()*1e3), 1)],
                turn_vs_hand_end_deg=round(float(ang[-1]), 1), turn_vs_hand_max_deg=round(float(ang.max()), 1), twist_end_deg=round(float(twd[-1]), 1),
                pipette_tilt_end_deg=round(tilt_end, 1), wrist=wmeta, final_grip=fgm, start=dict(place=place.tolist(), heading_deg=yd, ik_mm=round(ep, 1), ik_deg=round(er, 1), drift_mm=round(drift[0], 1), drift_deg=round(drift[1], 1),
                contacts=links, deepest_mm=round(pen, 1), check=chk), contact_share=dict(zip(['thumb', 'index', 'middle', 'ring', 'little'], con_k[Pre:mf].mean(0).round(2).tolist())), task=str(a.task))
    names = [acts[i] for i in act]
    np.savez_compressed(a.out+'_ref.npz', act_names=np.array(names), cmd=cmd.astype(np.float32), Lp=Lk[:, :3, 3].astype(np.float32), LR=Lk[:, :3, :3].astype(np.float32),
                        qf=qf.astype(np.float32), motion_frames=mf, contact=con_k, meta=json.dumps(meta), **({'Wd': Dk.astype(np.float32), 'qarm': QA.astype(np.float32)} if a.wrist == 'video' else {}))
    np.savez_compressed(a.out+'_start.npz', qpos=q0[None], cmd=c0[None], take=np.array(['video']), frame=np.array([w0]))
    gi = dict(finger_names=[acts[i] for i in fin], **meta)
    np.savez_compressed(a.out+'_goal.npz', j=np.array([0]), kind=np.array([0]), value=np.array([meta['axial_mm']]), L=Lk[-1][None], q=qf[-1][None], dz_world_mm=np.array([float((Og[2, 3]-Os[2, 3])*1e3)]),
                        axis_up=np.array([float(Os[2, 2])]), info=json.dumps(gi))
    print(json.dumps(meta, indent=1))
    if not a.replay: return
    nsub = int(round(.02/m.opt.timestep)); ov = M['ov']; mass = float(m.body_subtreemass[ob])
    for voc in a.voc:
        mujoco.mj_resetData(m, d); d.qpos[:] = q0; d.ctrl[:] = c0; mujoco.mj_forward(m, d); rows, QR, EG = [], [], []
        for t in range(len(idx)):
            d.ctrl[act] = cmd[t]
            for _ in range(nsub):
                d.xfrc_applied[ob, :3] = voc*mass*np.array([0., 0., 9.81])-voc*5.*mass*d.qvel[ov:ov+3]; mujoco.mj_step(m, d)
            Wt, Ot = body_T(m, d, wb), body_T(m, d, ob); Lt = np.linalg.inv(Wt)@Ot
            rows.append((t*.02, np.linalg.norm(Lt[:3, 3]-Lk[t][:3, 3])*1e3, np.degrees(np.linalg.norm(MS.log_rot(Lk[t][:3, :3].T@Lt[:3, :3]))), np.linalg.norm(Ot[:3, 3]-Wt[:3, 3])*1e3,
                         np.linalg.norm(Wt[:3, 3]-Ws[:3, 3])*1e3, len(MS.contacts()[0]), np.linalg.norm(Wt[:3, 3]-(Ws@Dk[t])[:3, 3])*1e3,
                         np.degrees(np.linalg.norm(MS.log_rot((Ws@Dk[t])[:3, :3].T@Wt[:3, :3])))))
            QR.append(d.qpos.copy()); EG.append((np.linalg.norm(Lt[:3, 3]-Lk[-1][:3, 3])*1e3, np.degrees(np.linalg.norm(MS.log_rot(Lk[-1][:3, :3].T@Lt[:3, :3])))))
        r = np.array(rows); drop = np.flatnonzero(r[:, 3] > 180)
        if a.save_replay and voc == a.voc[0]:
            EG_ = np.array(EG); held = not len(drop); ok = held and EG_[-1, 0] < 6. and EG_[-1, 1] < 10.
            np.savez_compressed(a.save_replay, qpos=np.array(QR, np.float32)[:, None], wrist=r[:, 6:7], rel_mm=EG_[:, :1], rel_deg=EG_[:, 1:2], pick=np.array([0]), cls=np.array([0]), cls_names=np.array(['regrasp']),
                                prog=np.zeros((1, 2)), first=np.array([len(QR)]), held=np.array([held]), ok=np.array([ok]), goalL=Lk[-1][None], goal_q=qf[-1][None], start_j=np.array([0]), ckpt='open-loop reference replay', voc=voc, dr=False)
        print('replay voc %.1f: %s | relation error vs the reference p50 %.1f mm %.1f deg, end %.1f mm %.1f deg | contacts p50 %d | wrist vs its target p50 %.1f mm %.1f deg, max %.1f mm %.1f deg' % (
            voc, 'DROP at %.2f s' % r[drop[0], 0] if len(drop) else 'held', np.median(r[:, 1]), np.median(r[:, 2]), r[-1, 1], r[-1, 2], np.median(r[:, 5]), np.median(r[:, 6]), np.median(r[:, 7]), r[:, 6].max(), r[:, 7].max()))
        for tt in np.arange(0, len(idx)*.02, .5):
            i_ = min(int(round(tt/.02)), len(r)-1); print('   t %.1f s  relation err %5.1f mm %5.1f deg | contacts %d | wrist err %5.1f mm %4.1f deg' % (r[i_, 0], r[i_, 1], r[i_, 2], r[i_, 5], r[i_, 6], r[i_, 7]))


if __name__ == '__main__':
    main()
