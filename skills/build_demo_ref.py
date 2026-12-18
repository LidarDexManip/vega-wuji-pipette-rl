"""(12-07, user: "what if you pick one as the reference and give it? ... out of human demonstration" -> "yeah") ONE human demo window as the
reference of the single-motion in-hand slide (skills/inhand_goal.py, ihg.ref).

Picked (12-07): vertical_2 3.40-4.75 s of the 12-02 HF release (skills/data/skill_series.npz, speed 1.0, pipette pose confident): the fingers
push the pipette ~28 mm up through the hand while the wrist stays (13 mm, height -4 mm); pipette axis vs the hand <= 15 deg. (The other 3-4 cm
"slides" of vertical_1 / 2 are mostly the wrist moving up along a still pipette, or slides with 30+ deg turns in the hand; the 12-06 takes
have no pipette pose.)

Start = the settled demo grip of that frame (skills/data/skill_starts.npz, make_skill_starts.py: demo grip + fingers, IK arm, pin / free
settle). Reference per 50 Hz frame (demo time stretched x --slow, then --hold-s of the last frame):
  relation   pipette in the wrist frame R_k = R_0 . D_0^-1 D(t_k), D = the demo's pipette in its wrist frame, R_0 = the settled start's: the demo's
             motion of the pipette relative to the hand, in the pipette's own frame (a slide along its axis stays one); the turn about the
             pipette's own axis is removed (swing kept; the demo roll estimate is noise) unless --keep-roll
  fingers    command = the start's finger command + (q_demo(t_k) - q_demo(t_0)); posture target = the start's settled joints + the same change
  arm        the start's command (wrist fixed, user: "the wrist doesn't move too much ... the same position in the world")
Outputs (prefix): <out>_ref.npz (act_names, cmd (T, 27), Lp (T, 3), LR (T, 3, 3), qf (T, 20), motion_frames, meta), <out>_start.npz (qpos, cmd: one
start, the starts format of inhand_goal) and <out>_goal.npz (one axial goal = the last frame, the goals format of make_inhand_goals.py).
--replay: open-loop physics check in CPU MuJoCo (the reference command played, no residual; VOC = gravity compensation of the pipette x
--voc): tracking error of the relation, slide progress, drop.
   .venv-rl-head/bin/python -I skills/build_demo_ref.py tasks/task_p01L4vtec_left_take4 skills/data/demo_ref_v2 --replay"""
import argparse, json
from pathlib import Path
import numpy as np, mujoco
from scipy.spatial.transform import Rotation as Rot, Slerp
from scipy.ndimage import gaussian_filter1d
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from hand_pose_grip import HandFit, load_pose, FINGERS

ROOT = Path(__file__).resolve().parents[1]


def T_(R, p): M = np.eye(4); M[:3, :3] = R; M[:3, 3] = p; return M


def body_T(m, d, b): return T_(d.xmat[b].reshape(3, 3), d.xpos[b])


def index_rule(m, q0, Lk, qf, fq, fn, mode='weak', tol=1e-3, step=.02, max_rad=.6, spread=6, rounds=4):
    """(12-07, user: "when middle, ring and little finger is not in contact with the pipette, the index finger must be in contact with the
    pipette"; "this rule is only apply to the reference") Check the reference frames (kinematic: wrist at q0, pipette at the relation Lk[k],
    fingers qf[k]; a finger is in contact when any of its links is within tol of the pipette body). Violated = middle, ring and pinky all off
    ('weak'; 'strict' = any of them off) while the index is off too. Fix: at each violating frame the index closes along its press direction
    (HandFit.press_dir_at: the distal link into the pipette, its other touching links kept) in `step` rad until it touches (<= max_rad); the
    correction is spread over +-spread frames (nearest-frame hold, then a Gaussian) so it ramps in / out; repeated until no frame violates.
    Returns the corrected qf, the index correction (T, 20) and a report."""
    hf = HandFit(m, mujoco.MjData(m), fq, fn, qf[0]); hf.use_arm(q0); fo = np.array(hf.finger_of); T = len(qf)
    def on(k, x):
        hf.set(x, Lk[k]); D = hf.dists(); return np.array([(D[fo == f] < tol).any() for f in FINGERS])
    def viol(A):
        mrp = A[:, 2:].any(1) if mode == 'weak' else A[:, 2:].all(1); return ~mrp & ~A[:, 1]
    corr = np.zeros_like(qf); A = np.array([on(k, qf[k]) for k in range(T)]); v0 = viol(A); rep = dict(mode=mode, tol_mm=tol*1e3, violated_frames=int(v0.sum()))
    for _ in range(rounds):
        A = np.array([on(k, qf[k]+corr[k]) for k in range(T)]); v = viol(A)
        if not v.any(): break
        need = np.zeros_like(qf)
        for k in np.flatnonzero(v):
            x = qf[k]+corr[k]; add = 0.
            while add < max_rad and not on(k, x)[1]:
                hf.set(x, Lk[k]); x = np.clip(x+step*hf.press_dir_at(hf.d.qpos.copy(), 1), hf.lo, hf.hi); add += step
            need[k] = x-(qf[k]+corr[k])
        idx = np.flatnonzero(v); near = np.array([idx[np.abs(idx-k).argmin()] for k in range(T)]); hold = np.where((np.abs(near-np.arange(T)) <= spread)[:, None], need[near], 0.)
        inc = gaussian_filter1d(hold, spread/2., axis=0, mode='nearest')   # smooth ramp in / out
        for k in idx: inc[k] = np.where(np.abs(inc[k]) < np.abs(need[k]), need[k], inc[k])   # the violating frames get at least what they need
        corr = corr+inc
    A = np.array([on(k, qf[k]+corr[k]) for k in range(T)]); v1 = viol(A)
    rep.update(after_fix=int(v1.sum()), frames_corrected=int((np.abs(corr).max(1) > 1e-6).sum()), max_correction_deg=round(float(np.degrees(np.abs(corr).max())), 1),
               mrp_all_off_frames=int((~A[:, 2:].any(1)).sum()), index_on_pct=round(100*float(A[:, 1].mean()), 1))
    return qf+corr, corr, rep


def main():
    p = argparse.ArgumentParser(); p.add_argument('task', type=Path); p.add_argument('out')
    p.add_argument('--series', default='skills/data/skill_series.npz'); p.add_argument('--starts', default='skills/data/skill_starts.npz')
    p.add_argument('--take', default='vertical_2'); p.add_argument('--t0', type=float, default=3.4); p.add_argument('--t1', type=float, default=4.75)
    p.add_argument('--slow', type=float, default=2.); p.add_argument('--hold-s', type=float, default=1.5); p.add_argument('--smooth-frames', type=float, default=2.)
    p.add_argument('--keep-roll', action='store_true', help='keep the demo roll about the pipette axis (default: removed, unreliable)')
    p.add_argument('--replay', action='store_true'); p.add_argument('--voc', type=float, nargs='+', default=[0., 1.])
    p.add_argument('--poses', help='(12-07) start / goal of hp_ref_poses.py (the CSV holding pose, settled, palm + 5 distal touching): the relation goes from the '
                   'start to the goal with the demo slide timing, the fingers blend start -> goal (+ --demo-fingers x the demo finger motion off that trend)')
    p.add_argument('--demo-fingers', type=float, default=0., help='(12-07, --poses) scale of the demo finger motion added to the start -> goal blend (0 = plain blend)')
    p.add_argument('--progress', default='slide', choices=['slide', 'twist'], help='(12-07, --poses) the demo progress s(t) that times the start -> goal '
                   'relation: slide = the pipette moving along its axis vs the hand; twist = its turn about its own axis vs the hand (rotation references)')
    p.add_argument('--interp', default='lerp', choices=['lerp', 'screw'], help='(12-07, --poses) relation start -> goal: lerp position + slerp rotation, or the screw '
                   'motion (matrix log of L0^-1 Lg: a turn about the barrel axis stays one)')
    p.add_argument('--ix-rule', default='weak', choices=['weak', 'strict', 'off'], help='(12-07) index rule on the reference frames (index_rule)')
    p.add_argument('--save-replay', help='(12-07) write the open-loop replay of the first --voc as an eval_ihg-style recording (render_ihg.py input)')
    p.add_argument('--reverse', action='store_true', help='(12-08) play the demo window backwards (its slide runs the other way; the finger gait in '
                   'reverse order): the gait of a slide in the opposite direction from the same single demo window')
    a = p.parse_args(); R_ = lambda x: Path(x) if Path(x).is_absolute() else ROOT/x
    Z = np.load(R_(a.series), allow_pickle=True); S = np.load(R_(a.starts), allow_pickle=True)
    si = [i for i in range(len(S['take'])) if str(S['take'][i]) == a.take and abs(S['frame'][i]*.02-a.t0) < 1e-6]; assert si or a.poses, 'no settled start at %s %.2f s' % (a.take, a.t0); si = si[0] if si else -1
    k = [i for i in range(len(Z['take'])) if str(Z['take'][i]) == a.take and abs(Z['speed'][i]-1) < 1e-6][0]; s0, n = int(Z['starts'][k]), int(Z['lens'][k])
    op, oR, wp, wR, om, qd = (Z[x][s0:s0+n].astype(float) for x in ('op', 'oR', 'wp', 'wR', 'om', 'q'))
    f0, f1 = int(round(a.t0/.02)), int(round(a.t1/.02)); assert om[f0:f1+1].mean() > .9, 'pipette pose not confident in the window'
    D = np.stack([np.linalg.inv(T_(wR[f], wp[f]))@T_(oR[f], op[f]) for f in range(f0, f1+1)])
    if a.reverse: D = D[::-1].copy(); qd = qd.copy(); qd[f0:f1+1] = qd[f0:f1+1][::-1].copy()   # (12-08) the window played backwards
    Dl = np.linalg.inv(D[0])@D   # demo motion, pipette frame
    tr = gaussian_filter1d(Dl[:, :3, 3], a.smooth_frames, axis=0, mode='nearest'); rv = gaussian_filter1d(Rot.from_matrix(Dl[:, :3, :3]).as_rotvec(), a.smooth_frames, axis=0, mode='nearest')
    tr -= tr[0]; rv -= rv[0]
    Rr = Dl[:, :3, :3]; tw = gaussian_filter1d(np.unwrap(np.arctan2(Rr[:, 1, 0]-Rr[:, 0, 1], Rr[:, 0, 0]+Rr[:, 1, 1])), a.smooth_frames, mode='nearest'); tw -= tw[0]   # (12-07) demo twist about the pipette axis
    if not a.keep_roll:   # the demo's roll about the pipette axis is estimate noise (12-04/05): keep only the swing (the axis direction change vs the hand)
        Q = Rot.from_rotvec(rv).as_quat(); tq = np.zeros_like(Q); tq[:, 2], tq[:, 3] = Q[:, 2], Q[:, 3]; tq /= np.linalg.norm(tq, axis=1, keepdims=True)   # twist about z (x, y, z, w)
        rv = (Rot.from_quat(Q)*Rot.from_quat(tq).inv()).as_rotvec()   # swing = R . twist^-1
    qs = gaussian_filter1d(qd[f0:f1+1], a.smooth_frames, axis=0, mode='nearest'); dq = qs-qs[0]; tw_k = None
    # time stretch: motion frames at 50 Hz over (t1 - t0) x slow
    K = int(round((a.t1-a.t0)*a.slow/.02))+1; u = np.linspace(0, len(tr)-1, K)
    tr_k = np.stack([np.interp(u, np.arange(len(tr)), tr[:, i]) for i in range(3)], 1)
    rk = Slerp(np.arange(len(rv)), Rot.from_rotvec(rv))(u).as_matrix(); dq_k = np.stack([np.interp(u, np.arange(len(dq)), dq[:, i]) for i in range(20)], 1); tw_k = np.interp(u, np.arange(len(tw)), tw)
    H = int(round(a.hold_s/.02)); idx = np.r_[np.arange(K), np.full(H, K-1)]
    # robot side
    m = mujoco.MjModel.from_xml_path(str(a.task/'scene.xml')); d = mujoco.MjData(m); acts = [m.actuator(i).name for i in range(m.nu)]
    act = [i for i, nm in enumerate(acts) if nm.startswith(('R_arm', 'r_'))]; fin = [i for i, nm in enumerate(acts) if nm.startswith('r_')]; arm = [acts.index(f'R_arm_j{j}') for j in range(1, 8)]
    fq = np.array([m.jnt_qposadr[m.actuator_trnid[i, 0]] for i in fin]); wb, ob = m.body('right_wrist').id, m.body('right_object').id
    lo, hi = m.actuator_ctrlrange[fin, 0], m.actuator_ctrlrange[fin, 1]; fpos = [act.index(i) for i in fin]; PS = None
    if a.poses:   # (12-07) CSV-pose start / goal: relation start -> goal along the demo slide progress s(t); fingers blend + demo motion off its trend
        PS = np.load(R_(a.poses), allow_pickle=True); q0, c0 = PS['start_q'].astype(float), PS['start_ctrl'].astype(float); cg = PS['goal_ctrl'].astype(float)
        assert np.abs(cg[arm]-c0[arm]).max() < 1e-9, 'goal and start must share the arm command (wrist fixed)'
        d.qpos[:] = q0; mujoco.mj_forward(m, d); W0, O0 = body_T(m, d, wb), body_T(m, d, ob); L0 = np.linalg.inv(W0)@O0; Lg = PS['goal_L'].astype(float)
        sp = -tr_k[:, 2]/(-tr_k[-1, 2]) if a.progress == 'slide' else tw_k/tw_k[-1]; s_k = np.clip(np.maximum.accumulate(sp), 0., 1.)   # demo progress (slide along / twist about the axis); monotone, 0 -> 1
        if a.interp == 'screw':
            from scipy.linalg import expm, logm
            Xi = np.real(logm(np.linalg.inv(L0)@Lg)); Lk = np.stack([L0@expm(s_k[i]*Xi) for i in range(K)])
        else:
            rS = Slerp([0., 1.], Rot.from_matrix(np.stack([L0[:3, :3], Lg[:3, :3]])))(s_k).as_matrix()
            Lk = np.stack([T_(rS[i], (1-s_k[i])*L0[:3, 3]+s_k[i]*Lg[:3, 3]) for i in range(K)])
        r_k = dq_k-s_k[:, None]*dq_k[-1]   # the demo finger motion off its start -> end trend: 0 at both ends
        cmd = np.tile(c0[act], (K, 1)); cmd[:, fpos] = np.clip(c0[fin][None]+s_k[:, None]*(cg[fin]-c0[fin])[None]+a.demo_fingers*r_k, lo, hi)
        qg = PS['goal_q'].astype(float)[fq]; qf = q0[fq][None]+s_k[:, None]*(qg-q0[fq])[None]+a.demo_fingers*r_k
    else:
        q0, c0 = S['qpos'][si].astype(float), S['cmd'][si].astype(float); d.qpos[:] = q0; mujoco.mj_forward(m, d); W0, O0 = body_T(m, d, wb), body_T(m, d, ob); L0 = np.linalg.inv(W0)@O0
        Lk = np.stack([L0@T_(rk[i], tr_k[i]) for i in range(K)])
        cmd = np.tile(c0[act], (K, 1)); cmd[:, fpos] = np.clip(c0[fin]+dq_k, lo, hi)
        qf = q0[fq]+dq_k
    ixr = None
    if a.ix_rule != 'off':   # (12-07) the index rule on the reference: the correction goes into both the posture target and the finger command
        qf, corr, ixr = index_rule(m, q0, Lk, qf, fq, [acts[i] for i in fin], mode=a.ix_rule); cmd[:, fpos] = np.clip(cmd[:, fpos]+corr, lo, hi); print('index rule:', ixr)
    cmd, Lk, qf = cmd[idx], Lk[idx], qf[idx]
    # summary: slide along the pipette axis (the wrist's position along the pipette z, pipette frame), turn of the pipette vs the hand, world height
    zw = np.array([-(L[:3, 2]@L[:3, 3]) for L in Lk]); ang = np.degrees([np.linalg.norm(Rot.from_matrix(L0[:3, :3].T@L[:3, :3]).as_rotvec()) for L in Lk])
    Og = W0@Lk[-1]; dz_world = float((Og[2, 3]-O0[2, 3])*1e3)
    twd = np.degrees([np.arctan2(R_[1, 0]-R_[0, 1], R_[0, 0]+R_[1, 1]) for R_ in np.einsum('ji,njk->nik', L0[:3, :3], Lk[:, :3, :3])])   # (12-07) turn about the pipette axis vs the start
    meta = dict(take=a.take, t0=a.t0, t1=a.t1, slow=a.slow, hold_s=a.hold_s, start_index=int(si), start_links=int(S['links'][si]) if si >= 0 else 6, start_drift_mm=float(S['drift_mm'][si]) if si >= 0 else 0.,
                poses=a.poses, demo_fingers=a.demo_fingers if a.poses else 1., index_rule=ixr, progress=a.progress, interp=a.interp, reverse=a.reverse,
                twist_end_deg=round(float(twd[-1]), 1), twist_max_deg=round(float(twd[np.abs(twd).argmax()]), 1), demo_twist_deg=round(float(np.degrees(tw[-1])), 1),
                motion_s=round((K-1)*.02, 2), frames=int(len(idx)), axial_mm=round(float((zw[-1]-zw[0])*1e3), 1), axial_max_mm=round(float((zw-zw[0]).max()*1e3), 1),
                turn_vs_hand_max_deg=round(float(ang.max()), 1), turn_vs_hand_end_deg=round(float(ang[-1]), 1), dz_world_mm=round(dz_world, 1), axis_up=round(float(O0[2, 2]), 2),
                roll_removed=not a.keep_roll, finger_change_max_rad=round(float(np.abs(dq_k).max()), 2), demo_wrist_travel_mm=round(float(np.linalg.norm(wp[f1]-wp[f0])*1e3), 1))
    names = [acts[i] for i in act]
    np.savez_compressed(a.out+'_ref.npz', act_names=np.array(names), cmd=cmd.astype(np.float32), Lp=Lk[:, :3, 3].astype(np.float32), LR=Lk[:, :3, :3].astype(np.float32),
                        qf=qf.astype(np.float32), motion_frames=K, meta=json.dumps(meta))
    np.savez_compressed(a.out+'_start.npz', qpos=q0[None], cmd=c0[None], take=np.array([a.take]), frame=np.array([f0]))
    gi = dict(finger_names=[acts[i] for i in fin], source='build_demo_ref.py', **meta)
    rollg = a.progress == 'twist'   # (12-07) a rotation reference: goal kind 1 (roll), value = its turn about the axis (deg)
    np.savez_compressed(a.out+'_goal.npz', j=np.array([0]), kind=np.array([1 if rollg else 0]), value=np.array([meta['twist_end_deg'] if rollg else meta['axial_mm']]), L=Lk[-1][None], q=qf[-1][None], dz_world_mm=np.array([dz_world]),
                        axis_up=np.array([float(O0[2, 2])]), info=json.dumps(gi))
    print(json.dumps(meta, indent=1))
    if not a.replay: return
    # open-loop physics replay (CPU): reference command, no residual, VOC = gravity compensation of the pipette (x voc)
    nsub = int(round(.02/m.opt.timestep)); oj = m.body('right_object').jntadr[0]; ov = int(m.jnt_dofadr[oj]); mass = float(m.body_subtreemass[ob])
    for voc in a.voc:
        mujoco.mj_resetData(m, d); d.qpos[:] = q0; d.ctrl[:] = c0; mujoco.mj_forward(m, d); rows = []; QR = []; EG = []
        for t in range(len(idx)):
            d.ctrl[act] = cmd[t]
            for _ in range(nsub):
                d.xfrc_applied[ob, :3] = voc*mass*np.array([0., 0., 9.81])-voc*5.*mass*d.qvel[ov:ov+3]; mujoco.mj_step(m, d)
            W, O = body_T(m, d, wb), body_T(m, d, ob); L = np.linalg.inv(W)@O
            e_p = np.linalg.norm(L[:3, 3]-Lk[t][:3, 3])*1e3; e_r = np.degrees(np.linalg.norm(Rot.from_matrix(Lk[t][:3, :3].T@L[:3, :3]).as_rotvec()))
            z = -(L[:3, 2]@L[:3, 3]); rows.append((t*.02, e_p, e_r, (z-zw[0])*1e3, np.linalg.norm(O[:3, 3]-W[:3, 3])*1e3, np.linalg.norm(W[:3, 3]-W0[:3, 3])*1e3))
            QR.append(d.qpos.copy()); EG.append((np.linalg.norm(L[:3, 3]-Lk[-1][:3, 3])*1e3, np.degrees(np.linalg.norm(Rot.from_matrix(Lk[-1][:3, :3].T@L[:3, :3]).as_rotvec()))))
        r = np.array(rows); drop = np.flatnonzero(r[:, 4] > 180)
        if a.save_replay and voc == a.voc[0]:   # (12-07) eval_ihg.py --record format, one world (render_ihg.py input)
            EG_ = np.array(EG); held = not len(drop); ok = held and EG_[-1, 0] < 6. and EG_[-1, 1] < 10.
            np.savez_compressed(a.save_replay, qpos=np.array(QR, np.float32)[:, None], wrist=r[:, 5:6], rel_mm=EG_[:, :1], rel_deg=EG_[:, 1:2], pick=np.array([0]), cls=np.array([0]),
                                cls_names=np.array(['ro_l' if a.progress == 'twist' else 'ax_up']), prog=np.array([[r[-1, 3]/meta['axial_mm'], r[:, 3].max()/meta['axial_mm']]]), first=np.array([len(QR)]), held=np.array([held]),
                                ok=np.array([ok]), goalL=Lk[-1][None], goal_q=qf[-1][None], start_j=np.array([0]), ckpt='open-loop reference replay', voc=voc, dr=False)
            print('saved replay', a.save_replay)
        print('replay voc %.1f: %s | end: relation err %.1f mm %.1f deg, slide %.1f of %.1f mm (%.0f %%), wrist moved %.1f mm' % (
            voc, 'DROP at %.2f s' % r[drop[0], 0] if len(drop) else 'held', r[-1, 1], r[-1, 2], r[-1, 3], meta['axial_mm'], 100*r[-1, 3]/meta['axial_mm'], r[-1, 5]))
        for tt in (0, .5, 1., 1.5, 2., 2.5, 3., 3.5, 4.):
            i_ = min(int(round(tt/.02)), len(r)-1); print('   t %.1f s  ref slide %5.1f mm | actual slide %5.1f mm | relation err %5.1f mm %5.1f deg' % (r[i_, 0], (zw[i_]-zw[0])*1e3, r[i_, 3], r[i_, 1], r[i_, 2]))


if __name__ == '__main__':
    main()
