"""(12-08, user: "could you generate one hand reference for each categories") ONE feed-forward hand reference per AMP category of
skills/label_skill8.py (up, down, cw, ccw, ungrasp, regrasp, flip_out, flip_in), each from a real demo segment of that category, on the
shared CSV-pose start (skills/data/hp_ref_a24_poses.npz: the basic holding pose, settled, palm + 5 distal touching). The reference is the
feed-forward finger command only (skills/inhand_goal.py ref_mode 'ff'): how the fingers move for that category, not how far - the goal
reward decides the distance and the policy's residual makes up each goal's own grip.

Segment choice (50 Hz skill4obj series, speed 1; label runs with gaps <= 5 frames bridged, each run starting W frames before its first label):
  up / down       pipette pose usable throughout, |slide along its own axis| in [slide_lo, slide_hi] mm, finger-driven (the wrist moved along
                  the pipette axis < 30 % of the slide), swing < 15 deg, |twist| < 25 deg; best = slide closest to slide_ref, then least swing
  cw / ccw        usable throughout, |twist| in [tw_lo, tw_hi] deg, |slide| < 8 mm, swing < 20 deg, twist steadily one way; best = twist closest to tw_ref
  ungrasp/regrasp grasp takes, summed flexion change >= clo_min rad, as monotone as possible; best = largest steady change
  flip_out / in   flip takes, the flip events (axis turn > 120 deg, run on to the largest turn within 1.5 s); best = the most usable frames inside, then the turn closest to 180 deg
Robot reference (time x slow, then hold_s of the last frame; Gaussian smoothing smooth_frames):
  fingers   up / down / cw / ccw / flips: start command + demo_fingers x (the demo finger change minus its start -> end trend: 0 at both ends,
            the gait only - the end grip differs per goal by <= 0.15 rad, within the residual); ungrasp: start + the demo change (ends open);
            regrasp: start + (the change - its total) (starts open, ends at the start grip)
  pipette   relation R_k = R_0 . D_0^-1 D(t_k) (demo pipette in its wrist frame; gaps filled by interpolation): unused by ff mode, kept for the
            kinematic contact check, the index rule and the render. Roll about the axis removed except for cw / ccw (their point).
  arm       the start's command (wrist fixed)
--replay: open-loop replay (CPU MuJoCo, VOC 0 and 1, no residual; off by default): held?, slide / twist / swing of the pipette vs the hand (does the reference alone move
it the category's way?). Outputs per category <out>_<cat>_{ref,start,goal}.npz (build_demo_ref.py formats; render_ihg.py --ref works),
<out>_<cat>_replay.npz (with --replay: eval_ihg --record format, VOC 0) and <out>_all_ref.npz (cmd (8, T, 27), padded with the hold; names; meta list).
   .venv-rl-head/bin/python -I skills/build_cat_refs.py tasks/task_p01L4vtec_left_take4 skills/data/catref"""
import argparse, json, sys
from pathlib import Path
import numpy as np, mujoco
from scipy.spatial.transform import Rotation as Rot, Slerp
from scipy.ndimage import gaussian_filter1d
sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_demo_ref import T_, body_T, index_rule
from hand_pose_grip import HandFit, FINGERS

ROOT = Path(__file__).resolve().parents[1]
NAMES = ['up', 'down', 'cw', 'ccw', 'ungrasp', 'regrasp', 'flip_out', 'flip_in']


def twist_of(R): return np.arctan2(R[..., 1, 0]-R[..., 0, 1], R[..., 0, 0]+R[..., 1, 1])


def runs_of(lab, c, gap=5):
    on = np.flatnonzero(lab == c)
    return [] if not len(on) else np.split(on, np.flatnonzero(np.diff(on) > gap)+1)


def main():
    p = argparse.ArgumentParser(); p.add_argument('task', type=Path); p.add_argument('out')
    p.add_argument('--series', default='skills/data/skill4obj_series_50hz.npz'); p.add_argument('--labels', default='skills/data/skill8h_labels_50hz.npz')
    p.add_argument('--poses', default='skills/data/hp_ref_a24_poses.npz'); p.add_argument('--cats', default=','.join(NAMES))
    p.add_argument('--slow', type=float, default=2.); p.add_argument('--hold-s', type=float, default=1.5); p.add_argument('--smooth-frames', type=float, default=2.)
    p.add_argument('--demo-fingers', type=float, default=.5); p.add_argument('--slide-lo', type=float, default=12.); p.add_argument('--slide-hi', type=float, default=30.)
    p.add_argument('--slide-ref', type=float, default=20.); p.add_argument('--tw-lo', type=float, default=40.); p.add_argument('--tw-hi', type=float, default=120.)
    p.add_argument('--tw-ref', type=float, default=70.); p.add_argument('--clo-min', type=float, default=2.); p.add_argument('--ix-rule', default='weak', choices=['weak', 'strict', 'off'])
    p.add_argument('--finger-mode', default='gait', choices=['gait', 'full_return', 'demo', 'raw'], help='(12-09) slides / turns / flips: gait = the demo change minus its start -> end trend (0 at both '
                   'ends); full_return = the whole demo change during the motion (direction-specific drift kept), then back to the start grip over --return-s of the hold while the pipette stays')
    p.add_argument('--unaugment', action='store_true', help='(12-09) divide the release finger angles by its per-joint curl multipliers (HF config.json: curl x1.3, thumb MCP / IP x1.5) = the raw glove angles')
    p.add_argument('--hf-config', default=str(Path.home()/'Downloads/wuji-glove-demo_hf_new/config.json'))
    p.add_argument('--reg-every', type=int, default=3, help='(demo mode) every n-th demo frame in the registration fit'); p.add_argument('--reg-max-mm', type=float, default=40.)
    p.add_argument('--return-s', type=float, default=.6); p.add_argument('--tag', default='', help='suffix of the category in the output names (e.g. full -> <out>_upfull_*)')
    p.add_argument('--replay', action='store_true', help='open-loop physics replay (off by default; user 12-08: "no need to check physics")')
    p.add_argument('--voc', type=float, nargs='+', default=[0., 1.]); p.add_argument('--pick', default='', help='override, e.g. up=vertical_13:5.2:6.4 (take:t0:t1, speed 1)')
    a = p.parse_args(); R_ = lambda x: Path(x) if Path(x).is_absolute() else ROOT/x
    Z = np.load(R_(a.series)); L8 = np.load(R_(a.labels)); lab_all = L8['lab']; W = int(json.loads(str(L8['meta']))['W'])
    info = json.loads(str(Z['info'])); dfn = info['finger_names']; dfn = eval(dfn) if isinstance(dfn, str) else dfn
    flex = [i for i, n in enumerate(dfn) if 'abd' not in n]
    st, ln, tk, kd, sp = Z['starts'], Z['lens'], Z['take'], Z['kind'], Z['speed']
    picks = dict(x.split('=') for x in a.pick.split(',') if x)

    # ---- robot side
    m = mujoco.MjModel.from_xml_path(str(a.task/'scene.xml')); d = mujoco.MjData(m); acts = [m.actuator(i).name for i in range(m.nu)]
    act = [i for i, nm in enumerate(acts) if nm.startswith(('R_arm', 'r_'))]; fin = [i for i, nm in enumerate(acts) if nm.startswith('r_')]
    assert [acts[i][2:] for i in fin] == [n[2:] for n in dfn], 'demo finger order != robot finger order'
    fq = np.array([m.jnt_qposadr[m.actuator_trnid[i, 0]] for i in fin]); wb, ob = m.body('right_wrist').id, m.body('right_object').id
    lo, hi = m.actuator_ctrlrange[fin, 0], m.actuator_ctrlrange[fin, 1]; fpos = [act.index(i) for i in fin]; fn_r = [acts[i] for i in fin]
    PS = np.load(R_(a.poses), allow_pickle=True); q0, c0 = PS['start_q'].astype(float), PS['start_ctrl'].astype(float)
    d.qpos[:] = q0; mujoco.mj_forward(m, d); W0, O0 = body_T(m, d, wb), body_T(m, d, ob); L0 = np.linalg.inv(W0)@O0
    q0_base, c0_base, L0_base = q0.copy(), c0.copy(), L0.copy()   # (12-09) demo mode replaces the start per category
    hf = HandFit(m, mujoco.MjData(m), fq, fn_r, q0[fq]); hf.use_arm(q0); fo = np.array(hf.finger_of)

    def seg_data(i, f0, f1):
        s0 = int(st[i]); sl = slice(s0+f0, s0+f1+1)
        return Z['oL'][sl].astype(float), Z['om'][sl], Z['q'][sl].astype(float), Z['wp'][sl].astype(float), Z['wR'][sl].astype(float)

    def candidates(c):
        cat = NAMES[c]; out = []
        for i in np.flatnonzero(sp == 1.0):
            s0, n = int(st[i]), int(ln[i]); lab = lab_all[s0:s0+n]
            for r in runs_of(lab, c):
                f0, f1 = (int(r[0]), int(r[-1])) if cat.startswith('flip') else (max(int(r[0])-W, 0), int(r[-1]))   # flip labels cover the event itself
                if cat.startswith('flip'):   # the label ends at the first frame past 120 deg: run on to the largest turn (usable frames, <= 1.5 s more)
                    s0_ = int(st[i]); oLt = Z['oL'][s0_:s0_+n]; omt = Z['om'][s0_:s0_+n]; a0 = oLt[f0, :3, 2].astype(float)
                    ext = np.arange(f1, min(f1+75, n)); ext = ext[omt[ext]]
                    if len(ext): f1 = int(ext[np.argmax(np.arccos(np.clip(oLt[ext, :3, 2].astype(float)@a0, -1, 1)))])
                if f1-f0 < 15: continue
                oL, om, q, wp, wR = seg_data(i, f0, f1); R0 = oL[0, :3, :3]
                row = dict(i=int(i), take=str(tk[i]), f0=f0, f1=f1, t0=f0*.02, t1=f1*.02, dur=(f1-f0)*.02, usable=float(om.mean()))
                if cat in ('up', 'down', 'cw', 'ccw'):
                    if not om.all(): continue
                    D = np.einsum('ji,njk->nik', R0, oL[:, :3, :3]); slide = float((R0.T@(oL[-1, :3, 3]-oL[0, :3, 3]))[2]*1e3)
                    tw = np.degrees(np.unwrap(twist_of(D))); swing = float(np.degrees(np.arccos(np.clip(D[:, 2, 2], -1, 1))).max())
                    ax_w = wR[0]@R0[:, 2]; wfrac = abs((wp[-1]-wp[0])@ax_w*1e3)/max(abs(slide), 1e-3)
                    row.update(slide_mm=round(slide, 1), twist_deg=round(float(tw[-1]), 1), swing_max_deg=round(swing, 1), wrist_frac=round(float(wfrac), 2))
                    if cat in ('up', 'down'):
                        ok = a.slide_lo <= abs(slide) <= a.slide_hi and wfrac < .3 and swing < 15 and abs(tw[-1]) < 25 and row['dur'] <= 2.5
                        score = abs(abs(slide)-a.slide_ref)+.3*swing+.1*abs(tw[-1])
                    else:
                        dtw = np.diff(tw); steady = float((np.sign(dtw) == np.sign(tw[-1])).mean()); row['steady'] = round(steady, 2)
                        ok = a.tw_lo <= abs(tw[-1]) <= a.tw_hi and abs(slide) < 8 and swing < 20 and row['dur'] <= 2.5
                        score = abs(abs(tw[-1])-a.tw_ref)/3.+.5*swing+abs(slide)+20*(1-steady)
                elif cat in ('ungrasp', 'regrasp'):
                    if str(kd[i]) != 'grasp': continue
                    cl = q[:, flex].sum(1); dc = float(cl[-1]-cl[0]); sgn = -1 if cat == 'ungrasp' else 1; steady = float((np.sign(np.diff(cl)) == sgn).mean())
                    row.update(closure_change_rad=round(dc, 2), steady=round(steady, 2)); ok = sgn*dc >= a.clo_min and row['dur'] <= 2.5; score = -sgn*dc-3*steady
                else:
                    if str(kd[i]) != 'flip' or not (om[0] and om[-1]): continue
                    A = oL[:, :3, 2]; turn = float(np.degrees(np.arccos(np.clip(A[0]@A[-1], -1, 1))))
                    row.update(axis_turn_deg=round(turn, 1)); ok = turn > 120 and row['dur'] <= 3.; score = -row['usable']*10+abs(180-turn)/30.
                if ok: row['score'] = round(float(score), 3); out.append(row)
        return sorted(out, key=lambda r: r['score'])

    cats = a.cats.split(','); allref = []
    for cat in cats:
        q0, c0, L0 = q0_base.copy(), c0_base.copy(), L0_base.copy()
        raw = a.finger_mode == 'raw'   # (12-09, user: "just use demo on the robot as the reference for feed-forward command and no need to do any process on it")
        c = NAMES.index(cat)
        if cat in picks:
            tk_, t0_, t1_ = picks[cat].split(':'); i = int(np.flatnonzero((tk == tk_) & (sp == 1.0))[0]); sel = dict(i=i, take=tk_, f0=int(round(float(t0_)/.02)), f1=int(round(float(t1_)/.02)), picked='manual')
            cands = [sel]
        else:
            cands = candidates(c); assert cands, f'no demo segment passes the {cat} criteria'; sel = cands[0]
        oL, om, q, wp, wR = seg_data(sel['i'], sel['f0'], sel['f1']); n = len(q)
        if a.unaugment:   # the release stores clip(raw x multiplier, limits); raw = stored / multiplier (exact unless clipped)
            mult = np.asarray(json.load(open(a.hf_config))['per_joint_multiplier'], float); q = q/mult[None]
        # pipette relation (demo, pipette frame at the segment start), gaps interpolated
        u = np.flatnonzero(om)
        if len(u) >= 2:
            pos = np.stack([np.interp(np.arange(n), u, oL[u, k, 3]) for k in range(3)], 1); rot = Slerp(u, Rot.from_matrix(oL[u, :3, :3]))(np.clip(np.arange(n), u[0], u[-1])).as_matrix()
            Dw = np.zeros((n, 4, 4)); Dw[:, :3, :3] = rot; Dw[:, :3, 3] = pos; Dw[:, 3, 3] = 1.
        else: Dw = np.repeat(np.eye(4)[None], n, 0)
        Dl = np.linalg.inv(Dw[0])@Dw; tr = gaussian_filter1d(Dl[:, :3, 3], a.smooth_frames, axis=0, mode='nearest'); tr -= tr[0]
        rv = gaussian_filter1d(Rot.from_matrix(Dl[:, :3, :3]).as_rotvec(), a.smooth_frames, axis=0, mode='nearest'); rv -= rv[0]
        if cat not in ('cw', 'ccw') and not raw:   # the demo roll about the axis is estimate noise: keep only the swing
            Q = Rot.from_rotvec(rv).as_quat(); tq = np.zeros_like(Q); tq[:, 2], tq[:, 3] = Q[:, 2], Q[:, 3]; tq /= np.linalg.norm(tq, axis=1, keepdims=True)
            rv = (Rot.from_quat(Q)*Rot.from_quat(tq).inv()).as_rotvec()
        qs = q.copy() if raw else gaussian_filter1d(q, a.smooth_frames, axis=0, mode='nearest'); dq = qs-qs[0]
        if raw:   # the demo pipette relation as recorded (no registration, no smoothing, roll kept; gaps interpolated only to have a pose to show)
            Dl = np.linalg.inv(Dw[0])@Dw; tr = Dl[:, :3, 3]-Dl[0, :3, 3]; rv = Rot.from_matrix(Dl[:, :3, :3]).as_rotvec()
        K = int(round((n-1)*a.slow))+1; uu = np.linspace(0, n-1, K)
        tr_k = np.stack([np.interp(uu, np.arange(n), tr[:, k]) for k in range(3)], 1); rk = Slerp(np.arange(n), Rot.from_rotvec(rv))(uu).as_matrix()
        dq_k = np.stack([np.interp(uu, np.arange(n), dq[:, k]) for k in range(20)], 1); s = np.linspace(0, 1, K)[:, None]
        demo = a.finger_mode == 'demo'
        if demo:   # (12-09, user: "use demo on robot as the reference") the glove's own finger angles + the demo pipette relation, registered
            from scipy.optimize import least_squares
            hf_ = HandFit(m, mujoco.MjData(m), fq, fn_r, q0[fq]); hf_.use_arm(q0); must = np.isin(np.arange(len(hf_.hand)), hf_.must)
            Dsm = Dw.copy(); Dsm[:, :3, 3] = gaussian_filter1d(Dw[:, :3, 3], a.smooth_frames, axis=0, mode='nearest')
            fr = np.arange(0, n, max(a.reg_every, 1)); fr = fr[om[fr]] if om[fr].any() else fr
            def Tx(x): X = np.eye(4); X[:3, :3] = Rot.from_rotvec(x[3:]).as_matrix(); X[:3, 3] = x[:3]*1e-3; return X
            def resid(x):
                out = []
                for k in fr:
                    hf_.set(qs[k], Tx(x)@Dsm[k]); dd = hf_.dists()*1e3
                    out.append(np.r_[10*np.clip(-dd, 0, None), np.where(must, np.clip(dd-2., 0, 30.), 0.)*np.r_[1.][0]])
                return np.r_[np.concatenate(out), .05*x[:3], 5*x[3:]]
            def stats(x):
                pen, con = [], []
                for k in fr:
                    hf_.set(qs[k], Tx(x)@Dsm[k]); dd = hf_.dists()*1e3; pen.append(max(0., -dd.min())); con.append(int((dd[must] < 2.).sum()))
                return round(float(np.median(pen)), 1), round(float(np.max(pen)), 1), round(float(np.mean(con)), 2)
            x0 = np.zeros(6); st0 = stats(x0); lb = np.r_[[-a.reg_max_mm]*3, [-np.radians(30)]*3]; ub = -lb
            sol = least_squares(resid, x0, bounds=(lb, ub), diff_step=1e-2, max_nfev=200); xr = sol.x; st1 = stats(xr)
            reg = dict(shift_mm=np.round(xr[:3], 1).tolist(), rot_deg=np.round(np.degrees(xr[3:]), 1).tolist(), before=dict(pen_p50_mm=st0[0], pen_max_mm=st0[1], palm_tips_touching=st0[2]),
                       after=dict(pen_p50_mm=st1[0], pen_max_mm=st1[1], palm_tips_touching=st1[2]))
            print(cat, 'registration:', reg, flush=True)
            L0 = Tx(xr)@Dsm[0]   # the demo's start relation, registered (replaces the CSV start's)
            q0 = q0.copy(); q0[fq] = qs[0]; W0_ = W0@L0; oqa = int(m.jnt_qposadr[m.body('right_object').jntadr[0]]); q0[oqa:oqa+3] = W0_[:3, 3]
            qq = np.zeros(4); mujoco.mju_mat2Quat(qq, W0_[:3, :3].reshape(-1)); q0[oqa+3:oqa+7] = qq; c0 = c0.copy(); c0[fin] = np.clip(qs[0], lo, hi)
        if raw:   # the demo's own finger angles = the command (absolute); start / arm / camera of the CSV start, pipette = the demo relation as recorded
            L0 = Dw[0]; g = qs[0][None]-q0[fq][None]+dq_k; scale = 1.
        elif demo: g = dq_k; scale = 1.   # absolute demo fingers = the demo's start posture + its change
        elif cat == 'ungrasp': g = dq_k; scale = 1.
        elif cat == 'regrasp': g = dq_k-dq_k[-1]; scale = 1.
        elif a.finger_mode == 'full_return': g = dq_k; scale = a.demo_fingers   # (12-09) the whole demo change (its direction-specific drift kept)
        else: g = dq_k-s*dq_k[-1]; scale = a.demo_fingers   # the gait: 0 at both ends
        Lk = np.stack([L0@T_(rk[k], tr_k[k]) for k in range(K)]); H = int(round(a.hold_s/.02))
        full = a.finger_mode == 'full_return' and cat not in ('ungrasp', 'regrasp')
        if full:   # hold: the fingers go back to the start grip over return_s (smooth step) while the pipette stays at its end pose
            R_ = max(int(round(a.return_s/.02)), 1); h = np.clip(np.arange(1, H+1)/R_, 0, 1); ramp = 1-(3*h**2-2*h**3)
            g = np.concatenate([g, g[-1][None]*ramp[:, None]]); Lk = np.concatenate([Lk, np.repeat(Lk[-1:], H, 0)])
        T_all = len(g); cmd = np.tile(c0[act], (T_all, 1)); cmd[:, fpos] = np.clip(c0[fin][None]+scale*g, lo, hi); qf = q0[fq][None]+scale*g
        if raw: cmd[:, fpos] = np.clip(q0[fq][None]+g, lo, hi)   # the command IS the demo's finger angles (clipped to the actuator range only)
        ixr = None
        if a.ix_rule != 'off' and not raw:
            qf, corr, ixr = index_rule(m, q0, Lk, qf, fq, fn_r, mode=a.ix_rule); cmd[:, fpos] = np.clip(cmd[:, fpos]+corr, lo, hi)
        idx = np.arange(T_all) if full else np.r_[np.arange(K), np.full(H, K-1)]
        if not full: cmd, Lk, qf = cmd[idx], Lk[idx], qf[idx]
        # kinematic contacts along the reference (fingers within 1 mm of the pipette at the reference relation)
        con = []
        for k in range(0, len(idx), 5):
            hf.set(qf[k], Lk[k]); D = hf.dists(); con.append([(D[fo == f] < 1e-3).any() for f in FINGERS])
        con = np.array(con); RL = np.einsum('ji,njk->nik', L0[:3, :3], Lk[:, :3, :3])
        ref_slide = float((L0[:3, :3].T@(Lk[K-1, :3, 3]-L0[:3, 3]))[2]*1e3); ref_tw = float(np.degrees(twist_of(RL[K-1]))); ref_axis = float(np.degrees(np.arccos(np.clip(RL[K-1, 2, 2], -1, 1))))
        meta = dict(category=cat, take=sel['take'], t0=round(sel['f0']*.02, 2), t1=round(sel['f1']*.02, 2), demo=sel, candidates=len(cands), slow=a.slow, hold_s=a.hold_s,
                    demo_fingers=scale, finger_mode='raw demo on the robot (absolute release finger angles, no processing; x slow + hold only)' if raw else 'demo fingers (absolute) + registered demo pipette' if demo else {'ungrasp': 'full change (ends open)', 'regrasp': 'change minus total (starts open)'}.get(cat, 'full change, back to the grip in the hold' if full else 'gait (trend removed)'), registration=reg if demo else None, unaugment=bool(a.unaugment),
                    index_rule=ixr, motion_frames=int(K), frames=int(len(idx)), motion_s=round((K-1)*.02, 2), ref_slide_mm=round(ref_slide, 1), ref_twist_deg=round(ref_tw, 1),
                    ref_axis_turn_deg=round(ref_axis, 1), finger_change_max_rad=round(float(np.abs(scale*g).max()), 2),
                    ref_contacts_mean=round(float(con.sum(1).mean()), 2), ref_frames_with_5plus=round(float((con.sum(1) >= 5).mean()), 2), poses=a.poses, roll_kept=cat in ('cw', 'ccw'))
        names = [acts[i] for i in act]; o = f'{a.out}_{cat}{a.tag}'
        np.savez_compressed(o+'_ref.npz', act_names=np.array(names), cmd=cmd.astype(np.float32), Lp=Lk[:, :3, 3].astype(np.float32), LR=Lk[:, :3, :3].astype(np.float32),
                            qf=qf.astype(np.float32), motion_frames=K, meta=json.dumps(meta))
        np.savez_compressed(o+'_start.npz', qpos=q0[None], cmd=c0[None], take=np.array([sel['take']]), frame=np.array([sel['f0']]))
        kind = 1 if cat in ('cw', 'ccw') else 2 if cat.startswith('flip') else 0
        np.savez_compressed(o+'_goal.npz', j=np.array([0]), kind=np.array([kind]), value=np.array([ref_tw if kind == 1 else ref_slide]), L=Lk[-1][None], q=qf[-1][None],
                            dz_world_mm=np.array([float(((W0@Lk[-1])[2, 3]-O0[2, 3])*1e3)]), axis_up=np.array([float(O0[2, 2])]), info=json.dumps(dict(finger_names=fn_r, source='build_cat_refs.py', **meta)))
        # open-loop replay
        nsub = int(round(.02/m.opt.timestep)); oj = m.body('right_object').jntadr[0]; ov = int(m.jnt_dofadr[oj]); mass = float(m.body_subtreemass[ob]); rep = {}
        for voc in (a.voc if a.replay else []):
            mujoco.mj_resetData(m, d); d.qpos[:] = q0; d.ctrl[:] = c0; mujoco.mj_forward(m, d); QR, rows = [], []
            for t in range(len(idx)):
                d.ctrl[act] = cmd[t]
                for _ in range(nsub):
                    d.xfrc_applied[ob, :3] = voc*mass*np.array([0., 0., 9.81])-voc*5.*mass*d.qvel[ov:ov+3]; mujoco.mj_step(m, d)
                Wt, Ot = body_T(m, d, wb), body_T(m, d, ob); L = np.linalg.inv(Wt)@Ot; Rr = L0[:3, :3].T@L[:3, :3]
                rows.append(((L0[:3, :3].T@(L[:3, 3]-L0[:3, 3]))[2]*1e3, np.degrees(twist_of(Rr)), np.degrees(np.arccos(np.clip(Rr[2, 2], -1, 1))),
                             np.linalg.norm(Ot[:3, 3]-Wt[:3, 3])*1e3, np.linalg.norm(Wt[:3, 3]-W0[:3, 3])*1e3, np.linalg.norm(L[:3, 3]-Lk[t][:3, 3])*1e3,
                             np.degrees(np.linalg.norm(Rot.from_matrix(Lk[t][:3, :3].T@L[:3, :3]).as_rotvec()))))
                QR.append(d.qpos.copy())
            r = np.array(rows); drop = np.flatnonzero(r[:, 3] > 180); held = not len(drop)
            hf.set(QR[-1][fq], np.linalg.inv(body_T(m, d, wb))@body_T(m, d, ob)); Dd = hf.dists(); tips = int(sum((Dd[fo == f] < 1e-3).any() for f in FINGERS))
            rep[f'voc{voc:g}'] = dict(held=held, drop_s=round(float(drop[0]*.02), 2) if len(drop) else None, slide_end_mm=round(float(r[-1, 0]), 1), slide_minmax_mm=[round(float(r[:, 0].min()), 1), round(float(r[:, 0].max()), 1)],
                                      twist_end_deg=round(float(r[-1, 1]), 1), axis_turn_end_deg=round(float(r[-1, 2]), 1), wrist_end_mm=round(float(r[-1, 4]), 1), fingers_touching_end=tips)
            if voc == a.voc[0]:
                np.savez_compressed(o+'_replay.npz', qpos=np.array(QR, np.float32)[:, None], wrist=r[:, 4:5], rel_mm=r[:, 5:6], rel_deg=r[:, 6:7], pick=np.array([0]), cls=np.array([0]),
                                    cls_names=np.array([{0: 'ax_up', 1: 'ro_l', 2: 'flip'}[kind]]), prog=np.zeros((1, 2)), first=np.array([len(QR)]), held=np.array([held]), ok=np.array([False]),
                                    goalL=Lk[-1][None], goal_q=qf[-1][None], start_j=np.array([0]), ckpt=f'open-loop {cat} reference', voc=voc, dr=False)
        if rep: meta['replay'] = rep
        allref.append((cat, cmd, meta))
        print(json.dumps({k: v for k, v in meta.items() if k not in ('poses',)}, default=str), flush=True)
    T = max(len(x[1]) for x in allref); C = np.stack([np.concatenate([x[1], np.repeat(x[1][-1:], T-len(x[1]), 0)]) for x in allref])
    np.savez_compressed(f'{a.out}_all_ref.npz', names=np.array([x[0] for x in allref]), cmd=C.astype(np.float32), act_names=np.array([acts[i] for i in act]),
                        motion_frames=np.array([x[2]['motion_frames'] for x in allref]), frames=np.array([x[2]['frames'] for x in allref]), meta=json.dumps([x[2] for x in allref], default=str))


if __name__ == '__main__':
    main()
