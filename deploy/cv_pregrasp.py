"""Scripted pre-grasp with the wrist CV (no network): bring the physical LEFT hand to the reference's hand pose at --frame (default 2.7 s),
re-anchored to the pipette's MEASURED place, so the pipette sits between the thumb and index as in the reference.

  1. head    the head camera's coarse estimate (deploy/p01_start.py; the hand is moved up and aside first so it does not hide the pipette)
  2. look    the reference hand pose at --look-frame (2.3 s), re-anchored to that estimate by IK: the wrist D405 sees the pipette from there
  3. cv      --n wrist-CV fits (deploy/wrist_cv.py, wide search around the head estimate); must agree to --max-sd-mm / --max-sd-deg
  4. target  the reference hand pose at --frame re-anchored to the CV fit (wrist pose = H(d, th) . FK(qpos_ref[frame]); H: rotation th about
             the pipette's start point, then shift d -- the head camera's / training's stand offset), fingers = the reference + the planner's
             thumb-index aperture at that frame (extras.planner.aperture: +40 mm); IK for the 7 left-arm joints, fingertip clearance checked
  5. verify  the thumb-index gap centre vs the fitted pipette (FK of the measured joints)
Moves are slow GOTOs through the bridge (deploy/hw/bridge.py must run); the physical right arm / hand hold.

  .venv-rl-head/bin/python -I deploy/cv_pregrasp.py [--frame 270] [--skip-head --est DX DY DYAW_DEG] [--then-policy]
  --then-policy: then the DtCV student from that pose (run_student.py --start current --start-frame F; 12-02: fits that do not agree ->
  hand over at the look pose instead)
"""
import argparse, json, math, subprocess, sys, time
from pathlib import Path

import numpy as np
import mujoco

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'deploy'/'hw'), str(ROOT/'rl')]
from deploy.run_student import Link, mode_name, q54, path_clearance     # noqa: E402
from deploy.direct_core import DirectCore                               # noqa: E402
from deploy.wrist_cv import WristCV                                      # noqa: E402
from deploy import wristcam as WC                                        # noqa: E402
import protocol as P, bridge as B                                        # noqa: E402

TASK = ROOT/'tasks/task_p01L4vtec_left_take4'; CFG = ROOT/'rl/configs/student_p01L4Ad2cDtCV.json'
CKPT = ROOT/'rl/runs/student_p01L4Ad2cDtCV_g3/student_p01L4Ad2cDtCV_it289_deploy.pt'
SERIAL = '315122272794'


class Pre:
    def __init__(s):
        s.core = core = DirectCore(CKPT, CFG, TASK); s.m = m = core.mjm; s.d = mujoco.MjData(m); s.r = np.load(TASK/'reference.npz')
        s.qadr = m.jnt_qposadr[m.actuator_trnid[:, 0]]; s.b = m.body('right_wrist').id; s.cols = core.arm_idx[:7]
        s.dofs = m.jnt_dofadr[m.actuator_trnid[s.cols, 0]]; tg = m.geom('furn_table_0').id; s.tz = float(m.geom_pos[tg, 2]+m.geom_size[tg, 2])
        a_ = int(m.jnt_qposadr[m.joint('right_object_joint').id]); s.c = s.r['qpos_ref'][0, a_:a_+2].astype(float)
        s.link = Link(); assert s.link.state(wait=2.) is not None, 'no bridge state'
        s.cv = None

    def fk(s, q):
        d = s.d; d.qpos[:] = s.r['qpos_ref'][0]; d.qpos[s.qadr] = q; mujoco.mj_kinematics(s.m, d); mujoco.mj_comPos(s.m, d)
        T = np.eye(4); T[:3, :3] = d.xmat[s.b].reshape(3, 3); T[:3, 3] = d.xpos[s.b]; return T

    def H(s, dx, dy, th):
        R = np.array([[math.cos(th), -math.sin(th), 0], [math.sin(th), math.cos(th), 0], [0, 0, 1.]]); c3 = np.r_[s.c, 0.]
        T = np.eye(4); T[:3, :3] = R; T[:3, 3] = c3-R@c3+[dx, dy, 0.]; return T

    def ik(s, q0, Tt):
        qt = q0.copy(); m, d = s.m, s.d
        for it in range(300):
            Tc = s.fk(qt); jp = np.zeros((3, m.nv)); jr = np.zeros((3, m.nv)); mujoco.mj_jacBody(m, d, jp, jr, s.b); R = Tc[:3, :3]; R0 = Tt[:3, :3]
            er = .5*(np.cross(R[:, 0], R0[:, 0])+np.cross(R[:, 1], R0[:, 1])+np.cross(R[:, 2], R0[:, 2])); e = np.r_[Tt[:3, 3]-Tc[:3, 3], er]
            J = np.r_[jp[:, s.dofs], jr[:, s.dofs]]; qt[s.cols] += np.clip(J.T@np.linalg.solve(J@J.T+1e-4*np.eye(6), e), -.1, .1)
            if np.linalg.norm(e[:3]) < 2e-4 and np.linalg.norm(e[3:]) < 2e-3: break
        return qt, float(np.linalg.norm(e[:3])), float(np.linalg.norm(e[3:]))

    def pose_for(s, frame, est, q_seed):
        """54 joint targets: left arm by IK to the re-anchored reference wrist pose, left fingers = reference + planner aperture, right side = q_seed"""
        qr = s.r['qpos_ref'][frame][s.qadr].astype(float); Tt = s.H(*est)@s.fk(qr)
        seed = q_seed.copy(); seed[s.cols] = qr[s.cols]; q, ep, er = s.ik(seed, Tt)
        q[s.core.finger_idx[:20]] = qr[s.core.finger_idx[:20]]
        if s.core.fdelta_w is not None: q = q+s.core.fdelta_w[min(frame, s.core.nframes-1)].cpu().numpy().astype(float)
        return q, ep, er

    def tips(s, q):
        d = s.d; d.qpos[:] = s.r['qpos_ref'][0]; d.qpos[s.qadr] = q; mujoco.mj_kinematics(s.m, d)
        th, ix = d.site_xpos[s.m.site('right_thumb_tip').id].copy(), d.site_xpos[s.m.site('right_index_tip').id].copy()
        low = min(float(d.site_xpos[s.m.site(n).id][2]) for n in ('right_thumb_tip', 'right_index_tip', 'right_middle_tip', 'right_ring_tip', 'right_pinky_tip'))-s.tz
        return th, ix, low

    def gap_vs(s, q, est):
        """gap centre in the fitted pipette's frame: along / across its axis from its middle (cm), height above the table (cm), gap width (cm)"""
        th, ix, low = s.tips(q); mid = (th+ix)/2; P0 = s.pip_mid_axis(); R = s.H(*est)[:3, :3]
        cen = (s.H(*est)@np.r_[P0[0], 0., 1.])[:2]; ax = (R@np.r_[P0[1], 0.])[:2]; pe = np.array([-ax[1], ax[0]]); v = mid[:2]-cen
        return v@ax*100, v@pe*100, (mid[2]-s.tz)*100, np.linalg.norm(ix-th)*100, low*100

    def pip_mid_axis(s):
        if not hasattr(s, '_pma'):
            m = s.m; d = mujoco.MjData(m); d.qpos[:] = s.r['qpos_ref'][0]; mujoco.mj_kinematics(m, d); pts = []
            for g in range(m.ngeom):
                if m.geom_bodyid[g] == m.body('right_object').id and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                    mid = m.geom_dataid[g]; v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid]+m.mesh_vertnum[mid]]; pts.append((d.geom_xmat[g].reshape(3, 3)@v.T).T+d.geom_xpos[g])
            Pp = np.concatenate(pts)[:, :2]; c = Pp.mean(0); ax = np.linalg.svd(Pp-c)[2][0]; s._pma = (c, ax*np.sign(ax[0]))
        return s._pma

    def goto(s, q, arm_speed=.15, hand_speed=.3, min_clear=.02):
        """(12-02) a straight END-EFFECTOR line (deploy/cart_move.py: full hand / forearm mesh clearance, lift-over when needed)"""
        from deploy.cart_move import CartMover
        st = s.link.state(wait=.5); assert mode_name(st) == 'hold', f'bridge in {mode_name(st)}'
        qn = q54(s.core, st); qn[s.core.arm_idx] = st['arm_cmd']; qn[s.core.finger_idx] = st['hand_cmd']
        mv = CartMover(s.core, s.link, v_lin=.06); pl = mv.plan(qn, q)
        print(f"   move (Cartesian): {pl['how']}, {pl['duration_s']:.1f} s, lowest hand / forearm point {pl['lowest_m']*100:.1f} cm", flush=True)
        ea, eh = mv.execute(pl); time.sleep(.3); st = s.link.state(wait=.1)
        print(f'   reached: arm error {np.abs(st["arm_q"]-q[s.core.arm_idx]).max():.3f} rad', flush=True); return q54(s.core, st)

    def goto_joint(s, q, arm_speed=.15, hand_speed=.3, min_clear=.02):
        st = s.link.state(wait=.5); assert mode_name(st) == 'hold', f'bridge in {mode_name(st)}'
        qn = q54(s.core, st); low, worst = path_clearance(s.core, qn, q)
        if low < min_clear: raise SystemExit(f'the straight move passes {low*100:.1f} cm above the table ({worst}): not moving')
        arm, hand = q[s.core.arm_idx], q[s.core.finger_idx]; lo, hi = B.ARM_LO+B.ARM_MARGIN, B.ARM_HI-B.ARM_MARGIN
        if not ((arm >= lo) & (arm <= hi)).all(): raise SystemExit('target outside the arm joint range')
        trav = np.abs(arm-st['arm_q']).max(); print(f'   move: arm travel {trav:.3f} rad, lowest point along it {low*100:.1f} cm', flush=True)
        s.link.send(P.CMD_GOTO, arm_q=np.stack([arm]*2), hand_q=np.stack([hand]*2), arm_speed=arm_speed, hand_speed=hand_speed)
        t0 = time.monotonic(); seen = False
        while True:
            st = s.link.state(wait=.05); m_ = mode_name(st); seen |= m_ == 'goto'
            if m_ in ('fault', 'estop'): raise SystemExit(f'bridge {m_}: {st["fault"].decode()}')
            if seen and m_ == 'hold' and st['goto_done']: break
            if time.monotonic()-t0 > trav/arm_speed*2+20: raise SystemExit('move timed out')
        time.sleep(.4); st = s.link.state(wait=.1); print(f'   reached: arm error {np.abs(st["arm_q"]-arm).max():.3f} rad', flush=True); return q54(s.core, st)

    def cv_fit(s, est, n=10):
        if s.cv is None: s.cv = WristCV(TASK, json.loads(CFG.read_text())['extras'])
        cams = WC.JetsonWristCams(None, SERIAL); cams.start(); rows = []; last = None
        while len(rows) < n:
            cams.latest(); fr = cams.full(SERIAL)
            if fr is None or fr['n'] == last: time.sleep(.01); continue
            last = fr['n']; q = q54(s.core, s.link.state(wait=.1))
            r = s.cv.measure(fr['z'], np.asarray(fr['K']), q, np.array(est[:2]), est[2], np.array(est[:2]), est[2], wide=True)
            rows.append([*r['dxy'], r['dyaw'], r['frac'], r['support'], r['vis_px']])
        cams.stop(); R = np.array(rows); return np.median(R[:, :3], 0), R[:, :3].std(0), R


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--frame', type=int, default=270); p.add_argument('--look-frame', type=int, default=230)
    p.add_argument('--skip-head', action='store_true'); p.add_argument('--est', type=float, nargs=3, metavar=('DX', 'DY', 'DYAW_DEG'))
    p.add_argument('--n', type=int, default=10); p.add_argument('--max-sd-mm', type=float, default=3., help='across the pipette'); p.add_argument('--max-sd-along-mm', type=float, default=8.); p.add_argument('--max-sd-deg', type=float, default=2.)
    p.add_argument('--min-tip-cm', type=float, default=2.5, help='lowest fingertip above the table at the target')
    p.add_argument('--then-policy', action='store_true', help='hand over to the DtCV student at the reached pose (run_student.py --start current '
                   '--start-frame F, the CV fit as the pipette estimate, cv_seen 1); with fits that do not agree: at the look pose (its frame), '
                   'the CV median as the estimate (the live CV refines it until 2.75 s)')
    p.add_argument('--max-head-cm', type=float, default=12., help='refuse a head estimate farther than this from the nominal place (a wrong blob)')
    a = p.parse_args(); S = Pre()
    # ---- 1. head estimate
    if a.skip_head:
        assert a.est, '--skip-head needs --est'; est = (a.est[0], a.est[1], math.radians(a.est[2]))
    else:
        print('1. head camera: hand up and aside, capture, measure', flush=True)
        st = S.link.state(wait=.5); q = q54(S.core, st); T = S.fk(q); Tt = T.copy(); Tt[:3, 3] += [0, -.12, .08]
        qa, ep, _ = S.ik(q, Tt); S.goto(qa)
        cap = Path.home()/'Pictures/vega-head-camera'/time.strftime('p01L4CV-cvpre-%Y%m%d-%H%M%S.npz')
        subprocess.run(f'{ROOT}/deploy/hw/run_head_capture.sh {cap} --frames 10 --timeout 25', shell=True, check=True, capture_output=True)
        subprocess.run(f'MUJOCO_GL=egl {ROOT}/.venv-rl-head/bin/python -I {ROOT}/deploy/zed_calib.py analyse {cap}', shell=True, capture_output=True)
        out = subprocess.run(f'MUJOCO_GL=egl {ROOT}/.venv-rl-head/bin/python -I {ROOT}/deploy/p01_start.py {cap} --task {TASK} --config {CFG} --strict-depth --tip-from-reference',
                             shell=True, capture_output=True, text=True).stdout
        line = next((l for l in out.splitlines() if 'pipette body origin' in l), None); print('  ', line)
        mj = json.loads((Path(str(cap)[:-4]+'_p01')/'measurement.json').read_text()); est = tuple(float(x) for x in mj['stand'])
        if math.hypot(est[0], est[1]) > a.max_head_cm/100: raise SystemExit(f'head estimate {np.round(est, 3)} is far from the nominal place: wrong blob? check {cap}')
    print(f'   estimate: dx {est[0]*100:+.1f} dy {est[1]*100:+.1f} cm, dyaw {math.degrees(est[2]):+.1f} deg', flush=True)
    # ---- 2. look pose
    print(f'2. look pose: reference {a.look_frame/100:.2f} s re-anchored to the estimate', flush=True)
    st = S.link.state(wait=.5); q0 = q54(S.core, st); ql, ep, er = S.pose_for(a.look_frame, est, q0)
    print(f'   IK error {ep*1e3:.1f} mm / {math.degrees(er):.2f} deg; lowest fingertip {S.tips(ql)[2]*100:.1f} cm above the table', flush=True); S.goto(ql)
    # ---- 3. wrist CV
    print('3. wrist CV', flush=True)
    med, sd, R = S.cv_fit(est, a.n)
    print(f'   {a.n} fits: median dx {med[0]*100:+.2f} dy {med[1]*100:+.2f} cm dyaw {math.degrees(med[2]):+.1f} deg; sd {sd[0]*1e3:.1f} / {sd[1]*1e3:.1f} mm / '
          f'{math.degrees(sd[2]):.1f} deg; agreement {R[:, 3].min():.2f}-{R[:, 3].max():.2f}, points {R[:, 4].min():.0f}-{R[:, 4].max():.0f}; vs head '
          f'{(med[0]-est[0])*100:+.1f} / {(med[1]-est[1])*100:+.1f} cm / {math.degrees(med[2]-est[2]):+.1f} deg', flush=True)
    # agreement in the pipette's frame: ACROSS the axis decides whether it ends up between thumb and index; ALONG it only moves the grip point
    # (training randomised the grip +-15 mm along the axis), so it gets a looser bound
    ax = S.H(0, 0, float(med[2]))[:2, :2]@S.pip_mid_axis()[1]; pe = np.array([-ax[1], ax[0]]); dv = R[:, :2]-med[:2]
    sd_al, sd_cr = float((dv@ax).std())*1e3, float((dv@pe).std())*1e3
    print(f'   spread along the pipette {sd_al:.1f} mm, across {sd_cr:.1f} mm', flush=True)
    if sd_cr > a.max_sd_mm or sd_al > a.max_sd_along_mm or math.degrees(sd[2]) > a.max_sd_deg or R[:, 4].min() < 150:
        if not a.then_policy: raise SystemExit('   the CV fits do not agree: not moving to the target (the hand stays at the look pose)')
        print('   the CV fits do not agree: handing over to the policy at the LOOK pose with the CV median', flush=True)
        return policy(a, (float(med[0]), float(med[1]), float(med[2])), a.look_frame)
    fit = (float(med[0]), float(med[1]), float(med[2]))
    # ---- 4. target
    print(f'4. target: reference {a.frame/100:.2f} s re-anchored to the CV fit', flush=True)
    st = S.link.state(wait=.5); q0 = q54(S.core, st); qt, ep, er = S.pose_for(a.frame, fit, q0)
    al, cr, h, w, low = S.gap_vs(qt, fit); al0, cr0, h0, w0, _ = S.gap_vs(S.r['qpos_ref'][a.frame][S.qadr].astype(float), (0., 0., 0.))
    print(f'   IK error {ep*1e3:.1f} mm / {math.degrees(er):.2f} deg; planned gap centre {al:+.1f} along / {cr:+.1f} across cm, {h:.1f} cm high, gap {w:.1f} cm, '
          f'lowest fingertip {low:.1f} cm (reference: {al0:+.1f} / {cr0:+.1f}, {h0:.1f} cm high, gap {w0:.1f} cm)', flush=True)
    if low < a.min_tip_cm: raise SystemExit(f'   a fingertip would be {low:.1f} cm above the table (< {a.min_tip_cm}): not moving')
    qr_ = S.goto(qt, arm_speed=.1, hand_speed=.3)
    # ---- 5. verify
    al, cr, h, w, low = S.gap_vs(qr_, fit)
    print(f'5. reached: gap centre {al:+.1f} cm along / {cr:+.1f} cm across the fitted pipette, {h:.1f} cm above the table, gap {w:.1f} cm, lowest fingertip {low:.1f} cm')
    json.dump({'head_estimate': est, 'cv_fit': fit, 'cv_sd': sd.tolist(), 'frame': a.frame, 'q_target': qt.tolist(), 'q_reached': qr_.tolist()},
              open(ROOT/'deploy/logs'/time.strftime('cv_pregrasp-%Y%m%d-%H%M%S.json'), 'w'), indent=1)
    if a.then_policy: return policy(a, fit, a.frame)


def policy(a, est, frame):
    """the DtCV student from the current (held) pose at the reference frame, the estimate as both pipette inputs (deploy/run_student.py)"""
    d = Path.home()/'Pictures/vega-head-camera'/time.strftime('p01L4CV-cvpolicy-%Y%m%d-%H%M%S'); d.mkdir(parents=True, exist_ok=True)
    json.dump({'kind': 'p01_pickup', 'capture': str(d), 'source': f'deploy/cv_pregrasp.py wrist-CV fit, hand-over at frame {frame}', 'task': str(TASK.relative_to(ROOT)),
               'stand': list(est), 'rack': [0., 0., 0.], 'obj_right': [est[0], est[1], 0., est[2]], 'obj_left': [0., 0., 0., 0.], 'table_dz': 0., 'warnings': []},
              open(d/'measurement.json', 'w'), indent=1)
    print(f'6. policy: DtCV student from {frame/100:.2f} s, pipette estimate dx {est[0]*100:+.1f} dy {est[1]*100:+.1f} cm {math.degrees(est[2]):+.1f} deg', flush=True)
    log = ROOT/'deploy/logs'/time.strftime(f'run-p01L4CV-cvpolicy{frame}-%Y%m%d-%H%M%S.npz')
    cmd = [str(ROOT/'.venv-rl-head/bin/python'), '-I', str(ROOT/'deploy/run_student.py'), '--ckpt', str(CKPT), '--config', str(CFG), '--task', str(TASK.relative_to(ROOT)),
           '--meas', str(d/'measurement.json'), '--start', 'current', '--start-frame', str(frame), '--wristcam', 'jetson', '--d405', 'none', SERIAL, '--yes', '--log', str(log)]
    pr = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env={**__import__('os').environ, 'MUJOCO_GL': 'egl'})
    for line in pr.stdout:
        if any(k in line for k in ('CV:', ' s  frame', 'stopped', 'live CV:', 'log ', 'Error', 'Traceback', 'start:')): print('  ', line.rstrip(), flush=True)
    return pr.wait()


if __name__ == '__main__':
    main()
