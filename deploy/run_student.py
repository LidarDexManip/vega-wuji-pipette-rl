"""Real-robot runtime (layer: RUNNER). Runs the deployable student on the Vega-U through the robot bridge (deploy/hw/bridge.py).

  1. loads the student (deploy/student_core.py; parity with the training env: deploy/test_parity.py) and the start measurement (holder /
     tube estimate from the head camera: deploy/zed_calib.py analyse -> measurement.json);
  2. connects to the bridge (UDP on localhost) and reads the robot state;
  3. MOVE TO START (operator confirms): the reference's first pose with both arms re-anchored to the measured holders, through the bridge's
     slow joint-space move (--goto-speed); the path's lowest wrist / fingertip above the table is checked first;
  4. RUN (operator confirms): every 20 ms observation -> action -> the two 100 Hz ticks to the bridge, until the reference ends (19.6 s),
     Ctrl-C, or the bridge leaves RUN (fault, E-stop, stale command). Then the bridge holds.
Every step is logged (observation, action, ticks, measured state, wrist images, timing) to --log.

Arm command (--arm-cmd): 'split' (default) sends q* = reference + residual (+ re-anchoring) + tau_ff/kp and qd* = reference velocity +
residual slope via set_joint_pos_vel, i.e. the simulated servo kp (q* - q) + kv (qd* - qd) + tau_ff with the robot's own gains; 'sim'
sends the simulated position-actuator target (all feed-forward folded into the position, qd* = 0).
--residual-scale 0 plays the reference (re-anchored) with the policy observed but not applied: for bring-up.

DIRECT students (checkpoint 'direct': deploy/direct_core.py, e.g. student_p01L4Ad2cDt, physical LEFT hand) are picked automatically: the
network's absolute command through the trained EMA / 100 Hz ramp / rate limit, the arm streamed as (q at the tick, qd = the slope of the
streamed target), the inactive side (physical right) held at its start values (--hold-idle), the physical left wrist camera as the network's
camera 0, the episode = the task's length (10.74 s, 537 steps), then the bridge holds the final targets. The start pose comes from
deploy/direct_start.py (--start START.json: the reference start re-anchored to the measured pipette place, as training resets) or, for the
nominal place / bench runs, --start ckpt (the checkpoint's reference frame 0 command).

  .venv-rl-head/bin/python -I deploy/run_student.py --meas CALIB_DIR/measurement.json --wristcam d405 --d405 SN_RIGHT SN_LEFT
  .venv-rl-head/bin/python -I deploy/run_student.py --meas nominal --wristcam zero --allow-no-wristcam --yes     (with run_bridge.sh --fake)
  direct: .venv-rl-head/bin/python -I deploy/run_student.py --ckpt results/student_p01L4Ad2cDt_it240/student_p01L4Ad2cDt_it240_deploy.pt \
              --config rl/configs/student_p01L4Ad2cDt.json --task tasks/task_p01L4vtec_left_take4 --meas CAPTURE_p01/measurement.json \
              --start CAPTURE_p01/direct_start.json --wristcam jetson --d405 335122270560 335122271104
"""
from __future__ import annotations

import argparse, collections, json, math, signal, sys, threading, time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'deploy'/'hw')]
from deploy.student_core import StudentCore, Measurement   # noqa: E402
from deploy.direct_core import DirectCore, DirectMeasurement, is_direct   # noqa: E402
from deploy import wristcam as WC                          # noqa: E402
import protocol as P                                       # noqa: E402

CKPT = ROOT/'results/student_d02v3_ego_ftmount_g3/final.pt'
CONFIG = ROOT/'rl/configs/student_d02v3_ego_ft_mount.json'
TASK = ROOT/'tasks/task_d02_straight_v3_desk'


class Link:
    def __init__(self):
        self.ep = P.Endpoint(P.STATE_PORT, P.CMD_PORT); self.seq = 0; self.last = None

    def state(self, wait=0.):
        t0 = time.monotonic()
        while True:
            xs = self.ep.drain(P.STATE, P.MAGIC_STATE)
            if xs: self.last = xs[-1]
            if self.last is not None and (not wait or xs): return self.last
            if time.monotonic()-t0 > wait: return self.last
            time.sleep(.002)

    def send(self, kind, **kw):
        self.seq += 1; c = P.new_cmd(kind, self.seq); c['t'] = time.monotonic()
        for k, v in kw.items(): c[k] = v
        self.ep.send(c); return self.seq


def mode_name(s): return P.MODE_NAMES[int(s['mode'])]


def q54(core, s):
    q = np.zeros(54); q[core.arm_idx] = s['arm_q']; q[core.finger_idx] = s['hand_q']; return q


def qd54(core, s):
    v = np.zeros(54); v[core.arm_idx] = s['arm_qd']; return v       # finger velocity: the core uses the first difference (as in training)


class CVWorker:
    """(12-02) the live wrist CV (deploy/wrist_cv.py, ~20-75 ms a frame) off the 50 Hz loop: one job at a time (a frame offered while it is
    busy is dropped), results collected by the loop before the next command (training: cv_step at the start of the step)."""
    def __init__(self, cv):
        self.cv = cv; self.job = None; self.busy = False; self.results = []; self.lock = threading.Lock(); self.ev = threading.Event(); self.stop = False
        threading.Thread(target=self._loop, daemon=True).start()

    def submit(self, job):
        with self.lock:
            if self.busy or self.job is not None: return False
            self.job = job; self.ev.set(); return True

    def _loop(self):
        while not self.stop:
            if not self.ev.wait(.2): continue
            self.ev.clear()
            with self.lock: job, self.job = self.job, None; self.busy = job is not None
            if job is None: continue
            try: r = self.cv.measure(job['z'], job['K'], job['q'], job['dm'], job['thm'], job['dm0'], job['thm0'])
            except Exception as e: r = {'ok': False, 'why': f'CV error {e!r}', 'dxy': np.full(2, np.nan), 'dyaw': np.nan, 'vis_px': 0., 'frac': 0., 'ms': 0.}
            r.update(n=job['n'], t_img=job['t_img'], frame_img=job['frame'], z=job['z'])
            with self.lock: self.results.append(r); self.busy = False

    def pop(self):
        with self.lock: r, self.results = self.results, []
        return r


def q_at(hist, t):
    """the measured joints at time t, linear between the loop's state reads (hist: (t, q54) oldest first)"""
    if not hist: return None
    if t <= hist[0][0]: return hist[0][1]
    for (t0, q0), (t1, q1) in zip(list(hist)[:-1], list(hist)[1:]):
        if t0 <= t <= t1: return q0+(q1-q0)*((t-t0)/max(1e-6, t1-t0))
    return hist[-1][1]


def confirm(msg, yes):
    if yes: print(msg, '[--yes]'); return True
    try: return input(msg+' [y/N] ').strip().lower() == 'y'
    except EOFError: return False


def path_clearance(core, q_from, q_to, n=30):
    """lowest wrist / fingertip height above the scene table along the straight joint-space move (fingertips: the wrist + 12 cm along -z)"""
    import mujoco
    m = core.mjm; d = mujoco.MjData(m); z_tab = None
    t0 = m.geom('furn_table_0').id; low = 1e9; worst = None
    for i in range(n+1):
        q = q_from+(q_to-q_from)*i/n; W = core.wrist_poses(q)
        if z_tab is None:
            d.qpos[:] = core.qpos_ref_np[0]; mujoco.mj_forward(m, d); z_tab = float(d.geom_xpos[t0, 2]+m.geom_size[t0, 2])
        for s, T in W.items():
            for name, p in (('wrist', T[:3, 3]), ('fingers', T[:3, 3]+T[:3, :3]@np.array([0, 0, -.12]))):
                h = float(p[2]-z_tab)
                if h < low: low, worst = h, (s, name, i/n)
    return low, worst


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--ckpt', default=str(CKPT)); p.add_argument('--config', default=str(CONFIG))
    p.add_argument('--task', default=None, help=f'task folder (residual students: required, default {TASK.name}; direct students: optional, for the scene '
                                                 'ranges, the episode length and the clearance check)')
    p.add_argument('--start', default=None, help="direct students: deploy/direct_start.py output for this measurement, or 'ckpt' (reference frame 0: "
                                                  'the trained start only for the nominal pipette place)')
    p.add_argument('--start-frame', type=int, default=0, help='direct students: resume the episode at this reference frame (100 / s) from the CURRENT pose '
                   '(with --start current): fresh history at the measured state, EMA from the held command, the CV estimate = the measurement and '
                   'cv_seen 1 when past the CV start (training\'s late starts: a converged CV estimate)')
    p.add_argument('--hold-idle', type=int, default=1, help='direct students: 1 = hold the inactive side at its start values (guide), 0 = stream the network output')
    p.add_argument('--meas', required=True, help="measurement.json from deploy/zed_calib.py, or 'nominal' (holders at the scene poses; bench only)")
    p.add_argument('--wristcam', choices=('none', 'zero', 'd405', 'jetson'), default='none'); p.add_argument('--d405', nargs=2, metavar=('SERIAL_RIGHT', 'SERIAL_LEFT'))
    p.add_argument('--jetson', default='192.168.50.20:47620', help='host:port of deploy/hw/d405_stream.py (--wristcam jetson)')
    p.add_argument('--wrist-zmax', type=float, default=.40); p.add_argument('--wrist-blank-rows', type=int, default=4)
    p.add_argument('--allow-out-of-range', action='store_true', help='run although the start measurement is outside the trained range')
    p.add_argument('--allow-no-wristcam', action='store_true', help='run with all-zero wrist images (far outside training: bench / reference playback only)')
    p.add_argument('--residual-scale', type=float, default=1.); p.add_argument('--arm-cmd', choices=('split', 'sim'), default='split')
    p.add_argument('--goto', choices=('cart', 'joint'), default='cart', help='move to the start pose: cart = straight end-effector line with the full hand / '
                   'forearm mesh clearance (deploy/cart_move.py, 12-02: the joint-space line dragged the hand over the table); joint = the bridge GOTO')
    p.add_argument('--goto-speed', type=float, default=.25); p.add_argument('--goto-hand-speed', type=float, default=.5)
    p.add_argument('--start-tol', type=float, default=.03, help='rad, arm joints at the start pose'); p.add_argument('--hand-start-tol', type=float, default=.15)
    p.add_argument('--min-clearance', type=float, default=.03, help='m above the table along the move to start')
    p.add_argument('--steps', type=int, default=0, help='stop after this many steps (0 = the whole reference)')
    p.add_argument('--goto-only', action='store_true', help='move to the start pose and stop there (the bridge holds it); run in a second call')
    p.add_argument('--cv', choices=('on', 'off'), default='on', help='cv_input students: the live wrist CV (deploy/wrist_cv.py); off = the CV inputs stay at the '
                                                                  'head-camera estimate with cv_seen 0 (as a training episode where the CV never saw the pipette)')
    p.add_argument('--cv-serial', default=None, help='wrist CV camera (default: the physical LEFT D405, the second --d405 serial)')
    p.add_argument('--cv-cam-lat', type=float, default=.04, help='s from the exposure to the PC receiving the frame (the arm pose for the CV is taken then)')
    p.add_argument('--threads', type=int, default=1); p.add_argument('--device', default='cpu'); p.add_argument('--log', default=None); p.add_argument('--yes', action='store_true', help='no prompts (fake bridge / tests)')
    a = p.parse_args()
    torch.set_num_threads(a.threads)   # small tensors: 20 threads made a step ~95 ms, 1 thread ~7.5 ms (11-12, this PC)

    direct = is_direct(a.ckpt); img_lat = 'direct' if a.wristcam in ('d405', 'jetson') else 'sim'
    if direct:
        if a.residual_scale != 1.: sys.exit('--residual-scale: a direct student has no reference to play')
        core = DirectCore(a.ckpt, a.config, a.task, device=a.device, hold_idle=bool(a.hold_idle), img_latency=img_lat)
        print(core.describe()); [print('  note:', n_) for n_ in core.notes]
    else:
        a.task = a.task or str(TASK)
        core = StudentCore(a.ckpt, a.config, a.task, device=a.device, residual_scale=a.residual_scale, img_latency=img_lat)
    if direct:   # the head camera's pipette place (deploy/p01_start.py) -> the four estimate inputs; the start command for it
        if a.meas == 'nominal': meas = DirectMeasurement(source={'nominal': True}); print('measurement: NOMINAL pipette place (bench only)')
        else:
            mj = json.loads(Path(a.meas).read_text())
            if a.task and Path(mj['task']).resolve() != Path(a.task).resolve(): sys.exit(f"the measurement was made for {mj['task']}, not {a.task}")
            meas = DirectMeasurement.from_p01_start(mj)
            print(f"measurement: pipette dx {meas.dx*100:+.1f} dy {meas.dy*100:+.1f} cm, dyaw {math.degrees(meas.dyaw):+.1f} deg vs the nominal place; "
                  f"table {meas.table_dz*100:+.2f} cm (capture {Path(mj['capture']).name})")
            for w in mj.get('warnings', []): print('  WARNING:', w)
            if mj.get('warnings') and not a.allow_out_of_range: sys.exit('the start measurement is outside the trained range (--allow-out-of-range to run anyway)')
        pe = core.pipette_inputs(meas); print(f'pipette estimate inputs: xyz {np.round(pe[:3], 4).tolist()} m (base_link), yaw {math.degrees(pe[3]):+.1f} deg')
        start_src = a.start or ('ckpt' if a.meas == 'nominal' else None)
        if start_src is None: sys.exit('direct student: --start deploy/direct_start.py output for this measurement (or --start ckpt: reference frame 0, the trained start '
                                       'only for the nominal pipette place)')
        if start_src == 'current':   # (12-02) resume from where the robot holds now (the bridge's held command)
            s0 = Link().state(wait=2.); start_cmd = np.zeros(54); start_cmd[core.arm_idx] = s0['arm_cmd']; start_cmd[core.finger_idx] = s0['hand_cmd']
            print(f'start: the CURRENT held command, resuming at frame {a.start_frame} ({a.start_frame/100:.2f} s)')
        elif start_src == 'ckpt': start_cmd = core.start_pose(); print('start: the checkpoint start_cmd (reference frame 0)')
        else:
            sj = json.loads(Path(start_src).read_text()); assert sj.get('kind') == 'direct_start', f'{start_src}: not a deploy/direct_start.py output'
            if list(sj['action_names']) != core.action_names: sys.exit(f'{start_src}: action order differs from the checkpoint')
            m_ = sj['measurement']; d_ = max(abs(m_['dx']-meas.dx), abs(m_['dy']-meas.dy), abs(m_['dyaw']-meas.dyaw), abs(m_['table_dz']-meas.table_dz))
            if d_ > 1e-6: sys.exit(f'{start_src} was computed for another measurement ({m_}): rerun deploy/direct_start.py')
            start_cmd = np.asarray(sj['start_cmd'], np.float64)
            print(f"start: {start_src} (holder weight at frame 0 {sj['holder_w0']:.2f}; {sj['diff_vs_ckpt_start_max_rad']:.3f} rad from the reference frame 0 command)")
    elif a.meas == 'nominal': meas = Measurement(source={'nominal': True}); print('measurement: NOMINAL holders (bench only)')
    else:
        mj = json.loads(Path(a.meas).read_text())
        if mj.get('kind') == 'p01_pickup':   # deploy/p01_start.py: the pipette on the table + the table height
            if Path(mj['task']).resolve() != Path(a.task).resolve(): sys.exit(f"the measurement was made for {mj['task']}, not {a.task}")
            meas = Measurement(stand=tuple(mj['stand']), rack=tuple(mj['rack']), obj_right=tuple(mj['obj_right']), obj_left=tuple(mj['obj_left']),
                               table_dz=float(mj['table_dz']), source=mj)
            pe = mj['pipette']
            print(f"measurement: pipette dx {pe['dx']*100:+.1f} dy {pe['dy']*100:+.1f} cm, dyaw {pe['dyaw_deg']:+.1f} deg vs the reference; table {mj['table_dz']*100:+.2f} cm "
                  f"(capture {Path(mj['capture']).name})")
            for w in mj.get('warnings', []): print('  WARNING:', w)
            if mj.get('warnings') and not a.allow_out_of_range: sys.exit('the start measurement is outside the trained range (--allow-out-of-range to run anyway)')
        elif mj.get('obj_left') is None: sys.exit('the measurement has no tube estimate')
        if mj.get('kind') != 'p01_pickup':
          meas = Measurement(stand=tuple(mj['stand']), rack=tuple(mj['rack']), obj_right=tuple(mj['obj_right']), obj_left=tuple(mj['obj_left']),
                             pick_hole=mj.get('pick_hole') or '', place_hole=mj.get('place_hole') or '', source=mj)
          print(f"measurement: stand {np.round(np.array(meas.stand[:2])*1e3, 1)} mm {math.degrees(meas.stand[2]):+.1f} deg, rack {np.round(np.array(meas.rack[:2])*1e3, 1)} mm "
              f"{math.degrees(meas.rack[2]):+.1f} deg, tube {np.round(np.array(meas.obj_left[:3])*1e3, 1)} mm, holes {meas.pick_hole}->{meas.place_hole}")
          for w in mj.get('warnings', []): print('  WARNING:', w)
    if a.wristcam == 'jetson':
        if not a.d405: p.error('--wristcam jetson needs --d405 SERIAL_RIGHT SERIAL_LEFT')
        host, port = a.jetson.rsplit(':', 1)
        cams = WC.JetsonWristCams(*a.d405, host=host, port=int(port), zmax=a.wrist_zmax, blank_rows=a.wrist_blank_rows)
    elif a.wristcam == 'd405':
        if not a.d405: p.error('--wristcam d405 needs --d405 SERIAL_RIGHT SERIAL_LEFT')
        cams = WC.D405Pair(*a.d405)
    elif a.wristcam == 'zero': cams = WC.ZeroWristCams()
    else: cams = WC.NoWristCams()
    if not cams.present and not a.allow_no_wristcam:
        sys.exit('no wrist depth cameras: the student needs both (D405-like, on the trained bracket; deploy/wristcam.py mount_axes()). '
                 'Pass --allow-no-wristcam only for bench runs / reference playback.')
    cams.start()

    cvw = None; cv_sn = None
    if direct and getattr(core, 'cv_input', False):
        if a.cv == 'off': print('live CV: OFF (--cv off): the CV inputs stay at the head-camera estimate, cv_seen 0')
        else:
            if not a.task or a.wristcam != 'jetson': sys.exit('the live wrist CV needs --task and --wristcam jetson (or --cv off)')
            from deploy.wrist_cv import WristCV
            cv_sn = a.cv_serial or a.d405[1]; cvw = CVWorker(WristCV(a.task, core.cfg['extras']))
            print(f'live CV: ON, camera {cv_sn}, window {core.cv_cfg["from_s"]}-{core.cv_cfg["freeze_s"]} s, gain {core.cv_cfg["gain"]}, '
                  f'min {cvw.cv.min_px:.0f} student px visible, frame age {a.cv_cam_lat*1e3:.0f} ms')
    link = Link(); s = link.state(wait=2.)
    if s is None: sys.exit('no state from the bridge (start deploy/hw/run_bridge.sh)')
    print(f"bridge: mode {mode_name(s)}, execute {bool(s['execute'])}, arms {bool(s['arms_on'])}, hands {bool(s['hands_on'])}, E-stop button {bool(s['estop_button'])} "
          f"soft {bool(s['estop_soft'])}{', fault: '+s['fault'].decode() if s['fault'] else ''}")
    if mode_name(s) not in ('hold',): sys.exit(f'bridge is in {mode_name(s)}, need hold')
    if not s['execute']: print('NOTE: the bridge is read-only (no --execute): nothing will move; the run is a rehearsal on the real state')

    # ---- move to start
    q_now = q54(core, s); q_cmd = q_now.copy(); q_cmd[core.arm_idx] = s['arm_cmd']; q_cmd[core.finger_idx] = s['hand_cmd']
    q_start = start_cmd if direct else core.start_pose(meas)
    d_arm = np.abs(q_start[core.arm_idx]-q_cmd[core.arm_idx]); d_hand = np.abs(q_start[core.finger_idx]-q_cmd[core.finger_idx])
    T = max(d_arm.max()/a.goto_speed, d_hand.max()/a.goto_hand_speed)
    if getattr(core, 'mjm', None) is not None:
        low, worst = path_clearance(core, q_cmd, q_start)
        print(f'start pose: arm travel max {d_arm.max():.3f} rad (joint {int(d_arm.argmax())}), hand travel max {d_hand.max():.3f} rad, ~{T:.1f} s; '
              f'lowest point above the table along the move {low*100:.1f} cm ({worst})')
        if low < a.min_clearance: sys.exit(f'the straight move to start passes {low*100:.1f} cm above the table (< {a.min_clearance*100:.0f} cm): move the arms up first')
    else:
        print(f'start pose: arm travel max {d_arm.max():.3f} rad (joint {int(d_arm.argmax())}), hand travel max {d_hand.max():.3f} rad, ~{T:.1f} s; '
              'NO table-clearance check (no task scene: pass --task)')
    if (d_arm.max() > a.start_tol or d_hand.max() > a.hand_start_tol) and a.goto == 'cart' and getattr(core, 'mjm', None) is not None:
        from deploy.cart_move import CartMover
        mv = CartMover(core, link); pl = mv.plan(q_cmd, q_start)
        print(f"start pose (Cartesian): {pl['how']}, {pl['duration_s']:.1f} s, lowest hand / forearm point {pl['lowest_m']*100:.1f} cm above the table")
        if not confirm('move to the start pose now?', a.yes): sys.exit('not moving')
        ea, eh = mv.execute(pl); time.sleep(.3); s = link.state(wait=.05)
    elif d_arm.max() > a.start_tol or d_hand.max() > a.hand_start_tol:
        if not confirm('move to the start pose now?', a.yes): sys.exit('not moving')
        link.send(P.CMD_GOTO, arm_q=np.stack([q_start[core.arm_idx]]*2), hand_q=np.stack([q_start[core.finger_idx]]*2), arm_speed=a.goto_speed, hand_speed=a.goto_hand_speed)
        t0 = time.monotonic(); seen_goto = False
        while True:
            s = link.state(wait=.05); m_ = mode_name(s)
            seen_goto |= m_ == 'goto'
            if m_ in ('fault', 'estop'): sys.exit(f'bridge {m_}: {s["fault"].decode()}')
            if seen_goto and m_ == 'hold' and s['goto_done']: break
            if time.monotonic()-t0 > T*2+10: sys.exit('move to start timed out');
        time.sleep(.5); s = link.state(wait=.05)
    err_arm = np.abs(s['arm_q']-q_start[core.arm_idx]).max(); err_hand = np.abs(s['hand_q']-q_start[core.finger_idx]).max()
    print(f'at start: arm error {err_arm:.3f} rad, hand error {err_hand:.3f} rad')
    if s['execute'] and (err_arm > a.start_tol or err_hand > a.hand_start_tol): sys.exit('not at the start pose within tolerance')

    if a.goto_only:
        cams.stop(); print('at the start pose (--goto-only): the bridge holds it'); return 0
    # ---- run
    gx = (core.cfg.get('extras') or {}).get('event_gate') or {}
    what = (f'the DIRECT student for {(core.nframes-1)/100:.2f} s ({core.steps_total} steps; inactive side held: {core.hold_idle})' if direct else
            f'the student for {(core.nframes-1)/100:.1f} s' + (f' (+ up to {float(gx.get("cap_s", 0)):.1f} s at the descent gate)' if gx else '')
            + f' (residual scale {a.residual_scale})')
    if not confirm(f'run {what}?', a.yes):
        link.send(P.CMD_HOLD); sys.exit('not running')
    stop = {'why': None}
    signal.signal(signal.SIGINT, lambda *_: stop.update(why='Ctrl-C'))
    # warm-up (the first torch calls take ~100 ms): a few steps on the measured state, nothing sent; then a clean reset
    tw = time.monotonic()
    def rst():
        if not direct: return core.reset(q54(core, s), qd54(core, s), meas)
        o_ = core.reset(q54(core, s), qd54(core, s), meas, start_cmd=q_start)
        if a.start_frame:   # resume mid-episode: the clock, and (cv_input) the CV estimate taken as converged (vega_extras.holder_reset, late starts)
            core.frame = int(a.start_frame)
            if getattr(core, 'cv_input', False) and core.frame >= core.cv_k0: core.cv_nupd = 1
            o_ = core.reset_obs(q54(core, s), qd54(core, s))
            # (12-02) no step at the resume: the EMA and the finger rate limit continue from the HELD command (as mid-episode in training)
            # instead of jumping to the network's first output (the first resume dropped the left arm out of position mode at once)
            core.ep_len = 1; core.dema = core.ctrl0.clone(); core.prev_fing = core.ctrl0[core.fmask].clone()
        return o_
    obs, img = rst()
    for _ in range(5): core.command(core.act(obs, img)); obs, img = core.observe(q54(core, s), qd54(core, s), None)
    print(f'warm-up {(time.monotonic()-tw)*1e3:.0f} ms')
    obs, img = rst()
    first = True
    L = {k: [] for k in ('t', 'frame', 'obs', 'action', 'arm_q_cmd', 'arm_qd_cmd', 'hand_q_cmd', 'arm_q', 'arm_qd', 'hand_q', 'bridge_arm_cmd', 'mode', 'compute_ms', 'img_t')}
    L['img_age_ms'] = []; L['go_logit'] = []; L['gate_hold'] = []; gate_msg = False
    if direct: L['cmd'] = []; L['ema'] = []                           # direct: the absolute command (rad) and its EMA, per step
    imgs = []; last_img_t = None; steps = a.steps or 10**9; t_next = time.monotonic(); t_start = t_next; n = 0; late = 0
    hist = collections.deque(maxlen=60); hist.append((time.monotonic(), q54(core, s))); cv_rows = []; cv_z = []; L['cv_est'] = []; cv_first = None
    # the bridge reports RUN only from the next state packet on: the first state read happens 20 ms after RUN was sent
    while not core.done and n < steps and stop['why'] is None:
        tc = time.monotonic()
        act = core.act(obs, img)
        if cvw is not None:   # the wrist CV's finished measurements, blended in at the start of this step (training: cv_step before the physics)
            for r in cvw.pop():
                took = bool(r['ok']) and core.cv_update(r['dxy'], r['dyaw'])
                cv_rows.append([r['t_img']-t_start, r['frame_img'], core.frame, r['n'], *np.asarray(r['dxy'], float).tolist(), r['dyaw'], r['vis_px'], r['frac'], float(r['ok']), float(took), r['ms']])
                cv_z.append(np.round(np.asarray(r['z'])*1000.).clip(0, 65535).astype(np.uint16))
                if took and cv_first is None:
                    cv_first = core.frame; print(f'   CV: first measurement blended in at {core.frame/100:.2f} s: dx {r["dxy"][0]*1e3:+.1f} dy {r["dxy"][1]*1e3:+.1f} mm '
                                                 f'dyaw {math.degrees(r["dyaw"]):+.1f} deg ({r["vis_px"]:.0f} px visible)', flush=True)
        ticks, _ = core.command(act)
        L['go_logit'].append(np.nan if core.go_logit is None else core.go_logit); L['gate_hold'].append(core.gate_hold)
        if direct:   # the streamed target and its slope (set_joint_pos_vel), no feed-forward in the position (the guide)
            aq = np.stack([tk['arm_q'] for tk in ticks]); aqd = np.stack([tk['arm_qd'] for tk in ticks]); L['cmd'].append(core.last['cmd']); L['ema'].append(core.last['ema'])
        else:
            aq = np.stack([tk['arm_q']+(tk['arm_tau_ff']/core.kp[core.arm_idx] if a.arm_cmd == 'split' else 0.) if a.arm_cmd == 'split' else tk['ctrl_sim'][core.arm_idx] for tk in ticks])
            aqd = np.stack([tk['arm_qd'] if a.arm_cmd == 'split' else np.zeros(14) for tk in ticks])
        hq = np.stack([tk['finger_q'] for tk in ticks])
        if first: link.send(P.CMD_RUN); first = False; t_next = time.monotonic()   # RUN and the first ticks back to back
        link.send(P.CMD_TICKS, n=len(ticks), arm_q=aq, arm_qd=aqd, hand_q=hq)
        comp = (time.monotonic()-tc)*1e3
        # the wrist images for the next observation, inside the wait (decode + resample ~7 ms; in the loop it jittered the sends)
        if (core.n_img_calls+1) % (core.depth_every or 1) == 0:   # the core takes a new image only every depth_every observations
            dimg, ti = cams.latest(); new = dimg if (ti is not None and ti != last_img_t) else None; last_img_t = ti
            if cvw is not None and new is not None and core.cv_k0-4 <= core.frame < core.cv_k1:   # this frame to the wrist CV (dropped if it is busy)
                fr = cams.full(cv_sn)
                if fr is not None:
                    t_img = fr['t']-a.cv_cam_lat
                    cvw.submit({'z': fr['z'], 'K': fr['K'], 'q': q_at(hist, t_img), 'dm': core.cv_dm.copy(), 'thm': core.cv_th, 'dm0': (meas.dx, meas.dy),
                                'thm0': meas.dyaw, 'n': fr['n'], 't_img': t_img, 'frame': core.frame})
            if direct and new is not None: new = core.camera_input(new)   # physical [right, left] -> the network's camera order
            if ti is not None: L['img_age_ms'].append(((time.monotonic()-ti)*1e3, *(((time.monotonic()-x)*1e3) for x in getattr(cams, 'last_times', ()))))
        else: new = None; ti = last_img_t
        t_next += .02; dt = t_next-time.monotonic()
        if dt > 0: time.sleep(dt)
        else: late += 1; t_next = time.monotonic()
        s = link.state(wait=0.); hist.append((time.monotonic(), q54(core, s)))
        if mode_name(s) != 'run': stop['why'] = f'bridge left RUN: {mode_name(s)} {s["fault"].decode()}'
        if direct and getattr(core, 'cv_input', False): L['cv_est'].append([*core.cv_dm.tolist(), core.cv_th, core.cv_nupd])
        L['t'].append(time.monotonic()-t_start); L['frame'].append(core.frame); L['obs'].append(obs.numpy()); L['action'].append(act.numpy())
        L['arm_q_cmd'].append(aq); L['arm_qd_cmd'].append(aqd); L['hand_q_cmd'].append(hq); L['arm_q'].append(s['arm_q'].copy()); L['arm_qd'].append(s['arm_qd'].copy())
        L['hand_q'].append(s['hand_q'].copy()); L['bridge_arm_cmd'].append(s['arm_cmd'].copy()); L['mode'].append(int(s['mode'])); L['compute_ms'].append(comp); L['img_t'].append(ti or 0.)
        if n % 2 == 0 and img is not None: imgs.append(img.numpy())
        obs, img = core.observe(q54(core, s), qd54(core, s), new); n += 1
        if core.gate_hold and not gate_msg: gate_msg = True; print(f't {L["t"][-1]:5.1f} s  descent gate: waiting for the student\'s go (logit {core.go_logit:+.2f})', flush=True)
        if gate_msg and not core.gate_hold and L['gate_hold'][-2:-1] == [True]:
            print(f't {L["t"][-1]:5.1f} s  descent gate released after {sum(L["gate_hold"])} steps (go logit {core.go_logit:+.2f})', flush=True)
        if n % 50 == 0: print(f't {L["t"][-1]:5.1f} s  frame {core.frame:4d} {core.phase_name():10s} compute {np.mean(L["compute_ms"][-50:]):.1f} ms  late {late}  '
                              f'arm |q - cmd| {np.abs(s["arm_q"]-s["arm_cmd"]).max():.3f} rad'
                              + (f'  CV {len(cv_rows)} frames, {core.cv_nupd} blended, estimate dx {core.cv_dm[0]*1e3:+.1f} dy {core.cv_dm[1]*1e3:+.1f} mm '
                                 f'dyaw {math.degrees(core.cv_th):+.1f} deg' if cvw is not None else ''), flush=True)
    link.send(P.CMD_HOLD); s = link.state(wait=.1)   # the bridge holds the last targets (direct: the final grip, as trained)
    t_h = time.monotonic()
    while mode_name(s) == 'run' and time.monotonic()-t_h < .5: s = link.state(wait=.05)   # the next state packet reports the switch
    why = stop['why'] or ('reference finished' if core.done else f'{n} steps')
    print(f'stopped: {why}; bridge {mode_name(s)}; {n} steps, compute {np.mean(L["compute_ms"]):.1f} ms mean / {np.max(L["compute_ms"]):.1f} max, late steps {late}')
    cams.stop()
    if cvw is not None:
        cvw.stop = True; R_ = np.asarray(cv_rows, float).reshape(-1, 12)
        if len(R_):
            acc = R_[R_[:, 10] > 0]
            print(f'live CV: {len(R_)} frames measured ({R_[:, 11].mean():.0f} ms each), {int(R_[:, 9].sum())} accepted, {len(acc)} blended in'
                  + (f' (first at {acc[0, 2]/100:.2f} s); final estimate dx {core.cv_dm[0]*1e3:+.1f} dy {core.cv_dm[1]*1e3:+.1f} mm dyaw {math.degrees(core.cv_th):+.1f} deg vs '
                     f'head camera {meas.dx*1e3:+.1f} / {meas.dy*1e3:+.1f} mm / {math.degrees(meas.dyaw):+.1f} deg' if len(acc) else ''))
        else: print('live CV: no frame measured')
    log = Path(a.log or ROOT/'deploy'/'logs'/time.strftime('run-%Y%m%d-%H%M%S.npz')); log.parent.mkdir(parents=True, exist_ok=True)
    if cvw is not None:   # per CV frame: t_img, frame at the image, frame applied, frame number, dx, dy, dyaw, visible px, supported, accepted, blended, ms
        L["cv_meas"] = np.asarray(cv_rows, float).reshape(-1, 12); L['cv_depth_mm'] = np.asarray(cv_z) if cv_z else np.zeros((0, 1, 1), np.uint16)
    np.savez_compressed(log, **{k: np.asarray(v) for k, v in L.items()}, images=np.asarray(imgs), meta=np.array(json.dumps({
        'why': why, 'ckpt': a.ckpt, 'task': a.task, 'meas': a.meas, 'residual_scale': a.residual_scale, 'arm_cmd': a.arm_cmd, 'wristcam': a.wristcam,
        'execute': bool(s['execute']), 'q_start': q_start.tolist(), 'measurement': {k: v for k, v in meas.__dict__.items() if k != 'source'},
        **({'cv': a.cv if getattr(core, 'cv_input', False) else None, 'cv_serial': cv_sn, 'cv_cam_lat': a.cv_cam_lat} if direct else {}),
        **({'direct': True, 'config': a.config, 'start': a.start, 'hold_idle': core.hold_idle, 'pipette_inputs': core.pipette_est.tolist(),
            'action_names': core.action_names} if direct else {})})))
    print('log', log)
    return 0 if why == 'reference finished' else 1


if __name__ == '__main__':
    sys.exit(main())
