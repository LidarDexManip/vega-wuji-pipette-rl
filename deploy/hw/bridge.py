"""Real-robot runtime (layer: ROBOT BRIDGE). Owns the Vega-U arms and both Wuji hands, streams their targets at 100 Hz, and is the last
safety layer: whatever the policy process does, the bridge enforces limits, rates and watchdogs on its own.

Runs in the Dexmate venv (dexcontrol 0.5.0, dexcomm, wuji_sdk):
  deploy/hw/run_bridge.sh [--arms] [--hands] [--execute] ...         (sets ROBOT_NAME / ZENOH_CONFIG, picks the venv)
  deploy/hw/run_bridge.sh --fake                                     (no robot: kinematic stand-in for rehearsals and tests)

Never constructs dexcontrol.Robot(): Robot() puts the arms in position mode and drives the head to [0, 0, 0] at 3.2 rad/s on every
construction (dexcontrol robot.py _set_default_state), and its E-stop monitor os._exit()s the process. The arm components are built
directly (dexcontrol.core.arm.Arm), the E-stop state is read from state/estop, and nothing moves until the runner asks.
The hands use the teleop's own wuji_teleop.hardware_teleop.WujiHands (ambiguous-route refusal, gains written before enable, enable
holding the measured pose, latched faults left disabled, current limit restored on exit), with the joint feedback mapped by node id.

Modes: INIT -> HOLD (target = the measured pose at entry) -> GOTO (slew to a pose at a slow cap) -> HOLD -> RUN (the runner's 100 Hz
ticks) -> HOLD. Any watchdog -> FAULT, E-stop -> ESTOP: both hold the MEASURED pose of that moment and refuse RUN until CLEAR (a FAULT)
or a bridge restart (an ESTOP).
Watchdogs: arm / hand feedback older than --stale-ms; RUN without a fresh tick for --policy-timeout-ms; arm tracking error above
--track-err for --track-time; any non-finite value. Every target, in every mode: joint range minus a margin (arms 0.1 rad = the
training margin), per-tick change capped (RUN: --run-arm-speed / --run-hand-speed; GOTO: the requested speed, at most --goto-max-speed).
Without --execute the bridge reads and reports but never sends a command (the runner can rehearse against the real state).
"""
import argparse, math, os, signal, sys, threading, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import protocol as P   # noqa: E402

DT = .01
ARM_NAMES = [f'{s}_arm_j{i}' for s in 'LR' for i in range(1, 8)]
# joint ranges (rad) = the task scene / dexcontrol URDF (identical, checked 11-12)
ARM_LO = np.array([-3.071, -.453, -3.071, -3.071, -3.071, -1.396, -1.378, -3.071, -1.553, -3.071, -3.071, -3.071, -1.396, -1.117])
ARM_HI = np.array([3.071, 1.553, 3.071, .244, 3.071, 1.396, 1.117, 3.071, .453, 3.071, .244, 3.071, 1.396, 1.378])
_F = [(-1.187, 1.291), (-1.484, .698), (-1.047, 1.57), (-1.047, 1.57)]+[(-1.047, 1.57), (-.698, .698), (-1.047, 2.094), (-1.047, 1.57)]*4
HAND_LO = np.array([a for a, b in _F]*2); HAND_HI = np.array([b for a, b in _F]*2)
ARM_MARGIN = .1
ESTOP_STALE_S = 5.


class FakeRobot:
    """Kinematic stand-in: arms follow their target with a 1st-order lag (tau 60 ms), fingers with 20 ms; E-stop never set."""
    def __init__(self, arm0=None, hand0=None):
        self.arm_q = np.array(arm0 if arm0 is not None else [1.82, 0, 0, -1.82, 0, 0, 0, -1.82, 0, 0, -1.82, 0, 0, 0], float)
        self.hand_q = np.zeros(40) if hand0 is None else np.array(hand0, float); self.arm_qd = np.zeros(14)
        self.arm_t = self.hand_t = None; self.t = time.monotonic()

    def read(self):
        now = time.monotonic(); dt = min(.05, now-self.t); self.t = now
        if self.arm_t is not None:
            a = 1-math.exp(-dt/.06); new = self.arm_q+a*(self.arm_t-self.arm_q); self.arm_qd = (new-self.arm_q)/max(dt, 1e-4); self.arm_q = new
        if self.hand_t is not None: self.hand_q += (1-math.exp(-dt/.02))*(self.hand_t-self.hand_q)
        return dict(arm_q=self.arm_q.copy(), arm_qd=self.arm_qd.copy(), arm_age=0., hand_q=self.hand_q.copy(), hand_age=(0., 0.),
                    estop_button=False, estop_soft=False, estop_known=True)

    def send(self, arm_q, arm_qd, hand_q):
        self.arm_t = np.array(arm_q); self.hand_t = np.array(hand_q)

    def close(self): pass


class Robot:
    """The real arms (dexcontrol components, no Robot()) and hands (the teleop's WujiHands)."""
    def __init__(self, arms, hands, execute, a):
        self.arms_on, self.hands_on, self.execute, self.a = arms, hands, execute, a
        self.arm = {}; self.hands = None; self._ts = {}; self._ts_seen = {}
        from dexcomm import Node
        from dexcomm.codecs import EStopStateCodec
        self._estop = None; self._est_lock = threading.Lock()
        self._node = Node(name='pipette_bridge_estop')
        def on_estop(msg):
            try: d = EStopStateCodec.decode(msg); d = getattr(d, 'data', d)
            except Exception: return
            with self._est_lock: self._estop = (dict(d), time.monotonic())
        self._sub = self._node.create_subscriber(topic='state/estop', callback=on_estop, buffer_size=1)
        if arms:
            from dexbot_utils import RobotInfo
            from dexcontrol.core.arm import Arm
            info = RobotInfo()
            for side in ('left', 'right'):
                self.arm[side] = Arm(f'{side}_arm', info)
                names = list(self.arm[side].joint_name); exp = ARM_NAMES[:7] if side == 'left' else ARM_NAMES[7:]
                if names != exp: raise RuntimeError(f'{side} arm joints {names} != {exp}')
            for side, arm in self.arm.items():
                t0 = time.monotonic()
                while True:
                    try: arm.get_joint_pos(); break
                    except Exception:
                        if time.monotonic()-t0 > 5: raise RuntimeError(f'{side} arm: no state within 5 s')
                        time.sleep(.05)
            if execute:
                for side, arm in self.arm.items():
                    modes = [str(m).lower() for m in arm.get_modes()] if hasattr(arm, 'get_modes') else []
                    if modes and not all('position' in m for m in modes):
                        if not a.set_position_mode:
                            raise RuntimeError(f'{side} arm modes {modes}: not position. Re-run with --set-position-mode to switch them '
                                               '(the bridge first streams the measured pose, then switches).')
                        q = arm.get_joint_pos()
                        for _ in range(30): arm.set_joint_pos(q); time.sleep(DT)
                        arm.set_modes(['position']*7); time.sleep(.2)
                        print(f'{side} arm: position mode set at its measured pose', flush=True)
        if hands:
            ws = Path(a.dexmate); sys.path.insert(0, str(ws))
            from wuji_teleop import hardware_teleop as HT

            class Hands(HT.WujiHands):
                """joint feedback by node id (the teleop takes the list order); read-only bridge: no gain / current-limit writes"""
                def connect(self, side):
                    if execute: return super().connect(side)
                    from wuji_teleop.connection_monitor import ambiguous_hand_source
                    if side in self._hands: return
                    if self.addresses[side] is None: raise RuntimeError('not found by Wuji discovery')
                    unsafe = ambiguous_hand_source(self.addresses[side].rsplit(':', 1)[0])
                    if unsafe: raise HT.HandLinkBlocked(unsafe)
                    alias = f'vega_{side}_wuji_hand'
                    hand = self._manager.connect(address=self.addresses[side], device_name=alias, options=self._sdk.ConnectOptions(timeout_ms=3000, retry_count=1))
                    try:
                        if str(hand.serial_number) != self.serials[side]: raise RuntimeError(f'{self.addresses[side]} is {hand.serial_number}, expected {self.serials[side]}')
                        sub = hand.joint_states().subscribe_with_callback(lambda fr, s=side: self._on_state(s, fr))
                    except BaseException:
                        self._manager.disconnect(alias); raise
                    with self._lock: self._hands[side] = hand; self._subscriptions[side] = sub; self.firmware[side] = hand.info.firmware_version

                def _on_state(self, side, frame):
                    q = np.full(20, np.nan); eff = np.zeros(20)
                    for j in frame.joints:
                        k = self._sdk.WujiHand2.nid_to_joint_index(j.nid)
                        if 0 <= k < 20: q[k] = j.position; eff[k] = j.effort
                    if np.isfinite(q).all():
                        with self._lock: self._latest[side] = q; self._effort[side] = eff; self._received_at[side] = time.monotonic()
                        rec = self.rec   # (11-20) --record: every feedback frame during RUN (PC receive time, the hand's own timestamp)
                        if rec is not None:
                            try: hus = int(frame.header.timestamp_us)
                            except Exception: hus = -1
                            rec.append((time.monotonic(), 0 if side == 'left' else 1, hus, q.copy(), eff.copy()))
            self.hands = Hands(mit_gains=(a.hand_kp, a.hand_kd), current_limit=a.hand_current_limit); self.hands.rec = None
            found = self.hands.discover(); print('wuji discovery:', found, flush=True)
            # (12-02) --hand-sides left: only the physical left hand (the L4 direct student's); the other reports its last command as its state
            self.hand_sides = [x.strip() for x in a.hand_sides.split(',') if x.strip()]; self.hand_last = {'left': None, 'right': None}
            for side in self.hand_sides:
                self.hands.connect(side); self.hands.wait_position(side)
                print(f'{side} hand {self.hands.serials[side]} fw {self.hands.firmware[side]} connected; gains written {a.hand_kp}/{a.hand_kd}', flush=True)
            if execute:
                for side in self.hand_sides:
                    self.hands.enable(side, self.hands.positions()[side])
                    print(f'{side} hand enabled holding its measured pose; disabled joints: {self.hands.faults[side]}', flush=True)
            self.regs = {}
            if execute and a.hand_force_limit:
                # (12-02, user: "when the hand do the grip, add compliance control at a limit of 10N") Dexmate's HACo fingertip force regulator
                # (wuji_teleop/hand_compliance.py) on every hand command: each fingertip's force estimated from the motor currents through its
                # Jacobian (uncalibrated N: the SDK's 1 N*m/A placeholder), in contact clipped to the limit by bending the finger reference back;
                # free motion passes through unchanged. Its virtual stiffness is scaled with the written kp (its defaults assume kp 1.5).
                from dataclasses import replace
                from wuji_teleop.vega_bimanual_sim import load_bimanual_scene
                from wuji_teleop.hand_compliance import FingertipJacobians, HandForceRegulator, ComplianceParams
                from wuji_teleop.hand_load import JointLoad
                hm_model, _, _, hand_models = load_bimanual_scene()
                params = ComplianceParams().with_force_limit(a.hand_force_limit)
                params = replace(params, stiffness=params.stiffness*max(1., a.hand_kp/1.5))
                for side in self.hand_sides:
                    hm = hand_models[side]; load = JointLoad.for_serial(self.hands.serials[side])
                    self.regs[side] = HandForceRegulator(FingertipJacobians(hm_model, hm, side), hm.lower, hm.upper, params, load_source=(lambda L=load: L))
                    print(f'{side} hand: fingertip force limit {a.hand_force_limit:g} N (HACo regulator, stiffness {params.stiffness:.1f} N/m, '
                          f'load table {"yes" if load is not None else "none"})', flush=True)

    def read(self):
        out = dict(arm_q=np.full(14, np.nan), arm_qd=np.zeros(14), arm_age=0., hand_q=np.full(40, np.nan), hand_age=(0., 0.))
        now = time.monotonic()
        if self.arm:
            ages = []
            for i, side in enumerate(('left', 'right')):
                arm = self.arm[side]
                out['arm_q'][7*i:7*i+7] = arm.get_joint_pos(); out['arm_qd'][7*i:7*i+7] = arm.get_joint_vel()
                ts = arm.get_timestamp_ns()
                if self._ts.get(side) != ts: self._ts[side] = ts; self._ts_seen[side] = now
                ages.append(now-self._ts_seen[side])
            out['arm_age'] = max(ages)
        if self.hands is not None:
            pos = self.hands.positions(); hs = getattr(self, 'hand_sides', ['left', 'right'])
            for i, side in enumerate(('left', 'right')):
                if side not in hs: out['hand_q'][20*i:20*i+20] = self.hand_last[side] if self.hand_last[side] is not None else 0.   # not connected
                elif pos[side] is not None: out['hand_q'][20*i:20*i+20] = pos[side]
            out['hand_age'] = tuple(((self.hands.feedback_age(s) or 1e9) if s in hs else 0.) for s in ('left', 'right'))
        with self._est_lock: e = self._estop
        # state/estop is irregular (11-12: 4 messages in 6 s, gaps up to 2.9 s): the latest value counts; none yet, or none for
        # ESTOP_STALE_S = unknown = treated as pressed
        out['estop_known'] = e is not None
        if e is None or now-e[1] > ESTOP_STALE_S:
            out['estop_button'] = True; out['estop_soft'] = True
        else:
            d = e[0]
            out['estop_button'] = bool(d.get('left_base_estop_enabled') or d.get('right_base_estop_enabled') or d.get('torso_estop_enabled') or d.get('remote_estop_enabled'))
            out['estop_soft'] = bool(d.get('software_estop_enabled'))
        return out

    def send(self, arm_q, arm_qd, hand_q):
        if not self.execute: return
        if self.arm:
            for i, side in enumerate(('left', 'right')):
                q = arm_q[7*i:7*i+7].astype(np.float32); v = arm_qd[7*i:7*i+7].astype(np.float32)
                if self.a.arm_vel: self.arm[side].set_joint_pos_vel(q, v)
                else: self.arm[side].set_joint_pos(q)
        if self.hands is not None:
            for i, side in enumerate(('left', 'right')):
                q = np.asarray(hand_q[20*i:20*i+20], float); reg = getattr(self, 'regs', {}).get(side); self.hand_last[side] = q.copy()
                if side not in self.hand_sides: continue
                if reg is not None:
                    fb = self.hands.feedback(side)
                    if fb is not None: q = reg.step(time.monotonic(), q, *fb).compliant
                self.hands.command(side, q)

    def close(self):
        if self.hands is not None:
            try: self.hands.close()       # disables the hands (fingers go limp) and restores their current limit
            except Exception as e: print('hands close:', e, flush=True)
        self.arm.clear()


class Bridge:
    def __init__(self, a, robot):
        self.a = a; self.r = robot; self.ep = P.Endpoint(P.CMD_PORT, P.STATE_PORT)
        self.mode = P.INIT; self.fault = ''; self.seq = 0; self.cmd_seq = 0; self.ticks = 0
        self.arm_cmd = None; self.hand_cmd = None; self.queue = []; self.stale = 0; self.track_bad = 0.
        self.goto = None; self.goto_done = False; self.stop = False
        self.log = open(a.log, 'a') if a.log else None; self.t0 = time.monotonic(); self.rec = None

    def say(self, *x):
        msg = ' '.join(str(v) for v in x); print(f'[bridge {time.strftime("%H:%M:%S")}] {msg}', flush=True)
        if self.log: self.log.write(msg+'\n'); self.log.flush()

    def enter(self, mode, why=''):
        if mode != self.mode: self.say(f'{P.MODE_NAMES[self.mode]} -> {P.MODE_NAMES[mode]}', why)
        old = self.mode; self.mode = mode
        if self.a.record and mode == P.RUN and old != P.RUN: self._rec_start()
        if self.rec is not None and mode != P.RUN: self._rec_save()
        if mode in (P.FAULT, P.ESTOP): self.fault = why[:95]

    def _rec_start(self):
        """(11-20) --record: the RUN segment at full rate, for the command -> joint latency (deploy/hand_latency.py)"""
        self.rec = {'fb': [], 'cmd': [], 'ticks': [], 't_run': time.monotonic()}
        if getattr(self.r, 'hands', None) is not None: self.r.hands.rec = self.rec['fb']

    def _rec_save(self):
        rec = self.rec; self.rec = None
        if getattr(self.r, 'hands', None) is not None: self.r.hands.rec = None
        out = Path(self.a.record)/time.strftime('bridge-run-%Y%m%d-%H%M%S.npz')

        def save():
            try:
                fb = rec['fb']; cm = rec['cmd']; tk = rec['ticks']; out.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(out, t_run=rec['t_run'],
                    fb_t=np.array([x[0] for x in fb]), fb_side=np.array([x[1] for x in fb], np.int8), fb_hand_us=np.array([x[2] for x in fb], np.int64),
                    fb_q=np.array([x[3] for x in fb]), fb_eff=np.array([x[4] for x in fb]),
                    cmd_t=np.array([x[0] for x in cm]), cmd_hand=np.array([x[1] for x in cm]), cmd_arm=np.array([x[2] for x in cm]), cmd_new=np.array([x[3] for x in cm]),
                    cmd_arm_q=np.array([x[4] for x in cm]), tick_recv_t=np.array([x[0] for x in tk]), tick_sent_t=np.array([x[1] for x in tk]), tick_seq=np.array([x[2] for x in tk]))
                self.say(f'recorded the RUN: {len(fb)} hand feedback frames, {len(cm)} commands -> {out}')
            except Exception as e: self.say('record save failed:', repr(e))
        threading.Thread(target=save, daemon=False).start()

    def _init_hold(self, st):
        aq = np.clip(np.nan_to_num(st['arm_q']), ARM_LO+ARM_MARGIN, ARM_HI-ARM_MARGIN); hq = np.clip(np.nan_to_num(st['hand_q']), HAND_LO, HAND_HI)
        return aq, np.zeros(14), hq

    def hold_measured(self, st):
        if np.isfinite(st['arm_q']).all(): self.arm_cmd = np.clip(st['arm_q'], ARM_LO+ARM_MARGIN, ARM_HI-ARM_MARGIN)
        if np.isfinite(st['hand_q']).all(): self.hand_cmd = np.clip(st['hand_q'], HAND_LO, HAND_HI)
        self.queue = []; self.goto = None

    def handle(self, c, st):
        k = int(c['kind']); self.cmd_seq = int(c['seq'])
        if k == P.CMD_HOLD:
            if self.mode in (P.RUN, P.GOTO, P.HOLD): self.queue = []; self.goto = None; self.enter(P.HOLD, 'runner: hold')
        elif k == P.CMD_CLEAR:
            if self.mode == P.FAULT: self.hold_measured(st); self.fault = ''; self.enter(P.HOLD, 'runner: clear fault (holding the measured pose)')
        elif k == P.CMD_GOTO:
            if self.mode not in (P.HOLD, P.GOTO): return
            aq, hq = c['arm_q'][0].copy(), c['hand_q'][0].copy()
            if not (np.isfinite(aq).all() and np.isfinite(hq).all()): return
            sp = min(float(c['arm_speed']), self.a.goto_max_speed); hs = min(float(c['hand_speed']), self.a.goto_max_hand_speed)
            self.goto = (np.clip(aq, ARM_LO+ARM_MARGIN, ARM_HI-ARM_MARGIN), np.clip(hq, HAND_LO, HAND_HI), sp, hs); self.goto_done = False
            self.enter(P.GOTO, f'arm {sp:.2f} rad/s, hand {hs:.2f} rad/s, max joint travel {np.abs(aq-self.arm_cmd).max():.3f} rad')
        elif k == P.CMD_RUN:
            if self.mode == P.HOLD: self.queue = []; self.stale = 0; self.enter(P.RUN, 'runner: run')
        elif k == P.CMD_TICKS and self.mode == P.RUN:
            if self.rec is not None: self.rec['ticks'].append((time.monotonic(), float(c['t']), int(c['seq'])))
            n = int(c['n']); self.queue = [(c['arm_q'][i].copy(), c['arm_qd'][i].copy(), c['hand_q'][i].copy()) for i in range(n)]

    def step(self):
        st = self.r.read(); now = time.monotonic(); self.ticks += 1
        for c in self.ep.drain(P.CMD, P.MAGIC_CMD): self.handle(c, st)
        # ---- watchdogs
        if self.mode == P.INIT and not st.get('estop_known', True) and now-self.t0 < 6.:
            self.r.send(*(self._init_hold(st))); return                      # wait for the first E-stop state (streams the measured pose)
        if self.mode == P.INIT:
            if np.isfinite(st['arm_q']).all() or not self.r.arms_on: self.hold_measured(st)
            if self.arm_cmd is None: self.arm_cmd = np.clip(st['arm_q'] if np.isfinite(st['arm_q']).all() else np.zeros(14), ARM_LO+ARM_MARGIN, ARM_HI-ARM_MARGIN)
            if self.hand_cmd is None: self.hand_cmd = np.clip(np.nan_to_num(st['hand_q']), HAND_LO, HAND_HI)
            self.enter(P.HOLD, 'started: holding the measured pose')
        if st['arm_age'] > .05:
            self.gap = getattr(self, 'gap', 0.)
            if st['arm_age'] > self.gap+.05: self.say(f'arm state gap {st["arm_age"]*1e3:.0f} ms ({P.MODE_NAMES[self.mode]})')
            self.gap = st['arm_age']
        else: self.gap = 0.
        bad = ''
        if st['estop_button'] or st['estop_soft']: bad = 'E-stop ' + ('button' if st['estop_button'] else 'software') + ' (or no E-stop state)'
        if bad and self.mode != P.ESTOP: self.hold_measured(st); self.enter(P.ESTOP, bad)
        elif self.mode not in (P.ESTOP, P.FAULT):
            why = ''
            if self.r.arms_on and (st['arm_age'] > self.a.stale_ms/1e3 or not np.isfinite(st['arm_q']).all()): why = f'arm state stale {st["arm_age"]*1e3:.0f} ms'
            if self.r.hands_on and (max(st['hand_age']) > self.a.stale_ms/1e3 or not np.isfinite(st['hand_q']).all()): why = f'hand state stale {max(st["hand_age"])*1e3:.0f} ms'
            if self.r.arms_on and self.r.execute and self.mode in (P.RUN, P.GOTO):   # read-only: nothing is commanded, nothing to track
                err = np.abs(st['arm_q']-self.arm_cmd).max()
                self.track_bad = self.track_bad+DT if err > self.a.track_err else 0.
                if self.track_bad > self.a.track_time: why = f'arm tracking error {err:.3f} rad for {self.track_bad:.2f} s'
            if why: self.hold_measured(st); self.enter(P.FAULT, why)
        # ---- next target
        arm_v = np.zeros(14)
        new_tick = False
        if self.mode == P.GOTO:
            ga, gh, sp, hs = self.goto
            da = np.clip(ga-self.arm_cmd, -sp*DT, sp*DT); dh = np.clip(gh-self.hand_cmd, -hs*DT, hs*DT)
            self.arm_cmd = self.arm_cmd+da; self.hand_cmd = self.hand_cmd+dh; arm_v = da/DT
            if np.abs(ga-self.arm_cmd).max() < 1e-6 and np.abs(gh-self.hand_cmd).max() < 1e-6:
                self.goto_done = True; self.goto = None; self.enter(P.HOLD, 'goto reached')
        elif self.mode == P.RUN:
            if self.queue:
                aq, av, hq = self.queue.pop(0); self.stale = 0; new_tick = True
                if not (np.isfinite(aq).all() and np.isfinite(av).all() and np.isfinite(hq).all()):
                    self.hold_measured(st); self.enter(P.FAULT, 'non-finite command')
                else:
                    lim = self.a.run_arm_speed*DT; aq = np.clip(aq, ARM_LO+ARM_MARGIN, ARM_HI-ARM_MARGIN)
                    new = self.arm_cmd+np.clip(aq-self.arm_cmd, -lim, lim)
                    if np.abs(new-aq).max() > 1e-9: self.say(f'arm step capped by {np.abs(new-aq).max():.4f} rad')
                    self.arm_cmd = new; arm_v = np.clip(av, -self.a.run_arm_speed, self.a.run_arm_speed)
                    hl = self.a.run_hand_speed*DT; hq = np.clip(hq, HAND_LO, HAND_HI); self.hand_cmd = self.hand_cmd+np.clip(hq-self.hand_cmd, -hl, hl)
            else:
                self.stale += 1
                if self.stale*DT*1e3 > self.a.policy_timeout_ms: self.enter(P.HOLD, f'no command from the runner for {self.stale*10} ms: holding the last target')
        # ---- send and report
        self.r.send(self.arm_cmd, arm_v, self.hand_cmd)
        if self.rec is not None: self.rec['cmd'].append((time.monotonic(), self.hand_cmd.copy(), self.arm_cmd.copy(), new_tick, np.nan_to_num(st['arm_q'], nan=0.)))
        s = P.new_state(); self.seq += 1
        s['seq'] = self.seq; s['t'] = now; s['mode'] = self.mode; s['execute'] = int(self.r.execute); s['arms_on'] = int(self.r.arms_on); s['hands_on'] = int(self.r.hands_on)
        s['estop_button'] = int(st['estop_button']); s['estop_soft'] = int(st['estop_soft']); s['goto_done'] = int(self.goto_done); s['cmd_seq'] = self.cmd_seq
        s['fault'] = self.fault.encode()[:95]; s['arm_q'] = np.nan_to_num(st['arm_q'], nan=0.); s['arm_qd'] = st['arm_qd']; s['hand_q'] = np.nan_to_num(st['hand_q'], nan=0.)
        s['arm_cmd'] = self.arm_cmd; s['hand_cmd'] = self.hand_cmd; s['arm_age'] = st['arm_age']; s['hand_age'] = st['hand_age']; s['stale_ticks'] = self.stale; s['ticks'] = self.ticks
        self.ep.send(s)

    def run(self):
        nxt = time.monotonic(); over = 0
        while not self.stop:
            try: self.step()
            except Exception as e:
                self.say('ERROR', repr(e)); self.enter(P.FAULT, f'bridge error {e!r}')
            nxt += DT; d = nxt-time.monotonic()
            if d > 0: time.sleep(d)
            else:
                over += 1; nxt = time.monotonic()
                if over % 50 == 1: self.say(f'loop overrun ({over} so far)')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--fake', action='store_true', help='no robot: kinematic stand-in')
    p.add_argument('--arms', action='store_true', help='connect the arms (dexcontrol components)')
    p.add_argument('--hands', action='store_true', help='connect both Wuji hands')
    p.add_argument('--execute', action='store_true', help='allowed to send commands (else read-only)')
    p.add_argument('--set-position-mode', action='store_true', help='switch arms that are not in position mode (streams the measured pose first)')
    p.add_argument('--arm-vel', type=int, default=1, help='1: set_joint_pos_vel (position + velocity feed-forward), 0: set_joint_pos')
    p.add_argument('--hand-kp', type=float, default=4.0, help='written MIT kp (sim kp 2.0 x 2, as the Wuji reorient deploy; firmware applies ~1.9x)')
    p.add_argument('--hand-kd', type=float, default=.085, help='written MIT kd (sim kv 0.06 x sqrt 2)')
    p.add_argument('--hand-current-limit', type=float, default=1.0, help='A per finger joint while connected (restored on exit)')
    p.add_argument('--hand-sides', default='left,right', help="hands to connect: 'left,right' or 'left' (the other reports its last command)")
    p.add_argument('--hand-force-limit', type=float, default=0., help='N per fingertip: HACo compliance on every hand command (wuji_teleop.hand_compliance; '
                   'uncalibrated N, the SDK\'s 1 N*m/A); 0 = off')
    p.add_argument('--run-arm-speed', type=float, default=3.0, help='rad/s cap per arm joint in RUN (policy cap is 2.5)')
    p.add_argument('--run-hand-speed', type=float, default=6.0, help='rad/s cap per finger joint in RUN (reference peak ~5)')
    p.add_argument('--goto-max-speed', type=float, default=.3); p.add_argument('--goto-max-hand-speed', type=float, default=1.)
    p.add_argument('--track-err', type=float, default=.3, help='rad, arm tracking error that counts as bad')
    p.add_argument('--track-time', type=float, default=.3, help='s of bad tracking before FAULT')
    p.add_argument('--stale-ms', type=float, default=250., help='arm / hand state older than this -> FAULT (11-12: arm state 90 Hz, p99 13 ms, rare ~200 ms gaps)'); p.add_argument('--policy-timeout-ms', type=float, default=60.)
    p.add_argument('--dexmate', default=str(Path.home()/'Desktop/Dexmate'), help='Dexmate workspace (wuji_teleop)')
    p.add_argument('--log', default=None)
    p.add_argument('--record', default=None, metavar='DIR', help='(11-20) save every RUN at full rate (hand feedback frames, 100 Hz commands, runner ticks) to DIR/bridge-run-*.npz')
    a = p.parse_args()
    if a.fake: robot = FakeRobot(); robot.arms_on = robot.hands_on = True; robot.execute = True
    else:
        if not (a.arms or a.hands): p.error('pass --arms and/or --hands (or --fake)')
        for k in ('ROBOT_NAME', 'ZENOH_CONFIG'):
            if not os.environ.get(k): p.error(f'{k} is not set (use deploy/hw/run_bridge.sh)')
        robot = Robot(a.arms, a.hands, a.execute, a)
    b = Bridge(a, robot)
    def stop(*_): b.stop = True
    signal.signal(signal.SIGINT, stop); signal.signal(signal.SIGTERM, stop)
    b.say(f'running: fake={a.fake} arms={getattr(robot, "arms_on", False)} hands={getattr(robot, "hands_on", False)} execute={robot.execute}; '
          f'state -> udp {P.STATE_PORT}, commands <- udp {P.CMD_PORT}')
    try: b.run()
    finally:
        b.say('stopping: streaming the hold for 0.3 s')
        try:
            for _ in range(30):
                st = robot.read(); robot.send(b.arm_cmd, np.zeros(14), b.hand_cmd); time.sleep(DT)
        except Exception as e: b.say('final hold:', repr(e))
        robot.close(); b.ep.close()


if __name__ == '__main__':
    main()
