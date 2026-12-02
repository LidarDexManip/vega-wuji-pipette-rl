"""Real-robot runtime (layer: ARM TRACKING TEST). MOVES THE ARMS: one arm, one joint at a time, 0.1 rad around the current pose, to
measure how the Vega arm controller follows streamed commands (what the policy's 100 Hz arm ticks rely on). Dexmate venv.

Per joint, moving AWAY from the nearer joint limit (all other joints held at the start pose):
  step     a 0.1 rad ramp at 1.5 rad/s, hold 1.4 s, back, hold 1.4 s                (delay, rise, overshoot, error at rest)
  sine_p   0.05 (1 - cos 2 pi f t) rad, f 1 Hz, 2 cycles, position only (qd* = 0)
  sine_v   the same with velocity feed-forward (set_joint_pos_vel), f 1 Hz and 2 Hz   (lag, amplitude ratio)
dexcontrol Arm components (never dexcontrol.Robot()); streamed at 100 Hz with set_joint_pos_vel. Aborts to holding the MEASURED pose on:
the E-stop state pressed / unknown for 5 s, tracking error > --abort-err for 0.2 s, any exception, Ctrl-C. At the end the start pose is
streamed for 1 s (the arm keeps its last target).
  deploy/hw/run_arm_track.sh [--arms left right] [--amp 0.1] [--joints 1 2 3 4 5 6 7]
"""
import argparse, json, math, os, signal, sys, threading, time
from pathlib import Path

import numpy as np

DT = .01


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--arms', nargs='+', default=['left', 'right']); p.add_argument('--joints', nargs='+', type=int, default=list(range(1, 8)))
    p.add_argument('--amp', type=float, default=.1); p.add_argument('--abort-err', type=float, default=.25); p.add_argument('--out', default=None)
    a = p.parse_args()
    from dexbot_utils import RobotInfo
    from dexcomm import Node
    from dexcomm.codecs import EStopStateCodec
    from dexcontrol.core.arm import Arm
    est = {'v': None, 't': 0.}; node = Node(name='pipette_arm_track')
    def on_est(m):
        try: d = EStopStateCodec.decode(m); d = dict(getattr(d, 'data', d)); est['v'] = d; est['t'] = time.monotonic()
        except Exception: pass
    sub = node.create_subscriber(topic='state/estop', callback=on_est, buffer_size=1)
    info = RobotInfo(); arms = {s: Arm(f'{s}_arm', info) for s in ('left', 'right')}
    for s, arm in arms.items():
        t0 = time.time()
        while True:
            try: arm.get_joint_pos(); break
            except Exception:
                if time.time()-t0 > 15: sys.exit(f'{s}: no state within 15 s')
                time.sleep(.05)
        modes = [str(m) for m in arm.get_modes()]
        if not all('position' in m for m in modes): sys.exit(f'{s} arm not in position mode: {modes}')
    t0 = time.monotonic()
    while est['v'] is None and time.monotonic()-t0 < 6: time.sleep(.05)
    pressed = lambda: est['v'] is None or time.monotonic()-est['t'] > 5 or any(est['v'].get(k) for k in ('left_base_estop_enabled', 'right_base_estop_enabled', 'torso_estop_enabled', 'remote_estop_enabled', 'software_estop_enabled'))
    if pressed(): sys.exit('E-stop pressed or unknown: not moving')
    q0 = {s: np.asarray(arm.get_joint_pos(), float) for s, arm in arms.items()}
    lim = {s: np.asarray(arm.joint_pos_limit, float) for s, arm in arms.items()}
    log = []; stop = {'why': None}
    signal.signal(signal.SIGINT, lambda *_: stop.update(why='Ctrl-C'))
    cmd = {s: q0[s].copy() for s in arms}; bad = {s: 0 for s in arms}

    def tick(target, vel):
        """one 100 Hz tick: send, read, log, watchdogs"""
        for s, arm in arms.items():
            arm.set_joint_pos_vel(target[s].astype(np.float32), vel[s].astype(np.float32))
        now = time.monotonic(); row = {'t': now}
        for s, arm in arms.items():
            q = np.asarray(arm.get_joint_pos(), float); v = np.asarray(arm.get_joint_vel(), float)
            row[s] = (target[s].copy(), vel[s].copy(), q, v, arm.get_timestamp_ns())
            err = np.abs(q-target[s]).max(); bad[s] = bad[s]+1 if err > a.abort_err else 0
            if bad[s] > 20: stop['why'] = f'{s} tracking error {err:.3f} rad'
        if pressed(): stop['why'] = 'E-stop'
        log.append(row)

    def run(fn, T, label, s, j):
        t0 = time.monotonic(); n = 0; log.append({'mark': label, 'arm': s, 'joint': j, 't': t0})
        while time.monotonic()-t0 < T and stop['why'] is None:
            t = time.monotonic()-t0; tgt, vel = fn(t)
            tick(tgt, vel); n += 1; time.sleep(max(0., t0+n*DT-time.monotonic()))

    zero = {s: np.zeros(7) for s in arms}
    try:
        run(lambda t: (q0, zero), .5, 'hold', None, None)
        for s in a.arms:
            for j in [k-1 for k in a.joints]:
                lo, hi = lim[s][j]; d = 1. if (hi-q0[s][j]) > (q0[s][j]-lo) else -1.
                if not (lo+.1 <= q0[s][j]+d*a.amp <= hi-.1): print(f'{s} j{j+1}: no room for {a.amp} rad, skipped', flush=True); continue
                def with_(x, v=0.):
                    tg = {k: q0[k].copy() for k in arms}; vl = {k: np.zeros(7) for k in arms}; tg[s][j] += x; vl[s][j] = v; return tg, vl
                A = a.amp; ramp = A/1.5
                run(lambda t: with_(d*A*min(1., t/ramp), d*1.5 if t < ramp else 0.), 1.5, 'step_up', s, j)
                run(lambda t: with_(d*A*(1-min(1., t/ramp)), -d*1.5 if t < ramp else 0.), 1.5, 'step_down', s, j)
                for label, f, ff in (('sine_p_1hz', 1., False), ('sine_v_1hz', 1., True), ('sine_v_2hz', 2., True)):
                    w = 2*math.pi*f
                    run(lambda t, w=w, ff=ff: with_(d*A/2*(1-math.cos(w*t)), d*A/2*w*math.sin(w*t) if ff else 0.), 2./f, label, s, j)
                run(lambda t: with_(0.), .4, 'rest', s, j)
                print(f'{s} j{j+1} done (direction {d:+.0f})', flush=True)
                if stop['why']: break
            if stop['why']: break
    except Exception as e:
        stop['why'] = f'error {e!r}'
    finally:
        if stop['why']:
            print('ABORT:', stop['why'], '-> holding the measured pose', flush=True)
            hold = {s: np.asarray(arm.get_joint_pos(), float) for s, arm in arms.items()}
            for _ in range(100):
                for s, arm in arms.items(): arm.set_joint_pos_vel(hold[s].astype(np.float32), np.zeros(7, np.float32))
                time.sleep(DT)
        else:
            for _ in range(100):
                for s, arm in arms.items(): arm.set_joint_pos_vel(q0[s].astype(np.float32), np.zeros(7, np.float32))
                time.sleep(DT)
    out = Path(a.out or Path.home()/'Pictures/vega-arm-track'/time.strftime('arm-track-%Y%m%d-%H%M%S.npz')); out.parent.mkdir(parents=True, exist_ok=True)
    rows = [r for r in log if 'mark' not in r]; marks = [r for r in log if 'mark' in r]
    sv = {'t': np.array([r['t'] for r in rows])}
    for s in arms:
        for i, k in enumerate(('cmd_q', 'cmd_qd', 'q', 'qd', 'stamp_ns')): sv[f'{s}_{k}'] = np.array([r[s][i] for r in rows])
    np.savez_compressed(out, **sv, marks=np.array(json.dumps(marks)), meta=np.array(json.dumps({'q0': {s: q0[s].tolist() for s in arms}, 'amp': a.amp, 'why': stop['why']})))
    print('wrote', out, flush=True); os._exit(0 if not stop['why'] else 1)


if __name__ == '__main__':
    main()
