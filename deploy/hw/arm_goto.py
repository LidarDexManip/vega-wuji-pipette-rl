"""Real-robot runtime (layer: ARM MOVE). MOVES THE ARMS slowly to a named or given pose: a minimum-jerk joint-space move of both arms
together, peak joint speed --speed (default 0.25 rad/s). dexcontrol Arm components (never dexcontrol.Robot()), streamed at 100 Hz.
Aborts to holding the MEASURED pose on: E-stop pressed / unknown, tracking error > 0.25 rad for 0.2 s, any error, Ctrl-C.
Check the straight joint-space path for clearance before using a new pose.

  deploy/hw/run_arm_goto.sh reset                 # the teleop reset pose (+-1.82, 0, 0, -1.82, 0, 0, 0), forearms forward
  deploy/hw/run_arm_goto.sh --left q1..q7 --right q1..q7 [--speed 0.25] [--dry-run]
"""
import argparse, math, os, signal, sys, time

import numpy as np

POSES = {'reset': ([1.8209, 0, 0, -1.8208, 0, 0, 0], [-1.8209, 0, 0, -1.8208, 0, 0, 0])}   # wuji_teleop hardware_teleop reset pose (pi/2 + 0.25)
DT = .01


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('pose', nargs='?', choices=sorted(POSES)); p.add_argument('--left', type=float, nargs=7); p.add_argument('--right', type=float, nargs=7)
    p.add_argument('--speed', type=float, default=.25); p.add_argument('--dry-run', action='store_true')
    a = p.parse_args()
    if a.pose: tgt = {'left': np.array(POSES[a.pose][0]), 'right': np.array(POSES[a.pose][1])}
    elif a.left and a.right: tgt = {'left': np.array(a.left), 'right': np.array(a.right)}
    else: p.error('give a pose name or --left and --right')
    if not 0 < a.speed <= .5: p.error('--speed in (0, 0.5] rad/s')
    from dexbot_utils import RobotInfo
    from dexcomm import Node
    from dexcomm.codecs import EStopStateCodec
    from dexcontrol.core.arm import Arm
    est = {'v': None, 't': 0.}; node = Node(name='pipette_arm_goto')
    def on_est(m):
        try: d = EStopStateCodec.decode(m); est['v'] = dict(getattr(d, 'data', d)); est['t'] = time.monotonic()
        except Exception: pass
    sub = node.create_subscriber(topic='state/estop', callback=on_est, buffer_size=1)
    arms = {s: Arm(f'{s}_arm', RobotInfo()) for s in ('left', 'right')}
    for s, arm in arms.items():
        t0 = time.time()
        while True:
            try: arm.get_joint_pos(); break
            except Exception:
                if time.time()-t0 > 15: sys.exit(f'{s}: no state within 15 s')
                time.sleep(.05)
        if not all('position' in str(m) for m in arm.get_modes()): sys.exit(f'{s} arm not in position mode')
        lim = np.asarray(arm.joint_pos_limit, float); qn = np.asarray(arm.get_joint_pos(), float); moving = np.abs(tgt[s]-qn) > .01
        if ((tgt[s] < lim[:, 0]) | (tgt[s] > lim[:, 1])).any() or (moving & ((tgt[s] < lim[:, 0]+.05) | (tgt[s] > lim[:, 1]-.05))).any():
            sys.exit(f'{s} target outside the joint limits (a moving joint within 0.05 rad of one)')
    t0 = time.monotonic()
    while est['v'] is None and time.monotonic()-t0 < 6: time.sleep(.05)
    pressed = lambda: est['v'] is None or time.monotonic()-est['t'] > 5 or any(est['v'].get(k) for k in ('left_base_estop_enabled', 'right_base_estop_enabled', 'torso_estop_enabled', 'remote_estop_enabled', 'software_estop_enabled'))
    q0 = {s: np.asarray(arm.get_joint_pos(), float) for s, arm in arms.items()}
    travel = max(np.abs(tgt[s]-q0[s]).max() for s in arms); T = max(1., 1.875*travel/a.speed)
    print(f'from L {np.round(q0["left"], 3)} R {np.round(q0["right"], 3)}\n  to L {tgt["left"]} R {tgt["right"]}\n  max travel {travel:.3f} rad, {T:.1f} s (peak {a.speed} rad/s); E-stop {"PRESSED/unknown" if pressed() else "released"}', flush=True)
    if a.dry_run: os._exit(0)
    if pressed(): sys.exit('E-stop pressed or unknown: not moving')
    stop = {'why': None}; signal.signal(signal.SIGINT, lambda *_: stop.update(why='Ctrl-C')); bad = {s: 0 for s in arms}
    t0 = time.monotonic(); n = 0
    try:
        while stop['why'] is None:
            tau = min(1., (time.monotonic()-t0)/T); s_ = 10*tau**3-15*tau**4+6*tau**5; ds = (30*tau**2-60*tau**3+30*tau**4)/T
            for s, arm in arms.items():
                c = q0[s]+(tgt[s]-q0[s])*s_; v = (tgt[s]-q0[s])*ds; arm.set_joint_pos_vel(c.astype(np.float32), v.astype(np.float32))
                err = np.abs(np.asarray(arm.get_joint_pos(), float)-c).max(); bad[s] = bad[s]+1 if err > .25 else 0
                if bad[s] > 20: stop['why'] = f'{s} tracking error {err:.3f} rad'
            if pressed(): stop['why'] = 'E-stop'
            if tau >= 1. and time.monotonic()-t0 > T+1.: break
            n += 1; time.sleep(max(0., t0+n*DT-time.monotonic()))
    except Exception as e: stop['why'] = f'error {e!r}'
    if stop['why']:
        print('ABORT:', stop['why'], '-> holding the measured pose', flush=True)
        hold = {s: np.asarray(arm.get_joint_pos(), float) for s, arm in arms.items()}
        for _ in range(100):
            for s, arm in arms.items(): arm.set_joint_pos_vel(hold[s].astype(np.float32), np.zeros(7, np.float32))
            time.sleep(DT)
    q1 = {s: np.asarray(arm.get_joint_pos(), float) for s, arm in arms.items()}
    print(f'reached L {np.round(q1["left"], 3)} R {np.round(q1["right"], 3)}; max error {max(np.abs(q1[s]-tgt[s]).max() for s in arms):.3f} rad', flush=True)
    os._exit(1 if stop['why'] else 0)


if __name__ == '__main__':
    main()
