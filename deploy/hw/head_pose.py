"""Real-robot runtime (layer: HEAD POSE). MOVES THE HEAD, slowly, to the pose the task scene's camera was built for:
neck (head_j1, head_j2, head_j3) = (0.878, 0.017, 0.386) rad (perception/ego_holders.NECK; the real robot's reading, 11-10).

Uses the dexcontrol Head component directly (NOT dexcontrol.Robot(), whose construction drives the head to [0, 0, 0] at 3.2 rad/s).
Refuses when the E-stop state is pressed or unknown. Streams a straight joint-space ramp at --speed (default 0.15 rad/s) at 50 Hz with
set_joint_pos_vel, then holds 1 s and reports the reached pose. Ctrl-C stops the ramp where it is (the head holds its last target).
  deploy/hw/run_head_pose.sh [--target 0.878 0.017 0.386] [--speed 0.15] [--dry-run]
"""
import argparse, os, sys, time

import numpy as np

LIMITS = np.array([[-1.483, 1.483], [-2.792, 2.792], [-1.378, 1.483]])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--target', type=float, nargs=3, default=(.878, .017, .386)); p.add_argument('--speed', type=float, default=.15)
    p.add_argument('--dry-run', action='store_true', help='read and print the plan only'); p.add_argument('--enable', action='store_true',
                   help="set the head mode to 'enable' first (only if it does not follow; streams the measured pose before switching)")
    a = p.parse_args()
    if not 0 < a.speed <= .4: p.error('--speed must be in (0, 0.4] rad/s')
    tgt = np.asarray(a.target, float)
    if ((tgt < LIMITS[:, 0]+.05) | (tgt > LIMITS[:, 1]-.05)).any(): p.error(f'target {tgt} outside the head limits (- 0.05 rad)')
    from dexbot_utils import RobotInfo
    from dexcomm import Node
    from dexcomm.codecs import EStopStateCodec
    from dexcontrol.core.head import Head
    est = []; node = Node(name='pipette_head_pose'); sub = node.create_subscriber(topic='state/estop', callback=lambda m: est.append(m), buffer_size=1)
    head = Head('head', RobotInfo()); t0 = time.time()
    while True:
        try: q0 = np.asarray(head.get_joint_pos(), float); break
        except Exception:
            if time.time()-t0 > 5: sys.exit('no head state within 5 s')
            time.sleep(.05)
    t0 = time.time()
    while not est and time.time()-t0 < 3: time.sleep(.05)
    if not est: sys.exit('no E-stop state: refusing to move')
    d = EStopStateCodec.decode(est[-1]); d = dict(getattr(d, 'data', d))
    pressed = any(d.get(k) for k in ('left_base_estop_enabled', 'right_base_estop_enabled', 'torso_estop_enabled', 'remote_estop_enabled', 'software_estop_enabled'))
    T = float(np.abs(tgt-q0).max()/a.speed)
    print(f'head now {np.round(q0, 4)} -> target {np.round(tgt, 4)}: max travel {np.abs(tgt-q0).max():.3f} rad, {T:.1f} s at {a.speed} rad/s; E-stop {"PRESSED" if pressed else "released"}', flush=True)
    if a.dry_run: return
    if pressed: sys.exit('E-stop is on: not moving')
    if a.enable:
        for _ in range(25): head.set_joint_pos_vel(q0, np.zeros(3)); time.sleep(.02)
        head.set_mode('enable'); time.sleep(.3)
    n = max(1, int(np.ceil(T/.02))); v = (tgt-q0)/max(T, 1e-6)
    try:
        for i in range(1, n+1):
            q = q0+(tgt-q0)*i/n; head.set_joint_pos_vel(q, v if i < n else np.zeros(3)); time.sleep(.02)
        for _ in range(50): head.set_joint_pos_vel(tgt, np.zeros(3)); time.sleep(.02)
    except KeyboardInterrupt:
        print('stopped by Ctrl-C', flush=True)
    q1 = np.asarray(head.get_joint_pos(), float)
    print(f'head reached {np.round(q1, 4)} (error {np.round(q1-tgt, 4)} rad)', flush=True)
    if np.abs(q1-q0).max() < .01 and np.abs(tgt-q0).max() > .05:
        print('the head did not move: it is probably not enabled. Re-run with --enable.', flush=True)
    os._exit(0)


if __name__ == '__main__':
    main()
