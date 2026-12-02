"""Robot preflight for a p01 hardware session (READ-ONLY, ~30 s): every precondition of the run in one table, with the fix for each failure.
Run it FIRST, before any code or robot work, so a dead camera or a rebooted Jetson shows up in minute one (12-02: found one by one, ~30 min).

  .venv-rl-head/bin/python -I deploy/hw/preflight.py [--task tasks/task_p01L4vtec_left_take4] [--wrist-serial 315122272794]

Checks: Jetson reachable (uptime: a reboot kills the wrist stream and can leave the head ZED unopened); head camera (dexsensor active,
depth frames arrive, no ZED open errors since boot); wrist D405 stream (process on the Jetson, frames to the PC); bridge (running, hold,
arms + hands on, no fault); head pose vs the deployment pose (0.878, 0.017, 0.386); arms vs the task's start pose.
Nothing is commanded: the bridge is only read, the head only through head_pose.py --dry-run.
"""
import argparse, json, re, subprocess, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/'deploy'/'hw')]
JET = 'dexmate@192.168.50.20'
HEAD_TARGET = np.array([.878, .017, .386])
FIX = {
    'jetson': 'power / network of the Jetson (192.168.50.20)',
    'head_cam': "on the Jetson: sudo systemctl restart nvargus-daemon && sudo systemctl restart dexsensor; if the log still says 'detected, but the sensor "
                "device failed to open': reconnect the head camera / power-cycle the robot",
    'wrist': 'scp deploy/hw/d405_stream.py dexmate@192.168.50.20:pipette_rs/ && ssh dexmate@192.168.50.20 "cd ~/pipette_rs && exec env/bin/python '
             'd405_stream.py --res 480x270 --fps 60 --no-color"   (run in the background)',
    'bridge': 'deploy/hw/run_bridge.sh --arms --hands --execute --set-position-mode --record deploy/logs   (background; hands must be powered)',
    'head_pose': 'deploy/hw/run_head_pose.sh --enable; then --target 0.866 0.0 0.383 --speed 0.05; then --target 0.881 0.027 0.386 --speed 0.03 '
                 '(overshoot: the neck stops ~10 mrad short)',
    'arms': 'run_student.py ... --meas nominal --start ckpt --goto-only --yes (checked straight move, table clearance printed first)',
}


def sh(cmd, timeout=20):
    try: r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout); return r.returncode, r.stdout+r.stderr
    except subprocess.TimeoutExpired: return 124, 'timeout'


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--task', default='tasks/task_p01L4vtec_left_take4'); p.add_argument('--wrist-serial', default='315122272794')
    a = p.parse_args(); rows = []; t0 = time.time()
    def add(name, ok, info, fix=None): rows.append((name, ok, info, None if ok else fix)); print(f"{'OK  ' if ok else 'FAIL'} {name:12s} {info}", flush=True)
    # ---- Jetson + head camera (one ssh)
    rc, out = sh(f"ssh -o BatchMode=yes -o ConnectTimeout=4 {JET} 'cat /proc/uptime; systemctl is-active dexsensor; "
                 f"journalctl -u dexsensor -b --no-pager 2>/dev/null | grep -c -E \"failed to open|CAMERA NOT DETECTED|STREAM FAILED|Receive thread is not running\"; "
                 f"journalctl -u dexsensor -b --no-pager 2>/dev/null | grep -E \"failed to open|NOT DETECTED|STREAM FAILED|Added sensor\" | tail -1 | cut -c1-140; "
                 f"pgrep -af \"[d]405_stream.py\" | head -1'", 15)
    if rc != 0: add('jetson', False, f'ssh failed: {out.strip()[:120]}', FIX['jetson']); lines = []
    else:
        lines = out.strip().splitlines(); up = float(lines[0].split()[0]); add('jetson', True, f'up {up/60:.0f} min' + ('  (rebooted recently: check the streams)' if up < 3600 else ''))
    if lines:
        svc = lines[1].strip(); nerr = int(lines[2]) if lines[2].strip().isdigit() else -1; last = lines[3] if len(lines) > 3 else ''
        stream = next((l for l in lines[4:] if 'd405_stream' in l), '') if len(lines) > 4 else ''
        rc2, o2 = sh(f'{ROOT}/deploy/hw/run_head_capture.sh /tmp/preflight_head.npz --frames 1 --timeout 8', 25)
        depth_ok = rc2 == 0 and 'no depth' not in o2.lower() and Path('/tmp/preflight_head.npz').exists()
        add('head_cam', svc == 'active' and depth_ok, f'dexsensor {svc}; depth frames {"yes" if depth_ok else "NO"}; ZED open errors since boot {nerr}'
            + (f'; last: {last.split("]")[-1].strip()[:90]}' if (nerr and not depth_ok) else ''), FIX['head_cam'])
        add('wrist_proc', bool(stream), (stream.split('python ')[-1][:70] if stream else 'd405_stream.py not running on the Jetson'), FIX['wrist'])
    # ---- wrist frames to the PC
    try:
        from deploy import wristcam as WC
        cams = WC.JetsonWristCams(None, a.wrist_serial); cams.start(timeout=4.); n0 = cams.count[a.wrist_serial]; time.sleep(1.); n1 = cams.count[a.wrist_serial]; cams.stop()
        add('wrist_cam', n1 > n0, f'D405 {a.wrist_serial}: {n1-n0} frames/s')
    except Exception as e: add('wrist_cam', False, f'{type(e).__name__}: {str(e)[:100]}', FIX['wrist'])
    # ---- bridge
    try:
        from deploy.run_student import Link, mode_name
        s = Link().state(wait=1.5)
        if s is None: add('bridge', False, 'no state packets', FIX['bridge'])
        else:
            ok = mode_name(s) == 'hold' and bool(s['arms_on']) and bool(s['hands_on']) and bool(s['execute']) and not s['fault']
            add('bridge', ok, f"mode {mode_name(s)}, execute {bool(s['execute'])}, arms {bool(s['arms_on'])}, hands {bool(s['hands_on'])}"
                + (f", fault {s['fault'].decode()}" if s['fault'] else '') + (f", E-stop {bool(s['estop_button'])}" if s['estop_button'] else ''), FIX['bridge'])
            r = np.load(ROOT/a.task/'reference.npz'); c0 = np.asarray(r['ctrl_sim'][0], float)
            arm0 = np.r_[c0[:7], c0[27:34]]; d = np.abs(np.asarray(s['arm_q'])-arm0); far = d.max()
            add('arms', far < .6, f'max {far:.2f} rad from the task start pose (joint {int(d.argmax())})' + ('  -> far: a folded / reset pose?' if far >= .6 else ''), FIX['arms'])
    except Exception as e: add('bridge', False, f'{type(e).__name__}: {str(e)[:100]}', FIX['bridge'])
    # ---- head pose (dry run: reads only)
    rc, out = sh(f'{ROOT}/deploy/hw/run_head_pose.sh --dry-run', 40)
    m = re.search(r'head now \[\s*([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\]', out)
    if m:
        hq = np.array([float(x) for x in m.groups()]); e = np.abs(hq-HEAD_TARGET).max()
        add('head_pose', e < .01, f'neck {hq.round(4).tolist()}, max error {e*1e3:.0f} mrad (need < 10)', FIX['head_pose'])
    else: add('head_pose', False, f'could not read the head: {out.strip()[-120:]}', FIX['head_pose'])
    bad = [r for r in rows if not r[1]]
    print(f'\n{len(rows)-len(bad)}/{len(rows)} OK in {time.time()-t0:.0f} s' + ('' if not bad else ' -- fix in this order:'))
    for name, _, _, fix in bad: print(f'  {name}: {fix}')
    return 0 if not bad else 1


if __name__ == '__main__':
    sys.exit(main())
