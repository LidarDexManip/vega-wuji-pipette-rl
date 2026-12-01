"""Real-robot runtime (layer: HEAD CAMERA CAPTURE). READ-ONLY: ~1 s of the head ZED's depth, its left image and IMU, and the measured
neck / arm joints, into one .npz for deploy/zed_calib.py. Publishes nothing, moves nothing.

Runs in the Dexmate venv. The camera frames come only through the Jetson endpoint with ROBOT_NAME unset, the joint state only through
the ROBOT_NAME route, and a dexcomm session is per process (Dexmate AGENTS.md), so each side runs in its own child process.
  deploy/hw/run_head_capture.sh [OUT.npz] [--frames 30]
"""
import argparse, json, os, subprocess, sys, tempfile, time
from pathlib import Path

import numpy as np

NS = 'dm/vgce08fed0a4-1u'


def camera_child(out, n, timeout):
    # (11-17) without ROBOT_NAME the node found the camera through a slow route (the Jetson's 192.168.1.70: left_rgb 4 Hz, imu 33 Hz, depth
    # none at all); with it, depth 26 Hz. CAPTURE_CAM_ROBOT_NAME=drop restores the old behaviour.
    if os.environ.get('CAPTURE_CAM_ROBOT_NAME', 'keep') == 'drop': os.environ.pop('ROBOT_NAME', None)
    from dexcomm import Node
    from dexcomm.codecs import DepthImageCodec, IMUDataCodec, RGBImageCodec
    depth, rgb, imu, tds = [], [], [], []
    node = Node(name='pipette_head_capture', namespace=os.environ.get('CAPTURE_NS', NS))
    subs = [node.create_subscriber(topic='sensors/head_camera/depth', callback=lambda m: depth.append(m), buffer_size=4),
            node.create_subscriber(topic='sensors/head_camera/left_rgb', callback=lambda m: rgb.append(m) if len(rgb) < 3 else None, buffer_size=1),
            node.create_subscriber(topic='sensors/head_camera/imu', callback=lambda m: imu.append(m), buffer_size=50)]
    t0 = time.time()
    while time.time()-t0 < timeout and len(depth) < n: time.sleep(.01)
    Z = []
    for m in depth[:n]:
        d = DepthImageCodec.decode(m); Z.append(np.asarray(d['data'], np.float32)); tds.append(int(d.get('timestamp_ns', 0)))
    res = {'depth': np.stack(Z) if Z else np.zeros((0, 600, 960), np.float32), 'depth_t_ns': np.array(tds)}
    if rgb:
        r = RGBImageCodec.decode(rgb[-1]); res['rgb'] = np.asarray(r['data'], np.uint8)
    acc = []
    for m in imu:
        try:
            d = IMUDataCodec.decode(m); acc.append(np.asarray(d.get('acc', d.get('linear_acceleration')), float).ravel()[:3])
        except Exception: pass
    res['imu_acc'] = np.array(acc) if acc else np.zeros((0, 3))
    np.savez(out, **res); print(f'camera: {len(Z)} depth frames, rgb {"yes" if rgb else "no"}, imu {len(acc)} samples', flush=True)
    sys.stdout.flush(); os._exit(0)


def state_child(out, duration):
    from dexcomm import Node
    from dexcomm.codecs import EStopStateCodec, JointStateCodec
    rows = {'state/head': [], 'state/arm/left': [], 'state/arm/right': []}; est = []
    node = Node(name='pipette_head_capture_state')
    subs = [node.create_subscriber(topic=t, callback=(lambda t: (lambda m: rows[t].append(m)))(t), buffer_size=4) for t in rows]
    subs.append(node.create_subscriber(topic='state/estop', callback=lambda m: est.append(m), buffer_size=1))
    time.sleep(duration)
    res = {}
    for t, ms in rows.items():
        q = np.array([np.asarray(JointStateCodec.decode(m)['pos'], float) for m in ms]) if ms else np.zeros((0, 3))
        res[t.replace('/', '_')] = q
    if est:
        d = EStopStateCodec.decode(est[-1]); d = getattr(d, 'data', d); res['estop_json'] = np.array(json.dumps({k: bool(v) if isinstance(v, (bool, int)) else str(v) for k, v in dict(d).items()}))
    np.savez(out, **res); print('state: ' + ', '.join(f'{t} {len(ms)} msgs' for t, ms in rows.items()), flush=True)
    sys.stdout.flush(); os._exit(0)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('out', nargs='?', default=None); p.add_argument('--frames', type=int, default=30); p.add_argument('--timeout', type=float, default=8.)
    p.add_argument('--child', choices=('camera', 'state'), help=argparse.SUPPRESS); p.add_argument('--child-out', help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.child == 'camera': return camera_child(a.child_out, a.frames, a.timeout)
    if a.child == 'state': return state_child(a.child_out, min(a.timeout, 2.5))
    out = Path(a.out or Path.home()/'Pictures/vega-head-camera'/time.strftime('calib-%Y%m%d-%H%M%S.npz')); out.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix='head_capture_'))
    procs = [subprocess.Popen([sys.executable, __file__, '--child', c, '--child-out', str(tmp/f'{c}.npz'), '--frames', str(a.frames), '--timeout', str(a.timeout)])
             for c in ('state', 'camera')]
    for pr in procs: pr.wait(timeout=a.timeout+20)
    cam = dict(np.load(tmp/'camera.npz')) if (tmp/'camera.npz').exists() else {}
    st = dict(np.load(tmp/'state.npz')) if (tmp/'state.npz').exists() else {}
    if not len(cam.get('depth', [])): sys.exit('no depth frames: is the head camera enabled with depth on in dexsensor? (Dexmate AGENTS.md)')
    head = st.get('state_head', np.zeros((0, 3)))
    if not len(head): sys.exit('no head joint state: is ROBOT_NAME / ZENOH_CONFIG set (run_head_capture.sh)?')
    arm = np.r_[st['state_arm_left'].mean(0), st['state_arm_right'].mean(0)] if len(st.get('state_arm_left', [])) and len(st.get('state_arm_right', [])) else np.full(14, np.nan)
    res = {**cam, 'head_q': head.mean(0), 'head_q_std': head.std(0), 'arm_q': arm, 'captured': np.array(time.strftime('%Y-%m-%d %H:%M:%S'))}
    if 'estop_json' in st: res['estop_json'] = st['estop_json']
    np.savez_compressed(out, **res)
    print(f'wrote {out}: {len(cam["depth"])} frames, head_q {np.round(res["head_q"], 4)} (std {np.round(res["head_q_std"], 4)})', flush=True)


if __name__ == '__main__':
    main()
