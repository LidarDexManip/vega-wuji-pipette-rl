"""Real-robot runtime (layer: WRIST CAMERA CAPTURE, runs ON THE JETSON). Read-only: a short burst from every RealSense D405 attached to
the robot's Jetson (depth z16 + the D405's colour image), saved to one .npz with each camera's serial, intrinsics and depth scale.

On the Jetson (Python 3.10 conda env with pyrealsense2 2.59.2; the newer cp312 wheels need glibc 2.38, Ubuntu 22.04 has 2.35):
  ~/pipette_rs/env/bin/python d405_capture.py OUT.npz [--frames 15] [--res 640x480] [--fps 15] [--list]
Both cameras sit on USB 2.1 (11-16), which limits the modes: --list prints what each one offers.
"""
import argparse, json, time

import numpy as np
import pyrealsense2 as rs


def main():
    p = argparse.ArgumentParser(); p.add_argument('out', nargs='?'); p.add_argument('--frames', type=int, default=15)
    p.add_argument('--res', default='640x480'); p.add_argument('--fps', type=int, default=15); p.add_argument('--list', action='store_true')
    a = p.parse_args(); W, H = map(int, a.res.split('x'))
    devs = list(rs.context().query_devices())
    if a.list:
        for d in devs:
            sn = d.get_info(rs.camera_info.serial_number); modes = set()
            for s in d.query_sensors():
                for pr in s.get_stream_profiles():
                    v = pr.as_video_stream_profile(); modes.add(f'{pr.stream_name()} {v.width()}x{v.height()} {pr.format()} @{pr.fps()}')
            print(sn, sorted(m for m in modes if 'Depth' in m or 'Color' in m)[:40])
        return
    out = {}; meta = []
    for d in devs:
        sn = d.get_info(rs.camera_info.serial_number); pipe = rs.pipeline(); cfg = rs.config(); cfg.enable_device(sn)
        cfg.enable_stream(rs.stream.depth, W, H, rs.format.z16, a.fps); cfg.enable_stream(rs.stream.color, W, H, rs.format.rgb8, a.fps)
        prof = pipe.start(cfg)
        try:
            ds = prof.get_device().first_depth_sensor(); scale = ds.get_depth_scale()
            di = prof.get_stream(rs.stream.depth).as_video_stream_profile().get_intrinsics(); ci = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
            for _ in range(10): pipe.wait_for_frames(3000)                       # auto exposure settles
            Z, C = [], None
            for _ in range(a.frames):
                f = pipe.wait_for_frames(3000); Z.append(np.asanyarray(f.get_depth_frame().get_data()).copy()); C = np.asanyarray(f.get_color_frame().get_data()).copy()
        finally: pipe.stop()
        out[f'depth_{sn}'] = np.stack(Z); out[f'color_{sn}'] = C
        K = lambda i: [[i.fx, 0, i.ppx], [0, i.fy, i.ppy], [0, 0, 1]]
        meta.append({'serial': sn, 'port': d.get_info(rs.camera_info.physical_port), 'usb': d.get_info(rs.camera_info.usb_type_descriptor),
                     'fw': d.get_info(rs.camera_info.firmware_version), 'depth_scale': scale, 'K_depth': K(di), 'K_color': K(ci), 'res': [W, H], 'fps': a.fps})
        print(f'{sn}: {len(Z)} frames, scale {scale*1e3:.3f} mm/unit, fx {di.fx:.1f}, valid {np.mean(np.stack(Z) > 0):.0%}', flush=True)
    out['meta'] = np.array(json.dumps(meta)); out['captured'] = np.array(time.strftime('%Y-%m-%d %H:%M:%S'))
    np.savez_compressed(a.out, **out); print('wrote', a.out)


if __name__ == '__main__':
    main()
