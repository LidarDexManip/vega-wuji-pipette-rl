"""ZED Mini -> shared-memory frame buffer for dual_cam_view.py, which starts it in the conda env digit_hardware (pyzed works there,
not in .venv-rl-head). Records every grabbed frame itself (dual_cam_rec.StreamWriter) when told to on stdin, so viewer lag never drops ZED
frames.   zed_pub.py BUF_PATH DEPTH_MODE PARENT_PID       stdin commands: 'rec <dir>' / 'stop'; exits when the parent goes away.
Buffer: float64 header[NH] | uint8 rectified left H x W x 3 (BGR) | float32 depth H x W (m, left camera).
Header: 0 seq, 1 busy, 2 serial, 3 status (0 opening, 1 open, -1 failed), 4-6 acc (m/s2), 7-9 gyro (deg/s), 10 host time (s), 11 fw,
12-15 rectified left fx fy cx cy (px), 16 recording (0/1), 17 recorded frames, 18 dropped, 19 recorder error (0/1), 20 image time (s, camera)."""
import os, signal, sys, threading, time
import numpy as np, pyzed.sl as sl
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dual_cam_rec import StreamWriter, depth_to_mm

W, H, NH = 1280, 720, 32
signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))   # so the recorder and zed.close() run in `finally`
path, mode, ppid = sys.argv[1], sys.argv[2], int(sys.argv[3])
buf = np.memmap(path, dtype=np.uint8, mode='r+')
hdr = buf[:NH*8].view(np.float64); left = buf[NH*8:NH*8+H*W*3].reshape(H, W, 3); dep = buf[NH*8+H*W*3:].view(np.float32).reshape(H, W)
cmd = []
threading.Thread(target=lambda: [cmd.append(l.strip()) for l in sys.stdin], daemon=True).start()

zed = sl.Camera(); ip = sl.InitParameters(); ip.camera_resolution = sl.RESOLUTION.HD720; ip.camera_fps = 30; ip.coordinate_units = sl.UNIT.METER
ip.depth_mode = {'neural': sl.DEPTH_MODE.NEURAL, 'ultra': sl.DEPTH_MODE.ULTRA, 'performance': sl.DEPTH_MODE.PERFORMANCE}[mode]; ip.depth_maximum_distance = 3.
err = zed.open(ip)
if err != sl.ERROR_CODE.SUCCESS:
    hdr[3] = -1; print('ZED open failed:', err, flush=True); sys.exit(1)
info = zed.get_camera_information(); hdr[2] = info.serial_number; hdr[11] = info.camera_configuration.firmware_version
lc = info.camera_configuration.calibration_parameters.left_cam; hdr[12:16] = [lc.fx, lc.fy, lc.cx, lc.cy]
hdr[3] = 1; print(f'{info.camera_model} serial {info.serial_number} open, depth {mode}', flush=True)
L, D, sd, rt = sl.Mat(), sl.Mat(), sl.SensorsData(), sl.RuntimeParameters(); rec = None; tfail = None
COLS = ['host_time_s', 'image_time_ns', 'acc_x', 'acc_y', 'acc_z', 'gyro_x_dps', 'gyro_y_dps', 'gyro_z_dps']
try:
    while os.getppid() == ppid:
        while cmd:
            c = cmd.pop(0)
            if c.startswith('rec ') and rec is None:
                rec = StreamWriter(c[4:], 'zed_left', (W, H), 30, COLS); hdr[16:20] = [1, 0, 0, 0]; print('recording ->', c[4:], flush=True)
            elif c == 'stop' and rec is not None:
                r = rec.close(); rec = None; hdr[16] = 0; hdr[17] = r['frames']; hdr[18] = r['dropped']; print('recording stopped', r, flush=True)
        if zed.grab(rt) != sl.ERROR_CODE.SUCCESS:
            tfail = tfail or time.time()
            if time.time()-tfail > 2.:        # the camera left the USB bus (replug / hub reset): the old handle never recovers, so reopen it
                hdr[3] = 0; print('ZED lost (grab fails for 2 s), reopening', flush=True); zed.close()
                while os.getppid() == ppid and zed.open(ip) != sl.ERROR_CODE.SUCCESS: time.sleep(1.)
                hdr[3] = 1; tfail = None; print('ZED reopened', flush=True)
            time.sleep(.002); continue
        tfail = None
        zed.retrieve_image(L, sl.VIEW.LEFT); zed.retrieve_measure(D, sl.MEASURE.DEPTH)
        ts = zed.get_timestamp(sl.TIME_REFERENCE.IMAGE).get_nanoseconds(); now = time.time()
        acc = gyr = (np.nan, np.nan, np.nan)
        if zed.get_sensors_data(sd, sl.TIME_REFERENCE.CURRENT) == sl.ERROR_CODE.SUCCESS:
            im = sd.get_imu_data(); acc = im.get_linear_acceleration(); gyr = im.get_angular_velocity()
        l = L.get_data()[:, :, :3]; d = D.get_data()
        hdr[1] = 1; left[:] = l; dep[:] = d; hdr[4:7] = acc; hdr[7:10] = gyr; hdr[10] = now; hdr[20] = ts*1e-9; hdr[1] = 0; hdr[0] += 1
        if rec is not None:
            rec.put(l.copy(), depth_to_mm(d), [f'{now:.6f}', ts, *[f'{x:.4f}' for x in acc], *[f'{x:.4f}' for x in gyr]])
            hdr[17] = rec.n; hdr[18] = rec.dropped; hdr[19] = 1 if rec.err else 0
finally:
    if rec is not None: print('recording stopped', rec.close(), flush=True); hdr[16] = 0
    zed.close()
