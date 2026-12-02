"""Real-robot runtime (layer: WRIST CAMERA STREAM, runs ON THE JETSON). Read-only: streams both wrist RealSense D405s to TCP clients
(the PC: deploy/d405_view.py live view, deploy/hw/wrist_session.py recorder; later the policy's wrist images). Several clients at once.
UDP --port+1 answers any datagram with the Jetson's time.time() (f64): the PC's clock offset for latency measurements.

Both D405s are on the Jetson's USB (11-16: one USB 2.1 hub, ports 1-2.3.3 / 1-2.3.4, 480 Mb/s SHARED). The D405's colour must have the
depth stream's size and rate. Depth 640x480 z16 @30 is ~150 Mb/s per camera (fine for two); with colour (rgb8) a pair needs ~740 Mb/s
at 30 fps, so colour runs at 15 fps (default) and the policy uses --no-color (depth @30).

Jetson: ~/pipette_rs/env/bin/python d405_stream.py [--port 47620] [--fps 30] [--no-color]
Wire format per frame: u32 n + JSON header (serial, frame number, device time ms + its domain, host arrival time, send time, width,
height, depth scale, frame metadata when the backend has it),
u32 n + zlib(depth uint16 row-major), u32 n + JPEG colour (n = 0 without colour). The first message after connecting is a JSON line
with every camera's metadata.
"""
import argparse, io, json, socket, struct, threading, time, zlib

import numpy as np
import pyrealsense2 as rs


class Cam:
    def __init__(self, sn, w, h, fps, color):
        self.sn = sn; self.pipe = rs.pipeline(); cfg = rs.config(); cfg.enable_device(sn)
        cfg.enable_stream(rs.stream.depth, w, h, rs.format.z16, fps)
        if color: cfg.enable_stream(rs.stream.color, w, h, rs.format.rgb8, fps)   # the D405 colour comes from the depth module: same size and fps
        prof = self.pipe.start(cfg); self.color = color
        self.scale = prof.get_device().first_depth_sensor().get_depth_scale()
        i = prof.get_stream(rs.stream.depth).as_video_stream_profile().get_intrinsics()
        self.K = [[i.fx, 0, i.ppx], [0, i.fy, i.ppy], [0, 0, 1]]; self.size = (i.width, i.height)
        self.latest = None; self.lock = threading.Lock(); self.stop = False; self.n = 0
        threading.Thread(target=self.loop, daemon=True).start()

    def loop(self):
        col = None
        while not self.stop:
            try: fs = self.pipe.wait_for_frames(2000)
            except RuntimeError: continue
            d = fs.get_depth_frame(); c = fs.get_color_frame() if self.color else None
            if c: col = np.asanyarray(c.get_data()).copy()
            if not d: continue
            self.n += 1; md = {}
            for k in ('frame_timestamp', 'sensor_timestamp', 'backend_timestamp', 'time_of_arrival', 'actual_exposure'):
                try:
                    f = getattr(rs.frame_metadata_value, k)
                    if d.supports_frame_metadata(f): md[k] = int(d.get_frame_metadata(f))
                except Exception: pass
            md['domain'] = str(d.get_frame_timestamp_domain()).split('.')[-1]
            with self.lock: self.latest = (np.asanyarray(d.get_data()).copy(), d.get_timestamp(), time.time(), self.n, col, md)

    def get(self):
        with self.lock: return self.latest


def jpeg(rgb):
    if rgb is None: return b''
    from PIL import Image
    b = io.BytesIO(); Image.fromarray(rgb).save(b, 'JPEG', quality=80); return b.getvalue()


def main():
    p = argparse.ArgumentParser(); p.add_argument('--port', type=int, default=47620); p.add_argument('--fps', type=int, default=0, help='default 15 with colour, 30 depth-only')
    p.add_argument('--res', default='640x480'); p.add_argument('--no-color', action='store_true'); p.add_argument('--send-hz', type=float, default=200., help='poll rate for new frames (adds up to 1/send-hz latency)')
    a = p.parse_args(); w, h = map(int, a.res.split('x')); a.fps = a.fps or (30 if a.no_color else 15)
    sns = [d.get_info(rs.camera_info.serial_number) for d in rs.context().query_devices()]
    cams = [Cam(sn, w, h, a.fps, not a.no_color) for sn in sns]
    print(f'D405s {sns} streaming {w}x{h}@{a.fps}{"" if a.no_color else " + colour"}; waiting on tcp :{a.port}', flush=True)
    def time_echo():
        u = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); u.bind(('0.0.0.0', a.port+1))
        while True:
            m, addr = u.recvfrom(64); u.sendto(m[:16] + struct.pack('<d', time.time()), addr)
    threading.Thread(target=time_echo, daemon=True).start()

    def serve(conn, addr):
        meta = [{'serial': c.sn, 'K': c.K, 'scale': c.scale, 'size': c.size} for c in cams]
        last = {c.sn: 0 for c in cams}
        try:
            conn.sendall((json.dumps({'cameras': meta}) + '\n').encode())
            while True:
                t0 = time.time()
                for c in cams:
                    x = c.get()
                    if x is None or x[3] == last[c.sn]: continue
                    z, tdev, thost, n, col, md = x; last[c.sn] = n
                    zb = zlib.compress(z.tobytes(), 1); cb = jpeg(col)
                    hd = json.dumps({'serial': c.sn, 'n': n, 't_dev_ms': tdev, 't_host': thost, 't_send': time.time(), 'w': z.shape[1], 'h': z.shape[0],
                                     'scale': c.scale, 'md': md}).encode()
                    conn.sendall(struct.pack('<I', len(hd)) + hd + struct.pack('<I', len(zb)) + zb + struct.pack('<I', len(cb)) + cb)
                time.sleep(max(0., 1./a.send_hz-(time.time()-t0)))
        except (BrokenPipeError, ConnectionResetError, OSError) as e:
            print('client gone:', addr, e, flush=True)
        finally: conn.close()

    srv = socket.socket(); srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1); srv.bind(('0.0.0.0', a.port)); srv.listen(4)
    try:
        while True:
            conn, addr = srv.accept(); conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1); print('client', addr, flush=True)
            threading.Thread(target=serve, args=(conn, addr), daemon=True).start()
    finally:
        for c in cams: c.stop = True; c.pipe.stop()


if __name__ == '__main__':
    main()
