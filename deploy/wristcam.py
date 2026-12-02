"""Real-robot runtime (layer: WRIST DEPTH CAMERAS). The student's two wrist depth images from real cameras.

Training (rl/vega_extras.py DEPTH_DEFAULT + student config extras.student.depth): one camera per wrist on the 'yaw-23' bracket
mount = [[-0.005, 0.065, 0.06], [-0.075, 0.035, -0.09]] (camera position, look-at point; right wrist frame, the left camera mirrored in y),
image up = the palm side (MuJoCo camera +y), 96 x 72 px, f = 156 px at 256 px width -> 58.5 px (the D405's 640 x 480 fx ~390 scaled),
principal point at the image centre, PLANAR z-depth (mujoco_warp render: distance projected on the optical axis), row 0 = image top.
Noise model D405-like (stereo, 18 mm baseline); depth outside 0.044-2.0 m = invalid (0). Stored int16 mm, (2, 72, 96): [right, left].
The network mirrors the left image itself; feed each camera's image as that camera sees it.

A real camera image is resampled into that virtual camera (same optical centre and axes assumed; the mount was randomised by +-5 mm /
+-3 deg in training): each output pixel = the median of the valid source pixels in its footprint (invalid if fewer than half are valid).

  cams = D405Pair(serial_right, serial_left); cams.start(); img, t = cams.latest()     (pyrealsense2 needed: uv pip install pyrealsense2)
  img = to_student(depth_m_right, K_right, depth_m_left, K_left)
"""
from __future__ import annotations

import threading, time

import numpy as np

W, H, F256 = 96, 72, 156.
ZMIN, ZMAX = .044, 2.0


def student_K(w=W, h=H, f256=F256):
    f = f256*w/256.
    return np.array([[f, 0, w/2-.5], [0, f, h/2-.5], [0, 0, 1.]])


def resample(depth_m, K_src, w=W, h=H, K_dst=None, min_valid=.5):
    """depth (Hs, Ws) metres (0 = invalid), source intrinsics -> (h, w) metres in the student's virtual camera"""
    K_dst = student_K(w, h) if K_dst is None else K_dst
    z = np.asarray(depth_m, np.float32); Hs, Ws = z.shape
    sx, sy = K_src[0, 0]/K_dst[0, 0], K_src[1, 1]/K_dst[1, 1]
    us = K_src[0, 2]+(np.arange(w)-K_dst[0, 2])*sx; vs = K_src[1, 2]+(np.arange(h)-K_dst[1, 2])*sy
    hx, hy = max(.5, sx/2), max(.5, sy/2); out = np.zeros((h, w), np.float32)
    for i, v in enumerate(vs):
        r0, r1 = int(np.floor(v-hy+.5)), int(np.floor(v+hy+.5))
        if r1 <= 0 or r0 >= Hs: continue
        band = z[max(0, r0):min(Hs, r1)]
        for j, u in enumerate(us):
            c0, c1 = int(np.floor(u-hx+.5)), int(np.floor(u+hx+.5))
            if c1 <= 0 or c0 >= Ws: continue
            blk = band[:, max(0, c0):min(Ws, c1)].ravel(); ok = blk[blk > 0]
            if ok.size >= min_valid*blk.size and ok.size: out[i, j] = np.median(ok)
    return out


def to_mm(z):
    z = np.where((z < ZMIN) | (z > ZMAX), 0., z); return np.round(z*1000.).clip(0, 32767).astype(np.int16)


def to_student(depth_right, K_right, depth_left, K_left):
    """(2, 72, 96) int16 mm, [right, left], from the two cameras' z-depth images (metres)"""
    return np.stack([to_mm(resample(depth_right, K_right)), to_mm(resample(depth_left, K_left))])


class NoWristCams:
    """No wrist cameras: refuses to produce images (the runner stops unless --allow-no-wristcam, which feeds zeros = far outside training)."""
    present = False

    def start(self): pass
    def latest(self): return None, None
    def stop(self): pass


class ZeroWristCams(NoWristCams):
    """Explicit zeros ('no depth anywhere'): the student saw this only for the first 2 steps of an episode. Bench / dry runs only."""
    def latest(self): return np.zeros((2, H, W), np.int16), time.monotonic()


class D405Pair:
    """Two RealSense D405 by serial, 640 x 480 z16 at 30 Hz, resampled to the student's images in a background thread."""
    present = True

    def __init__(self, serial_right, serial_left, width=640, height=480, fps=30):
        import pyrealsense2 as rs
        self.rs = rs; self.serials = (serial_right, serial_left); self.size = (width, height, fps)
        self._img = None; self._t = None; self._lock = threading.Lock(); self._stop = False; self.pipes = []; self.K = []; self.scale = []

    def start(self):
        rs = self.rs; w, h, fps = self.size
        for sn in self.serials:
            pipe = rs.pipeline(); cfg = rs.config(); cfg.enable_device(sn); cfg.enable_stream(rs.stream.depth, w, h, rs.format.z16, fps)
            prof = pipe.start(cfg); intr = prof.get_stream(rs.stream.depth).as_video_stream_profile().get_intrinsics()
            self.K.append(np.array([[intr.fx, 0, intr.ppx], [0, intr.fy, intr.ppy], [0, 0, 1.]]))
            self.scale.append(prof.get_device().first_depth_sensor().get_depth_scale()); self.pipes.append(pipe)
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while not self._stop:
            try:
                zs = []
                for pipe, sc in zip(self.pipes, self.scale):
                    f = pipe.wait_for_frames(200).get_depth_frame(); zs.append(np.asanyarray(f.get_data()).astype(np.float32)*sc)
                img = to_student(zs[0], self.K[0], zs[1], self.K[1])
                with self._lock: self._img, self._t = img, time.monotonic()
            except Exception:
                time.sleep(.01)

    def latest(self):
        with self._lock: return (None, None) if self._img is None else (self._img.copy(), self._t)

    def stop(self):
        self._stop = True
        for p in self.pipes:
            try: p.stop()
            except Exception: pass


class Resampler:
    """resample() vectorised: the same footprint median (invalid if fewer than min_valid of the footprint is valid), the footprint table built
    once per source camera (intrinsics + size). rot180: the source image is rotated by 180 deg first (a camera mounted upside down)."""
    def __init__(self, K_src, size_src, w=W, h=H, min_valid=.5, rot180=False):
        Ws, Hs = size_src; K = np.array(K_src, float)
        if rot180: K[0, 2], K[1, 2] = Ws-1-K[0, 2], Hs-1-K[1, 2]
        self.rot180, self.Hs, self.Ws, self.min_valid, self.shape = rot180, Hs, Ws, min_valid, (h, w)
        Kd = student_K(w, h); sx, sy = K[0, 0]/Kd[0, 0], K[1, 1]/Kd[1, 1]
        us = K[0, 2]+(np.arange(w)-Kd[0, 2])*sx; vs = K[1, 2]+(np.arange(h)-Kd[1, 2])*sy; hx, hy = max(.5, sx/2), max(.5, sy/2)
        cells = []
        for v in vs:
            r0, r1 = int(np.floor(v-hy+.5)), int(np.floor(v+hy+.5)); rr = np.arange(max(0, r0), min(Hs, r1)) if (r1 > 0 and r0 < Hs) else np.zeros(0, int)
            for u in us:
                c0, c1 = int(np.floor(u-hx+.5)), int(np.floor(u+hx+.5)); cc = np.arange(max(0, c0), min(Ws, c1)) if (c1 > 0 and c0 < Ws) else np.zeros(0, int)
                cells.append((rr[:, None]*Ws+cc[None]).ravel() if len(rr) and len(cc) else np.zeros(0, int))
        L = max(1, max(len(c) for c in cells)); self.idx = np.full((len(cells), L), Hs*Ws, np.int64); self.n = np.zeros(len(cells))
        for i, c in enumerate(cells): self.idx[i, :len(c)] = c; self.n[i] = len(c)
        self.coverage = (self.n > 0).reshape(h, w)

    def __call__(self, z):
        z = np.asarray(z, np.float32)
        if self.rot180: z = z[::-1, ::-1]
        v = np.append(z.ravel(), np.float32(np.nan))[self.idx]; ok = v > 0; nok = ok.sum(1)
        good = (nok > 0) & (nok >= self.min_valid*self.n); out = np.zeros(len(v), np.float32)
        if good.any():
            vv = np.where(ok[good], v[good], np.nan); out[good] = np.nanmedian(vv, 1)
        return out.reshape(self.shape)


class JetsonWristCams:
    """The two wrist D405s through the Jetson's stream (deploy/hw/d405_stream.py, TCP; depth only, e.g. --res 480x270 --fps 60 --no-color),
    turned into the student's images on demand (latest(): the newest frame of each camera, decoded and resampled then):
      resample to 96 x 72 at f 58.5 px, principal point centred; the RIGHT camera rotated 180 deg (mounted upside down); the left not mirrored
      (the network mirrors it); depth < 4.4 cm or > zmax = 0; blank_rows top and bottom rows = 0 (the 480 x 270 mode's vertical view is 58 deg
      vs the student's 63); int16 mm, (2, 72, 96) [right, left]."""
    present = True

    def __init__(self, serial_right, serial_left, host='192.168.50.20', port=47620, zmax=.40, blank_rows=4, rot_right=True):
        # (12-01) a serial 'none' / '-' = that camera is not connected: its image is zeros (direct students take one camera)
        none_ = lambda s: None if (s is None or str(s).lower() in ('none', '-', '')) else str(s)
        self.serials = (none_(serial_right), none_(serial_left)); self.active = [sn for sn in self.serials if sn]
        assert self.active, 'no wrist camera serial given'
        self.host, self.port = host, port; self.zmax, self.blank_rows, self.rot_right = zmax, blank_rows, rot_right
        self._raw = {}; self._lock = threading.Lock(); self._stop = False; self.err = None; self.count = {sn: 0 for sn in self.active}
        self._cache = {}; self._full = {}; self.meta = None; self.res = {}

    def start(self, timeout=5.):
        import json, socket
        self.sock = socket.create_connection((self.host, self.port), timeout=10); self.sock.settimeout(None); self.f = self.sock.makefile('rb')
        self.meta = {c['serial']: c for c in json.loads(self.f.readline())['cameras']}
        for sn in self.active:
            if sn not in self.meta: raise RuntimeError(f'camera {sn} not in the stream ({list(self.meta)})')
            c = self.meta[sn]; self.res[sn] = Resampler(c['K'], c['size'], rot180=(self.rot_right and sn == self.serials[0]))
        threading.Thread(target=self._loop, daemon=True).start()
        t0 = time.monotonic()
        while time.monotonic()-t0 < timeout:
            if all(self.count[sn] for sn in self.active): return
            time.sleep(.05)
        raise RuntimeError(f'no frames from the wrist cameras {self.active} within {timeout} s: {self.count} {self.err or ""}')

    def _read(self):
        import struct
        n = struct.unpack('<I', self.f.read(4))[0]; return self.f.read(n)

    def _loop(self):
        import json
        try:
            while not self._stop:
                hd = self._read(); zb = self._read(); self._read(); t = time.monotonic(); h = json.loads(hd)
                with self._lock:
                    if h['serial'] in self.count: self._raw[h['serial']] = (t, h, zb); self.count[h['serial']] += 1
        except Exception as e:
            if not self._stop: self.err = repr(e)

    def _image(self, sn):
        import zlib
        with self._lock: t, h, zb = self._raw[sn]
        c = self._cache.get(sn)
        if c is not None and c[0] == h['n']: return c[1], t
        z = np.frombuffer(zlib.decompress(zb), np.uint16).reshape(h['h'], h['w']).astype(np.float32)*float(h['scale'])
        s = self.res[sn](z); s = np.where((s < ZMIN) | (s > self.zmax), 0., s); mm = np.round(s*1000.).clip(0, 32767).astype(np.int16)
        if self.blank_rows: mm[:self.blank_rows] = 0; mm[-self.blank_rows:] = 0
        self._cache[sn] = (h['n'], mm); self._full[sn] = {'n': h['n'], 't': t, 'z': z, 'K': np.asarray(self.meta[sn]['K'], float), 'hdr': h}; return mm, t

    def full(self, sn):
        """(12-02, wrist CV) the full-resolution frame behind the last latest() image of camera sn: {n, t (monotonic receive), z (H, W) metres, K}"""
        return self._full.get(sn)

    def latest(self):
        """((2, 72, 96) int16 mm [right, left], monotonic receive time of the OLDER of the two frames) or (None, None) before both arrived"""
        if self.err: raise RuntimeError(f'wrist camera stream: {self.err}')
        if not all(sn in self._raw for sn in self.active): return None, None
        out = [self._image(sn) if sn else (np.zeros((H, W), np.int16), None) for sn in self.serials]
        self.last_times = tuple(t for _, t in out if t is not None); return np.stack([im for im, _ in out]), min(self.last_times)

    def stop(self):
        self._stop = True
        try: self.sock.close()
        except Exception: pass


def mount_axes():
    """The trained camera frames in each wrist frame (for building / checking the brackets): position, optical axis, image right, image up."""
    out = {}
    for side, s in (('right', 1.), ('left', -1.)):
        p = np.array([-.005, .065, .06])*[1, s, 1]; fw = np.array([-.075, .035, -.09])*[1, s, 1]-p; fw /= np.linalg.norm(fw)
        zc = -fw; xc = np.cross([0, s, 0], zc); xc /= np.linalg.norm(xc); yc = np.cross(zc, xc)
        out[side] = dict(position_m=p.round(4).tolist(), optical_axis=fw.round(4).tolist(), image_right=xc.round(4).tolist(), image_up=yc.round(4).tolist())
    return out


if __name__ == '__main__':
    import json
    print(json.dumps(mount_axes(), indent=1))
    K = np.array([[390., 0, 319.5], [0, 390., 239.5], [0, 0, 1]]); z = np.full((480, 640), .25, np.float32); z[:, :320] = .15; z[::7, ::5] = 0
    img = to_student(z, K, z, K); print('test image', img.shape, img.dtype, 'left half mm', int(img[0, 36, 10]), 'right half mm', int(img[0, 36, 80]))
