"""Live view of the two wrist D405s (streamed from the robot's Jetson by deploy/hw/d405_stream.py). Read-only.

Per camera, one row: the D405's colour image | its depth (5-60 cm, black = no depth) | what the STUDENT would get: the depth resampled
into the trained 96 x 72 virtual camera (deploy/wristcam.py) shown in the network's own 5-40 cm range. Also the frame rate and age.
Keys: q quit, s save a snapshot (PNG + raw depth .npz in ~/Pictures/vega-wrist-cameras), r rotate a camera's view 90 deg (display only).

  .venv-rl-head/bin/python -I deploy/d405_view.py [--host 192.168.50.20] [--port 47620]
  (start the stream on the Jetson first: deploy/hw/run_d405_stream.sh)
"""
import argparse, io, json, socket, struct, sys, threading, time, zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from deploy import wristcam as WC   # noqa: E402


def turbo(x):
    x = np.clip(x, 0, 1); return (255*np.stack([np.clip(1.5-np.abs(4*x-3), 0, 1), np.clip(1.5-np.abs(4*x-2), 0, 1), np.clip(1.5-np.abs(4*x-1), 0, 1)], -1)).astype(np.uint8)


class Stream:
    def __init__(self, host, port):
        self.s = socket.create_connection((host, port), timeout=10); self.s.settimeout(None); self.f = self.s.makefile('rb')
        self.meta = {c['serial']: c for c in json.loads(self.f.readline())['cameras']}
        self.latest = {}; self.rate = {}; self.lock = threading.Lock(); self.ok = True
        threading.Thread(target=self.loop, daemon=True).start()

    def _read(self):
        n = struct.unpack('<I', self.f.read(4))[0]; return self.f.read(n)

    def loop(self):
        from PIL import Image
        try:
            while True:
                hd = json.loads(self._read()); zb = self._read(); cb = self._read()
                z = np.frombuffer(zlib.decompress(zb), np.uint16).reshape(hd['h'], hd['w']).astype(np.float32)*hd['scale']
                col = np.asarray(Image.open(io.BytesIO(cb)).convert('RGB')) if cb else None
                with self.lock:
                    r = self.rate.setdefault(hd['serial'], []); r.append(time.time()); del r[:-30]
                    self.latest[hd['serial']] = (z, col, hd)
        except Exception as e:
            print('stream ended:', e); self.ok = False

    def get(self):
        with self.lock:
            fps = {k: (len(v)-1)/max(1e-6, v[-1]-v[0]) if len(v) > 1 else 0. for k, v in self.rate.items()}
            return dict(self.latest), fps


def main():
    import cv2
    p = argparse.ArgumentParser(); p.add_argument('--host', default='192.168.50.20'); p.add_argument('--port', type=int, default=47620)
    p.add_argument('--save-dir', default=str(Path.home()/'Pictures/vega-wrist-cameras')); p.add_argument('--scale', type=float, default=.75)
    a = p.parse_args(); st = Stream(a.host, a.port); rot = {}
    print('cameras:', {k: (v['size'], round(v['K'][0][0], 1)) for k, v in st.meta.items()})
    win = 'wrist D405s: colour | depth 5-60 cm | student input 96x72 (5-40 cm)   q quit, s save, r rotate view'
    cv2.namedWindow(win, cv2.WINDOW_NORMAL); cv2.resizeWindow(win, int(1920*a.scale), int(960*a.scale))
    while st.ok:
        lat, fps = st.get()
        if not lat: time.sleep(.05); continue
        rows = []
        for i, sn in enumerate(sorted(lat)):
            z, col, hd = lat[sn]; H, W = z.shape; K = np.array(st.meta[sn]['K'])
            dimg = turbo((z-.05)/.55); dimg[z <= 0] = 0
            stu = WC.to_mm(WC.resample(z, K)).astype(np.float32)*1e-3; simg = turbo((stu-.05)/.35); simg[stu <= 0] = 0
            simg = cv2.resize(simg, (W, H), interpolation=cv2.INTER_NEAREST)
            cimg = cv2.resize(col, (W, H)) if col is not None else np.zeros((H, W, 3), np.uint8)
            tiles = [cimg, dimg, simg]
            k = rot.get(sn, 0)
            if k: tiles = [np.ascontiguousarray(np.rot90(t, k)) for t in tiles]
            row = np.concatenate(tiles, 1).copy()
            age = (time.time()-hd['t_host'])*1e3; near = z[z > 0]
            txt = f'{sn}  {fps.get(sn, 0):.0f} Hz  age {age:.0f} ms  valid {np.mean(z > 0):.0%}  nearest {np.percentile(near, 1) if len(near) else 0:.3f} m' + (f'  view rotated {90*k}' if k else '')
            cv2.rectangle(row, (0, 0), (row.shape[1], 22), (0, 0, 0), -1); cv2.putText(row, txt, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 1)
            rows.append(row)
        w = max(r.shape[1] for r in rows); rows = [np.pad(r, ((0, 0), (0, w-r.shape[1]), (0, 0))) for r in rows]
        img = np.concatenate(rows, 0); img = cv2.resize(img, None, fx=a.scale, fy=a.scale)
        cv2.imshow(win, cv2.cvtColor(img, cv2.COLOR_RGB2BGR)); key = cv2.waitKey(30) & 0xFF
        if key == ord('q'): break
        if key == ord('s'):
            d = Path(a.save_dir); d.mkdir(parents=True, exist_ok=True); stamp = time.strftime('%Y%m%d-%H%M%S')
            cv2.imwrite(str(d/f'wrist-{stamp}.png'), cv2.cvtColor(np.concatenate(rows, 0), cv2.COLOR_RGB2BGR))
            np.savez_compressed(d/f'wrist-{stamp}.npz', **{f'depth_{sn}': lat[sn][0] for sn in lat}, meta=np.array(json.dumps(st.meta)))
            print('saved', d/f'wrist-{stamp}.png')
        if key == ord('r'):
            sn = sorted(lat)[0] if len(lat) == 1 else sorted(lat)[1]; rot[sn] = (rot.get(sn, 0)+1) % 4
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
