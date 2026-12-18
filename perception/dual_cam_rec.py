"""Background stream writer shared by dual_cam_view.py (RealSense, .venv-rl-head) and zed_pub.py (ZED, conda digit_hardware): numpy + cv2 +
ffmpeg only, so it imports in both envs.
  <dir>/<name>_color.mp4      every received colour frame (libx264 crf 18, yuv420p); frame i of the video = row i of the csv
  <dir>/<name>_depth/NNNNNN.png  16-bit PNG, lossless, mm (0 = no depth), same pixel grid as the colour frame
  <dir>/<name>_frames.csv     one row per frame (columns given by the caller)
Frames go through a bounded queue; if the disk cannot keep up the frame is dropped and counted (never blocks the camera loop)."""
import csv, queue, subprocess, threading
from pathlib import Path
import numpy as np, cv2


class StreamWriter:
    def __init__(s, out_dir, name, size, fps, columns, maxq=90):
        s.dir = Path(out_dir); s.name = name; (s.dir/f'{name}_depth').mkdir(parents=True, exist_ok=True); w, h = size
        s.ff = subprocess.Popen(['ffmpeg', '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{w}x{h}', '-r', str(fps), '-i', '-',
                                 '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '18', '-pix_fmt', 'yuv420p', str(s.dir/f'{name}_color.mp4')], stdin=subprocess.PIPE)
        s.csvf = open(s.dir/f'{name}_frames.csv', 'w', newline=''); s.csv = csv.writer(s.csvf); s.csv.writerow(['video_frame', 'depth_png']+list(columns))
        s.q = queue.Queue(maxq); s.n = s.dropped = 0; s.err = None; s.th = threading.Thread(target=s._run, daemon=True); s.th.start()

    def put(s, color, depth_mm, row):
        """color HxWx3 uint8 BGR; depth_mm HxW uint16 (mm, 0 = none) or None; row = values for the caller's columns."""
        try: s.q.put_nowait((color, depth_mm, row))
        except queue.Full: s.dropped += 1

    def _run(s):
        while True:
            it = s.q.get()
            if it is None: break
            c, d, row = it
            try:
                s.ff.stdin.write(np.ascontiguousarray(c).tobytes()); png = ''
                if d is not None: png = f'{s.name}_depth/{s.n:06d}.png'; cv2.imwrite(str(s.dir/png), d, [cv2.IMWRITE_PNG_COMPRESSION, 1])
                s.csv.writerow([s.n, png]+list(row)); s.n += 1
            except Exception as e:   # disk full / ffmpeg died: stop writing, keep the camera running
                s.err = repr(e); break

    def close(s):
        s.q.put(None); s.th.join(30)
        try: s.ff.stdin.close()
        except Exception: pass
        s.ff.wait(60); s.csvf.close()
        return dict(frames=s.n, dropped=s.dropped, error=s.err)


def depth_to_mm(d_m):
    """float metres (NaN / inf / <= 0 = none) -> uint16 mm (0 = none)."""
    d = np.nan_to_num(d_m, nan=0., posinf=0., neginf=0.)*1000.
    return np.clip(np.round(d), 0, 65535).astype(np.uint16)
