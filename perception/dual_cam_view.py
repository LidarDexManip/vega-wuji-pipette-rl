"""Both cameras in ONE window, with Calibrate and Record buttons.
  top: RealSense D435i colour | depth (aligned to colour)      bottom: ZED Mini rectified left | depth      one shared 0-max m TURBO depth scale
pyrealsense2 lives in .venv-rl-head and pyzed in conda digit_hardware, so the ZED runs in perception/zed_pub.py (started here) and hands its
frames over through /dev/shm (log: perception/zed_pub.log). Either camera may be missing.
Buttons (click) or keys:
  Calibrate  [c]      live target detection in both colour views (AprilTag by default, --target charuco for the printed board). Hold the
                      target still ~0.6 s where BOTH cameras see it: the placement is added automatically when it moved > 4 cm or turned
                      > 12 deg from earlier ones (--no-auto: only with Add). Earlier placements show as numbered dots. 5-10 placements
                      spread over the shared view, at different tilts, are a good set.
                      Every new placement re-solves at once (--no-auto-solve: only with Solve) and rewrites this session's file.
  Add        [space]  add the current placement now (still needed: target still in both views)
  Solve      [v]      bundle adjustment over all placements (perception/dual_cam_calib.py) -> perception/calib/dual_cam_<time>.json and
                      dual_cam_latest.json: T_rs_zed (ZED camera frame -> RealSense colour frame), T_world_rs / T_world_zed (world = the
                      target at the first placement, z up), intrinsics, error bars (RMS px, leave-one-out), depth checks
  Clear      [x]      drop all placements
  Record     [r]      start / stop -> perception/recordings/<time>_dual/: rs_color.mp4 + rs_depth/NNNNNN.png (aligned to colour) + rs_frames.csv,
                      zed_left_color.mp4 + zed_left_depth/NNNNNN.png + zed_left_frames.csv (with IMU), meta.json (intrinsics, serials, latest
                      calibration). Depth PNGs: uint16 mm, 0 = none. Each camera records every frame it delivers with its own time stamps
                      (not hardware-synchronised; match by host_time_s). Stops by itself below 5 GB free disk.
  Name       [n]      text box for the folder name of the next recording (empty = <time>_dual); during a recording: its new name, applied when it
                      stops. An existing folder is never overwritten: the name gets the next free number (pour -> pour_2, pour_2 -> pour_3).
                      Letters, digits, . _ - only (others become _). The files inside keep their names, the processing scripts read them.
  Rename last [m]     text box to rename the recording that was saved last in this session
  s snapshot (perception/recordings/snap_<time>.png), q / Esc / window X: quit
   .venv-rl-head/bin/python perception/dual_cam_view.py [--target apriltag|charuco] [--tag-size 0.0539] [--charuco 7x9 --charuco-square 0.0254]
                                                        [--tile 640] [--max-depth 2] [--zed-depth neural] [--start-calib] [--start-rec]"""
import argparse, datetime, json, re, shutil, subprocess, sys, threading, time
from pathlib import Path
import numpy as np, cv2, pyrealsense2 as rs

HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
from dual_cam_rec import StreamWriter
import dual_cam_calib as dc

ZPY = '/home/jren313/miniconda3/envs/digit_hardware/bin/python'
ZW, ZH, NH = 1280, 720, 32
RW, RH = 848, 480
WIN = 'Dual camera: RealSense D435i (top) | ZED Mini (bottom)'
p = argparse.ArgumentParser()
p.add_argument('--target', default='apriltag', choices=['apriltag', 'charuco']); p.add_argument('--tag-family', default='tagStandard41h12')
p.add_argument('--tag-size', type=float, default=.0539, help='m, edge of the detection square (tagStandard41h12: inner white square); 0.0539 = depth estimate, measure it')
p.add_argument('--tag-id', type=int, default=-1); p.add_argument('--charuco', default='7x9'); p.add_argument('--charuco-square', type=float, default=.0254)
p.add_argument('--charuco-marker', type=float, default=.01905); p.add_argument('--charuco-dict', default='DICT_5X5_100'); p.add_argument('--no-auto', action='store_true')
p.add_argument('--tile', type=int, default=640); p.add_argument('--max-depth', type=float, default=2.); p.add_argument('--zed-depth', default='neural')
p.add_argument('--rec-dir', default=str(HERE/'recordings')); p.add_argument('--calib-dir', default=str(HERE/'calib'))
p.add_argument('--start-calib', action='store_true'); p.add_argument('--start-rec', action='store_true')
p.add_argument('--no-auto-solve', action='store_true', help='do not re-solve after every new placement (then only with Solve)')
p.add_argument('--snap', default=''); p.add_argument('--snap-after', type=float, default=8.); p.add_argument('--seconds', type=float, default=0); a = p.parse_args()
TW, TH, PH = a.tile, a.tile*9//16, 130
SESSION_TS = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
F = cv2.FONT_HERSHEY_SIMPLEX


def put(img, s, xy, sc=.45, col=(255, 255, 255), th=1): cv2.putText(img, s, xy, F, sc, col, th, cv2.LINE_AA)


def colorize(d):
    v = cv2.applyColorMap((np.clip(d/a.max_depth, 0, 1)*255).astype(np.uint8), cv2.COLORMAP_TURBO); v[d <= 0] = 0
    h, w = d.shape; pc = d[h//2-5:h//2+5, w//2-5:w//2+5]; zc = float(np.median(pc[pc > 0])) if (pc > 0).any() else 0.
    return v, zc


def tile(img, label, cross=False):
    t = cv2.resize(img, (TW, TH), interpolation=cv2.INTER_AREA)
    if cross: cv2.drawMarker(t, (TW//2, TH//2), (255, 255, 255), cv2.MARKER_CROSS, 18, 2)
    cv2.rectangle(t, (0, 0), (TW, 24), (0, 0, 0), -1); put(t, label, (8, 17), .5); return t


def message(text):
    t = np.full((TH, TW, 3), 40, np.uint8); put(t, text, (20, TH//2), .6, (220, 220, 220)); return t


class Rate:
    def __init__(s): s.t = []
    def tick(s): now = time.time(); s.t = [x for x in s.t if now-x < 1.]+[now]
    def __call__(s): return len(s.t) if s.t and time.time()-s.t[-1] < 1. else 0


class RSCam(threading.Thread):
    """RealSense colour + depth aligned to colour, in its own thread (so recording gets every frame); latest frame kept for the UI."""
    COLS = ['host_time_s', 'color_frame', 'color_time_ms', 'depth_frame', 'depth_time_ms']

    def __init__(s):
        super().__init__(daemon=True); s.ok = False; s.label = 'RealSense: not found'; s.latest = None; s.seq = 0; s.rec = None; s.lock = threading.Lock(); s.alive = True
        devs = rs.context().query_devices()
        if not len(devs): return
        d = devs[0]; s.sn = d.get_info(rs.camera_info.serial_number); s.fw = d.get_info(rs.camera_info.firmware_version)
        s.label = f"{d.get_info(rs.camera_info.name)} {s.sn} USB{d.get_info(rs.camera_info.usb_type_descriptor)}"
        cfg = rs.config(); cfg.enable_device(s.sn); cfg.enable_stream(rs.stream.color, RW, RH, rs.format.bgr8, 30); cfg.enable_stream(rs.stream.depth, RW, RH, rs.format.z16, 30)
        s.pipe = rs.pipeline(); prof = s.pipe.start(cfg); s.align = rs.align(rs.stream.color); s.scale = prof.get_device().first_depth_sensor().get_depth_scale()
        ci = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        s.K = np.array([[ci.fx, 0, ci.ppx], [0, ci.fy, ci.ppy], [0, 0, 1.]]); s.dist = np.array(ci.coeffs, np.float64) if ci.model == rs.distortion.brown_conrady else np.zeros(5)
        s.intr = dict(width=ci.width, height=ci.height, fx=ci.fx, fy=ci.fy, ppx=ci.ppx, ppy=ci.ppy, model=str(ci.model), coeffs=list(ci.coeffs)); s.ok = True

    def run(s):
        while s.alive and s.ok:
            try: fs = s.pipe.wait_for_frames(2000)
            except RuntimeError: continue
            fs = s.align.process(fs); c, d = fs.get_color_frame(), fs.get_depth_frame()
            if not c or not d: continue
            col = np.asanyarray(c.get_data()).copy(); dep = np.asanyarray(d.get_data()).copy(); now = time.time()
            with s.lock: s.latest = (col, dep, now); s.seq += 1; rec = s.rec
            if rec is not None:
                dmm = dep if abs(s.scale-.001) < 1e-9 else np.clip(np.round(dep*s.scale*1000), 0, 65535).astype(np.uint16)
                rec.put(col, dmm, [f'{now:.6f}', c.get_frame_number(), f'{c.get_timestamp():.3f}', d.get_frame_number(), f'{d.get_timestamp():.3f}'])

    def stop(s):
        s.alive = False
        if s.ok: s.join(3); s.pipe.stop()


def jsonable(o):
    if isinstance(o, dict): return {k: jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray): return o.tolist()
    if isinstance(o, (np.floating, float)): return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.integer): return int(o)
    return o


# ---------------------------------------------------------------- cameras
cam = RSCam(); cam.start(); print(cam.label, flush=True)
shm = f'/dev/shm/dualcam_zed_{__import__("os").getpid()}.bin'
with open(shm, 'wb') as f: f.truncate(NH*8+ZH*ZW*3+ZH*ZW*4)
buf = np.memmap(shm, dtype=np.uint8, mode='r+')
hdr = buf[:NH*8].view(np.float64); zleft = buf[NH*8:NH*8+ZH*ZW*3].reshape(ZH, ZW, 3); zdep = buf[NH*8+ZH*ZW*3:].view(np.float32).reshape(ZH, ZW)
zp = subprocess.Popen([ZPY, str(HERE/'zed_pub.py'), shm, a.zed_depth, str(__import__('os').getpid())], stdin=subprocess.PIPE, text=True,
                      stdout=open(HERE/'zed_pub.log', 'w'), stderr=subprocess.STDOUT)


def zcmd(s):
    try: zp.stdin.write(s+'\n'); zp.stdin.flush()
    except Exception: pass


def K_zed(): return np.array([[hdr[12], 0, hdr[14]], [0, hdr[13], hdr[15]], [0, 0, 1.]])


# ---------------------------------------------------------------- calibration + recording state
calib_dir, rec_dir = Path(a.calib_dir), Path(a.rec_dir)
latest_cal = None
if (calib_dir/'dual_cam_latest.json').exists():
    try: latest_cal = json.loads((calib_dir/'dual_cam_latest.json').read_text()); latest_cal['_file'] = str(calib_dir/'dual_cam_latest.json')
    except Exception: latest_cal = None
target = coll = None; cal_on = False; cal_msg = ''; cal_line2 = (f"loaded calibration {Path(latest_cal['_file']).name}: |t| {np.linalg.norm(np.array(latest_cal['T_rs_zed'])[:3, 3])*1e3:.0f} mm"
                                                               if latest_cal else 'no calibration yet - press Calibrate')
next_name = ''; new_name = ''; last_rec = None; dlg = None      # next_name '' = automatic; new_name = asked for during a recording; dlg = (zenity process, 'name' / 'this' / 'last')
rec = None; rec_t0 = 0.; rec_path = None; rec_finalize = None; free_gb = shutil.disk_usage(rec_dir if rec_dir.exists() else HERE).free/1e9; free_t = 0.


def make_target():
    if a.target == 'apriltag': return dc.AprilTagTarget(a.tag_family, a.tag_size, a.tag_id)
    c, r = map(int, a.charuco.lower().split('x')); return dc.CharucoTarget(c, r, a.charuco_square, a.charuco_marker, a.charuco_dict)


def toggle_calib():
    global target, coll, cal_on, cal_msg
    if target is None:
        try: target = make_target(); coll = dc.Collector(target, auto=not a.no_auto)
        except Exception as e: cal_msg = f'target init failed: {e}'; return
    cal_on = not cal_on; cal_msg = (f'{target.name}: hold it still where both cameras see it' if cal_on else 'calibration paused (placements kept)')


def clean_name(t): return re.sub(r'[^A-Za-z0-9._-]+', '_', t.strip()).strip('._-')


def free_name(n, own=None):
    """n, or n with the next free number when that folder exists already (own = the folder that is being renamed)."""
    while (rec_dir/n).exists() and rec_dir/n != own:
        m = re.fullmatch(r'(.+)_(\d{1,3})', n); n = f'{m[1]}_{int(m[2])+1}' if m else n+'_2'
    return n


def ask_name(what):
    """Open the text box (its own process, so the cameras and a recording go on); poll_name() takes the answer."""
    global dlg, cal_msg
    if dlg is not None: cal_msg = 'a name box is open already'; return
    if what == 'last' and (last_rec is None or rec is not None or rec_finalize): cal_msg = 'nothing to rename yet' if rec is None else 'stop the recording first, or use Name'; return
    if what == 'last': title, text, old = 'Rename last recording', f'New name for {last_rec.name}:', last_rec.name
    elif rec is not None: what = 'this'; title, text, old = 'Name of this recording', f'New name for {rec_path.name} (applied when it stops):', new_name or rec_path.name
    else: title, text, old = 'Name of the next recording', 'Folder name (empty = date_time_dual):', free_name(next_name) if next_name else ''
    try: dlg = (subprocess.Popen(['zenity', '--entry', '--title', title, '--text', text, '--entry-text', old, '--width', '460'], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True), what)
    except OSError as e: cal_msg = f'cannot open the name box (zenity): {e}'


def poll_name():
    global dlg, next_name, new_name, cal_msg
    if dlg is None or dlg[0].poll() is None: return
    (p_, what), dlg = dlg, None; raw = p_.stdout.read().strip(); n = clean_name(raw)
    if p_.returncode != 0: return                                        # cancelled
    if raw and not n: cal_msg = 'name not changed: use letters, digits, . _ -'; return
    if what == 'last':
        if n: rename_rec(last_rec, n)
    elif what == 'this' and rec is None and not rec_finalize:            # the recording was saved while the box was open
        if n: rename_rec(last_rec, n)
    elif rec is not None or rec_finalize: new_name = n; cal_msg = f'this recording will be renamed to {n} when it is saved' if n else 'this recording keeps its name'
    else: next_name = n; cal_msg = f'next recording -> {free_name(n)}' if n else 'next recording: automatic name'


def rename_rec(path, n):
    """Rename a finished recording; returns its (new) path."""
    global last_rec, cal_msg
    n = free_name(n, own=path)
    if hdr[16] != 0: cal_msg = f'{path.name} not renamed: the ZED part is still being written'; return path
    try: q = path.rename(rec_dir/n)
    except OSError as e: cal_msg = f'rename failed: {e}'; return path
    if last_rec == path: last_rec = q
    cal_msg = f'renamed {path.name} -> {q.name}'; print('renamed', path, '->', q, flush=True); return q


def finish_rec():
    """Both writers are closed: final meta.json, then the name asked for during the recording."""
    global rec_finalize, last_rec, new_name, cal_msg
    pth, _, r, dur = rec_finalize; write_meta(pth, dict(duration_s=round(dur, 2), realsense_frames=r, zed_frames=dict(frames=int(hdr[17]), dropped=int(hdr[18])))); last_rec = pth; note = ''
    if new_name:
        pth = rename_rec(pth, new_name); note = '' if pth != rec_finalize[0] or pth.name == new_name else ' - NOT renamed'; new_name = ''
    cal_msg = f"saved {pth.name}{note} ({dur:.0f} s, RS {r['frames'] if r else 0} fr / {r['dropped'] if r else 0} drop, ZED {int(hdr[17])} fr / {int(hdr[18])} drop)"; rec_finalize = None


def write_meta(path, extra=None):
    m = dict(time=datetime.datetime.now().isoformat(timespec='seconds'),
             realsense=dict(serial=cam.sn, firmware=cam.fw, color_intrinsics=cam.intr, depth_scale_m=cam.scale, depth='aligned to colour, same pixel grid; PNG uint16 mm, 0 = none',
                            fps=30, files=['rs_color.mp4', 'rs_depth/NNNNNN.png', 'rs_frames.csv']) if cam.ok else None,
             zed=dict(serial=int(hdr[2]), firmware=int(hdr[11]), left_rectified_K=K_zed(), size=[ZW, ZH], depth_mode=a.zed_depth,
                      depth='rectified left camera, same pixel grid; PNG uint16 mm, 0 = none', fps=30,
                      files=['zed_left_color.mp4', 'zed_left_depth/NNNNNN.png', 'zed_left_frames.csv (IMU acc m/s2, gyro deg/s, image_time_ns)']) if hdr[3] == 1 else None,
             calibration=(dict(file=latest_cal.get('_file'), T_rs_zed=latest_cal['T_rs_zed'], T_world_rs=latest_cal.get('T_world_rs'), T_world_zed=latest_cal.get('T_world_zed'),
                               note='T_rs_zed maps ZED left-camera points (m) to the RealSense colour camera frame') if latest_cal else None),
             sync='not hardware-synchronised: match frames across cameras by host_time_s')
    if extra: m.update(extra)
    (path/'meta.json').write_text(json.dumps(jsonable(m), indent=1))


def toggle_rec():
    global rec, rec_t0, rec_path, rec_finalize, cal_msg
    if rec is None:
        if rec_finalize: cal_msg = 'still saving the last recording'; return
        if free_gb < 10: cal_msg = f'not recording: only {free_gb:.0f} GB free'; return
        rec_path = rec_dir/free_name(next_name or datetime.datetime.now().strftime('%Y%m%d_%H%M%S')+'_dual'); rec_path.mkdir(parents=True)
        if cam.ok:
            w = StreamWriter(rec_path, 'rs', (RW, RH), 30, RSCam.COLS)
            with cam.lock: cam.rec = w
        if hdr[3] == 1: zcmd(f'rec {rec_path}')
        write_meta(rec_path); rec = True; rec_t0 = time.time(); print('recording ->', rec_path, flush=True)
    else:
        r = None
        if cam.ok:
            with cam.lock: w, cam.rec = cam.rec, None
            if w is not None: r = w.close()
        zcmd('stop'); rec = None; rec_finalize = (rec_path, time.time(), r, time.time()-rec_t0); print('recording stopped', rec_path, 'RealSense', r, flush=True)


def save_calib(res, cloud):
    global latest_cal
    calib_dir.mkdir(parents=True, exist_ok=True); ts = SESSION_TS   # one file per viewer session, rewritten at every solve
    out = dict(time=ts, convention='T_a_b maps points in frame b to frame a, metres; rs = RealSense colour camera (OpenCV axes), zed = ZED left rectified camera',
               realsense=dict(serial=cam.sn if cam.ok else None, K=cam.K, dist=cam.dist, size=[RW, RH]), zed=dict(serial=int(hdr[2]), K=K_zed(), dist=np.zeros(5), size=[ZW, ZH]),
               target=target.describe(), cloud_check=dict(zip(['median_abs_dz_mm', 'median_dz_mm', 'within_10mm_pct', 'n_px'], cloud)) if cloud else None,
               **{k: v for k, v in res.items()},
               samples=[{c: dict(ids=s[c]['ids'], img=s[c]['img'], T=s[c]['T'], depth_scale=s[c]['scale']) for c in ('rs', 'zed')} for s in coll.samples])
    f = calib_dir/f'dual_cam_{ts}.json'; txt = json.dumps(jsonable(out), indent=1); f.write_text(txt); (calib_dir/'dual_cam_latest.json').write_text(txt)
    latest_cal = json.loads(txt); latest_cal['_file'] = str(f); return f


def solve():
    global cal_msg, cal_line2
    if coll is None or not coll.samples: cal_msg = 'no placements yet'; return
    try:
        res = dc.solve(coll.samples, {'rs': cam.K, 'zed': K_zed()})
        cloud = dc.cloud_check(res['T_rs_zed'], cam.K, last_depth.get('rs'), K_zed(), last_depth.get('zed'))
        f = save_calib(res, cloud); X = res['T_rs_zed']
        n = res['n_samples']; loo = f"LOO max {res['loo_rot_max_deg']:.2f} deg / {res['loo_trans_max_mm']:.1f} mm" if n >= 3 else 'LOO needs >= 3 placements'
        sc = f"depth scale RS {res['depth_scale_rs']:.3f} ZED {res['depth_scale_zed']:.3f}"
        cal_msg = (f"SOLVED {n} placements: |t| {np.linalg.norm(X[:3, 3])*1e3:.1f} mm, rot {dc.ang(X[:3, :3]):.2f} deg | rms RS {res['rms_rs_px']:.2f} ZED {res['rms_zed_px']:.2f} px | {loo}")
        cal_line2 = (f"{sc} (1.000 = target size right)" + (f" | cloud |dz| {cloud[0]:.1f} mm ({cloud[2]:.0f}% < 10 mm)" if cloud else '') + f" -> {f.relative_to(HERE.parent)}")
        print(cal_msg, '\n', cal_line2, flush=True)
    except Exception as e:
        cal_msg = f'solve failed: {e!r}'; print(cal_msg, flush=True)


# ---------------------------------------------------------------- UI
BTN = [('c', 'Calibrate', 112), (' ', 'Add', 100), ('v', 'Solve', 80), ('x', 'Clear', 80), ('r', 'Record', 104)]
click = []
def on_mouse(ev, x, y, flags, param):
    if ev == cv2.EVENT_LBUTTONDOWN: click.append((x, y))


def panel(lines_top):
    b = np.zeros((PH, 2*TW, 3), np.uint8); x0, w = 10, 300
    b[6:20, x0:x0+w] = cv2.applyColorMap(np.tile(np.linspace(0, 255, w).astype(np.uint8), (14, 1)), cv2.COLORMAP_TURBO)
    for m in np.arange(0, a.max_depth+1e-6, .5):
        x = x0+int(m/a.max_depth*(w-1)); cv2.line(b, (x, 20), (x, 24), (255, 255, 255), 1); put(b, f'{m:g}', (x-6, 37), .4)
    put(b, 'm  (black = no depth)', (x0+w+8, 18), .4, (200, 200, 200))
    for i, (s, col) in enumerate(lines_top): put(b, s, (x0+w+170, 16+i*18), .42, col)
    rects = {}; x = 10
    for k, lab, wd in BTN:
        active = (k == 'c' and cal_on) or (k == 'r' and rec is not None); dis = k in ' vx' and not cal_on
        fill = (40, 140, 40) if (active and k == 'c') else (30, 30, 200) if (active and k == 'r') else (60, 60, 60)
        cv2.rectangle(b, (x, 52), (x+wd, 88), fill, -1); cv2.rectangle(b, (x, 52), (x+wd, 88), (160, 160, 160), 1)
        txt = ('Stop rec' if (k == 'r' and rec is not None) else lab)+f" [{'space' if k == ' ' else k}]"
        put(b, txt, (x+6, 75), .42, (110, 110, 110) if dis else (255, 255, 255)); rects[k] = (x, x+wd, 52, 88); x += wd+8
    xn = 10; now = rec is not None
    for k, lab, wd, val, dis in (('n', 'Name [n]', 90, (f'{rec_path.name} -> {new_name}' if new_name else rec_path.name) if now else free_name(next_name) if next_name else '<date_time>_dual (automatic)', False),
                                 ('m', 'Rename last [m]', 136, last_rec.name if last_rec else '-', now or last_rec is None)):
        wv = 430; cv2.rectangle(b, (xn, 96), (xn+wd, 122), (60, 60, 60), -1); cv2.rectangle(b, (xn, 96), (xn+wd+wv, 122), (160, 160, 160) if not dis else (80, 80, 80), 1)
        put(b, lab, (xn+6, 114), .42, (110, 110, 110) if dis else (255, 255, 255)); put(b, val if len(val) <= 56 else '...'+val[-53:], (xn+wd+8, 114), .42, (110, 110, 110) if dis else (120, 255, 255))
        rects[k] = (xn, xn+wd+wv, 96, 122); xn += wd+wv+12
    st1 = cal_msg if (cal_on or cal_msg) else ''
    if cal_on and coll is not None:
        q = coll.quick(); n = len(coll.samples)
        st0 = (f"{'AUTO' if coll.auto else 'MANUAL'} | RS {'tag' if coll.last['rs'] else '--'} {coll.progress('rs')*100:3.0f}%  ZED {'tag' if coll.last['zed'] else '--'} "
               f"{coll.progress('zed')*100:3.0f}% | placements {n}" + (f" | est |t| {np.linalg.norm(q[0][:3, 3])*1e3:.0f} mm, spread {q[1]:.2f} deg / {q[2]*1e3:.1f} mm" if q else ''))
        put(b, st0, (x+10, 66), .42, (120, 255, 120)); put(b, st1[:110], (x+10, 86), .42, (230, 230, 230))
    else:
        put(b, st1[:110], (x+10, 66), .42, (230, 230, 230)); put(b, cal_line2[:110], (x+10, 86), .42, (180, 180, 180))
    return b, rects


def draw_cal(t, camk, img_shape, K, dist):
    """Overlay on a colour tile: detected points, target outline + axes, still-progress bar, earlier placements."""
    sx, sy = TW/img_shape[1], TH/img_shape[0]; S = np.array([sx, sy])
    for i, smp in enumerate(coll.samples):
        c = smp[camk]['T']@np.r_[target.center, 1]; q = K@c[:3]
        if q[2] > 0:
            u = (q[:2]/q[2])*S; cv2.circle(t, tuple(np.round(u).astype(int)), 9, (0, 200, 0), -1); put(t, str(i+1), tuple(np.round(u+[-4, 4]).astype(int)), .4, (0, 0, 0))
    L = coll.last[camk]
    if L is not None:
        ids, obj, img, T = L
        for u in img*S: cv2.circle(t, tuple(np.round(u).astype(int)), 2, (0, 255, 0), -1)
        rv = cv2.Rodrigues(T[:3, :3])[0]
        o = cv2.projectPoints(target.outline, rv, T[:3, 3], K, dist)[0].reshape(-1, 2)*S; cv2.polylines(t, [np.round(o).astype(np.int32)], True, (0, 255, 255), 2)
        ax = target.center+np.array([[0, 0, 0], [target.axis_len, 0, 0], [0, target.axis_len, 0], [0, 0, -target.axis_len]])
        pr = cv2.projectPoints(ax, rv, T[:3, 3], K, dist)[0].reshape(-1, 2)*S
        for i, col in zip((1, 2, 3), ((0, 0, 255), (0, 200, 0), (255, 0, 0))):
            cv2.arrowedLine(t, tuple(np.round(pr[0]).astype(int)), tuple(np.round(pr[i]).astype(int)), col, 2, tipLength=.2)
    pg = coll.progress(camk); cv2.rectangle(t, (0, TH-8), (int(TW*pg), TH), (0, 255, 0) if pg >= 1 else (0, 200, 255), -1)


cv2.namedWindow(WIN, cv2.WINDOW_NORMAL); cv2.resizeWindow(WIN, 2*TW, 2*TH+PH); cv2.setMouseCallback(WIN, on_mouse)
rs_t = [message('RealSense: starting...' if cam.ok else 'RealSense: not found (check USB 3)'), message('')]
z_t = [message('ZED Mini: opening...'), message('')]
rs_rate, z_rate = Rate(), Rate(); rs_seq = 0; zseq = 0; z_imu = ''; zdead = False; zstale = 0.; out = None; t0 = time.time(); snapped = False
last_depth = {}; last_t = {'rs': 0., 'zed': 0.}
if a.start_calib: toggle_calib()
try:
    while True:
        new = False
        if cam.ok and cam.seq != rs_seq:
            with cam.lock: col, dep, tt = cam.latest; rs_seq = cam.seq
            dm = dep.astype(np.float32)*cam.scale; last_depth['rs'] = dm; dv, zc = colorize(dm); ct = tile(col, f'{cam.label}  colour')
            if cal_on:
                coll.update('rs', tt, target.detect(cv2.cvtColor(col, cv2.COLOR_BGR2GRAY)), cam.K, cam.dist); draw_cal(ct, 'rs', col.shape, cam.K, cam.dist)
            rs_t = [ct, tile(dv, f'RealSense depth  centre {zc:.3f} m', True)]; rs_rate.tick(); new = True
        s1 = hdr[0]
        if s1 != zseq and hdr[1] == 0:
            l, dz = zleft.copy(), zdep.copy()
            if hdr[0] == s1 and hdr[1] == 0:
                zseq = s1; dz = np.nan_to_num(dz, nan=0., posinf=0., neginf=0.); last_depth['zed'] = dz; dv, zc = colorize(dz); ct = tile(l, f'ZED Mini {int(hdr[2])}  left (rectified)')
                if cal_on:
                    coll.update('zed', hdr[10], target.detect(cv2.cvtColor(l, cv2.COLOR_BGR2GRAY)), K_zed(), np.zeros(5)); draw_cal(ct, 'zed', l.shape, K_zed(), np.zeros(5))
                z_t = [ct, tile(dv, f'ZED Mini depth ({a.zed_depth})  centre {zc:.3f} m', True)]
                z_imu = f'acc {hdr[4]:+.1f} {hdr[5]:+.1f} {hdr[6]:+.1f}  gyro {hdr[7]:+.1f} {hdr[8]:+.1f} {hdr[9]:+.1f} deg/s'; z_rate.tick(); new = True
        if zseq and zp.poll() is None and time.time()-hdr[10] > 1.5:      # frames stopped although the ZED process lives: say so (it reopens the camera itself)
            if time.time()-zstale > 1.:
                zstale = time.time(); new = True
                z_t = [message(f'ZED Mini: NO NEW FRAMES for {time.time()-hdr[10]:.0f} s - reconnecting (check the USB cable / hub)'), z_t[1]]
        if not zdead and zp.poll() is not None:
            zdead = new = True; z_t = [message('ZED Mini: not available (check USB 3 / plug orientation, perception/zed_pub.log)'), z_t[1] if zseq else message('')]
        if cal_on and coll.auto and coll.ready() and cam.ok and hdr[3] == 1:
            if coll.try_add({'rs': cam.K, 'zed': K_zed()}, {'rs': cam.dist, 'zed': np.zeros(5)}, last_depth) and not a.no_auto_solve: solve()
        if time.time()-free_t > 2:
            free_t = time.time(); free_gb = shutil.disk_usage(rec_dir if rec_dir.exists() else HERE).free/1e9
            if rec is not None and free_gb < 5: cal_msg = f'recording stopped: disk almost full ({free_gb:.1f} GB)'; toggle_rec()
        if rec_finalize and (hdr[16] == 0 or time.time()-rec_finalize[1] > 15):
            finish_rec()
        if a.start_rec and rec is None and not rec_finalize and time.time()-t0 > 3 and hdr[3] == 1 and rec_path is None: toggle_rec()
        poll_name()
        if new:
            el = time.time()-rec_t0
            rl = (f"REC {int(el//60):02d}:{int(el % 60):02d} -> {rec_path.name} | RS {cam.rec.n if cam.ok and cam.rec else 0} fr ({cam.rec.dropped if cam.ok and cam.rec else 0} drop) | "
                  f"ZED {int(hdr[17])} fr ({int(hdr[18])} drop) | {free_gb:.0f} GB free", (80, 80, 255)) if rec is not None else (f'not recording | disk {free_gb:.0f} GB free', (170, 170, 170))
            pn, rects = panel([(f"RealSense {rs_rate()} fps   ZED Mini {z_rate()} fps" + (f"   ZED IMU {z_imu}" if z_imu else ''), (255, 255, 255)), rl])
            out = np.concatenate([np.concatenate(rs_t, 1), np.concatenate(z_t, 1), pn], 0)
            if rec is not None: cv2.circle(out, (2*TW-22, 40), 9, (0, 0, 255), -1)
            cv2.imshow(WIN, out)
            if a.snap and not snapped and time.time()-t0 > a.snap_after: cv2.imwrite(a.snap, out); snapped = True; print('snapshot', a.snap, flush=True)
        k = cv2.waitKey(5) & 0xff; acts = []
        if k != 255: acts.append(chr(k))
        while click:
            x, y = click.pop(0)
            if out is not None:
                for kk, (x0, x1, y0, y1) in rects.items():
                    if x0 <= x <= x1 and y0 <= y-2*TH <= y1: acts.append(kk)
        for c in acts:
            if c in ('q', '\x1b'): raise KeyboardInterrupt
            if c == 'c': toggle_calib()
            elif c == ' ' and cal_on:
                if coll.try_add({'rs': cam.K, 'zed': K_zed()}, {'rs': cam.dist, 'zed': np.zeros(5)}, last_depth, manual=True):
                    if not a.no_auto_solve: solve()
                elif not coll.ready(): cal_msg = 'hold the target still in BOTH views first (progress bars full)'
            elif c == 'v' and cal_on: solve()
            elif c == 'x' and cal_on: coll.samples.clear(); cal_msg = 'placements cleared'
            elif c == 'r': toggle_rec()
            elif c == 'n': ask_name('name')
            elif c == 'm': ask_name('last')
            elif c == 's' and out is not None:
                rec_dir.mkdir(parents=True, exist_ok=True); fn = rec_dir/f"snap_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.png"; cv2.imwrite(str(fn), out); cal_msg = f'saved {fn.name}'
        if a.seconds and time.time()-t0 > a.seconds: break
        if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1 and time.time()-t0 > 2: break
except KeyboardInterrupt:
    pass
finally:
    if rec is not None: toggle_rec()
    if rec_finalize:
        t1 = time.time()
        while hdr[16] != 0 and time.time()-t1 < 15 and zp.poll() is None: time.sleep(.1)
        finish_rec()
    if dlg is not None and dlg[0].poll() is None: dlg[0].terminate()
    try: zp.stdin.close()
    except Exception: pass
    zp.terminate()
    try: zp.wait(10)
    except subprocess.TimeoutExpired: zp.kill()
    cam.stop(); cv2.destroyAllWindows(); del buf
    try: Path(shm).unlink()
    except OSError: pass
