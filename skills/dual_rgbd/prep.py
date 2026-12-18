"""Prepare the work folder of one dual RealSense + ZED recording (perception/dual_cam_rec.py format):
  rec.txt                    the recording path (dual.py reads it)
  frames/{rs,zed}/NNNNNN.jpg colour frames (ffmpeg)
  extr.npz                   intrinsics + extrinsics from the ChArUco board SEEN IN THE RECORDING (world = board, z up out of the table),
                             + the depth correction per camera fitted on the board plane (true = s*obs + b)
Without the board in view (< --min-board sampled frames in either camera) it falls back to the calibration stored in meta.json (the
recorder's Calibrate button): only right if neither camera moved since and that board lay on the same table.
   .venv-rl-head/bin/python prep.py REC WORK [--every 5] [--no-frames]"""
import argparse, csv, json, subprocess, sys
from pathlib import Path
import numpy as np, cv2
C = Path(__file__).resolve().parent; ROOT = C.parents[1]; sys.path.insert(0, str(ROOT/'perception')); import dual_cam_calib as dc

p = argparse.ArgumentParser(); p.add_argument('rec'); p.add_argument('work'); p.add_argument('--every', type=int, default=5); p.add_argument('--min-board', type=int, default=20)
p.add_argument('--no-frames', action='store_true'); p.add_argument('--fix-min-mm', type=float, default=4., help='apply the fitted depth correction of a camera only if its raw median error on the board exceeds this')
a = p.parse_args(); R = Path(a.rec).resolve(); W = Path(a.work).resolve(); W.mkdir(parents=True, exist_ok=True); (W/'rec.txt').write_text(str(R)+'\n')
m = json.loads((R/'meta.json').read_text()); ci = m['realsense']['color_intrinsics']
Krs = np.array([[ci['fx'], 0, ci['ppx']], [0, ci['fy'], ci['ppy']], [0, 0, 1.]]); Kz = np.array(m['zed']['left_rectified_K'])
if any(abs(c) > 1e-9 for c in ci.get('coeffs', [])): print('WARNING: the RealSense colour stream has distortion coefficients', ci['coeffs'], '- the pipeline assumes a pinhole image')
rs = list(csv.DictReader(open(R/'rs_frames.csv'))); zd = list(csv.DictReader(open(R/'zed_left_frames.csv')))
trs = np.array([float(r['color_time_ms'])/1e3 for r in rs]); tz = np.array([int(r['image_time_ns'])/1e9 for r in zd])
print('frames: RS %d, ZED %d | %.1f s at %.1f fps | RS dt p50 %.1f max %.1f ms, ZED dt p50 %.1f max %.1f ms | start offset ZED-RS %.3f s' % (
    len(rs), len(zd), trs[-1]-trs[0], 1./np.median(np.diff(trs)), np.median(np.diff(trs))*1e3, np.diff(trs).max()*1e3, np.median(np.diff(tz))*1e3, np.diff(tz).max()*1e3, tz[0]-trs[0]))
if np.diff(trs).max() > 2.5*np.median(np.diff(trs)): print('WARNING: dropped RealSense frames (a gap of %.0f ms): the per-frame smoothing assumes even spacing' % (np.diff(trs).max()*1e3))

# ---- colour frames
if not a.no_frames:
    for cam, vid, n in (('rs', 'rs_color.mp4', len(rs)), ('zed', 'zed_left_color.mp4', len(zd))):
        d = W/'frames'/cam; d.mkdir(parents=True, exist_ok=True); have = len(list(d.glob('*.jpg')))
        if have != n: subprocess.run(['ffmpeg', '-loglevel', 'error', '-y', '-i', str(R/vid), '-q:v', '2', '-start_number', '0', str(d/'%06d.jpg')], check=True); have = len(list(d.glob('*.jpg')))
        print(f'frames/{cam}: {have} jpg' + ('' if have == n else f'  WARNING: the csv has {n} rows'))

# ---- board pose per camera -> extrinsics (world = board, z up)
tg = dc.CharucoTarget(); res = {}; stat = {}
for cam, vid, K, n in (('rs', 'rs_color.mp4', Krs, len(rs)), ('zed', 'zed_left_color.mp4', Kz, len(zd))):
    cap = cv2.VideoCapture(str(R/vid)); Ts, ns = [], []
    for i in range(n):
        ok, f = cap.read()
        if not ok: break
        if i % a.every: continue
        d = tg.detect(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY))
        if d is None or len(d[0]) < 12: continue
        T = dc.pnp(d[1], d[2], K, np.zeros(5)); q = (K@(d[1]@T[:3, :3].T+T[:3, 3]).T).T; e = np.linalg.norm(q[:, :2]/q[:, 2:]-d[2], axis=1); Ts.append(T); ns.append((len(d[0]), np.sqrt(np.mean(e**2))))
    res[cam] = np.array(Ts); stat[cam] = len(Ts)
    if len(Ts):
        ns = np.array(ns); Rm = dc.rot_mean(res[cam][:, :3, :3]); tm = np.median(res[cam][:, :3, 3], 0)
        print(f'{cam}: board in {len(Ts)} of {(n+a.every-1)//a.every} sampled frames, corners p50 {np.median(ns[:, 0]):.0f}, rms p50 {np.median(ns[:, 1]):.2f} px | spread rot p90 '
              f'{np.percentile([dc.ang(Rm.T@T[:3, :3]) for T in Ts], 90):.2f} deg, t p90 {np.percentile(np.linalg.norm(res[cam][:, :3, 3]-tm, axis=1), 90)*1e3:.1f} mm')
    else: print(f'{cam}: board not found')
mean_T = lambda Ts: dc.mk(dc.rot_mean(Ts[:, :3, :3]), np.median(Ts[:, :3, 3], 0)); cal = m.get('calibration', {}); src = 'board in the recording'
if min(stat.values()) >= a.min_board: Tr, Tz = mean_T(res['rs']), mean_T(res['zed'])     # camera <- board
elif 'T_world_rs' in cal and 'T_world_zed' in cal:
    Tr, Tz = np.linalg.inv(np.array(cal['T_world_rs'])), np.linalg.inv(np.array(cal['T_world_zed'])); src = 'meta.json calibration (FALLBACK: the board is not in view)'
    print('WARNING: using the stored calibration', cal.get('file', ''), '- check the overlays (bigov.py) before trusting anything downstream')
else: raise SystemExit('no board in the recording and no calibration in meta.json: put the ChArUco board on the table in view of both cameras and record again')
F = np.diag([1., -1., -1., 1.]) if np.linalg.inv(Tz)[2, 3] < 0 else np.eye(4)   # board z may point into the table: flip so that both cameras are above z = 0
Tr_w, Tz_w = Tr@F, Tz@F; Wrs, Wz = np.linalg.inv(Tr_w), np.linalg.inv(Tz_w); X = Tr_w@np.linalg.inv(Tz_w)
print(f'extrinsics from: {src}'); print('cameras: %.0f mm apart, optical axes %.0f deg apart' % (np.linalg.norm(X[:3, 3])*1e3, dc.ang(X[:3, :3])))
for n_, Wc in (('RS', Wrs), ('ZED', Wz)): print(f'  {n_} position in the world (mm)', (Wc[:3, 3]*1e3).round(0), '| axis %.0f deg from straight down' % np.degrees(np.arccos(np.clip(Wc[:3, 2]@[0, 0, -1.], -1, 1))))
if Wrs[2, 3] < .05 or Wz[2, 3] < .05: print('WARNING: a camera is not above the board plane: the world z is not "up out of the table" - the tracker priors will be wrong')
if 'T_rs_zed' in cal:
    Ed = np.linalg.inv(np.array(cal['T_rs_zed']))@X; print('vs the calibration stored at record time: %.2f deg, %.1f mm' % (dc.ang(Ed[:3, :3]), np.linalg.norm(Ed[:3, 3])*1e3))

# ---- depth correction on the board plane (z = 0): true depth of each board pixel from the plane vs the depth map
out = (F@np.c_[tg.outline, np.ones(4)].T).T[:, :2]; lo, hi = out.min(0)+.01, out.max(0)-.01; fix = {}
for cam, K, T_cw, T_wc, rows in (('rs', Krs, Tr_w, Wrs, rs), ('zed', Kz, Tz_w, Wz, zd)):
    n_c = T_cw[:3, 2]; d0 = n_c@T_cw[:3, 3]; ds, ts = [], []     # plane n_c . X = d0 in the camera frame
    for i in range(0, len(rows), 40):
        d = cv2.imread(str(R/rows[i]['depth_png']), cv2.IMREAD_UNCHANGED)
        if d is None: continue
        d = d.astype(np.float32)*1e-3; H, Wd = d.shape; v, u = np.mgrid[0:H:3, 0:Wd:3]; v, u = v.ravel(), u.ravel()
        r = (np.linalg.inv(K)@np.stack([u, v, np.ones_like(u)]).astype(float)).T
        with np.errstate(divide='ignore', invalid='ignore'): zt = d0/(r@n_c)
        Pw = (r*zt[:, None])@T_wc[:3, :3].T+T_wc[:3, 3]; on = (zt > 0) & (Pw[:, 0] > lo[0]) & (Pw[:, 0] < hi[0]) & (Pw[:, 1] > lo[1]) & (Pw[:, 1] < hi[1])
        zo = d[v[on], u[on]]; zt = zt[on]; k = (zo > .1) & (np.abs(zo-zt) < .05); ds.append(zo[k]); ts.append(zt[k])
    zo, zt = (np.concatenate(ds), np.concatenate(ts)) if ds else (np.zeros(0), np.zeros(0))
    if len(zo) < 2000: print(f'depth {cam}: only {len(zo)} board pixels - no correction'); fix[cam] = (1., 0.); continue
    # robust: a line through the per-depth-bin medians (2 cm bins with >= 500 pixels); a plain least-squares fit is pulled by whatever stands on the board
    bins = [(np.median(zo[k]), np.median(zt[k]), k.sum()) for lo_ in np.arange(.1, 2., .02) for k in [(zt >= lo_) & (zt < lo_+.02)] if k.sum() >= 500]
    bo, bt, bn = [np.array(v, float) for v in zip(*bins)] if bins else (np.zeros(0),)*3
    if len(bo) >= 3: s, b = np.polyfit(bo, bt, 1, w=np.sqrt(bn))
    else: s, b = 1., float(np.median(zt-zo))
    raw = np.median(zo-zt)*1e3; use = abs(raw) > a.fix_min_mm; fix[cam] = (float(s), float(b)) if use else (1., 0.)
    print(f'depth {cam}: {len(zo)} board pixels at {zo.min():.2f}-{zo.max():.2f} m | raw median error {raw:+.1f} mm (by depth: ' + ', '.join(f'{t_:.2f} m {1e3*(o_-t_):+.1f}' for o_, t_ in zip(bo[::2], bt[::2]))
          + f') | fit true = {s:.4f}*obs {b*1e3:+.1f} mm, residual p50 {np.median(np.abs(zt-(s*zo+b)))*1e3:.1f} mm | ' + ('APPLIED' if use else f'not applied (|error| < {a.fix_min_mm:.0f} mm)'))
np.savez(W/'extr.npz', T_rs_w=Tr_w, T_zed_w=Tz_w, T_w_rs=Wrs, T_w_zed=Wz, T_rs_zed=X, Krs=Krs, Kz=Kz, depth_fix_rs=np.array(fix['rs']), depth_fix_zed=np.array(fix['zed']), source=src)
print('wrote', W/'extr.npz')
