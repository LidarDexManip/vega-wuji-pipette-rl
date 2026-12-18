"""A recording made with a camera mounted upside down -> an upright copy that every stage of run.sh can use (WiLoR and the colour rules expect
upright images, and some crops assume "up is up"). Finds the upside-down cameras from the ChArUco board (the image's down direction points up in
the world), turns their colour video, depth PNGs and intrinsics by 180 degrees and links everything else to the original, which is not changed.
A 180-degree turn moves pixels, it does not resample them: depth is bit-exact, the colour video is encoded once more (crf 12).
The calibration stored at record time refers to the unturned image and is left out of the copy's meta.json: prep.py then needs the board.
   .venv-rl-head/bin/python upright_rec.py REC OUT_DIR [--cams rs,zed] [--procs 8]        (--cams: skip the test and turn these; '' = none)
Prints "upright already" and makes no copy when nothing has to be turned."""
import argparse, json, subprocess, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, cv2
C = Path(__file__).resolve().parent; sys.path.insert(0, str(C.parents[1]/'perception')); import dual_cam_calib as dc

FILES = {'rs': ('rs_color.mp4', 'rs_depth', 'rs_frames.csv'), 'zed': ('zed_left_color.mp4', 'zed_left_depth', 'zed_left_frames.csv')}


def turn(job):
    s, d = job; im = cv2.imread(s, cv2.IMREAD_UNCHANGED); return im is not None and cv2.imwrite(d, im[::-1, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 1])


def K_of(m, cam):
    if cam == 'zed': return np.array(m['zed']['left_rectified_K'], float)
    c = m['realsense']['color_intrinsics']; return np.array([[c['fx'], 0, c['ppx']], [0, c['fy'], c['ppy']], [0, 0, 1.]])


def down_z(R, m, cam):
    """z component (board frame, z out of the table) of the image's down direction, median over 8 frames; < 0 = upright, > 0 = upside down."""
    tg = dc.CharucoTarget(); cap = cv2.VideoCapture(str(R/FILES[cam][0])); n = int(cap.get(7)); out = []
    for f in np.linspace(0, n-2, 8).astype(int):
        cap.set(1, int(f)); ok, im = cap.read(); d = tg.detect(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)) if ok else None
        if d is None or len(d[0]) < 10: continue
        W = np.linalg.inv(dc.pnp(d[1], d[2], K_of(m, cam), np.zeros(5))); out.append(np.sign(W[2, 3])*W[2, 1])
    return float(np.median(out)) if out else None


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('rec'); p.add_argument('out'); p.add_argument('--cams', default=None); p.add_argument('--procs', type=int, default=8); a = p.parse_args()
    R, O = Path(a.rec).resolve(), Path(a.out).resolve(); m = json.loads((R/'meta.json').read_text())
    if a.cams is None:
        z = {c: down_z(R, m, c) for c in ('rs', 'zed')}; print('image down direction, world z:', {c: None if v is None else round(v, 2) for c, v in z.items()})
        if None in z.values(): raise SystemExit('board not found in a view: name the cameras with --cams')
        cams = [c for c, v in z.items() if v > 0]
    else: cams = [c for c in a.cams.split(',') if c]
    if not cams: print('upright already:', R.name); sys.exit(0)
    if (O/'meta.json').exists(): raise SystemExit(f'{O} exists already')
    O.mkdir(parents=True, exist_ok=True)
    for c in ('rs', 'zed'):
        vid, dep, csvf = FILES[c]; (O/csvf).symlink_to(R/csvf)
        if c not in cams: (O/vid).symlink_to(R/vid); (O/dep).symlink_to(R/dep); continue
        subprocess.run(['ffmpeg', '-loglevel', 'error', '-y', '-i', str(R/vid), '-vf', 'hflip,vflip', '-vsync', '0', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '12', '-pix_fmt', 'yuv420p', str(O/vid)], check=True)
        n0, n1 = [int(cv2.VideoCapture(str(x/vid)).get(7)) for x in (R, O)]; assert n0 == n1, (n0, n1)
        (O/dep).mkdir(); fs = sorted((R/dep).glob('*.png'))
        with ProcessPoolExecutor(a.procs) as ex: ok = sum(ex.map(turn, [(str(f), str(O/dep/f.name)) for f in fs], chunksize=16))
        assert ok == len(fs), (ok, len(fs))
        if c == 'rs':
            q = m['realsense']['color_intrinsics']; assert not any(abs(v) > 1e-9 for v in q.get('coeffs', [])), 'distortion coefficients: not handled'
            q['ppx'] = q['width']-1-q['ppx']; q['ppy'] = q['height']-1-q['ppy']
        else:
            k = m['zed']['left_rectified_K']; w, h = m['zed']['size']; k[0][2] = w-1-k[0][2]; k[1][2] = h-1-k[1][2]
        print(f'{c}: turned {n1} colour frames, {ok} depth images')
    m['turned_180'] = dict(cameras=cams, source=str(R)); m['calibration'] = {}
    (O/'meta.json').write_text(json.dumps(m, indent=1)); print('wrote', O)
