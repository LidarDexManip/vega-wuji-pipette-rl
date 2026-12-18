"""Corrupted camera frames of a recording -> WORK/bad_frames.json, read by dual.py (a listed ZED frame is never used: zed_for_rs / zed_interp
take the nearest good ones).   bad_frames.py REC WORK
The ZED Mini now and then delivers a frame whose image is shifted sideways with a seam through it and whose depth map is almost empty (12-11
tube take: ZED frames 410, 470, 748; 12-11 band take: 1154 - the frame first taken for "the detection hopped to the other arm"). One such
frame pulls the fused hand and the object pose off for the RealSense frames that use it. Test: the share of pixels with a depth value is
below 60 % of the take's median (a good ZED frame has 0.94-0.97; the bad ones 0.09-0.42). RealSense frames are tested the same way and
only reported: every stage runs on the RealSense time base, so a bad one cannot be skipped."""
import csv, json, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, cv2
R, W = Path(sys.argv[1]), Path(sys.argv[2]); out = {'rule': 'valid-depth share < 0.6 x the median of the take'}


def share(f):
    d = cv2.imread(str(R/f), cv2.IMREAD_UNCHANGED); return float((d[::4, ::4] > 0).mean()) if d is not None else 0.


for cam, name in (('rs', 'rs_frames.csv'), ('zed', 'zed_left_frames.csv')):
    rows = list(csv.DictReader(open(R/name)))
    with ThreadPoolExecutor(16) as ex: v = np.array(list(ex.map(share, [r['depth_png'] for r in rows])))
    med = float(np.median(v)); bad = np.flatnonzero(v < .6*med); out[cam] = [int(b) for b in bad]
    print(f'{cam}: {len(rows)} frames, valid-depth share median {med:.2f} min {v.min():.2f} | corrupted: {len(bad)}' + (' ' + str([(int(b), round(float(v[b]), 2)) for b in bad[:20]]) if len(bad) else ''))
if out['rs']: print('WARNING: corrupted RealSense frames cannot be skipped (they are the time base): look at them, the object pose and the hand are unreliable there')
(W/'bad_frames.json').write_text(json.dumps(out))
