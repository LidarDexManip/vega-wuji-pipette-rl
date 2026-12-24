"""(12-18) TouchScale episode (head Orbbec RGB-D on the person's head + two palm-side wrist RGB cameras + 15-pad tactile gloves; see the
episode's README.txt) -> a work folder for the single-view retarget in skills/touchscale/.
One window of head frames is extracted: colour JPEGs (frames/head/NNNNNN.jpg, the head video's frame index), the wrist camera of the
recorded hand nearest in time (frames/wrist/NNNNNN.jpg), the registered depth (depth.npz, uint16 mm, same size as the colour image), the
camera intrinsics (cam.json) and the tactile glove of the recorded hand resampled to the head frame times (tactile.npz: per pad the summed
normal force + the taxel maps, linear in time).
   .venv-rl-head/bin/python -I skills/touchscale/ts_prep.py EPISODE_DIR WORK --frames 90:215 [--hand left]"""
import argparse, csv, json, subprocess
from pathlib import Path
import numpy as np, cv2

p = argparse.ArgumentParser(); p.add_argument('rec'); p.add_argument('work'); p.add_argument('--frames', required=True); p.add_argument('--hand', default='left', choices=['left', 'right']); a = p.parse_args()
R = Path(a.rec).resolve(); W = Path(a.work).resolve(); W.mkdir(parents=True, exist_ok=True); f0, f1 = [int(v) for v in a.frames.split(':')]
th = np.array([float(r['timestamp_s']) for r in csv.DictReader(open(R/'rgb_head.csv'))]); td = np.array([float(r['timestamp_s']) for r in csv.DictReader(open(R/'depth_head.csv'))])
tw = np.array([float(r['timestamp_s']) for r in csv.DictReader(open(R/f'wrist_{a.hand}.csv'))])
assert np.allclose(th, td), 'head colour and depth time stamps differ'
fr = np.arange(f0, min(f1, len(th)))
for sub in ('head', 'wrist'): (W/'frames'/sub).mkdir(parents=True, exist_ok=True)
# colour: decode the window (the mp4 is small; read sequentially)
cap = cv2.VideoCapture(str(R/'rgb_head.mp4')); k = 0
while True:
    ok, im = cap.read()
    if not ok or k >= fr[-1]+1: break
    if k >= f0: cv2.imwrite(str(W/'frames/head'/f'{k:06d}.jpg'), im, [cv2.IMWRITE_JPEG_QUALITY, 95])
    k += 1
wsel = {int(i): int(np.argmin(np.abs(tw-th[i]))) for i in fr}; need = sorted(set(wsel.values())); got = {}
cap = cv2.VideoCapture(str(R/f'wrist_{a.hand}.mp4')); k = 0
while True:
    ok, im = cap.read()
    if not ok or k > need[-1]: break
    if k in need: got[k] = im
    k += 1
for i in fr: cv2.imwrite(str(W/'frames/wrist'/f'{i:06d}.jpg'), got[wsel[int(i)]], [cv2.IMWRITE_JPEG_QUALITY, 95])
# depth: FFV1 16-bit, decode the window as raw gray16le
Wd, Hd = 1280, 720
raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', str(R/'depth_head.mkv'), '-vf', f'select=between(n\\,{f0}\\,{fr[-1]})', '-vsync', '0', '-f', 'rawvideo', '-pix_fmt', 'gray16le', '-'], capture_output=True, check=True).stdout
dep = np.frombuffer(raw, np.uint16).reshape(-1, Hd, Wd); assert len(dep) == len(fr), (len(dep), len(fr))
np.savez_compressed(W/'depth.npz', depth=dep, frames=fr)
hp = json.loads((R/'head_param.json').read_text())['rgb_camera']['intrinsic']
K = [[hp['fx'], 0, hp['ppx']], [0, hp['fy'], hp['ppy']], [0, 0, 1]]
(W/'cam.json').write_text(json.dumps(dict(K=K, size=[Wd, Hd], note='head Orbbec Gemini 345Lg, depth registered to colour, no distortion (head_param.json)'), indent=1))
# tactile of the recorded hand -> head frame times
z = np.load(R/f'{a.hand}_hand_data.npz'); tt = z['timestamps']; pads = sorted(int(k.split('_')[1]) for k in z.files if k.startswith('tactile_'))
out = dict(frames=fr, t=th[fr]-th[0], pads=np.array(pads))
for k in pads:
    A = z[f'tactile_{k}'].reshape(len(tt), -1); Ai = np.stack([np.interp(th[fr], tt, A[:, j]) for j in range(A.shape[1])], 1)
    out[f'map_{k}'] = Ai.reshape(len(fr), *z[f'tactile_{k}'].shape[1:]).astype(np.float32); out[f'force_{k}'] = Ai.sum(1)
np.savez_compressed(W/'tactile.npz', **out)
(W/'rec.txt').write_text(str(R)); (W/'take.json').write_text(json.dumps(dict(task='tasks/task_p01L4vtecG_left_take4_onilab', hand=a.hand, source='TouchScale', frames=[f0, int(fr[-1])+1]), indent=1))
print('frames', fr[0], '..', fr[-1], f'({len(fr)}) | t = {th[fr[0]]-th[0]:.2f} .. {th[fr[-1]]-th[0]:.2f} s | wrist frames', min(need), '..', max(need), '| depth valid share %.2f' % (dep > 0).mean(), '| pads', pads)
