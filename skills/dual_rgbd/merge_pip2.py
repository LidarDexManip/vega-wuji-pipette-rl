"""Merge track_pip2.py chunks: per frame every candidate (fwd + bwd of each chunk covering it), Viterbi over frames with
unary = gate-free score and transition = (rot change / 3 deg)^2 + (pos change / 4 mm)^2 (the tracker's own temporal prior).
Reports overlap agreement, frame-to-frame jumps, tilt; writes pip_world.npz (+ motion_signals.npz, motion.png via merge_pip.py's plot).
   python merge_pip2.py CHUNK_GLOB OUT.npz"""
import glob, sys
import numpy as np, cv2
from scipy.spatial.transform import Rotation as Rot
import pip_model as pm

fs = sorted(glob.glob(sys.argv[1]), key=lambda f: int(f.split('_')[-1][:-4])); out = sys.argv[2]
n = max(int(np.load(f)['frames'].max()) for f in fs)+1; cand = [[] for _ in range(n)]
for f in fs:
    z = np.load(f)
    for k, i in enumerate(z['frames']):
        cand[i] += [(z['x_fwd'][k], z['s_fwd'][k], f'{f}:f'), (z['x_bwd'][k], z['s_bwd'][k], f'{f}:b')]
assert all(len(c) for c in cand), 'frames without candidates: %s' % [i for i in range(n) if not cand[i]][:10]


def trans(xa, xb):
    Ra, Rb = Rot.from_rotvec(xa[:, :3]), Rot.from_rotvec(xb[:, :3]); A = np.zeros((len(xa), len(xb)))
    for p in range(len(xa)): A[p] = (np.degrees((Ra[p].inv()*Rb).magnitude())/3.)**2+(np.linalg.norm(xb[:, 3:]-xa[p, 3:], axis=1)/.004)**2
    return A


Xc = [np.array([c[0] for c in cc]) for cc in cand]; Sc = [np.array([c[1] for c in cc]) for cc in cand]
acc = Sc[0].copy(); back = []
for i in range(1, n):
    A = acc[:, None]+trans(Xc[i-1], Xc[i]); b = A.argmin(0); back.append(b); acc = A[b, np.arange(len(b))]+Sc[i]
path = [int(acc.argmin())]
for b in back[::-1]: path.append(int(b[path[-1]]))
path = path[::-1]; X = np.array([Xc[i][path[i]] for i in range(n)]); S = np.array([Sc[i][path[i]] for i in range(n)])
# diagnostics: spread of candidates per frame (max rot diff to the chosen one), frames where the chosen one is not the lowest score
spread = np.array([np.degrees((Rot.from_rotvec(X[i, :3]).inv()*Rot.from_rotvec(Xc[i][:, :3])).magnitude()).max() for i in range(n)])
notbest = [i for i in range(n) if Sc[i][path[i]] > Sc[i].min()+1e-9]
print('candidates per frame: %d..%d | chosen != lowest score on %d frames | candidate spread > 20 deg on %d frames: %s' % (
    min(map(len, Xc)), max(map(len, Xc)), len(notbest), (spread > 20).sum(), np.flatnonzero(spread > 20).tolist()[:30]))
R = Rot.from_rotvec(X[:, :3]); dr = np.degrees((R[:-1].inv()*R[1:]).magnitude()); dt = np.linalg.norm(np.diff(X[:, 3:], axis=0), axis=1)*1e3
print('frame-to-frame: rot p50 %.2f p99 %.1f max %.1f deg (at %d) | pos p50 %.1f p99 %.1f max %.1f mm (at %d)' % (np.median(dr), np.percentile(dr, 99), dr.max(), dr.argmax(), np.median(dt), np.percentile(dt, 99), dt.max(), dt.argmax()))
print('rotation jumps > 6 deg at frames', np.flatnonzero(dr > 6).tolist()[:40])
tilt = np.degrees(np.arccos(np.clip(R.apply([0, 0, 1.])[:, 2], -1, 1))); print('axis tilt p50 %.1f p90 %.1f max %.1f deg | score p50 %.0f p90 %.0f max %.0f (at %d)' % (
    np.median(tilt), np.percentile(tilt, 90), tilt.max(), np.median(S), np.percentile(S, 90), S.max(), S.argmax()))
# mild smoothing (sigma 1 frame): quaternions with sign continuity, translation
from scipy.ndimage import gaussian_filter1d
q = R.as_quat()
for k in range(1, n):
    if np.dot(q[k], q[k-1]) < 0: q[k] *= -1
qs = gaussian_filter1d(q, 1., axis=0, mode='nearest'); qs /= np.linalg.norm(qs, axis=1, keepdims=True); Xs = np.c_[Rot.from_quat(qs).as_rotvec(), gaussian_filter1d(X[:, 3:], 1., axis=0, mode='nearest')]
np.savez_compressed(out, x=Xs, x_raw=X, cost=S, frames=np.arange(n), spread=spread, note='x = rotvec + t: pipette (task right_object frame) -> world (board, z up); Viterbi-merged track_pip2 chunks, smoothed sigma 1 frame (x_raw unsmoothed)')
print('wrote', out)
# ---- motion signals (palm in the pipette frame etc.) + plot
H = np.load('hand_world.npz'); J = H['joints']; palm = J[:, [0, 5, 9, 13, 17]].mean(1); Rm = Rot.from_rotvec(Xs[:, :3]).as_matrix()
L = np.einsum('nj,nji->ni', palm-Xs[:, 3:], Rm); Jm = np.einsum('nkj,nji->nki', J-Xs[:, None, 3:], Rm); hd = Jm[:, 9]-Jm[:, 0]
yaw_w = np.degrees(np.unwrap(Rot.from_rotvec(Xs[:, :3]).as_euler('ZYX')[:, 0])); tilt = np.degrees(np.arccos(np.clip(Rm[:, 2, 2], -1, 1)))
tips = Jm[:, [4, 8, 12, 16, 20]]; spread_t = np.linalg.norm(tips-tips.mean(1, keepdims=True), axis=2).mean(1)*1e3
sig = dict(palm_z_mm=L[:, 2]*1e3, palm_az_deg=np.degrees(np.unwrap(np.arctan2(L[:, 1], L[:, 0]-pm.C_X))), hand_dir_az_deg=np.degrees(np.unwrap(np.arctan2(hd[:, 1], hd[:, 0]))),
           pipette_yaw_world_deg=yaw_w, tilt_deg=tilt, tip_spread_mm=spread_t, score=S, cand_spread_deg=spread)
np.savez(out.replace('.npz', '_signals.npz'), **sig)
Wd, Hh = 1400, 130; img = np.full((Hh*len(sig), Wd, 3), 255, np.uint8)
for k, (nm, v) in enumerate(sig.items()):
    v = np.asarray(v, float); lo, hi = np.percentile(v, .5), np.percentile(v, 99.5); y0 = k*Hh
    pts = np.c_[np.arange(n)/n*(Wd-60)+50, y0+Hh-15-(np.clip(v, lo, hi)-lo)/(hi-lo+1e-9)*(Hh-35)].astype(np.int32)
    cv2.polylines(img, [pts], False, (180, 60, 0), 1, cv2.LINE_AA); cv2.putText(img, f'{nm}  [{lo:.0f} .. {hi:.0f}]', (55, y0+16), 0, .45, (0, 0, 0), 1)
    for t in range(0, n, 150): cv2.line(img, (int(t/n*(Wd-60)+50), y0+20), (int(t/n*(Wd-60)+50), y0+Hh-10), (220, 220, 220), 1); cv2.putText(img, str(t), (int(t/n*(Wd-60)+52), y0+Hh-2), 0, .3, (120, 120, 120), 1)
cv2.imwrite(out.replace('.npz', '_motion.png'), img); print('wrote', out.replace('.npz', '_motion.png'))
