"""quality numbers of a merged retarget.  ret_stats.py RET.npz PIP.npz"""
import sys, numpy as np
from scipy.spatial.transform import Rotation as R
Z = np.load(sys.argv[1], allow_pickle=True); P = np.load(sys.argv[2])['x']; X, XP, C, d, con = Z['touch'], Z['press'], Z['touch_cost'], Z['diag'], Z['contact']; n = len(X)
import json; MIR = json.loads(str(Z['meta'])).get('mirrored', True) if 'meta' in Z.files else True   # a right-hand take is mirrored onto the robot's left hand (retarget.py); older files have no flag = mirrored
M = np.diag([1., -1. if MIR else 1., 1.]); Rp = R.from_rotvec(P[:, :3]).as_matrix()
Ww = np.array([Rp[i]@(M@X[i, 3:6])+P[i, 3:] for i in range(n)]); RwW = np.array([Rp[i]@M@R.from_rotvec(X[i, :3]).as_matrix()@M for i in range(n)])
dw = np.linalg.norm(np.diff(Ww, axis=0), axis=1)*1e3; drw = np.array([np.degrees(np.linalg.norm(R.from_matrix(RwW[i].T@RwW[i+1]).as_rotvec())) for i in range(n-1)])
print('Wuji wrist in the WORLD, frame-to-frame: pos p50 %.2f p99 %.1f max %.1f mm (at %d) | rot p50 %.2f p99 %.1f max %.1f deg (at %d) | steps > 8 mm: %d' % (np.median(dw), np.percentile(dw, 99), dw.max(), dw.argmax(), np.median(drw), np.percentile(drw, 99), drw.max(), drw.argmax(), (dw > 8).sum()))
dq = np.abs(np.diff(X[:, 6:], axis=0)); dqp = np.abs(np.diff(XP[:, 6:], axis=0)); H = Z['human_j']
# human finger motion per frame: fingertip speed in the palm frame
tips = H[:, [4, 8, 12, 16, 20]]-H[:, :1]; hv = np.linalg.norm(np.diff(tips, axis=0), axis=2).max(1)*1e3; still = hv < 1.0
print('finger joints, frame-to-frame max |dq| (rad): touch p50 %.3f p90 %.3f p99 %.3f | press p50 %.3f p90 %.3f | on the %d frames where the human fingertips move < 1 mm: touch p50 %.3f p90 %.3f, press p50 %.3f p90 %.3f' % (
    np.median(dq.max(1)), np.percentile(dq.max(1), 90), np.percentile(dq.max(1), 99), np.median(dqp.max(1)), np.percentile(dqp.max(1), 90), still.sum(), np.median(dq.max(1)[still]), np.percentile(dq.max(1)[still], 90), np.median(dqp.max(1)[still]), np.percentile(dqp.max(1)[still], 90)))
pt = np.abs(XP[:, 6:]-X[:, 6:]); wd = np.linalg.norm(XP[:, 3:6]-X[:, 3:6], axis=1)*1e3
print('press vs touch: finger |diff| max per frame p50 %.3f p90 %.3f rad | wrist diff p50 %.1f p90 %.1f mm' % (np.median(pt.max(1)), np.percentile(pt.max(1), 90), np.median(wd), np.percentile(wd, 90)))
hi = np.flatnonzero(C > 8); print('cost p50 %.2f p90 %.2f p99 %.2f max %.1f | frames with cost > 8: %d %s' % (np.median(C), np.percentile(C, 90), np.percentile(C, 99), C.max(), len(hi), (int(hi.min()), int(hi.max())) if len(hi) else ''))
gap = d[:, 1:6]; cg = np.where(con, gap, np.nan)
print('deepest penetration p50 %.1f p1 %.1f worst %.1f mm | contact fingers: distal gap p50 %s p95 %s mm | 2D joints RS %.0f ZED %.0f px | Wuji-human tip p50 %.1f p90 %.1f mm' % (
    np.median(d[:, 0]), np.percentile(d[:, 0], 1), d[:, 0].min(), np.nanmedian(cg, 0).round(1).tolist(), np.nanpercentile(cg, 95, 0).round(1).tolist(), np.median(d[:, 6]), np.median(d[:, 7]), np.median(d[:, 10]), np.percentile(d[:, 10], 90)))
print('contact share per finger:', con.mean(0).round(2).tolist())
