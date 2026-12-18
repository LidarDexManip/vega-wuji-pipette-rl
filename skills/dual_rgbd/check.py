"""Numbers + pictures to judge one run of run.sh, and the frames to look at by eye.   check.py WORK [--n-even 8] [--no-images]
Prints a report (run.sh keeps it in check/report.txt); writes check/pip_NNNN.jpg (pipette model outline on both views, bigov.py) and
check/align.jpg (Wuji hand + pipette rendered over both views, render_dual2.py) for evenly spaced frames + the flagged ones.
Flags (each is a reason to open the overlay, not a verdict):
  hand     2D reprojection > 20 px (RS) / 25 px (ZED), or the hand missing in a view
  pipette  tracker score > 3x its median | axis direction or position jumps between frames (a clean track has none: the verified 12-11 track
           has 0, a track with wrong-tilt stretches had 9 in 150 frames) | the body top or bottom outside an image (the hook / button region
           is then unseen by that camera: less evidence for the roll and the tilt) | roll at the edge of its +-60 deg window
  retarget cost > 8 | penetration deeper than 4 mm | wrist step > 8 mm"""
import argparse, os, subprocess, sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as Rot
p = argparse.ArgumentParser(); p.add_argument('work'); p.add_argument('--n-even', type=int, default=8); p.add_argument('--no-images', action='store_true'); a = p.parse_args()
W = Path(a.work).resolve(); os.environ['DUAL_WORK'] = str(W); os.chdir(W); C = Path(__file__).resolve().parent; sys.path.insert(0, str(C)); import dual as D, pip_model as pm
n = D.N['rs']; flags = {}


def runs(mask):
    e = np.flatnonzero(np.diff(np.r_[0, np.asarray(mask).astype(int), 0])); return [(int(s), int(t)-1) for s, t in zip(e[::2], e[1::2])]


def flag(name, mask):
    r = runs(mask); flags[name] = r; print('  FLAG %-34s %4d frames%s' % (name+':', int(np.sum(mask)), (' in %d runs: ' % len(r)+' '.join(f'{s}-{t}' if t > s else str(s) for s, t in r[:14])+(' ...' if len(r) > 14 else '')) if r else ''))


print(f'== {W.name}: {n} frames, {n/D.FPS:.1f} s at {D.FPS:.1f} fps | depth correction rs {D.DEPTH_FIX["rs"]}, zed {D.DEPTH_FIX["zed"]}')
if (W/'prep.log').exists(): print(''.join('  '+l for l in open(W/'prep.log') if l.startswith(('rs:', 'zed:', 'cameras', 'vs the', 'WARNING', 'extrinsics'))), end='')
print('== hand')
for c in ('rs', 'zed'):
    if (W/f'wilor_{c}.npz').exists(): ok = np.load(W/f'wilor_{c}.npz')['ok']; print(f'  WiLoR {c}: hand found in {int(ok.sum())} / {len(ok)} frames'); c == 'rs' and flag('no hand in the RS view', ~ok)
if (W/'hand_world.npz').exists():
    I = np.load(W/'hand_world.npz')['info']; print('  fused hand: 2D error p50 RS %.1f ZED %.1f px (p90 %.1f / %.1f) | depth residual p50 RS %.1f ZED %.1f mm' % (*np.nanmedian(I[:, :2], 0), *np.nanpercentile(I[:, :2], 90, 0), *np.nanmedian(I[:, 2:4], 0)))
    flag('hand 2D error high', (I[:, 0] > 20) | (I[:, 1] > 25))
print('== object: %s | recorded hand: %s%s' % (pm.NAME, D.HAND, ' (mirrored onto the robot left hand)' if D.MIRROR else ' (no mirroring)'))
if (W/'pip_track.npz').exists():
    T = np.load(W/'pip_track.npz'); S = T['cost']; print('  tracker score p50 %.0f p90 %.0f max %.0f | chunk candidates disagree > 20 deg on %d frames' % (np.median(S), np.percentile(S, 90), S.max(), (T['spread'] > 20).sum())); flag('tracker score > 3x median', S > 3*np.median(S))
if (W/'pip_flip.npz').exists() and 'flipped' in np.load(W/'pip_flip.npz').files: flag('180 deg flip fixed by appearance', np.load(W/'pip_flip.npz')['flipped'])
if (W/'pip_world.npz').exists():
    P = np.load(W/'pip_world.npz'); X = P['x_raw']; R = Rot.from_rotvec(X[:, :3]); z = R.apply([0, 0, 1.]); dz = np.degrees(np.arccos(np.clip((z[:-1]*z[1:]).sum(1), -1, 1))); dt = np.linalg.norm(np.diff(X[:, 3:], axis=0), axis=1)*1e3
    dr = np.degrees((R[:-1].inv()*R[1:]).magnitude()); off = np.abs(P['roll_offset']) if 'roll_offset' in P.files else np.zeros(n); wr = P['world_roll'] if 'world_roll' in P.files else np.zeros(n)   # a round object without bands has no roll stage
    print('  final track, frame to frame: axis direction p50 %.2f p99 %.1f max %.1f deg | position p50 %.1f p99 %.1f max %.1f mm | rotation p99 %.1f max %.1f deg (fast roll flicks are real)' % (np.median(dz), np.percentile(dz, 99), dz.max(), np.median(dt), np.percentile(dt, 99), dt.max(), np.percentile(dr, 99), dr.max()))
    print('  axis tilt from vertical p50 %.0f max %.0f deg | roll in the world: net %.0f deg, travel %.0f deg | roll correction vs the tracker |.| p50 %.0f p90 %.0f deg' % (np.median(np.degrees(np.arccos(np.clip(z[:, 2], -1, 1)))), np.degrees(np.arccos(np.clip(z[:, 2], -1, 1))).max(), wr[-1]-wr[0], np.abs(np.diff(wr)).sum(), np.median(off), np.percentile(off, 90)))
    flag('axis / position jump', np.r_[(dz > 8) | (dt > 8), False])
    if not pm.SYM: flag('roll > 53 deg from the tracker (band roll: expected where the tracker was flipped; see roll_bands.txt)' if (W/'roll_bands.txt').exists() else 'roll at the window edge', off > 53.)
    ends = np.array([[pm.C_X, 0, pm.Z_BT], [pm.C_X, 0, pm.Z_NB]]) if pm.HAS_NOZZLE else np.array([pm.TOP, pm.BOT]); out = np.zeros((n, 2), bool)   # pipette: body top (the hook / button region is above it) and body bottom; else the object's two ends
    for k, c in enumerate(('rs', 'zed')):
        for e in ends:
            uv, zc = D.project(c, R.apply(e)+X[:, 3:]); Wd, Hd = D.SIZE[c]; out[:, k] |= (uv[:, 0] < 4) | (uv[:, 0] > Wd-5) | (uv[:, 1] < 4) | (uv[:, 1] > Hd-5) | (zc < .05)
    flag('pipette top / bottom outside RS', out[:, 0]); flag('pipette top / bottom outside ZED', out[:, 1])
print('== retarget')
if (W/'ret_dual.npz').exists():
    print(''.join('  '+l for l in subprocess.run([sys.executable, str(C/'ret_stats.py'), 'ret_dual.npz', 'pip_world.npz'], capture_output=True, text=True).stdout.splitlines(True)), end='')
    Z = np.load(W/'ret_dual.npz', allow_pickle=True); Xr = Z['touch']; Px = np.load(W/'pip_world.npz')['x']; M = D.M3; Rp = Rot.from_rotvec(Px[:, :3]).as_matrix()
    Ww = np.array([Rp[i]@(M@Xr[i, 3:6])+Px[i, 3:] for i in range(n)]); dw = np.linalg.norm(np.diff(Ww, axis=0), axis=1)*1e3
    flag('retarget cost > 8', Z['touch_cost'] > 8.); flag('penetration deeper than 4 mm', Z['diag'][:, 0] < -4.); flag('wrist step > 8 mm', np.r_[dw > 8, False])
    con = Z['contact']; print('  all five fingers in contact on %d frames, fewer than three on %d' % (con.all(1).sum(), (con.sum(1) < 3).sum()))
# ---- pictures: evenly spaced + the middle of every flagged run (most frames first), at most 24
look = [int(v) for v in np.linspace(0, n-1, a.n_even+2)[1:-1]]; fl = sorted({(t-s, (s+t)//2) for r in flags.values() for s, t in r}, reverse=True)[:24-len(look)]; look = sorted(set(look) | {f for _, f in fl})
print('== look at these frames:', look)
if not a.no_images and (W/'pip_world.npz').exists():
    (W/'check').mkdir(exist_ok=True)
    for f in look: subprocess.run([sys.executable, str(C/'bigov.py'), 'pip_world.npz:x', f'check/pip_{f:04d}.jpg', str(f)], capture_output=True)
    print('  wrote check/pip_NNNN.jpg (pipette outline, RS | ZED)')
    if (W/'ret_dual.npz').exists():
        r = subprocess.run([sys.executable, str(C/'render_dual2.py'), 'ret_dual.npz', 'pip_world.npz', 'check/align.jpg', ','.join(str(f) for f in look), '--raw'], capture_output=True, text=True)
        print('  wrote check/align.jpg (raw | Wuji hand + pipette overlay, per view)' if r.returncode == 0 else '  render_dual2.py failed: '+r.stderr[-400:])
