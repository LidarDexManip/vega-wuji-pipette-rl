"""after roll_bands.sh (run in WORK): how the colour-band roll (pip_world.npz) differs from the standard depth-only roll
(pip_world_std.npz), whether the rounds converged, how sharp each kind of evidence is per frame, and check/roll_cmp.jpg = raw | texture
painted at the standard pose | at the band pose, for the middle frame of the longest disputed stretches. The numbers cannot say which of
the two is right (the texture is learned from the poses it then scores) - the picture can: the painted hook must sit where the real one is.
   roll_bands_report.py [ROUNDS=3]"""
import sys, subprocess, warnings, numpy as np
from pathlib import Path
warnings.simplefilter('ignore'); N = int(sys.argv[1]) if len(sys.argv) > 1 else 3; C = Path(__file__).resolve().parent
L = lambda f: np.load(f)['roll_offset']; df = lambda a, b: np.abs((a-b+180) % 360-180)
def runs(d, th=30, gap=3):
    r = np.where(d > th)[0]; return [(int(q[0]), int(q[-1])) for q in np.split(r, np.where(np.diff(r) > gap)[0]+1)] if len(r) else []
fin, std = L('pip_world.npz'), L('pip_world_std.npz'); d = df(std, fin); n = len(d); R = runs(d)
print('standard vs band roll: |diff| p50 %.0f p90 %.0f max %.0f deg | > 15 deg: %d (%.1f %%), > 30: %d (%.1f %%), > 90: %d (%.1f %%) of %d frames' % (
    np.median(d), np.percentile(d, 90), d.max(), (d > 15).sum(), (d > 15).mean()*100, (d > 30).sum(), (d > 30).mean()*100, (d > 90).sum(), (d > 90).mean()*100, n))
print('stretches where they differ by > 30 deg (LOOK at these):', R if R else 'none')
w, ws = np.load('pip_world.npz')['world_roll'], np.load('pip_world_std.npz')['world_roll']; print('net world roll: bands %.0f, standard %.0f deg | total travel %.0f, %.0f' % (w[-1]-w[0], ws[-1]-ws[0], np.abs(np.diff(w)).sum(), np.abs(np.diff(ws)).sum()))
for k in range(2, N+1):
    c = df(L(f'pip_col{k}.npz'), L(f'pip_col{k-1}.npz')); print(f'round {k} vs {k-1}: > 15 deg on {(c > 15).sum()} frames, max {c.max():.0f} deg' + ('  <- not converged, run more rounds' if k == N and (c > 15).sum() > 5 else ''))
off = np.load(f'col_ev{N}.npz')['offsets']; Ec = np.load(f'col_ev{N}.npz')['E']; Ed = np.load('roll_ev.npz')['E']
for nm, E in (('colour, both cameras', Ec), ('colour, RealSense', Ec[:, :, :1]), ('colour, ZED', Ec[:, :, 1:]), ('depth', Ed)):
    b = off[np.argmin(np.nansum(E-np.nanmin(E, 1, keepdims=True), 2), 1)]; c = df(b, fin); r = np.nanmax(E, 1)-np.nanmin(E, 1)
    print('%-21s per-frame best vs final: p50 %.0f p90 %.0f deg, within 15 deg %.0f %%, off by > 90 deg %.0f %% | contrast p50 %s' % (nm, np.median(c), np.percentile(c, 90), (c <= 15).mean()*100, (c > 90).mean()*100, np.nanmedian(r, 0).round(1).tolist()))
fr = [(a+b)//2 for a, b in sorted([q for q in R if q[1]-q[0] >= 2], key=lambda q: q[0]-q[1])[:4]]
if fr:
    Path('check').mkdir(exist_ok=True); subprocess.run([sys.executable, str(C/'tex_view.py'), 'tex_final.npz', 'check/roll_cmp.jpg', ','.join(map(str, sorted(fr))), 'standard=pip_world_std.npz:x_raw', 'with_bands=pip_world.npz:x_raw', '--h', '330'], check=True)
