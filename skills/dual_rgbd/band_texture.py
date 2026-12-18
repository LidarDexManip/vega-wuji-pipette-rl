"""Full-circle band texture for roll_colour.py / track_pip2.py --tex from a PARTIAL learned one + the printed design (perception/make_roll_strips.py:
8 stripes of 12.5 mm, G M Y G K Y M K counter-clockwise seen from the plunger end). Learned textures (tex_final.npz of takes whose roll is right) only
cover the faces those takes showed, and the fingers and oblique views smear them. Here: per band the height and the seam position that explain the
learned colours best (the paper is longer than the circumference: the last K overlaps the first G), one colour per ink and camera from the data,
then a clean texture for every model point of the bands; points off the bands keep their learned colour.
   band_texture.py OUT.npz TEX1.npz [TEX2.npz ...] [--bands z0:z1,z0:z1,...  (mm)]"""
import argparse, sys
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull
sys.path.insert(0, str(Path(__file__).resolve().parent)); import pip_model as pm
SEQ = 'GMYGKYMK'
p = argparse.ArgumentParser(); p.add_argument('out'); p.add_argument('tex', nargs='+'); p.add_argument('--bands', default='64:83,30.5:51,-6:13'); p.add_argument('--stripe', type=float, default=12.5); a = p.parse_args()
F = [np.load(f) for f in a.tex]; P = F[0]['pts'].astype(float); wl = float(F[0]['wl']); T = {}
for c in ('rs', 'zed'):
    with np.errstate(all='ignore'):
        import warnings; warnings.simplefilter('ignore'); A = np.stack([f[c] for f in F]); T[c] = np.nanmedian(A, 0); T[c][np.nanmax(np.linalg.norm(A-T[c][None], axis=2), 0) > 15] = np.nan
OUT = {c: T[c].copy() for c in T}; INK = {}


def arc(Q):
    """position along the cross-section's hull (mm, ccw from the hook side) and the hull length."""
    H = Q[ConvexHull(Q).vertices]; D = np.roll(H, -1, 0)-H; L = np.linalg.norm(D, axis=1); C = np.r_[0, np.cumsum(L)]
    u = np.clip(np.einsum('nkd,kd->nk', Q[:, None]-H[None], D)/(L**2), 0, 1); d = np.linalg.norm(Q[:, None]-(H[None]+u[..., None]*D), axis=2); k = d.argmin(1)
    s = C[k]+u[np.arange(len(Q)), k]*L[k]; return s*1e3, C[-1]*1e3, d.min(1)*1e3


def ink(s, per, s0, wg):   # ink along the circumference for a seam at s0: the paper is longer than the circumference, so the first G (width wg) and / or the last K are partly covered
    q = (s-s0) % per; e = np.r_[0, wg, wg+a.stripe*np.arange(1, 7), per]; return np.array(list(SEQ))[np.clip(np.searchsorted(e, q, side='right')-1, 0, 7)]


def protos(c, b):   # rough ink colours from the learned points themselves: the most magenta / green / yellow ones, and the darkest
    V = T[c][b]; V = V[np.isfinite(V[:, 0])]; C = {}
    for q, w in (('M', V[:, 1]-.3*np.abs(V[:, 2])), ('G', -V[:, 1]-.3*np.abs(V[:, 2])), ('Y', V[:, 2]-.6*np.abs(V[:, 1])), ('K', -V[:, 0]-.5*np.hypot(V[:, 1], V[:, 2]))): C[q] = np.median(V[w >= np.quantile(w, .96)], 0)
    return C


B = []; bb = np.concatenate([np.flatnonzero((P[:, 2] > float(z.split(':')[0])*1e-3) & (P[:, 2] < float(z.split(':')[1])*1e-3)) for z in a.bands.split(',')]); PRO = {c: protos(c, bb) for c in T}
print({c: {q: v.round(0).tolist() for q, v in PRO[c].items()} for c in PRO})
for zz in a.bands.split(','):
    z0, z1 = [float(v)*1e-3 for v in zz.split(':')]; b = np.flatnonzero((P[:, 2] > z0) & (P[:, 2] < z1)); s, per, d = arc(P[b, :2]); b, s = b[d < 1.2], s[d < 1.2]; best = None; TR = []
    for s0, wg in [(v, w) for v in np.arange(0, per, .5) for w in np.arange(max(0., per-7*a.stripe), a.stripe+.1, 1.)]:
        k = ink(s, per, s0, wg); e = 0.; n = 0
        for c in T:
            for q in 'GMYK':
                V = T[c][b[k == q]]; V = V[np.isfinite(V[:, 0])]; e += np.minimum(np.linalg.norm(V-PRO[c][q], axis=1), 15.).sum(); n += len(V)
        TR.append((e/n, s0))
        if best is None or e/n < best[0]: best = (e/n, s0, wg)
    B.append((b, s, per, best[1:])); print(f'band {zz} mm: circumference {per:.1f} mm, seam at {best[1]:.1f} mm, first G {best[2]:.1f} mm, last K {per-6*a.stripe-best[2]:.1f} mm wide, colour residual {best[0]:.1f} (next best seam > 8 mm away: {min(v for v, s0 in TR if min(abs(s0-best[1]), per-abs(s0-best[1])) > 8):.1f}, median {np.median([v for v, _ in TR]):.1f})')
for c in T:   # one colour per ink and camera: the median of the points near the rough ink colour (fingers and edges pull towards grey / skin)
    for q in 'GMYK':
        V = np.concatenate([T[c][b[ink(s, per, *s0) == q]] for b, s, per, s0 in B]); V = V[np.isfinite(V[:, 0])]; m = PRO[c][q]
        for _ in range(5): W = V[np.linalg.norm(V-m, axis=1) < 10.]; m = np.median(W, 0) if len(W) > 20 else m
        INK[c, q] = m
    print(c, {q: INK[c, q].round(0).tolist() for q in 'GMYK'})
for b, s, per, s0 in B:
    k = ink(s, per, *s0)
    for c in T:
        for q in 'GMYK': OUT[c][b[k == q]] = INK[c, q]
on = np.concatenate([b for b, *_ in B]); barrel = np.setdiff1d(np.flatnonzero((P[:, 2] > P[on, 2].min()) & (P[:, 2] < P[on, 2].max()+.002)), on)   # between the bands: the grey body, one colour (skin and shadows crept in)
for c in T:
    V = T[c][barrel]; V = V[np.isfinite(V[:, 0]) & (np.hypot(V[:, 1], V[:, 2]) < 9)]; OUT[c][barrel] = np.median(V, 0); print(c, 'body', np.median(V, 0).round(0).tolist())
np.savez_compressed(a.out, pts=F[0]['pts'], wl=wl, **{c: OUT[c].astype(np.float32) for c in T}); print('wrote', a.out, {c: round(float(np.isfinite(OUT[c][:, 0]).mean()), 2) for c in T})
