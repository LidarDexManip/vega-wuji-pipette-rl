"""Roll evidence from the pipette's APPEARANCE - made for colour bands on the body (perception/make_roll_strips.py: stripes along the
pipette, every neighbour pair of colours unique), usable with any texture that changes around the axis.
The roll stage's depth evidence (roll_hmm.py) comes from the hook / ejector / button only, is ~180 deg periodic and is blind where the top
leaves an image or the hand covers it. The bands are on the body, visible between the fingers, and their colour order is unique, so the
colour evidence has one minimum per turn.
  1. texture: per camera, per model surface point, the median Lab colour (L weighted --wl) over the frames of --tex (poses whose roll is
     roughly right - the standard roll stage's output), exactly as flipfix.py builds it
  2. evidence: per frame and roll offset (--step deg, about the body axis, the pose of BASE otherwise unchanged) and per camera, the mean
     truncated colour distance of the visible, uncovered model points to the texture -> E (n, offsets, 2), the format roll_vit.py reads
  3. roll_vit.py over E alone or over the depth evidence + --w-col x E (merge with --merge), then repeat from 1 with the new poses: the
     texture sharpens as the roll gets better (2 rounds are enough when the first poses are within ~20 deg on most frames)
   python roll_colour.py BASE.npz:key OUT_EV.npz --tex POSES.npz:key [--step 6] [--stride 2] [--wl .5] [--procs 20] [--frames a:b]
                         [--merge DEPTH_EV.npz --w-col 1.0 --out-merged EV.npz] [--save-tex TEX.npz]
Run from the work folder (hand_world.npz, extr.npz, frames/), like flipfix.py."""
import sys, argparse, time
import numpy as np, cv2
from multiprocessing import Pool

bp = argparse.ArgumentParser(); bp.add_argument('base'); bp.add_argument('out'); bp.add_argument('--tex', default='', help='POSES.npz:key = learn the texture from these poses'); bp.add_argument('--tex-file', default='', help='(12-17) a finished texture (band_texture.py, --save-tex of another take): nothing is learned from this take'); bp.add_argument('--step', type=float, default=6.)
bp.add_argument('--stride', type=int, default=2, help='texture from every stride-th frame'); bp.add_argument('--wl', type=float, default=.5, help='weight of L against a, b')
bp.add_argument('--procs', type=int, default=20); bp.add_argument('--frames', default=''); bp.add_argument('--cap', type=float, default=40.); bp.add_argument('--min-pts', type=int, default=40)
bp.add_argument('--hand-dil', type=int, default=0, help='(12-17) > 0: also drop pixels inside the WiLoR hand silhouette of that view (dilated by this many px). Fingers lying ON the body are not caught by the depth test, and their skin was scored as band colour (20261217_152943, fist with the thumb on the top: roll 160 deg off)'); bp.add_argument('--merge', default=''); bp.add_argument('--w-col', type=float, default=1.); bp.add_argument('--out-merged', default=''); bp.add_argument('--save-tex', default='')
B = bp.parse_args()
src = (__import__('pathlib').Path(__file__).resolve().parent/'flipfix.py').read_text().split("\nif __name__ == '__main__':")[0]
sys.argv = ['flipfix.py', B.base.split(':')[0], B.out, '--procs', str(B.procs)]; exec(src)   # the tracker's model + flipfix's samples() / build_texture()
OFFS = np.arange(0., 360., B.step); NO_ = len(OFFS); CAP = B.cap


def lab(img):   # overrides flipfix's: lightness changes with the face's angle to the lamp, the stripes differ in a, b
    L = cv2.cvtColor(img.astype(np.float32)/255., cv2.COLOR_BGR2Lab); L[..., 0] *= B.wl; return L


def job_ev(args):
    """mean truncated colour distance per roll offset and camera (frames and depth maps read once per frame)."""
    i, x = args; E = np.full((NO_, 2), np.nan, np.float32); N = np.zeros((NO_, 2), np.int32); cam = {}
    for c in ('rs', 'zed'):
        kk = i if c == 'rs' else D.zed_for_rs(i)[0]; cam[c] = (D.depth(c, kk), lab(D.frame(c, kk)), hand_mask(c, kk, B.hand_dil) if B.hand_dil > 0 else None)
    for k, o in enumerate(OFFS):
        T = T_of(rolled(x, o)); Xw = PT@T[:3, :3].T+T[:3, 3]
        for j, c in enumerate(('rs', 'zed')):
            dm, L, hmk = cam[c]; vi = zbuffer_visible(c, Xw, cell=2); vi = vi[pm.facing(NPT_[vi], T, Xw[vi], D.T_wc[c][:3, 3])] if NPT_ is not None else vi; uv, z = D.project(c, Xw[vi]); Wd, Hd = D.SIZE[c]
            u, v = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int); ok = (u >= 0) & (u < Wd) & (v >= 0) & (v < Hd); vi, u, v, z = vi[ok], u[ok], v[ok], z[ok]
            do = dm[v, u]; ok = ~((do > .1) & (do < z-.010)) & (True if hmk is None else ~hmk[v, u]); vi, u, v = vi[ok], u[ok], v[ok]; t = TEX[c][vi]; ok = np.isfinite(t[:, 0]); N[k, j] = ok.sum()
            if ok.sum() >= B.min_pts: E[k, j] = np.minimum(np.linalg.norm(L[v[ok], u[ok]]-t[ok], axis=1), CAP).mean()
    return i, E, N


if __name__ == '__main__':
    f, k = B.base.split(':'); X0 = np.load(f)[k]; n = len(X0); t0 = time.time()
    a_, b_ = (0, n) if not B.frames else [int(q) for q in B.frames.split(':')]
    if B.tex_file: _z = np.load(B.tex_file); assert np.allclose(_z['pts'], PT) and float(_z['wl']) == B.wl, 'texture made for another model'; TEX = {c: _z[c] for c in ('rs', 'zed')}; print('texture', B.tex_file, flush=True)
    else: f2, k2 = B.tex.split(':'); TEX = build_texture(np.load(f2)[k2], range(a_, b_, B.stride)); print(f'texture from {B.tex} built {time.time()-t0:.0f} s', flush=True)
    if B.save_tex: np.savez_compressed(B.save_tex, pts=PT, rs=TEX['rs'], zed=TEX['zed'], wl=B.wl)
    with Pool(B.procs) as pool: res = sorted(pool.map(job_ev, [(i, X0[i]) for i in range(a_, b_)], chunksize=4), key=lambda r: r[0])
    E = np.full((n, NO_, 2), np.nan, np.float32); NP = np.zeros((n, NO_, 2), np.int32)
    for i, e, c in res: E[i] = e; NP[i] = c
    np.savez_compressed(B.out, E=E, npts=NP, offsets=OFFS, frames=np.array([a_, b_]))
    import warnings; warnings.simplefilter('ignore')
    Es = np.nansum(E[a_:b_], axis=2); has = np.isfinite(E[a_:b_]).any(2).all(1); best = OFFS[np.nanargmin(np.where(np.isfinite(Es) & (Es > 0), Es, np.inf), axis=1)]; wr = (best+180.) % 360.-180.
    contrast = np.nanmedian(np.nanmax(E[a_:b_], axis=1)-np.nanmin(E[a_:b_], axis=1), axis=0)
    print(f'evidence {time.time()-t0:.0f} s | frames with colour evidence {int(has.sum())}/{b_-a_} | per-frame best offset |.| p50 {np.median(np.abs(wr)):.0f} p90 {np.percentile(np.abs(wr), 90):.0f} deg, '
          f'> 30 deg on {int((np.abs(wr) > 30).sum())} frames | score at offset 0 p50 {np.nanmedian(E[a_:b_, 0], axis=0).round(1).tolist()}, at the best offset p50 {np.nanmedian(np.nanmin(E[a_:b_], axis=1), axis=0).round(1).tolist()}, '
          f'max - min over offsets p50 {contrast.round(1).tolist()} (rs, zed)', flush=True)
    if B.merge:
        Z = np.load(B.merge); assert np.allclose(Z['offsets'], OFFS), 'offset grids differ'
        np.savez_compressed(B.out_merged or B.out.replace('.npz', '_merged.npz'), E=np.concatenate([Z['E'], B.w_col*np.where(np.isfinite(E), E, np.nan)], axis=2), offsets=OFFS)
        print('merged with', B.merge, 'colour weight', B.w_col)
    print('wrote', B.out, f'{time.time()-t0:.0f} s')
