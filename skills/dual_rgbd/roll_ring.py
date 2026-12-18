"""Roll of a ROUND object (pip_model.SYM, e.g. the 50 mL tube) from what is printed or stuck on it: colour bands, a label, a scale.
The shape says nothing about the roll, so the tracker's poses are roll-free (pip_model.pose_noroll: the shortest turn from the vertical).
The real object does turn about its axis - with the hand, and between the fingers - and that shows only in its surface colours.
  1. unroll: per frame and camera, the colour (Lab, L weighted) of the surface on rings every --dz mm along the axis, every --step deg
     around it, taken with the roll-free pose. Samples are dropped where the surface faces away, where the depth map has something > 8 mm
     in front, and inside the hand silhouette (WiLoR mesh, dilated): fingers lying on the surface pass the depth test, and on an object
     the hand wraps their skin colour would otherwise decide the roll (it did: the first version, a per-point texture as for the
     pipette, turned the tube 85 deg whenever the fist closed).
     A roll of the object by o deg then is a plain shift of this picture by o along the angle - no re-projection per hypothesis.
  2. rings that say something: those whose colour changes around the axis within single frames (the bands). The cap and the clear wall
     (it shows the background) do not, and are left out.
  3. sequential pass: a template of the surface (colour per ring and object angle, per camera) grows frame by frame; each frame is shifted
     to match it (+- --seq-win steps from the frame before), then added. Continuity is the prior, so several turns are followed as long
     as some band is seen; without any band in view the roll keeps its value relative to the roll-free pose. Roll 0 = the first frame.
  4. global rounds: template = median over all frames with the current rolls; evidence for every roll per frame; Viterbi; repeat.
Output as roll_vit.py writes it (x, x_raw, roll_offset, world_roll, base_roll). --kymo: a picture to judge it by eye - one row per frame,
the two best rings, before | after: the stripes must come out as straight vertical lines.
   python roll_ring.py BASE.npz:key OUT.npz [--dz 2] [--step 2] [--mask-hand 9] [--rounds 3] [--seq-win 8] [--win 180] [--kymo PIC.jpg] [--procs 20]
Run from the work folder (frames/, extr.npz, wilor_*.npz), like the other stages."""
import sys, argparse, time, warnings
import numpy as np, cv2
from multiprocessing import Pool
from scipy.spatial.transform import Rotation as Rot
from scipy.ndimage import gaussian_filter1d
import dual as D, pip_model as pm

ap = argparse.ArgumentParser(); ap.add_argument('base'); ap.add_argument('out'); ap.add_argument('--dz', type=float, default=2., help='ring spacing, mm'); ap.add_argument('--step', type=float, default=2., help='deg')
ap.add_argument('--mask-hand', type=int, default=9, help='dilation of the hand silhouette, px in the RS image (ZED x1.5)'); ap.add_argument('--wl', type=float, default=.5, help='weight of L against a, b')
ap.add_argument('--ring-std', type=float, default=7., help='a ring is used when its colour varies by more than this around the axis (Lab units, median over the frames), in either camera')
ap.add_argument('--seq-win', type=int, default=8, help='sequential pass: steps searched each way from the frame before'); ap.add_argument('--lam', type=float, default=.5, help='sequential pass: cost of a 10 deg step'); ap.add_argument('--new', type=float, default=12., help='sequential pass: cost (Lab units) of a sample that falls on a part of the template not seen yet')
ap.add_argument('--rounds', type=int, default=3); ap.add_argument('--win', type=float, default=180., help='global rounds: stay within this of the round before (deg); 180 = free')
ap.add_argument('--w', type=float, default=5.); ap.add_argument('--sigma', type=float, default=2.5); ap.add_argument('--huber', type=float, default=6.); ap.add_argument('--cap', type=float, default=40.)
ap.add_argument('--min-n', type=int, default=60, help='samples a frame needs in a camera to count as evidence'); ap.add_argument('--kymo', default=''); ap.add_argument('--procs', type=int, default=20)
A = ap.parse_args()
assert pm.SYM and pm.OBJ.get('kind') == 'revolve', 'roll_ring.py is for round objects (object.json kind revolve); the pipette goes through roll_hmm.py / roll_vit.py'
PROF = np.array(pm.OBJ['profile']); ZR = np.arange(.004, PROF[-1, 0]-.001, A.dz*1e-3); RR = np.interp(ZR, PROF[:, 0], PROF[:, 1]); NR = len(ZR)
OFFS = np.arange(0., 360., A.step); NA = len(OFFS); TH = np.radians(OFFS); CAMS = ('rs', 'zed'); CAMC = {c: D.T_wc[c][:3, 3] for c in CAMS}
PTS = np.stack([RR[:, None]*np.cos(TH)[None], RR[:, None]*np.sin(TH)[None], np.repeat(ZR[:, None], NA, 1)], -1).reshape(-1, 3)
NRM = np.stack([np.repeat(np.cos(TH)[None], NR, 0), np.repeat(np.sin(TH)[None], NR, 0), np.zeros((NR, NA))], -1).reshape(-1, 3)
WIL = {c: {k: v for k, v in np.load(D.S/f'wilor_{c}.npz').items() if k in ('verts', 'cam_t', 'focal', 'faces')} for c in CAMS}   # read here: an open npz must not be shared by the worker processes
wrap = lambda a_: (a_+180.) % 360.-180.
f_, k_ = A.base.split(':'); X0 = np.load(f_)[k_].copy(); n = len(X0)


def hand_mask(c, k, dil):
    Z = WIL[c]; Wd, Hd = D.SIZE[c]; P = Z['verts'][k]+Z['cam_t'][k]; f = float(Z['focal']); mk = np.zeros((Hd, Wd), np.uint8)
    if not np.isfinite(P).all(): return mk > 0
    uv = np.stack([f*P[:, 0]/P[:, 2]+Wd/2., f*P[:, 1]/P[:, 2]+Hd/2.], 1); cv2.fillPoly(mk, list(np.round(uv[Z['faces']]).astype(np.int32)), 1)
    return cv2.dilate(mk, np.ones((dil, dil), np.uint8)) > 0


def job_unroll(i):
    """(2, NR, NA, 3) Lab of the surface with the roll-free pose, NaN where it cannot be seen."""
    R = Rot.from_rotvec(X0[i, :3]).as_matrix(); Pw = PTS@R.T+X0[i, 3:]; Nw = NRM@R.T; out = np.full((2, NR*NA, 3), np.nan, np.float16)
    for j, c in enumerate(CAMS):
        kk = i if c == 'rs' else D.zed_for_rs(i)[0]; img = D.frame(c, kk); Hd, Wd = img.shape[:2]; dm = D.depth(c, kk); hm = hand_mask(c, kk, A.mask_hand if c == 'rs' else int(A.mask_hand*1.5))
        L = cv2.cvtColor(cv2.GaussianBlur(img, (0, 0), 1. if c == 'rs' else 1.5).astype(np.float32)/255., cv2.COLOR_BGR2Lab); L[..., 0] *= A.wl
        v_ = CAMC[c]-Pw; cs = (Nw*v_).sum(1)/np.linalg.norm(v_, axis=1); uv, z = D.project(c, Pw); u, v = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
        ok = (cs > .35) & (u >= 0) & (u < Wd) & (v >= 0) & (v < Hd); uc, vc = np.clip(u, 0, Wd-1), np.clip(v, 0, Hd-1); do = dm[vc, uc]; ok &= ~((do > .1) & (do < z-.008)) & ~hm[vc, uc]
        out[j, ok] = L[vc[ok], uc[ok]]
    return out.reshape(2, NR, NA, 3)


def sequential(O):
    """roll (in steps) per frame against a template that grows with the frames; O (n, 2, rings, NA, 3)."""
    S = np.zeros(O.shape[1:], np.float64); Cn = np.zeros(O.shape[1:4]); k = np.zeros(n, int); kk = 0; held = np.zeros(n, bool)
    for i in range(n):
        Oi = O[i].astype(np.float32); vis = np.isfinite(Oi[..., 0]); tv = Cn >= 3; best = None
        if tv.any():
            T = S/np.maximum(Cn, 1)[..., None]
            for dk in range(-A.seq_win, A.seq_win+1):
                vs = np.roll(vis, -(kk+dk), axis=2); m = vs & tv
                if m.sum() < A.min_n: continue
                # samples that fall where the template is still empty cost A.new each: a plain mean over the overlap is lowest for a small overlap
                # that happens to match, and the roll then walks off into the empty part of the template (it did)
                d = (np.minimum(np.linalg.norm(np.roll(Oi, -(kk+dk), axis=2)[m]-T[m], axis=1), A.cap).sum()+A.new*(vs.sum()-m.sum()))/vs.sum()+A.lam*(dk*A.step/10.)**2
                if best is None or d < best[0]: best = (d, kk+dk)
        if best is not None: kk = best[1]
        else: held[i] = bool(tv.any())
        k[i] = kk; Ai = np.roll(Oi, -kk, axis=2); m = np.isfinite(Ai[..., 0]); S[m] += Ai[m]; Cn[m] += 1
    return k % NA, held


def template(O, k):
    Al = np.stack([np.roll(O[i], -int(k[i]), axis=2) for i in range(n)]).astype(np.float32); cnt = np.isfinite(Al[..., 0]).sum(0)
    with warnings.catch_warnings(): warnings.simplefilter('ignore'); T = np.nanmedian(Al, axis=0)
    T[cnt < 5] = np.nan; return T


IDX = (np.arange(NA)[None, :]+np.arange(NA)[:, None]) % NA   # IDX[k, a] = a + k: the observation shifted by k steps


def job_ev(i):
    """mean truncated colour distance to the template for every roll and camera -> (NA, 2), NaN = too few samples."""
    E = np.full((NA, 2), np.nan, np.float32)
    for j in range(2):
        d = np.linalg.norm(O_[i, j].astype(np.float32)[:, IDX]-T_[j][:, None], axis=-1); m = np.isfinite(d); cnt = m.sum((0, 2)); s = np.where(m, np.minimum(d, A.cap), 0.).sum((0, 2))
        E[cnt >= A.min_n, j] = (s/np.maximum(cnt, 1))[cnt >= A.min_n]
    return E


def huber(d): d = np.abs(d)/A.sigma; h = A.huber/A.sigma; return np.where(d <= h, d**2, 2*h*d-h**2)


def roll_of(xa, xb):
    Ra, Rb = Rot.from_rotvec(xa[:3]), Rot.from_rotvec(xb[:3]); za = Ra.apply([0, 0, 1.]); xa_, xb_ = Ra.apply([1., 0, 0]), Rb.apply([1., 0, 0]); xb_ = xb_-(xb_@za)*za
    return np.degrees(np.arctan2(np.cross(xa_, xb_)@za, xa_@xb_))


def rolled(x, deg):
    R = Rot.from_rotvec(x[:3]); ctr = R.apply(pm.CTR)+x[3:]; Rf = R*Rot.from_euler('z', deg, degrees=True); return np.r_[Rf.as_rotvec(), ctr-Rf.apply(pm.CTR)]


def viterbi(E, kprev):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore'); Ef = np.where(np.isfinite(E), E, np.nanmax(E, axis=1, keepdims=True)); Ez = np.nan_to_num(Ef-np.nanmin(Ef, axis=1, keepdims=True), nan=0.)
    U = A.w*Ez.sum(2)
    if A.win < 180.: U[np.abs(wrap(OFFS[None]-OFFS[kprev][:, None])) > A.win] = 1e6
    dOff = OFFS[None, :]-OFFS[:, None]; acc = U[0].copy(); back = []
    for i in range(1, n):
        tr = acc[:, None]+huber(wrap(DTR[i]+dOff)); b = tr.argmin(0); back.append(b); acc = tr[b, np.arange(NA)]+U[i]
    st = [int(acc.argmin())]
    for b in back[::-1]: st.append(int(b[st[-1]]))
    st = np.array(st[::-1]); km, kp = (st-1) % NA, (st+1) % NA; ar = np.arange(n); den = U[ar, km]-2*U[ar, st]+U[ar, kp]
    sub = np.clip(np.where((den > 1e-6) & (U[ar, km] < 1e5) & (U[ar, kp] < 1e5), .5*(U[ar, km]-U[ar, kp])/np.maximum(den, 1e-6), 0.), -.5, .5); return st, wrap(OFFS[st]+sub*A.step)


def lab2bgr(T):
    L = np.nan_to_num(T.astype(np.float32), nan=0.).copy(); L[..., 0] /= A.wl; im = (np.clip(cv2.cvtColor(L, cv2.COLOR_Lab2BGR), 0, 1)*255).astype(np.uint8); im[~np.isfinite(T[..., 0])] = 90; return im


if __name__ == '__main__':
    t0 = time.time()
    with Pool(A.procs) as pool: O = np.stack(pool.map(job_unroll, range(n), chunksize=8))
    vis = np.isfinite(O[..., 0].astype(np.float32)); print(f'unrolled {n} frames, {NR} rings x {NA} angles, {time.time()-t0:.0f} s | surface seen: rs {vis[:, 0].mean()*100:.0f}%, zed {vis[:, 1].mean()*100:.0f}% of the samples', flush=True)
    with warnings.catch_warnings():   # 2. how much each ring's colour changes around the axis within a frame
        warnings.simplefilter('ignore'); Of = np.where((vis.sum(3) >= 20)[..., None, None], O.astype(np.float32), np.nan); sd = np.linalg.norm(np.nanstd(Of, axis=3), axis=-1); W = np.nan_to_num(np.nanmedian(sd, axis=0), nan=0.); del Of
    IR = np.flatnonzero((W > A.ring_std).any(0)); runs = [r for r in (np.split(IR, np.where(np.diff(IR) > 1)[0]+1) if len(IR) else []) if len(r) >= 3]   # a lone ring is an edge (the cap's rim), not a band
    IR = np.concatenate(runs) if runs else IR[:0]
    print('rings used: %d of %d, z (mm from the tip) %s | colour change around the axis there p50 %.1f, elsewhere p50 %.1f (Lab units)' % (
        len(IR), NR, ', '.join('%.0f-%.0f' % (ZR[r[0]]*1e3, ZR[r[-1]]*1e3) for r in runs), np.median(W.max(0)[IR]) if len(IR) else 0., np.median(np.delete(W.max(0), IR))), flush=True)
    assert len(IR) >= 2, 'no ring of the object changes colour around its axis: nothing to tell the roll from (use the roll-free track: cp pip_flip.npz pip_world.npz)'
    Ou = O[:, :, IR]; k, held = sequential(Ou); k0 = k.copy(); print(f'sequential pass {time.time()-t0:.0f} s | roll vs the roll-free pose p50 {np.median(np.abs(wrap(OFFS[k]))):.0f} max {np.abs(wrap(OFFS[k])).max():.0f} deg | no band in view (roll held) on {int(held.sum())} frames', flush=True)
    DTR = np.r_[0., [roll_of(X0[i-1], X0[i]) for i in range(1, n)]]; O_ = Ou
    for r in range(A.rounds):
        T_ = template(Ou, k)
        with Pool(A.procs) as pool: E = np.stack(pool.map(job_ev, range(n), chunksize=16))
        kn, off = viterbi(E, k); d = np.abs(wrap(OFFS[kn]-OFFS[k])); k = kn
        print(f'round {r+1} {time.time()-t0:.0f} s | template covers rs {np.isfinite(T_[0, ..., 0]).mean()*100:.0f}% zed {np.isfinite(T_[1, ..., 0]).mean()*100:.0f}% of the rings | change vs before p50 {np.median(d):.1f} p90 {np.percentile(d, 90):.1f} deg, > 20 deg on {int((d > 20).sum())} frames', flush=True)
    has = np.isfinite(E).any(1)
    with warnings.catch_warnings(): warnings.simplefilter('ignore'); con = np.nanmax(E, axis=1)-np.nanmin(E, axis=1)
    X = np.array([rolled(X0[i], off[i]) for i in range(n)]); wr = np.cumsum(np.r_[0., [roll_of(X[i-1], X[i]) for i in range(1, n)]]); dw = np.abs(np.diff(wr)); wb = np.cumsum(DTR)
    q = Rot.from_rotvec(X[:, :3]).as_quat()
    for i in range(1, n):
        if np.dot(q[i], q[i-1]) < 0: q[i] *= -1
    qs = gaussian_filter1d(q, 1., axis=0, mode='nearest'); qs /= np.linalg.norm(qs, axis=1, keepdims=True); Xs = np.c_[Rot.from_quat(qs).as_rotvec(), gaussian_filter1d(X[:, 3:], 1., axis=0, mode='nearest')]
    np.savez_compressed(A.out, x=Xs, x_raw=X, frames=np.arange(n), roll_offset=off, world_roll=wr, base_roll=wb, roll_seq=wrap(OFFS[k0]), evidence=has, contrast=con.astype(np.float32), rings_mm=ZR[IR]*1e3,
                        note='x = rotvec + t: object (task right_object frame) -> world; axis + position from track_pip2 (merged, roll-free), roll about the axis from the surface colours (roll_ring.py); smoothed sigma 1')
    none = np.flatnonzero(~has.any(1)); ds = np.abs(wrap(off-wrap(OFFS[k0])))
    print('colour evidence: both views on %d frames, one view on %d, none on %d%s' % (has.all(1).sum(), (has.any(1) & ~has.all(1)).sum(), len(none),
          '' if not len(none) else ' (roll carried over): frames '+', '.join('%d-%d' % (q_[0], q_[-1]) for q_ in np.split(none, np.where(np.diff(none) > 1)[0]+1)[:30])))
    print('evidence contrast over the rolls (Lab units, rs / zed) p50 %s p10 %s | final vs the sequential pass p50 %.1f p90 %.1f deg, > 20 deg on %d frames' % (
        np.nanmedian(con, 0).round(1).tolist(), np.nanpercentile(con, 10, 0).round(1).tolist(), np.median(ds), np.percentile(ds, 90), (ds > 20).sum()))
    print('roll vs the roll-free pose p50 %.0f p90 %.0f deg, range %.0f..%.0f | in the world: net %.0f deg, travel %.0f deg, frame to frame p50 %.1f p99 %.1f max %.1f deg (at %d)' % (
        np.median(np.abs(off)), np.percentile(np.abs(off), 90), off.min(), off.max(), wr[-1]-wr[0], dw.sum(), np.median(dw), np.percentile(dw, 99), dw.max(), int(dw.argmax())+1))
    if A.kymo:   # one row per frame: the two best rings (>= 30 mm apart when there are two bands), roll-free | final, RS where it sees the ring, else ZED
        s = W.max(0)[IR]; r1 = int(s.argmax()); far = np.abs(ZR[IR]-ZR[IR][r1]) >= .03; pick = [r1]+([int(np.flatnonzero(far)[s[far].argmax()])] if far.any() else []); tiles = []
        for r in sorted(pick, key=lambda r_: -ZR[IR][r_]):
            for kk_ in (np.zeros(n, int), k):
                Al = np.stack([np.roll(Ou[i][:, r], -int(kk_[i]), axis=1) for i in range(n)]).astype(np.float32); m = np.where(np.isfinite(Al[:, 0, :, :1]), Al[:, 0], Al[:, 1]); im = cv2.resize(lab2bgr(m), (NA*2, n), interpolation=cv2.INTER_NEAREST)
                cv2.putText(im, 'z %.0f mm, %s' % (ZR[IR][r]*1e3, 'roll-free' if kk_ is not k else 'final'), (4, 14), 0, .45, (255, 255, 255), 1); tiles += [im, np.full((n, 4, 3), 255, np.uint8)]
        im = np.hstack(tiles[:-1])
        for fr in range(100, n, 100): cv2.putText(im, str(fr), (2, fr+4), 0, .4, (255, 255, 255), 1)
        cv2.imwrite(A.kymo, im, [cv2.IMWRITE_JPEG_QUALITY, 90]); print('wrote', A.kymo, '(rows = frames; stripes should be straight vertical lines in the "final" columns)')
    print('wrote', A.out, f'{time.time()-t0:.0f} s')
