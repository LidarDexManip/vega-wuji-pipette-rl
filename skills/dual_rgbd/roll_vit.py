"""Roll HMM from cached top-region evidence (roll_hmm.py --evidence), restricted to a window around a trusted base track.
The evidence is ~180 deg periodic (body symmetry), so the unrestricted HMM flips; the base (tracker + appearance flip fix, t6/m3.npz) is free of flips.
   python roll_vit.py EVID.npz BASE.npz:key OUT.npz [--win 60] [--w 5] [--sigma 4] [--huber 8] [--shift a:b:deg ...]"""
import argparse, numpy as np
from scipy.spatial.transform import Rotation as Rot
from scipy.ndimage import gaussian_filter1d
ap = argparse.ArgumentParser(); ap.add_argument('evid'); ap.add_argument('base'); ap.add_argument('out'); ap.add_argument('--win', type=float, default=60.); ap.add_argument('--w', type=float, default=5.)
ap.add_argument('--sigma', type=float, default=4.); ap.add_argument('--huber', type=float, default=8.); ap.add_argument('--shift', nargs='*', default=[]); ap.add_argument('--prior', type=float, default=0.)
A = ap.parse_args()
import sys; sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent)); import pip_model as pm; CTR = pm.CTR   # a point on the object's axis (pipette: the barrel axis at x = -7.75 mm)
Z = np.load(A.evid); E = Z['E'].copy(); OFF = Z['offsets']; NO = len(OFF); step = OFF[1]-OFF[0]; f, k = A.base.split(':'); X0 = np.load(f)[k].copy(); n = len(X0)
for s in A.shift:   # the evidence was computed about another base on these frames (base = that pose rolled by deg): re-index
    a, b, deg = s.split(':'); a, b = int(a), int(b); E[a:b+1] = np.roll(E[a:b+1], -int(round(float(deg)/step)), axis=1)
wrap = lambda a_: (a_+180.) % 360.-180.


def rolled(x, deg):
    R = Rot.from_rotvec(x[:3]); ctr = R.apply(CTR)+x[3:]; Rf = R*Rot.from_euler('z', deg, degrees=True); return np.r_[Rf.as_rotvec(), ctr-Rf.apply(CTR)]


def roll_of(xa, xb):
    Ra, Rb = Rot.from_rotvec(xa[:3]), Rot.from_rotvec(xb[:3]); za = Ra.apply([0, 0, 1.]); xa_, xb_ = Ra.apply([1., 0, 0]), Rb.apply([1., 0, 0]); xb_ = xb_-(xb_@za)*za
    return np.degrees(np.arctan2(np.cross(xa_, xb_)@za, xa_@xb_))


def huber(d): d = np.abs(d)/A.sigma; h = A.huber/A.sigma; return np.where(d <= h, d**2, 2*h*d-h**2)


import warnings; warnings.simplefilter('ignore')
Ef = np.where(np.isfinite(E), E, np.nanmax(E, axis=1, keepdims=True)); Ez = np.nan_to_num(Ef-np.nanmin(Ef, axis=1, keepdims=True), nan=0.)
U = A.w*Ez.sum(2)+A.prior*(wrap(OFF)[None]/30.)**2; U[:, np.abs(wrap(OFF)) > A.win] = 1e6
dtr = np.r_[0., [roll_of(X0[i-1], X0[i]) for i in range(1, n)]]; dOff = OFF[None, :]-OFF[:, None]; acc = U[0].copy(); back = []
for i in range(1, n):
    d = wrap(dtr[i]+dOff); tr = acc[:, None]+huber(d); b = tr.argmin(0); back.append(b); acc = tr[b, np.arange(NO)]+U[i]
st = [int(acc.argmin())]
for b in back[::-1]: st.append(int(b[st[-1]]))
st = np.array(st[::-1]); k0, km, kp = st, (st-1) % NO, (st+1) % NO; ar = np.arange(n); den = U[ar, km]-2*U[ar, k0]+U[ar, kp]
sub = np.clip(np.where((den > 1e-6) & (U[ar, km] < 1e5) & (U[ar, kp] < 1e5), .5*(U[ar, km]-U[ar, kp])/np.maximum(den, 1e-6), 0.), -.5, .5); off = wrap(OFF[st]+sub*step)
X = np.array([rolled(X0[i], off[i]) for i in range(n)]); wr = np.cumsum(np.r_[0., [roll_of(X[i-1], X[i]) for i in range(1, n)]]); dw = np.abs(np.diff(wr)); wb = np.cumsum(dtr)
print('offset |.| p50 %.1f p90 %.1f max %.1f | > 20: %d  > 40: %d frames | at the window edge: %d' % (np.median(np.abs(off)), np.percentile(np.abs(off), 90), np.abs(off).max(), (np.abs(off) > 20).sum(), (np.abs(off) > 40).sum(), (np.abs(off) > A.win-step).sum()))
print('world roll travel %.0f (base %.0f) net %.0f (base %.0f) | frame-to-frame p50 %.1f p95 %.1f p99 %.1f max %.1f (base p50 %.1f p95 %.1f p99 %.1f max %.1f)' % (
    dw.sum(), np.abs(dtr).sum(), wr[-1], wb[-1], np.median(dw), np.percentile(dw, 95), np.percentile(dw, 99), dw.max(), np.median(np.abs(dtr)), np.percentile(np.abs(dtr), 95), np.percentile(np.abs(dtr), 99), np.abs(dtr).max()))
q = Rot.from_rotvec(X[:, :3]).as_quat()
for k_ in range(1, n):
    if np.dot(q[k_], q[k_-1]) < 0: q[k_] *= -1
qs = gaussian_filter1d(q, 1., axis=0, mode='nearest'); qs /= np.linalg.norm(qs, axis=1, keepdims=True); Xs = np.c_[Rot.from_quat(qs).as_rotvec(), gaussian_filter1d(X[:, 3:], 1., axis=0, mode='nearest')]
np.savez_compressed(A.out, x=Xs, x_raw=X, frames=np.arange(n), roll_offset=off, world_roll=wr, base_roll=wb,
                    note='x = rotvec + t: pipette (task right_object frame) -> world; axis + position from track_pip2 (merged, flip-fixed), roll = base + windowed HMM over top-region evidence; smoothed sigma 1')
print('wrote', A.out)
