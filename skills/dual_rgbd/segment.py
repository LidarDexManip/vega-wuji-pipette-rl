"""Propose the motion segments of a retargeted take (to be confirmed by eye on the frames): in-hand ROTATION (the pipette turns about its
axis relative to the hand) and axial SLIDE (the hand moves along the pipette).
Signals, robot LEFT-hand frame (the retarget is already mirrored from the right-hand video):
  twist (deg, unwrapped): the pipette's turn about its +z (toward the plunger) relative to the wrist; + = counter-clockwise seen from the
        plunger end (the repo's direction convention, same formula as the reference's LR twist)
  slide (mm): the human palm centre along the pipette axis (+ = toward the plunger = "vertical up" / slide up in the repo: the hand moves up the pipette)
Rotation segment = a run of twist activity of one sign (plateaus between finger flicks up to --gap frames are bridged) with |net| >= --min-turn deg.
Slide segment = a stretch outside the rotations where the palm travels >= --min-slide mm along the axis.
   segment.py RET.npz PIP.npz OUT.json [--plot OUT.png]"""
import argparse, json
import numpy as np, cv2
from scipy.ndimage import median_filter, gaussian_filter1d
from scipy.spatial.transform import Rotation as Rot
p = argparse.ArgumentParser(); p.add_argument('ret'); p.add_argument('pip'); p.add_argument('out'); p.add_argument('--plot', default=''); p.add_argument('--gap', type=int, default=75)
p.add_argument('--min-turn', type=float, default=120.); p.add_argument('--min-slide', type=float, default=15.); p.add_argument('--pad', type=int, default=10); a = p.parse_args()
Z = np.load(a.ret, allow_pickle=True); X = Z['touch']; H = Z['human_j']; n = len(X); fps = float(Z['fps'])
Rw = Rot.from_rotvec(X[:, :3]).as_matrix(); rel = np.einsum('ij,nkj->nik', Rw[0], Rw)            # LR[0]^T LR[k] with LR = wrist^-1 (pipette in the wrist frame)
twist = np.degrees(np.unwrap(np.arctan2(rel[:, 1, 0]-rel[:, 0, 1], rel[:, 0, 0]+rel[:, 1, 1]))); tw = median_filter(twist, 9, mode='nearest')
slide = gaussian_filter1d(H[:, [0, 5, 9, 13, 17], 2].mean(1)*1e3, 3., mode='nearest')
w = 15; d = np.r_[tw[w:], np.full(w, tw[-1])]-np.r_[np.full(w, tw[0]), tw[:-w]]; act = np.sign(d)*(np.abs(d) > 20.)   # > 20 deg within +-15 frames = turning


def runs(mask):
    e = np.flatnonzero(np.diff(np.r_[0, mask.astype(int), 0])); return [(int(s), int(t)-1) for s, t in zip(e[::2], e[1::2])]


segs = []
for sg in (1, -1):
    rr = runs(act == sg); mer = []
    for s, t in rr:
        if mer and s-mer[-1][1] <= a.gap and not (act[mer[-1][1]+1:s] == -sg).any(): mer[-1] = (mer[-1][0], t)
        else: mer.append((s, t))
    for s, t in mer:
        s, t = max(s-a.pad, 0), min(t+a.pad, n-1)
        if abs(tw[t]-tw[s]) >= a.min_turn: segs.append(dict(a=s, b=t+1, kind='rot_ccw' if sg > 0 else 'rot_cw', twist_deg=round(float(tw[t]-tw[s]), 1), turns=round(float(abs(tw[t]-tw[s])/360.), 2)))
segs.sort(key=lambda s: s['a'])
for k in range(1, len(segs)):   # neighbours overlap after padding: split at the twist extremum between them
    if segs[k]['a'] < segs[k-1]['b']:
        lo, hi = segs[k]['a'], segs[k-1]['b']; c = lo+int(np.argmax(tw[lo:hi+1]) if segs[k-1]['kind'] == 'rot_ccw' else np.argmin(tw[lo:hi+1])); segs[k-1]['b'] = segs[k]['a'] = c
free = np.ones(n, bool)
for s in segs: free[s['a']:s['b']] = False
for s, t in runs(free):
    if t-s < 30: continue
    z = slide[s:t+1]; rng = float(z.max()-z.min())
    if rng < a.min_slide: continue
    v = np.abs(np.gradient(z))*fps; mov = np.flatnonzero(v > 3.)   # > 3 mm/s along the axis
    s2, t2 = (s+max(int(mov[0])-a.pad, 0), s+min(int(mov[-1])+a.pad, t-s)) if len(mov) else (s, t)
    segs.append(dict(a=int(s2), b=int(t2)+1, kind='slide', slide_range_mm=[round(float(z.min()-z[0]), 1), round(float(z.max()-z[0]), 1)], slide_end_mm=round(float(slide[t2]-slide[s2]), 1)))
segs.sort(key=lambda s: s['a'])
for s in segs:
    s['seconds'] = round((s['b']-s['a'])/fps, 1); s['twist_deg'] = round(float(tw[s['b']-1]-tw[s['a']]), 1); s['slide_end_mm'] = round(float(slide[s['b']-1]-slide[s['a']]), 1)
    s['label'] = {'slide': 'axial slide', 'rot_ccw': 'rotation ccw %.2f turns' % (abs(s['twist_deg'])/360), 'rot_cw': 'rotation cw %.2f turns' % (abs(s['twist_deg'])/360)}[s['kind']]
print('proposed segments (robot left-hand frame; ccw / cw = the pipette vs the hand seen from the plunger end; the human video shows the opposite direction):')
for s in segs: print('  %-8s frames %4d:%-4d  %5.1f s | twist %+8.1f deg | palm along the axis %+6.1f mm' % (s['kind'], s['a'], s['b'], s['seconds'], s['twist_deg'], s['slide_end_mm']))
if not segs: print('  none found: the take has no in-hand rotation >= %.0f deg and no axial slide >= %.0f mm (a regrasp or another motion: choose the windows by eye)' % (a.min_turn, a.min_slide))
print('whole take: twist range %.0f..%.0f deg, palm along the axis %.0f..%.0f mm (relative to frame 0)' % (tw.min(), tw.max(), (slide-slide[0]).min(), (slide-slide[0]).max()))
json.dump(segs, open(a.out, 'w'), indent=1); print('wrote', a.out)
if a.plot:
    Wd, Hh = 1400, 200; img = np.full((2*Hh, Wd, 3), 255, np.uint8); col = {'slide': (60, 160, 60), 'rot_ccw': (200, 120, 30), 'rot_cw': (40, 80, 210)}
    for k, (nm, v) in enumerate((('twist deg (+ = ccw from the plunger end)', twist), ('palm along the axis mm (+ = toward the plunger)', slide-slide[0]))):
        lo, hi = float(v.min()), float(v.max()); y0 = k*Hh; xs = np.arange(n)/n*(Wd-70)+55
        for s in segs: cv2.rectangle(img, (int(xs[s['a']]), y0+22), (int(xs[s['b']-1]), y0+Hh-14), tuple(int(.25*c+191) for c in col[s['kind']]), -1); cv2.putText(img, s['kind'], (int(xs[s['a']])+3, y0+36), 0, .4, col[s['kind']], 1)
        cv2.polylines(img, [np.c_[xs, y0+Hh-16-(v-lo)/(hi-lo+1e-9)*(Hh-42)].astype(np.int32)], False, (40, 40, 40), 1, cv2.LINE_AA); cv2.putText(img, f'{nm}  [{lo:.0f} .. {hi:.0f}]', (55, y0+15), 0, .45, (0, 0, 0), 1)
        for t in range(0, n, max(50, (n//12)//50*50)): cv2.putText(img, str(t), (int(xs[t]), y0+Hh-2), 0, .32, (110, 110, 110), 1)
    cv2.imwrite(a.plot, img); print('wrote', a.plot)
