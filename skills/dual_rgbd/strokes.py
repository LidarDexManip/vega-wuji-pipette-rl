"""Propose single slide strokes (up / down) inside a slide segment of a retargeted take, for the four-category split (SKILL.md Step 7).
A stroke = the hand travelling one way along the pipette between two turning points of the palm-along-the-axis signal (segment.py's slide,
+ = toward the plunger = slide UP; hysteresis --hyst mm), at least --min-mm long. The proposed window keeps ~10 frames of hold at each end and
is moved to the nearest frame where all five fingers touch (ret 'contact'): a start in mid finger gait gives a start grip that does not
hold when build_video_ref.py settles it (12-12, take 2: start at frame 791 = 25 mm / 43 deg drift, at 810 = 4 mm / 5 deg). It is a proposal:
read the contact strips it prints (X = finger touching, thumb..little, with the palm travel in mm) and move the frames by eye where needed.
   strokes.py RET.npz [--win a:b]        prints  label:a:b  per stroke, ready for build_refs.sh"""
import argparse
import numpy as np
from scipy.ndimage import gaussian_filter1d
p = argparse.ArgumentParser(); p.add_argument('ret'); p.add_argument('--win', default=''); p.add_argument('--hyst', type=float, default=8.); p.add_argument('--min-mm', type=float, default=15.); a = p.parse_args()
Z = np.load(a.ret, allow_pickle=True); con = Z['contact'].all(1); n = len(con); w0, w1 = [int(v) for v in a.win.split(':')] if a.win else (0, n)
palm = gaussian_filter1d(Z['human_j'][:, [0, 5, 9, 13, 17], 2].mean(1)*1e3, 3., mode='nearest'); v = palm[w0:w1]
piv = [0]; d = 0; ext = 0                                   # turning points with hysteresis
for i in range(1, len(v)):
    if (d >= 0 and v[i] > v[ext]) or (d <= 0 and v[i] < v[ext]): ext = i
    if d == 0:
        if abs(v[i]-v[0]) >= a.hyst: d = 1 if v[i] > v[0] else -1; ext = i
    elif d*(v[ext]-v[i]) >= a.hyst: piv.append(ext); d = -d; ext = i
piv.append(ext if ext != piv[-1] else len(v)-1); piv = [w0+i for i in piv]


def near5(s, lo, hi):   # the frame with five-finger contact nearest to s inside [lo, hi]; s itself if there is none
    c = [k for k in range(max(lo, w0), min(hi, w1-1)+1) if con[k]]; return (min(c, key=lambda k: abs(k-s)), True) if c else (s, False)


def strip(k): return ' '.join('%d %s %+.0f' % (j, ''.join('X' if x else '.' for x in Z['contact'][j]), palm[j]-palm[k]) for j in range(max(k-12, 0), min(k+13, n), 4))


cnt = {1: 0, -1: 0}; out = []
for q0, q1 in zip(piv[:-1], piv[1:]):
    dz = palm[q1]-palm[q0]; sg = int(np.sign(dz))
    if abs(dz) < a.min_mm: continue
    seg = sg*(palm[q0:q1+1]-palm[q0]); i0 = q0+int(np.argmax(seg > 2.)); i1 = q1-int(np.argmax((abs(dz)-seg)[::-1] > 2.))
    s, ok_s = near5(max(i0-10, q0), q0-3, i0+20); e, ok_e = near5(min(i1+10, q1+6), i1, q1+6); cnt[sg] += 1; lab = 'slide_%s%d' % ('up' if sg > 0 else 'down', cnt[sg]); out.append('%s:%d:%d' % (lab, s, e+1))
    print('%-12s turning points %4d -> %4d  %+6.1f mm | proposed frames %d:%d (%.1f s, palm %+.1f mm)%s%s' % (lab, q0, q1, dz, s, e+1, (e+1-s)/float(Z['fps']), palm[e]-palm[s], '' if ok_s else ' | NO five-finger frame near the start', '' if ok_e else ' | no five-finger frame near the end'))
    print('    start: '+strip(s)); print('    end:   '+strip(e))
print('build_refs.sh WORK NAME '+' '.join(out) if out else 'no stroke of %.0f mm or more' % a.min_mm)
