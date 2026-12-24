"""(12-18) Contact of retargets against the tactile glove: per pad (= one Wuji link, the palm pads = the palm plate) and frame, the glove says
on (force > 0.3 N, palm pads 0.15 N) / off (< 0.1 N) / unsure (between); the retarget says contact when that link's gap to the pipette
surface (pad_link_gap_mm of ts_retarget.py, sample points of the link's collision pieces) is below --touch-mm, apart above --apart-mm.
Prints per variant and phase: recall (glove on -> link touching), false contact (glove off -> link touching), and per pad; writes a
time-strip picture (rows = pads; per variant: green = both on, red = glove on / link apart, orange = glove off / link touching).
   .venv-rl-head/bin/python -I ts_contact_eval.py WORK/tactile.npz OUT.png NAME=RET.npz [NAME=RET.npz ...] [--phases "pinch:108:126,transition:126:156,grasp:156:222"]"""
import argparse
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

p = argparse.ArgumentParser(); p.add_argument('tactile'); p.add_argument('out'); p.add_argument('rets', nargs='+'); p.add_argument('--touch-mm', type=float, default=1.)
p.add_argument('--apart-mm', type=float, default=3.); p.add_argument('--on', type=float, default=.3); p.add_argument('--on-palm', type=float, default=.15); p.add_argument('--off', type=float, default=.1)
p.add_argument('--phases', default=''); a = p.parse_args()
NAMES = {0: 'thumb tip', 1: 'thumb middle', 2: 'thenar (palm)', 3: 'index tip', 4: 'index middle', 5: 'index base', 7: 'middle tip', 8: 'middle middle', 9: 'middle base',
         11: 'ring tip', 12: 'ring middle', 13: 'ring base', 15: 'little tip', 16: 'little middle', 18: 'hypothenar (palm)'}
TZ = np.load(a.tactile); tfr = list(TZ['frames']); V = {}
for s in a.rets:
    nm, f = s.split('=', 1); z = np.load(f); V[nm] = (z['video_frames'].astype(int), list(z['pads']), z['pad_link_gap_mm'])
vf = list(V.values())[0][0]; pads = list(V.values())[0][1]
F = np.stack([[TZ[f'force_{k}'][tfr.index(i)] for k in pads] for i in vf]); thr = np.array([a.on_palm if k in (2, 18) else a.on for k in pads])
ON = F > thr; OFF = F < a.off
ph = [(q.split(':')[0], int(q.split(':')[1]), int(q.split(':')[2])) for q in a.phases.split(',')] if a.phases else [('all', vf[0], vf[-1]+1)]
ph = ph+[('all', vf[0], vf[-1]+1)] if a.phases else ph
print(f'contact = link gap < {a.touch_mm} mm; apart = gap > {a.apart_mm} mm; glove on > {a.on} N (palm pads {a.on_palm}), off < {a.off} N')
for pn, f0, f1 in ph:
    sel = (vf >= f0) & (vf < f1); print(f'\n== {pn} (frames {f0}-{f1-1}, {sel.sum()} frames): glove-on link-frames {int(ON[sel].sum())}, glove-off {int(OFF[sel].sum())}')
    for nm, (_, _, G) in V.items():
        g = G[sel]; on, off = ON[sel], OFF[sel]; tc = g < a.touch_mm; ap = g > a.apart_mm
        rec = (on & tc).sum()/max(on.sum(), 1); miss = (on & ap).sum()/max(on.sum(), 1); fc = (off & tc).sum()/max(off.sum(), 1)
        gap_on = np.median(g[on]) if on.any() else np.nan
        print(f'  {nm:10s} glove on -> link touching {100*rec:5.1f} %, link > {a.apart_mm:.0f} mm away {100*miss:5.1f} % (median gap {gap_on:5.1f} mm) | glove off -> link touching {100*fc:5.1f} %')
print('\nper pad, all frames: glove-on frames | per variant: touching / apart when the glove is on, touching when the glove is off')
for c, k in enumerate(pads):
    row = f'  {NAMES[k]:18s} on {int(ON[:, c].sum()):3d}'
    for nm, (_, _, G) in V.items():
        g = G[:, c]; row += f' | {nm}: {int((ON[:, c] & (g < a.touch_mm)).sum()):3d}/{int((ON[:, c] & (g > a.apart_mm)).sum()):3d} off-touch {int((OFF[:, c] & (g < a.touch_mm)).sum()):3d}'
    print(row)
# picture
nv = len(V); fig, ax = plt.subplots(nv+1, 1, figsize=(14, 2.2+2.6*(nv+1)), sharex=True)
img = np.clip(F.T/np.maximum(np.percentile(F, 99, axis=0)[:, None], .3), 0, 1); ax[0].imshow(img, aspect='auto', cmap='Greys', extent=[vf[0]-.5, vf[-1]+.5, len(pads)-.5, -.5], interpolation='nearest')
ax[0].set_title('glove: normal force per pad (scaled per pad)');
for j, (nm, (_, _, G)) in enumerate(V.items()):
    col = np.ones((len(pads), len(vf), 3))
    tc = (G < a.touch_mm).T; ap = (G > a.apart_mm).T; on = ON.T; off = OFF.T
    col[on & tc] = (.2, .7, .3); col[on & ~tc & ~ap] = (.75, .85, .5); col[on & ap] = (.85, .15, .15); col[off & tc] = (1., .6, .1); col[~on & ~off & tc] = (.85, .85, .85)
    ax[j+1].imshow(col, aspect='auto', extent=[vf[0]-.5, vf[-1]+.5, len(pads)-.5, -.5], interpolation='nearest')
    ax[j+1].set_title(f'{nm}: green = glove on + link touching (< {a.touch_mm:.0f} mm), red = glove on + link > {a.apart_mm:.0f} mm away, orange = glove off + link touching')
for x in ax:
    x.set_yticks(range(len(pads))); x.set_yticklabels([NAMES[k] for k in pads], fontsize=7)
    for pn, f0, f1 in ph[:-1] if a.phases else []: x.axvline(f0-.5, color='k', lw=.8)
ax[-1].set_xlabel('head video frame (30 fps)'); plt.tight_layout(); plt.savefig(a.out, dpi=85); print('wrote', a.out)
