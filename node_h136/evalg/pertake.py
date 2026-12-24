# pertake.py DIR : per-take summary of the grasp-to-pinch clips in a standard evaluation record (nom.npz / dr.npz in DIR).
# takes 10-15 = clips 116-121 (12 worlds each), take 18 = clips 122-135.  "ran to the end" = gated reference index at the
# episode end >= clip length - 3.
import sys, numpy as np
D = sys.argv[1]
fr = np.load('/home/jren313/Projects/vega-wuji-pipette-rl/skills/data/video_h136b_ref.npz', allow_pickle=True)['frames']
for nm in ('nom', 'dr'):
    a = np.load('%s/%s.npz' % (D, nm), allow_pickle=True)
    ok = a['ok'].astype(bool); pick = a['pick']; first = a['first']; held = a['held'].astype(bool)
    T = a['rel_mm'].shape[0]; W = len(ok); e = np.minimum(first, T) - 1; w = np.arange(W)
    mm = a['rel_mm'][e, w]; dg = a['rel_deg'][e, w]; idx = a['ph'][e, w, 0]
    end = idx >= fr[pick] - 3
    print('== %s  all %.1f' % (nm, 100 * ok.mean()))
    out = []
    for t, c in zip(range(10, 16), range(116, 122)):
        s = pick == c; f = s & ~ok
        out.append('t%d %d/%d end %d' % (t, ok[s].sum(), s.sum(), end[s].sum()) + (' fail med %.1f mm %.1f deg held %d/%d' % (np.median(mm[f]), np.median(dg[f]), held[f].sum(), f.sum()) if f.any() else ''))
    print('  ' + ' | '.join(out))
    s = (pick >= 116) & (pick <= 121); f = s & ~ok
    print('  takes 10-15: ok %d/%d, ran to the end %d, failures %d (held %d, ran to the end %d)' % (ok[s].sum(), s.sum(), end[s].sum(), f.sum(), held[f].sum(), end[f].sum())
          + (', failure medians %.1f mm / %.1f deg' % (np.median(mm[f]), np.median(dg[f])) if f.any() else ''))
    s = pick >= 122; f = s & ~ok
    print('  take 18: ok %d/%d, failures %d (held %d, ran to the end %d)' % (ok[s].sum(), s.sum(), f.sum(), held[f].sum(), end[f].sum())
          + (', failure medians %.1f mm / %.1f deg; over 6 mm %d, over 10 deg %d' % (np.median(mm[f]), np.median(dg[f]), (mm[f] > 6).sum(), (dg[f] > 10).sum()) if f.any() else ''))
    s = pick < 116; f = s & ~ok
    print('  other 116 clips: ok %d/%d, failures %d (held %d)' % (ok[s].sum(), s.sum(), f.sum(), held[f].sum())
          + (', failure medians %.1f mm / %.1f deg' % (np.median(mm[f]), np.median(dg[f])) if f.any() else ''))
