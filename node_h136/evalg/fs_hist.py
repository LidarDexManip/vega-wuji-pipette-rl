"""fs_hist.py NAME [NAME ...] : every finished quick evaluation of a run (short name after H136WM), one line each:
steps | nominal: all (pose only) [six categories with wrist] take 18, takes 10-15 | randomised: the same."""
import os, re, sys
RR = '/data/jren313/vega-wuji-pipette-rl/tracker/runs/'
KS = ('slide_up', 'slide_down', 'rot_ccw', 'rot_cw', 'to_grasp', 'to_pinch')
def summ(p):
    out = {}; blk = None
    for l in open(p):
        m = re.match(r'(nom|dr)\.npz worlds +\d+ \| ALL with wrist +([\d.]+) \| pose only +([\d.]+)', l)
        if m: blk = m.group(1); out[blk] = {'all': float(m.group(2)), 'pose': float(m.group(3))}; continue
        m = re.match(r' +(slide_up|slide_down|rot_ccw|rot_cw|to_grasp|to_pinch|take 18 g2p|takes 10-15) +n +\d+ \| with wrist +([\d.]+)', l)
        if m and blk: out[blk][m.group(1)] = float(m.group(2))
    return out
for n in sys.argv[1:]:
    D = RR + 'kin_p01L4ihgH136WM%s_left_g3/' % n
    ev = sorted(int(d[5:]) for d in os.listdir(D) if re.match(r'eval_\d+$', d) and os.path.exists(D + d + '/summary_quick.txt'))
    print('== %s' % n)
    for e in ev:
        s = summ(D + 'eval_%d/summary_quick.txt' % e)
        f = lambda b: '%5.1f (%5.1f) [%s] t18 %5.1f t10-15 %5.1f' % (s[b]['all'], s[b]['pose'], ' '.join('%5.1f' % s[b].get(k, -1) for k in KS), s[b].get('take 18 g2p', -1), s[b].get('takes 10-15', -1)) if b in s else 'n/a'
        print('%11d | nom %s | dr %s' % (e, f('nom'), f('dr')))
