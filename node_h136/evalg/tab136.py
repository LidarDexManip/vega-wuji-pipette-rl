"""tab136.py NOM.npz DR.npz : per category success of a 136-clip evaluation record (with wrist = the eval's ok; pose only = held + final pipette error within the recorded tolerances)"""
import sys, numpy as np
G = np.load('/data/jren313/vega-wuji-pipette-rl/skills/data/video_h136b_goal.npz', allow_pickle=True); R = np.load('/data/jren313/vega-wuji-pipette-rl/skills/data/video_h136b_ref.npz', allow_pickle=True)
cls = np.array([str(x) for x in G['cls']]); lab = [str(x) for x in R['labels']]; CATS = ['slide_up', 'slide_down', 'rot_ccw', 'rot_cw', 'to_grasp', 'to_pinch']
t1015 = np.array([any('t%d_grasp_to_pinch' % t in l for t in range(10, 16)) for l in lab]); t18 = np.array(['t18_grasp_to_pinch' in l for l in lab])
for f in sys.argv[1:]:
    Z = np.load(f, allow_pickle=True); p = Z['pick']; ok = Z['ok'].astype(bool); h = Z['held'].astype(bool); T = len(Z['rel_mm']); i = np.clip(np.minimum(Z['first'].astype(int), T)-1, 0, None); a = np.arange(len(p))
    tm, td = (Z['tol_mm'], Z['tol_deg']) if 'tol_mm' in Z.files else (6., 10.)   # records of the older eval script: the unified 6 mm / 10 deg
    pose = h & (Z['rel_mm'][i, a] < tm) & (Z['rel_deg'][i, a] < td); c = cls[p]
    print('%s worlds %d | ALL with wrist %.1f | pose only %.1f | held %.1f' % (f.split('/')[-1], len(p), 100*ok.mean(), 100*pose.mean(), 100*h.mean()))
    for k in CATS: s = c == k; print('   %-10s n %4d | with wrist %5.1f | pose only %5.1f' % (k, s.sum(), 100*ok[s].mean(), 100*pose[s].mean()))
    for nm, m in (('take 18 g2p', t18), ('takes 10-15', t1015)): s = m[p]; print('   %-11s n %4d | with wrist %5.1f | pose only %5.1f' % (nm, s.sum(), 100*ok[s].mean(), 100*pose[s].mean()))
    per = [(g, int(ok[p == g].sum()), int((p == g).sum())) for g in range(len(cls)) if (p == g).any()]
    print('   clips at full %d | at zero %d | below 75 %%: %s' % (sum(a_ == n_ for _, a_, n_ in per), sum(a_ == 0 for _, a_, n_ in per), ' '.join('%d:%d' % (g, a_) for g, a_, n_ in per if a_ < .75*n_)))
