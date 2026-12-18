"""(12-10, user: "rather than using pipette motion to decide if a segment is vertical up/down or rotate/cw/ccw, could you simply tell that from how
the finger moves. For all take, could you remove the first and last second of the take") -> skills/data/skill8f_labels_50hz.npz (same layout as
skill8h: lab per frame of skill4obj_series_50hz, all speed copies; names; meta; convention 'hand').
  vertical takes   up / down from the FINGERS only: logistic regression on finger features of 0.8 s windows (per-joint change, cross-correlation
                   lags between the fingers' flexion velocities, their spread; finger_dir.py: leave-one-take-out 93-95 %), fitted once on the windows
                   whose pipette motion is unambiguous (that is the only use of the pipette: which finger pattern is called up); every window
                   then labelled from its fingers (hop 0.1 s, frame = mean over the windows covering it), kept where p > 0.7 / < 0.3 and the fingers
                   are moving (summed |flexion velocity| above the take's 30th percentile), runs shorter than 0.3 s dropped
  grasp takes      unchanged (ungrasp / regrasp already come from the fingers' summed flexion change)
  rotate, flip     unchanged (pipette-based): the fingers do not separate cw from ccw (finger_rot.py)
  all takes        frames in the first and last second of the take -> -1 (no label), every speed copy
  speed copies     label(speed s, frame k) = label(speed 1, round(k s))
   (12-10) self-contained: python -I skills/label_fingers.py  (reads skills/data/skill4obj_series_50hz.npz + skill8h_labels_50hz.npz, writes skill8f_labels_50hz.npz)"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d, uniform_filter1d

ROOT = Path('/home/jren313/Projects/vega-wuji-pipette-rl')
Z = np.load(ROOT/'skills/data/skill4obj_series_50hz.npz', allow_pickle=True); LB = np.load(ROOT/'skills/data/skill8h_labels_50hz.npz', allow_pickle=True)
lab_all, LN = LB['lab'], [str(x) for x in LB['names']]
W = .8; HZ = 50; w = int(W*HZ); hop = int(.2*HZ); TRIM = HZ
G = [[0, 2, 3], [4, 6, 7], [8, 10, 11], [12, 14, 15], [16, 18, 19]]; PAIRS = [(a, b) for a in range(5) for b in range(a+1, 5)]


def feats(q):
    fl = np.stack([q[:, g].sum(1) for g in G], 1); v = np.gradient(gaussian_filter1d(fl, 1.5, axis=0, mode='nearest'), axis=0)*HZ
    net = q[-1]-q[0]; L = int(.3*HZ); lags = []
    for a, b in PAIRS:
        x, y = v[:, a]-v[:, a].mean(), v[:, b]-v[:, b].mean()
        cc = [np.dot(x[max(0, -k):len(x)-max(0, k)], y[max(0, k):len(y)-max(0, -k)]) for k in range(-L, L+1)]
        lags.append((int(np.argmax(cc))-L)/HZ)
    return np.r_[net, lags, v.std(0)]



class LR:   # L2 logistic regression (Newton / IRLS) on standardised features
    def __init__(s, lam=1.): s.lam = lam
    def fit(s, X, y):
        s.mu, s.sd = X.mean(0), X.std(0)+1e-9; A = np.c_[(X-s.mu)/s.sd, np.ones(len(X))]; w = np.zeros(A.shape[1]); R = s.lam*np.eye(A.shape[1]); R[-1, -1] = 0
        for _ in range(50):
            p = 1/(1+np.exp(-A@w)); g = A.T@(p-y)+R@w; H = (A*(p*(1-p))[:, None]).T@A+R; st = np.linalg.solve(H, g); w -= st
            if np.abs(st).max() < 1e-6: break
        s.w = w; return s
    def predict_proba(s, X): A = np.c_[(X-s.mu)/s.sd, np.ones(len(X))]; p = 1/(1+np.exp(-A@s.w)); return np.c_[1-p, p]

def feats2(q):   # + every joint's velocity lag against the thumb flexion and against the middle-finger flexion, every joint's velocity spread
    v = np.gradient(gaussian_filter1d(q, 1.5, axis=0, mode='nearest'), axis=0)*HZ; th = v[:, [0, 2, 3]].sum(1); mi = v[:, [8, 10, 11]].sum(1); L = int(.3*HZ); out = []
    for ref in (th, mi):
        r = ref-ref.mean()
        for j in range(20):
            x = v[:, j]-v[:, j].mean(); cc = [np.dot(x[max(0, -k):len(x)-max(0, k)], r[max(0, k):len(r)-max(0, -k)]) for k in range(-L, L+1)]; out.append((int(np.argmax(cc))-L)/HZ)
    return np.r_[feats(q), out, v.std(0)]

UP, DOWN = LN.index('up'), LN.index('down')
# 1) fit on the vertical windows whose pipette slide is trustworthy (pose usable throughout, |net| >= 6 mm, steady, no jump > 5 mm per step)
X, y = [], []
for i in np.flatnonzero((Z['speed'] == 1.0) & (Z['kind'] == 'vertical')):
    s0, n = int(Z['starts'][i]), int(Z['lens'][i]); q = Z['q'][s0:s0+n].astype(float); oL = Z['oL'][s0:s0+n].astype(float); om = Z['om'][s0:s0+n]
    sig = np.array([-(L_[:3, 2]@L_[:3, 3]) for L_ in oL])*1e3
    for a in range(TRIM, n-TRIM-w, hop):
        if not om[a:a+w].all(): continue
        d_ = np.diff(sig[a:a+w]); net = sig[a+w-1]-sig[a]
        if np.abs(d_).max() > 5. or abs(net) < 6. or abs(net) < .6*np.abs(d_).sum(): continue
        X.append(feats2(q[a:a+w])); y.append(0 if net > 0 else 1)   # + slide of the hand along the axis = up (hand convention)
clf = LR(2.).fit(np.array(X), np.array(y)); print('fitted on %d windows with a trustworthy slide (up %d, down %d)' % (len(y), y.count(0), y.count(1)))
# 2) speed-1 labels per take
new = lab_all.copy(); s1 = {}; stat = {}
for i in np.flatnonzero(Z['speed'] == 1.0):
    tk, kd = str(Z['take'][i]), str(Z['kind'][i]); s0, n = int(Z['starts'][i]), int(Z['lens'][i]); L = lab_all[s0:s0+n].copy()
    if kd == 'vertical':
        q = Z['q'][s0:s0+n].astype(float); fl = np.stack([q[:, g].sum(1) for g in G], 1); act = np.abs(np.gradient(fl, axis=0)).sum(1)*HZ
        acc = np.zeros(n); cnt = np.zeros(n); h2 = int(.1*HZ)
        for a in range(0, n-w, h2):
            p = clf.predict_proba(feats2(q[a:a+w])[None])[0, 1]; acc[a:a+w] += p; cnt[a:a+w] += 1
        p = np.where(cnt > 0, acc/np.maximum(cnt, 1), .5); moving = uniform_filter1d(act, w) > np.percentile(act, 30)
        L = np.full(n, -1, np.int8); L[(p < .3) & moving] = UP; L[(p > .7) & moving] = DOWN
        k = 0   # drop runs < 0.3 s
        while k < n:
            e = k
            while e+1 < n and L[e+1] == L[k]: e += 1
            if L[k] >= 0 and (e-k+1) < int(.3*HZ): L[k:e+1] = -1
            k = e+1
        old = lab_all[s0:s0+n]; both = (old >= 0) & (L >= 0) & np.isin(old, [UP, DOWN])
        stat[tk] = dict(up=(L == UP).sum()/HZ, down=(L == DOWN).sum()/HZ, agree=float((old[both] == L[both]).mean()) if both.any() else np.nan, old_up=(old == UP).sum()/HZ, old_down=(old == DOWN).sum()/HZ)
    L[:TRIM] = -1; L[-TRIM:] = -1; s1[tk] = L
# 3) every speed copy of the take
for i in range(len(Z['take'])):
    tk, sp = str(Z['take'][i]), float(Z['speed'][i]); s0, n = int(Z['starts'][i]), int(Z['lens'][i]); L1 = s1[tk]
    k1 = np.clip(np.round(np.arange(n)*sp).astype(int), 0, len(L1)-1); new[s0:s0+n] = L1[k1]
    trim = int(round(HZ/sp)); new[s0:s0+trim] = -1; new[s0+n-trim:s0+n] = -1
for tk, s_ in stat.items():
    print('  %-11s fingers: up %5.1f s down %5.1f s | pipette (old): up %5.1f s down %5.1f s | agree where both label %s' % (tk, s_['up'], s_['down'], s_['old_up'], s_['old_down'], '%.0f %%' % (100*s_['agree']) if s_['agree'] == s_['agree'] else '-'))
tot = lambda a, c: (a == c).sum()
sp1 = np.concatenate([np.arange(int(Z['starts'][i]), int(Z['starts'][i])+int(Z['lens'][i])) for i in np.flatnonzero(Z['speed'] == 1.0)])
print('speed-1 seconds per label, old -> new:', {nm: (round(tot(lab_all[sp1], c)/HZ, 1), round(tot(new[sp1], c)/HZ, 1)) for c, nm in enumerate(LN)})
meta = json.loads(str(LB['meta'])); meta.update(source='fingers for up / down (12-10, label_fingers.py: 95 finger features, fitted on the windows with a trustworthy slide, leave-one-take-out 91 %), skill8h otherwise', trim_s=1.0, base='skill8h_labels_50hz.npz',
                                              note='vertical up / down from the finger motion only (pipette used once to name the finger pattern); first and last second of every take unlabelled')
np.savez_compressed(ROOT/'skills/data/skill8f_labels_50hz.npz', lab=new, names=LB['names'], v_out=LB['v_out'], meta=json.dumps(meta)); print('wrote skills/data/skill8f_labels_50hz.npz')
