"""(12-18) Grip state per frame of a finished take, and regrasp windows cut by it (user 12-18: "from pinch (all five fingertips are in contact
while the palm is hollow) to grasp (palm in contact with the pipette), and the reverse from grasp to pinch").
   P = pinch: all five Wuji distal links within TIP mm of the surface (ret_dual diag[:, 1:6]), the Wuji palm plate (diag[:, 11]) and the human
       palm (human_palm_gap_mm of the ret3 chunk files; fast-path retarget with --palm-ramp only) more than HOLLOW mm away
   G = grasp: the Wuji palm plate within PALM mm and the human palm within HPALM mm      . = neither (the change itself)
Without the human palm gap the Wuji conditions alone are used. Runs of one state split by <= 8 frames of '.' are merged.
   grip_states.py WORK a:b            the state runs over frames a..b
   grip_states.py WORK a:b --cuts     + one window per change, cut in the middle of each stable run (first / last window start / end at a / b),
                                      printed as build_refs.sh arguments p2g<k>:a:b (pinch -> grasp) / g2p<k>:a:b (grasp -> pinch)
12-17 take 18 (frames 53:1720): pinch human palm ~37 mm / Wuji 50 (free), grasp 0 +- 5 mm, changes 14-25 frames; 28 windows of 1.7-2.3 s."""
import sys, glob, numpy as np
TIP, HOLLOW, PALM, HPALM, MERGE = 1.5, 15., 1.0, 3.0, 9


def load(W):
    z = np.load(W+'/ret_dual.npz', allow_pickle=True); fr = z['frames']; idx = {f: i for i, f in enumerate(fr)}; hp = np.full(len(fr), np.nan)
    for f in glob.glob(W+'/ret3/*.npz'):
        c = np.load(f, allow_pickle=True)
        if 'human_palm_gap_mm' not in c.files: continue
        for k, ff in enumerate(c['frames']):
            if ff in idx: hp[idx[ff]] = c['human_palm_gap_mm'][k]
    d = z['diag']; assert d.shape[1] > 11, 'no palm plate gap in diag: not a fast-path (retarget2.py) retarget'
    return fr, hp, d[:, 1:6], d[:, 11]


def states(W):
    fr, hp, wt, wp = load(W); hum = not np.isnan(hp).all()
    P = (wt < TIP).all(1) & (wp > HOLLOW) & ((hp > HOLLOW) if hum else True); G = (wp < PALM) & ((hp < HPALM) if hum else True)
    return fr, np.where(P, 'P', np.where(G, 'G', '.')), hum


def runs(s, fr):
    out = []; i = 0
    while i < len(s):
        j = i
        while j+1 < len(s) and s[j+1] == s[i]: j += 1
        out.append((str(s[i]), int(fr[i]), int(fr[j]))); i = j+1
    return out


if __name__ == '__main__':
    W = sys.argv[1]; a, b = (int(v) for v in sys.argv[2].split(':')); fr, s, hum = states(W); m = (fr >= a) & (fr <= b)
    M = []
    for r in (r for r in runs(s[m], fr[m]) if r[0] != '.'):
        if M and M[-1][0] == r[0] and r[1]-M[-1][2] <= MERGE: M[-1] = (r[0], M[-1][1], r[2])
        else: M.append(r)
    print('human palm gap:', 'used' if hum else 'not in the ret3 files, Wuji hand only'); print('runs', ' '.join('%s%d-%d' % r for r in M))
    if '--cuts' in sys.argv:
        st = dict(zip(fr.tolist(), s.tolist()))
        def mid(r):   # the middle of the longest pure stretch of a (merged) run
            best = max((x for x in runs(s[(fr >= r[1]) & (fr <= r[2])], fr[(fr >= r[1]) & (fr <= r[2])]) if x[0] == r[0]), key=lambda x: x[2]-x[1]); return (best[1]+best[2])//2
        cut = [a] + [mid(r) for r in M[1:-1]] + [b]; k = {'P': 0, 'G': 0}; out = []
        for i in range(len(M)-1):
            src = M[i][0]; k[src] += 1; out.append('%s%d:%d:%d' % ('p2g' if src == 'P' else 'g2p', k[src], cut[i], cut[i+1]))
            print('%-14s %.1f s  %s -> %s' % (out[-1], (cut[i+1]-cut[i])/30., st.get(cut[i], '?'), st.get(cut[i+1], '?')))
        print(' '.join(out))
