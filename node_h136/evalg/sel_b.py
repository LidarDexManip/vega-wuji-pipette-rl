"""sel.py REC_NOM REC_DR : per category, the clip with the most successful worlds (nominal + randomized, ties -> nominal) among clips moving >= the
category median, and its first successful NOMINAL world -> prints JSON {cat: [clip, world, label]} (same rule as h136/pick.py, no files written)"""
import sys, json, numpy as np
S = '/tmp/claude-3343958/-home-jren313-Projects-vega-wuji-pipette-rl/f47185de-7c63-463e-8aba-92f253e8bcc7/scratchpad'
G = np.load('/home/jren313/Projects/vega-wuji-pipette-rl/skills/data/video_h136b_goal.npz', allow_pickle=True); cls = np.array([str(x) for x in G['cls']])
labels = json.load(open(S+'/vtrack/data.json'))['h136_labels']
Zn, Zd = (np.load(f, allow_pickle=True) for f in sys.argv[1:3]); out = {}
for cat in ['slide_up', 'slide_down', 'rot_ccw', 'rot_cw', 'to_grasp', 'to_pinch']:
    gs = np.flatnonzero(cls == cat); v = np.abs(G['value'][gs]); big = gs[v >= np.median(v)]
    if any(Zn['ok'][Zn['pick'] == g].any() for g in big): gs = big
    gs = [g for g in gs if Zn['ok'][Zn['pick'] == g].any()]
    sc = [(int(Zn['ok'][Zn['pick'] == g].sum()), int(Zd['ok'][Zd['pick'] == g].sum()), int(g)) for g in gs]
    if not sc:   # (12-23) no successful nominal world in the category: the world that ends closest to the goal (held ones first)
        ix = np.flatnonzero(np.isin(Zn['pick'], np.flatnonzero(cls == cat))); T = len(Zn['rel_mm']); i = np.clip(np.minimum(Zn['first'][ix].astype(int), T)-1, 0, None)
        e = Zn['rel_mm'][i, ix]/6.+Zn['rel_deg'][i, ix]/10.+1e3*(~Zn['held'][ix].astype(bool)); w = int(ix[np.argmin(e)]); g = int(Zn['pick'][w])
        out[cat] = [g, w, labels[g]+' - no success in this category, closest world', 0, int(Zd['ok'][Zd['pick'] == g].sum()), int((Zn['pick'] == g).sum()), float(G['value'][g])]; continue
    a, b, g = max(sc, key=lambda x: (x[0]+x[1], x[0])); ix = np.flatnonzero(Zn['pick'] == g); w = int(ix[Zn['ok'][ix]][0])
    out[cat] = [g, w, labels[g], a, b, int(ix.size), float(G['value'][g])]
print(json.dumps(out))
