"""members.py RUN [RUN ...] : per-member training success of the takes 10-15 grasp-to-pinch members (the adaptive sampler's decayed counts in b2_latest.json), one row per take,
columns = start frame (compact: 'frame:success%'); the reference family is read from the run's config; + the frontier = the earliest start with >= 30 % (and >= 10 episodes)."""
import json, re, sys
import numpy as np
R = '/data/jren313/vega-wuji-pipette-rl/'
for run in sys.argv[1:]:
    D = R+'tracker/runs/kin_p01L4ihgH136WM%s_left_g3/' % run; C = json.load(open(R+'tracker/configs/kin_p01L4ihgH136WM%s_left_g3.json' % run))
    lab = [str(x) for x in np.load(R+C['ihg']['ref'], allow_pickle=True)['labels']]; S = json.load(open(D+'b2_latest.json')); A = S.get('adapt')
    N = np.array(A['N']); K = np.array(A['K']); st = json.loads(open(D+'progress.jsonl').readlines()[-1])['env_steps']
    if len(N) < len(lab): N = np.concatenate([N, np.zeros(len(lab)-len(N))]); K = np.concatenate([K, np.zeros(len(lab)-len(K))])
    print('== %s  %.4g steps | frame:success%% by start (decayed episodes >= 10 only; * = fewer)' % (run, st)); fr = []
    for t in range(10, 16):
        row = []
        for i, l in enumerate(lab):
            m = re.match(r'd1217t%d_grasp_to_pinch_\d+(@(\d+))?$' % t, l)
            if m: row.append((int(m.group(2) or 0), i))
        row = sorted(row); ok = [f for f, i in row if N[i] >= 10 and K[i]/N[i] >= .3]; fr.append('t%d %s' % (t, ('@%d' % min(ok)) if ok else '-'))
        print('  t%d: ' % t+' '.join('%d:%s' % (f, ('%.0f' % (100*K[i]/N[i])) if N[i] >= 10 else '*') for f, i in row)+' | worlds share %.3f' % 0 if False else '  t%d: ' % t+' '.join('%d:%s' % (f, ('%.0f' % (100*K[i]/N[i])) if N[i] >= 10 else '*') for f, i in row))
    i18 = [i for i, l in enumerate(lab) if 't18_grasp_to_pinch' in l and not l.endswith('+')]
    print('  t18 originals: '+' '.join('%.0f' % (100*K[i]/max(N[i], 1e-9)) for i in i18)+' | FRONTIER (earliest start >= 30 %): '+'  '.join(fr))
