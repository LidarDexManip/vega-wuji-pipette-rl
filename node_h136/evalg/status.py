"""status.py RUN[:PID] ... : one block per run - steps, speed, per-class training success (mean of the last 9 real iterations), the gate, the new terms, and per-member
training success of the grasp-to-pinch groups from the failure-rate sampler's own counts (b2_latest.json, saved every 5 min)."""
import json, sys, subprocess, os
import numpy as np
RR = '/data/jren313/vega-wuji-pipette-rl/'; ks = ('slide_up', 'slide_down', 'rot_ccw', 'rot_cw', 'to_grasp', 'to_pinch')
def grp(l):
    t = [t_ for t_ in range(10, 16) if 't%d_grasp_to_pinch' % t_ in l]
    if 't18_grasp_to_pinch' in l: return 't18'
    if not t: return None
    if '@' not in l: return 'start'
    k = int(l.split('@')[1]); return 'early' if k <= 63 else 'late'   # <= 0.75 s of motion / later
for a in sys.argv[1:]:
    run, pid = (a.split(':')+[''])[:2]; D = RR+'tracker/runs/kin_p01L4ihgH136WM%s_left_g3/' % run
    lab = [str(x) for x in np.load(RR+json.load(open(RR+'tracker/configs/kin_p01L4ihgH136WM%s_left_g3.json' % run))['ihg']['ref'], allow_pickle=True)['labels']]; G = [grp(l) for l in lab]
    try: L = [json.loads(l) for l in open(D+'progress.jsonl')]
    except Exception as e: print(run, 'no progress yet'); continue
    if not L: print(run, 'no progress yet'); continue
    d = L[-1]; alive = pid and subprocess.run(['ps', '-p', pid], capture_output=True).returncode == 0
    def avg(k, n=9):
        v = [l.get(k) for l in L[-n:] if isinstance(l.get(k), (int, float))]; return sum(v)/len(v) if v else float('nan')
    a0 = L[max(0, len(L)-30)]; r = (d['env_steps']-a0['env_steps'])/max(d['wall_s']-a0['wall_s'], 1)
    tb = subprocess.run('grep -c Traceback '+D+'train.log', shell=True, capture_output=True, text=True).stdout.strip()
    print('%s %s | steps %.4g | %.0f steps/s | train success: %s | gate rate %.2f extra %.2f | tip %.1f mm side %.1f mm | value loss %.2f | tracebacks %s' % (run, ('alive' if alive else 'ENDED') if pid else '', d['env_steps'], r,
          ' '.join('%s %.0f' % (k[:7], 100*avg('ihg_succ_'+k)) for k in ks), avg('ihg_gate_rate'), avg('ihg_gate_rate_extra'), avg('ihg_spec_tipo_mm'), avg('ihg_spec_side_mm'), avg('value'), tb))
    try:
        b = json.load(open(D+'b2_latest.json'))['adapt']; N, K = np.array(b['N']), np.array(b['K']); o = []; N, K = [np.concatenate([x, np.zeros(len(lab)-len(x))]) for x in (N, K)]
        for g_ in ('start', 'early', 'late', 't18'):
            m = np.array([x == g_ for x in G]); o.append('%s %.0f%% (%d eps)' % (g_, 100*K[m].sum()/max(N[m].sum(), 1), N[m].sum()))
        s = (K+1)/(N+2); print('      to_pinch by group (sampler counts): '+' | '.join(o)+' | share of worlds to_pinch %.2f' % avg('ihg_adapt_share_to_pinch'))
    except Exception as e: print('      (no sampler counts yet)')
