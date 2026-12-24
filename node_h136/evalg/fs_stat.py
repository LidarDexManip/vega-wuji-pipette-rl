"""fs_stat.py NAME:PID [NAME:PID ...] : one line per run (short name after H136WM) - alive, steps, speed, training success, and the newest finished quick evaluation
(nominal | randomised: all, the six categories with wrist, take 18, takes 10-15). Used by the local watcher of the from-scratch runs."""
import json, os, re, sys, subprocess
RR = '/data/jren313/vega-wuji-pipette-rl/tracker/runs/'
def summ(p):
    out = {}; blk = None
    for l in open(p):
        m = re.match(r'(nom|dr)\.npz worlds +\d+ \| ALL with wrist +([\d.]+) \| pose only +([\d.]+)', l)
        if m: blk = m.group(1); out[blk] = {'all': float(m.group(2)), 'pose': float(m.group(3))}; continue
        m = re.match(r' +(slide_up|slide_down|rot_ccw|rot_cw|to_grasp|to_pinch|take 18 g2p|takes 10-15) +n +\d+ \| with wrist +([\d.]+)', l)
        if m and blk: out[blk][m.group(1)] = float(m.group(2))
    return out
for a in sys.argv[1:]:
    n, pid = (a.split(':')+[''])[:2]; D = RR+'kin_p01L4ihgH136WM%s_left_g3/' % n
    alive = int(bool(pid) and subprocess.run(['ps', '-p', pid], capture_output=True).returncode == 0)
    try: rows = [json.loads(l) for l in open(D+'progress.jsonl').readlines()[-12:]]
    except Exception: rows = []
    st = rows[-1]['env_steps'] if rows else 0; sp = (rows[-1]['env_steps']-rows[0]['env_steps'])/max(1e-9, rows[-1]['wall_s']-rows[0]['wall_s'])*3600 if len(rows) > 1 else 0
    ev = sorted(int(d[5:]) for d in os.listdir(D) if re.match(r'eval_\d+$', d) and os.path.exists(D+d+'/summary_quick.txt')) if os.path.isdir(D) else []
    line = '%s alive %d steps %.4g speed %.3g/h std %.3f voc %.2f done %s' % (n, alive, st, sp, rows[-1].get('action_std', 0) if rows else 0, rows[-1].get('voc_scale', 0) if rows else 0, open(D+'done.marker').read().strip()[:60] if os.path.exists(D+'done.marker') else '-')
    if ev:
        s = summ(D+'eval_%d/summary_quick.txt' % ev[-1]); ks = ('slide_up', 'slide_down', 'rot_ccw', 'rot_cw', 'to_grasp', 'to_pinch')
        f = lambda b: '%.1f [%s] t18 %.1f t10-15 %.1f min %.1f' % (s[b]['all'], ' '.join('%.1f' % s[b].get(k, -1) for k in ks), s[b].get('take 18 g2p', -1), s[b].get('takes 10-15', -1), min(s[b].get(k, -1) for k in ks)) if b in s else 'n/a'
        line += ' | EVAL %d nom %s | dr %s | evals %d' % (ev[-1], f('nom'), f('dr'), len(ev))
    else: line += ' | EVAL none'
    print(line)
