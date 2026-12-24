#!/usr/bin/env python3
"""stop_after_save.py RUN TRAIN_PID EVAL_PID : stop a training of mine cleanly.
1. stop its evaluator (process group EVAL_PID) if that group holds nothing but the bash loop and a sleep,
2. wait for the next write of runs/RUN/state.json (the last file of a save), then SIGTERM the trainer TRAIN_PID at once,
3. wait until it is gone and print the kept state.
Refuses when the command lines of the two pids are not the expected ones."""
import json, os, signal, subprocess, sys, time

run, tp, ep = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
D = f'/data/jren313/vega-wuji-pipette-rl/tracker/runs/{run}'


def cmd(p):
    try: return open(f'/proc/{p}/cmdline', 'rb').read().replace(b'\0', b' ').decode().strip()
    except OSError: return ''


def alive(p):
    try: os.kill(p, 0); return True
    except OSError: return False


ct, ce = cmd(tp), cmd(ep)
if 'train_tracker.py' not in ct or run.replace('_left_g3', '') not in ct: sys.exit(f'refuse: trainer pid {tp} is "{ct[:120]}"')
if ce and ('auto_eval2.sh' not in ce or run not in ce): sys.exit(f'refuse: evaluator pid {ep} is "{ce[:120]}"')

if ce:
    mem = subprocess.run(['ps', '-o', 'pid=,comm=', '-g', str(ep)], capture_output=True, text=True).stdout.split('\n')
    names = [m.split()[1] for m in mem if m.strip()]
    if all(n in ('bash', 'sleep') for n in names):
        os.killpg(ep, signal.SIGTERM); time.sleep(1.0); print('evaluator group stopped:', names, '-> alive now:', alive(ep), flush=True)
    else: print('evaluator is busy, left alone:', names, flush=True)
else: print('evaluator already gone', flush=True)

f = D+'/state.json'; m0 = os.path.getmtime(f); t0 = time.time()
while os.path.getmtime(f) == m0:
    if not alive(tp): sys.exit('trainer ended by itself')
    if time.time()-t0 > 900: sys.exit('no save within 15 min, nothing stopped')
    time.sleep(0.2)
time.sleep(1.0)   # state.json is written last, by os.replace; a second later the next rollout runs and nothing is being written
os.kill(tp, signal.SIGTERM); print(f'save seen after {time.time()-t0:.0f} s, SIGTERM sent to {tp}', flush=True)
for _ in range(300):
    if not alive(tp): break
    time.sleep(0.2)
print('trainer alive:', alive(tp), flush=True)
s = json.load(open(f))
print('kept state: env_steps', s['env_steps'], 'it', s['it'], 'status', s['status'], 'wall_h', round(s['wall_s']/3600, 2))
for n in ('state.json', 'latest.pt', 'ihg_latest.pt', 'wm_latest.pt', 'b2_latest.json'):
    p = os.path.join(D, n); print(' ', n, round(time.time()-os.path.getmtime(p)), 's old')
