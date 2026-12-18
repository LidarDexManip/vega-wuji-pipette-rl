"""(12-10, user: "using the new beginning and final poses, and new reference trajectories, let's do a pure tracking RL version without AMP")
Batch the finger-gaiting references (skills/gait_ref.py) over the one-step thumb-opposite OH grip sets (fingertips on body / plunger).

  pick   per motion, ONE goal per start (all 261 starts: every height and roll), the goal value cycling through the set's values
         (vertical 10..30 mm, rotation 15..90 deg) so every value gets about the same share; a start without that value takes the next
  run    gait_ref.py per pair (o3 settings = the 12-10 main version: thumb + index re-place together, then push while middle / ring / little
         open 15 mm off the pipette, every link 9 mm, 0.35 s release), --no-physics, N worker processes; existing outputs are skipped
   python3 skills/gait_batch.py pick OUT_DIR [--per-start 1]            -> OUT_DIR/pairs.json
   python3 skills/gait_batch.py run OUT_DIR --jobs N [--part i/n]       -> OUT_DIR/<motion>/g<goal>.npz + .log"""
import argparse, json, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MOTIONS = dict(vdown='gvdownOH', vup='gvupOH', cw='grcwOH', ccw='grccwOH')
TASK = 'tasks/task_p01L4vtecG_left_take4'
O3 = ['--loose-mm', '15', '--loose-links-mm', '9', '--t-loose', '0.35', '--release', 'open', '--cycle', 'rp', '--carry', 'thumb,index', '--no-physics']

p = argparse.ArgumentParser(); p.add_argument('cmd', choices=['pick', 'run']); p.add_argument('out'); p.add_argument('--per-start', type=int, default=1)
p.add_argument('--jobs', type=int, default=8); p.add_argument('--part', default='0/1'); p.add_argument('--seed', type=int, default=0); A = p.parse_args()
out = Path(A.out); out.mkdir(parents=True, exist_ok=True)

if A.cmd == 'pick':
    rng = np.random.default_rng(A.seed); pairs = {}
    for mo, pre in MOTIONS.items():
        G = np.load(ROOT/f'skills/data/{pre}_full_goal.npz', allow_pickle=True); j, val = G['j'], G['value']; vals = np.unique(val); sel = []
        for s in np.unique(j):
            for r in range(A.per_start):
                for t in range(len(vals)):   # the value of this start's turn, else the next one it has
                    v = vals[(int(s)*A.per_start+r+t) % len(vals)]; ii = np.flatnonzero((j == s) & (val == v))
                    if len(ii): sel.append(int(rng.choice(ii))); break
        sel = sorted(set(sel)); pairs[mo] = sel
        print(mo, '%d pairs from %d starts' % (len(sel), len(np.unique(j[sel]))), {float(v): int((val[sel] == v).sum()) for v in vals})
    json.dump(dict(pairs=pairs, motions=MOTIONS, task=TASK, args=O3), open(out/'pairs.json', 'w'))
    sys.exit()

P = json.load(open(out/'pairs.json')); i, n = [int(x) for x in A.part.split('/')]
todo = [(mo, g) for mo in P['pairs'] for g in P['pairs'][mo]]; todo = todo[i::n]
todo = [(mo, g) for mo, g in todo if not (out/mo/f'g{g}.npz').exists()]
print('%d pairs to do (part %s), %d jobs' % (len(todo), A.part, A.jobs), flush=True)


def one(t):
    mo, g = t; (out/mo).mkdir(exist_ok=True); pre = MOTIONS[mo]
    cmd = [sys.executable, '-I', str(ROOT/'skills/gait_ref.py'), str(ROOT/TASK), str(ROOT/f'skills/data/{pre}_full_start.npz'), str(ROOT/f'skills/data/{pre}_full_goal.npz'), str(g),
           str(out/mo/f'g{g}.npz')]+O3
    with open(out/mo/f'g{g}.log', 'w') as f: r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env={**os.environ, 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'})
    return r.returncode


done = 0
with ThreadPoolExecutor(A.jobs) as ex:
    for rc in ex.map(one, todo):
        done += 1
        if done % 20 == 0 or rc: print('done %d / %d%s' % (done, len(todo), '' if not rc else ' (last rc %d)' % rc), flush=True)
print('finished', flush=True)
