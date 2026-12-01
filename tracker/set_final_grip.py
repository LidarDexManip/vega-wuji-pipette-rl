"""(11-17) Give a pickup task a new FINAL right-hand grip (e.g. one tuned on the real robot): copy the task, optionally extend the episode by
holding its last frame, and blend the right-finger commands (controls and ctrl_sim) from the task's own commands to the given ones over a
window, holding them to the end. Only the commands change; the reference states (qpos_ref ...) of the new frames are copies of the last one, so
run rl/ref_from_rollout.py on the result (zero knots) to make qpos_ref the physical rollout of the new commands, then
tracker/build_kin_contact_ref.py and rl/audit_starts.py.
   set_final_grip.py SRC_TASK DST_TASK GRIP.csv [--extend-s 1.0] [--blend 7.25 8.25]
GRIP.csv: columns joint (actuator name, r_*), command_rad (the first two columns are used)."""
import argparse, json, shutil
from pathlib import Path
import numpy as np

p = argparse.ArgumentParser(); p.add_argument('src', type=Path); p.add_argument('dst', type=Path); p.add_argument('grip', type=Path)
p.add_argument('--extend-s', type=float, default=1.); p.add_argument('--blend', type=float, nargs=2, default=[7.25, 8.25]); a = p.parse_args()
if a.dst.exists(): shutil.rmtree(a.dst)
shutil.copytree(a.src, a.dst)
r = dict(np.load(a.src/'reference.npz')); nfr = len(r['timestamps']); rows = len(r['ctrl_sim']); per = (rows)//(nfr-1); E = int(round(a.extend_s*100))
assert rows == (nfr-1)*per, (rows, nfr, per)
an = [str(x) for x in r['actuator_names']]
G = {l.split(',')[0]: float(l.split(',')[1]) for l in a.grip.read_text().strip().splitlines()[1:]}
cols = [an.index(n) for n in G]; gv = np.array([G[n] for n in G])
assert all(n.startswith('r_') for n in G) and len(G) == 20, sorted(G)


def ext(v, n, step=None, zero=False):
    if zero: tail = np.zeros((n,)+v.shape[1:], v.dtype)
    elif step is not None: tail = (v[-1]+step*np.arange(1, n+1)).astype(v.dtype)
    else: tail = np.repeat(v[-1:], n, 0)
    return np.concatenate([v, tail], 0)


for k, v in list(r.items()):
    if not isinstance(v, np.ndarray) or v.ndim == 0: continue
    if v.shape[0] == nfr:
        r[k] = ext(v, E, step=.01) if k in ('timestamps', 'demo_time') else ext(v, E, zero=(k == 'qvel_ref'))
    elif v.shape[0] == rows:
        r[k] = ext(v, E*per, step=float(r['sim_dt'])) if k == 'sim_times' else ext(v, E*per)
nf2 = nfr+E; t0, t1 = [int(round(x*100)) for x in a.blend]


def sm(f):   # smoothstep weight of the new grip at frame f
    x = np.clip((np.asarray(f, float)-t0)/max(1, t1-t0), 0, 1); return x*x*(3-2*x)


s_f = sm(np.arange(nf2))[:, None]; r['controls'][:, cols] = (1-s_f)*r['controls'][:, cols]+s_f*gv[None]
s_r = sm(np.arange(len(r['ctrl_sim']))/per)[:, None]; r['ctrl_sim'][:, cols] = (1-s_r)*r['ctrl_sim'][:, cols]+s_r*gv[None]
np.savez_compressed(a.dst/'reference.npz', **r)
w = dict(np.load(a.src/'wrist_targets.npz'))
for k, v in list(w.items()):
    if isinstance(v, np.ndarray) and v.ndim and v.shape[0] == nfr: w[k] = ext(v, E, step=.01) if k in ('t', 'demo_time') else ext(v, E)
np.savez_compressed(a.dst/'wrist_targets.npz', **w)
if (a.src/'contact_ref.npz').exists():
    c = dict(np.load(a.src/'contact_ref.npz', allow_pickle=True))
    for k, v in list(c.items()):
        if isinstance(v, np.ndarray) and v.ndim and v.shape[0] == nfr: c[k] = ext(v, E)
    np.savez_compressed(a.dst/'contact_ref.npz', **c)
tj = json.loads((a.src/'task.json').read_text()); tj['frames_100hz'] = nf2; tj['ctrl_rows'] = len(r['ctrl_sim']); tj['window_ref_s'] = [0., round((nf2-1)*.01, 2)]
tj['final_grip'] = {'from': str(a.src), 'grip_csv': str(a.grip), 'extend_s': a.extend_s, 'blend_s': a.blend, 'commands': G,
                    'note': '(11-17) right-finger commands blended (smoothstep) to the given grip; regenerate qpos_ref with rl/ref_from_rollout.py'}
(a.dst/'task.json').write_text(json.dumps(tj, indent=1, default=float)+'\n')
print(f'{a.dst}: {nfr} -> {nf2} frames, ctrl rows {rows} -> {len(r["ctrl_sim"])}; grip blended over frames {t0}-{t1}')
