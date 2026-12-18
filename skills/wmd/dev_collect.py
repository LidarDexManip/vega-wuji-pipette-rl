"""(12-17) world-model line, dev: a dataset of real transitions for offline model experiments. Policies = the given checkpoints in turn
(--switch iterations each), assist level per checkpoint (--vocs). Saves the buffer (X, Y, contact flags, hull volume), the port tables
and held-out sequences (24 consecutive steps of --seq-envs worlds, every --seq-every iterations; not in the buffer).
  .venv-rl-head/bin/python -I skills/wmd/dev_collect.py CONFIG OUT.pt --ckpts A.pt B.pt --vocs 0 0.5 --envs 16384 --its 40 --switch 10"""
import argparse, json, sys, time
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); from wmd.build import build; from wmd import hook as HK, wm as WMm, core as CO
p = argparse.ArgumentParser(); p.add_argument('config'); p.add_argument('out'); p.add_argument('--ckpts', nargs='+'); p.add_argument('--vocs', nargs='*', type=float); p.add_argument('--envs', type=int, default=16384)
p.add_argument('--its', type=int, default=40); p.add_argument('--switch', type=int, default=10); p.add_argument('--seq-every', type=int, default=5); p.add_argument('--seq-envs', type=int, default=4096); p.add_argument('--cap', type=int, default=16_000_000); a = p.parse_args()
vocs = a.vocs or [0.]*len(a.ckpts); Z = build(a.config, num_envs=a.envs, ckpt=a.ckpts[0], voc=vocs[0]); e, h, venv, alg = Z.env, Z.B, Z.venv, Z.runner.alg; e.set_voc(vocs[0])
h.stab_on = True; h.stab_its = 150; cap = HK.Capture(e, h, venv); buf = WMm.Buffer(a.cap, e.device, nc=cap.T.nrh); seq = []; cur = []; cap.listeners.append(lambda tr: cur.append(tr)); obs = venv.get_observations(); t0 = time.time()
for it in range(a.its):
    if it and it % a.switch == 0: j = (it//a.switch) % len(a.ckpts); Z.runner.load(a.ckpts[j], map_location=e.device); e.set_voc(vocs[j]); print('policy ->', a.ckpts[j], 'voc', vocs[j], flush=True)
    with torch.inference_mode():
        for _ in range(24): act = alg.act(obs); obs, rew, dones, ex = venv.step(act)
    alg.storage.clear()
    if it % a.seq_every == a.seq_every-1:   # held out
        n = a.seq_envs; seq.append([dict(S0={k: v[:n].clone() for k, v in tr['S0'].items()}, S1={k: v[:n].clone() for k, v in tr['S1'].items()}, **{k: tr[k][:n].clone() for k in ('a', 'push', 'done', 'rew', 'X', 'Y', 'cur', 'cur0', 'v3', 'ra')}) for tr in cur])
        for tr in cur: buf.add(tr['X'][n:], tr['Y'][n:], tr['cur'][n:], tr['v3'][n:], tr['ra'][n:])
    else:
        for tr in cur: buf.add(tr['X'], tr['Y'], tr['cur'], tr['v3'], tr['ra'])
    cur.clear(); print(it, 'buf', buf.n, 'seq', len(seq), round(time.time()-t0), 's', flush=True)
n = buf.n; torch.save(dict(X=buf.X[:n].cpu(), Y=buf.Y[:n].cpu(), C=buf.C[:n].cpu(), V=buf.V[:n].cpu(), A=buf.A[:n].cpu(), seq=[[{k: ({kk: vv.cpu() for kk, vv in v.items()} if isinstance(v, dict) else v.cpu()) for k, v in tr.items()} for tr in s] for s in seq], T=cap.T, ssc=h.stab_scale()), a.out)
print('saved', a.out, n)
