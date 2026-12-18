"""(12-17) world-model line, dev: a FIXED policy (checkpoint) rolls the real env; the model learns online from it. Per iteration (24 steps):
held-out open-loop errors of the model on the new data, fit losses; every --cl iterations a closed-loop comparison: the model rolled K x 24
steps from clones of the real worlds vs the real env's own next K x 24 steps (same policy, same start states).
  .venv-rl-head/bin/python -I skills/wmd/dev_fit.py CONFIG CKPT --envs 16384 --its 200 [--voc 0.5] [--cl 20 --clk 8] [--save WM.pt]"""
import argparse, json, sys, time
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); from wmd.build import build; from wmd import hook as HK
p = argparse.ArgumentParser(); p.add_argument('config'); p.add_argument('ckpt'); p.add_argument('--envs', type=int, default=1024); p.add_argument('--its', type=int, default=50); p.add_argument('--voc', type=float)
p.add_argument('--cl', type=int, default=0); p.add_argument('--clk', type=int, default=8); p.add_argument('--save'); p.add_argument('--load'); p.add_argument('--wm', default='{}'); p.add_argument('--ckpts', nargs='*', help='further checkpoints, switched every --switch iterations')
p.add_argument('--switch', type=int, default=0); a = p.parse_args()
Z = build(a.config, num_envs=a.envs, ckpt=a.ckpt, voc=a.voc); e, h, venv, alg = Z.env, Z.B, Z.venv, Z.runner.alg
if a.voc: e.set_voc(a.voc)
h.stab_on = True; h.stab_its = 150
D = HK.Dyna(e, h, venv, alg, json.loads(a.wm))
if a.load: D.load_state_dict(torch.load(a.load, map_location=e.device, weights_only=False))
obs = venv.get_observations(); cks = [a.ckpt]+list(a.ckpts or [])
def real_iter(n):
    global obs
    rs = 0.; e.pop_stats(); c0 = h.cst.clone()
    with torch.inference_mode():
        for _ in range(n): act = alg.act(obs); obs, rew, dones, ex = venv.step(act); rs += float(rew.mean())
    alg.storage.clear(); c1 = h.cst-c0; ep = float(c1[:, 0].sum())
    return rs/n, ep, float(c1[:, 1].sum())/max(ep, 1.), float(c1[:, 2].sum())/max(ep, 1.)
for it in range(a.its):
    if a.switch and it and it % a.switch == 0: ck = cks[(it//a.switch) % len(cks)]; Z.runner.load(ck, map_location=e.device); print('policy ->', ck, flush=True)
    t0 = time.time(); r, ep, held, succ = real_iter(24); t1 = time.time(); m = D.learn()
    row = dict(it=it, real_rew=round(r, 4), t_real=round(t1-t0, 2), **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()})
    if a.cl and it and it % a.cl == 0:
        mi, _ = D.imagine(a.clk, update=False); D.vsteps = 0; r2, ep2, held2, succ2 = real_iter(24*a.clk); D.seq = D.seq[-24:]
        row.update(cl_model_rew=round(mi['wm_imag_rew'], 4), cl_real_rew=round(r2, 4), cl_model_eps=mi['wm_imag_eps'], cl_real_eps=ep2, cl_model_held=round(mi['wm_imag_held'], 3), cl_real_held=round(held2, 3),
                   cl_model_succ=round(mi['wm_imag_succ'], 3), cl_real_succ=round(succ2, 3), t_imag=round(mi['wm_t_imag'], 2))
    print(json.dumps(row), flush=True)
if a.save: torch.save(D.state_dict(), a.save); print('saved', a.save)
