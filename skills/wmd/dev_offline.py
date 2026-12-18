"""(12-17) world-model line, dev: offline fit of the model on a dev_collect dataset; held-out one-step errors and 24-step open-loop errors.
  .venv-rl-head/bin/python -I skills/wmd/dev_offline.py DATA.pt --steps 20000 --bs 16384 --width 1024 --depth 4 --lr 3e-4 [--tag NAME]"""
import argparse, json, sys, time
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); from wmd import wm as WMm, core as CO
p = argparse.ArgumentParser(); p.add_argument('data'); p.add_argument('--steps', type=int, default=20000); p.add_argument('--bs', type=int, default=16384); p.add_argument('--width', type=int, default=1024); p.add_argument('--depth', type=int, default=4)
p.add_argument('--lr', type=float, default=3e-4); p.add_argument('--every', type=int, default=2000); p.add_argument('--tag', default=''); p.add_argument('--n', type=int, default=0, help='use only the first n rows'); p.add_argument('--cos', action='store_true'); p.add_argument('--save'); p.add_argument('--no-geo', action='store_true'); a = p.parse_args()
dev = 'cuda:0'; D = torch.load(a.data, map_location='cpu', weights_only=False); T = CO.to_dev(D['T'], dev); n = a.n or len(D['X']); buf = WMm.Buffer(n, dev, nc=T.nrh); buf.X[:] = D['X'][:n].to(dev); buf.Y[:] = D['Y'][:n].to(dev); buf.C[:] = D['C'][:n].to(dev); buf.V[:] = D['V'][:n].to(dev); buf.n = n; hasA = 'A' in D
if hasA: buf.A[:] = D['A'][:n].to(dev)
seq = [[{k: ({kk: vv.to(dev) for kk, vv in v.items()} if isinstance(v, dict) else v.to(dev)) for k, v in tr.items()} for tr in s] for s in D['seq']]; P = CO.Port(T)
hx = torch.cat([tr['X'] for s in seq for tr in s]); hy = torch.cat([tr['Y'] for s in seq for tr in s]); hc = torch.cat([tr['cur'] for s in seq for tr in s]); hv = torch.cat([tr['v3'] for s in seq for tr in s]); ha = torch.cat([tr['ra'] for s in seq for tr in s]) if hasA else torch.zeros_like(hv); ok = torch.isfinite(hx).all(1) & torch.isfinite(hy).all(1) & (hy.abs().amax(1) < 1e3); hx, hy, hc, hv, ha = hx[ok], hy[ok], hc[ok], hv[ok], ha[ok]
wm = WMm.WM(nc=T.nrh, width=a.width, depth=a.depth, hk=None if a.no_geo else T.hk).to(dev); opt = torch.optim.AdamW(wm.parameters(), lr=a.lr, weight_decay=0.); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps, eta_min=a.lr*.05) if a.cos else None
print('data', n, 'held-out', len(hx), 'seqs', len(seq), 'params %.1fM' % (sum(p_.numel() for p_ in wm.parameters())/1e6), flush=True); t0 = time.time(); done = 0
while done < a.steps:
    wm.train()
    for _ in range(a.every):
        X, Y, C, V, A = buf.sample(a.bs); wm.centre(X); l, m = wm.loss(X, Y, C, V, A, stats=(_ == a.every-1)); opt.zero_grad(set_to_none=True); l.backward(); torch.nn.utils.clip_grad_norm_(wm.parameters(), 10.); opt.step()
        if sched: sched.step()
    done += a.every; wm.eval()
    with torch.no_grad():
        mm = {}
        for i in range(0, len(hx), 262144):
            _, m_ = wm.loss(hx[i:i+262144], hy[i:i+262144], hc[i:i+262144], hv[i:i+262144], ha[i:i+262144]); w_ = len(hx[i:i+262144])/len(hx)
            for k, v in m_.items(): mm[k] = mm.get(k, 0.)+v*w_
        ol = {}
        for s in seq:
            o = WMm.open_loop(P, wm, s, D['ssc'], use_ra=hasA)
            for k, v in o.items(): ol[k] = ol.get(k, 0.)+v/len(seq)
    print(json.dumps(dict(tag=a.tag, steps=done, t=round(time.time()-t0), train_dLp=round(m['nmse_dLp'], 4), **{k: round(v, 4) for k, v in mm.items()}, **{k: round(v, 3) for k, v in ol.items() if k.startswith(('ol24', 'ol8_mm_p50', 'ol8_deg_p50', 'ol1_mm_p50', 'ol_rew'))})), flush=True)
    print('   terms (24-step sums, model / real):', '  '.join('%s %.3f / %.3f' % (k[4:-6], ol[k], ol[k[:-6]+'_real']) for k in ol if k.startswith('olt_') and k.endswith('_model')), flush=True)
if a.save: torch.save(wm.state_dict(), a.save)
