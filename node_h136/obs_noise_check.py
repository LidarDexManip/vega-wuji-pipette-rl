"""obs_noise_check.py CFG N OLD_IHG_SPEC : checks of obs_noise.ref_obj / wrist_mm / wrist_deg (12-23), on a small real env after 40 steps
 1. switch off: Spec.observe of the edited file == the file before the edit (same seed), bit for bit; also the port, switch off
 2. switch on: only the wrist-target and relation-error columns of the actor change; the critic does not; sizes of the change; the actor's
    own blocks agree with each other (noisy pipette estimate x relation error = reference relation)
 3. switch on: the world-model port (wmd.core.Port.observe, noise=True) == Spec.observe with the same seed; each key alone runs"""
import sys, math, importlib.machinery, importlib.util, torch
sys.path.insert(0, 'skills'); from wmd.build import build; from wmd import core as CO
cfg, N, OLD = sys.argv[1], int(sys.argv[2]), sys.argv[3]
Z = build(cfg, num_envs=N, voc=0.); e, h, venv, alg = Z.env, Z.B, Z.venv, Z.runner.alg; sp = h.spec; import vega_extras as X
ld = importlib.machinery.SourceFileLoader('ihg_spec_old', OLD); M = importlib.util.module_from_spec(importlib.util.spec_from_loader('ihg_spec_old', ld)); ld.exec_module(M)


def r6(x):   # 6D -> rotation matrix
    a, b = x[:, :3], x[:, 3:]; a = a/a.norm(dim=-1, keepdim=True); b = b-(a*b).sum(-1, keepdim=True)*a; b = b/b.norm(dim=-1, keepdim=True); return torch.stack([a, b, torch.cross(a, b, dim=-1)], -1)


def run(fn, seed): torch.manual_seed(seed); fn(); return e.obs_actor.clone(), e.obs_critic.clone()


with torch.inference_mode():
    obs = venv.get_observations()
    for t in range(40): obs, rew, done, ex = venv.step(alg.act(obs))
    nz = sp.cfg['obs_noise']; print('obs_noise now:', nz, '| offsets', sp.off, '| worlds', N, '| reference index range', int(h.kc().min()), int(h.kc().max()))
    a0, c0 = run(sp.observe, 5); a1, c1 = run(lambda: M.Spec.observe(sp), 5); na = a0.shape[1]
    print('1. switch off, edited vs before the edit: actor max |diff| %.3g, critic %.3g, actor dim %d, critic dim %d' % ((a0-a1).abs().max(), (c0-c1).abs().max(), na, c0.shape[1]))
    T = CO.tables(e, h); P = CO.Port(T); S = CO.export(e, h); cur = X.contacts(e)[0][:, h.rh].clone()
    torch.manual_seed(5); b0, bc0 = P.observe(S, cur, noise=True); print('   port vs env, switch off: actor max |diff| %.3g, critic %.3g' % ((a0-b0).abs().max(), (c0-bc0).abs().max()))
    # ---- switch on
    nz.update(ref_obj=True, wrist_mm=2., wrist_deg=2.); a2, c2 = run(sp.observe, 5); d = a2-a0; ch = (d.abs().amax(0) > 0).cpu(); ex_ = torch.zeros(na, dtype=torch.bool)
    for i in range(len(sp.off)): ex_[73*i+49:73*i+58] = True; ex_[73*i+67:73*i+73] = True
    print('2. switch on: changed actor columns %d, expected %d, same set: %s | critic max |diff| %.3g' % (int(ch.sum()), int(ex_.sum()), bool((ch == ex_).all()), (c2-c0).abs().max()))
    for i, o in enumerate(sp.off):
        b = 73*i; wp = d[:, b+49:b+52]; Rw0, Rw2 = r6(a0[:, b+52:b+58]), r6(a2[:, b+52:b+58]); wr = CO.rotvec(Rw0.transpose(1, 2)@Rw2)
        dp = d[:, b+67:b+70]; Rd0, Rd2 = CO.rodrigues(a0[:, b+70:b+73]), CO.rodrigues(a2[:, b+70:b+73]); dr = CO.rotvec(Rd0.transpose(1, 2)@Rd2)
        f = lambda x, s: ' '.join('%.2f' % v for v in (x.std(0)*s).tolist())
        print('   offset %2d | wrist target: pos std per axis %s mm, rot %s deg | relation error: pos %s mm, rot %s deg' % (o, f(wp, 1e3), f(wr, 180/math.pi), f(dp, 1e3), f(dr, 180/math.pi)))
    for nm, a in (('off', a0), ('on', a2)):   # the actor's own blocks: (noisy pipette estimate) x (relation error) vs the reference relation
        pn, Rn = a[:, 391:394], r6(a[:, 394:400]); ep = er = 0.
        for i in range(len(sp.off)):
            b = 73*i; pr, Rr = a[:, b+58:b+61], r6(a[:, b+61:b+67]); pd, Rd = a[:, b+67:b+70], CO.rodrigues(a[:, b+70:b+73])
            ep = max(ep, float(((pn+(Rn@pd[..., None])[..., 0])-pr).norm(dim=-1).mean())); er = max(er, float(CO.ang(Rn@Rd, Rr).mean()))
        print('   switch %-3s: estimate x error vs reference relation: mean mismatch %.3f mm, %.3f deg' % (nm, ep*1e3, math.degrees(er)))
    T = CO.tables(e, h); P = CO.Port(T); torch.manual_seed(5); b2, bc2 = P.observe(S, cur, noise=True)
    print('3. port vs env, switch on: actor max |diff| %.3g, critic %.3g | port noise table' % ((a2-b2).abs().max(), (c2-bc2).abs().max()), {k: T.nz[k] for k in ('ref_obj', 'wrist_mm', 'wrist_deg', 'obj_mm', 'obj_deg')})
    for kw in (dict(ref_obj=True, wrist_mm=0., wrist_deg=0.), dict(ref_obj=False, wrist_mm=2., wrist_deg=2.), dict(ref_obj=False, wrist_mm=0., wrist_deg=0.)):
        nz.update(kw); a3, c3 = run(sp.observe, 5); T = CO.tables(e, h); P = CO.Port(T); torch.manual_seed(5); b3, _ = P.observe(S, cur, noise=True); ch3 = (a3-a0).abs().amax(0) > 0
        print('   %s: changed columns %d | port vs env %.3g | finite %s' % (kw, int(ch3.sum()), (a3-b3).abs().max(), bool(torch.isfinite(a3).all())))
    obs, rew, done, ex = venv.step(alg.act(venv.get_observations())); print('a real step with the switch back off runs; obs finite:', bool(torch.isfinite(e.obs_actor).all()))
print('CHECK FINISHED')
