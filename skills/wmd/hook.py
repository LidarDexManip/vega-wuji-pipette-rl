"""(12-17) world-model line: the trainer-side hook on the REAL env. Per real control step it captures what the world model learns from (state
before, the motor targets actually sent at the two arm ticks, the push wrench, the physical state right after the physics, contact flags,
contact-hull volume) and, in check mode, runs the torch port (core.Port) next to the real env and reports the largest differences."""
import torch
from . import core as CO


class Capture:
    def __init__(self, env, h, venv, check=False):
        import vega_extras as X, contact_volume as CV
        self.env, self.h, self.venv, self.X, self.CV = env, h, venv, X, CV; self.T = CO.tables(env, h); self.P = CO.Port(self.T); self.check = check; self.dev = env.device
        assert env.substep_hook is None; env.substep_hook = self._sub; self._acc0 = env._accumulate; env._accumulate = self._acc; self._step0 = venv.step; venv.step = self.step
        self.S = CO.export(env, h); self.cur = X.contacts(env)[0][:, h.rh].clone(); self.tk = [None, None]; self.rows = []; self.diff = {}; self.listeners = []

    def _sub(self, s):
        e = self.env; T = self.T
        if s % T.hold == 0:
            self.tk[min(s//T.hold, 1)] = e.ctrl[:, :7].clone()
            if s == 0: self.cf = e.ctrl[:, 7:27].clone(); self.pw = e.xfrc[:, T.wb].clone(); self.vt = self.h._goal_world(1) if self.check else None

    def _acc(self, done, success, reasons):
        e = self.env; h = self.h; self.nx = CO.phys_of(e); cm, pts = h.ct_now; self.ncur = cm[:, h.rh].clone()
        self.v3 = self.CV.hull_volume(pts[:, h.rh]*100., cm[:, h.rh], K=self.T.stab_K).clamp(min=0.)**(1./3.); self.done = done.clone(); self.succ = success.clone()
        if self.check: self.pre = {k: getattr(h, k).clone() for k in ('ph', 'phf', 'g_rate', 'g_mph', 'g_mt', 'run', 'reached')}; self.pre.update(roll=h.spec.roll.clone(), tf_T=e.tf_T.clone(), t=e.episode_length_buf.clone())
        return self._acc0(done, success, reasons)

    def _d(self, name, a, b, mask=None):
        d = (a.float()-b.float()).abs()
        if mask is not None: d = d[mask]
        if d.numel(): self.diff[name] = max(self.diff.get(name, 0.), float(d.max()))

    def step(self, act):
        """the trainer's venv.step: the real step + the capture (+ the port check)"""
        e = self.env; h = self.h; P = self.P; S0 = self.S; a = torch.nan_to_num(act, 0.).clamp(-1, 1)
        out = self._step0(act); obs, rew, done, ex = out
        K0 = P.kin(S0); ticks = torch.stack(self.tk, 1); X_ = P.feat(S0, K0, ticks, self.cf, self.pw, self.cur); Y_ = P.target(S0, K0, self.nx)
        S1 = CO.export(e, h); cur1 = self.X.contacts(e)[0][:, h.rh].clone()
        if self.check:
            Sc = {k: v.clone() for k, v in S0.items()}; self._d('fk_pos', K0.Wp, self.W_prev[:, :3, 3]) if getattr(self, 'W_prev', None) is not None else None
            tk, cf, rate = P.command(Sc, a, K0); self._d('ticks', tk, ticks); self._d('cf', cf, self.cf); Gp, GR = P.voc_target(S0); self._d('voc_p', Gp, self.vt[0]); self._d('voc_R', GR, self.vt[1])
            Sa = {k: v.clone() for k, v in Sc.items()}; P.advance(Sa, K0, Y_)   # features -> target -> advance must give back the real next state
            for k_ in CO.PHYS: self._d('adv_'+k_, Sa[k_], self.nx[k_])
            Sc.update({k: v.clone() for k, v in self.nx.items()}); r_, d_, s_, info = P.post(Sc, rate, self.v3, h.stab_scale())
            self._d('rew', r_, rew); self._d('done', d_, self.done); self._d('succ', s_, self.succ)
            for k_, v_ in self.pre.items(): self._d('pre_'+k_, Sc[k_], v_)
            nd = ~self.done   # worlds that went on: the port's state must equal the real env's exported one
            for k_ in S1:
                if k_ not in ('pW', 'pt', 'pT', 'lag_buf'): self._d('st_'+k_, Sc[k_], S1[k_], nd)
            self._d('st_lag_buf', Sc['lag_buf'], S1['lag_buf'], nd)
            oa, oc = P.observe(S1, cur1, noise=False); self._d('obs_critic', oc, e.obs_critic); na = oa.shape[1]; self._d('obs_actor_dim', torch.tensor(float(na)), torch.tensor(float(e.obs_actor.shape[1])))
            W, _ = e._poses('right'); self.W_prev = W.clone(); K1 = P.kin(S1); self._d('fk_pos1', K1.Wp, W[:, :3, 3]); self._d('fk_rot1', K1.WR, W[:, :3, :3])
            self._d('jac_anchor', K1.an, h.spec.xanchor[:, h.spec.jid]); self._d('jac_axis', K1.ax, h.spec.xaxis[:, h.spec.jid])
        tr = dict(S0=S0, a=a, X=X_, Y=Y_, ra=P.acc_term(S0, self.nx), cur0=self.cur, cur=self.ncur, v3=self.v3, done=self.done, succ=self.succ, rew=rew, S1=S1, cur1=cur1, ticks=ticks, cf=self.cf, push=self.pw)
        for f in self.listeners: f(tr)
        self.S = S1; self.cur = cur1
        return out


DEF = dict(width=1024, depth=4, lr=6e-4, wd=0., geo=True, use_ra=True, buf=12_000_000, pool=131072, fit_steps=200, fit_bs=8192, fit_recent_frac=.25, k=0, warm_its=20, ol_every=1, check=False, seq_keep=24,
           n_imag=0, mb_imag=16, state_its=2, ra_mlp=False, ra_w=.1, ra_cal=False)
# ra_mlp / ra_w: the acceleration-cost head with a hidden layer of its own / its loss weight; ra_cal: the imagined cost is scaled by the running ratio
#         real / model of the acc term in the open-loop test (the model's smooth rollouts under-predict the spikes)
# n_imag: 0 = the imagined worlds are clones of the real worlds as they are now and run on through the k iterations;
#         > 0 = that many imagined worlds, drawn afresh for every imagined iteration from the real states of the last state_its real iterations
#         (short branches of one rollout length), with mb_imag PPO mini-batches


class Dyna:
    """real iteration -> (held-out open-loop test of the model on it) -> model fit -> k imagined PPO iterations from clones of the real worlds"""
    def __init__(self, env, h, venv, alg, cfg, nsteps=24):
        import time
        from . import wm as WMm
        self.WMm = WMm; self.time = time; self.cfg = C = {**DEF, **(cfg or {})}; self.env, self.h, self.alg, self.nsteps = env, h, alg, nsteps; dev = env.device
        self.cap = Capture(env, h, venv, check=bool(C['check'])); T = self.cap.T; self.T = T; self.P = self.cap.P
        self.wm = WMm.WM(nc=T.nrh, width=int(C['width']), depth=int(C['depth']), hk=T.hk if C['geo'] else None, ra_mlp=bool(C['ra_mlp']), ra_w=float(C['ra_w'])).to(dev); self.opt = torch.optim.AdamW(self.wm.parameters(), lr=float(C['lr']), weight_decay=float(C['wd']))
        self.buf = WMm.Buffer(C['buf'], dev, nc=T.nrh, nx=self.wm.xm.shape[0]); self.hist = []; self.sto = None; self.pool = WMm.Pool(C['pool'], T.G); self.cenv = WMm.CEnv(T, self.wm, self.pool); self.cenv.use_ra = bool(C['use_ra']); self.seq = []; self.cap.listeners.append(lambda tr: self.seq.append(tr))
        self.pool.add(self.cap.S, self.cap.S['t'] == 0); self.it = 0; self.vsteps = 0; self.imag_its = 0

    def state_dict(self): return dict(wm=self.wm.state_dict(), opt=self.opt.state_dict(), it=self.it, vsteps=self.vsteps, imag_its=self.imag_its, ra_gain=self.cenv.ra_gain)

    def load_state_dict(self, d): self.wm.load_state_dict(d['wm']); self.opt.load_state_dict(d['opt']); self.it = d['it']; self.vsteps = d['vsteps']; self.imag_its = d.get('imag_its', 0); self.cenv.ra_gain = d.get('ra_gain', 1.)

    def scales(self):
        e = self.env; P = e.x_pert; nf = ~e.voc_free if hasattr(e, 'voc_free') else torch.ones(e.num_envs, dtype=torch.bool, device=e.device)
        return float(self.h.stab_scale()), (float(P['scale']) if P is not None else 0.), (float(e.voc_scale[nf].max()) if bool(nf.any()) else 0.)

    def learn(self):
        """after a real iteration (outside inference mode): pool, held-out open-loop test, buffer, fit -> metrics"""
        C = self.cfg; t0 = self.time.time(); seq = self.seq; self.seq = []; m = {}
        for tr in seq: self.pool.add(tr['S1'], tr['done'])
        if bool(self.wm.ready) and seq and self.it % int(C['ol_every']) == 0: m.update(self.WMm.open_loop(self.P, self.wm, seq[-int(C['seq_keep']):], self.scales()[0], use_ra=bool(C['use_ra'])))
        if bool(C['ra_cal']) and m.get('olt_acc_model', 0.) < -1e-3 and m.get('olt_acc_real', 0.) < -1e-3:
            self.cenv.ra_gain = .9*self.cenv.ra_gain+.1*min(max(m['olt_acc_real']/m['olt_acc_model'], .5), 3.)
        m['ra_gain'] = self.cenv.ra_gain
        for tr in seq: self.buf.add(self.wm.feats(tr['X']), tr['Y'], tr['cur'], tr['v3'], tr['ra'])
        if int(C['n_imag']) and seq: self.hist.append([(tr['S0'], tr['cur0']) for tr in seq]); self.hist = self.hist[-int(C['state_its']):]
        t1 = self.time.time()
        if self.buf.n >= int(C['fit_bs']): m.update(self.WMm.fit(self.wm, self.opt, self.buf, int(C['fit_steps']), int(C['fit_bs']), recent=len(seq)*self.env.num_envs, frac=float(C['fit_recent_frac'])))
        self.it += 1; m.update(wm_buf=self.buf.n, wm_pool=self.pool.n, wm_t_ol=t1-t0, wm_t_fit=self.time.time()-t1); return {('wm_'+k if not k.startswith('wm_') else k): v for k, v in m.items()}

    def draw(self, n):
        """n real states (and their contact flags) from the stored steps of the last real iterations, the same number from every step"""
        ch = [c for seq in self.hist for c in seq]; m = -(-n//len(ch)); N = ch[0][1].shape[0]; dev = ch[0][1].device; ids = [torch.randperm(N, device=dev)[:m] for _ in ch]
        S = {k: torch.cat([c[0][k][i] for c, i in zip(ch, ids)])[:n] for k in ch[0][0]}; return S, torch.cat([c[1][i] for c, i in zip(ch, ids)])[:n]

    def imagine(self, k, update=True):
        """k PPO iterations inside the model, from clones of the real worlds as they are now -> metrics (and the number of imagined env steps)"""
        alg = self.alg; ce = self.cenv; t0 = self.time.time(); n_im = int(self.cfg['n_imag']) if self.hist else 0; sc = self.scales(); ce.reset_stats(); rs = 0.; loss = {}; keep = (alg.storage, alg.num_mini_batches)
        if not n_im: ce.load(self.cap.S, self.cap.cur, *sc)
        try:
            for _ in range(k):
                with torch.inference_mode():
                    if n_im: ce.load(*self.draw(n_im), *sc)
                    obs = ce.obs()
                    if n_im:
                        if self.sto is None:
                            from rsl_rl.storage import RolloutStorage
                            self.sto = RolloutStorage('rl', n_im, self.nsteps, obs, [keep[0].actions.shape[-1]], str(self.env.device))
                        alg.storage = self.sto; alg.num_mini_batches = int(self.cfg['mb_imag'])
                    for _ in range(self.nsteps): act = alg.act(obs); obs, rew, dones, ex = ce.step(act); alg.process_env_step(obs, rew, dones, ex); rs += float(rew.mean())
                    alg.compute_returns(obs)
                if update: loss = alg.update()
                else: alg.storage.clear()
        finally: alg.storage, alg.num_mini_batches = keep
        n = k*self.nsteps*(n_im or self.env.num_envs); self.vsteps += n; self.imag_its += k; st = ce.st; ep = float(st[:, 0].sum())
        m = dict(wm_k=k, wm_imag_rew=rs/max(1, k*self.nsteps), wm_imag_eps=ep, wm_imag_held=float(st[:, 1].sum())/max(ep, 1.), wm_imag_succ=float(st[:, 2].sum())/max(ep, 1.), wm_imag_phase=float(st[:, 4].sum())/max(ep, 1.),
                 wm_t_imag=self.time.time()-t0, wm_vsteps=self.vsteps, **{'wm_imag_'+k_: float(v_) for k_, v_ in loss.items()})
        return m, n

    def after_update(self):
        m = self.learn(); k = int(self.cfg['k']) if self.it > int(self.cfg['warm_its']) else 0; n = 0
        if k > 0: m2, n = self.imagine(k); m.update(m2)
        return m, n
