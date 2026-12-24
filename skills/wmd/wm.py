"""(12-17) world-model line: the learned physics (one control step of arm joints, finger joints, pipette pose / velocity in the hand, contact
flags of the 21 hand links, contact-hull volume), its replay buffer, and the model-side env CEnv (core.Port + the model in place of the
physics, resets from a pool of real start states) that PPO can roll exactly like the real env."""
import math
import torch, torch.nn as nn
from . import core as CO

# fixed scales per block (measured 12-17 on OP11S rollouts of three training stages; properties of the system, not of one policy)
XB = [('qa', 7, .3), ('qda', 7, .15), ('qf', 20, .3), ('qdf', 20, .9), ('Lp', 3, .014), ('LR6', 6, .5), ('ov', 3, .035), ('ow', 3, .54), ('wv', 3, .027), ('ww', 3, .13), ('grav', 3, .1),
      ('tk0', 7, .013), ('tk1', 7, .014), ('cf', 20, .075), ('voc', 1, .35), ('vp', 3, .0025), ('vr', 3, .06), ('pF', 3, 1.), ('pT', 3, .03), ('fric', 1, .57), ('mass', 1, .115),
      ('tors', 1, 1.), ('diam', 1, .058), ('kp', 27, .22), ('kv', 27, .18), ('fl', 20, .23), ('cur', 21, .4)]
YB = [('dqa', 7, .003), ('dqda', 7, .124), ('dqf', 20, .0176), ('dqdf', 20, .885), ('dLp', 3, .0004), ('dLR', 3, .01), ('dov', 3, .032), ('dow', 3, .49)]
assert sum(b[1] for b in XB) == CO.NX and sum(b[1] for b in YB) == CO.NY
YW = dict(dqa=1., dqda=.5, dqf=1., dqdf=.5, dLp=4., dLR=4., dov=1., dow=1.)   # (my choice) the pipette's place in the hand weighs most


class Block(nn.Module):
    def __init__(self, w): super().__init__(); self.l = nn.Linear(w, w); self.n = nn.LayerNorm(w)
    def forward(self, x): return x+nn.functional.gelu(self.n(self.l(x)))


RA_S, RA_MAX = 5., 200.   # the acceleration-cost head: output scale, target clip (cost units; x w_acc x reward_scale = reward)


class WM(nn.Module):
    def __init__(self, nc=21, width=1024, depth=4, hk=None, ra_mlp=False, ra_w=.1):
        """hk: core.tables().hk (the hand tree) -> the 21 contact links' pad centres in the PIPETTE frame join the inputs (None: without)"""
        super().__init__(); f = lambda B: torch.cat([torch.full((k,), float(s)) for _, k, s in B]); self.geo = hk is not None; ng = 63 if self.geo else 0
        self.register_buffer('xs', torch.cat([f(XB), torch.full((ng,), .03)])); self.register_buffer('ys', f(YB)); self.register_buffer('xm', torch.zeros(CO.NX+ng)); self.register_buffer('ready', torch.zeros((), dtype=torch.bool))
        self.register_buffer('yw', torch.cat([torch.full((k,), YW[n]) for n, k, _ in YB]))
        if self.geo:
            for k, v in hk.items():
                if k != 'lv': self.register_buffer('hk_'+k, v.clone())
            self.lv = [x.clone() for x in hk['lv']]
        self.inp = nn.Sequential(nn.Linear(CO.NX+ng, width), nn.LayerNorm(width), nn.GELU()); self.body = nn.Sequential(*[Block(width) for _ in range(depth)])
        self.hy = nn.Linear(width, CO.NY); self.hc = nn.Linear(width, nc); self.hv = nn.Linear(width, 1); self.ra_w = float(ra_w)
        self.ha = nn.Sequential(nn.Linear(width, 256), nn.GELU(), nn.Linear(256, 1)) if ra_mlp else nn.Linear(width, 1)   # the acceleration-spike cost head (ra_mlp: with a hidden layer of its own)

    def feats(self, X):
        if not self.geo or X.shape[1] == self.xm.shape[0]: return X   # (already with the geometric columns: the training buffer stores them)
        H = {k[3:]: v for k, v in self.named_buffers() if k.startswith('hk_')}; H['lv'] = [x.to(X.device) for x in self.lv]
        c1, c2 = X[:, 57:60], X[:, 60:63]; LR = torch.stack([c1, c2, torch.cross(c1, c2, dim=-1)], -1); P = CO.hand_pts(H, X[:, 14:34])
        return torch.cat([X, ((P-X[:, None, 54:57])@LR).flatten(1)], 1)

    def centre(self, X):   # the input centre, once, from the first data (frozen afterwards)
        if not bool(self.ready): self.xm.copy_(self.feats(X).mean(0)); self.ready.fill_(True)

    def forward(self, X):
        """-> change of the physical state (physical units), contact logits (N, 21), cube root of the contact-hull volume (cm), expected
        acceleration-spike cost"""
        h = self.body(self.inp(((self.feats(X)-self.xm)/self.xs).clamp(-20., 20.))); return self.hy(h)*self.ys, self.hc(h), self.hv(h)[:, 0], self.ha(h)[:, 0]*RA_S

    def loss(self, X, Y, cur, v3, ra, stats=True):
        y, c, v, a = self(X); e = ((y-Y)/self.ys).clamp(-30., 30.); l_y = (nn.functional.huber_loss(e, torch.zeros_like(e), delta=3., reduction='none')*self.yw).mean()
        l_c = nn.functional.binary_cross_entropy_with_logits(c, cur.float()); l_v = nn.functional.smooth_l1_loss(v, v3, beta=.3); l_a = ((a-ra.clamp(max=RA_MAX))/RA_S).pow(2).mean()
        m = {}
        if stats:
            with torch.no_grad():
                i = 0
                for n, k, _ in YB: m['nmse_'+n] = float((e[:, i:i+k]**2).mean()); i += k
                m.update(l_y=float(l_y), l_c=float(l_c), l_v=float(l_v), l_a=float(l_a), ra_hat=float(a.mean()), ra_real=float(ra.mean()), c_acc=float(((c > 0) == cur.bool()).float().mean()))
        return l_y+.3*l_c+.3*l_v+self.ra_w*l_a, m


class Buffer:
    def __init__(self, cap, dev, nc=21, nx=None):
        self.cap = int(cap); self.n = 0; self.p = 0; self.X = torch.zeros(self.cap, nx or CO.NX, device=dev); self.Y = torch.zeros(self.cap, CO.NY, device=dev)
        self.C = torch.zeros(self.cap, nc, dtype=torch.bool, device=dev); self.V = torch.zeros(self.cap, device=dev); self.A = torch.zeros(self.cap, device=dev); self.total = 0

    def add(self, X, Y, cur, v3, ra):
        ok = torch.isfinite(X).all(1) & torch.isfinite(Y).all(1) & torch.isfinite(v3) & torch.isfinite(ra) & (Y.abs().amax(1) < 1e3); X, Y, cur, v3, ra = X[ok], Y[ok], cur[ok], v3[ok], ra[ok]; k = len(X)
        if k == 0: return 0
        if k > self.cap: X, Y, cur, v3, ra = X[-self.cap:], Y[-self.cap:], cur[-self.cap:], v3[-self.cap:], ra[-self.cap:]; k = self.cap
        i = (torch.arange(k, device=X.device)+self.p) % self.cap; self.X[i] = X; self.Y[i] = Y; self.C[i] = cur.bool(); self.V[i] = v3; self.A[i] = ra
        self.p = (self.p+k) % self.cap; self.n = min(self.n+k, self.cap); self.total += k; return k

    def sample(self, bs, recent=0, frac=0.):
        """uniform over the buffer; frac of the batch from the newest `recent` rows"""
        i = torch.randint(self.n, (bs,), device=self.X.device)
        if recent and frac > 0:
            k = int(bs*frac); r = min(int(recent), self.n); i[:k] = (self.p-1-torch.randint(r, (k,), device=i.device)) % self.cap
        return self.X[i], self.Y[i], self.C[i], self.V[i], self.A[i]


def fit(wm, opt, buf, steps, bs=8192, recent=0, frac=0.):
    wm.train(); acc = {}
    for _ in range(steps):
        X, Y, C, V, A = buf.sample(bs, recent, frac); wm.centre(X); l, m = wm.loss(X, Y, C, V, A, stats=(_ == steps-1)); opt.zero_grad(set_to_none=True); l.backward(); nn.utils.clip_grad_norm_(wm.parameters(), 10.); opt.step()
    wm.eval(); return m


class Pool:
    """real start states (a world's exported state right after its reset), per reference clip"""
    def __init__(self, cap, G): self.cap = int(cap); self.S = None; self.n = 0; self.p = 0; self.G = G; self.by = None

    def add(self, S, mask):
        ids = mask.nonzero().squeeze(-1); k = len(ids)
        if k == 0: return
        if self.S is None: self.S = {n: torch.zeros(self.cap, *v.shape[1:], dtype=v.dtype, device=v.device) for n, v in S.items()}
        ids = ids[-self.cap:]; k = len(ids); i = (torch.arange(k, device=ids.device)+self.p) % self.cap
        for n, v in S.items(): self.S[n][i] = v[ids]
        self.p = (self.p+k) % self.cap; self.n = min(self.n+k, self.cap); self.by = None

    def draw(self, g):
        """one stored start state per wanted clip id g (n,) -> rows of the pool (clips without a stored start: any row)"""
        if self.by is None: gg = self.S['g'][:self.n]; self.by = [(gg == c).nonzero().squeeze(-1) for c in range(self.G)]
        out = torch.randint(self.n, g.shape, device=g.device)
        for c in range(self.G):
            m = g == c; I = self.by[c]
            if bool(m.any()) and len(I): out[m] = I[torch.randint(len(I), (int(m.sum()),), device=g.device)]
        return out


class CEnv:
    """the model-side env: same interface as gpu_train.RslEnv for PPO (26 actions), physics = the world model"""
    def __init__(self, T, wm, pool):
        self.T = T; self.P = CO.Port(T); self.wm = wm; self.pool = pool; self.S = None; self.ssc = 0.; self.pscale = 1.; self.voc_now = 0.; self.use_ra = True; self.ra_gain = 1.; self.reset_stats()

    def reset_stats(self): self.st = torch.zeros(self.T.ncls, 5, device=self.T.dev); self.nf = 0

    def load(self, S, cur, ssc, pscale, voc_now):
        self.S = {k: v.clone() for k, v in S.items()}; self.cur = cur.clone(); self.ssc = float(ssc); self.pscale = float(pscale); self.voc_now = float(voc_now); self.K = self.P.kin(self.S)

    def obs(self):
        from tensordict import TensorDict
        oa, oc = self.P.observe(self.S, self.cur, self.K); return TensorDict({'policy': oa, 'critic': oc}, batch_size=[oa.shape[0]])

    def draw_goals(self, n):
        T = self.T
        if getattr(T, 'mw', None) is not None: return torch.multinomial(T.mw, n, replacement=True)   # (12-22) member sampling by failure rate (inhand_goal adapt)
        al = torch.as_tensor(T.allowed, device=T.dev); ci = al[torch.randint(len(al), (n,), device=T.dev)]; out = torch.zeros(n, dtype=torch.long, device=T.dev)
        for c in T.allowed:
            m = ci == c
            if bool(m.any()): M = T.members[c]; out[m] = M[torch.randint(len(M), (int(m.sum()),), device=T.dev)]
        return out

    def phys(self, S, K, a):
        """command path + the model's physics step on S (in place); -> action-rate term, hull-volume cube root"""
        P = self.P; ticks, cf, rate = P.command(S, a, K); push = P.push(S, self.pscale); Y, c, v, ra = self.wm(P.feat(S, K, ticks, cf, push, self.cur))
        P.advance(S, K, torch.nan_to_num(Y, 0., 0., 0.)); self.cur = c > 0; return rate, v.clamp(min=0.), torch.nan_to_num(ra, 0., 0., 0.)

    def step(self, a):
        S = self.S; P = self.P; T = self.T; rate, v3, ra = self.phys(S, self.K, a)
        rew, done, succ, info = P.post(S, rate, v3, self.ssc, ra_hat=ra*self.ra_gain if self.use_ra else None)
        if bool(done.any()):
            ids = done.nonzero().squeeze(-1); cl = T.gcls[S['g'][ids]]; one = torch.ones(len(ids), device=T.dev)
            for j, v_ in enumerate((one, succ[ids].float(), info['ok'][ids].float(), info['ok_pose'][ids].float(), (S['ph'][ids].float()/T.g_T[S['g'][ids]].float()).clamp(max=1.))): self.st[:, j].index_add_(0, cl, v_)
            rows = self.pool.draw(self.draw_goals(len(ids)))
            for k, v_ in self.pool.S.items(): S[k][ids] = v_[rows]
            S['voc'][ids] = torch.where(S['vfree'][ids], torch.zeros(len(ids), device=T.dev), torch.full((len(ids),), self.voc_now, device=T.dev))
        self.K = P.kin(S)
        return self.obs(), rew, done, {'time_outs': succ, 'log': {}}


@torch.no_grad()
def open_loop(P, wm, seq, ssc, hs=(1, 8, 24), use_ra=True):
    """roll the model from the first real state of `seq` (list of capture records of consecutive control steps) with the REAL actions and
    pushes, compare with the real states: pipette-in-hand position (mm) / rotation (deg), finger rms (deg), wrist (mm), per horizon; the
    summed reward over the window, model vs real (worlds without an episode end in the window)."""
    S = {k: v.clone() for k, v in seq[0]['S0'].items()}; cur = seq[0]['cur0']; alive = torch.ones(len(S['g']), dtype=torch.bool, device=P.T.dev); out = {}; tm = {}; tr_ = {}; rw = torch.zeros(len(alive), device=P.T.dev); rr = torch.zeros_like(rw)
    for t, tr in enumerate(seq):
        K = P.kin(S); ticks, cf, rate = P.command(S, tr['a'], K); Y, c, v, ra = wm(P.feat(S, K, ticks, cf, tr['push'], cur)); cur = c > 0; P.advance(S, K, torch.nan_to_num(Y, 0., 0., 0.))
        r_, d_, s_, info = P.post(S, rate, v.clamp(min=0.), ssc, ra_hat=ra if use_ra else None); alive = alive & ~tr['done'] & ~d_; rw += r_; rr += tr['rew']
        Sr = {k: v_.clone() for k, v_ in tr['S0'].items()}; _, _, rate_r = P.command(Sr, tr['a'])   # the same terms on the REAL next state (teacher forced)
        for k in CO.PHYS: Sr[k] = tr['S1'][k].clone()
        _, _, _, info_r = P.post(Sr, rate_r, tr['v3'], ssc)
        for k, v_ in info['wt'].items(): tm[k] = tm.get(k, 0.)+v_*P.T.RS; tr_[k] = tr_.get(k, 0.)+info_r['wt'][k]*P.T.RS
        if (t+1) in hs and bool(alive.any()):
            K1 = P.kin(S); R1 = tr['S1']; Kr = P.kin(R1); h = t+1; q = lambda x, p: float(torch.quantile(x[alive][:200000], p))
            ep = (K1.Lp-Kr.Lp).norm(dim=-1)*1e3; er = torch.rad2deg(CO.ang(K1.LR, Kr.LR)); ef = torch.rad2deg(((S['qf']-R1['qf'])**2).mean(1).sqrt()); ew = (K1.Wp-Kr.Wp).norm(dim=-1)*1e3
            out.update({f'ol{h}_mm_p50': q(ep, .5), f'ol{h}_mm_p90': q(ep, .9), f'ol{h}_deg_p50': q(er, .5), f'ol{h}_deg_p90': q(er, .9), f'ol{h}_fing_deg_p50': q(ef, .5), f'ol{h}_wrist_mm_p50': q(ew, .5),
                        f'ol{h}_ph_abs': float((S['phf']-R1['phf']).abs()[alive].mean())})
    if bool(alive.any()):
        out.update(ol_rew_model=float(rw[alive].mean()), ol_rew_real=float(rr[alive].mean()), ol_rew_abs=float((rw-rr)[alive].abs().mean()), ol_alive=float(alive.float().mean()))
        for k in tm: out['olt_'+k+'_model'] = float(tm[k][alive].mean()); out['olt_'+k+'_real'] = float(tr_[k][alive].mean())
    return out
