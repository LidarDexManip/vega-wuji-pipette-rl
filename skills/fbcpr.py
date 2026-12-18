"""(12-07, user: "could we train a FB-CPR with this data?" ... "could you do both?") FB-CPR for the in-hand pipette env: a forward-backward
representation (Touati & Ollivier 2021) with conditional policy regularisation (Tirinzoni et al. 2025, "Meta Motivo") and an auxiliary critic,
plus I-BFM's LOGO hindsight actor term (arXiv 2610.06129). A compact port of I-BFM's FBcprAuxAgent (github.com/Roboparty/I-BFM-Code,
humanoidverse/agents/{fb,fb_cpr,fb_cpr_aux}; CC BY-NC 4.0): the losses and the defaults follow its released config (checkpoints/ibfm-166m,
config.json); the networks are smaller (one GPU, a 70-dim state instead of a humanoid's).

Pieces (all on one device; observations normalised by running statistics):
  B(s_B)            backward map, z_dim, last layer normalised to the sphere of radius sqrt(z_dim) (hidden b_hidden, one layer, as I-BFM)
  F(s, z, a)        forward map, an ensemble of 2: embed(s, z) | embed(s, a) -> MLP -> z_dim;  Q_FB = F . z
  pi(s, prompt)     actor, tanh mean + truncated normal (actor_std, clip stddev_clip); prompt = the sphere log map of z at B(s) (LOGO's
                    sphere_log_mode 'actor': the direction and arc to the target on the sphere, seen from where the state is)
  D(s_B, z)         conditional discriminator: expert windows (z = their own B-encoding) vs replay (z = the rollout's z); reward log D/(1-D)
  Q_D(s, z, a)      style critic of that reward;  Q_aux(s, z, a) critic of the auxiliary reward (normalised)
  actor loss        -Q_FB - reg_coeff |Q_FB| Q_D - reg_coeff_aux |Q_FB| Q_aux (pessimistic ensemble values, penalty x mean |Q1 - Q2|)
                    + logo_coef (4/7 local + 3/7 goal) x the same objective with z = B(s_{t+1}) (local) / B(s_{t+H}) (goal) of the same clip
  FB loss           successor-measure TD (I-BFM update_fb): M = F(s,a,z) B(s')^T vs discount x target M at (s', pi(s'), z), diagonal / off-diagonal
                    split + ortho_coef x the orthonormality loss of B
  z for training    train_goal_ratio B(replay s'), expert_asm_ratio expert encodings, the rest uniform on the sphere; relabel_ratio of the replay
                    batch gets these z (else the z it was collected with)
Inference: z = project(B(s_goal)) (goal reaching), project(mean B(s) r(s)) (a reward), project(mean B over an expert window) (tracking)."""
import math
import torch, torch.nn as nn, torch.nn.functional as F

DEF = dict(z_dim=128, f_hidden=1024, f_layers=2, f_embed=2, b_hidden=256, b_layers=1, a_hidden=1024, a_layers=2, a_embed=2, d_hidden=1024, d_layers=3,
           lr_f=3e-4, lr_b=1e-5, lr_actor=3e-4, lr_critic=3e-4, lr_disc=1e-5, batch=2048, discount=.99, fb_tau=.01, critic_tau=.005, ortho_coef=100.,
           train_goal_ratio=.2, expert_asm_ratio=.6, relabel_ratio=.8, actor_std=.2, stddev_clip=.3, fb_pess=0., actor_pess=.5, critic_pess=.5,
           reg_coeff=.05, reg_coeff_aux=.02, gp=10., seq=8, logo_coef=.005, logo_local=4/7, logo_goal=3/7, logo_h=8, sphere_log_actor=True, a_out_init_scale=.01)


def sphere_log_map(base, target, eps=1e-7):   # I-BFM humanoidverse/agents/spherical.py
    r = math.sqrt(base.shape[-1]); x = F.normalize(base, dim=-1, eps=eps); y = F.normalize(target, dim=-1, eps=eps)
    c = (x*y).sum(-1, keepdim=True).clamp(-1., 1.); t = y-c*x; s = torch.linalg.vector_norm(t, dim=-1, keepdim=True); th = torch.atan2(s, c)
    bi = x.abs().argmin(dim=-1, keepdim=True); basis = torch.zeros_like(x).scatter_(-1, bi, 1.)
    anti = F.normalize(basis-(basis*x).sum(-1, keepdim=True)*x, dim=-1, eps=eps); d = t/s.clamp_min(eps)
    d = torch.where((s <= eps) & (c < 0.), anti, d); return r*th*d


def project_z(z): return math.sqrt(z.shape[-1])*F.normalize(z, dim=-1)


class PLinear(nn.Module):   # an ensemble of P linear layers: (P, B, i) -> (P, B, o)
    def __init__(self, i, o, P):
        super().__init__(); self.w = nn.Parameter(torch.empty(P, i, o)); self.b = nn.Parameter(torch.zeros(P, 1, o)); bd = 1/math.sqrt(i)
        nn.init.uniform_(self.w, -bd, bd); nn.init.uniform_(self.b, -bd, bd)

    def forward(self, x): return torch.baddbmm(self.b, x, self.w)


class PLayerNorm(nn.Module):
    def __init__(self, d, P): super().__init__(); self.g = nn.Parameter(torch.ones(P, 1, d)); self.b = nn.Parameter(torch.zeros(P, 1, d))

    def forward(self, x): return F.layer_norm(x, x.shape[-1:])*self.g+self.b


def _lin(i, o, P): return nn.Linear(i, o) if P is None else PLinear(i, o, P)


def embedding(i, h, layers, P=None):   # I-BFM simple_embedding: Linear + LayerNorm + Tanh, (layers - 2) x (Linear + ReLU), Linear -> h/2 + ReLU
    seq = [_lin(i, h, P), nn.LayerNorm(h) if P is None else PLayerNorm(h, P), nn.Tanh()]
    for _ in range(layers-2): seq += [_lin(h, h, P), nn.ReLU()]
    return nn.Sequential(*seq, _lin(h, h//2, P), nn.ReLU())


class ForwardMap(nn.Module):
    def __init__(self, ds, dz, da, h, layers, emb, out, P=2):
        super().__init__(); self.P = P; self.ez = embedding(ds+dz, h, emb, P); self.ea = embedding(ds+da, h, emb, P)
        seq = []
        for _ in range(layers): seq += [PLinear(h, h, P), nn.ReLU()]
        self.trunk = nn.Sequential(*seq, PLinear(h, out, P))

    def forward(self, s, z, a):
        e = lambda x: x.expand(self.P, -1, -1)
        return self.trunk(torch.cat([self.ea(e(torch.cat([s, a], -1))), self.ez(e(torch.cat([s, z], -1)))], -1))


class BackwardMap(nn.Module):
    def __init__(self, ds, dz, h, layers):
        super().__init__(); seq = [nn.Linear(ds, h), nn.LayerNorm(h), nn.Tanh()]
        for _ in range(layers-1): seq += [nn.Linear(h, h), nn.ReLU()]
        self.net = nn.Sequential(*seq, nn.Linear(h, dz))

    def forward(self, s): return project_z(self.net(s))


class Actor(nn.Module):
    def __init__(self, ds, dz, da, h, layers, emb):
        super().__init__(); self.ez = embedding(ds+dz, h, emb); self.es = embedding(ds, h, emb); seq = []
        for _ in range(layers): seq += [nn.Linear(h, h), nn.ReLU()]
        self.pi = nn.Sequential(*seq, nn.Linear(h, da))

    def forward(self, s, p): return torch.tanh(self.pi(torch.cat([self.es(s), self.ez(torch.cat([s, p], -1))], -1)))


class Disc(nn.Module):
    def __init__(self, ds, dz, h, layers):
        super().__init__(); seq = [nn.Linear(ds+dz, h), nn.LayerNorm(h), nn.Tanh()]
        for _ in range(layers-1): seq += [nn.Linear(h, h), nn.ReLU()]
        self.net = nn.Sequential(*seq, nn.Linear(h, 1))

    def forward(self, s, z): return self.net(torch.cat([z, s], -1))


class RunNorm(nn.Module):   # running mean / std (I-BFM: BatchNormNormalizer, momentum 0.01)
    def __init__(self, d, mom=.01):
        super().__init__(); self.register_buffer('mu', torch.zeros(d)); self.register_buffer('var', torch.ones(d)); self.register_buffer('n', torch.zeros(())); self.mom = mom

    @torch.no_grad()
    def update(self, x):
        m, v = x.mean(0), x.var(0, unbiased=False)
        if float(self.n) == 0: self.mu.copy_(m); self.var.copy_(v)
        else: self.mu.lerp_(m, self.mom); self.var.lerp_(v, self.mom)
        self.n += 1

    def forward(self, x): return ((x-self.mu)/(self.var.sqrt()+1e-6)).clamp(-10., 10.)


def unc(preds, pen):   # I-BFM get_targets_uncertainty over the ensemble dim 0: mean - pen x mean pairwise |difference|
    P = preds.shape[0]; m = preds.mean(0)
    if P < 2 or pen == 0: return m
    d = (preds[None]-preds[:, None]).abs().sum((0, 1))/(P*P-P); return m-pen*d


def soft(net, tgt, tau):
    with torch.no_grad():
        for p, q in zip(net.parameters(), tgt.parameters()): q.lerp_(p, tau)


class FBcpr(nn.Module):
    def __init__(self, ds, dB, da, cfg, dev):
        super().__init__(); C = {**DEF, **(cfg or {})}; self.C = C; dz = int(C['z_dim']); self.dz = dz; self.dev = dev; self.da = da
        self.nS, self.nB = RunNorm(ds), RunNorm(dB); self.nB_idx = None   # s_B is a slice of s (set by the caller: B_slice)
        self.B = BackwardMap(dB, dz, C['b_hidden'], C['b_layers']); self.Ft = None
        self.Fm = ForwardMap(ds, dz, da, C['f_hidden'], C['f_layers'], C['f_embed'], dz)
        self.pi = Actor(ds, dz, da, C['a_hidden'], C['a_layers'], C['a_embed'])
        with torch.no_grad():   # (as train_tracker's actor_out_init_scale) incremental actions: start near "hold the command", not a random drift
            self.pi.pi[-1].weight.mul_(float(C['a_out_init_scale'])); self.pi.pi[-1].bias.zero_()
        self.D = Disc(dB, dz, C['d_hidden'], C['d_layers'])
        self.Qd = ForwardMap(ds, dz, da, C['f_hidden'], C['f_layers'], C['f_embed'], 1); self.Qa = ForwardMap(ds, dz, da, C['f_hidden'], C['f_layers'], C['f_embed'], 1)
        import copy
        self.Ft, self.Bt, self.Qdt, self.Qat = (copy.deepcopy(m) for m in (self.Fm, self.B, self.Qd, self.Qa))
        for m in (self.Ft, self.Bt, self.Qdt, self.Qat): m.requires_grad_(False)
        self.register_buffer('aux_var', torch.ones(())); self.aux_n = 0
        self.to(dev)
        self.o_fb = torch.optim.Adam([{'params': self.Fm.parameters(), 'lr': C['lr_f']}, {'params': self.B.parameters(), 'lr': C['lr_b']}])
        self.o_pi = torch.optim.Adam(self.pi.parameters(), lr=C['lr_actor']); self.o_d = torch.optim.Adam(self.D.parameters(), lr=C['lr_disc'])
        self.o_qd = torch.optim.Adam(self.Qd.parameters(), lr=C['lr_critic']); self.o_qa = torch.optim.Adam(self.Qa.parameters(), lr=C['lr_critic'])
        n = int(C['batch']); self.off = 1-torch.eye(n, device=dev); self.off_sum = float(n*n-n)

    # ---------------------------------------------------------------- prompts / acting
    def prompt(self, sBn, z):   # (I-BFM _sphere_log_prompt: B of the current state without gradient)
        if not self.C['sphere_log_actor']: return z
        with torch.no_grad(): cur = self.B(sBn)
        return sphere_log_map(cur, project_z(z))

    def dist_sample(self, mu, std=None, clip=None):
        std = self.C['actor_std'] if std is None else std; e = torch.randn_like(mu)*std
        if clip is not None: e = e.clamp(-clip, clip)
        x = mu+e; return x-x.detach()+x.detach().clamp(-1+1e-6, 1-1e-6)

    @torch.no_grad()
    def act(self, s, sB, z, std=None):
        sn, sBn = self.nS(s), self.nB(sB); mu = self.pi(sn, self.prompt(sBn, z))
        return mu if std == 0 else self.dist_sample(mu, std)

    @torch.no_grad()
    def goal_z(self, sB): return project_z(self.B(self.nB(sB)))

    @torch.no_grad()
    def reward_z(self, sB, r): return project_z((r[:, None]*self.B(self.nB(sB))).sum(0, keepdim=True))

    # ---------------------------------------------------------------- one update (I-BFM FBcprAuxAgent.update)
    def update(self, rb, expert, step):
        C = self.C; n = int(C['batch']); out = {}
        b = rb.sample(n); s, sB, a, s1, sB1, term, zr, raux = b['s'], b['sB'], b['a'], b['s1'], b['sB1'], b['term'], b['z'], b['aux']
        self.nS.update(s); self.nB.update(sB)
        disc = C['discount']*(~term).float()[:, None]
        s, sB, s1, sB1 = self.nS(s), self.nB(sB), self.nS(s1), self.nB(sB1)
        ex = expert.sample(n, C['seq']); eB, eB1 = self.nB(ex['sB']), self.nB(ex['sB1'])
        with torch.no_grad():   # expert z: mean B over each window of seq consecutive next states
            ez = project_z(self.B(eB1).view(n//C['seq'], C['seq'], -1).mean(1)).repeat_interleave(C['seq'], 0)
        # ---- discriminator (expert vs replay) + WGAN gradient penalty
        le, lt = self.D(eB, ez), self.D(sB, zr); dl = (-F.logsigmoid(le)+F.softplus(lt)).mean()
        al = torch.rand(n, 1, device=self.dev); xi = (al*eB+(1-al)*sB).requires_grad_(True); zi = (al*ez+(1-al)*zr).requires_grad_(True)
        g = torch.autograd.grad(self.D(xi, zi).sum(), [xi, zi], create_graph=True); gp = ((torch.cat(g, 1).norm(dim=1)-1)**2).mean()
        self.o_d.zero_grad(set_to_none=True); (dl+C['gp']*gp).backward(); self.o_d.step()
        out.update(disc_loss=float(dl.detach()), disc_gp=float(gp.detach()), disc_expert_logit=float(le.mean().detach()), disc_train_logit=float(lt.mean().detach()))
        # ---- z mix (+ relabel)
        with torch.no_grad():
            z = project_z(torch.randn(n, self.dz, device=self.dev)); u = torch.rand(n, 1, device=self.dev)
            zg = self.B(sB1[torch.randperm(n, device=self.dev)]); ze = ez[torch.randperm(n, device=self.dev)]
            z = torch.where(u < C['train_goal_ratio'], zg, torch.where(u < C['train_goal_ratio']+C['expert_asm_ratio'], ze, z)); self.zbuf = z
            zt = torch.where(torch.rand(n, 1, device=self.dev) <= C['relabel_ratio'], z, zr)
        # ---- FB (successor-measure TD) + orthonormality of B
        with torch.no_grad():
            a1 = self.dist_sample(self.pi(s1, self.prompt(sB1, zt)), clip=C['stddev_clip'])
            tM = unc(torch.matmul(self.Ft(s1, zt, a1), self.Bt(sB1).T), C['fb_pess'])
        Fs = self.Fm(s, zt, a); Bg = self.B(sB1); Ms = torch.matmul(Fs, Bg.T); diff = Ms-disc*tM   # row i = transition i, column j = goal s'_j
        off = 0.5*(diff*self.off).pow(2).sum()/self.off_sum; dg = -torch.diagonal(diff, dim1=1, dim2=2).mean()*Ms.shape[0]
        Cov = Bg@Bg.T; orth = 0.5*(Cov*self.off).pow(2).sum()/self.off_sum-Cov.diag().mean()
        fl = off+dg+C['ortho_coef']*orth; self.o_fb.zero_grad(set_to_none=True); fl.backward(); self.o_fb.step()
        out.update(fb_loss=float(fl.detach()), fb_offdiag=float(off.detach()), fb_diag=float(dg.detach()), orth=float(orth.detach()))
        # ---- style critic Q_D (reward = discriminator log-ratio of the current state) and auxiliary critic Q_aux
        with torch.no_grad():
            rd = torch.log(torch.sigmoid(self.D(sB, zt)).clamp(1e-7, 1-1e-7))-torch.log((1-torch.sigmoid(self.D(sB, zt))).clamp(1e-7, 1-1e-7))
            a1 = self.dist_sample(self.pi(s1, self.prompt(sB1, zt)), clip=C['stddev_clip'])
            yd = rd+disc*unc(self.Qdt(s1, zt, a1), C['critic_pess'])
            if self.aux_n: self.aux_var.lerp_(raux.var(), .01)
            else: self.aux_var.copy_(raux.var().clamp_min(1e-6))
            self.aux_n += 1
            ra = (raux/self.aux_var.sqrt().clamp_min(1e-4))[:, None]; ya = ra+disc*unc(self.Qat(s1, zt, a1), C['critic_pess'])   # (n, 1)
        ql = 0.5*2*F.mse_loss(self.Qd(s, zt, a), yd.expand(2, -1, -1)); self.o_qd.zero_grad(set_to_none=True); ql.backward(); self.o_qd.step()
        qa = 0.5*2*F.mse_loss(self.Qa(s, zt, a), ya.expand(2, -1, -1)); self.o_qa.zero_grad(set_to_none=True); qa.backward(); self.o_qa.step()
        out.update(qd_loss=float(ql.detach()), qa_loss=float(qa.detach()), disc_reward=float(rd.mean()), aux_reward=float(raux.mean()))
        # ---- actor: base objective + LOGO hindsight (local = B(s_{t+1}), goal = B(s_{t+H}) of the same replay clip)
        def objective(sn, sBn, zz):
            mu = self.pi(sn, self.prompt(sBn, zz)); aa = self.dist_sample(mu, clip=C['stddev_clip'])
            qfb = unc((self.Fm(sn, zz, aa)*zz).sum(-1), C['actor_pess']); qd = unc(self.Qd(sn, zz, aa)[..., 0], C['actor_pess']); qx = unc(self.Qa(sn, zz, aa)[..., 0], C['actor_pess'])
            w = qfb.abs().mean().detach(); return -(qfb.mean()+C['reg_coeff']*w*qd.mean()+C['reg_coeff_aux']*w*qx.mean()), qfb, qd, qx
        la, qfb, qd, qx = objective(s, sB, zt); loss = la
        if C['logo_coef'] > 0:
            cl = rb.sample_clip(n//C['seq'], C['seq'], C['logo_h'])
            if cl is not None:
                cs, csB = self.nS(cl['s']), self.nB(cl['sB'])
                with torch.no_grad(): ql_ = self.B(self.nB(cl['sB_local'])); qg_ = self.B(self.nB(cl['sB_goal']))
                ll, _, _, _ = objective(cs, csB, ql_); lg, _, _, _ = objective(cs, csB, qg_)
                loss = loss+C['logo_coef']*(C['logo_local']*ll+C['logo_goal']*lg)/(C['logo_local']+C['logo_goal']); out.update(logo_local=float(ll.detach()), logo_goal=float(lg.detach()))
        self.o_pi.zero_grad(set_to_none=True); loss.backward(); self.o_pi.step()
        out.update(actor_loss=float(la.detach()), Q_fb=float(qfb.mean().detach()), Q_disc=float(qd.mean().detach()), Q_aux=float(qx.mean().detach()))
        soft(self.Fm, self.Ft, C['fb_tau']); soft(self.B, self.Bt, C['fb_tau']); soft(self.Qd, self.Qdt, C['critic_tau']); soft(self.Qa, self.Qat, C['critic_tau'])
        return out


class Replay:
    """time-major ring (L steps x N worlds): s, s_B, a, s', s'_B, terminal, z, aux reward, episode id (for the LOGO clips)"""
    def __init__(self, L, N, ds, dB, da, dz, dev):
        self.L, self.N, self.dev = L, N, dev; f = lambda *sh: torch.zeros(L, N, *sh, device=dev)
        self.s, self.sB, self.a, self.s1, self.sB1, self.z, self.aux = f(ds), f(dB), f(da), f(ds), f(dB), f(dz), f()
        self.term = torch.zeros(L, N, dtype=torch.bool, device=dev); self.ep = torch.full((L, N), -1, dtype=torch.long, device=dev); self.h = 0; self.n = 0

    def add(self, s, sB, a, s1, sB1, term, z, aux, ep):
        i = self.h; self.s[i], self.sB[i], self.a[i], self.s1[i], self.sB1[i], self.term[i], self.z[i], self.aux[i], self.ep[i] = s, sB, a, s1, sB1, term, z, aux, ep
        self.h = (self.h+1) % self.L; self.n = min(self.n+1, self.L)

    def sample(self, n):
        l = torch.randint(self.n, (n,), device=self.dev); w = torch.randint(self.N, (n,), device=self.dev)
        return {k: getattr(self, k)[l, w] for k in ('s', 'sB', 'a', 's1', 'sB1', 'term', 'z', 'aux')}

    def sample_clip(self, m, seq, H):
        """m clips of seq consecutive steps of one world and episode, with the next state of step +1 (local) and step +H (goal) of each step"""
        if self.n < seq+H+2: return None
        old = (self.h-self.n) % self.L; k = torch.randint(self.n-seq-H, (m,), device=self.dev); w = torch.randint(self.N, (m,), device=self.dev)
        t = (old+k[:, None]+torch.arange(seq+H, device=self.dev)[None]) % self.L; ww = w[:, None].expand(-1, seq+H)
        e = self.ep[t, ww]; ok = (e == e[:, :1]).all(1)
        if not bool(ok.any()): return None
        t, ww = t[ok], ww[ok]; ts, ws = t[:, :seq].reshape(-1), ww[:, :seq].reshape(-1)
        tg = t[:, H-1:H-1+seq].reshape(-1)
        return {'s': self.s[ts, ws], 'sB': self.sB[ts, ws], 'sB_local': self.sB1[ts, ws], 'sB_goal': self.sB1[tg, ws]}
