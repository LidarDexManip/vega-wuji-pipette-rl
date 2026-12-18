"""(12-03) Step 2: spectral skill model on the glove release (after Wu et al., "Learning Expressive and Compositional Motion Representation via
Spectral Skills", arXiv 2609.37677): a skill z = E(B) of an executed window B is learned by PREDICTING the subsequent motion Y (not by
reconstructing B), through a factorised transition kernel in which z enters affinely:
    D(X, z, Y^tau, tau) = M(Y^tau, tau)^T F(X)^T (A z + b)          (noise predictor of a small VP diffusion over Y, 8 levels)
so the one-step denoised estimate has a z-independent Jacobian, and the "spectral directions" are the eigenvectors of C = mean_i J_i^T J_i
over recorded contexts. Deviation: D predicts v = alpha eps - sigma Y (v-parameterisation; Yhat = alpha Y^tau - sigma D, J = -sigma M^T F^T A)
instead of eps: with 8 levels the eps form amplified the top-level error 40x (one-step y0 error 18 sd, DDIM samples 3.6 sd off).

Windows (50 Hz, skills/build_skill_data.py series): anchor k; context X = x[k-P+1 .. k], executed B = x[k .. k+H-1], target
Y = x[k+H .. k+H+L]. Every frame is expressed in the ANCHOR frame: origin = wrist position at k, yaw = heading of the wrist z axis at k
(z up). Per-frame state (47): fingers 20 | wrist pos 3, wrist rot 6 (first two columns) | pipette pos 3, rot 6 | grip = wrist in the
pipette frame: pos 3 (z = along the long axis), rot 6. The 18 pipette / grip channels are masked where no confident pipette pose exists
(rack / twist takes and low-confidence frames): zeroed in the inputs (plus a per-frame validity bit) and left out of the loss.
Held out: the last --holdout fraction of every sequence (all speeds).
   python skills/spectral_skills.py train skills/data/skill_series.npz skills/runs/ss_v1
   python skills/spectral_skills.py analyse skills/runs/ss_v1"""
import argparse, json, math, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as Fn

GROUPS = {'fingers': range(0, 20), 'wrist_pos': range(20, 23), 'wrist_rot': range(23, 29), 'pip_pos': range(29, 32), 'pip_rot': range(32, 38),
          'grip_pos': range(38, 41), 'grip_rot': range(41, 47)}
OBJ = list(range(29, 47)); NS = 47; KINDS = ['pickup', 'rotate', 'vertical', 'rack', 'twist']


# ------------------------------------------------------------------------------------------------------------------------------ data
class Windows:
    def __init__(self, path, P, H, L, holdout, dev, kind_w, resid=False):
        z = np.load(path); self.info = json.loads(str(z['info'])); self.P, self.H, self.L = P, H, L; self.dev = dev
        T = lambda k: torch.as_tensor(z[k], device=dev)
        self.q, self.wp, self.wR, self.op, self.oR, self.om = T('q').float(), T('wp').float(), T('wR').float(), T('op').float(), T('oR').float(), T('om').bool()
        st, ln = z['starts'], z['lens']; self.kind = z['kind']; self.take = z['take']; self.speed = z['speed']
        tr, te, ktr, kte, sq_tr, sq_te = [], [], [], [], [], []
        for i, (s, n) in enumerate(zip(st, ln)):
            k = np.arange(P-1, n-(H+L)); cut = int(n*(1-holdout))
            a_tr = k[k+H+L < cut]; a_te = k[k >= cut]
            tr.append(s+a_tr); ktr += [KINDS.index(self.kind[i])]*len(a_tr); sq_tr += [i]*len(a_tr)
            if self.speed[i] == 1.: te.append(s+a_te); kte += [KINDS.index(self.kind[i])]*len(a_te); sq_te += [i]*len(a_te)
        self.tr = torch.as_tensor(np.concatenate(tr), device=dev); self.te = torch.as_tensor(np.concatenate(te), device=dev)
        self.ktr = torch.as_tensor(ktr, device=dev); self.kte = torch.as_tensor(kte, device=dev); self.sq_tr = np.array(sq_tr); self.sq_te = np.array(sq_te)
        cnt = torch.bincount(self.ktr, minlength=len(KINDS)).float(); w = torch.as_tensor([kind_w[k] for k in KINDS], device=dev)
        self.p_tr = (w/cnt.clamp(min=1))[self.ktr]; self.p_tr = self.p_tr/self.p_tr.sum()
        self.off = torch.arange(-P+1, H+L+1, device=dev)
        self.mu = torch.zeros(NS, device=dev); self.sd = torch.ones(NS, device=dev); self.resid = resid
        x, m = self.build(self.tr[torch.randint(len(self.tr), (20000,), device=dev)])
        for c in range(NS):
            v = x[..., c][m] if c in OBJ else x[..., c].reshape(-1)
            self.mu[c] = v.mean(); self.sd[c] = v.std().clamp(min=1e-3)
        self.mu_y, self.sd_y = self.mu.clone(), self.sd.clone()
        if resid:   # (12-03 v3) targets = Y - x_k (the anchor-frame state at k): 'no motion' = 0; v2 had an ~8 deg finger / 70-140 mm grip error floor
            d = x[:, P-1+H:]-x[:, P-1:P]; md = m[:, P-1+H:] & m[:, P-1:P]
            for c in range(NS):
                v = d[..., c][md] if c in OBJ else d[..., c].reshape(-1)
                self.mu_y[c] = v.mean(); self.sd_y[c] = v.std().clamp(min=1e-4)

    def build(self, anchors):
        """raw (unnormalised) per-frame states (n, P+H+L, 47) in the anchor frame + pipette validity (n, P+H+L)"""
        ix = anchors[:, None]+self.off[None]; k = anchors
        zax = self.wR[k][:, :, 2]; yaw = torch.atan2(zax[:, 1], zax[:, 0]); c, s = torch.cos(yaw), torch.sin(yaw)
        Ry = torch.zeros(len(k), 3, 3, device=self.dev); Ry[:, 0, 0] = c; Ry[:, 0, 1] = -s; Ry[:, 1, 0] = s; Ry[:, 1, 1] = c; Ry[:, 2, 2] = 1.
        RyT = Ry.transpose(1, 2)[:, None]; o = self.wp[k][:, None]
        wp = (RyT@(self.wp[ix]-o)[..., None])[..., 0]; wR = RyT@self.wR[ix]
        op = (RyT@(self.op[ix]-o)[..., None])[..., 0]; oR = RyT@self.oR[ix]
        gp = (self.oR[ix].transpose(-1, -2)@(self.wp[ix]-self.op[ix])[..., None])[..., 0]; gR = self.oR[ix].transpose(-1, -2)@self.wR[ix]
        r6 = lambda R: torch.cat([R[..., :, 0], R[..., :, 1]], -1)
        x = torch.cat([self.q[ix], wp, r6(wR), op, r6(oR), gp, r6(gR)], -1); m = self.om[ix]
        x[..., OBJ] = torch.where(m[..., None], x[..., OBJ], torch.zeros_like(x[..., OBJ]))
        return x, m

    def norm(self, x, m):
        xn = (x-self.mu)/self.sd; xn[..., OBJ] = torch.where(m[..., None], xn[..., OBJ], torch.zeros_like(xn[..., OBJ])); return xn

    def split(self, xn, m, x=None):
        P, H = self.P, self.H
        if self.resid:
            my = m[:, P-1+H:] & m[:, P-1:P]; yn = (x[:, P-1+H:]-x[:, P-1:P]-self.mu_y)/self.sd_y
            yn[..., OBJ] = torch.where(my[..., None], yn[..., OBJ], torch.zeros_like(yn[..., OBJ]))
            return (xn[:, :P], m[:, :P]), (xn[:, P-1:P-1+H], m[:, P-1:P-1+H]), (yn, my)
        return (xn[:, :P], m[:, :P]), (xn[:, P-1:P-1+H], m[:, P-1:P-1+H]), (xn[:, P-1+H:], m[:, P-1+H:])

    def raw_y(self, yn, x):
        """normalised predicted Y -> raw anchor-frame states"""
        return yn*self.sd_y+self.mu_y+(x[:, self.P-1:self.P] if self.resid else 0.)

    def batch(self, n, test=False, anchors=None):
        if anchors is None: anchors = self.te[torch.randint(len(self.te), (n,), device=self.dev)] if test else self.tr[torch.multinomial(self.p_tr, n, replacement=True)]
        x, m = self.build(anchors); return self.split(self.norm(x, m), m, x), x, m


# ----------------------------------------------------------------------------------------------------------------------------- model
def mlp(i, hs, o):
    L = []; d = i
    for h in hs: L += [nn.Linear(d, h), nn.LayerNorm(h), nn.SiLU()]; d = h
    L.append(nn.Linear(d, o)); return nn.Sequential(*L)


class SpectralSkill(nn.Module):
    def __init__(self, P, H, L, d=16, e=128, r=32, hid=(1024, 512, 256), nlev=8, m_hid=(1024, 1024), ns=NS):
        super().__init__(); self.P, self.H, self.L, self.d, self.e, self.r, self.nlev, self.ns = P, H, L, d, e, r, nlev, ns   # ns: per-frame state size (skill_latent4: 29)
        self.dimY = (L+1)*ns
        self.E = mlp(H*(ns+1), hid, d); self.F = mlp(P*(ns+1), hid[:2], e*r); self.A = nn.Linear(d, e)
        self.temb = nn.Embedding(nlev, 64); self.M = mlp(self.dimY+(L+1)+64, tuple(m_hid), r*self.dimY)
        s = (torch.arange(1, nlev+1).float()/nlev)*.985*math.pi/2; self.register_buffer('alpha', torch.cos(s)); self.register_buffer('sigma', torch.sin(s))

    def enc(self, B, mB): return self.E(torch.cat([B, mB[..., None].float()], -1).flatten(1))

    def ctx(self, X, mX): return self.F(torch.cat([X, mX[..., None].float()], -1).flatten(1)).view(-1, self.e, self.r)

    def Mmat(self, Yt, mY, tau): return self.M(torch.cat([Yt.flatten(1), mY.float(), self.temb(tau)], -1)).view(-1, self.r, self.dimY)

    def denoise(self, X, mX, z, Yt, mY, tau):
        v = (self.ctx(X, mX).transpose(1, 2)@self.A(z)[..., None])[..., 0]   # (n, r) = F^T (A z + b)
        return (self.Mmat(Yt, mY, tau).transpose(1, 2)@v[..., None])[..., 0].view(-1, self.L+1, self.ns)

    @torch.no_grad()
    def sample(self, X, mX, z, mY, g=None):
        """deterministic DDIM over the nlev levels from noise; returns Y (normalised)"""
        n = X.shape[0]; Y = torch.randn(n, self.L+1, self.ns, device=X.device, generator=g)
        for t in range(self.nlev-1, -1, -1):
            tau = torch.full((n,), t, dtype=torch.long, device=X.device)
            vh = self.denoise(X, mX, z, Y, mY, tau); y0 = self.alpha[t]*Y-self.sigma[t]*vh; eh = self.sigma[t]*Y+self.alpha[t]*vh
            Y = y0 if t == 0 else self.alpha[t-1]*y0+self.sigma[t-1]*eh
        return Y

    def jac(self, X, mX, Yt, mY, tau):
        """J = d Yhat / d z (n, dimY, d) of the one-step denoised estimate at the context (X, Y^tau, tau): -sigma M^T F^T A"""
        G = self.Mmat(Yt, mY, tau).transpose(1, 2)@self.ctx(X, mX).transpose(1, 2)@self.A.weight   # (n, dimY, d)
        return -self.sigma[tau][:, None, None]*G


def sigreg(z, nproj=64, g=None):
    """sketched isotropic-Gaussian regulariser (Epps-Pulley statistic of random 1-D projections vs N(0, 1))"""
    u = torch.randn(z.shape[1], nproj, device=z.device, generator=g); u = u/u.norm(dim=0, keepdim=True); s = z@u   # (n, nproj)
    t = torch.linspace(-3, 3, 17, device=z.device); ts = s[..., None]*t   # (n, nproj, 17)
    ecf_r, ecf_i = torch.cos(ts).mean(0), torch.sin(ts).mean(0); tgt = torch.exp(-t**2/2)
    return (((ecf_r-tgt)**2+ecf_i**2)*torch.exp(-t**2/2)).mean()


# ----------------------------------------------------------------------------------------------------------------------------- train
def train(a):
    dev = 'cuda'; torch.manual_seed(a.seed); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    kw = json.loads(a.kind_w); W = Windows(a.data, a.P, a.H, a.L, a.holdout, dev, kw, resid=a.resid)
    net = SpectralSkill(a.P, a.H, a.L, d=a.d, e=a.e, r=a.r, m_hid=json.loads(a.m_hid)).to(dev); opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps, pct_start=.05)
    print('windows train %d test %d | params %.1fM | dimY %d' % (len(W.tr), len(W.te), sum(p.numel() for p in net.parameters())/1e6, net.dimY), flush=True)
    log = open(out/'train.jsonl', 'w'); t0 = time.time()
    for it in range(1, a.steps+1):
        ((X, mX), (B, mB), (Y, mY)), _, _ = W.batch(a.batch)
        z = net.enc(B, mB); tau = torch.randint(net.nlev, (a.batch,), device=dev); eps = torch.randn_like(Y)
        Yt = net.alpha[tau][:, None, None]*Y+net.sigma[tau][:, None, None]*eps
        D = net.denoise(X, mX, z, Yt, mY, tau)
        wm = torch.ones_like(Y); wm[..., OBJ] = mY[..., None].float()
        vt = net.alpha[tau][:, None, None]*eps-net.sigma[tau][:, None, None]*Y
        lp = (((D-vt)**2)*wm).sum()/wm.sum(); lsig = sigreg(z); lb = (z**2).mean()
        loss = lp+a.w_sig*lsig+a.w_bot*lb
        opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); sched.step()
        if it % 250 == 0 or it == a.steps:
            with torch.no_grad():
                ((X, mX), (B, mB), (Y, mY)), _, _ = W.batch(4096, test=True); z = net.enc(B, mB); tau = torch.randint(net.nlev, (4096,), device=dev); eps = torch.randn_like(Y)
                Yt = net.alpha[tau][:, None, None]*Y+net.sigma[tau][:, None, None]*eps; wm = torch.ones_like(Y); wm[..., OBJ] = mY[..., None].float()
                vt = net.alpha[tau][:, None, None]*eps-net.sigma[tau][:, None, None]*Y
                te = float((((net.denoise(X, mX, z, Yt, mY, tau)-vt)**2)*wm).sum()/wm.sum())
                te0 = float((((net.denoise(X, mX, torch.zeros_like(z), Yt, mY, tau)-vt)**2)*wm).sum()/wm.sum())
            row = {'it': it, 'loss_pred': round(float(lp), 5), 'sigreg': round(float(lsig), 5), 'z_rms': round(float(z.detach().pow(2).mean().sqrt()), 3), 'test_pred': round(te, 5),
                   'test_pred_z0': round(te0, 5), 'lr': sched.get_last_lr()[0], 'min': round((time.time()-t0)/60, 1)}
            log.write(json.dumps(row)+'\n'); log.flush()
            if it % 2000 == 0 or it == a.steps: print(row, flush=True)
    torch.save({'net': net.state_dict(), 'args': vars(a), 'mu': W.mu.cpu(), 'sd': W.sd.cpu(), 'mu_y': W.mu_y.cpu(), 'sd_y': W.sd_y.cpu()}, out/'model.pt'); print('saved', out/'model.pt')


# --------------------------------------------------------------------------------------------------------------------------- analyse
def ang_deg(a6, b6):
    """angle (deg) between rotations given by their 6-D (first two columns) representations"""
    def R(x):
        a, b = x[..., :3], x[..., 3:6]; a = a/a.norm(dim=-1, keepdim=True).clamp(min=1e-6); b = b-(a*b).sum(-1, keepdim=True)*a; b = b/b.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        return torch.stack([a, b, torch.cross(a, b, dim=-1)], -1)
    Ra, Rb = R(a6), R(b6); c = ((Ra.transpose(-1, -2)@Rb).diagonal(dim1=-2, dim2=-1).sum(-1)-1)/2
    return torch.rad2deg(torch.arccos(c.clamp(-1, 1)))


def errors(Yp, Y, m):
    """per-window errors at the LAST predicted frame (raw units) + finger mean over the window"""
    e = {'fingers_deg': torch.rad2deg((Yp[..., :20]-Y[..., :20]).abs().mean((1, 2))), 'wrist_mm': (Yp[:, -1, 20:23]-Y[:, -1, 20:23]).norm(dim=-1)*1e3,
         'wrist_deg': ang_deg(Yp[:, -1, 23:29], Y[:, -1, 23:29])}
    ok = m[:, -1]
    e['grip_mm'] = torch.where(ok, (Yp[:, -1, 38:41]-Y[:, -1, 38:41]).norm(dim=-1)*1e3, torch.full_like(ok, float('nan'), dtype=torch.float))
    e['grip_deg'] = torch.where(ok, ang_deg(Yp[:, -1, 41:47], Y[:, -1, 41:47]), torch.full_like(ok, float('nan'), dtype=torch.float))
    e['pip_mm'] = torch.where(ok, (Yp[:, -1, 29:32]-Y[:, -1, 29:32]).norm(dim=-1)*1e3, torch.full_like(ok, float('nan'), dtype=torch.float))
    return e


@torch.no_grad()
def analyse(a):
    dev = 'cuda'; out = Path(a.run); ck = torch.load(out/'model.pt', map_location=dev, weights_only=False); A0 = argparse.Namespace(**ck['args'])
    W = Windows(A0.data, A0.P, A0.H, A0.L, A0.holdout, dev, json.loads(A0.kind_w), resid=getattr(A0, 'resid', False)); W.mu, W.sd = ck['mu'].to(dev), ck['sd'].to(dev)
    W.mu_y, W.sd_y = ck.get('mu_y', ck['mu']).to(dev), ck.get('sd_y', ck['sd']).to(dev)
    net = SpectralSkill(A0.P, A0.H, A0.L, d=A0.d, e=A0.e, r=A0.r, m_hid=json.loads(getattr(A0, 'm_hid', '[1024, 1024]'))).to(dev); net.load_state_dict(ck['net']); net.eval()
    g = torch.Generator(device=dev); g.manual_seed(0); rep = {'run': str(out), 'args': ck['args']}
    # 1. prediction on held-out windows: true z vs z = 0 vs a shuffled z, and kinematic baselines (hold the last B frame / constant velocity)
    te = W.te; ((X, mX), (B, mB), (Y, mY)), xr, m = W.batch(0, anchors=te)
    kte = W.kte.cpu().numpy(); res = {}
    zt = net.enc(B, mB); perm = torch.randperm(len(te), device=dev, generator=g)
    for nm, z in (('z_true', zt), ('z_zero', torch.zeros_like(zt)), ('z_shuffled', zt[perm])):
        Yp = torch.cat([net.sample(X[i:i+4096], mX[i:i+4096], z[i:i+4096], mY[i:i+4096], g) for i in range(0, len(te), 4096)])
        res[nm] = errors(W.raw_y(Yp, xr), xr[:, A0.P-1+A0.H:], mY)
    Yr = xr[:, A0.P-1+A0.H:]; last = xr[:, A0.P-2+A0.H:A0.P-1+A0.H]; prev = xr[:, A0.P-3+A0.H:A0.P-2+A0.H]
    res['hold_last'] = errors(last.expand_as(Yr).clone(), Yr, mY)
    steps = torch.arange(1, A0.L+2, device=dev).float()[None, :, None]; res['const_vel'] = errors(last+(last-prev)*steps, Yr, mY)
    xk, xk1 = xr[:, A0.P-1:A0.P], xr[:, A0.P-2:A0.P-1]; res['hold_X_last'] = errors(xk.expand_as(Yr).clone(), Yr, mY)   # what the predictor can know without z
    st2 = torch.arange(A0.H+1, A0.H+A0.L+2, device=dev).float()[None, :, None]; res['const_vel_X'] = errors(xk+(xk-xk1)*st2, Yr, mY)
    tab = {}
    for nm, e in res.items():
        tab[nm] = {}
        for k_, v in e.items():
            v = v.cpu().numpy(); tab[nm][k_] = {kd: round(float(np.nanmedian(v[kte == i])), 2) if np.isfinite(v[kte == i]).any() else None for i, kd in enumerate(KINDS)}
    rep['prediction_median_last_frame'] = tab
    # 2. latent structure: kNN kind accuracy of held-out z vs train z; PCA
    ztr = torch.cat([net.enc(*W.batch(0, anchors=W.tr[i:i+8192])[0][1]) for i in range(0, len(W.tr), 8192)])
    sub = torch.randperm(len(ztr), device=dev, generator=g)[:60000]; d_ = torch.cdist(zt, ztr[sub]); nn_ = d_.topk(5, largest=False).indices
    pred = torch.mode(W.ktr[sub][nn_], 1).values; acc = (pred == W.kte).float()
    rep['knn5_kind_acc'] = {'all': round(float(acc.mean()), 3), **{kd: round(float(acc[W.kte == i].mean()), 3) for i, kd in enumerate(KINDS) if (W.kte == i).any()}}
    # same-take nearest neighbour (does z encode the motion or just the take?)
    zc = zt-zt.mean(0); U, S, V = torch.pca_lowrank(zc, q=min(8, zt.shape[1])); pcs = (zc@V[:, :2]).cpu().numpy()
    rep['z_pca_var_frac'] = [round(float(x), 3) for x in (S**2/(S**2).sum()).cpu().numpy()]
    # 3. spectral directions: C = mean J^T J (outputs in NORMALISED units), contexts = held-in pipette windows with a valid pipette pose
    pip = W.tr[(W.ktr <= 2) & W.om[W.tr+A0.H]]; ctx = pip[torch.randperm(len(pip), device=dev, generator=g)[:a.n_ctx]]
    ((X, mX), (B, mB), (Y, mY)), _, _ = W.batch(0, anchors=ctx)
    lev = [int(x) for x in a.levels.split(',')]; Js = []
    for i in range(0, len(ctx), 512):
        sl = slice(i, i+512); n_ = len(ctx[sl]); tau = torch.as_tensor(lev, device=dev)[torch.randint(len(lev), (n_,), device=dev, generator=g)]
        eps = torch.randn(Y[sl].shape, device=dev, generator=g); Yt = net.alpha[tau][:, None, None]*Y[sl]+net.sigma[tau][:, None, None]*eps
        Js.append(net.jac(X[sl], mX[sl], Yt, mY[sl], tau))   # (n, dimY, d), normalised output units
    J = torch.cat(Js); C = (J.transpose(1, 2)@J).mean(0)
    lam, Vv = torch.linalg.eigh(C); lam, Vv = lam.flip(0), Vv.flip(1)
    rep['eig'] = [round(float(x), 4) for x in lam.cpu().numpy()]; rep['eig_cum_frac'] = [round(float(x), 3) for x in (lam.cumsum(0)/lam.sum()).cpu().numpy()]
    Jraw = (J*W.sd_y.repeat(A0.L+1)[None, :, None]).view(len(ctx), A0.L+1, NS, net.d)
    # per direction: response of the LAST predicted frame to a unit step along v_k (z units; z ~ N(0, 1) per axis under SIGReg), raw units,
    # RMS over contexts (|mean| / RMS = how consistent its sign is across contexts)
    eff = {}; R_all = []
    for k in range(min(a.top, net.d)):
        R = Jraw[:, -1]@Vv[:, k]; R_all.append(R.cpu().numpy())   # (n, 47)
        rms = lambda c: float(R[:, c].pow(2).sum(-1).mean().sqrt()); cons = lambda c: float(R[:, c].mean(0).norm()/max(1e-9, rms(c)))
        ax = R[:, 40]; az = torch.rad2deg(torch.atan2(R[:, 39], R[:, 38]))
        eff[k] = {'fingers_deg_rms': round(math.degrees(float(R[:, :20].pow(2).mean().sqrt())), 2), 'wrist_mm': round(rms(slice(20, 23))*1e3, 1),
                  'wrist_consistency': round(cons(slice(20, 23)), 2), 'grip_axial_mm': round(float(ax.pow(2).mean().sqrt())*1e3, 1),
                  'grip_axial_consistency': round(float(ax.mean().abs()/ax.pow(2).mean().sqrt().clamp(min=1e-9)), 2), 'grip_radial_mm': round(rms(slice(38, 40))*1e3, 1),
                  'pip_mm': round(rms(slice(29, 32))*1e3, 1),
                  'top_fingers': [W.info['finger_names'][j] for j in R[:, :20].pow(2).mean(0).topk(3).indices.cpu().numpy()]}
    rep['directions'] = eff
    # grip-targeted directions: the Gram of the grip rows only (wrist in the pipette frame), the rows a v15 steering would aim at
    rows = torch.as_tensor([f*NS+c for f in range(A0.L+1) for c in range(38, 47)], device=dev); Jg = J[:, rows]
    lg, Vg = torch.linalg.eigh((Jg.transpose(1, 2)@Jg).mean(0)); lg = lg.flip(0); rep['grip_eig_cum_frac'] = [round(float(x), 3) for x in (lg.cumsum(0)/lg.sum()).cpu().numpy()]
    Jr = Jraw.mean(0)
    np.savez(out/'analysis.npz', R_top=np.stack(R_all), pcs=pcs, kind=kte, take=W.take[W.sq_te], eig=lam.cpu().numpy(), V=Vv.cpu().numpy(), Jr=Jr.cpu().numpy(), grip_eig=lg.cpu().numpy(),
             mu=W.mu.cpu().numpy(), sd=W.sd.cpu().numpy(), finger_names=np.array(W.info['finger_names']))
    (out/'analysis.json').write_text(json.dumps(rep, indent=1)+'\n'); print(json.dumps({k: v for k, v in rep.items() if k != 'args'}, indent=1))


@torch.no_grad()
def steer(a):
    """open-loop steering at the PREDICTOR level (the paper's mechanism, before any controller): on held-out pipette windows with a valid
    grip, request a change of the LAST predicted frame's grip (wrist in the pipette frame): axial (along the long axis) or azimuth (about it),
    solve eta from that context's Jacobian of the grip rows (least squares, ridge), sample Y with z + eta (same noise as the unsteered sample)
    and compare the realised change with the request; side effects = fingers / wrist / the other grip components."""
    dev = 'cuda'; out = Path(a.run); ck = torch.load(out/'model.pt', map_location=dev, weights_only=False); A0 = argparse.Namespace(**ck['args'])
    W = Windows(A0.data, A0.P, A0.H, A0.L, A0.holdout, dev, json.loads(A0.kind_w), resid=getattr(A0, 'resid', False)); W.mu, W.sd = ck['mu'].to(dev), ck['sd'].to(dev)
    W.mu_y, W.sd_y = ck.get('mu_y', ck['mu']).to(dev), ck.get('sd_y', ck['sd']).to(dev)
    net = SpectralSkill(A0.P, A0.H, A0.L, d=A0.d, e=A0.e, r=A0.r, m_hid=json.loads(getattr(A0, 'm_hid', '[1024, 1024]'))).to(dev); net.load_state_dict(ck['net']); net.eval()
    g = torch.Generator(device=dev); g.manual_seed(1)
    te = W.te[(W.kte <= 2) & W.om[W.te+A0.H+A0.L] & W.om[W.te+A0.H]]; te = te[torch.randperm(len(te), device=dev, generator=g)[:a.n]]
    ((X, mX), (B, mB), (Y, mY)), xr, m = W.batch(0, anchors=te); n = len(te); z = net.enc(B, mB)
    sd = W.sd_y; last = A0.L*NS
    tau = torch.full((n,), a.level, dtype=torch.long, device=dev); Yt = net.alpha[a.level]*Y+net.sigma[a.level]*torch.randn(Y.shape, device=dev, generator=g)
    J = net.jac(X, mX, Yt, mY, tau)[:, last+38:last+47]*sd[38:47][None, :, None]   # (n, 9, d): raw grip units per unit z
    noise = torch.randn(n, A0.L+1, NS, device=dev, generator=g)
    def samp(zz):
        gg = torch.Generator(device=dev); gg.manual_seed(7); return W.raw_y(net.sample(X, mX, zz, mY, gg), xr)
    Y0 = samp(z); gp0 = Y0[:, -1, 38:41]; gr0 = Y0[:, -1, 41:47]
    def R6(x):
        a_, b_ = x[..., :3], x[..., 3:6]; a_ = a_/a_.norm(dim=-1, keepdim=True); b_ = b_-(a_*b_).sum(-1, keepdim=True)*a_; b_ = b_/b_.norm(dim=-1, keepdim=True)
        return torch.stack([a_, b_, torch.cross(a_, b_, dim=-1)], -1)
    res = {'n': n, 'level': a.level, 'requests': {}}
    zhat = torch.tensor([0., 0., 1.], device=dev)
    for kind_, vals in (('axial_mm', [-10., -5., 5., 10.]), ('azimuth_deg', [-10., -5., 5., 10.])):
        for v in vals:
            if kind_ == 'axial_mm': dp = torch.zeros(n, 3, device=dev); dp[:, 2] = v*1e-3; dR = torch.zeros(n, 6, device=dev)
            else:
                th = math.radians(v); dp = torch.cross(zhat.expand(n, 3), gp0, dim=-1)*th   # rotate the wrist about the pipette axis
                Rg = R6(gr0); dR = torch.cat([torch.cross(zhat.expand(n, 3), Rg[..., 0], dim=-1), torch.cross(zhat.expand(n, 3), Rg[..., 1], dim=-1)], -1)*th
            tgt = torch.cat([dp, dR], -1)[..., None]   # (n, 9, 1)
            Jt = J; lam_ = a.ridge*torch.eye(net.d, device=dev)
            eta = torch.linalg.solve(Jt.transpose(1, 2)@Jt+lam_, Jt.transpose(1, 2)@tgt)[..., 0]   # (n, d)
            Y1 = samp(z+eta); gp1 = Y1[:, -1, 38:41]
            if kind_ == 'axial_mm': real = (gp1[:, 2]-gp0[:, 2])*1e3; other = (gp1[:, :2]-gp0[:, :2]).norm(dim=-1)*1e3
            else:
                az0 = torch.atan2(gp0[:, 1], gp0[:, 0]); az1 = torch.atan2(gp1[:, 1], gp1[:, 0]); real = torch.rad2deg(torch.atan2(torch.sin(az1-az0), torch.cos(az1-az0)))
                other = (gp1[:, 2]-gp0[:, 2]).abs()*1e3
            fing = torch.rad2deg((Y1[:, -1, :20]-Y0[:, -1, :20]).abs().mean(-1)); wr = (Y1[:, -1, 20:23]-Y0[:, -1, 20:23]).norm(dim=-1)*1e3
            q = lambda x: [round(float(x_), 2) for x_ in torch.quantile(x, torch.tensor([.1, .5, .9], device=dev))]
            res['requests']['%s %+g' % (kind_, v)] = {'realised_p10_50_90': q(real), 'ratio_median': round(float((real/v).median()), 2),
                                                     'other_grip_change_p50': round(float(other.median()), 2), 'finger_change_deg_p50': round(float(fing.median()), 2),
                                                     'wrist_change_mm_p50': round(float(wr.median()), 1), 'eta_norm_p50': round(float(eta.norm(dim=-1).median()), 2)}
    (out/'steer.json').write_text(json.dumps(res, indent=1)+'\n'); print(json.dumps(res, indent=1))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); sp = p.add_subparsers(dest='cmd', required=True)
    t = sp.add_parser('train'); t.add_argument('data'); t.add_argument('out'); t.add_argument('--P', type=int, default=6); t.add_argument('--H', type=int, default=15)
    t.add_argument('--L', type=int, default=15); t.add_argument('--d', type=int, default=16); t.add_argument('--e', type=int, default=128); t.add_argument('--r', type=int, default=32)
    t.add_argument('--steps', type=int, default=20000); t.add_argument('--batch', type=int, default=1024); t.add_argument('--lr', type=float, default=3e-4)
    t.add_argument('--w-sig', type=float, default=10.); t.add_argument('--w-bot', type=float, default=1e-3); t.add_argument('--holdout', type=float, default=.15)
    t.add_argument('--kind-w', default='{"pickup": 0.3, "rotate": 0.2, "vertical": 0.15, "rack": 0.15, "twist": 0.2}'); t.add_argument('--seed', type=int, default=0)
    t.add_argument('--resid', action='store_true'); t.add_argument('--m-hid', default='[1024, 1024]'); t.add_argument('--wd', type=float, default=1e-4)
    an = sp.add_parser('analyse'); an.add_argument('run'); an.add_argument('--n-ctx', type=int, default=4096); an.add_argument('--top', type=int, default=8)
    an.add_argument('--levels', default='2,3,4,5')
    st = sp.add_parser('steer'); st.add_argument('run'); st.add_argument('--n', type=int, default=2048); st.add_argument('--level', type=int, default=3)
    st.add_argument('--ridge', type=float, default=1e-6)
    a = p.parse_args(); {'train': train, 'analyse': analyse, 'steer': steer}[a.cmd](a)
