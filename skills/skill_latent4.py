"""(12-06) Four-skill latent on the glove release (rotate / vertical / grasp / flip; data = skills/build_skill4_data.py).

User: "learn a latent space to distinguish these four skills where the skills of same name sitting close to each other and different skills
are separated on the latent space ... encoder encodes a 16-frame action window into a 64-d z, the decoder predicts the next window from
the past context and z".

Windows (30 Hz): anchor k; context X = x[k-P+1 .. k], executed window B = x[k .. k+H-1] (H = 16 frames = 0.53 s), target
Y = x[k+H .. k+H+L] (L+1 = 16 frames). Every frame is in the ANCHOR frame (origin = wrist position at k, yaw = heading of the wrist z axis
at k, z up). Per frame (29): fingers 20 | wrist pos 3, wrist rot 6 (first two columns). The wrist channels are masked where the release
marks the wrist unusable (zeroed in the inputs + a per-frame validity bit, left out of the loss).

Model = the spectral skill model (skills/spectral_skills.py, SpectralSkill): z = E(B); a small v-prediction diffusion over the residual
Y - x_k whose denoiser is affine in z, D = M(Y^tau)^T F(X)^T (A z + b), so the spectral directions (eigenvectors of mean J^T J) stay
available. The decoder never sees B: everything it learns about the executed motion comes through z.

Separation (--mode sup, default): z follows a 4-component Gaussian mixture with FIXED centres mu_c = r e_c (first four axes,
|mu_c - mu_c'| = r sqrt 2) and covariance s^2 I (s = --within-sd):
  * classification: cross-entropy of the mixture posterior, logits_c = -|z - mu_c|^2 / (2 s^2) (label = the take's skill)
  * shape: SIGReg (Epps-Pulley, as in spectral_skills) on (z - mu_y) / s within each skill -> each skill is ~N(mu_c, s^2 I)
In 64-d two same-skill windows are ~ s sqrt(128) = 11.3 s apart and two skill centres r sqrt 2 = 5.7 apart (r = 4): s = 1 (v1) is only
linearly separable (silhouette 0.08), s = 0.25 puts every window much closer to its own skill than to any other.
So a skill is sampled as mu_c + s N(0, I); the 60 axes beyond the first four (and the spread around mu_c) carry the within-skill motion
(phase, speed, style) that the predictor needs. --mode unsup = the plain spectral model (global SIGReg, no labels) for comparison.
Wrist dropout (--wrist-drop): the wrist channels of B are hidden on a random fraction of training windows, so the encoder can also
place finger-only windows (flip 2 / 8 and rotate 20 have no wrist at all; without dropout "wrist missing" would be a flip / rotate cue).

Held out: whole takes (--hold), evaluated at speed 1.
   python skills/skill_latent4.py train skills/data/skill4_series.npz skills/runs/sl4_sup
   python skills/skill_latent4.py analyse skills/runs/sl4_sup            (+ figures: skills/plot_latent4.py)
Chosen setting (12-06): --within-sd 0.15 --steps 6000 (the predictor overfits the takes after ~4k steps: held-out v-loss 0.35 -> 0.51 at
30k, classification unchanged). Final model on all 56 takes: skills/runs/sl4_final (--hold ''); use it through SkillEncoder below."""
import argparse, json, math, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as Fn
sys.path.insert(0, str(Path(__file__).resolve().parent))
from spectral_skills import SpectralSkill, sigreg, ang_deg

KINDS = ['rotate', 'vertical', 'grasp', 'flip']; NS = 29; WR = list(range(20, 29))
HOLD = 'rotate_6,rotate_12,rotate_17,vertical_8,vertical_15,vertical_19,grasp_3,grasp_8,flip_3,flip_10'


class Windows:
    def __init__(self, path, P, H, L, hold, dev, frel=False):
        z = np.load(path); self.info = json.loads(str(z['info'])); self.P, self.H, self.L = P, H, L; self.dev = dev; self.frel = frel
        T = lambda k: torch.as_tensor(z[k], device=dev)
        self.q, self.wp, self.wR, self.wm = T('q').float(), T('wp').float(), T('wR').float(), T('wm').bool()
        st, ln = z['starts'], z['lens']; self.kind = z['kind']; self.take = z['take']; self.speed = z['speed']
        hold = set(x for x in hold.split(',') if x); self.hold = sorted(hold); self.starts, self.lens = st, ln
        self.lab = torch.as_tensor(np.repeat([KINDS.index(k) for k in self.kind], ln), device=dev)   # per-frame skill id
        tr, te, ktr, kte, sq_te, k_te = [], [], [], [], [], []
        for i, (s, n) in enumerate(zip(st, ln)):
            k = np.arange(P-1, n-(H+L)); c = KINDS.index(self.kind[i])
            if self.take[i] in hold:
                if self.speed[i] == 1.: te.append(s+k); kte += [c]*len(k); sq_te += [i]*len(k); k_te.append(k)
            else: tr.append(s+k); ktr += [c]*len(k)
        self.tr = torch.as_tensor(np.concatenate(tr), device=dev); self.ktr = torch.as_tensor(ktr, device=dev)
        if te:
            self.te = torch.as_tensor(np.concatenate(te), device=dev); self.kte = torch.as_tensor(kte, device=dev)
            self.sq_te = np.array(sq_te); self.k_te = np.concatenate(k_te)
        else:   # no held-out takes (final model): log on a fixed random subset of the training windows
            g = torch.Generator(device=dev); g.manual_seed(0); sel = torch.randperm(len(self.tr), device=dev, generator=g)[:20000]
            self.te, self.kte = self.tr[sel], self.ktr[sel]; self.sq_te = None; self.k_te = None
        cnt = torch.bincount(self.ktr, minlength=len(KINDS)).float(); self.p_tr = (1./cnt.clamp(min=1))[self.ktr]; self.p_tr = self.p_tr/self.p_tr.sum()
        self.off = torch.arange(-P+1, H+L+1, device=dev)
        self.mu = torch.zeros(NS, device=dev); self.sd = torch.ones(NS, device=dev)
        x, m = self.build(self.tr[torch.randint(len(self.tr), (20000,), device=dev)])
        for c in range(NS):
            v = x[..., c][m] if c in WR else x[..., c].reshape(-1)
            self.mu[c] = v.mean(); self.sd[c] = v.std().clamp(min=1e-3)
        self.mu_y, self.sd_y = self.mu.clone(), self.sd.clone()   # residual targets Y - x_k
        d = x[:, P-1+H:]-x[:, P-1:P]; md = m[:, P-1+H:] & m[:, P-1:P]
        for c in range(NS):
            v = d[..., c][md] if c in WR else d[..., c].reshape(-1)
            self.mu_y[c] = v.mean(); self.sd_y[c] = v.std().clamp(min=1e-4)

    def build(self, anchors):
        """raw per-frame states (n, P+H+L, 29) in the anchor frame + wrist validity (n, P+H+L)"""
        ix = anchors[:, None]+self.off[None]; k = anchors
        zax = self.wR[k][:, :, 2]; yaw = torch.atan2(zax[:, 1], zax[:, 0]); c, s = torch.cos(yaw), torch.sin(yaw)
        Ry = torch.zeros(len(k), 3, 3, device=self.dev); Ry[:, 0, 0] = c; Ry[:, 0, 1] = -s; Ry[:, 1, 0] = s; Ry[:, 1, 1] = c; Ry[:, 2, 2] = 1.
        RyT = Ry.transpose(1, 2)[:, None]; o = self.wp[k][:, None]
        wp = (RyT@(self.wp[ix]-o)[..., None])[..., 0]; wR = RyT@self.wR[ix]
        q = self.q[ix]-self.q[k][:, None] if self.frel else self.q[ix]   # (12-06) finger_rel: finger motion since the anchor frame, no absolute posture
        x = torch.cat([q, wp, wR[..., :, 0], wR[..., :, 1]], -1); m = self.wm[ix] & self.wm[k][:, None]
        x[..., WR] = torch.where(m[..., None], x[..., WR], torch.zeros_like(x[..., WR]))
        return x, m

    def norm(self, x, m):
        xn = (x-self.mu)/self.sd; xn[..., WR] = torch.where(m[..., None], xn[..., WR], torch.zeros_like(xn[..., WR])); return xn

    def split(self, xn, m, x):
        P, H = self.P, self.H
        my = m[:, P-1+H:] & m[:, P-1:P]; yn = (x[:, P-1+H:]-x[:, P-1:P]-self.mu_y)/self.sd_y
        yn[..., WR] = torch.where(my[..., None], yn[..., WR], torch.zeros_like(yn[..., WR]))
        return (xn[:, :P], m[:, :P]), (xn[:, P-1:P-1+H], m[:, P-1:P-1+H]), (yn, my)

    def raw_y(self, yn, x): return yn*self.sd_y+self.mu_y+x[:, self.P-1:self.P]

    def batch(self, n, test=False, anchors=None, amp=None):
        if anchors is None: anchors = self.te[torch.randint(len(self.te), (n,), device=self.dev)] if test else self.tr[torch.multinomial(self.p_tr, n, replacement=True)]
        x, m = self.build(anchors)
        if amp is not None:   # (12-06 --amp-aug, finger_rel only) the same motion pattern, smaller: fingers anchor + amp x (motion since the anchor)
            x = x.clone(); x[..., :20] = x[..., :20]*amp[:, None, None]
        return self.split(self.norm(x, m), m, x), x, m, anchors


def protos(d, r, dev): P_ = torch.zeros(len(KINDS), d, device=dev); P_[range(len(KINDS)), range(len(KINDS))] = r; return P_


def hide_wrist(B, mB, drop):
    """hide the wrist channels of the encoder window on rows `drop` (bool, n)"""
    mB = mB & ~drop[:, None]; B = B.clone(); B[..., WR] = torch.where(mB[..., None], B[..., WR], torch.zeros_like(B[..., WR])); return B, mB


def pred_loss(net, X, mX, z, Y, mY, g=None):
    n = len(z); tau = torch.randint(net.nlev, (n,), device=z.device, generator=g); eps = torch.randn(Y.shape, device=z.device, generator=g)
    Yt = net.alpha[tau][:, None, None]*Y+net.sigma[tau][:, None, None]*eps
    D = net.denoise(X, mX, z, Yt, mY, tau); vt = net.alpha[tau][:, None, None]*eps-net.sigma[tau][:, None, None]*Y
    wm = torch.ones_like(Y); wm[..., WR] = mY[..., None].float()
    return (((D-vt)**2)*wm).sum()/wm.sum()


def logits_of(z, Pm, sw): return -.5*((z[:, None]-Pm[None])**2).sum(-1)/sw**2   # mixture posterior, within-skill sd sw


def latent_losses(z, k, mode, Pm, sw=1.):
    if mode == 'unsup': return z.new_zeros(()), sigreg(z), z.new_zeros(())
    logits = logits_of(z, Pm, sw); lcls = Fn.cross_entropy(logits, k)
    ls = torch.stack([sigreg((z[k == c]-Pm[c])/sw) for c in range(len(KINDS)) if (k == c).sum() > 8]).mean()
    return lcls, ls, (logits.argmax(1) == k).float().mean()


def make_net(a): return SpectralSkill(a.P, a.H, a.L, d=a.d, e=a.e, r=a.r, hid=tuple(json.loads(a.hid)), m_hid=tuple(json.loads(a.m_hid)), ns=NS)


# ----------------------------------------------------------------------------------------------------------------------------- train
def train(a):
    dev = 'cuda'; torch.manual_seed(a.seed); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    assert not getattr(a, 'amp_aug', 0) or a.finger_rel, '--amp-aug needs --finger-rel'
    W = Windows(a.data, a.P, a.H, a.L, a.hold, dev, frel=a.finger_rel); net = make_net(a).to(dev); Pm = protos(a.d, a.proto_r, dev)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps, pct_start=.05)
    print('windows train %d test %d (held-out takes %s) | params %.1fM | dimY %d | mode %s' % (len(W.tr), len(W.te), W.hold, sum(p.numel() for p in net.parameters())/1e6,
          net.dimY, a.mode), flush=True)
    log = open(out/'train.jsonl', 'w'); t0 = time.time(); g = torch.Generator(device=dev); g.manual_seed(123)
    for it in range(1, a.steps+1):
        amp = torch.exp(math.log(a.amp_aug)*torch.rand(a.batch, device=dev)) if a.amp_aug > 0 else None   # log-uniform in [amp_aug, 1]
        ((X, mX), (B, mB), (Y, mY)), _, _, anc = W.batch(a.batch, amp=amp); k = W.lab[anc]
        B, mB = hide_wrist(B, mB, torch.rand(a.batch, device=dev) < a.wrist_drop)
        z = net.enc(B, mB); lp = pred_loss(net, X, mX, z, Y, mY); lcls, lsig, acc = latent_losses(z, k, a.mode, Pm, a.within_sd)
        loss = lp+a.w_cls*lcls+a.w_sig*lsig
        opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); sched.step()
        if it % 250 == 0 or it == a.steps:
            net.eval()
            with torch.no_grad():
                ((X, mX), (B, mB), (Y, mY)), _, _, anc = W.batch(4096, test=True); kt = W.lab[anc]; z = net.enc(B, mB)
                te = float(pred_loss(net, X, mX, z, Y, mY, g)); te0 = float(pred_loss(net, X, mX, torch.zeros_like(z), Y, mY, g))
                Bf, mBf = hide_wrist(B, mB, torch.ones(len(B), dtype=torch.bool, device=dev)); zf = net.enc(Bf, mBf)
                acc_te = float((((z[:, None]-Pm[None])**2).sum(-1).argmin(1) == kt).float().mean())
                acc_f = float((((zf[:, None]-Pm[None])**2).sum(-1).argmin(1) == kt).float().mean())
                small = {}
                for s_ in ((a.amp_aug, .3) if a.amp_aug > 0 else (.3,)):   # held-out windows shrunk to s_ x the motion, fingers only (the robot setting)
                    (_, (Bs, mBs), _), _, _, _ = W.batch(4096, test=True, anchors=anc, amp=torch.full((len(anc),), float(s_), device=dev))
                    Bs, mBs = hide_wrist(Bs, mBs, torch.ones(len(Bs), dtype=torch.bool, device=dev)); zs = net.enc(Bs, mBs)
                    small['acc_test_fingers_x%.2f' % s_] = round(float((((zs[:, None]-Pm[None])**2).sum(-1).argmin(1) == kt).float().mean()), 3)
            net.train()
            row = {'it': it, 'loss_pred': round(float(lp), 5), 'cls': round(float(lcls), 4), 'sigreg': round(float(lsig), 5), 'acc_train': round(float(acc), 3),
                   'acc_test': round(acc_te, 3), 'acc_test_fingers_only': round(acc_f, 3), **small, 'z_rms': round(float(z.pow(2).mean().sqrt()), 3),
                   'test_pred': round(te, 5), 'test_pred_z0': round(te0, 5), 'lr': sched.get_last_lr()[0], 'min': round((time.time()-t0)/60, 1)}
            log.write(json.dumps(row)+'\n'); log.flush()
            if it % 2000 == 0 or it == a.steps: print(row, flush=True)
    torch.save({'net': net.state_dict(), 'args': vars(a), 'protos': Pm.cpu(), 'mu': W.mu.cpu(), 'sd': W.sd.cpu(), 'mu_y': W.mu_y.cpu(), 'sd_y': W.sd_y.cpu(),
                'kinds': KINDS, 'info': W.info}, out/'model.pt'); print('saved', out/'model.pt')


def load(run, dev='cuda'):
    ck = torch.load(Path(run)/'model.pt', map_location=dev, weights_only=False); A0 = argparse.Namespace(**ck['args'])
    W = Windows(A0.data, A0.P, A0.H, A0.L, A0.hold, dev, frel=getattr(A0, 'finger_rel', False)); W.mu, W.sd, W.mu_y, W.sd_y = [ck[k].to(dev) for k in ('mu', 'sd', 'mu_y', 'sd_y')]
    net = make_net(A0).to(dev); net.load_state_dict(ck['net']); net.eval(); return ck, A0, W, net, ck['protos'].to(dev)


class SkillEncoder:
    """standalone use of a trained run (no dataset needed): 16 raw frames -> z (64) + skill probabilities.
       enc = SkillEncoder('skills/runs/sl4_final'); z, p = enc(q, wp, wR, wm)
    q (n, H, 20) finger targets (rad, release order), wp (n, H, 3) wrist position (m), wR (n, H, 3, 3) wrist rotation (z-up world),
    wm (n, H) wrist validity (False -> fingers only). The first frame is the anchor (= x_k)."""
    def __init__(self, run, dev='cuda'):
        ck = torch.load(Path(run)/'model.pt', map_location=dev, weights_only=False); self.a = argparse.Namespace(**ck['args']); self.dev = dev
        self.net = make_net(self.a).to(dev); self.net.load_state_dict(ck['net']); self.net.eval()
        self.mu, self.sd, self.P_ = ck['mu'].to(dev), ck['sd'].to(dev), ck['protos'].to(dev); self.sw = getattr(self.a, 'within_sd', 1.); self.kinds = ck['kinds']

    @torch.no_grad()
    def __call__(self, q, wp, wR, wm=None):
        T = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=self.dev)
        q, wp, wR = T(q), T(wp), T(wR); wm = torch.ones(q.shape[:2], dtype=torch.bool, device=self.dev) if wm is None else torch.as_tensor(np.asarray(wm), device=self.dev).bool()
        zax = wR[:, 0, :, 2]; yaw = torch.atan2(zax[:, 1], zax[:, 0]); c, s = torch.cos(yaw), torch.sin(yaw)
        Ry = torch.zeros(len(q), 3, 3, device=self.dev); Ry[:, 0, 0] = c; Ry[:, 0, 1] = -s; Ry[:, 1, 0] = s; Ry[:, 1, 1] = c; Ry[:, 2, 2] = 1.
        RyT = Ry.transpose(1, 2)[:, None]; R_ = RyT@wR; p_ = (RyT@(wp-wp[:, :1])[..., None])[..., 0]
        if getattr(self.a, 'finger_rel', False): q = q-q[:, :1]
        x = torch.cat([q, p_, R_[..., :, 0], R_[..., :, 1]], -1); m = wm & wm[:, :1]
        xn = (x-self.mu)/self.sd; xn[..., WR] = torch.where(m[..., None], xn[..., WR], torch.zeros_like(xn[..., WR]))
        z = self.net.enc(xn, m); return z, torch.softmax(logits_of(z, self.P_, self.sw), -1)


# --------------------------------------------------------------------------------------------------------------------------- analyse
def errors(Yp, Y, m):
    """per-window errors: fingers mean over the predicted window (deg), wrist at its LAST frame (mm, deg; nan where masked)"""
    ok = m[:, -1]; nan = torch.full_like(ok, float('nan'), dtype=torch.float)
    return {'fingers_deg': torch.rad2deg((Yp[..., :20]-Y[..., :20]).abs().mean((1, 2))),
            'wrist_mm': torch.where(ok, (Yp[:, -1, 20:23]-Y[:, -1, 20:23]).norm(dim=-1)*1e3, nan),
            'wrist_deg': torch.where(ok, ang_deg(Yp[:, -1, 23:29], Y[:, -1, 23:29]), nan)}


@torch.no_grad()
def encode(net, W, anchors, hide=False, bs=8192):
    zs = []
    for i in range(0, len(anchors), bs):
        ((X, mX), (B, mB), _), _, _, _ = W.batch(0, anchors=anchors[i:i+bs])
        if hide: B, mB = hide_wrist(B, mB, torch.ones(len(B), dtype=torch.bool, device=W.dev))
        zs.append(net.enc(B, mB))
    return torch.cat(zs)


@torch.no_grad()
def analyse(a):
    dev = 'cuda'; out = Path(a.run); ck, A0, W, net, Pm = load(out, dev); g = torch.Generator(device=dev); g.manual_seed(0)
    assert W.sq_te is not None, 'analyse needs held-out takes'
    rep = {'run': str(out), 'args': ck['args']}; nk = len(KINDS)
    te, kte = W.te, W.kte; zt = encode(net, W, te); zf = encode(net, W, te, hide=True)
    tr1 = torch.as_tensor(np.concatenate([s+np.arange(A0.P-1, n-(A0.H+A0.L)) for s, n, tk, sp in zip(W.starts, W.lens, W.take, W.speed)
                                          if sp == 1. and tk not in set(W.hold)]), device=dev)
    ktr1 = W.lab[tr1]; ztr = encode(net, W, tr1)
    # 1. classification on the held-out takes: nearest skill centre (sup) or kNN-5 to the training windows (both modes)
    def conf(pred, lab):
        C = torch.zeros(nk, nk, dtype=torch.long); [C.__setitem__((i, j), int(((lab == i) & (pred == j)).sum())) for i in range(nk) for j in range(nk)]; return C
    def knn(zq):
        p = []
        for i in range(0, len(zq), 4096):
            d_ = torch.cdist(zq[i:i+4096], ztr); p.append(torch.mode(ktr1[d_.topk(5, largest=False).indices], 1).values)
        return torch.cat(p)
    res = {}
    for nm, zz in (('with_wrist', zt), ('fingers_only', zf)):
        r_ = {}
        if A0.mode == 'sup':
            pc = ((zz[:, None]-Pm[None])**2).sum(-1).argmin(1); C = conf(pc, kte); r_['centre_acc'] = round(float((pc == kte).float().mean()), 3)
            r_['centre_confusion(rows=true: %s)' % ','.join(KINDS)] = C.tolist()
        pk = knn(zz); r_['knn5_acc'] = round(float((pk == kte).float().mean()), 3); r_['knn5_confusion'] = conf(pk, kte).tolist()
        r_['knn5_per_take'] = {str(tk): round(float((pk == kte)[torch.as_tensor(W.take[W.sq_te] == tk, device=dev)].float().mean()), 3) for tk in W.hold}
        res[nm] = r_
    rep['classification_heldout_takes'] = res
    # 2. geometry: per-skill centroid, rms spread about it, centroid distances, silhouette (euclidean, held-out + train subsample)
    def geom(zz, kk):
        cen = torch.stack([zz[kk == c].mean(0) for c in range(nk)]); spr = [float((zz[kk == c]-cen[c]).pow(2).sum(-1).mean().sqrt()) for c in range(nk)]
        D = torch.cdist(cen, cen); off = D[~torch.eye(nk, dtype=torch.bool, device=dev)]
        return {'spread_rms': [round(x, 2) for x in spr], 'centroid_dist': [[round(float(x), 2) for x in r] for r in D], 'min_centroid_dist_over_mean_spread': round(float(off.min())/np.mean(spr), 2)}
    rep['geometry_heldout'] = geom(zt, kte); rep['geometry_train'] = geom(ztr, ktr1)
    try:
        from sklearn.metrics import silhouette_score
        si = torch.randperm(len(zt), generator=torch.Generator().manual_seed(0))[:6000]
        rep['silhouette_heldout'] = round(float(silhouette_score(zt[si.to(dev)].cpu().numpy(), kte[si.to(dev)].cpu().numpy())), 3)
    except ImportError: pass
    # 3. prediction on the held-out takes (sampled Y, DDIM from the same noise): true z vs the skill centre vs other substitutions
    n = min(len(te), a.n_pred); sel = torch.randperm(len(te), device=dev, generator=g)[:n]; anc = te[sel]; ks = kte[sel]; z = zt[sel]
    ((X, mX), (B, mB), (Y, mY)), xr, m, _ = W.batch(0, anchors=anc); Yr = xr[:, A0.P-1+A0.H:]
    perm = torch.randperm(n, device=dev, generator=g); same = torch.empty(n, dtype=torch.long, device=dev)
    for c in range(nk):   # shuffled within the same skill
        ii = torch.nonzero(ks == c)[:, 0]; same[ii] = ii[torch.randperm(len(ii), device=dev, generator=g)]
    other = (ks+1+torch.randint(nk-1, (n,), device=dev, generator=g)) % nk
    subs = {'z_true': z, 'z_fingers_only': zf[sel], 'z_shuffled_same_skill': z[same], 'z_shuffled_any': z[perm], 'z_zero': torch.zeros_like(z)}
    if A0.mode == 'sup': subs['z_true_skill_centre'] = Pm[ks]; subs['z_other_skill_centre'] = Pm[other]; subs['z_true_moved_to_other_skill'] = z-Pm[ks]+Pm[other]
    errs = {}
    for nm, zz in subs.items():
        gg = torch.Generator(device=dev); gg.manual_seed(7)
        Yp = torch.cat([net.sample(X[i:i+4096], mX[i:i+4096], zz[i:i+4096], mY[i:i+4096], gg) for i in range(0, n, 4096)])
        errs[nm] = errors(W.raw_y(Yp, xr), Yr, mY)
        if nm in ('z_true', 'z_shuffled_same_skill', 'z_true_skill_centre', 'z_zero'):   # ~ predictive mean: average of 8 samples (one sample also carries the sampling spread)
            Ym = 0.
            for s_ in range(8):
                gg = torch.Generator(device=dev); gg.manual_seed(100+s_)
                Ym = Ym+torch.cat([net.sample(X[i:i+4096], mX[i:i+4096], zz[i:i+4096], mY[i:i+4096], gg) for i in range(0, n, 4096)])/8
            errs[nm+'_mean8'] = errors(W.raw_y(Ym, xr), Yr, mY)
    xk = xr[:, A0.P-1:A0.P]; xk1 = xr[:, A0.P-2:A0.P-1]; st2 = torch.arange(A0.H+1, A0.H+A0.L+2, device=dev).float()[None, :, None]
    errs['baseline_hold_x_k'] = errors(xk.expand_as(Yr).clone(), Yr, mY); errs['baseline_const_vel_x_k'] = errors(xk+(xk-xk1)*st2, Yr, mY)
    tab = {}
    for nm, e in errs.items():
        tab[nm] = {}
        for k_, v in e.items():
            v = v.cpu().numpy(); kn = ks.cpu().numpy(); tab[nm][k_] = {'all': round(float(np.nanmedian(v)), 2), **{kd: round(float(np.nanmedian(v[kn == i])), 2) for i, kd in enumerate(KINDS)}}
    rep['prediction_heldout_median'] = tab
    np.savez(out/'analysis.npz', z_te=zt.cpu().numpy(), zf_te=zf.cpu().numpy(), k_te=kte.cpu().numpy(), take_te=W.take[W.sq_te], t_te=W.k_te/30.,
             z_tr=ztr.cpu().numpy(), k_tr=ktr1.cpu().numpy(), protos=Pm.cpu().numpy(), kinds=np.array(KINDS))
    (out/'analysis.json').write_text(json.dumps(rep, indent=1)+'\n'); print(json.dumps({k: v for k, v in rep.items() if k != 'args'}, indent=1))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); sp = p.add_subparsers(dest='cmd', required=True)
    t = sp.add_parser('train'); t.add_argument('data'); t.add_argument('out'); t.add_argument('--P', type=int, default=8); t.add_argument('--H', type=int, default=16)
    t.add_argument('--L', type=int, default=15); t.add_argument('--d', type=int, default=64); t.add_argument('--e', type=int, default=128); t.add_argument('--r', type=int, default=16)
    t.add_argument('--hid', default='[1024, 512, 256]'); t.add_argument('--m-hid', default='[512, 512]')
    t.add_argument('--steps', type=int, default=30000); t.add_argument('--batch', type=int, default=1024); t.add_argument('--lr', type=float, default=3e-4)
    t.add_argument('--wd', type=float, default=.01); t.add_argument('--seed', type=int, default=0); t.add_argument('--hold', default=HOLD)
    t.add_argument('--mode', choices=['sup', 'unsup'], default='sup'); t.add_argument('--proto-r', type=float, default=4.)
    t.add_argument('--w-cls', type=float, default=1.); t.add_argument('--w-sig', type=float, default=10.); t.add_argument('--wrist-drop', type=float, default=.2)
    t.add_argument('--finger-rel', action='store_true', help='fingers enter as the motion since the window start (no absolute posture): for a robot hand whose posture differs from the demos')
    t.add_argument('--amp-aug', type=float, default=0., help='(12-06) with --finger-rel: shrink each training window\'s finger motion by a log-uniform factor in [amp_aug, 1] (same pattern, smaller), so a small robot motion still maps to its skill')
    t.add_argument('--within-sd', type=float, default=1., help='sd of each skill about its centre (per axis); 64-d: same-skill pairs are ~11.3 sd apart')
    an = sp.add_parser('analyse'); an.add_argument('run'); an.add_argument('--n-pred', type=int, default=8192)
    a = p.parse_args(); {'train': train, 'analyse': analyse}[a.cmd](a)
