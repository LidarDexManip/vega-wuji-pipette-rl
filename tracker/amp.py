"""(11-25, user: "instead of direct tracking error, could we use AMP (adversarial motion prior) style adversarial reward?"; "do this: v7 as
the AMP data") Adversarial motion prior for train_tracker.py (config key "amp"), after Peng et al. 2021 (least-squares discriminator,
gradient penalty on the demo samples, style reward max(0, 1 - 0.25 (D - 1)^2)).

State features (the same in sim and in tracker/amp_demo_v7.py; the set is read from the demo file's names): the 20 right finger joints, then
  rest block (amp_demo_v7_rest.npz, 29 in all; 11-25, user: "the pipette term = its movement relative to its beginning state rather than
    relative to the hand; the discriminator only looks at the hand joint angles and the pipette's relative motion"): pipette displacement since
    its rest pose H^T (p - p0) (3) | its rotation since rest, world frame, H^T (R R0^T) H: z and x columns (6). Rest pose per world = the
    reference's frame-0 pipette pose under that world's holder placement (vega_extras.ref_o(env, 'right', 0)); H = gravity-aligned frame of it
    (z world up, x the horizontal heading of the rest pipette axis).
  optional finger velocity block right after the angles (amp_demo_v7_restv.npz, 49 in all; 11-25, user: "also add the hand joint velocities"):
    the 20 finger joint velocities (sim qvel; demo: derivative of the smoothed angle spline in sim time).
  or wrist block (amp_demo_v7.npz, kin_p01g1e_amp, 31): pipette origin in the right wrist frame (3) | its z and x axes in the wrist frame (6) |
    lift above the reference rest height (m) | cos(tilt).
(11-28, user: "do 1 and 2" = AMP stops judging the fingers after the lift + a wide finger goal kernel; the 10 left demos all END 32-37 deg
from the mirrored v15 fingers, so AMP held the fingers on the demo grip) mask_fingers_lifted_m (config, default None): in every state whose
pipette is >= that far above its rest (the rest block's pip_dz_h, the same test in the demos and in sim) the finger angles and velocities are
replaced by the demo mean (0 after normalisation), so the discriminator cannot tell agent from demo by the fingers once the pipette is up.
The discriminator sees transitions (s_t, s_t+1) at the policy's 50 Hz, normalised with the demo mean / std (std floor --std_floor).

In train_tracker: the env's reward hook adds w x reward_scale x r_style (logged as reward/amp, raw/amp) for the transition from the
previous control step's state (after the reset of a world that ended) to the state just stepped; every such transition goes into an
agent ring buffer; after each PPO update the discriminator takes `updates` Adam steps on minibatches of agent / demo transitions.
Config {"demo": path, "w": 30, "lr": 1e-4, "hidden": [512, 256], "gp": 5, "logit_reg": 0.05, "wd": 1e-4, "updates": 8, "batch": 4096,
"buffer": 524288, "until_s": null (reference s), "features": null | [names to keep], "demo_noise": 0 (std, normalised units, added to demo inputs), "std_floor": 0.01,
"reward": "ls" | "logit", "reward_max": 1.5}.
Style reward (11-25, user: "weaken the discriminator; the non-saturating reward"): "ls" = max(0, 1 - 0.25 (D - 1)^2) (Peng et al.; 0 and no
gradient for D <= -1, where g1e's agent sat); "logit" = softplus(D) / softplus(1) = -log(1 - sigmoid(D)) normalised to 1 at the demo target
D = +1, capped at reward_max: monotone, gradient sigmoid(D) > 0 everywhere (D = -1: 0.24, D = -3: 0.04 per unit D before the normalisation).
Logged per PPO iteration over the AMP-active transitions: amp_clip_frac (share with D <= -1, i.e. 0 under "ls"), amp_d_active, amp_r_active.
Multi-GPU: gradients averaged over the ranks, parameters broadcast from rank 0 at start."""
import numpy as np, torch
from torch import nn

BLOCKS = {'rest': ['pip_dx_h', 'pip_dy_h', 'pip_dz_h', 'pip_drz_x', 'pip_drz_y', 'pip_drz_z', 'pip_drx_x', 'pip_drx_y', 'pip_drx_z'],
          'wrist': ['pip_x_w', 'pip_y_w', 'pip_z_w', 'pip_zax_x', 'pip_zax_y', 'pip_zax_z', 'pip_xax_x', 'pip_xax_y', 'pip_xax_z'], 'lift': ['lift'], 'cos_tilt': ['cos_tilt']}


def heading(R0):   # (N, 3, 3) rest rotations -> gravity-aligned frames: columns x = horizontal heading of the pipette axis, y = z x x, z = world up
    h = torch.nn.functional.normalize(torch.cat([R0[:, :2, 2], torch.zeros_like(R0[:, :1, 2])], 1), dim=1); z = torch.zeros_like(h); z[:, 2] = 1.
    return torch.stack([h, torch.cross(z, h, dim=1), z], 2)


DEF = dict(w=30., lr=1e-4, hidden=[512, 256], gp=5., logit_reg=.05, wd=1e-4, updates=8, batch=4096, buffer=524288, features=None, demo_noise=0., std_floor=.01, until_s=None,
           reward='ls', reward_max=1.5, mask_fingers_lifted_m=None, finger_rel=False, dq_std_floor=1e-4, jump=None)
# (12-01, user: "rather than just using a single step, I'm thinking about using multiple steps ... a few step to the future would be wiser"; picked the
# WM-AMP report's P1 design "D1 + jump Dn, n in {4,8,16}" with the reward at the END of the window) jump = {"n": [4, 8, 16], "w": 0.5}: a second
# discriminator Dn sees the two ends of an n-step window (s_t+1-n, s_t+1) + a one-hot of n (n random per world and step among the sizes that fit in the
# episode so far; with finger_rel the fingers enter as dq_n = q_t+1 - q_t+1-n, normalised per n with the demo's own windows). The window ends at the
# state just stepped, so it is computed online and causally; GAE (gamma 0.99, lambda 0.95, ~17 steps) passes it back to the actions inside the window,
# i.e. a_t is judged by how the next n steps unfold. Style reward = (1 - w) r1 + w rn (r1 alone until an episode has 4 states). Demo windows only inside
# contiguous demo segments (s_next[i] == s[i+1]); windows never cross an episode reset (env.episode_length_buf == 0 after the resets).
# (12-01, user: "instead of absolute motion of finger joint, a relative motion from the last timestep plus the velocity is a better way to do AMP and can
# be used for the entire episode rather than taking out before 5cm lift") finger_rel: the discriminator input of a transition (s_t, s_t+1) is
# [dq = q_t+1 - q_t of the 20 finger joints | s_t | s_t+1 without the 20 absolute finger angles] instead of [s_t | s_t+1]: it judges how the fingers move
# (dq + the velocities), not the grip shape (the 10 left demos end 32-37 deg from v15m, which is why mask_fingers_lifted_m existed), so it can stay on
# for the whole episode. dq is normalised with the demo's own dq mean / std (floor dq_std_floor rad: a 20 ms step moves ~0.005 rad, below std_floor).
# The other features (finger velocities, pipette blocks) are unchanged. Excludes mask_fingers_lifted_m.
SP1 = 1.3132616875182228   # softplus(1)


class AMP:
    def __init__(self, env, cfg, demo_path, ws=1):
        self.env = env; self.cfg = {**DEF, **cfg}; self.ws = ws; dev = env.device; self.dev = dev
        z = np.load(demo_path); names = [str(n) for n in z['names']]
        keep = self.cfg['features'] or names; self.keep = [names.index(n) for n in keep]; self.names = keep
        acts = env.action_names; self.qi = torch.as_tensor([int(env.aq[acts.index(n)]) for n in names[:20]], device=dev)   # qpos address per finger joint
        self.vi = torch.as_tensor([int(env.av[acts.index(n)]) for n in names[:20]], device=dev)   # qvel (dof) address per finger joint
        BL = {**BLOCKS, 'fvel': [n+'_vel' for n in names[:20]]}; rest = names[20:]; self.blocks = []
        while rest:
            b = next((k for k, v in BL.items() if rest[:len(v)] == v), None); assert b, f'unknown AMP features {rest}'
            self.blocks.append(b); rest = rest[len(BL[b]):]
        r = np.load(env.task/'reference.npz'); self.z_rest = float(np.asarray(r['pipette_rest'])[2, 3])
        S, S2 = (torch.as_tensor(z[k][:, self.keep], dtype=torch.float32, device=dev) for k in ('s', 's_next'))
        self.mu = S.mean(0); self.sd = S.std(0).clamp(min=float(self.cfg['std_floor']))
        self.fm_thr = self.cfg.get('mask_fingers_lifted_m'); self.fm_frac = None
        if self.fm_thr is not None:   # (11-28) finger columns (angles + velocities) masked while the pipette is up
            fn_ = set(names[:20])|{n+'_vel' for n in names[:20]}; self.fm_cols = torch.as_tensor([i for i, n in enumerate(self.names) if n in fn_], device=dev)
            assert 'pip_dz_h' in self.names, 'mask_fingers_lifted_m needs the rest block (pip_dz_h)'; self.fm_iz = self.names.index('pip_dz_h')
            self.fm_frac = float((S[:, self.fm_iz] >= float(self.fm_thr)).float().mean()); S, S2 = self._fmask(S), self._fmask(S2)
        self.rel = bool(self.cfg.get('finger_rel'))
        if self.rel:
            assert self.fm_thr is None, 'finger_rel excludes mask_fingers_lifted_m (the relative finger motion stays on over the whole episode)'
            fq_ = [i for i, n in enumerate(self.names) if n in set(names[:20])]; assert len(fq_) == 20, f'finger_rel needs the 20 finger angles in features ({len(fq_)})'
            self.fq = torch.as_tensor(fq_, device=dev); self.nq = torch.as_tensor([i for i in range(len(self.names)) if i not in set(fq_)], device=dev)
            dQ = S2[:, self.fq]-S[:, self.fq]; self.dq_mu = dQ.mean(0); self.dq_sd = dQ.std(0).clamp(min=float(self.cfg['dq_std_floor']))
        self.demo = self.pair(S, S2); F = self.demo.shape[1]
        self.D, self.out, self.opt = self._net(F)
        self.buf = torch.zeros(int(self.cfg['buffer']), F, device=dev); self.n = 0; self.ptr = 0; self.prev = None
        self.w = float(self.cfg['w']); self.st = {}
        self.J = self.cfg.get('jump'); self.f_cur = None
        if self.J:   # (12-01) jump discriminator Dn on n-step windows (see the note at DEF)
            self.jn = [int(n_) for n_ in self.J['n']]; self.jw = float(self.J.get('w', .5)); K = len(self.jn); Lh = max(self.jn)
            self.jn_t = torch.as_tensor(self.jn, device=dev)
            seg = torch.cat([torch.zeros(1, device=dev), ((S[1:]-S2[:-1]).abs().amax(1) > 1e-6).float().cumsum(0)])   # contiguous demo segment id per transition
            Xs, self.jcnt, self.joff, mus, sds = [], [], [], [], []
            for k_, n_ in enumerate(self.jn):
                i_ = torch.arange(len(S)-n_+1, device=dev); i_ = i_[seg[i_] == seg[i_+n_-1]]; A_, B_ = S[i_], S2[i_+n_-1]
                if self.rel: dQ_ = B_[:, self.fq]-A_[:, self.fq]; mus.append(dQ_.mean(0)); sds.append(dQ_.std(0).clamp(min=float(self.cfg['dq_std_floor'])))
                Xs.append((A_, B_, k_)); self.jcnt.append(len(i_))
            if self.rel: self.dqn_mu, self.dqn_sd = torch.stack(mus), torch.stack(sds)
            self.demo_n = torch.cat([self.pairn(A_, B_, torch.full((len(A_),), k_, device=dev, dtype=torch.long)) for A_, B_, k_ in Xs])
            self.joff = torch.as_tensor(np.cumsum([0]+self.jcnt[:-1]), device=dev); self.jcnt_t = torch.as_tensor(self.jcnt, device=dev)
            Fn = self.demo_n.shape[1]; self.Dn, self.outn, self.optn = self._net(Fn)
            self.bufn = torch.zeros(int(self.cfg['buffer']), Fn, device=dev); self.nn_ = 0; self.ptrn = 0
            N_ = env.num_envs; self.hist = torch.zeros(N_, Lh, len(self.keep), device=dev); self.hcnt = torch.zeros(N_, dtype=torch.long, device=dev); self.hg = 0
        if ws > 1:
            import torch.distributed as dist
            for p in self.D.parameters(): dist.broadcast(p.data, 0)
            if self.J:
                for p in self.Dn.parameters(): dist.broadcast(p.data, 0)

    def _net(self, F):   # discriminator MLP + Adam (weight decay on the hidden layers only), as before
        H = list(self.cfg['hidden']); L = []; i = F
        for h in H: L += [nn.Linear(i, h), nn.ReLU()]; i = h
        out = nn.Linear(i, 1); D = nn.Sequential(*L, out).to(self.dev)
        opt = torch.optim.Adam([{'params': [p for p in D.parameters() if p is not out.weight and p is not out.bias], 'weight_decay': float(self.cfg['wd'])},
                                {'params': [out.weight, out.bias]}], lr=float(self.cfg['lr']))
        return D, out, opt

    def pairn(self, a, b, k):   # (12-01) jump discriminator input of the window a -> b (raw features), k = index of n in self.jn
        if self.rel:
            dq = ((b[:, self.fq]-a[:, self.fq]-self.dqn_mu[k])/self.dqn_sd[k]).clamp(-10., 10.)
            x = torch.cat([dq, self.norm(a)[:, self.nq], self.norm(b)[:, self.nq]], 1)
        else: x = torch.cat([self.norm(a), self.norm(b)], 1)
        return torch.cat([x, torch.nn.functional.one_hot(k, len(self.jn)).float()], 1)

    def norm(self, s): return ((s-self.mu)/self.sd).clamp(-10., 10.)

    def pair(self, a, b):   # discriminator input of the transition a -> b (raw features)
        if not self.rel: return torch.cat([self.norm(a), self.norm(b)], 1)
        dq = ((b[:, self.fq]-a[:, self.fq]-self.dq_mu)/self.dq_sd).clamp(-10., 10.)   # (12-01) finger_rel: relative finger motion, no absolute angles
        return torch.cat([dq, self.norm(a)[:, self.nq], self.norm(b)[:, self.nq]], 1)

    def _fmask(self, s):   # (11-28) finger features -> the demo mean in states with the pipette >= fm_thr above its rest
        if self.fm_thr is None: return s
        up = (s[:, self.fm_iz] >= float(self.fm_thr))[:, None]; s = s.clone(); c = self.fm_cols
        s[:, c] = torch.where(up, self.mu[c][None].expand(len(s), -1), s[:, c]); return s

    def rest_pose(self):   # per world: the reference's frame-0 pipette pose under the world's holder placement (the pipette's place on the table)
        import vega_extras as X
        return X.ref_o(self.env, 'right', torch.zeros(self.env.num_envs, dtype=torch.long, device=self.dev))

    def feat(self):
        e = self.env; W, O = e._poses('right'); c = [e.qpos[:, self.qi]]
        for b in self.blocks:
            if b == 'fvel': c += [e.qvel[:, self.vi]]
            elif b == 'rest':
                T0 = self.rest_pose(); H = heading(T0[:, :3, :3]); dR = H.mT@O[:, :3, :3]@T0[:, :3, :3].mT@H
                c += [(H.mT@(O[:, :3, 3]-T0[:, :3, 3])[..., None])[..., 0], dR[:, :, 2], dR[:, :, 0]]
            elif b == 'wrist': l = torch.linalg.inv(W)@O; c += [l[:, :3, 3], l[:, :3, 2], l[:, :3, 0]]
            elif b == 'lift': c += [(O[:, 2, 3]-self.z_rest)[:, None]]
            elif b == 'cos_tilt': c += [O[:, 2, 2, None]]
        return self._fmask(torch.nan_to_num(torch.cat(c, 1)[:, self.keep], 0., 0., 0.))

    def step_reward(self):
        """In the env's reward hook (state just stepped, before resets): style reward per world in [0, 1]; stores the transition."""
        cur = self.feat(); prev = cur if self.prev is None else self.prev
        x = self.pair(prev, cur); on = self.active()
        xs = x if on is None else x[on]; n = len(xs)
        if n: i = (torch.arange(n, device=self.dev)+self.ptr) % len(self.buf); self.buf[i] = xs; self.ptr = int((self.ptr+n) % len(self.buf)); self.n = min(self.n+n, len(self.buf))
        d = self.D(x).squeeze(-1); r = self.style(d); a = torch.ones_like(d, dtype=torch.bool) if on is None else on
        with torch.no_grad():
            for k, v in (('n_act', a.sum()), ('n_clip', (a & (d <= -1.)).sum()), ('r_act', (r*a).sum()), ('d_act', (d*a).sum())): self.st[k] = self.st.get(k, 0.)+v.float()
        if self.J:   # (12-01) jump window ending at cur: append prev to the per-world history, pick a fitting n, score (s_t+1-n, s_t+1)
            N_, Lh = len(cur), self.hist.shape[1]
            if self.prev is None: self.hcnt.zero_()   # very first call: prev is a stand-in (= cur), not a real earlier state; nothing to append
            else: self.hist[:, self.hg % Lh] = prev; self.hg += 1; self.hcnt = (self.hcnt+1).clamp(max=Lh)
            fit = self.jn_t[None] <= self.hcnt[:, None]; ok = fit.any(1)
            k = torch.where(fit, torch.rand(N_, len(self.jn), device=self.dev), torch.full_like(fit, -1., dtype=torch.float32)).argmax(1)
            start = self.hist[torch.arange(N_, device=self.dev), (self.hg-self.jn_t[k]) % Lh]
            xn = self.pairn(start, cur, k); an = ok if on is None else ok & on; xs = xn[an]; m = len(xs)
            if m: i = (torch.arange(m, device=self.dev)+self.ptrn) % len(self.bufn); self.bufn[i] = xs; self.ptrn = int((self.ptrn+m) % len(self.bufn)); self.nn_ = min(self.nn_+m, len(self.bufn))
            dn = self.Dn(xn).squeeze(-1); rn = self.style(dn); r = torch.where(ok, (1.-self.jw)*r+self.jw*rn, r)
            with torch.no_grad():
                for k_, v in (('nn_act', an.sum()), ('nn_clip', (an & (dn <= -1.)).sum()), ('rn_act', (rn*an).sum()), ('dn_act', (dn*an).sum()), ('n_tot', torch.as_tensor(float(a.sum()), device=self.dev))):
                    self.st[k_] = self.st.get(k_, 0.)+v.float()
        self.f_cur = self.env.frame.clone()
        return (r if on is None else r*on), d

    def style(self, d):
        if self.cfg['reward'] == 'logit': return (torch.nn.functional.softplus(d)/SP1).clamp(max=float(self.cfg['reward_max']))
        assert self.cfg['reward'] == 'ls', self.cfg['reward']
        return (1.-.25*(d-1.)**2).clamp(min=0.)

    def rollout_stats(self):   # over the AMP-active transitions since the last update (train_tracker resets self.st)
        n = max(float(self.st.get('n_act', 0.)), 1.)
        o = {'amp_clip_frac': float(self.st.get('n_clip', 0.))/n, 'amp_r_active': float(self.st.get('r_act', 0.))/n, 'amp_d_active': float(self.st.get('d_act', 0.))/n}
        if self.J:   # (12-01) jump discriminator: share of AMP-active steps with a window, and its clip / reward / logit
            m = max(float(self.st.get('nn_act', 0.)), 1.)
            o.update({'ampn_valid_frac': float(self.st.get('nn_act', 0.))/max(float(self.st.get('n_tot', 0.)), 1.), 'ampn_clip_frac': float(self.st.get('nn_clip', 0.))/m,
                      'ampn_r_active': float(self.st.get('rn_act', 0.))/m, 'ampn_d_active': float(self.st.get('dn_act', 0.))/m})
        return o

    def active(self):   # until_s: AMP only while the reference clock is before until_s (e.g. the 5-7 s final hold belongs to final_pose)
        # (12-01) from_s: and only from from_s on (approach episodes from frame 0: the demos start ~0.4 s before the pipette leaves the table)
        u, f = self.cfg.get('until_s'), self.cfg.get('from_s')
        if u is None and f is None: return None
        t = self.env.frame.float()*.01; on = torch.ones_like(t, dtype=torch.bool)
        if u is not None: on = on & (t < float(u))
        if f is not None: on = on & (t >= float(f))
        return on

    def after_step(self):   # after the env's resets: the start state of the next transition
        self.prev = self.feat()
        if self.J: self.hcnt[self.env.episode_length_buf == 0] = 0   # (12-01) worlds reset after this step (episode step counter back to 0): empty window history

    def _train(self, D, out, opt, buf, nb, demo_sample, pre, noise_cols=None):   # LSGAN + gradient penalty on the demo samples, `updates` Adam steps
        B = int(self.cfg['batch']); U = int(self.cfg['updates']); acc = {pre+'_loss': 0., pre+'_gp': 0., pre+'_d_demo': 0., pre+'_d_agent': 0.}
        for _ in range(U):
            xa = buf[torch.randint(nb, (B,), device=self.dev)]; xd = demo_sample(B)
            if self.cfg['demo_noise']:
                nz = float(self.cfg['demo_noise'])*torch.randn_like(xd)
                if noise_cols is not None: nz[:, noise_cols:] = 0.   # (12-01) no noise on the jump one-hot
                xd = xd+nz
            xd = xd.clone().requires_grad_(True)
            dd, da = D(xd).squeeze(-1), D(xa).squeeze(-1)
            g = torch.autograd.grad(dd.sum(), xd, create_graph=True)[0]; gp = g.pow(2).sum(1).mean()
            loss = ((dd-1.)**2).mean()+((da+1.)**2).mean()+.5*float(self.cfg['gp'])*gp+float(self.cfg['logit_reg'])*out.weight.pow(2).sum()
            opt.zero_grad(); loss.backward()
            if self.ws > 1:
                import torch.distributed as dist
                for p in D.parameters():
                    if p.grad is not None: dist.all_reduce(p.grad); p.grad /= self.ws
            opt.step()
            for k, v in ((pre+'_loss', loss), (pre+'_gp', gp), (pre+'_d_demo', dd.mean()), (pre+'_d_agent', da.mean())): acc[k] += float(v.detach())/U
        with torch.no_grad():   # style reward the current agent buffer / the demo would get
            acc[pre+'_r_agent'] = float(self.style(D(buf[torch.randint(nb, (B,), device=self.dev)]).squeeze(-1)).mean())
            acc[pre+'_r_demo'] = float(self.style(D(demo_sample(B)).squeeze(-1)).mean())
        return acc

    def _demo_n(self, B):   # (12-01) jump demo windows, balanced over the window sizes
        k = torch.randint(len(self.jn), (B,), device=self.dev)
        return self.demo_n[self.joff[k]+(torch.rand(B, device=self.dev)*self.jcnt_t[k]).long().clamp(max=self.jcnt_t[k]-1)]

    def update(self):
        if self.n < self.cfg['batch']: return {}
        acc = self._train(self.D, self.out, self.opt, self.buf, self.n, lambda B: self.demo[torch.randint(len(self.demo), (B,), device=self.dev)], 'amp')
        if self.J and self.nn_ >= self.cfg['batch']: acc.update(self._train(self.Dn, self.outn, self.optn, self.bufn, self.nn_, self._demo_n, 'ampn', noise_cols=self.demo_n.shape[1]-len(self.jn)))
        return acc

    def state_dict(self):
        s = {'D': self.D.state_dict(), 'opt': self.opt.state_dict()}
        if self.J: s.update({'Dn': self.Dn.state_dict(), 'optn': self.optn.state_dict()})
        return s

    def load_state_dict(self, s):
        self.D.load_state_dict(s['D']); self.opt.load_state_dict(s['opt'])
        if self.J and 'Dn' in s: self.Dn.load_state_dict(s['Dn']); self.optn.load_state_dict(s['optn'])
        elif self.J: print('amp: jump discriminator Dn starts fresh (not in the resumed state)', flush=True)
