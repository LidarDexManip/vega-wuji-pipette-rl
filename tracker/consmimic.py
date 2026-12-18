"""(11-26, user: "on another gpu, could you use Consmimic method: https://arxiv.org/pdf/2507.09371v1 to balance AMP and final goal as the two
critics") ConsMimic (Wen, Li, He, Hutter 2025, "Constrained Style Learning from Imperfect Demonstrations under Task Optimality") on top of the
rsl_rl 5.5 PPO of train_tracker.py (config key "consmimic"; absent -> nothing changes). Needs "amp".

  CMDP     max_pi v^s(pi)  s.t.  v^g(pi) >= alpha v^{g*}   (paper Eq. 5); Lagrangian L = v^s + lam (v^g - alpha v^{g*})   (Eq. 6)
  streams  STYLE r^s = the AMP reward (tracker/amp.py, w x reward_scale as before, NOT added to the PPO reward any more); TASK r^g = every other
           reward term (the final goal, alive, contacts, penalties, term_fail: the env reward without AMP). PPO's own critic is the task
           critic (trained on r^g as before); a second critic of the same architecture (a deep copy, re-initialised) is the style critic,
           trained here on the r^s GAE returns (epochs x mini_batches, Adam critic_lr, grad norm max_grad_norm).
  advantages  one GAE per stream (PPO's gamma / lambda, the same dones and time-out bootstrapping), each normalised over the batch (PPO does
           the task one), combined as in Eq. 8:  A = sigma(lam) A~^g + (1 - sigma(lam)) A~^s, written into the PPO storage before alg.update().
  lambda   dual descent on Eq. 7 every iteration after the warm-up: lam <- clip(lam - lambda_lr (v^g - alpha v*) / |v*|, +-lambda_max) (the
           relative error keeps the step scale-free; the paper gives no lambda step size). v^g = EMA (ema) of the batch-mean task return target
           (reward_scale units); the paper does not say how v^g(pi) is estimated. lambda_max 3 (sigma in [0.05, 0.95]): a smoke run with 6 / 0.2
           wound lambda down to the floor while v^g sat at v* (ratio 1 > alpha) and would recover slowly after a task drop.
  v*       warm-up (warmup_its iterations): sigma = 1, task only (Algorithm 1), then v* = the v^g EMA; afterwards v* <- max(v*, v^g) every
           vstar_every iterations (Eq. 9). Unlike the paper's fixed task, the VOC curriculum (virtual assist force) makes this task harder as
           it falls; a max reached at an easier VOC level would stay infeasible, so with reset_on_voc v* <- the current v^g at every VOC change.
  left out the symmetry augmentation of the style reward (Eq. 10-11): one-handed task, no mirror map.
  task_value (11-27, user picked: "ConsMimic also gets its task value = the goal reward only, so its constraint notices when the pipette tilts or
           the grip slides") 'returns' (default: v^g = the PPO critic's return target, i.e. every non-style term; dominated by alive / contacts,
           so in kin_p01L4g5cm the constraint never fired while the pipette fell to 50 deg) | 'goal': v^g = the batch mean of the per-step goal
           reward only (w_goal x reward_scale x r^G, set by the reward hook into last_goal). The task ADVANTAGE stays the PPO one (all non-style terms).
  voc_reset_step (12-09) reset v* only after VOC moved >= this much since the last reset (0 = at any change, the 11-26 behaviour).
  ihg style (12-09) train_tracker routes the in-hand-goal module's conditional AMP term (ihg w_style x t_b2_style) into the style stream when there
           is no tracker-level "amp" (skills/inhand_goal.py runs).
Logged (progress.jsonl / wandb train/*): cm_sigma, cm_lambda, cm_vg, cm_vstar, cm_vg_over_vstar, cm_vs_return, cm_style_value_loss, cm_warmup."""
import copy
import torch

DEF = dict(alpha=.9, warmup_its=300, lambda_init=0., lambda_lr=.5, lambda_max=3., ema=.9, vstar_every=10, reset_on_voc=True,
           critic_lr=1e-3, epochs=5, mini_batches=4, max_grad_norm=1., task_value='returns', voc_reset_step=0.)


class ConsMimic:
    def __init__(self, alg, cfg=None, ws=1):
        self.cfg = {**DEF, **(cfg or {})}; self.alg = alg; self.ws = ws; self.dev = alg.device
        self.Vs = copy.deepcopy(alg.critic)
        for mod in self.Vs.modules():
            if isinstance(mod, torch.nn.Linear): mod.reset_parameters()
        self.opt = torch.optim.Adam(self.Vs.parameters(), lr=float(self.cfg['critic_lr']))
        st = alg.storage; T, N = st.num_transitions_per_env, st.num_envs
        self.vs = torch.zeros(T, N, 1, device=self.dev); self.rs = torch.zeros(T, N, 1, device=self.dev); self.Rs = None; self.t = 0
        self.lam = float(self.cfg['lambda_init']); self.vg_ema = None; self.vstar = None; self.it = 0; self.voc = None; self.last_style = None; self.voc_ref = None
        self.last_goal = None; self.g_sum = 0.; self.g_n = 0   # (11-27) task_value 'goal'
        if ws > 1:
            import torch.distributed as dist
            for p in self.Vs.parameters(): dist.broadcast(p.data, 0)

    def sigma(self): return 1. if self.it < int(self.cfg['warmup_its']) else float(torch.sigmoid(torch.tensor(self.lam)))

    def on_act(self, obs):   # after alg.act(obs), before env.step: style value of the state the action is taken in
        self.vs[self.t] = self.Vs(obs).detach().view(-1, 1)

    def on_step(self, dones, extras):   # after env.step: the style reward of this transition (set by the reward hook), time-out bootstrapped
        r = self.last_style.view(-1, 1).float() if self.last_style is not None else torch.zeros_like(self.vs[self.t])
        if 'time_outs' in extras: r = r+self.alg.gamma*self.vs[self.t]*extras['time_outs'].view(-1, 1).to(self.dev).float()
        self.rs[self.t] = r; self.t += 1; self.last_style = None
        if self.last_goal is not None: self.g_sum += float(self.last_goal.float().sum()); self.g_n += int(self.last_goal.numel())
        self.last_goal = None

    def _allmean(self, x):
        if self.ws > 1:
            import torch.distributed as dist
            v = torch.tensor([float(x)], device=self.dev); dist.all_reduce(v); return float(v.item())/self.ws
        return float(x)

    def on_returns(self, obs, voc):
        """after alg.compute_returns(obs): style GAE, the combined advantage into the PPO storage, lambda / v* updates"""
        st = self.alg.storage; g, l = self.alg.gamma, self.alg.lam; T = st.num_transitions_per_env
        assert self.t == T, (self.t, T); self.t = 0
        last = self.Vs(obs).detach().view(-1, 1); Rs = torch.zeros_like(self.rs); adv = 0.
        for k in reversed(range(T)):
            nv = last if k == T-1 else self.vs[k+1]; nt = 1.-st.dones[k].float().view(-1, 1)
            delta = self.rs[k]+nt*g*nv-self.vs[k]; adv = delta+nt*g*l*adv; Rs[k] = adv+self.vs[k]
        As = Rs-self.vs; As = (As-As.mean())/(As.std()+1e-8); self.Rs = Rs
        if self.cfg['task_value'] == 'goal':   # (11-27) the goal reward only: batch mean per step
            assert self.g_n > 0, 'task_value goal: no goal reward seen (extras t_goal missing?)'
            vg = self._allmean(self.g_sum/self.g_n); self.g_sum = 0.; self.g_n = 0
        else: vg = self._allmean(st.returns.mean())
        a = float(self.cfg['ema'])
        self.vg_ema = vg if self.vg_ema is None else a*self.vg_ema+(1.-a)*vg
        W = int(self.cfg['warmup_its'])
        if self.it == W-1 or (self.it >= W and self.vstar is None): self.vstar = self.vg_ema; self.voc_ref = voc          # end of the warm-up: v* seeded
        elif self.it >= W:
            # (12-09) voc_reset_step > 0: reset v* only once VOC has moved that far since the last reset (a linear VOC schedule changes it every
            # iteration: v* <- v every iteration made the constraint always met and lambda sank to the floor = style-only); 0 = any change
            ref_ = self.voc_ref if self.voc_ref is not None else self.voc
            if self.cfg['reset_on_voc'] and self.voc is not None and voc != self.voc and abs(voc-ref_) >= float(self.cfg['voc_reset_step']): self.vstar = self.vg_ema; self.voc_ref = voc   # task changed (VOC level)
            elif (self.it-W) % int(self.cfg['vstar_every']) == 0: self.vstar = max(self.vstar, self.vg_ema)    # Eq. 9
            # (12-09) sign-safe: v >= v* - (1 - alpha)|v*| (= alpha v* for v* > 0; for a negative v* alpha v* would demand MORE than v*)
            gap = (self.vg_ema-(self.vstar-(1.-float(self.cfg['alpha']))*abs(self.vstar)))/max(abs(self.vstar), 1e-3)
            self.lam = max(-float(self.cfg['lambda_max']), min(float(self.cfg['lambda_max']), self.lam-float(self.cfg['lambda_lr'])*gap))
        self.voc = voc
        s = self.sigma(); st.advantages = s*st.advantages+(1.-s)*As
        out = {'cm_sigma': s, 'cm_lambda': self.lam, 'cm_vg': vg, 'cm_vg_ema': self.vg_ema, 'cm_vstar': self.vstar if self.vstar is not None else float('nan'),
               'cm_vg_over_vstar': self.vg_ema/self.vstar if self.vstar else float('nan'), 'cm_vs_return': float(Rs.mean()), 'cm_warmup': float(self.it < W)}
        self.it += 1
        return out

    def update_critic(self):
        """outside inference mode, before alg.update() (which clears the storage): the style critic on the style returns"""
        st = self.alg.storage; obs = st.observations.flatten(0, 1); R = self.Rs.flatten(0, 1).clone(); n = R.shape[0]
        E_, M_ = int(self.cfg['epochs']), int(self.cfg['mini_batches']); bs = n//M_; tot = 0.
        for _ in range(E_):
            perm = torch.randperm(n, device=self.dev)
            for j in range(M_):
                i = perm[j*bs:(j+1)*bs]; loss = (self.Vs(obs[i]).view(-1, 1)-R[i]).pow(2).mean()
                self.opt.zero_grad(); loss.backward()
                if self.ws > 1:
                    import torch.distributed as dist
                    for p in self.Vs.parameters():
                        if p.grad is not None: dist.all_reduce(p.grad); p.grad /= self.ws
                torch.nn.utils.clip_grad_norm_(self.Vs.parameters(), float(self.cfg['max_grad_norm'])); self.opt.step(); tot += float(loss.detach())
        self.Vs.update_normalization(obs)
        return {'cm_style_value_loss': tot/(E_*M_)}

    def state_dict(self):
        return {'Vs': self.Vs.state_dict(), 'opt': self.opt.state_dict(), 'lam': self.lam, 'vg_ema': self.vg_ema, 'vstar': self.vstar, 'it': self.it, 'voc': self.voc, 'cfg': self.cfg, 'voc_ref': self.voc_ref}

    def load_state_dict(self, s):
        self.Vs.load_state_dict(s['Vs']); self.opt.load_state_dict(s['opt'])
        for k in ('lam', 'vg_ema', 'vstar', 'it', 'voc'): setattr(self, k, s[k])
        self.voc_ref = s.get('voc_ref')
