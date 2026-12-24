"""(12-22) Student RL for the GOAL-ONLY student of the in-hand teacher (skills/ihg_student.py): PPO fine-tuning of a distilled student
(skills/train_ihg_student.py) on its own input / output, with the teacher's label as an anchor. Layer: TRAINING on the RL env (MuJoCo Warp).
Pattern: rl/student_rl.py (12-02, the pickup line's student-alone RL).

Actor   = the student network (its input normaliser frozen) = the mean of a Gaussian over the normalised total command (27), learned per-actuator
          log std; initial std in rad (rl.std_f_rad fingers, rl.std_a_rad arm joints), clamped to [std_min, std_max] x the initial value.
          Every world executes its own sample (StudentIO.step); no teacher-driven worlds.
Critic  = MLP on [the teacher's privileged critic observation (reference previews, clean state, randomisation vector), the student's input],
          running-normalised; it predicts the return in units of the running return std (rl.value_norm: the returns here are ~100, an
          un-scaled output layer would need thousands of steps to get there); trained alone for rl.critic_warmup iterations first.
Reward  = the teacher's own reward (the tracker env's terms + the in-hand terms of ihg.spec.rew: tracking of the gated reference, final-goal
          pose / fingers, success zone, reach bonus, costs), with the teacher run's own curriculum state (rl.teacher_state = its b2_latest.json:
          contact-volume ramp). An episode end (fail or the gate's end) terminates without bootstrap.
Anchor  = rl.bc_w x MSE between the actor mean and the TEACHER's total command at the same state (normalised units), linear to rl.bc_w_end
          over rl.bc_decay_iters (DAgger keeps running under the RL objective); + rl.bc0_w x MSE to the frozen initial student (default 0).
Phase   = a two-network student (checkpoint 'phase' == 'est'): the estimator network is FROZEN and runs every step as at evaluation; the actor
          (the command network) is trained on the input it gets at run time (the phase features of the estimate), not on the true index.
          The teacher-label anchor then counts only the samples whose estimate is within rl.bc_e_max steps of the true index: elsewhere the
          teacher's command belongs to another index than the one the actor was fed (training the command network towards it on such inputs
          blurred it: local A/B 12-23, 92.1 -> 85.5 %).
Clips   = as the distillation: class-uniform, inside a class by the student's own failure rate.
Checkpoints keep the distillation's student format (skills/eval_ihg_student.py reads them) + 'rl' (critic, log std, optimisers).

  .venv-rl-head/bin/python -I skills/train_ihg_student_rl.py CONFIG.json [--minutes M] [--iters K]
config: teacher_config, teacher_ckpt, out, family, num_envs, seed, rl {init_student, ...} (RL_DEF below)"""
import argparse, copy, json, math, os, sys, time
from pathlib import Path
import torch, torch.nn as nn
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent; sys.path.insert(0, str(HERE))
import ihg_student as IS

DEF = dict(num_envs=1024, device='cuda:0', seed=0, wall_hours=12., max_iters=10**9, steps_per_iter=24, latest_minutes=5., ckpt_iters=100, family=None, ihg=None, wandb=None,
           adapt=dict(floor=.2, power=1., decay=.9, prior=.5, pseudo=2.))
RL_DEF = dict(init_student=None, teacher_state=None, lr=3e-6, lr_min=1e-7, lr_max=1e-4, desired_kl=.01, critic_lr=3e-4, gamma=.99, lam=.95, clip=.2, epochs=4, minibatch=16384,
              std_f_rad=.015, std_a_rad=.001, std_min=.3, std_max=3., critic_warmup=20, bc_w=1., bc_w_end=.2, bc_decay_iters=300, bc0_w=0., vf_coef=1.,
              critic_hidden=[512, 512, 256, 128], grad_clip=1., init_critic=False, bc_e_max=.5, value_norm=True, ret_ema=.05, ret_ema_warm=.3)


class Critic(nn.Module):
    def __init__(self, nin, hidden):
        super().__init__(); dims = [nin]+list(hidden); L = []
        for a, b in zip(dims[:-1], dims[1:]): L += [nn.Linear(a, b), nn.ELU()]
        L.append(nn.Linear(dims[-1], 1)); self.mlp = nn.Sequential(*L)
        self.register_buffer('mu', torch.zeros(nin)); self.register_buffer('var', torch.ones(nin)); self.register_buffer('count', torch.zeros(()))
        self.register_buffer('ret_mu', torch.zeros(())); self.register_buffer('ret_sd', torch.ones(())); self.register_buffer('ret_n', torch.zeros(()))

    @torch.no_grad()
    def update_ret(self, r, m):   # running mean / std of the return targets (EMA); the network's output is in these units
        mu, sd = r.mean(), r.std().clamp_min(1e-3)
        if float(self.ret_n) == 0: self.ret_mu.copy_(mu); self.ret_sd.copy_(sd)
        else: self.ret_mu.lerp_(mu, m); self.ret_sd.lerp_(sd, m)
        self.ret_n += 1

    def value(self, x): return self.forward(x)*self.ret_sd+self.ret_mu

    @torch.no_grad()
    def update_norm(self, x):
        n = x.shape[0]; m = x.mean(0); v = x.var(0, unbiased=False); c = self.count; tot = c+n
        d = m-self.mu; self.mu += d*n/tot; self.var = (self.var*c+v*n+d**2*c*n/tot)/tot; self.count = tot

    def forward(self, x): return self.mlp(((x-self.mu)/torch.sqrt(self.var+1e-6)).clamp(-10, 10)).squeeze(-1)


def main():
    p = argparse.ArgumentParser(); p.add_argument('config', type=Path); p.add_argument('--minutes', type=float); p.add_argument('--iters', type=int); a0 = p.parse_args()
    C = {**DEF, **json.loads(a0.config.read_text())}; R = {**RL_DEF, **(C.get('rl') or {})}; P = lambda x: (Path(x) if Path(x).is_absolute() else ROOT/x)
    out = P(C['out']); out.mkdir(parents=True, exist_ok=True); fstate = out/'state.json'; latest = out/'latest.pt'
    state = json.loads(fstate.read_text()) if fstate.exists() else {'it': 0, 'env_steps': 0, 'wall_s': 0., 'status': 'new', 'starts': 0, 'ckpts': []}
    if state['status'] == 'complete': print('already complete'); return 0
    (out/'done.marker').unlink(missing_ok=True)

    def save_state(**kw):
        state.update(kw); tmp = fstate.with_suffix('.tmp'); tmp.write_text(json.dumps(state, indent=1)+'\n'); os.replace(tmp, fstate)

    TC = json.loads(P(C['teacher_config']).read_text()); ov = {'adapt': None, **{k: str(P(v)) for k, v in (C['family'] or {}).items()}, **(C['ihg'] or {})}
    env, B = IS.make_env(TC, C['num_envs'], device=C['device'], seed=C['seed']+state['starts'], dr=True, ihg=ov, nom_frac=C.get('nom_frac', 0.)); dev = env.device; N = env.num_envs; NOM = getattr(env, 'x_nom', None)   # nom_frac: this share of the worlds runs the nominal physics (IS.nominal_worlds)
    if R.get('teacher_state'):   # the teacher run's curriculum state at its end: the contact-volume term's ramp (stab_its), sigma, level
        B.load_state_dict(json.loads(P(R['teacher_state']).read_text())); print('teacher reward state:', {k: v for k, v in B.state_dict().items() if k != 'adapt'}, '| stab scale', B.stab_scale(), flush=True)
    src = P(R['init_student']); ck0 = torch.load(src, map_location=dev, weights_only=False)
    io = IS.StudentIO(env, B, norm=ck0['norm'], noise=ck0.get('noise'), seed=C['seed']+state['starts'], phase=ck0.get('phase'), est=ck0.get('est_cfg'), filt=ck0.get('filt')); res = IS.Result(env, B); teacher = IS.Teacher(env, P(C['teacher_ckpt']))
    assert ck0['nin'] == io.nin and ck0['nout'] == io.nout, ('the initial student does not match this observation', ck0['nin'], io.nin)
    stu = IS.StudentNet(io.nin, io.nout, ck0['hidden'], freeze_after=0.).to(dev); stu.load_state_dict(ck0['student']); stu.freeze_after = 0.   # normaliser frozen
    ref0 = copy.deepcopy(stu).eval(); [q.requires_grad_(False) for q in ref0.parameters()]
    est = None
    if io.phase == 'est':
        est = IS.StudentNet(io.nin, int(ck0.get('est_nout', 1)), ck0['est_hidden'], freeze_after=0.).to(dev); est.load_state_dict(ck0['est']); est.eval(); [q.requires_grad_(False) for q in est.parameters()]

    def observe():   # the student's observation of this control step; the estimator moves its estimate on exactly once per step
        io.observe()
        if est is not None: io.est_update(est(io.est_obs)[:, 0])
    with torch.no_grad():
        if est is not None: io.est_update(est(io.est_obs)[:, 0])   # the first observation was taken in StudentIO's constructor
    sd = torch.cat([io.sd_a, io.sd_f]); s0 = torch.cat([torch.full((7,), float(R['std_a_rad']), device=dev), torch.full((20,), float(R['std_f_rad']), device=dev)])/sd   # initial std, normalised units
    log_std = nn.Parameter(torch.log(s0.clone())); std_lo, std_hi = torch.log(s0*float(R['std_min'])), torch.log(s0*float(R['std_max']))
    ncr = int(env.obs_critic.shape[1])+io.nin; critic = Critic(ncr, R['critic_hidden']).to(dev)
    opt_a = torch.optim.Adam(list(stu.parameters())+[log_std], lr=float(R['lr'])); opt_c = torch.optim.Adam(critic.parameters(), lr=float(R['critic_lr'])); lr = float(R['lr'])
    G = len(B.gL); CN = B.CN; cls = B.gcls; nC = len(CN); aN = torch.zeros(G, device=dev); aK = torch.zeros(G, device=dev)
    if R.get('init_critic') and ck0.get('rl') and not latest.exists():
        critic.load_state_dict(ck0['rl']['critic']); log_std.data.copy_(ck0['rl']['log_std'].to(dev)); print('critic + log std from', src, flush=True)
    if ck0.get('aN') is not None and len(ck0['aN']) == G and not latest.exists(): aN, aK = ck0['aN'].to(dev).clone(), ck0['aK'].to(dev).clone()   # the distillation's per-clip counts
    if latest.exists():
        ck = torch.load(latest, map_location=dev, weights_only=False); stu.load_state_dict(ck['student']); r_ = ck['rl']; aN, aK = ck['aN'].to(dev), ck['aK'].to(dev)
        critic.load_state_dict(r_['critic']); log_std.data.copy_(r_['log_std']); opt_a.load_state_dict(r_['opt_a']); opt_c.load_state_dict(r_['opt_c']); lr = r_['lr']; print('resumed', state['it'], flush=True)
    AD = C['adapt']; prior = torch.zeros(G, device=dev); act_c = [c for c in range(nC) if len(B.members[c])]
    for c in act_c: prior[B.members[c]] = 1./(len(act_c)*len(B.members[c]))
    def set_mw():
        if not AD: B.mw = prior.clone(); return
        s = (aK+float(AD['pseudo'])*float(AD['prior']))/(aN+float(AD['pseudo'])); w = prior*(float(AD['floor'])+(1.-float(AD['floor']))*(1.-s).clamp(0., 1.)**float(AD['power']))
        for c in act_c: ii = B.members[c]; w[ii] = w[ii]/w[ii].sum()/len(act_c)
        B.mw = w/w.sum()
    set_mw()
    crit_in = lambda: torch.cat([env.obs_critic, io.obs], 1)

    def save_ckpt(path):
        d = {k: v for k, v in ck0.items() if k not in ('student', 'opt', 'rl', 'aN', 'aK', 'it')}
        d.update(student=stu.state_dict(), it=state['it'], aN=aN.cpu(), aK=aK.cpu(), rl={'critic': critic.state_dict(), 'log_std': log_std.data.clone(), 'opt_a': opt_a.state_dict(), 'opt_c': opt_c.state_dict(), 'lr': lr, 'init_student': str(src), 'cfg': R})
        tmp = path.with_suffix('.tmp'); torch.save(d, tmp); os.replace(tmp, path)

    T = C['steps_per_iter']; BT = T*N; g = torch.Generator(device=dev); g.manual_seed(C['seed']+7919*state['starts']+5)
    bx = torch.zeros(T, N, io.nin, device=dev); bc = torch.zeros(T, N, ncr, device=dev); ba = torch.zeros(T, N, 27, device=dev); blp = torch.zeros(T, N, device=dev); bmu = torch.zeros(T, N, 27, device=dev)
    blab = torch.zeros(T, N, 27, device=dev); bbm = torch.ones(T, N, device=dev); bv = torch.zeros(T, N, device=dev); br = torch.zeros(T, N, device=dev); bd = torch.zeros(T, N, device=dev)
    WB = None; WBC = C.get('wandb')
    if WBC and WBC.get('mode', 'offline') != 'disabled':
        try:
            import wandb, uuid; state.setdefault('wandb_id', uuid.uuid4().hex[:12])
            WB = wandb.init(mode=WBC.get('mode', 'offline'), project=WBC.get('project', 'vega-pipette'), name=WBC.get('name', out.name), group=WBC.get('group'), tags=WBC.get('tags'), id=state['wandb_id'], resume='allow', dir=str(out), config={**C, 'rl': R})
        except Exception as e_: print('wandb off:', repr(e_)[:200], flush=True)
    save_state(starts=state['starts']+1, status='running', config={**C, 'rl': R}, obs_dim=io.nin, critic_dim=ncr, clips=G, classes=CN)
    print('student RL: init', src, '| actor input', io.nin, 'critic input', ncr, '| envs', N, '| std0 (rad) arm', R['std_a_rad'], 'fingers', R['std_f_rad'], flush=True)
    flog = open(out/'progress.jsonl', 'a'); t_all = time.time(); wall0 = state['wall_s']; t_latest = time.time(); rc = 0; reason = None
    cap = a0.minutes*60 if a0.minutes else float('inf'); it_cap = state['it']+a0.iters if a0.iters else float('inf'); ep_ret = torch.zeros(N, device=dev)
    try:
        while state['it'] < C['max_iters'] and state['it'] < it_cap and wall0+(time.time()-t_all) < C['wall_hours']*3600 and time.time()-t_all < cap:
            t0 = time.time(); warm = state['it'] < int(R['critic_warmup']); fin_ret = []; ep = torch.zeros(nC, 4, device=dev); cN = torch.zeros(G, device=dev); cK = torch.zeros(G, device=dev); nmS = torch.zeros(2, 2, device=dev)
            with torch.inference_mode():
                for t in range(T):
                    A = teacher(); lab = io.to_norm(io.label(A)); xs = io.obs.clone(); xc = crit_in(); mu = stu(xs); std = log_std.exp()
                    a = mu+std*torch.randn(N, 27, device=dev, generator=g); lp = torch.distributions.Normal(mu, std).log_prob(a).sum(-1)
                    bx[t] = xs; bc[t] = xc; ba[t] = a; blp[t] = lp; bmu[t] = mu; blab[t] = lab; bv[t] = critic.value(xc)
                    if est is not None and R['bc_e_max'] is not None: bbm[t] = (((env.episode_length_buf.float()-io.w)-B.phf).abs() <= float(R['bc_e_max'])).float()
                    _, rew, done, ex = io.step(io.to_cmd(a)); br[t] = rew; bd[t] = done.float(); ep_ret += rew
                    d = res.done
                    if bool(d.any()):
                        ids = d.nonzero().squeeze(-1); cg = cls[res.g[ids]]; fin_ret += ep_ret[ids].tolist(); ep_ret[ids] = 0.
                        ep.index_add_(0, cg, torch.stack([torch.ones(len(ids), device=dev), res.ok[ids].float(), res.pose[ids].float(), res.held[ids].float()], 1))
                        cN.index_add_(0, res.g[ids], torch.ones(len(ids), device=dev)); cK.index_add_(0, res.g[ids], res.ok[ids].float())
                        if NOM is not None: nmS.index_add_(0, (~NOM[ids]).long(), torch.stack([torch.ones(len(ids), device=dev), res.ok[ids].float()], 1))
                    observe()
                v_last = critic.value(crit_in()); adv = torch.zeros(T, N, device=dev); gae = torch.zeros(N, device=dev)
                for t in reversed(range(T)):
                    nv = v_last if t == T-1 else bv[t+1]; nd = 1.-bd[t]
                    delta = br[t]+float(R['gamma'])*nv*nd-bv[t]; gae = delta+float(R['gamma'])*float(R['lam'])*nd*gae; adv[t] = gae
                ret = adv+bv
            if AD: aN = float(AD['decay'])*aN+cN; aK = float(AD['decay'])*aK+cK
            set_mw()
            fx, fc, fa, flp, fmu, flab, fadv, fret, fbm = (z.reshape(BT, *z.shape[2:]).clone() for z in (bx, bc, ba, blp, bmu, blab, adv, ret, bbm))
            critic.update_norm(fc[torch.randint(BT, (min(BT, 65536),), device=dev, generator=g)])
            if R['value_norm']: critic.update_ret(fret, float(R['ret_ema_warm'] if warm else R['ret_ema']))
            ftgt = (fret-critic.ret_mu)/critic.ret_sd   # the critic's target, in units of the running return std
            fadv = (fadv-fadv.mean())/(fadv.std()+1e-8)
            bcw = float(R['bc_w'])+(float(R['bc_w_end'])-float(R['bc_w']))*min(1., state['it']/max(1, int(R['bc_decay_iters'])))
            mb = int(R['minibatch']); nmb = max(1, BT//mb); L = {'surr': [], 'vf': [], 'bc': [], 'bc0': [], 'kl': [], 'clipfrac': []}; kl0 = None
            if not warm:   # pipeline check: before any update the actor mean on the stored inputs must equal the rollout mean (KL ~ 0)
                with torch.no_grad(): i0 = torch.arange(min(BT, mb), device=dev); kl0 = float((((fmu[i0]-stu(fx[i0]))**2)/(2*log_std.exp()**2)).sum(-1).mean())
            for ep_ in range(int(R['epochs'])):
                perm = torch.randperm(BT, device=dev, generator=g)
                for j in range(nmb):
                    idx = perm[j*mb:(j+1)*mb]; vl = ((critic(fc[idx])-ftgt[idx])**2).mean()
                    opt_c.zero_grad(set_to_none=True); (float(R['vf_coef'])*vl).backward(); nn.utils.clip_grad_norm_(critic.parameters(), float(R['grad_clip'])); opt_c.step(); L['vf'].append(float(vl.detach()))
                    if warm: continue
                    mu = stu(fx[idx]); std = log_std.exp(); lp = torch.distributions.Normal(mu, std).log_prob(fa[idx]).sum(-1); ratio = torch.exp(lp-flp[idx])
                    surr = -torch.min(ratio*fadv[idx], ratio.clamp(1-float(R['clip']), 1+float(R['clip']))*fadv[idx]).mean()
                    bcl = (((mu-flab[idx])**2).mean(1)*fbm[idx]).sum()/fbm[idx].sum().clamp_min(1.); loss = surr+bcw*bcl
                    if float(R['bc0_w']) > 0:
                        with torch.no_grad(): m0 = ref0(fx[idx])
                        b0 = ((mu-m0)**2).mean(); loss = loss+float(R['bc0_w'])*b0; L['bc0'].append(float(b0.detach()))
                    opt_a.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(list(stu.parameters())+[log_std], float(R['grad_clip'])); opt_a.step()
                    with torch.no_grad():
                        log_std.data.copy_(torch.maximum(torch.minimum(log_std.data, std_hi), std_lo)); kl = (((fmu[idx]-mu.detach())**2)/(2*std.detach()**2)).sum(-1).mean()
                    L['surr'].append(float(surr.detach())); L['bc'].append(float(bcl.detach())); L['kl'].append(float(kl)); L['clipfrac'].append(float(((ratio-1).abs() > float(R['clip'])).float().mean()))
                    if float(kl) > 2*float(R['desired_kl']): lr = max(float(R['lr_min']), lr/1.5)
                    elif float(kl) < float(R['desired_kl'])/2: lr = min(float(R['lr_max']), lr*1.5)
                    for pg in opt_a.param_groups: pg['lr'] = lr
            env.pop_stats(); state['it'] += 1; state['env_steps'] += BT; wall = wall0+(time.time()-t_all); state['wall_s'] = wall
            m = lambda k: (sum(L[k])/len(L[k])) if L[k] else None; E_ = ep.cpu().numpy(); tot = E_.sum(0); rate = lambda k_: float(tot[k_]/max(tot[0], 1.))
            row = {'it': state['it'], 'env_steps': state['env_steps'], 'wall_s': round(wall, 1), 'critic_warmup': warm, 'lr': lr, 'bc_w': round(bcw, 4), 'reward_per_step': float(br.mean()),
                   'episodes': int(tot[0]), 'succ_student': rate(1), 'pose_student': rate(2), 'held_student': rate(3), 'episode_return': sum(fin_ret)/len(fin_ret) if fin_ret else None,
                   **{f'succ_student_{CN[c]}': float(E_[c, 1]/max(E_[c, 0], 1.)) for c in act_c},
                   'value_loss': m('vf'), 'return_mean': float(fret.mean()), 'return_std': float(fret.std()), 'value_explained': float(1.-(adv**2).mean()/fret.var().clamp_min(1e-9)), 'surrogate': m('surr'), 'bc_mse': m('bc'), 'bc0_mse': m('bc0'), 'kl': m('kl'), 'kl_before_update': kl0, 'clip_frac': m('clipfrac'), 'bc_share': float(fbm.mean()),
                   'std_rel_arm': float((log_std.detach().exp()/s0)[:7].mean()), 'std_rel_fingers': float((log_std.detach().exp()/s0)[7:].mean()), 'steps_per_s': round(BT/(time.time()-t0)),
                   'adapt_succ_mean': float(((aK+1e-9)/(aN+1e-9))[aN > .5].mean()) if bool((aN > .5).any()) else None}
            if NOM is not None: row.update(episodes_nominal=int(nmS[0, 0]), succ_student_nominal=float(nmS[0, 1]/nmS[0, 0].clamp(min=1.)), succ_student_randomised=float(nmS[1, 1]/nmS[1, 0].clamp(min=1.)))
            if not all(math.isfinite(v) for v in (row['value_loss'] or 0., row['surrogate'] or 0.)): rc, reason = 3, 'non-finite loss'; break
            flog.write(json.dumps(row)+'\n'); flog.flush(); print(json.dumps(row), flush=True)
            if WB is not None:
                try: WB.log({f'student_rl/{k}': v for k, v in row.items() if isinstance(v, (int, float)) and not isinstance(v, bool) and k not in ('it', 'env_steps')}, step=int(state['env_steps']))
                except Exception as e_: print('wandb log failed:', repr(e_)[:200], flush=True)
            if time.time()-t_latest >= C['latest_minutes']*60: save_ckpt(latest); save_state(); t_latest = time.time()
            if state['it'] % int(C['ckpt_iters']) == 0: pth = out/f"student_{state['it']}.pt"; save_ckpt(pth); state['ckpts'].append(pth.name); save_state()
    except RuntimeError as e:
        rc, reason = 4, f'RuntimeError: {e}'[:500]
    save_ckpt(latest); done = state['it'] >= C['max_iters'] or wall0+(time.time()-t_all) >= C['wall_hours']*3600
    if rc == 0 and done: save_ckpt(out/'final.pt')
    save_state(status='complete' if (rc == 0 and done) else ('aborted' if rc else 'paused'), reason=reason)
    (out/'done.marker').write_text(json.dumps({'status': state['status'], 'reason': reason, 'it': state['it'], 'wall_s': state['wall_s']})+'\n')
    if WB is not None:
        try: WB.finish()
        except Exception: pass
    print('END', state['status'], reason, flush=True); return rc


if __name__ == '__main__':
    sys.exit(main())
