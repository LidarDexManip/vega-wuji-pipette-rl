"""(12-02, user: "based on this checkpoint, further do a student alone refinement through RL") PPO fine-tuning of a distilled DIRECT student
(rl/distill.py, extras.student.direct) in its own deployable env, without the teacher. Why: the student executes absolute commands through the
real-streamer path (EMA, rate limits), and a teacher whose behaviour does not survive that path caps what DAgger can give (JsctRhf 1e8: 40 %
upright standard through its own path, 8 % through the direct path); RL on the student's own path optimises the outcome directly.

Actor   = the student network (StudentCNN / Student, its input normaliser frozen) as the mean of a Gaussian over the normalised absolute command
          (the 54 actuator outputs; the "go" output is not used) with a learned per-actuator log std, initialised from rl.init_std in RESIDUAL units
          (std_y = init_std * scale / cmd_sd); every world executes its sample through the direct path (env.x_dmask all on, env.x_dcmd).
Critic  = MLP on env.obs_critic (privileged full state + DR vector), running-normalised; trained alone for rl.critic_warmup iterations first.
Reward  = the env's own reward of the config (extras.w / goal ...; no AMP); a fail or the reference end terminates the episode (no bootstrap).
Anchor  = rl.bc_w x MSE (residual units, distill's w_act) between the actor mean and the FROZEN initial student on the same inputs, decaying
          linearly to rl.bc_w_end over rl.bc_decay_iters: keeps the distilled behaviour where RL has no reason to move it.
Checkpoints keep distill's student format (eval_pickup / record_pickup --student work unchanged) plus 'rl' (critic, log std, optimisers).

  .venv-rl-head/bin/python -I student_rl.py CONFIG.json [--minutes M] [--iters K]
config = a student config (task, dr, extras with extras.student.direct, starts, ...) + out + rl {init_student, lr, critic_lr, ...}
"""
import argparse, copy, json, os, sys, time
from pathlib import Path
import torch, torch.nn as nn
HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get('G1PS_ROOT', str(HERE.parent/'deps_from_g1ps')))
sys.path[:0] = [str(HERE), str(ROOT/'tools/rl')]
import vega_res_env as E
import distill as D

RL_DEF = dict(lr=1e-6, lr_min=1e-7, lr_max=3e-5, desired_kl=0.01, critic_lr=3e-4, gamma=0.99, lam=0.95, clip=0.2, epochs=4, minibatch=16384,
              init_std=0.05, std_min=0.01, std_max=0.3, critic_warmup=20, explore_prefixes=['R_arm', 'r_'], bc_w=0.5, bc_w_end=0.05, bc_decay_iters=200, vf_coef=1.0,
              critic_hidden=[512, 512, 256, 128], grad_clip=1.0, init_critic=False)


class Critic(nn.Module):
    def __init__(self, nin, hidden):
        super().__init__(); dims = [nin]+list(hidden); L = []
        for a, b in zip(dims[:-1], dims[1:]): L += [nn.Linear(a, b), nn.ELU()]
        L.append(nn.Linear(dims[-1], 1)); self.mlp = nn.Sequential(*L)
        self.register_buffer('mu', torch.zeros(nin)); self.register_buffer('var', torch.ones(nin)); self.register_buffer('count', torch.zeros(()))

    @torch.no_grad()
    def update_norm(self, x):
        n = x.shape[0]; m = x.mean(0); v = x.var(0, unbiased=False); c = self.count; tot = c+n
        d = m-self.mu; self.mu += d*n/tot; self.var = (self.var*c+v*n+d**2*c*n/tot)/tot; self.count = tot

    def forward(self, x):
        return self.mlp(((x-self.mu)/torch.sqrt(self.var+1e-6)).clamp(-10, 10)).squeeze(-1)


def main():
    p = argparse.ArgumentParser(); p.add_argument('config', type=Path); p.add_argument('--minutes', type=float); p.add_argument('--iters', type=int); a0 = p.parse_args()
    C = {**D.DEF, **json.loads(a0.config.read_text())}; R = {**RL_DEF, **(C.get('rl') or {})}
    rel = lambda x: (Path(x) if Path(x).is_absolute() else (a0.config.parent/x)).resolve()
    task = rel(C['task']); out = rel(C['out']); out.mkdir(parents=True, exist_ok=True)
    dr = C['dr'] if isinstance(C['dr'], dict) or C['dr'] is None else json.loads(rel(C['dr']).read_text())
    fstate = out/'state.json'; latest = out/'latest.pt'
    state = json.loads(fstate.read_text()) if fstate.exists() else {'it': 0, 'env_steps': 0, 'wall_s': 0., 'status': 'new', 'starts': 0, 'ckpts': []}
    if state['status'] == 'complete': print('already complete'); return 0
    (out/'done.marker').unlink(missing_ok=True)

    def save_state(**kw):
        state.update(kw); tmp = fstate.with_suffix('.tmp'); tmp.write_text(json.dumps(state, indent=1)+'\n'); os.replace(tmp, fstate)

    kw = dict(dr=dr, extras=C['extras'], reward_scale=C['reward_scale'], obs_mode='deployable')
    for k in ('arm_scale', 'finger_scale', 'group_scale', 'thumb_press_scale', 'plunger_weight'):
        if C.get(k) is not None: kw[k] = C[k]
    env = E.BimanualGpuEnv(task, C['num_envs'], device=C['device'], seed=C['seed']+state['starts'], nconmax=C['nconmax'], njmax=C['njmax'],
                           naconmax_per_world=C['naconmax_per_world'], starts=C['starts'], **kw)
    dev = env.device; N = env.num_envs; nu = env.nu; DX = getattr(env, 'x_depth', None)
    assert getattr(env, 'x_direct', False), 'student_rl: direct students only (extras.student.direct)'
    dmu, dsd = env.x_dmu, env.x_dsd; env.x_dmask = torch.ones(N, dtype=torch.bool, device=dev); env.x_go = None

    # actor = the distilled student (its normaliser stays frozen), anchor = a frozen copy of it
    src = rel(R['init_student']); ck0 = torch.load(src, map_location=dev, weights_only=False)
    assert ck0.get('direct') and ck0['nin'] == env.obs_actor.shape[1], (ck0.get('direct'), ck0['nin'], env.obs_actor.shape)
    assert torch.allclose(ck0['cmd_mu'].to(dev), dmu) and torch.allclose(ck0['cmd_sd'].to(dev), dsd), 'command normalisation differs from this env'
    mk = (lambda: D.StudentCNN(ck0['nin'], ck0['nout'], ck0['hidden'], (DX['H'], DX['W']), aux=ck0.get('aux', 0), cams=(ck0.get('depth') or {}).get('net_cams', (0, 1)))) if ck0.get('depth') \
        else (lambda: D.Student(ck0['nin'], ck0['nout'], ck0['hidden']))
    stu = mk().to(dev); stu.load_state_dict(ck0['student']); stu.freeze_after = 0.   # normaliser frozen
    ref = copy.deepcopy(stu).eval(); [q.requires_grad_(False) for q in ref.parameters()]
    w_act = (dsd/env.scale)**2
    for pre_, mul_ in (C.get('act_w_mult') or {}).items(): w_act[[i for i, n in enumerate(env.action_names) if n.startswith(pre_)]] *= float(mul_)
    w_act = w_act/w_act.mean()
    s_res = (env.scale/dsd).clamp(min=1e-6)   # normalised-command units per residual unit
    GROUPS = {g_: torch.as_tensor([i for i, n in enumerate(env.action_names) if n.startswith(p_)], device=dev)
              for g_, p_ in (('R_arm', 'R_arm'), ('r_fingers', 'r_'), ('L_arm', 'L_arm'), ('l_fingers', 'l_'))}
    EX = torch.as_tensor([n.startswith(tuple(R['explore_prefixes'])) for n in env.action_names], device=dev)   # explored (stochastic) actuators; the rest = the mean
    print('student_rl: explored actuators', int(EX.sum()), 'of', nu, flush=True)
    log_std = nn.Parameter(torch.log((float(R['init_std'])*s_res).clamp(1e-4, 1.)))
    std_lo, std_hi = torch.log((float(R['std_min'])*s_res).clamp(1e-5, 1.)), torch.log((float(R['std_max'])*s_res).clamp(1e-4, 2.))
    critic = Critic(int(env.obs_critic.shape[1]), R['critic_hidden']).to(dev)
    opt_a = torch.optim.Adam(list(stu.parameters())+[log_std], lr=float(R['lr'])); opt_c = torch.optim.Adam(critic.parameters(), lr=float(R['critic_lr']))
    lr = float(R['lr'])
    if R.get('init_critic') and ck0.get('rl') and not latest.exists():   # (12-03) continue from an RL student: its critic (+ normaliser) and log std too
        critic.load_state_dict(ck0['rl']['critic']); log_std.data.copy_(ck0['rl']['log_std'].to(dev)); print('student_rl: critic + log std from', src, flush=True)
    if latest.exists():
        ck = torch.load(latest, map_location=dev, weights_only=False); stu.load_state_dict(ck['student']); r_ = ck['rl']
        critic.load_state_dict(r_['critic']); log_std.data.copy_(r_['log_std']); opt_a.load_state_dict(r_['opt_a']); opt_c.load_state_dict(r_['opt_c']); lr = r_['lr']
        print('resumed', state['it'], flush=True)
    print('student_rl: init', src, '| actor input', ck0['nin'], 'critic input', critic.mu.shape[0], '| envs', N, '| depth', DX is not None, flush=True)

    def act_mean(net, xs, img):
        y = net(xs, img) if DX is not None else net(xs)
        return y[:, :nu]

    def save_ckpt(path):
        d = {k: v for k, v in ck0.items() if k not in ('student', 'opt')}
        d.update(student=stu.state_dict(), it=state['it'], rl={'critic': critic.state_dict(), 'log_std': log_std.data.clone(), 'opt_a': opt_a.state_dict(), 'opt_c': opt_c.state_dict(),
                                                                 'lr': lr, 'init_student': str(src), 'cfg': R})
        tmp = path.with_suffix('.tmp'); torch.save(d, tmp); os.replace(tmp, path)

    T = C['steps_per_iter']; B = T*N; g = torch.Generator(device=dev); g.manual_seed(C['seed']+7919*state['starts'])
    bx = torch.zeros(T, N, env.obs_actor.shape[1], device=dev); bc = torch.zeros(T, N, env.obs_critic.shape[1], device=dev)
    bimg = torch.zeros(T, N, *DX['obs'].shape[1:], dtype=DX['obs'].dtype, device=dev) if DX is not None else None
    ba = torch.zeros(T, N, nu, device=dev); blp = torch.zeros(T, N, device=dev); bmu = torch.zeros(T, N, nu, device=dev); bmu0 = torch.zeros(T, N, nu, device=dev)
    bv = torch.zeros(T, N, device=dev); br = torch.zeros(T, N, device=dev); bd = torch.zeros(T, N, device=dev)
    if getattr(env, 'x_pert', None) is not None: env.x_pert['scale'] = float((C['extras'].get('perturb') or {}).get('scale', 1.))
    state['starts'] += 1; save_state(status='running', config={k: (str(v) if isinstance(v, Path) else v) for k, v in C.items()})
    flog = open(out/'progress.jsonl', 'a'); t_all = time.time(); wall0 = state['wall_s']; t_latest = t_ckpt = time.time(); rc = 0; reason = None
    cap = a0.minutes*60 if a0.minutes else float('inf'); it_cap = state['it']+a0.iters if a0.iters else float('inf')
    max_it = C.get('max_iters', 10**9)
    ep_ret = torch.zeros(N, device=dev); fin_ret = []
    try:
        while state['it'] < max_it and state['it'] < it_cap and wall0+(time.time()-t_all) < C['wall_hours']*3600 and time.time()-t_all < cap:
            t0 = time.time(); n_done = n_succ = 0; fin_ret = []; warm = state['it'] < int(R['critic_warmup'])
            with torch.inference_mode():
                for t in range(T):
                    xs = env.obs_actor.clone(); xc = env.obs_critic.clone(); img = DX['obs'].clone() if DX is not None else None
                    mu = act_mean(stu, xs, img); mu0 = act_mean(ref, xs, img); std = log_std.exp()
                    a = torch.where(EX, mu+std*torch.randn(N, nu, device=dev, generator=g), mu)
                    lp = torch.distributions.Normal(mu[:, EX], std[EX]).log_prob(a[:, EX]).sum(-1)
                    bx[t] = xs; bc[t] = xc; ba[t] = a; blp[t] = lp; bmu[t] = mu; bmu0[t] = mu0; bv[t] = critic(xc)
                    if bimg is not None: bimg[t] = img
                    env.x_dcmd = dmu+dsd*a
                    _, rew, done, ex = env.step(torch.zeros(N, nu, device=dev))
                    br[t] = rew; bd[t] = done.float(); ep_ret += rew
                    dn = done.nonzero().squeeze(-1)
                    if len(dn): n_done += len(dn); n_succ += int(ex['success'][dn].sum()); fin_ret += ep_ret[dn].tolist(); ep_ret[dn] = 0.
                v_last = critic(env.obs_critic)
                adv = torch.zeros(T, N, device=dev); gae = torch.zeros(N, device=dev)
                for t in reversed(range(T)):
                    nv = v_last if t == T-1 else bv[t+1]; nd = 1.-bd[t]
                    delta = br[t]+float(R['gamma'])*nv*nd-bv[t]; gae = delta+float(R['gamma'])*float(R['lam'])*nd*gae; adv[t] = gae
                ret = adv+bv
            critic.update_norm(bc.view(B, -1)[torch.randint(B, (min(B, 65536),), device=dev, generator=g)])
            fx, fc, fa, flp, fmu, fmu0, fadv, fret = (z.reshape(B, *z.shape[2:]) for z in (bx, bc, ba, blp, bmu, bmu0, adv, ret))
            fimg = bimg.reshape(B, *bimg.shape[2:]) if bimg is not None else None
            fadv = (fadv-fadv.mean())/(fadv.std()+1e-8)
            bcw = float(R['bc_w'])+(float(R['bc_w_end'])-float(R['bc_w']))*min(1., state['it']/max(1, int(R['bc_decay_iters'])))
            mb = int(R['minibatch']); nmb = max(1, B//mb); L = {'surr': [], 'vf': [], 'bc': [], 'kl': [], 'clipfrac': []}; kl0 = None; klg = {}
            if not warm:   # pipeline check: before any update the actor mean on the stored inputs must equal the rollout mean (KL ~ 0)
                with torch.no_grad():
                    i0 = torch.arange(min(B, mb), device=dev); m0_ = act_mean(stu, fx[i0], fimg[i0] if fimg is not None else None); s0_ = log_std.exp()
                    kl0 = float((((fmu[i0]-m0_)**2)/(2*s0_**2)*EX).sum(-1).mean())
            for ep in range(int(R['epochs'])):
                perm = torch.randperm(B, device=dev, generator=g)
                for j in range(nmb):
                    idx = perm[j*mb:(j+1)*mb]
                    vl = ((critic(fc[idx])-fret[idx])**2).mean()
                    opt_c.zero_grad(set_to_none=True); (float(R['vf_coef'])*vl).backward(); nn.utils.clip_grad_norm_(critic.parameters(), float(R['grad_clip'])); opt_c.step(); L['vf'].append(float(vl))
                    if warm: continue
                    mu = act_mean(stu, fx[idx], fimg[idx] if fimg is not None else None); std = log_std.exp()
                    lp = torch.distributions.Normal(mu[:, EX], std[EX]).log_prob(fa[idx][:, EX]).sum(-1); ratio = torch.exp(lp-flp[idx])
                    s1 = ratio*fadv[idx]; s2 = ratio.clamp(1-float(R['clip']), 1+float(R['clip']))*fadv[idx]; surr = -torch.min(s1, s2).mean()
                    bcl = (w_act*(mu-fmu0[idx])**2).mean()   # in residual units (w_act = (cmd_sd / scale)^2, normalised)
                    loss = surr+bcw*bcl
                    opt_a.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(list(stu.parameters())+[log_std], float(R['grad_clip'])); opt_a.step()
                    with torch.no_grad():
                        log_std.data.copy_(torch.maximum(torch.minimum(log_std.data, std_hi), std_lo))
                        s_old = std.detach(); kd_ = ((fmu[idx]-mu.detach())**2)/(2*s_old**2)*EX; kl = kd_.sum(-1).mean()   # same std: KL = mean shift / std
                        for gn_, gi_ in GROUPS.items(): klg.setdefault(gn_, []).append(float(kd_[:, gi_].sum(-1).mean()))
                    L['surr'].append(float(surr)); L['bc'].append(float(bcl)); L['kl'].append(float(kl)); L['clipfrac'].append(float(((ratio-1).abs() > float(R['clip'])).float().mean()))
                    if float(kl) > 2*float(R['desired_kl']): lr = max(float(R['lr_min']), lr/1.5)
                    elif float(kl) < float(R['desired_kl'])/2: lr = min(float(R['lr_max']), lr*1.5)
                    for pg in opt_a.param_groups: pg['lr'] = lr
            st = env.pop_stats(); state['it'] += 1; state['env_steps'] += B; wall = wall0+(time.time()-t_all); state['wall_s'] = wall
            m = lambda k: (sum(L[k])/len(L[k])) if L[k] else None
            row = {'it': state['it'], 'env_steps': state['env_steps'], 'wall_s': round(wall, 1), 'critic_warmup': warm, 'lr': lr, 'bc_w': round(bcw, 4),
                   'reward_per_step': float(br.mean()), 'episodes': n_done, 'success': n_succ/max(1, n_done), 'episode_return': sum(fin_ret)/len(fin_ret) if fin_ret else None,
                   'value_loss': m('vf'), 'surrogate': m('surr'), 'bc_mse_res': m('bc'), 'kl': m('kl'), 'kl_before_update': kl0,
                   'kl_by_group': {k: round(sum(v)/len(v), 4) for k, v in klg.items()} if klg else None, 'clip_frac': m('clipfrac'),
                   'std_res_mean': float((log_std.exp()/s_res)[EX].mean()), 'steps_per_s': round(B/(time.time()-t0)), 'success_fraction (env)': st.get('success_fraction')}
            if not all(torch.isfinite(torch.as_tensor(v)) for v in (row['value_loss'] or 0., row['surrogate'] or 0.)): rc, reason = 3, 'non-finite loss'; break
            flog.write(json.dumps(row)+'\n'); flog.flush(); print(json.dumps(row), flush=True)
            if time.time()-t_latest >= C['latest_minutes']*60: save_ckpt(latest); save_state(); t_latest = time.time()
            if time.time()-t_ckpt >= C['ckpt_minutes']*60:
                pth = out/f"student_{state['it']}.pt"; save_ckpt(pth); state['ckpts'].append(pth.name); save_state(); t_ckpt = time.time()
    except RuntimeError as e:
        rc, reason = 4, f'RuntimeError: {e}'[:500]
    save_ckpt(latest); done = state['it'] >= max_it or wall0+(time.time()-t_all) >= C['wall_hours']*3600
    if rc == 0 and done: save_ckpt(out/'final.pt')
    save_state(status='complete' if (rc == 0 and done) else ('aborted' if rc else 'paused'), reason=reason)
    (out/'done.marker').write_text(json.dumps({'status': state['status'], 'reason': reason, 'it': state['it'], 'wall_s': state['wall_s']})+'\n')
    print('END', state['status'], reason, flush=True)
    return rc


if __name__ == '__main__':
    sys.exit(main())
