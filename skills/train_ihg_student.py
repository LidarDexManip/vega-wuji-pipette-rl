"""(12-22) DAgger distillation of the in-hand reference teacher into the GOAL-ONLY student (skills/ihg_student.py: input = state + final goal,
output = the total command; label = the teacher's total command at the same state). Layer: TRAINING on the RL env (MuJoCo Warp).

Rollouts: the teacher's env with its randomisation and pushes. Each episode is driven by
    the teacher for the whole episode      with probability beta (1 -> beta_min over beta_iters iterations), else
    the teacher up to a random time, then the student   with probability p_mid (the hand-over time uniform over the clip's length), else
    the student from the start.
The label is always the teacher's command, also in states the student drove the hand into. Loss: MSE on the normalised command.
phase (12-23, skills/ihg_student.py): 'oracle' = the teacher's true reference index is an input (upper bound; the command network of the
two-network student is trained this way). 'est' = two networks: the command network (its training input carries the true index with
cmd_in 'true', the index it was actually fed in the rollout with 'deployed' (the estimate where the episode is estimate-fed), half / half
with 'mix') and a separate estimator network that tracks the index from the student's own observations (trained on the true wait now - its own estimate of
the last step, smooth L1, its own optimiser). The estimator runs on its own estimate in EVERY world from the start; which index the command
network is fed in a student-driven episode is drawn per episode: the estimate with probability rising 0 -> 1 over iterations est_ramp, else
the true index (so the first rollouts are not spoiled by an untrained estimator). est_aux_w > 0: the estimator has a second output trained
on the gate's deficit (StudentIO.est_aux; a dense target, training only). est {mode, dz, max, kappa}: the estimator's target / update rule
(skills/ihg_student.py EST_DEF); est_beta: its smooth-L1 beta (small = median-like, 1 = mean). freeze_cmd: train the estimator only (init = a command network
trained with phase 'oracle').
Clips are drawn class-uniform, inside a class by the student's own failure rate (adapt: p ~ floor + (1 - floor) (1 - success)^power; success of
student-from-the-start episodes, decayed counts). Resumable (latest.pt / state.json); every setting comes from the JSON config.

  .venv-rl-head/bin/python -I skills/train_ihg_student.py CONFIG.json [--minutes M] [--iters K]
config: teacher_config, teacher_ckpt, out, family {ref, goals, starts, stab_ref} (paths relative to the repo root), num_envs, seed, hidden, ...
        (DEF below)"""
import argparse, json, math, os, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent; sys.path.insert(0, str(HERE))
import ihg_student as IS

DEF = dict(num_envs=1024, device='cuda:0', seed=0, wall_hours=12., max_iters=10**9, steps_per_iter=24, buffer_iters=8, epochs=2., minibatch=16384, lr=1e-3, lr_end=1e-4, lr_iters=1500,
           beta_iters=150, beta_min=.15, p_mid=.5, hidden=[1024, 1024, 512, 256], latest_minutes=5., ckpt_iters=100, freeze_norm_after=3e7,
           adapt=dict(floor=.2, power=1., decay=.9, prior=.5, pseudo=2.), family=None, ihg=None, wandb=None, init=None, smooth_w=0., phase=None, est_hidden=[512, 512, 256], est_lr=1e-3, est_ramp=[40, 100], est_beta=.05, est_aux_w=0., est=None, freeze_cmd=False, cmd_in='true', noise=None, filt=None, nom_frac=0.)   # noise: overrides of the student's observation noise (default: the teacher's levels + NOISE_DEF)


def main():
    p = argparse.ArgumentParser(); p.add_argument('config', type=Path); p.add_argument('--minutes', type=float); p.add_argument('--iters', type=int); a0 = p.parse_args()
    C = {**DEF, **json.loads(a0.config.read_text())}; P = lambda x: (Path(x) if Path(x).is_absolute() else ROOT/x)
    out = P(C['out']); out.mkdir(parents=True, exist_ok=True); fstate = out/'state.json'; latest = out/'latest.pt'
    state = json.loads(fstate.read_text()) if fstate.exists() else {'it': 0, 'env_steps': 0, 'wall_s': 0., 'status': 'new', 'starts': 0, 'ckpts': []}
    if state['status'] == 'complete': print('already complete'); return 0
    (out/'done.marker').unlink(missing_ok=True)

    def save_state(**kw):
        state.update(kw); tmp = fstate.with_suffix('.tmp'); tmp.write_text(json.dumps(state, indent=1)+'\n'); os.replace(tmp, fstate)

    TC = json.loads(P(C['teacher_config']).read_text()); ov = {'adapt': None, **{k: str(P(v)) for k, v in (C['family'] or {}).items()}, **(C['ihg'] or {})}
    env, B = IS.make_env(TC, C['num_envs'], device=C['device'], seed=C['seed']+state['starts'], dr=True, ihg=ov, nom_frac=C['nom_frac']); dev = env.device; N = env.num_envs; NOM = getattr(env, 'x_nom', None)   # nom_frac: this share of the worlds runs the nominal physics (IS.nominal_worlds)
    ck = torch.load(latest, map_location=dev, weights_only=False) if latest.exists() else None
    ini = torch.load(P(C['init']), map_location=dev, weights_only=False) if (ck is None and C.get('init')) else None
    io = IS.StudentIO(env, B, norm=(ck or ini or {}).get('norm'), noise=C['noise'], seed=C['seed']+state['starts'], phase=C['phase'], est=C['est'], filt=C['filt']); res = IS.Result(env, B); teacher = IS.Teacher(env, P(C['teacher_ckpt']))
    EST = C['phase'] == 'est'; FRZ = bool(C['freeze_cmd']); assert C['cmd_in'] in ('true', 'mix', 'deployed'), C['cmd_in']; assert not FRZ or (EST and C.get('init')), 'freeze_cmd: phase est + init (a trained command network)'
    stu = IS.StudentNet(io.nin, io.nout, C['hidden'], freeze_after=float(C['freeze_norm_after'])).to(dev); opt = torch.optim.Adam(stu.parameters(), lr=C['lr'])
    AUX = EST and float(C['est_aux_w']) > 0
    est = IS.StudentNet(io.nin, 2 if AUX else 1, C['est_hidden'], freeze_after=float(C['freeze_norm_after'])).to(dev) if EST else None; opt_e = torch.optim.Adam(est.parameters(), lr=C['est_lr']) if EST else None
    G = len(B.gL); CN = B.CN; cls = B.gcls; nC = len(CN)
    aN = torch.zeros(G, device=dev); aK = torch.zeros(G, device=dev)   # adapt: decayed student-from-start episodes / successes per clip
    if ck is not None:
        stu.load_state_dict(ck['student']); opt.load_state_dict(ck['opt']); aN, aK = ck['aN'].to(dev), ck['aK'].to(dev); print('resumed', state['it'], flush=True)
        if EST: est.load_state_dict(ck['est']); opt_e.load_state_dict(ck['opt_e'])
    elif ini is not None:
        assert ini['nin'] == io.nin and ini.get('phase') in (('oracle', 'est') if C['phase'] else (None,)), ('init does not fit this student', ini['nin'], io.nin, ini.get('phase')); assert [float(a_) for a_ in (ini.get('filt') or [])] == list(io.filt), ('init: other pose filters', ini.get('filt'), io.filt)
        stu.load_state_dict(ini['student']); print('initial command network from', C['init'], '(phase', ini.get('phase'), ')', flush=True)
        if EST and ini.get('est') is not None and list(ini.get('est_hidden', [])) == list(C['est_hidden']) and int(ini.get('est_nout', 1)) == (2 if AUX else 1) and {**IS.EST_DEF, **(ini.get('est_cfg') or {})} == io.est: est.load_state_dict(ini['est']); print('initial estimator from', C['init'], flush=True)
    if FRZ: [q_.requires_grad_(False) for q_ in stu.parameters()]; stu.freeze_after = 0.
    AD = C['adapt']; prior = torch.zeros(G, device=dev); act_c = [c for c in range(nC) if len(B.members[c])]
    for c in act_c: prior[B.members[c]] = 1./(len(act_c)*len(B.members[c]))
    def set_mw():
        if not AD: B.mw = prior.clone(); return
        s = (aK+float(AD['pseudo'])*float(AD['prior']))/(aN+float(AD['pseudo'])); w = prior*(float(AD['floor'])+(1.-float(AD['floor']))*(1.-s).clamp(0., 1.)**float(AD['power']))
        for c in act_c: ii = B.members[c]; w[ii] = w[ii]/w[ii].sum()/len(act_c)   # the class shares stay uniform; inside a class by failure
        B.mw = w/w.sum()
    set_mw()
    g = torch.Generator(device=dev); g.manual_seed(C['seed']+1000*state['starts']+17)
    BIG = 10**9; beta = lambda it: max(float(C['beta_min']), 1.-it/max(1, C['beta_iters']))
    def draw(ids, b):
        n = len(ids); u = torch.rand(n, device=dev, generator=g); v = torch.rand(n, device=dev, generator=g); w = torch.rand(n, device=dev, generator=g)
        Tg = B.g_T[B.g[ids]].float(); return torch.where(u < b, torch.full((n,), BIG, device=dev), torch.where(v < float(C['p_mid']), (w*Tg).long(), torch.zeros(n, dtype=torch.long, device=dev)))
    tsw = draw(torch.arange(N, device=dev), beta(state['it']))
    r0_, r1_ = (float(v_) for v_ in C['est_ramp']); p_est = lambda it: min(1., max(0., (it-r0_)/max(1e-9, r1_-r0_)))   # share of episodes whose command input carries the estimate
    use_e = (torch.rand(N, device=dev, generator=g) < p_est(state['it'])) if EST else None
    T = C['steps_per_iter']; BS = C['buffer_iters']*T*N; bx = torch.zeros(BS, io.nin, device=dev); by = torch.zeros(BS, io.nout, device=dev); bpv = torch.zeros(BS, dtype=torch.bool, device=dev); filled = 0; ptr = 0
    bxe = torch.zeros(BS, io.nin, device=dev) if EST else None; bye = torch.zeros(BS, 2, device=dev) if EST else None   # the estimator's input; its targets (wait change, gate deficit)
    smooth_w = float(C['smooth_w'])
    WB = None; WBC = C.get('wandb')
    if WBC and WBC.get('mode', 'offline') != 'disabled':
        try:
            import wandb, uuid; state.setdefault('wandb_id', uuid.uuid4().hex[:12])
            WB = wandb.init(mode=WBC.get('mode', 'offline'), project=WBC.get('project', 'vega-pipette'), name=WBC.get('name', out.name), group=WBC.get('group'), tags=WBC.get('tags'), id=state['wandb_id'], resume='allow', dir=str(out), config=C)
        except Exception as e_: print('wandb off:', repr(e_)[:200], flush=True)
    save_state(starts=state['starts']+1, status='running', config=C, obs_dim=io.nin, clips=G, classes=CN)
    print('student: input', io.nin, 'output', io.nout, 'hidden', C['hidden'], '| clips', G, {CN[c]: len(B.members[c]) for c in act_c}, '| envs', N, flush=True)

    def save_ckpt(path):
        tmp = path.with_suffix('.tmp')
        torch.save({'student': stu.state_dict(), 'opt': opt.state_dict(), 'nin': io.nin, 'nout': io.nout, 'hidden': C['hidden'], 'norm': {k: v.cpu() for k, v in io.norm.items()}, 'it': state['it'], 'aN': aN.cpu(), 'aK': aK.cpu(),
                    'noise': io.nz, 'filt': list(io.filt), 'hist': [list(IS.HIST_Q), list(IS.HIST_O)], 'teacher_config': str(C['teacher_config']), 'teacher_ckpt': str(C['teacher_ckpt']), 'kind': 'ihg_goal_student_v1', 'phase': C['phase'],
                    **({'est': est.state_dict(), 'opt_e': opt_e.state_dict(), 'est_hidden': C['est_hidden'], 'est_nout': 2 if AUX else 1, 'est_cfg': io.est, 'est_max': io.est['max'], 'est_dz': io.est['dz']} if EST else {})}, tmp); os.replace(tmp, path)

    flog = open(out/'progress.jsonl', 'a'); t_all = time.time(); wall0 = state['wall_s']; t_latest = time.time(); rc = 0; reason = None
    cap = a0.minutes*60 if a0.minutes else float('inf'); it_cap = state['it']+a0.iters if a0.iters else float('inf')
    try:
        while state['it'] < C['max_iters'] and state['it'] < it_cap and wall0+(time.time()-t_all) < C['wall_hours']*3600 and time.time()-t_all < cap:
            t0 = time.time(); b = beta(state['it']); err = 0.; err_s = 0.; n_s = 0.; pq = p_est(state['it']); em = torch.zeros(8, device=dev)
            ep = torch.zeros(4, nC, 4, device=dev)   # mode (teacher / hand-over / student fed the true index or no phase / student fed its estimate) x class x (episodes, success with wrist, pose only, held)
            cN = torch.zeros(G, device=dev); cK = torch.zeros(G, device=dev); nmS = torch.zeros(2, 2, device=dev)   # student episodes in nominal / randomised worlds x (episodes, success)
            with torch.inference_mode():
                for _ in range(T):
                    A = teacher(); lab = io.to_norm(io.label(A)); use_t = env.episode_length_buf < tsw; us = ~use_t
                    if EST:   # the estimator runs on its own estimate in every world, whoever drives; the command input: the estimate (use_e) or the true index
                        xe = io.est_obs; de = est(xe)[:, 0]; le = io.est_label(); xd = io.est_update(de, ~use_e); ys = stu(xd)
                        xs = io.obs_true if C['cmd_in'] == 'true' else xd if C['cmd_in'] == 'deployed' else torch.where((torch.rand(N, device=dev, generator=g) < .5)[:, None], io.obs_true, xd)
                        be = ((env.episode_length_buf.float()-io.w)-B.phf).abs(); ue = us & use_e; p2 = (de-le)**2
                        em += torch.stack([p2.mean(), be.mean(), (be*ue).sum(), ((be > 2.)*ue).sum().float(), ue.sum().float(), (be*use_t).sum(), use_t.sum().float(), (io.w > .5).float().mean()])
                    else: xs = io.obs; ys = stu(xs)
                    i = torch.arange(ptr, ptr+N, device=dev) % BS; bx[i] = xs; by[i] = lab; bpv[i] = (env.episode_length_buf > 0) & (filled >= N); ptr = (ptr+N) % BS; filled = min(BS, filled+N)
                    if EST: bxe[i] = xe; bye[i, 0] = le; bye[i, 1] = io.est_aux()
                    e2 = ((ys-lab)**2).mean(1); err += float(e2.mean()); err_s += float((e2*us).sum()); n_s += float(us.sum())
                    io.step(io.to_cmd(torch.where(use_t[:, None], lab, ys)), A, use_t)
                    d = res.done
                    if bool(d.any()):
                        ids = d.nonzero().squeeze(-1); md = torch.where(tsw[ids] >= BIG, 0, torch.where(tsw[ids] > 0, 1, 2)); cg = cls[res.g[ids]]
                        if EST: md = torch.where((md == 2) & use_e[ids], torch.full_like(md, 3), md)
                        v = torch.stack([torch.ones(len(ids), device=dev), res.ok[ids].float(), res.pose[ids].float(), res.held[ids].float()], 1)
                        ep.view(-1, 4).index_add_(0, md*nC+cg, v)
                        st_ = md >= 2; cN.index_add_(0, res.g[ids][st_], torch.ones(int(st_.sum()), device=dev)); cK.index_add_(0, res.g[ids][st_], res.ok[ids][st_].float())
                        if NOM is not None: nmS.index_add_(0, (~NOM[ids][st_]).long(), torch.stack([torch.ones(int(st_.sum()), device=dev), res.ok[ids][st_].float()], 1))
                        tsw[ids] = draw(ids, b)
                        if EST: use_e[ids] = torch.rand(len(ids), device=dev, generator=g) < pq
                    io.observe()
            if AD: aN = float(AD['decay'])*aN+cN; aK = float(AD['decay'])*aK+cK
            set_mw()
            if not FRZ: stu.update_norm(bx[:filled][torch.randint(filled, (min(filled, 262144),), device=dev, generator=g)])
            if EST: est.update_norm(bxe[:filled][torch.randint(filled, (min(filled, 262144),), device=dev, generator=g)])
            fr = min(1., state['it']/max(1, C['lr_iters'])); lr = C['lr_end']+(C['lr']-C['lr_end'])*.5*(1.+math.cos(math.pi*fr))
            for pg in opt.param_groups: pg['lr'] = lr
            if EST:
                lr_e = C['lr_end']+(C['est_lr']-C['lr_end'])*.5*(1.+math.cos(math.pi*fr))
                for pg in opt_e.param_groups: pg['lr'] = lr_e
            mb = min(C['minibatch'], filled); nmb = max(1, int(round(float(C['epochs'])*filled/mb))); losses = []; sml = []; el = []; al = []
            perm = torch.cat([torch.randperm(filled, device=dev, generator=g) for _ in range(-(-nmb*mb//filled))])
            for j in range(nmb):
                idx = perm[j*mb:(j+1)*mb]
                if EST:   # the estimator: its own network and optimiser; smooth L1 with a small beta = close to the median (a change only when it is the likelier case)
                    oe = est(bxe[idx]); te = bye[idx]; l_e = nn.functional.smooth_l1_loss(oe[:, 0], te[:, 0], beta=float(C['est_beta']))
                    if AUX: l_a = nn.functional.smooth_l1_loss(oe[:, 1], te[:, 1], beta=.1); l_e = l_e+float(C['est_aux_w'])*l_a; al.append(float(l_a.detach()))
                    opt_e.zero_grad(set_to_none=True); l_e.backward(); nn.utils.clip_grad_norm_(est.parameters(), 1.); opt_e.step(); el.append(float(l_e.detach()))
                if FRZ: continue
                y = stu(bx[idx]); loss = ((y-by[idx])**2).mean()
                if smooth_w > 0:   # temporal smoothness: the change of the output over one control step should be the label's
                    sub = idx[:max(1, len(idx)//4)]; pv = sub[bpv[sub]]; pp = (pv-N) % BS
                    if len(pv): ls = (((stu(bx[pv])-stu(bx[pp]))-(by[pv]-by[pp]))**2).mean(); loss = loss+smooth_w*ls; sml.append(float(ls.detach()))
                opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(stu.parameters(), 1.); opt.step(); losses.append(float(loss.detach()))
            env.pop_stats(); state['it'] += 1; state['env_steps'] += T*N; wall = wall0+(time.time()-t_all); state['wall_s'] = wall
            E_ = ep.cpu().numpy(); tot = E_.sum(1); rate = lambda m_, k_: float(tot[m_, k_]/max(tot[m_, 0], 1.))
            E_[2] += E_[3]; tot = E_.sum(1)   # 'student' = every student-from-the-start episode; row 3 keeps the estimate-fed ones
            row = {'it': state['it'], 'env_steps': state['env_steps'], 'wall_s': round(wall, 1), 'beta': round(b, 3), 'lr': lr, 'loss': sum(losses)/len(losses) if losses else None, 'minibatches': nmb,
                   'mse_rollout': err/T, 'mse_student_states': err_s/max(n_s, 1.), 'steps_per_s': round(T*N/(time.time()-t0)),
                   'ep_teacher': int(tot[0, 0]), 'succ_teacher': rate(0, 1), 'ep_handover': int(tot[1, 0]), 'succ_handover': rate(1, 1),
                   'ep_student': int(tot[2, 0]), 'succ_student': rate(2, 1), 'pose_student': rate(2, 2), 'held_student': rate(2, 3),
                   **{f'succ_student_{CN[c]}': float(E_[2, c, 1]/max(E_[2, c, 0], 1.)) for c in act_c}, **{f'succ_teacher_{CN[c]}': float(E_[0, c, 1]/max(E_[0, c, 0], 1.)) for c in act_c},
                   'adapt_clips_seen': int((aN > .5).sum()), 'adapt_succ_mean': float(((aK+1e-9)/(aN+1e-9))[aN > .5].mean()) if bool((aN > .5).any()) else None, 'norm_count': float(stu.count)}
            if NOM is not None: row.update(ep_student_nominal=int(nmS[0, 0]), succ_student_nominal=float(nmS[0, 1]/nmS[0, 0].clamp(min=1.)), succ_student_randomised=float(nmS[1, 1]/nmS[1, 0].clamp(min=1.)))
            if sml: row['smooth_loss'] = sum(sml)/len(sml)
            if EST:
                m_ = em.tolist(); n3 = float(E_[3, :, 0].sum())
                if al: row['est_aux_loss'] = sum(al)/len(al)
                row.update(p_est=round(pq, 3), est_loss=sum(el)/len(el), est_rms_steps=math.sqrt(m_[0]/T), belief_abs_err_steps=m_[1]/T, belief_abs_err_student_est=m_[2]/max(m_[4], 1.), belief_gt2_student_est=m_[3]/max(m_[4], 1.),
                           belief_abs_err_teacher_driven=m_[5]/max(m_[6], 1.), est_waiting_share=m_[7]/T, ep_student_est=int(n3), succ_student_est=float(E_[3, :, 1].sum()/max(n3, 1.)),
                           succ_student_true=float((E_[2, :, 1].sum()-E_[3, :, 1].sum())/max(float(E_[2, :, 0].sum())-n3, 1.)))
            if not math.isfinite(row['loss'] if row['loss'] is not None else row.get('est_loss', 0.)): rc, reason = 3, 'non-finite loss'; break
            flog.write(json.dumps(row)+'\n'); flog.flush(); print(json.dumps(row), flush=True)
            if WB is not None:
                try: WB.log({f'student/{k}': v for k, v in row.items() if isinstance(v, (int, float)) and k not in ('it', 'env_steps')}, step=int(state['env_steps']))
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
