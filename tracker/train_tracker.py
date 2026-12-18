"""Real-robot line: resumable PPO on vega_res_env (layer: TRAINING on the RL env, MuJoCo Warp; not a physics demo). Node-ready: every
setting comes from the JSON config (env count, device, steps, wall hours, paths relative to the config unless absolute); checkpoints
latest.pt / model_<steps>.pt / final.pt; a restart with the same out dir resumes. Writes <out>/done.marker (status) at the end.

  .venv-rl-head/bin/python -I train.py CONFIG.json [--out DIR] [--minutes M]   (--minutes caps this invocation's wall time)
"""
import argparse, json, math, os, sys, time
from pathlib import Path
from types import SimpleNamespace
import torch
HERE = Path(__file__).resolve().parent
import os as _os
ROOT = Path(_os.environ.get('G1PS_ROOT', str(Path(__file__).resolve().parents[1]/'deps_from_g1ps')))   # node: export G1PS_ROOT=<g1-pipette-sim checkout>
sys.path[:0] = [str(HERE), str(ROOT/'tools/rl')]
import tracker_env as E   # TRACKER copy of rrline/train.py (sha256[:16] 418473dc27bab2ba, 11-06): env = tracker_env (VOC curriculum, time-warp)
import gpu_train as GT

DEF = dict(num_envs=1024, device='cuda:0', seed=0, max_env_steps=2e7, wall_hours=.33, ckpt_minutes=20., latest_minutes=5., steps_per_env=24,
           lr=3e-4, init_std=.1, entropy_coef=.001, arm_scale=None, finger_scale=None, group_scale=None, reward_scale=.01, no_value_clip=True, deployable=False,
           dr=None, extras={}, nconmax=200, njmax=1600, naconmax_per_world=400, starts=None, num_mini_batches=4)   # (12-15) num_mini_batches: PPO minibatches per epoch (16384 envs: 16 keeps the 4096-env minibatch size)

p = argparse.ArgumentParser(); p.add_argument('config', type=Path); p.add_argument('--out', type=Path); p.add_argument('--minutes', type=float); a0 = p.parse_args()
C = {**DEF, **json.loads(a0.config.read_text())}
# (11-10) data-parallel on several GPUs (node_tracker_ddp.sh: one process per GPU, each seeing only its own GPU; WORLD_SIZE / RANK set):
# rsl_rl averages gradients, KL (adaptive lr) and the observation normaliser over the ranks; here: per-rank env seeds, the curriculum's
# success statistics and the stop / non-finite decisions are reduced over the ranks so every rank takes the same decisions; rank 0 alone
# writes state, logs and checkpoints. env_steps / max_env_steps count all ranks. WORLD_SIZE unset = the single-GPU behaviour, unchanged.
WS = int(os.environ.get('WORLD_SIZE', '1')); RK = int(os.environ.get('RANK', '0')); main0 = RK == 0
rel = lambda x: (Path(x) if Path(x).is_absolute() else (a0.config.parent/x)).resolve()   # (11-09 fix: an absolute path was returned as str)
task = rel(C['task']); out = a0.out or rel(C.get('out', 'runs/'+a0.config.stem)); out.mkdir(parents=True, exist_ok=True)
dr = C['dr'] if isinstance(C['dr'], dict) or C['dr'] is None else json.loads(rel(C['dr']).read_text())
a = SimpleNamespace(**{k: C[k] for k in ('steps_per_env', 'lr', 'init_std', 'entropy_coef', 'no_value_clip', 'deployable', 'num_mini_batches')})
fstate = out/'state.json'; latest = out/'latest.pt'
state = json.loads(fstate.read_text()) if fstate.exists() else {'env_steps': 0, 'wall_s': 0., 'it': 0, 'status': 'new', 'starts': 0, 'ckpts': []}
if state['status'] == 'complete': print('already complete', state); sys.exit(0)
if main0: (out/'done.marker').unlink(missing_ok=True)


def save_state(**kw):
    state.update(kw)
    if not main0: return
    tmp = fstate.with_suffix('.tmp'); tmp.write_text(json.dumps(state, indent=1)+'\n'); os.replace(tmp, fstate)


kw = dict(dr=dr, extras=C['extras'], reward_scale=C['reward_scale'])
for k in ('arm_scale', 'finger_scale'):
    if C[k] is not None: kw[k] = C[k]
if C['group_scale']: kw['group_scale'] = C['group_scale']
if C['deployable']: kw['obs_mode'] = 'deployable'
TR = C.get('tracker', {}); CUR = TR.get('curriculum', {})
kw.update(voc_scale=float(state.get('voc_scale', TR.get('voc_start', 0.))), voc_kp=TR.get('voc_kp', 400.), voc_kd=TR.get('voc_kd', 40.), voc_free_frac=TR.get('voc_free_frac', 0.), warp=tuple(TR.get('warp', (1., 1.))), idle_finger_mask=bool(TR.get('idle_finger_mask', False)), press_progress_w=float(TR.get('press_progress_w', 0.)), timefree=TR.get('timefree'))
for _k in ('plunger_weight', 'thumb_press_scale'):
    if C.get(_k) is not None: kw[_k] = C[_k]
PC = TR.get('pen_curriculum')   # (11-23, user: "allow some penetration at the beginning but gradually reduce this permission") {pipette_mm, table_mm,
if PC: kw['pen_allow'] = {k: PC[k] for k in ('pipette_mm', 'table_mm', 'mode', 'dmin') if k in PC}   # full_until_steps, zero_by_steps}: full allowance, then linear to 0
def pen_frac(steps):
    if not PC: return 0.
    s0, s1 = float(PC.get('full_until_steps', 0.)), float(PC['zero_by_steps']); return min(1., max(0., (s1-steps)/max(1., s1-s0)))
env = E.BimanualGpuEnv(task, C['num_envs'], device=C['device'], seed=C['seed']+state['starts']+1000*RK, nconmax=C['nconmax'], njmax=C['njmax'],
                       naconmax_per_world=C['naconmax_per_world'], starts=C['starts'], **kw)
SK = None   # (12-03) skill-conditioned LLC (skills/skill_llc.py; config "skill"): demo in-hand starts, z in the observation, conditional AMP + latent consistency
if C.get('skill'):
    sys.path.insert(0, str(HERE.parent/'skills')); import skill_llc as SKm
    SK = SKm.SkillLLC(env, C['skill']); print('skill LLC:', json.dumps(SK.summary), '| obs dim', int(env.obs.shape[1]), flush=True)
B2 = None   # (12-04) phase B approach B2 (skills/b2_residual.py; config "b2"): residual RL on per-start stitched references to v15m (roll about the axis planned)
if C.get('ihg'):   # (12-06) in-hand goal policy (skills/inhand_goal.py; config "ihg"): basic grips -> nearby in-hand goals, one skill style per goal type; B2 interface
    assert not SK and not C.get('b2'), 'ihg excludes skill / b2 (x_skill_z slot)'
    sys.path.insert(0, str(HERE.parent/'skills')); import inhand_goal as IHm
    B2 = IHm.InHandGoal(env, C['ihg'], ws=WS); print('ihg:', json.dumps(B2.summary), '| obs dim', int(env.obs.shape[1]), flush=True)
    if (out/'b2_latest.json').exists(): B2.load_state_dict(json.loads((out/'b2_latest.json').read_text())); print('ihg curriculum resumed', B2.state_dict(), flush=True)
    if (out/'ihg_latest.pt').exists(): B2.load_torch(torch.load(out/'ihg_latest.pt', map_location=env.device, weights_only=False)); print('ihg discriminator resumed', flush=True)
if C.get('b2'):
    assert not SK, 'b2 and skill are exclusive (both use the x_skill_z observation slot)'
    assert (C['extras'].get('goal') or {}).get('from_s') is None, 'b2 gates the goal reward per world (goal_from): set extras.goal.from_s to null'
    sys.path.insert(0, str(HERE.parent/'skills')); import b2_residual as B2m
    B2 = B2m.B2Ref(env, C['b2'], ws=WS); print('b2:', json.dumps(B2.summary), '| obs dim', int(env.obs.shape[1]), flush=True)
    if (out/'b2_latest.json').exists(): B2.load_state_dict(json.loads((out/'b2_latest.json').read_text())); print('b2 curriculum resumed', B2.state_dict(), flush=True)
venv, runner = GT.make_runner(env, a, None)
if latest.exists(): runner.load(str(latest), map_location=env.device); print('resumed from', latest, 'at', state['env_steps'], flush=True)
elif C.get('init_ckpt'):   # (12-03) warm start of a NEW run (fresh state / step count) from another run's checkpoint (actor, critic, optimiser)
    runner.load(str(rel(C['init_ckpt'])), map_location=env.device); print('warm start (new run) from', rel(C['init_ckpt']), flush=True)
    if C.get('warm_action_std') is not None:   # (12-12) a finished run's std has collapsed (VRFam 0.025): the warm policy stops moving (VRGam: positive surrogate,
        n_ = 0                                 # flat reward terms for 5e7 steps). Raise every action's std to at least this value once, at the warm start only.
        for m_ in runner.alg.actor.modules():
            if hasattr(m_, 'std_param'):
                with torch.no_grad(): b_ = float(m_.std_param.mean()); m_.std_param.clamp_(min=float(C['warm_action_std'])); n_ += 1
                print('warm start: action std raised to >=', C['warm_action_std'], '| mean', round(b_, 4), '->', round(float(m_.std_param.detach().mean()), 4), flush=True)
        assert n_ == 1, f'warm_action_std: found {n_} scalar-std Gaussian modules'
elif C.get('actor_out_init_scale') is not None:   # (11-27) time-free runs: the residual is the whole command (arm up to 2.1 rad per unit), so a random
    import torch.nn as _nn                           # initial mean output swings the hand off the pipette; scale the actor's output layer -> ~zero residual
    lin_ = [m_ for m_ in runner.alg.actor.modules() if isinstance(m_, _nn.Linear)][-1]
    with torch.no_grad(): lin_.weight.mul_(float(C['actor_out_init_scale'])); lin_.bias.zero_()
    print('actor output layer scaled by', C['actor_out_init_scale'], tuple(lin_.weight.shape), flush=True)
if C.get('init_std_by_prefix') and not latest.exists() and not C.get('init_ckpt'):   # (12-14) an own initial action std for some actuators {name prefix: std}, fresh runs only
    n_ = 0                                                                                # (absolute finger residual: 0.35 x 1.5 rad of white noise per step drops the pipette at once)
    for m_ in runner.alg.actor.modules():
        if hasattr(m_, 'std_param'):
            an_ = list(env.action_names) if venv.slots is None else [env.action_names[i_] for i_ in venv.slots.tolist()]   # (12-17) the policy's own outputs (act_used_only)
            assert m_.std_param.numel() == len(an_), (m_.std_param.numel(), len(an_))
            with torch.no_grad():
                for pre_, v_ in C['init_std_by_prefix'].items():
                    ii_ = [i_ for i_, nm_ in enumerate(an_) if nm_.startswith(pre_)]; assert ii_, f'init_std_by_prefix: no actuator starts with {pre_}'
                    m_.std_param[ii_] = float(v_)
            n_ += 1
    assert n_ == 1, f'init_std_by_prefix: found {n_} scalar-std Gaussian modules'
    print('initial action std by actuator prefix', C['init_std_by_prefix'], flush=True)
if C.get('max_action_std') is not None:   # (11-28) cap the policy's action std (rsl_rl GaussianDistribution.std_range): with the actions clipped to [-1, 1]
    n_ = 0                                 # a larger std costs nothing, so the entropy bonus grew L4tf4's std 0.2 -> 3.0 with a hold-still mean
    for m_ in runner.alg.actor.modules():
        if hasattr(m_, 'std_range') and hasattr(m_, 'log_std_range'):
            m_.std_range[1] = float(C['max_action_std']); m_.log_std_range[1] = math.log(float(C['max_action_std'])); n_ += 1
    assert n_ == 1, f'max_action_std: found {n_} Gaussian distribution modules'
    print('action std capped at', C['max_action_std'], flush=True)
if C.get('min_action_std') is not None:   # (12-12) a floor on the action std (rsl_rl clamps std_param into std_range): keeps the policy exploring in a refinement run
    n_ = 0
    for m_ in runner.alg.actor.modules():
        if hasattr(m_, 'std_range') and hasattr(m_, 'log_std_range'):
            m_.std_range[0] = float(C['min_action_std']); m_.log_std_range[0] = math.log(float(C['min_action_std'])); n_ += 1
    assert n_ == 1, f'min_action_std: found {n_} Gaussian distribution modules'
    print('action std floor at', C['min_action_std'], flush=True)
if WS > 1:
    import torch.distributed as dist
    runner.alg.broadcast_parameters(); print(f'rank {RK}/{WS}: parameters synchronised', flush=True)
import caps   # (11-09) optional CAPS action smoothness on the policy mean (config "caps"; logged as loss 'symmetry'), as rl/train.py; absent -> nothing changes
if caps.attach(runner.alg, C.get('caps')): print('caps action smoothness attached:', C['caps'], flush=True)
AMP = None   # (11-25) adversarial motion prior (tracker/amp.py; config "amp": {"demo": path, "w", ...}); absent -> nothing changes
if C.get('amp'):
    import amp as AMPm
    AMP = AMPm.AMP(env, C['amp'], rel(C['amp']['demo']), ws=WS); famp = out/'amp_latest.pt'
    if AMP.fm_frac is not None: print('amp: finger features masked above', AMP.fm_thr, 'm lift; demo share masked', round(AMP.fm_frac, 3), flush=True)
    if getattr(AMP, 'rel', False): print('amp: finger_rel (dq + velocities, no absolute finger angles), D input', int(AMP.demo.shape[1]), 'until_s', AMP.cfg.get('until_s'), flush=True)   # (12-01)
    if getattr(AMP, 'J', None): print('amp: jump discriminator Dn, n', AMP.jn, 'w', AMP.jw, '| demo windows per n', AMP.jcnt, '| Dn input', int(AMP.demo_n.shape[1]), flush=True)   # (12-01)
    if famp.exists(): AMP.load_state_dict(torch.load(famp, map_location=env.device)); print('amp discriminator resumed from', famp, flush=True)
    print(f"amp: {len(AMP.demo)} demo transitions, {len(AMP.names)} features, w {AMP.w} (x reward_scale), D {AMP.cfg['hidden']}", flush=True)
CM = None   # (11-26) ConsMimic (tracker/consmimic.py; config "consmimic"): AMP = the style critic, the rest = the task critic; absent -> nothing changes
if C.get('consmimic') is not None:
    assert AMP is not None or (B2 is not None and float(B2.cfg.get('w_style', 0.)) > 0), 'consmimic needs "amp" or the ihg style term (the style reward)'
    import consmimic as CMm
    CM = CMm.ConsMimic(runner.alg, C['consmimic'], ws=WS); fcm = out/'cm_latest.pt'
    if fcm.exists(): CM.load_state_dict(torch.load(fcm, map_location=env.device, weights_only=False)); print('consmimic resumed from', fcm, 'it', CM.it, 'lambda', CM.lam, flush=True)
    print('consmimic:', CM.cfg, flush=True)
if SK is not None and (out/'skill_latest.pt').exists(): SK.load_state_dict(torch.load(out/'skill_latest.pt', map_location=env.device, weights_only=False)); print('skill discriminator resumed', flush=True)
elif SK is not None and C['skill'].get('init_disc'): SK.load_state_dict(torch.load(rel(C['skill']['init_disc']), map_location=env.device, weights_only=False)); print('skill discriminator warm start from', rel(C['skill']['init_disc']), flush=True)
save_state(starts=state['starts']+1, status='running', config=dict(file=str(a0.config), C={k: (str(v) if isinstance(v, Path) else v) for k, v in C.items()}, env=env.cfg,
                                                                    ppo=GT.train_cfg(a), obs_dim=int(env.obs.shape[1]), valid_starts=len(env.valid_starts)))
nf = torch.zeros(1, dtype=torch.long, device=env.device); orig = env._reward_and_termination
# (11-24, user: "output the total rewards every certain numbers of steps and the split reward/cost for each value, maybe show that in wandb")
# per-term reward accounting on this rank's worlds, accumulated on the GPU over the iteration's rollout (no sync per step), reported per
# control step and in the units PPO sees (x reward_scale): reward/<term> = weight x value (+ reward, - cost; the time-windowed tracking
# weights as applied), raw/<term> = the unweighted value, share/<term> = |term| / sum |terms|. The decomposition is rl/reward_breakdown.py's;
# reward/_other = env reward - sum of the terms (gate penalties, press progress, nan guards: ~0 when nothing else acts).
RL = {'w': {}, 'raw': {}, 'n': 0, 'ret': None, 'ret_sum': torch.zeros((), device=env.device), 'ret_n': torch.zeros((), device=env.device), 'len_sum': torch.zeros((), device=env.device), 'len': None}
Wx = env.xcfg['w']; RS = float(env.reward_scale)
def _acc(D, name, v):
    v = torch.nan_to_num(torch.as_tensor(v, dtype=torch.float32, device=env.device), 0., 0., 0.); s = v.sum() if v.ndim else v*env.num_envs
    D[name] = D[name]+s if name in D else s
def account(rew, info):
    try:
        parts = []
        for s in getattr(env, 'x_sides', ('right', 'left')):   # (11-24) active sides only
            I = info.get(s) or {}; T = I.get('terms') or {}; tw = I.get('tw_eff')
            for n_, v in T.items():
                w_ = tw[n_] if tw is not None else float(env.xcfg['track_w'].get(f'{n_}_{s}', env.xcfg['track_w'].get(n_, 0.)))
                parts.append((f'track_{s}_{n_}', w_*v)); _acc(RL['raw'], f'track_{s}_{n_}', v)
        if 'smooth' in info: parts.append(('env_smooth', -float(env.xcfg['w'].get('smooth', .01))*info['smooth'])); _acc(RL['raw'], 'env_smooth', info['smooth'])   # (11-30) the env's weight (log only)
        if 'plunger_term' in info: parts.append(('env_plunger', info['plunger_term']))
        if 'press_progress' in info: parts.append(('press_progress', info['press_progress']))
        for key, val in (info.get('extras') or {}).items():
            nm = key[2:]; _acc(RL['raw'], nm, val)
            w_x = AMP.w if (nm == 'amp' and AMP is not None) else float(B2.cfg['w_'+nm[3:]]) if (B2 is not None and nm.startswith('b2_')) else float(Wx.get(nm, 0.))
            if w_x != 0: parts.append((nm, (1. if key.startswith('t_') else -1.)*w_x*val))
        tot = 0.
        for n_, v in parts: v = torch.nan_to_num(torch.as_tensor(v, dtype=torch.float32, device=env.device), 0., 0., 0.)*RS; _acc(RL['w'], n_, v); tot = tot+v
        _acc(RL['w'], '_other', rew-tot); _acc(RL['w'], '_total', rew); RL['n'] += env.num_envs
    except Exception as e_:   # accounting must never stop training
        if not RL.get('warned'): print('reward accounting off:', repr(e_)[:300], flush=True); RL['warned'] = True
def wrapped(res_):
    nf[0] += (~(torch.isfinite(env.qpos).all(1) & torch.isfinite(env.qvel).all(1))).sum(); out_ = orig(res_)
    if AMP is not None:   # (11-25) style reward of the transition (previous state -> this state), x w x reward_scale
        rs_, d_ = AMP.step_reward(); info_ = out_[3]; info_['extras'] = {**(info_.get('extras') or {}), 't_amp': rs_}
        AMP.st['d_sum'] = AMP.st.get('d_sum', 0.)+d_.sum(); AMP.st['r_sum'] = AMP.st.get('r_sum', 0.)+rs_.sum(); AMP.st['cnt'] = AMP.st.get('cnt', 0)+len(rs_)
        if CM is None: out_ = (out_[0]+AMP.w*RS*rs_, *out_[1:]); acc_ = out_[0]
        else: CM.last_style = AMP.w*RS*rs_; acc_ = out_[0]+CM.last_style   # (11-26) ConsMimic: AMP is the style stream, not in the PPO (task) reward
        if CM is not None and CM.cfg['task_value'] == 'goal':   # (11-27) the constraint's task value = the goal reward only
            g_ = (info_.get('extras') or {}).get('t_goal'); CM.last_goal = None if g_ is None else float(Wx.get('goal', 0.))*RS*g_
    else: acc_ = out_[0]
    if SK is not None:   # (12-03) skill LLC: conditional style + latent consistency
        rs_, rc_, ok_, ro_, rg_, okt_ = SK.step_reward(); info_ = out_[3]
        info_['extras'] = {**(info_.get('extras') or {}), 't_skill_style': rs_, 't_skill_cons': rc_, 't_skill_obj': ro_, 't_skill_grip': rg_}
        add_ = (float(SK.cfg['w_style'])*rs_+float(SK.cfg['w_cons'])*rc_+float(SK.cfg['w_obj'])*ro_+float(SK.cfg['w_grip'])*rg_)*RS; out_ = (out_[0]+add_, *out_[1:]); acc_ = acc_+add_
    if B2 is not None:   # (12-04) B2: reference tracking (pipette world / in hand / roll), goal reward only from each reference's goal_from
        info_ = out_[3]; ex_ = dict(info_.get('extras') or {}); add_, gate_, bx_ = B2.step_reward(info_); add_ = add_*RS   # (12-04) bx_: t_b2_* / p_b2_* terms
        sty_ = None
        if CM is not None and AMP is None and 't_b2_style' in bx_:   # (12-09) ConsMimic on an ihg run: its conditional AMP term is the style stream, not PPO reward
            sty_ = float(B2.cfg['w_style'])*RS*bx_['t_b2_style']; add_ = add_-sty_; CM.last_style = sty_
        g_ = ex_.get('t_goal')
        if g_ is not None: add_ = add_-float(Wx.get('goal', 0.))*RS*g_*(~gate_).float(); ex_['t_goal'] = g_*gate_.float()
        info_['extras'] = {**ex_, **bx_}; out_ = (out_[0]+add_, *out_[1:]); acc_ = acc_+add_+(sty_ if sty_ is not None else 0.)
    if main0: account(acc_, out_[3])
    return out_
env._reward_and_termination = wrapped
def reward_row():
    """Per-step means of this iteration (reward_scale units) and the mean return / length of the episodes that ended."""
    if not RL['n']: return {}
    names = sorted(RL['w']); vals = (torch.stack([RL['w'][k] for k in names])/RL['n']).tolist(); W_ = dict(zip(names, vals))
    rn = sorted(RL['raw']); R_ = dict(zip(rn, (torch.stack([RL['raw'][k] for k in rn])/RL['n']).tolist())) if rn else {}
    ab = sum(abs(v) for k, v in W_.items() if not k.startswith('_')) or 1.
    o = {'reward_total_per_step': W_.pop('_total'), 'reward_other_per_step': W_.pop('_other'), 'reward_terms': W_, 'reward_raw': R_,
         'reward_share': {k: v/ab for k, v in W_.items()}, 'reward_pos_per_step': sum(v for v in W_.values() if v > 0), 'reward_neg_per_step': sum(v for v in W_.values() if v < 0)}
    en = float(RL['ret_n'])
    if en > 0: o['episode_return'] = float(RL['ret_sum'])/en; o['episode_len_steps'] = float(RL['len_sum'])/en; o['episodes_ended'] = int(en)
    for k in ('w', 'raw'): RL[k] = {}
    RL['n'] = 0; RL['ret_sum'].zero_(); RL['ret_n'].zero_(); RL['len_sum'].zero_()
    return o
def track_returns(rew, dones):
    if not main0: return
    if RL['ret'] is None: RL['ret'] = torch.zeros(env.num_envs, device=env.device); RL['len'] = torch.zeros(env.num_envs, device=env.device)
    RL['ret'] += rew; RL['len'] += 1; d_ = dones.bool().view(-1)
    RL['ret_sum'] += RL['ret'][d_].sum(); RL['len_sum'] += RL['len'][d_].sum(); RL['ret_n'] += d_.sum(); RL['ret'][d_] = 0.; RL['len'][d_] = 0.
from torch.utils.tensorboard import SummaryWriter
writer = SummaryWriter(str(out/'tb')) if main0 else None; flog = open(out/'progress.jsonl', 'a') if main0 else None
WB = None; WBC = C.get('wandb')   # (11-24) optional {"project", "entity", "mode": online|offline|disabled, "name", "group", "tags"}; the run id is kept in state.json (resume continues it)
if main0 and WBC and WBC.get('mode', 'online') != 'disabled':
    try:
        import wandb
        import uuid; state.setdefault('wandb_id', uuid.uuid4().hex[:12])
        wkw = dict(project=WBC.get('project', 'vega-pipette'), entity=WBC.get('entity'), name=WBC.get('name', out.name), group=WBC.get('group'), tags=WBC.get('tags'),
                   id=state['wandb_id'], resume='allow', dir=str(out), config={k: (str(v) if isinstance(v, Path) else v) for k, v in C.items()})
        wmode = WBC.get('mode', 'online')
        try: WB = wandb.init(mode=wmode, **wkw)
        except Exception as e:   # online without a login (e.g. a new node): keep the run offline, `wandb sync <out>/wandb/offline-run-*` later
            if wmode != 'online': raise
            print('wandb online init failed, offline instead:', repr(e)[:200], flush=True); wmode = 'offline'; WB = wandb.init(mode=wmode, **wkw)
        save_state(); print('wandb:', WB.url if wmode == 'online' else f"offline run in {out}/wandb (wandb sync it)", flush=True)
    except Exception as e:
        print('wandb off:', repr(e)[:300], flush=True); WB = None
PRINT_EVERY = int(C.get('reward_print_every', 10))
WMD = None   # (12-17, user: "shorten the total training time from 8hr to 2hr on a single gpu, please use WM way on object reaction to hand movement /
if C.get('wm'):   # interaction") world-model Dyna (skills/wmd; config "wm"): a learned model of the physics, trained online on the real rollouts; after each
    assert B2 is not None and getattr(B2, 'spec', None) is not None and WS == 1, 'wm: ihg.spec runs on one GPU only'   # real iteration k more PPO iterations run
    sys.path.insert(0, str(HERE.parent/'skills')); from wmd import hook as WMh   # inside the model from clones of the real worlds. env_steps counts real +
    WMD = WMh.Dyna(env, B2, venv, runner.alg, C['wm'], nsteps=C['steps_per_env'])   # imagined steps (every step schedule follows it); real_steps = the real ones
    if (out/'wm_latest.pt').exists(): WMD.load_state_dict(torch.load(out/'wm_latest.pt', map_location=env.device, weights_only=False)); print('world model resumed', flush=True)
    print('world model Dyna:', json.dumps(WMD.cfg), flush=True)
alg = runner.alg; obs = venv.get_observations(); alg.train_mode(); nsteps = C['steps_per_env']; t_all = time.time(); wall0 = state['wall_s']
t_latest = t_ckpt = time.time(); rc = 0; reason = None; cap = (a0.minutes*60) if a0.minutes else float('inf')
voc = float(state.get('voc_scale', TR.get('voc_start', 0.))); succ_win = []; its_at_level = int(state.get('its_at_level', 0))
PR = TR.get('perturb_ramp_steps'); P0 = float((C['extras'].get('perturb') or {}).get('scale', 1.))   # (11-12) hand pushes ramped in over env steps [s0, s1]
def push_scale(steps): return P0 if not PR else P0*min(1., max(0., (steps-float(PR[0]))/max(1., float(PR[1])-float(PR[0]))))
if getattr(env, 'x_pert', None) is not None: env.x_pert['scale'] = push_scale(state['env_steps'])
FRS = TR.get('fine_ramp_steps')   # (11-16) curriculum of the FINE kernels of the in-hand / upright terms (vega_extras.mix_kern): 0 -> 1 over env steps [s0, s1]
def fine_r(steps): return 1. if not FRS else min(1., max(0., (steps-float(FRS[0]))/max(1., float(FRS[1])-float(FRS[0]))))
env.x_fine_r = fine_r(state['env_steps'])
if PC: env.set_pen_allow(pen_frac(state['env_steps']))   # (11-23) resume-safe
CVS = getattr(getattr(B2, 'spec', None), 'set_steps', None)   # (12-16) the contact-overlap term's curriculum (skills/ihg_spec.py cvol_sched), resume-safe
if CVS is not None and CVS(state['env_steps']) is not None: print('contact overlap term: threshold, weight =', CVS(state['env_steps']), flush=True)


def save_ckpt(path):
    if not main0: return
    runner.current_learning_iteration = state['it']; tmp = path.with_suffix('.tmp'); runner.save(str(tmp)); os.replace(tmp, path)
    if AMP is not None:   # (11-25) the discriminator next to each checkpoint (amp_<name>), and amp_latest.pt for a resume
        torch.save(AMP.state_dict(), out/'amp_tmp.pt'); import shutil; shutil.copy(out/'amp_tmp.pt', path.with_name('amp_'+path.name)); os.replace(out/'amp_tmp.pt', out/'amp_latest.pt')
    if SK is not None:   # (12-03) the skill discriminator next to each checkpoint (skill_<name>), skill_latest.pt for a resume
        torch.save(SK.state_dict(), out/'skill_tmp.pt'); import shutil; shutil.copy(out/'skill_tmp.pt', path.with_name('skill_'+path.name)); os.replace(out/'skill_tmp.pt', out/'skill_latest.pt')
    if B2 is not None: (out/'b2_latest.json').write_text(json.dumps(B2.state_dict()))   # (12-04) curriculum level
    if B2 is not None and hasattr(B2, 'torch_state'):   # (12-06) ihg: its conditional discriminator, next to each checkpoint + ihg_latest.pt
        torch.save(B2.torch_state(), out/'ihg_tmp.pt'); import shutil; shutil.copy(out/'ihg_tmp.pt', path.with_name('ihg_'+path.name)); os.replace(out/'ihg_tmp.pt', out/'ihg_latest.pt')
    if WMD is not None: torch.save(WMD.state_dict(), out/'wm_tmp.pt'); os.replace(out/'wm_tmp.pt', out/'wm_latest.pt')   # (12-17) the world model, for a resume
    if CM is not None:   # (11-26) the style critic + lambda / v* next to each checkpoint (cm_<name>), cm_latest.pt for a resume
        torch.save(CM.state_dict(), out/'cm_tmp.pt'); import shutil; shutil.copy(out/'cm_tmp.pt', path.with_name('cm_'+path.name)); os.replace(out/'cm_tmp.pt', out/'cm_latest.pt')


def keep_going():
    g = state['env_steps'] < C['max_env_steps'] and wall0+(time.time()-t_all) < C['wall_hours']*3600 and time.time()-t_all < cap
    if WS > 1: f = torch.tensor([float(g)], device=env.device); dist.broadcast(f, 0); g = bool(f.item())
    return g


try:
    while keep_going():
        t0 = time.time(); xs = {}
        with torch.inference_mode():
            for _ in range(nsteps):
                act_ = alg.act(obs)
                if CM is not None: CM.on_act(obs)
                obs, rew, dones, extras = venv.step(act_); alg.process_env_step(obs, rew, dones, extras); track_returns(rew, dones)
                if CM is not None: CM.on_step(dones, extras)
                if AMP is not None: AMP.after_step()
                if SK is not None: SK.after_step()
            alg.compute_returns(obs)
            cm_ = CM.on_returns(obs, voc) if CM is not None else {}
        t1 = time.time()
        if CM is not None: cm_.update(CM.update_critic())
        loss = alg.update()
        if cm_: loss = {**loss, **cm_}
        if SK is not None: loss = {**loss, **SK.update()}
        if B2 is not None: loss = {**loss, **B2.update()}
        if AMP is not None:
            ast_ = AMP.update(); c_ = max(AMP.st.get('cnt', 0), 1)
            loss = {**loss, **ast_, 'amp_d_rollout': float(AMP.st.get('d_sum', 0.))/c_, 'amp_r_rollout': float(AMP.st.get('r_sum', 0.))/c_, **AMP.rollout_stats()}; AMP.st = {}
        t2 = time.time(); st = env.pop_stats(); vst_ = 0
        if WMD is not None:   # (12-17) model fit + imagined PPO iterations; their env steps count into env_steps
            wm_, vst_ = WMD.after_update(); loss = {**loss, **wm_}; state['real_steps'] = state.get('real_steps', 0)+nsteps*env.num_envs
        wall = wall0+(time.time()-t_all); state['env_steps'] += nsteps*env.num_envs*WS+vst_; state['it'] += 1; state['wall_s'] = wall
        fs = env.pop_free_stats()
        if WS > 1:   # success statistics and the non-finite count over all ranks (the curriculum and the abort see the same numbers everywhere)
            ep_, fe_ = float(st.get('episodes', 0)), float(fs['episodes'])
            v = torch.tensor([st.get('success_fraction', 0.)*ep_, ep_, st.get('mean_episode_s', 0.)*ep_, fs['success_fraction']*fe_, fe_, float(nf[0])], dtype=torch.float64, device=env.device)
            dist.all_reduce(v); v = v.tolist()
            st['episodes'] = int(v[1]); st['success_fraction'] = v[0]/max(v[1], 1.); st['mean_episode_s'] = v[2]/max(v[1], 1.)
            fs = {'episodes': int(v[4]), 'success_fraction': v[3]/max(v[4], 1.)}; nf[0] = int(v[5])
        row = {'it': state['it'], 'env_steps': state['env_steps'], 'wall_s': round(wall, 1), 'steps_per_s': round(nsteps*env.num_envs*WS/(t2-t0)), 'gpus': WS,
               'action_std': float(alg.get_policy().output_std.mean()), 'action_std_active': float(alg.get_policy().output_std.detach().reshape(-1)[env.x_act_on if venv.slots is None else slice(None)].mean()) if getattr(env, 'x_act_on', None) is not None else None, **{k: float(v) for k, v in loss.items()}, **st,
               'contact_peak': env.stats_peak.tolist(), 'nonfinite_worlds': int(nf[0]), 'vram_gb': round(torch.cuda.max_memory_allocated()/2**30, 2)}
        row['voc_scale'] = voc; row['free_success_fraction'] = fs['success_fraction']; row['free_episodes'] = fs['episodes']
        if WMD is not None: row['real_steps'] = state['real_steps']; row['iter_s'] = round(time.time()-t0, 2)
        if getattr(env, 'x_pert', None) is not None: row.update(E.X.perturb_stats(env)); env.x_pert['scale'] = push_scale(state['env_steps'])   # (11-12)
        if FRS: env.x_fine_r = fine_r(state['env_steps']); row['fine_r'] = env.x_fine_r   # (11-16)
        if CVS is not None and CVS(state['env_steps']) is not None: row['cvol_thr'], row['cvol_w'] = CVS(state['env_steps'])   # (12-16)
        if PC:   # (11-23) penetration allowance
            f_ = pen_frac(state['env_steps'])
            if abs(f_-env.x_pen['frac']) > 1e-4: env.set_pen_allow(f_)
            row['pen_allow_frac'] = round(env.x_pen['frac'], 4); row['pen_allow_mm'] = [round(env.x_pen['frac']*float(PC.get('pipette_mm', 0.)), 2), round(env.x_pen['frac']*float(PC.get('table_mm', 0.)), 2)]
        succ_win = (succ_win+[row['success_fraction']])[-int(CUR.get('window_its', 5)):]; its_at_level += 1
        if voc > 0 and its_at_level >= int(CUR.get('min_its_per_level', 20)) and len(succ_win) == int(CUR.get('window_its', 5)) and min(succ_win) >= float(CUR.get('success_threshold', .6)):
            voc = voc*float(CUR.get('factor', .8)); voc = 0. if voc < float(CUR.get('floor', .05)) else voc; env.set_voc(voc); its_at_level = 0; succ_win = []
            row['voc_change'] = voc
        vz = TR.get('voc_zero_by_steps')   # (11-09) optional [s0, s1]: VOC <= a linear 1 -> 0 cap between env steps s0 and s1 (the success curriculum can go lower sooner)
        if vz and voc > 0:
            capv = min(1., max(0., (float(vz[1])-state['env_steps'])/(float(vz[1])-float(vz[0]))))
            if voc > capv: voc = capv if capv >= float(CUR.get('floor', .05)) else 0.; env.set_voc(voc); row['voc_change'] = voc; row['voc_capped'] = True
        state['voc_scale'] = voc; state['its_at_level'] = its_at_level
        if main0:
            rr_ = reward_row(); row.update(rr_)
            flog.write(json.dumps(row)+'\n'); flog.flush()
            print(json.dumps({k: row[k] for k in ('it', 'env_steps', 'wall_s', 'steps_per_s', 'action_std', 'action_std_active', 'success_fraction', 'mean_episode_s', 'nonfinite_worlds', 'voc_scale', 'free_success_fraction', 'pen_allow_mm', 'b2_level', 'b2_held_tail', 'b2_roll_err_deg', 'b2_E', 'b2_ker', 'ihg_level', 'ihg_succ_ax_s', 'ihg_succ_ro_s', 'ihg_succ_ax_l', 'ihg_succ_ro_l', 'ihg_succ_flip', 'ihg_E', 'ihg_ker', 'ihg_style_r', 'ihg_lat_r', 'ihg_wmm') if k in row}), flush=True)
            for k in ('mean_episode_s', 'success_fraction', 'steps_per_s', 'action_std', 'action_std_active', 'voc_scale', 'free_success_fraction'):
                if row.get(k) is not None: writer.add_scalar(f'train/{k}', row[k], state['env_steps'])
            if rr_:
                sc_ = {'reward/total_per_step': rr_['reward_total_per_step'], 'reward/positive_per_step': rr_['reward_pos_per_step'], 'reward/negative_per_step': rr_['reward_neg_per_step'],
                       'reward/_other': rr_['reward_other_per_step'], **{f'reward/{k}': v for k, v in rr_['reward_terms'].items()}, **{f'share/{k}': v for k, v in rr_['reward_share'].items()},
                       **{f'raw/{k}': v for k, v in rr_['reward_raw'].items()}}
                if 'episode_return' in rr_: sc_.update({'reward/episode_return': rr_['episode_return'], 'train/episode_len_steps': rr_['episode_len_steps']})
                for k, v in sc_.items(): writer.add_scalar(k, v, state['env_steps'])
                if state['it'] % PRINT_EVERY == 0:
                    top_ = sorted(rr_['reward_terms'].items(), key=lambda kv: -abs(kv[1]))[:10]
                    print(f"rewards it {state['it']}: total/step {rr_['reward_total_per_step']:+.4f} (+{rr_['reward_pos_per_step']:.4f} {rr_['reward_neg_per_step']:.4f})"
                          + (f", episode return {rr_['episode_return']:.2f}" if 'episode_return' in rr_ else '') + ' | ' + ', '.join(f'{k} {v:+.4f} ({100*rr_["reward_share"][k]:.0f}%)' for k, v in top_), flush=True)
            else: sc_ = {}
            if WB is not None:
                try:
                    lg_ = {f'train/{k}': v for k, v in row.items() if isinstance(v, (int, float)) and not isinstance(v, bool) and k not in ('it', 'env_steps')}
                    WB.log({**lg_, **sc_, 'it': state['it']}, step=int(state['env_steps']))
                except Exception as e: print('wandb log failed:', repr(e)[:200], flush=True)
        nf_ok_ = float(C.get('nonfinite_per_1e8', 0))*max(1., state['env_steps']/1e8)   # (11-29) default 0 = abort on the first one; a time-free run
        if int(nf[0]) > nf_ok_: rc, reason = 3, f"{int(nf[0])} non-finite world steps by it {state['it']}"; break   # tolerates a few (the env zeroes their
        # obs / rewards / AMP features and resets those worlds with a cleared warm start); the count restarts at 0 in a resumed process
        if time.time()-t_latest >= C['latest_minutes']*60: save_ckpt(latest); save_state(); t_latest = time.time()
        ck_s = C.get('ckpt_steps')   # (11-06) also a checkpoint every ckpt_steps env steps (crossing a multiple)
        if time.time()-t_ckpt >= C['ckpt_minutes']*60 or (ck_s and (state['env_steps']//int(ck_s)) > ((state['env_steps']-nsteps*env.num_envs*WS-vst_)//int(ck_s))):
            pth = out/f"model_{state['env_steps']}.pt"; save_ckpt(pth); state['ckpts'].append(pth.name); save_state(); t_ckpt = time.time()
except RuntimeError as e:
    rc, reason = 4, f'RuntimeError: {e}'[:500]
save_ckpt(latest)
done = state['env_steps'] >= C['max_env_steps'] or wall0+(time.time()-t_all) >= C['wall_hours']*3600
if rc == 0 and done: save_ckpt(out/'final.pt')
save_state(status='complete' if (rc == 0 and done) else ('aborted' if rc else 'paused'), reason=reason)
if main0: (out/'done.marker').write_text(json.dumps({'status': state['status'], 'reason': reason, 'env_steps': state['env_steps'], 'wall_s': state['wall_s'], 'gpus': WS})+'\n')
if WB is not None:
    try: WB.finish()
    except Exception: pass
print('END', state['status'], reason, flush=True); sys.exit(rc)
