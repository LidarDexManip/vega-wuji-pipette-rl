"""(12-07, user: "could we train a FB-CPR with this data?" -> "could you do both?") FB-CPR (skills/fbcpr.py) on the in-hand pipette env.

The env is train_tracker's (tracker_env time-free mode, DR, VOC schedule, termination) with skills/inhand_goal.py's hooks for the starts, the
goals (used only to evaluate goal reaching: z = B(goal state)) and its per-step bookkeeping (end errors, contacts). No task reward is used for
training: FB is reward-free, CPR's discriminator compares the replay with the HF glove takes, the auxiliary critic sees the aux reward below.

state s_B (B, discriminator; 61): fingers q (20), fingers qd x 0.1 (20), pipette in the wrist frame: position x 10 (3) + rotation 6D (6), its
          velocity in the wrist frame: linear (3), angular x 0.1 (3); wrist vs its start pose W0 (in the current wrist frame): cm (3) + rotvec (3)
state s   (actor, F, critics): s_B + contacts of the palm and the 5 distal links (6) + the previous active action (27)
expert    windows of the glove takes (skills/data/skill4obj_series_50hz.npz, kinds fbcpr.expert.kinds) in s_B, ANCHORED on the sim starts: from a
          random usable segment start t_s, the pipette relation = L_start . D(t_s)^-1 D(t) (the demo's motion of the pipette relative to the hand,
          in the pipette frame: blind to the release's 1-5 cm hand-pipette registration error), fingers = q_start + finger_scale x (q(t) - q(t_s)),
          velocities by finite differences, wrist error 0; windows up to anchor_max_steps after t_s (so the expert also covers displaced grips)
aux       tips share - w_wrist min((wrist mm / 10)^2, 4) - w_wrot min((wrist deg / 10)^2, 4) - w_dda |a_t - 2 a_t-1 + a_t-2|^2 - w_fail x drop
rollout   z per world, redrawn at each reset and every z_every steps: expert_rollout_frac an expert window's encoding, else a z of the last
          update's training mix; eval_frac of the worlds (fixed) always use z = B(s_goal) of their own goal (the ihg goals: relation, fingers,
          zero velocity, wrist at W0) with the mean action -> logged success / end errors per goal class and value (the ihg success test)
   .venv-rl-head/bin/python -I skills/train_fbcpr.py tracker/configs/fbcpr_p01L4A_left_g3.json [--minutes M]"""
import argparse, json, math, os, sys, time
from pathlib import Path
import numpy as np, torch

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
G1 = Path(os.environ.get('G1PS_ROOT', str(ROOT/'deps_from_g1ps')))
sys.path[:0] = [str(HERE), str(ROOT/'tracker'), str(G1/'tools/rl')]
import tracker_env as E
import inhand_goal as IH
import fbcpr as FB

FDEF = dict(agent={}, buffer_steps=1000, updates_per_step=8, start_updates_steps=60, z_every=100, expert_rollout_frac=.5, eval_frac=.1, rollout_std=None,
            expert=dict(series='skills/data/skill4obj_series_50hz.npz', kinds=['vertical', 'rotate', 'grasp'], finger_scale=.5, anchor_max_steps=210),
            aux=dict(w_tips=1., w_wrist=.5, w_wrot=.5, w_dda=.05, w_fail=5.), log_every=24)

p = argparse.ArgumentParser(); p.add_argument('config', type=Path); p.add_argument('--out', type=Path); p.add_argument('--minutes', type=float); a0 = p.parse_args()
C = json.loads(a0.config.read_text()); FC = {**FDEF, **(C.get('fbcpr') or {})}
for k in ('expert', 'aux'): FC[k] = {**FDEF[k], **((C.get('fbcpr') or {}).get(k) or {})}
rel = lambda x: (Path(x) if Path(x).is_absolute() else (a0.config.parent/x)).resolve()
P = lambda x: (Path(x) if Path(x).is_absolute() else ROOT/x)
out = a0.out or rel(C['out']); out.mkdir(parents=True, exist_ok=True); fstate = out/'state.json'
state = json.loads(fstate.read_text()) if fstate.exists() else {'env_steps': 0, 'wall_s': 0., 'it': 0, 'starts': 0, 'ckpts': []}
torch.manual_seed(int(C.get('seed', 0))+state['starts'])

# ---------------------------------------------------------------- env (as tracker/train_tracker.py)
dr = C.get('dr'); TR = C.get('tracker', {})
kw = dict(dr=dr, extras=C.get('extras', {}), reward_scale=C.get('reward_scale', .01))
for k in ('arm_scale', 'finger_scale'):
    if C.get(k) is not None: kw[k] = C[k]
if C.get('group_scale'): kw['group_scale'] = C['group_scale']
kw.update(voc_scale=float(TR.get('voc_start', 0.)), voc_kp=TR.get('voc_kp', 400.), voc_kd=TR.get('voc_kd', 40.), voc_free_frac=TR.get('voc_free_frac', 0.),
          warp=tuple(TR.get('warp', (1., 1.))), idle_finger_mask=bool(TR.get('idle_finger_mask', False)), press_progress_w=float(TR.get('press_progress_w', 0.)), timefree=TR.get('timefree'))
for _k in ('plunger_weight', 'thumb_press_scale'):
    if C.get(_k) is not None: kw[_k] = C[_k]
env = E.BimanualGpuEnv(rel(C['task']), C['num_envs'], device=C.get('device', 'cuda:0'), seed=int(C.get('seed', 0))+state['starts'], nconmax=C.get('nconmax', 200),
                       njmax=C.get('njmax', 1600), naconmax_per_world=C.get('naconmax_per_world', 400), starts=C.get('starts'), **kw)
ihc = dict(C['ihg']); ihc['disc'] = {**(ihc.get('disc') or {}), 'updates': 0}   # the ihg AMP discriminator is not trained (no task reward here)
ihg = IH.InHandGoal(env, ihc); dev = env.device; N = env.num_envs
print('ihg (starts / goals / bookkeeping only):', json.dumps({k: ihg.summary[k] for k in ('starts', 'goals', 'horizon_steps')}), flush=True)
acts = env.action_names; act = ihg.act; da = len(act)
fn = json.loads(str(np.load(P(ihc['goals']))['info']))['finger_names']; fi = torch.as_tensor([acts.index(n) for n in fn], device=dev)
fq, fv = env.aq[fi], env.av[fi]; ov = env.obj_v['right']


def rotvec(R):   # (n, 3, 3) -> (n, 3)
    return E._rotvec(R)


def sB_from(q, qd, Lp, LR, v, w, dp, dr_):
    return torch.cat([q, .1*qd, 10.*Lp, LR[..., :, 0], LR[..., :, 1], v, .1*w, 100.*dp, dr_], -1)


def features(prev_a):
    W, O = env._poses('right'); RwT = W[:, :3, :3].transpose(-1, -2)
    Lp = (RwT@(O[:, :3, 3]-W[:, :3, 3])[..., None])[..., 0]; LR = RwT@O[:, :3, :3]
    v = (RwT@env.qvel[:, ov:ov+3, None])[..., 0]; w = (RwT@(O[:, :3, :3]@env.qvel[:, ov+3:ov+6, None]))[..., 0]
    dp = (RwT@(ihg.W0[:, :3, 3]-W[:, :3, 3])[..., None])[..., 0]; dr_ = rotvec(RwT@ihg.W0[:, :3, :3])
    sB = sB_from(env.qpos[:, fq], env.qvel[:, fv], Lp, LR, v, w, dp, dr_)
    import vega_extras as X
    cur = X.contacts(env)[0]; con = cur[:, ihg.cl_ids].float() if ihg.cl_ids is not None else torch.zeros(N, 6, device=dev)
    return torch.nan_to_num(torch.cat([sB, con, prev_a], -1), 0., 0., 0.), torch.nan_to_num(sB, 0., 0., 0.)


# ---------------------------------------------------------------- expert windows anchored on the sim starts
class Expert:
    def __init__(self, cfg):
        Z = np.load(P(cfg['series']), allow_pickle=True); assert 'oL' in Z.files, 'needs build_skill4_data.py --object'
        keep = np.isin(Z['kind'], cfg['kinds']); st, ln = Z['starts'][keep], Z['lens'][keep]; om = Z['om']
        vl = np.zeros(len(om), np.int64)   # consecutive usable frames from i within its sequence
        for s0, n in zip(st, ln):
            c = 0
            for i in range(s0+n-1, s0-1, -1): c = c+1 if om[i] else 0; vl[i] = c
        self.q = torch.as_tensor(Z['q'], dtype=torch.float32, device=dev); self.D = torch.as_tensor(Z['oL'], dtype=torch.float32, device=dev)
        self.vl = torch.as_tensor(vl, device=dev); self.cand = torch.nonzero(self.vl >= 12)[:, 0]; self.a = float(cfg['finger_scale']); self.amax = int(cfg['anchor_max_steps'])
        self.info = {'kinds': cfg['kinds'], 'usable_frames': int((vl > 0).sum()), 'segment_starts': int(len(self.cand))}

    def set_starts(self, Lst, qst): self.Lst, self.qst = Lst, qst   # (S, 4, 4), (S, 20)

    def _states(self, ts, t, j):   # anchored s_B at frames t (segment start ts, start j), velocities by forward differences
        dt = .02; Ds = self.D[ts]; Rs, ps = Ds[:, :3, :3], Ds[:, :3, 3]
        def rel(tt): Dt = self.D[tt]; RsT = Rs.transpose(-1, -2); return RsT@Dt[:, :3, :3], (RsT@(Dt[:, :3, 3]-ps)[..., None])[..., 0]
        def anch(tt):
            R_, p_ = rel(tt); L = self.Lst[j]; return L[:, :3, :3]@R_, (L[:, :3, :3]@p_[..., None])[..., 0]+L[:, :3, 3]
        LR0, Lp0 = anch(t); LR1, Lp1 = anch(t+1)
        q0 = self.qst[j]+self.a*(self.q[t]-self.q[ts]); q1 = self.qst[j]+self.a*(self.q[t+1]-self.q[ts])
        v = (Lp1-Lp0)/dt; w = rotvec(LR1@LR0.transpose(-1, -2))/dt; z3 = torch.zeros_like(v)
        return sB_from(q0, (q1-q0)/dt, Lp0, LR0, v, w, z3, z3)

    def sample(self, n, seq):
        m = n//seq; ts = self.cand[torch.randint(len(self.cand), (m,), device=dev)]
        room = (self.vl[ts]-seq-2).clamp(min=0, max=self.amax); w = (torch.rand(m, device=dev)*(room+1).float()).long().clamp(max=room)
        t0 = ts+w; k = torch.arange(seq, device=dev); T = (t0[:, None]+k[None]).reshape(-1); TS = ts[:, None].expand(-1, seq).reshape(-1)
        j = torch.randint(len(self.Lst), (m,), device=dev)[:, None].expand(-1, seq).reshape(-1)
        return {'sB': self._states(TS, T, j), 'sB1': self._states(TS, T+1, j)}


expert = Expert(FC['expert'])
W_, O_ = env._poses('right'); RwT_ = W_[:, :3, :3].transpose(-1, -2); L_ = torch.eye(4, device=dev).repeat(N, 1, 1)
L_[:, :3, :3] = RwT_@O_[:, :3, :3]; L_[:, :3, 3] = (RwT_@(O_[:, :3, 3]-W_[:, :3, 3])[..., None])[..., 0]
js = ihg.gj[ihg.g]; uj = torch.unique(js); first = torch.stack([torch.nonzero(js == j_)[0, 0] for j_ in uj])
expert.set_starts(L_[first], env.qpos[first][:, fq]); print('expert:', json.dumps(expert.info), '| anchored on', len(uj), 'sim start(s)', flush=True)

# ---------------------------------------------------------------- agent, replay
s0, sB0 = features(torch.zeros(N, da, device=dev)); ds, dB = s0.shape[1], sB0.shape[1]
agent = FB.FBcpr(ds, dB, da, FC['agent'], dev); AC = agent.C; dz = agent.dz
rb = FB.Replay(int(FC['buffer_steps']), N, ds, dB, da, dz, dev)
if (out/'latest.pt').exists():
    ck = torch.load(out/'latest.pt', map_location=dev, weights_only=False); agent.load_state_dict(ck['agent']); print('resumed from', out/'latest.pt', 'at', state['env_steps'], '(replay not kept)', flush=True)
elif C.get('init_ckpt'):
    ck = torch.load(rel(C['init_ckpt']), map_location=dev, weights_only=False); agent.load_state_dict(ck['agent']); print('warm start from', rel(C['init_ckpt']), flush=True)
print('fbcpr: s %d, s_B %d, actions %d, z %d, replay %d steps x %d worlds, agent %s' % (ds, dB, da, dz, rb.L, N, json.dumps({k: AC[k] for k in ('z_dim', 'f_hidden', 'f_layers', 'batch', 'discount', 'logo_coef', 'reg_coeff', 'reg_coeff_aux')})), flush=True)
n_par = sum(p_.numel() for p_ in agent.parameters()); print('parameters %.1f M' % (n_par/1e6), flush=True)

# ---------------------------------------------------------------- rollout state
ev = torch.zeros(N, dtype=torch.bool, device=dev); ev[:int(round(FC['eval_frac']*N))] = True
z = FB.project_z(torch.randn(N, dz, device=dev)); zage = torch.zeros(N, dtype=torch.long, device=dev)
ep = torch.arange(N, device=dev); ep_next = N; a_prev = torch.zeros(N, da, device=dev); a1 = torch.zeros(N, da, device=dev); a2 = torch.zeros(N, da, device=dev)
AX = FC['aux']; STEP = {}


@torch.no_grad()
def goal_sB(ids):
    g = ihg.g[ids]; L = ihg.gL[g]; z3 = torch.zeros(len(ids), 3, device=dev)
    return sB_from(ihg.gq[g], torch.zeros(len(ids), 20, device=dev), L[:, :3, 3], L[:, :3, :3], z3, z3, z3, z3)


@torch.no_grad()
def redraw(ids):
    if not len(ids): return
    e_ = ids[ev[ids]]; t_ = ids[~ev[ids]]
    if len(e_): z[e_] = agent.goal_z(goal_sB(e_))
    if len(t_):
        u = torch.rand(len(t_), device=dev) < float(FC['expert_rollout_frac']); xe = t_[u]; xm = t_[~u]
        if len(xe):
            S = AC['seq']; ex = expert.sample(len(xe)*S, S); z[xe] = FB.project_z(agent.B(agent.nB(ex['sB1'])).view(len(xe), S, -1).mean(1))
        if len(xm): zb = getattr(agent, 'zbuf', None); z[xm] = zb[torch.randint(len(zb), (len(xm),), device=dev)] if zb is not None else FB.project_z(torch.randn(len(xm), dz, device=dev))
    zage[ids] = 0


orig = env._reward_and_termination
def wrapped(r_):
    res = orig(r_); ihg.step_reward(res[3])   # ihg bookkeeping (end errors, contacts, progress); its reward is not used
    s1, sB1 = features(a_prev); L = ihg.last; fail = res[1]
    dda = ((a_prev-2*a1+a2)**2).sum(1)
    aux = AX['w_tips']*L[:, 5]/5.-AX['w_wrist']*((L[:, 2]/10.)**2).clamp(max=4.)-AX['w_wrot']*((L[:, 3]/10.)**2).clamp(max=4.)-AX['w_dda']*dda-AX['w_fail']*fail.float()
    STEP.update(s1=s1, sB1=sB1, aux=torch.nan_to_num(aux, 0., 0., 0.), fail=fail.clone(), last=L.clone(), prog=ihg.prog.clone(), g=ihg.g.clone()); return res
env._reward_and_termination = wrapped

# ---------------------------------------------------------------- loop
TRK = {'n': 0, 'm': {}}; EVS = {}; t_all = time.time(); wall0 = state['wall_s']; cap = (a0.minutes*60) if a0.minutes else float('inf'); t_latest = t_ckpt = time.time()
flog = open(out/'progress.jsonl', 'a'); state['starts'] += 1; CN = ihg.CN; Sc = ihg.cfg['success']
VZ = TR.get('voc_zero_by_steps'); voc = float(TR.get('voc_start', 0.))
def save(path):
    tmp = path.with_suffix('.tmp'); torch.save({'agent': agent.state_dict(), 'env_steps': state['env_steps'], 'cfg': AC, 'dims': [ds, dB, da]}, tmp); os.replace(tmp, path)
def save_state(): tmp = fstate.with_suffix('.tmp'); tmp.write_text(json.dumps(state, indent=1)+'\n'); os.replace(tmp, fstate)
s, sB = features(a_prev); redraw(torch.arange(N, device=dev)); rstd = FC['rollout_std']
while state['env_steps'] < float(C['max_env_steps']) and wall0+time.time()-t_all < float(C['wall_hours'])*3600 and time.time()-t_all < cap:
    t0 = time.time()
    with torch.no_grad():
        an = agent.act(s, sB, z, std=rstd); am = agent.act(s, sB, z, std=0); a = torch.where(ev[:, None], am, an)
        full = torch.zeros(N, env.nu, device=dev); full[:, act] = a; a2, a1, a_prev = a1, a_prev, a
        _, _, done, ex = env.step(full)
        rb.add(s, sB, a, STEP['s1'], STEP['sB1'], STEP['fail'], z, STEP['aux'], ep)
        dn = done.bool(); ids = torch.nonzero(dn)[:, 0]
        if len(ids):   # episode ends: eval statistics, new episode ids, z redrawn (ihg already sampled the new goals)
            e_ = ids[ev[ids]]
            if len(e_):
                L = STEP['last'][e_]; held = ex['success'][e_]; pt, rt = ihg._tol(Sc); g = STEP['g'][e_]
                ok = held & (L[:, 0] < pt[e_]*1e3) & (L[:, 1] < torch.rad2deg(rt[e_])) & (L[:, 2] < Sc['wrist_mm']) & (L[:, 3] < Sc['wrist_deg']) & (L[:, 5] >= 5)
                for k_, v_ in zip(g.tolist(), torch.stack([held.float(), ok.float(), L[:, 0], L[:, 1], L[:, 2], L[:, 5], STEP['prog'][e_]], 1).tolist()):
                    acc_ = EVS.setdefault(k_, [0.]*8); acc_[0] += 1
                    for i_, x_ in enumerate(v_): acc_[i_+1] += x_
            ep[ids] = torch.arange(ep_next, ep_next+len(ids), device=dev); ep_next += len(ids); a_prev[ids] = 0.; a1[ids] = 0.; a2[ids] = 0.
            TRK['ends'] = TRK.get('ends', 0)+len(ids); TRK['drops'] = TRK.get('drops', 0)+int(STEP['fail'][ids].sum())
        zage += 1; redraw(torch.nonzero(dn | (zage >= int(FC['z_every'])))[:, 0])
        s, sB = features(a_prev)
    t1 = time.time()
    if rb.n >= int(FC['start_updates_steps']):
        for _ in range(int(FC['updates_per_step'])):
            m_ = agent.update(rb, expert, state['env_steps'])
            for k_, v_ in m_.items(): TRK['m'][k_] = TRK['m'].get(k_, 0.)+v_
            TRK['n'] += 1
    state['env_steps'] += N; state['wall_s'] = wall0+time.time()-t_all; state['it_steps'] = state.get('it_steps', 0)+1
    if VZ and voc > 0:   # VOC <= a linear 1 -> 0 cap between env steps VZ[0] and VZ[1] (train_tracker's voc_zero_by_steps)
        capv = min(1., max(0., (float(VZ[1])-state['env_steps'])/(float(VZ[1])-float(VZ[0]))))
        if capv < voc: voc = capv if capv >= .05 else 0.; env.set_voc(voc)
    TRK['t_env'] = TRK.get('t_env', 0.)+t1-t0; TRK['t_upd'] = TRK.get('t_upd', 0.)+time.time()-t1; TRK['steps'] = TRK.get('steps', 0)+1
    if TRK['steps'] >= int(FC['log_every']):
        state['it'] += 1; row = {'it': state['it'], 'env_steps': state['env_steps'], 'wall_s': round(state['wall_s'], 1), 'voc_scale': voc,
                                  'steps_per_s': round(TRK['steps']*N/(TRK['t_env']+TRK['t_upd'])), 'env_s_per_step': round(TRK['t_env']/TRK['steps'], 4), 'upd_s_per_step': round(TRK['t_upd']/TRK['steps'], 4),
                                  'episodes': TRK.get('ends', 0), 'drop_frac': TRK.get('drops', 0)/max(TRK.get('ends', 0), 1), 'replay_steps': rb.n,
                                  **{k_: v_/max(TRK['n'], 1) for k_, v_ in TRK['m'].items()}}
        if EVS:
            tot = [sum(v_[i_] for v_ in EVS.values()) for i_ in range(8)]
            row.update(eval_episodes=int(tot[0]), eval_held=tot[1]/tot[0], eval_success=tot[2]/tot[0], eval_rel_mm=tot[3]/tot[0], eval_rel_deg=tot[4]/tot[0], eval_wrist_mm=tot[5]/tot[0],
                       eval_tips=tot[6]/tot[0], eval_prog=tot[7]/tot[0])
            vals = ihg.gval.tolist(); row['eval_per_goal'] = {('%+.0f' % (vals[k_]*30)): [int(v_[0]), round(v_[2]/v_[0], 3), round(v_[3]/v_[0], 1), round(v_[7]/v_[0], 2)] for k_, v_ in sorted(EVS.items())}
        flog.write(json.dumps(row)+'\n'); flog.flush()
        print(json.dumps({k_: (round(v_, 4) if isinstance(v_, float) else v_) for k_, v_ in row.items() if k_ in ('it', 'env_steps', 'steps_per_s', 'upd_s_per_step', 'voc_scale', 'drop_frac', 'fb_loss', 'orth', 'disc_loss', 'disc_reward', 'Q_fb', 'Q_disc', 'Q_aux', 'actor_loss', 'eval_episodes', 'eval_held', 'eval_success', 'eval_rel_mm', 'eval_prog', 'eval_tips')}), flush=True)
        TRK = {'n': 0, 'm': {}}; EVS = {}
        if time.time()-t_latest >= 5*60: save(out/'latest.pt'); save_state(); t_latest = time.time()
        ck_s = C.get('ckpt_steps')
        if ck_s and state['env_steps']//int(ck_s) > (state['env_steps']-N*int(FC['log_every']))//int(ck_s):
            pth = out/f"model_{state['env_steps']}.pt"; save(pth); state['ckpts'].append(pth.name); save_state()
save(out/'latest.pt'); state['status'] = 'complete' if state['env_steps'] >= float(C['max_env_steps']) else 'paused'; save_state(); print('END', state['status'], flush=True)
