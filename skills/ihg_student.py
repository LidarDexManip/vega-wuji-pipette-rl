"""(12-22) GOAL-ONLY student of the in-hand reference teacher (skills/inhand_goal.py + skills/ihg_spec.py; e.g. H136WMn2).
User (relayed by the teacher session, 12-22): "start student policy training and don't stop refining until it can reach similar teach[er] policy
performance. Only gives the final goal and don't provide reference trajectory".

The teacher's actor reads the reference 0.02-0.24 s ahead and outputs a CORRECTION on the reference command, so a goal-only student can reuse
neither its input nor its output. Here:

  student input  (StudentIO.observe; nothing of the reference except its LAST frame = the final goal)
    proprio   finger q (20), qdot (20), wrist linear + angular velocity in the wrist frame (6), arm joints relative to the episode start (7),
              the command it sent last step (27, normalised), finger motion over the last 2 / 5 / 12 control steps (60); the teacher's noise
    object    pipette pose in the wrist frame (pos + 6D, the teacher's noise), its motion over the last 5 / 12 steps (slide vector + roll)
    goal      final pipette pose in the wrist frame (pos + 6D), final finger joints (20), total roll to do (unwrapped: direction and whole
              turns), final wrist pose relative to the start (pos + 6D)
    to go     goal pipette pose seen from the pipette now (pos + rotation vector, raw and log-encoded), roll to go, slide to go along the
              pipette axis, finger joints to go (20), the final wrist pose in the wrist frame of now (pos + 6D, pos also log-encoded)
    time      seconds since the episode start / 10 (a clock, not the reference's phase or length)
    phase     (12-23) how far the motion has come, in control steps of the motion the student learned: the value / 100, clock minus the
              value, sin / cos at 7 periods (16 numbers). Found 12-23 on the first student (GS1): the teacher's command is the reference
              at an index that WAITS while the pipette lags (the gate); that index is hidden from a goal-only student, and the samples
              where it had waited carry most of the imitation error. With the true index as an input the same student is far better
              (local check, 4096 worlds x 160 iterations: 84.0 -> 92.6 %).
                phase='oracle': the teacher's true index is fed. NOT a goal-only student: the upper bound, and the way the command
                    network of the two-network student is trained (its input must be exact while it learns).
                phase='est': two networks. A separate ESTIMATOR network keeps the student's own estimate of the accumulated wait
                    (clock minus index, >= 0): every step it reads the student's observation + the phase features of its last estimate
                    and outputs the wait's change (+-1 step per step, a dead zone of EST_DZ keeps "no wait" exact = the clock); trained
                    on (the true wait now) - (its own estimate of the last step), so it also corrects itself. The COMMAND network gets
                    the phase features of that estimate at run time and of the true index in its training input. Nothing of the
                    reference is read at run time: the estimate is recurrent state of the student.
              (The first attempt, one network with the belief as a 28th output trained on its own noisy belief (GS2, phase='learned'),
              was worse than no phase at all, even with the true index fed: the noisy input spoiled the command head. Removed.)
  student output = the TOTAL command, 27 values: the 7 arm joint targets as the change from the episode's start command, the 20 finger joint
                   targets absolute; both normalised by fixed constants stored in the checkpoint (norm: from the reference family's commands)
  label          = the teacher's total command at the same state: reference command of its gated frame + its wrist offset (damped least
                   squares on the wrist Jacobian) + its finger residual (StudentIO.label)

The env is the teacher's own (reference gate, DR, pushes, rewards, success test, episode end): the reference keeps running underneath as the
teacher's input and as the evaluator's clock, the student never reads it. StudentIO.step executes any total command through the same motor
path and keeps the teacher's own bookkeeping consistent (its 'previous action' and 'command offsets' observations = the command in effect,
expressed in its own units), so the teacher can label states the student drove the hand into (DAgger).
New file; nothing of the teacher's code is changed."""
import json, math, sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np, torch, torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT/'tracker'), str(ROOT/'deps_from_g1ps/tools/rl'), str(ROOT/'skills')]
import tracker_env as E, inhand_goal as IH
from ihg_spec import _six, _rodrigues

NOISE_DEF = dict(qa=.002)   # arm joint encoders (rad); everything else = the teacher's spec.obs_noise
HIST_Q, HIST_O = (2, 5, 12), (5, 12)
PH_P = (8., 16., 32., 64., 128., 256., 512.)   # phase features: sin / cos periods (control steps)
EST_MAX, EST_DZ = 1., .03   # phase='est' defaults: the wait estimate changes by at most EST_MAX steps per control step; a change below EST_DZ counts as none
EST_DEF = dict(mode='corr', dz=EST_DZ, max=EST_MAX, kappa=0.)   # mode 'corr': target = true wait now - own last estimate (in [-max, max], self-correcting but it feeds the
#   estimator's own error back into its target); 'rate': target = the wait of the last control step alone (1 - the gate's rate, in [0, max]: no feedback,
#   the estimate only grows, like the true wait); 'rate' with kappa in (0, 1): target = (1 - kappa) * the rate target + kappa * the corr target = the wait of the
#   last step + kappa * (the estimate's error before it): an observer - exact zeros while nothing waits and the estimate is right, and an error decays by
#   (1 - kappa) per step instead of staying for the rest of the episode (kappa 0 = pure rate, kappa 1 = corr)


def eval_config(teacher_cfg, base='tracker/configs/kin_p01L4ihgH136WMb_left_g3.json'):
    """the H136 line's evaluation config (the teacher session's mk_eval_cfg.py): base = the H136WMb config (the 136 clips video_h136b, the
    original randomisation ranges, success 6 mm / 10 deg + wrist 15 mm / 15 deg) with the teacher run's own reference gate"""
    Bc = json.loads((ROOT/base).read_text()); C = json.loads(Path(teacher_cfg).read_text()) if not isinstance(teacher_cfg, dict) else teacher_cfg; I = Bc['ihg']; I['gate'] = C['ihg']['gate']
    assert Path(C['task']).name == Path(Bc['task']).name and 'video_h136b' in I['ref']
    for k in ('achieve', 'success'): assert C['ihg'][k] == I[k], k
    assert C['ihg']['spec']['wrist_action'] == I['spec']['wrist_action'] and C['tracker']['timefree'] == Bc['tracker']['timefree'] and C['ihg'].get('ref_pad_s') == I.get('ref_pad_s')
    return Bc


def nominal_worlds(env, frac):
    """(12-23) the first round(frac * N) worlds of a RANDOMISED env run the NOMINAL physics of the evaluation instead (the env built without dr): after every
    randomisation draw their model fields go back to the scene's values, encoder offsets to zero, the arm lag model to a pass-through (the nominal env has
    none: an ideal arm, which no randomised world has) and they get no pushes. Reason: the goal-only student matched the teacher in randomised worlds but lost
    whole clips in the nominal ones, physics it never trained in. env.x_nom (N,) bool = these worlds."""
    N = env.num_envs; dev = env.device; K = int(round(float(frac)*N)); nm = torch.zeros(N, dtype=torch.bool, device=dev); nm[:K] = True; env.x_nom = nm
    assert env.dr_on and getattr(env, 'x_moff', None) is None and 'action_delay_steps' not in env.dr and getattr(env, 'base_off', None) is None and getattr(env, 'base_offz', None) is None, 'nominal_worlds: unsupported dr keys'
    orig = env._sample_dr
    def fix(w):
        if not len(w): return
        for k, v in env.mf.items(): v[w] = env.m0[k]
        env.joff[w] = 0.; env.skew[w] = 0; env.adelay[w] = 0; env.dr_vec[w] = 0.; env.x_pdiam[w] = 1.
        if getattr(env, 'x_tors_rng', None) is not None: env.x_tors[w] = float(env.m0_tors.mean())
        L = getattr(env, 'x_lag', None)
        if L is not None: L['d'][w] = 0; L['tau'][w] = 1e-6; L['alpha'][w] = 0.   # y = the command of this tick
    def sample(ids, frames): orig(ids, frames); fix(ids[nm[ids]])
    env._sample_dr = sample; fix(nm.nonzero().squeeze(-1))
    P = getattr(env, 'x_pert', None)
    if P is not None: P['scale'] = torch.where(nm, 0., float(P['scale']))[:, None]   # per world (perturb_step multiplies the (N, bodies) envelope by it)
    return nm


def make_env(C, N, device='cuda:0', seed=0, dr=True, voc=0., ihg=None, fixed=None, hook=None, nom_frac=0.):
    """the teacher's env + InHandGoal exactly as skills/eval_ihg.py / tracker/train_tracker.py build it (C = the teacher's config dict; dr False
    = nominal physics without pushes; ihg = overrides of C['ihg'], e.g. another clip family; fixed = (N,) goal per world for an evaluation;
    hook() is called every control step after the in-hand bookkeeping, before any reset).
    Paths in C must be absolute or relative to the repo's tracker/configs (as in the teacher's config)."""
    rel = lambda x: (Path(x) if Path(x).is_absolute() else (ROOT/'tracker/configs'/x)).resolve()
    X = json.loads(json.dumps(C['extras']))
    if not dr: X.pop('perturb', None)
    TR = C.get('tracker', {}); IC = {**C['ihg'], **(ihg or {})}
    kw = dict(dr=C['dr'] if dr else None, extras=X, reward_scale=C['reward_scale'], voc_scale=voc, voc_kp=TR.get('voc_kp', 400.), voc_kd=TR.get('voc_kd', 40.), voc_free_frac=0., timefree=TR.get('timefree'))
    if C.get('group_scale'): kw['group_scale'] = C['group_scale']
    assert C.get('deployable'), 'the teacher config must be deployable (ihg.spec.obs)'; kw['obs_mode'] = 'deployable'
    for k_ in ('plunger_weight', 'thumb_press_scale'):
        if C.get(k_) is not None: kw[k_] = C[k_]
    env = E.BimanualGpuEnv(rel(C['task']), N, device=device, seed=seed, nconmax=C.get('nconmax', 200), njmax=C.get('njmax', 1600), naconmax_per_world=C.get('naconmax_per_world', 400), starts=C['starts'], **kw)
    if dr and float(nom_frac or 0.) > 0.: nominal_worlds(env, float(nom_frac))   # before the in-hand layer's first reset
    B = IH.InHandGoal(env, IC)
    if fixed is not None:
        B.fixed = torch.as_tensor(fixed, device=env.device); B._tf_apply(torch.arange(N, device=env.device)); env._launch(env.g_kin); env.obs = env._observe()
        if B.spec is not None and B.spec.obs: B.spec.observe()
    orig = env._reward_and_termination; RS = float(C['reward_scale'])
    def rt(r_):   # the in-hand bookkeeping of every control step (reference gate, errors, reached, contacts); + its reward as in the trainer (for an RL stage)
        out = orig(r_); add, _, bx = B.step_reward(out[3]); out[3]['ihg_terms'] = bx
        if hook is not None: hook()
        return (out[0]+add*RS, *out[1:])
    env._reward_and_termination = rt
    return env, B


class Teacher:
    """the teacher's deterministic policy on its own observation: (N, 26) actions in [-1, 1] (wrist offset 6, finger residual 20)"""
    def __init__(self, env, ckpt):
        import gpu_train as GT
        ga = SimpleNamespace(steps_per_env=24, lr=3e-4, init_std=.1, entropy_coef=0., no_value_clip=True, deployable=True)
        self.env = env; self.venv, runner = GT.make_runner(env, ga, None); runner.load(str(ckpt), map_location=env.device); self.pol = runner.get_inference_policy(device=env.device)
        assert self.venv.slots is not None and len(self.venv.slots) == 26, 'expected a 26-output teacher (ihg.spec.act_used_only)'

    def __call__(self): return torch.nan_to_num(self.pol(self.env.get_observations()), 0.).clamp(-1, 1)


def teacher_obs_pose_noise(env, B, mm, deg, gen, check=False):
    """(diagnostic, 12-23) the teacher's actor observation with the pipette pose taken from ONE noisy measurement per control step (mm, deg = the
    student's observation noise). The teacher's own observation computes the reference blocks' 'pipette error vs now' from the TRUE pose (only its
    object block carries the noise), so its actor sees the pipette-vs-reference error noise-free; here those entries and the object block are
    rebuilt from the same noisy pose. Returns the (N, n_actor) tensor. check: with zero noise the rebuilt entries must equal the env's own."""
    sp = B.spec; dev = env.device; N = env.num_envs; W, O, Lp, LR = B._state(); T_ = B.ref-1; kb = B.kc(); n = len(sp.off); o = env.obs_actor.clone()
    assert o.shape[1] == 74*n+108 and sp.roll_obs, ('unexpected teacher observation layout', tuple(o.shape), n)
    Lpn = Lp+float(mm)*1e-3*torch.randn(Lp.shape, device=dev, generator=gen); Rn = LR@_rodrigues(math.radians(float(deg))*torch.randn(N, 3, device=dev, generator=gen)) if float(deg) else LR
    Lc = torch.eye(4, device=dev).repeat(N, 1, 1); Lc[:, :3, :3] = Rn; Lc[:, :3, 3] = Lpn
    for i, off in enumerate(sp.off):
        k = (kb+off).clamp(max=T_); dL = torch.linalg.solve(Lc, sp._at(B.r_L, k)); new = torch.cat([dL[:, :3, 3], E._rotvec(dL[:, :3, :3])], 1); s_ = 73*i+67
        if check: assert torch.allclose(o[:, s_:s_+6], new, atol=1e-4), 'layout check failed (reference block %d)' % i
        o[:, s_:s_+6] = new
    b = 73*n+1+20+20+3+3+26+26; o[:, b:b+3] = Lpn; o[:, b+3:b+9] = _six(Rn)
    return torch.nan_to_num(o, 0., 0., 0.).clamp(-1e3, 1e3)


class StudentNet(nn.Module):
    """running-normalised MLP (ELU); the normaliser freezes after freeze_after samples so a deployed copy is a fixed function"""
    def __init__(self, nin, nout, hidden, freeze_after=3e7):
        super().__init__(); dims = [nin]+list(hidden); L = []
        for a, b in zip(dims[:-1], dims[1:]): L += [nn.Linear(a, b), nn.ELU()]
        L.append(nn.Linear(dims[-1], nout)); self.mlp = nn.Sequential(*L)
        self.register_buffer('mu', torch.zeros(nin)); self.register_buffer('var', torch.ones(nin)); self.register_buffer('count', torch.zeros(()))
        self.freeze_after = freeze_after

    @torch.no_grad()
    def update_norm(self, x):
        if float(self.count) >= self.freeze_after: return
        n = x.shape[0]; m = x.mean(0); v = x.var(0, unbiased=False); c = self.count; tot = c+n
        d = m-self.mu; self.mu += d*n/tot; self.var = (self.var*c+v*n+d**2*c*n/tot)/tot; self.count = tot

    def forward(self, x): return self.mlp(((x-self.mu)/torch.sqrt(self.var+1e-6)).clamp(-10, 10))


def command_norm(B, sd_min_f=.05, sd_min_a=.01):
    """fixed normalisation of the total command from a reference family: fingers = mean / sd of the reference finger commands, arm = sd of
    the reference arm command's change from its first frame (mean 0). Stored in the checkpoint; any family then uses the stored values."""
    rc = B.r_cmd if B.ref_multi else B.r_cmd[None]; G, T, _ = rc.shape; dev = rc.device
    Tg = B.ref_Tg if getattr(B, 'ref_Tg', None) is not None else torch.full((G,), T, device=dev)
    ok = torch.arange(T, device=dev)[None] < Tg[:, None]; ral = B.ref_act.tolist(); sp = B.spec
    rf = torch.as_tensor([ral.index(int(i)) for i in sp.fing.tolist()], device=dev)
    f = rc[..., rf][ok]; a = (rc[..., sp.ra]-rc[:, :1][..., sp.ra])[ok]
    return dict(mu_f=f.mean(0).cpu(), sd_f=f.std(0).clamp(min=sd_min_f).cpu(), sd_a=a.std(0).clamp(min=sd_min_a).cpu())


class StudentIO:
    def __init__(self, env, B, norm=None, noise=None, seed=0, phase=None, est=None, filt=None):
        self.env, self.B = env, B; sp = B.spec; dev = env.device; self.dev = dev; N = env.num_envs
        self.filt = tuple(float(a_) for a_ in (filt or ())); assert all(0. < a_ <= 1. for a_ in self.filt), filt   # (12-23) low-pass filters on the NOISY pipette pose (see observe)
        F_ = max(len(self.filt), 1); self.fp = torch.zeros(N, F_, 3, device=dev); self.fR = torch.eye(3, device=dev).repeat(N, F_, 1, 1); self.fr = torch.zeros(N, F_, device=dev)
        assert phase in (None, 'oracle', 'est'), phase; self.phase = phase; self.phi = torch.zeros(N, device=dev); self.w = torch.zeros(N, device=dev)   # phi: the index the command network is fed; w: the estimator's wait
        self.est = {**EST_DEF, **(est or {})}; assert self.est['mode'] in ('corr', 'rate') and 0. <= float(self.est['kappa']) <= 1., self.est
        assert not phase or getattr(B, 'gate', None) is not None, 'phase: the teacher must run a gated reference (the hidden index)'
        assert sp is not None and sp.wa_on and B.ref and not B.ref_ff and B.ref_multi, 'needs the ihg.spec teacher setting on a reference family'
        assert bool(sp.cfg.get('fin_abs')) and not sp.cfg.get('fin_funnel') and not sp.cfg.get('fin_pre') and not sp.cfg.get('fin_open'), 'label: absolute finger residual without funnel / pre / open only'
        assert sp.wa.get('abs'), 'label: absolute wrist offset only'
        self.arm, self.fing, self.ra = sp.arm, sp.fing, sp.ra; ral = B.ref_act.tolist()
        self.rf = torch.as_tensor([ral.index(int(i)) for i in self.fing.tolist()], device=dev)
        self.aqa = env.aq[self.arm]; self.sc_f = env.scale[self.fing]
        assert torch.equal(env.aq[self.fing], B.fq), 'finger actuator order != the goal file\'s finger order'
        nm = norm if norm is not None else command_norm(B); self.norm = {k: torch.as_tensor(v, dtype=torch.float32) for k, v in nm.items()}
        self.mu_f, self.sd_f, self.sd_a = (self.norm[k].to(dev) for k in ('mu_f', 'sd_f', 'sd_a'))
        self.nz = {**sp.cfg['obs_noise'], **NOISE_DEF, **(noise or {})}
        self.H = max(HIST_Q+HIST_O)+1; self.hq = torch.zeros(N, self.H, 20, device=dev); self.ho = torch.zeros(N, self.H, 4, device=dev); self.p = 0
        self.qa0 = torch.zeros(N, 7, device=dev); self.prev = torch.zeros(N, 27, device=dev); self.zero = torch.zeros(N, env.nu, device=dev)
        self.gen = torch.Generator(device=dev); self.gen.manual_seed(int(seed)+4242)
        self.bias = None; self.seed_b = int(seed)+9393   # (12-24) _pose_bias
        self.obs = None; self.observe(); self.nb = int(self.base.shape[1]); self.nin = self.nb+(2+2*len(PH_P) if phase else 0); self.nout = 27

    # ---------------------------------------------------------------- command <-> normalised output
    def base_arm(self): B = self.B; return B.scmd[B.gj[B.g]][:, self.arm]   # each world's start arm command

    def to_norm(self, cmd): return torch.cat([(cmd[:, :7]-self.base_arm())/self.sd_a, (cmd[:, 7:27]-self.mu_f)/self.sd_f], 1)

    def to_cmd(self, y): return torch.cat([self.base_arm()+y[:, :7]*self.sd_a, self.mu_f+y[:, 7:27]*self.sd_f], 1)   # the first 27 outputs

    # ---------------------------------------------------------------- phase (the gated reference index) as an input
    def phase_feat(self, phi):
        ph = phi[:, None]; c = self.env.episode_length_buf.float()[:, None]
        return torch.cat([ph/100., (c-ph)/50.]+[f(2.*math.pi*ph/P_) for P_ in PH_P for f in (torch.sin, torch.cos)], 1)

    def est_label(self):
        """phase='est', the estimator's target at this observation: (corr) the true wait now (clock - the teacher's index) - its own estimate of the
        last step; (rate) the true wait added in the last control step"""
        mx = float(self.est['max']); corr = (self.env.episode_length_buf.float()-self.B.phf)-self.w
        if self.est['mode'] == 'rate':
            k = float(self.est.get('kappa', 0.)); r = (1.-self.B.g_rate).clamp(0., mx)   # the wait of the last control step alone
            return r if k == 0. else ((1.-k)*r+k*corr).clamp(-mx, mx)   # ... + kappa * (the estimate's error before that step)
        return corr.clamp(-mx, mx)

    def est_aux(self):
        """phase='est', a dense second target for the estimator (training only): how far the pipette is behind the progress the teacher's
        reference asks next, on the clip's main motion (roll or slide), in units of the gate's band (the reference starts to wait at
        lo / (hi - lo), stops at hi / (hi - lo)). Teaches the estimator the schedule the waits come from at every step, not only at the waits."""
        B = self.B; g = B.g
        x = torch.where(B.g_rot[g], torch.rad2deg(self.roll_true), -(self.LR[:, :, 2]*self.Lp).sum(-1)*1e3-B.g_s0[g]); P1 = B.gP[g, (B.ph+1).clamp(max=B.ref-1)]
        return ((P1-B.g_sgn[g]*x)/(B.g_hi[g]-B.g_lo[g])).clamp(-2., 3.)

    def est_update(self, d, truth=None):
        """phase='est', once per control step after observe(): d (N,) = the estimator's output on self.est_obs. Moves the wait estimate on and
        builds the command network's input self.obs with the phase features of (clock - wait). truth (N,) bool: these worlds' command input
        carries the teacher's TRUE index instead (training warm-up, diagnostics); the estimator's own state is never overwritten."""
        c = self.env.episode_length_buf.float(); mx = float(self.est['max']); d = torch.nan_to_num(d, 0.).clamp(0. if (self.est['mode'] == 'rate' and float(self.est.get('kappa', 0.)) == 0.) else -mx, mx); d = torch.where(d.abs() < float(self.est['dz']), torch.zeros_like(d), d)
        self.w = torch.minimum((self.w+d).clamp(min=0.), c); self.phi = c-self.w
        if truth is not None: self.phi = torch.where(truth, self.B.phf, self.phi)
        self.obs = torch.cat([self.base, self.phase_feat(self.phi)], 1); return self.obs

    def _ref(self):
        B = self.B; k = (B.kc()+1).clamp(max=B.ref-1); return B.r_cmd[B.g, k]   # the reference command of the frame this step ends at (as _step_ref)

    def _jw(self):
        sp = self.B.spec; J = sp.jac(); rw = float(sp.wa['rot_w']); return torch.cat([J[:, :3], rw*J[:, 3:]], 1), rw

    # ---------------------------------------------------------------- the teacher's total command (label)
    def label(self, A):
        """teacher action (N, 26) -> the command it would send now (N, 27): arm 7 (rad), fingers 20 (rad); no side effects (= Spec.step_actions)"""
        B, e, sp = self.B, self.env, self.B.spec; wa = sp.wa; base = self._ref(); dtc = e.substeps*e.dt
        def slew(cur, tgt, lim):
            if lim <= 0.: return tgt
            d_ = tgt-cur; n_ = d_.norm(dim=1, keepdim=True).clamp_min(1e-9); return cur+d_*(n_.clamp(max=lim)/n_)
        dp = slew(sp.dp, A[:, :3]*float(wa['scale_m']), float(wa.get('vmax_m') or 0.)*dtc); dr = slew(sp.dr, A[:, 3:6]*float(wa['scale_rad']), float(wa.get('vmax_rad') or 0.)*dtc)
        Jw, rw = self._jw(); er = torch.cat([dp, rw*dr], 1)
        dq = (Jw.transpose(1, 2)@torch.linalg.solve(Jw@Jw.transpose(1, 2)+float(wa['damp'])*torch.eye(6, device=self.dev), er[..., None]))[..., 0]
        return torch.cat([base[:, self.ra]+dq, base[:, self.rf]+A[:, 6:]*self.sc_f], 1)

    # ---------------------------------------------------------------- execute a total command
    def step(self, cmd, A_t=None, use_t=None):
        """cmd (N, 27) rad is sent for every world (arm 7, fingers 20). A_t / use_t: the teacher's action and the worlds that execute the
        teacher's own command (their bookkeeping is the teacher's exactly). Returns the env's (obs, reward, done, extras)."""
        B, e, sp = self.B, self.env, self.B.spec; wa = sp.wa; base = self._ref(); sm, sr = float(wa['scale_m']), float(wa['scale_rad'])
        cmd = torch.nan_to_num(cmd, 0., 0., 0.); arm, fing = cmd[:, :7], cmd[:, 7:]
        e.tf_base[:, B.ref_act] = base; e.tf_base[:, self.arm] = arm
        res = fing-base[:, self.rf]; rc = torch.maximum(torch.minimum(res, self.sc_f), -self.sc_f); e.tf_racc[:, self.fing] = rc; e.tf_base[:, self.fing] = fing-rc
        Jw, rw = self._jw(); er = (Jw@(arm-base[:, self.ra])[..., None])[..., 0]   # the command in effect in the teacher's units (wrist offset, finger residual)
        dp = er[:, :3].clamp(-sm, sm); dr = (er[:, 3:]/rw).clamp(-sr, sr); Aq = torch.cat([dp/sm, dr/sr, rc/self.sc_f], 1)
        if A_t is not None and use_t is not None:
            u = use_t[:, None]; Aq = torch.where(u, A_t, Aq); dp = torch.where(u, A_t[:, :3]*sm, dp); dr = torch.where(u, A_t[:, 3:6]*sr, dr)
        sp.rate = ((Aq-sp.a_prev)**2).sum(1); sp.a_prev = Aq.clone(); sp.a_cur = Aq; sp.dp = dp; sp.dr = dr
        self.prev = self.to_norm(cmd)
        return B._o_step(self.zero)

    # ---------------------------------------------------------------- the student's observation (once per control step, after the env step)
    def _pose_bias(self, fresh):
        """(12-24, evaluation diagnostic; OFF unless the noise dict has obj_bias_mm / obj_bias_deg) an error of the pipette pose measurement that is CORRELATED in time,
        on top of the white per-step noise obj_mm / obj_deg: a constant offset per episode (obj_bias_tau 0) or an Ornstein-Uhlenbeck process with correlation time
        obj_bias_tau seconds. Stationary sd per axis: obj_bias_mm (position in the wrist frame), obj_bias_deg (rotation vector in the pipette frame; its z component is
        also the offset of the roll measurement, the roll being the twist about the pipette's z). Own random generator, so the white noise stream is the same with and
        without it; returns (None, None) when off -> observe() is then unchanged."""
        smm, sdeg, tau = (float(self.nz.get(k_, 0.)) for k_ in ('obj_bias_mm', 'obj_bias_deg', 'obj_bias_tau'))
        if not (smm or sdeg): return None, None
        N, dev = self.env.num_envs, self.dev
        if self.bias is None: self.bias = torch.zeros(N, 6, device=dev); self.gen_b = torch.Generator(device=dev); self.gen_b.manual_seed(self.seed_b)
        xi = torch.randn(N, 6, device=dev, generator=self.gen_b)*torch.tensor([smm*1e-3]*3+[math.radians(sdeg)]*3, device=dev)
        if tau > 0.: rho = math.exp(-self.env.substeps*self.env.dt/tau); self.bias = torch.where(fresh[:, None], xi, rho*self.bias+math.sqrt(1.-rho*rho)*xi)
        else: self.bias = torch.where(fresh[:, None], xi, self.bias)
        return self.bias[:, :3], self.bias[:, 3:]
    def observe(self):
        B, e, sp = self.B, self.env, self.B.spec; dev = self.dev; N = e.num_envs; nz = self.nz; g = B.g
        rn = lambda x, s: x+float(s)*torch.randn(x.shape, device=dev, generator=self.gen)
        W, O, Lp, LR = B._state(); fresh = e.episode_length_buf == 0; RwT = W[:, :3, :3].transpose(1, 2)
        q, qd = e.qpos[:, B.fq], e.qvel[:, sp.fv]; vl, va = sp.twist(); vlw, vaw = (RwT@vl[..., None])[..., 0], (RwT@va[..., None])[..., 0]
        qa = e.qpos[:, self.aqa]; self.qa0 = torch.where(fresh[:, None], qa, self.qa0)
        if bool(fresh.any()): self.prev = torch.where(fresh[:, None], self.to_norm(B.scmd[B.gj[g]][:, torch.cat([self.arm, self.fing])]), self.prev)
        bp, br = self._pose_bias(fresh); Lpm, LRm = (Lp+bp, LR@_rodrigues(br)) if bp is not None else (Lp, LR)   # (12-24) measured pose before the white noise; = the true pose unless the diagnostic is on
        qn = rn(q, nz['q']); Lpn = rn(Lpm, float(nz['obj_mm'])*1e-3)
        LRn = LRm@_rodrigues(math.radians(float(nz['obj_deg']))*torch.randn(N, 3, device=dev, generator=self.gen)) if float(nz['obj_deg']) else LRm
        roll = sp.roll_now(LR); rolln = rn(roll if bp is None else roll+br[:, 2], math.radians(float(nz['obj_deg']))); self.Lp, self.LR, self.roll_true = Lp, LR, roll
        on = torch.cat([Lpn, rolln[:, None]], 1); self.p = (self.p+1) % self.H; self.hq[:, self.p] = qn; self.ho[:, self.p] = on
        if bool(fresh.any()): self.hq[fresh] = qn[fresh][:, None]; self.ho[fresh] = on[fresh][:, None]
        hist = [qn-self.hq[:, (self.p-k) % self.H] for k in HIST_Q]
        for k in HIST_O:
            old = self.ho[:, (self.p-k) % self.H]; hist += [(LRn.transpose(1, 2)@(Lpn-old[:, :3])[..., None])[..., 0], (rolln-old[:, 3])[:, None]]   # slide in the pipette frame, roll
        gL, gq = B.gL[g], B.gq[g]; rend = sp.rroll[g, -1]; Wde = sp.rW[g, -1]
        fl = []   # (12-23) filt: each filter keeps a running mean of the noisy pose measurements that turns into an exponential average (weight a per step) after 1 / a steps;
        #   the student gets the filtered pose and its error to the goal next to the raw ones (the teacher's own error entries carry no noise at all)
        if self.filt:
            c1 = 1./(e.episode_length_buf.float()+1.); s_goal_ = -(gL[:, :3, 2]*gL[:, :3, 3]).sum(-1)
            for j, a_ in enumerate(self.filt):
                w_ = c1.clamp(min=a_); p_, R_, r_ = self.fp[:, j], self.fR[:, j], self.fr[:, j]   # w_ = 1 at an episode's first step: the filter restarts from that measurement
                R_ = torch.where(fresh[:, None, None], LRn, R_); p_ = p_+w_[:, None]*(Lpn-p_); R_ = R_@_rodrigues(w_[:, None]*E._rotvec(R_.transpose(1, 2)@LRn)); r_ = r_+w_*(rolln-r_)
                self.fp[:, j], self.fR[:, j], self.fr[:, j] = p_, R_, r_
                Lf = torch.eye(4, device=dev).repeat(N, 1, 1); Lf[:, :3, :3] = R_; Lf[:, :3, 3] = p_; dLf = torch.linalg.solve(Lf, gL); dLfr = E._rotvec(dLf[:, :3, :3])
                fl += [p_, _six(R_), dLf[:, :3, 3], dLfr, IH._enc(dLf[:, :3, 3], .003, .3), IH._enc(dLfr, .05, math.pi), ((rend-r_)/math.pi)[:, None], (s_goal_+(R_[:, :, 2]*p_).sum(-1))[:, None]]
        Lc = torch.eye(4, device=dev).repeat(N, 1, 1); Lc[:, :3, :3] = LRn; Lc[:, :3, 3] = Lpn; dL = torch.linalg.solve(Lc, gL); dLr = E._rotvec(dL[:, :3, :3])
        Wl = torch.linalg.solve(W, B.W0@Wde)
        s_now = -(LRn[:, :, 2]*Lpn).sum(-1); s_goal = -(gL[:, :3, 2]*gL[:, :3, 3]).sum(-1)
        parts = [qn, rn(qd, nz['qd']), rn(vlw, nz['wv']), rn(vaw, nz['ww']), rn(qa-self.qa0, nz['qa']), self.prev, *hist,
                 Lpn, _six(LRn),
                 gL[:, :3, 3], _six(gL[:, :3, :3]), gq, (rend/math.pi)[:, None], Wde[:, :3, 3], _six(Wde[:, :3, :3]),
                 dL[:, :3, 3], dLr, IH._enc(dL[:, :3, 3], .003, .3), IH._enc(dLr, .05, math.pi), ((rend-rolln)/math.pi)[:, None], (s_goal-s_now)[:, None], gq-qn,
                 Wl[:, :3, 3], _six(Wl[:, :3, :3]), IH._enc(Wl[:, :3, 3], .005, .3),
                 (e.episode_length_buf.float()*.02/10.)[:, None], *fl]
        self.base = torch.nan_to_num(torch.cat(parts, 1), 0., 0., 0.).clamp(-1e3, 1e3)
        if self.phase is None: self.obs = self.base
        elif self.phase == 'oracle': self.phi = B.phf.clone(); self.obs = torch.cat([self.base, self.phase_feat(self.phi)], 1)
        else:   # 'est': the estimator's input = the base + the phase features of its last estimate moved on by the clock; self.obs follows in est_update()
            self.w = torch.where(fresh, torch.zeros_like(self.w), self.w); self.est_obs = torch.cat([self.base, self.phase_feat(e.episode_length_buf.float()-self.w)], 1)
            self.obs_true = torch.cat([self.base, self.phase_feat(B.phf)], 1); self.obs = None
        return self.obs


class Result:
    """per-world end-of-episode results in the teacher's terms, captured before the reset (wraps env._accumulate, like InHandGoal._acc)"""
    def __init__(self, env, B):
        self.env, self.B = env, B; N = env.num_envs; dev = env.device; self._o = env._accumulate; env._accumulate = self._acc
        self.done = torch.zeros(N, dtype=torch.bool, device=dev); self.held = torch.zeros_like(self.done); self.ok = torch.zeros_like(self.done); self.pose = torch.zeros_like(self.done)
        self.last = torch.zeros(N, 6, device=dev); self.g = torch.zeros(N, dtype=torch.long, device=dev); self.len = torch.zeros(N, dtype=torch.long, device=dev)
        self.reached = torch.zeros_like(self.done); self.wmax = torch.zeros(N, device=dev)

    def _acc(self, done, success, reasons):
        self._o(done, success, reasons); B = self.B; self.done = done.clone()
        if not bool(done.any()): return
        S = B.cfg['success']; pt, rt = B._tol(S); L = B.last
        pose = success & (L[:, 0] < pt*1e3) & (L[:, 1] < torch.rad2deg(rt)); ok = pose & (L[:, 2] < S['wrist_mm']) & (L[:, 3] < S['wrist_deg'])
        if B.tips is not None and B.tips['success']:
            tall = (L[:, 5] >= 5) & ((L[:, 4] >= 6) if B.tips.get('palm') else torch.ones_like(done)); ok = ok & tall
        d = done; self.held = torch.where(d, success, self.held); self.ok = torch.where(d, ok, self.ok); self.pose = torch.where(d, pose, self.pose)
        self.last = torch.where(d[:, None], L, self.last); self.g = torch.where(d, B.g, self.g); self.len = torch.where(d, self.env.episode_length_buf, self.len)
        self.reached = torch.where(d, B.reached, self.reached); self.wmax = torch.where(d, B.wmax, self.wmax)
