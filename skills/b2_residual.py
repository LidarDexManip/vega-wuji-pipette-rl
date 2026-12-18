"""(12-04, plan phase B approach B2; user: "could you do B2 approach for phase B", then on roll: "sure, do these suggestions") Residual RL on
per-start stitched references (skills/build_b2_refs.py -> skills/data/b2_refs_roll.npz): any in-hand grip -> the v15m hold. Hooks for
tracker/train_tracker.py (config "b2"), on top of tracker_env's time-free mode (clock frozen; motor command = tf_base + residual):

  starts     each episode draws one reference (curriculum below) and starts from its state (qpos, qvel; demo starts are the settled
             skill_starts_roll grips at set rolls about the pipette axis, tail starts are JsctRhf rollout states)
  base       every step the active side's base command (right arm streamed target + right fingers) = the reference command of the frame the
             step ends at; the residual (absolute, EMA-smoothed, env.scale) on top. ff_base: the arm streamer interpolates and feeds forward
             the slope of the FULL command (base + residual), as the real runtime does (v = slope of the streamed target)
  horizon    per world: the reference's length (demo pieces + JsctRhf tail + 1.5 s hold)
  rewards    (x reward_scale) w_obj pipette world pose vs the reference pipette pose, w_rel pipette-in-wrist vs the reference relation (both:
             0.5 position + 0.5 rotation kernel; the rotation includes the roll about the pipette axis), w_roll roll about the axis vs the
             planned roll (the turn the rotate pieces make), each x track_after_goal from the reference's goal_from on; the env's own goal
             reward (v15m) only from goal_from on (gated here per world: goal.from_s must be null); AMP as configured
  VOC        the right object's virtual controller pulls toward the reference pipette pose (incl. roll) of the frame the step ends at
  obs        (env.x_skill_z slot, appended by vega_extras.obs_extra) reference command - current joints; command preview; reference relation
             and pipette pose vs the current ones (now + preview); roll error (sin, cos) and the planned roll change; phase to goal_from / end
  curriculum levels of start classes ('tail' = rollout mid-states; numbers = roll offset vs JsctRhf's takeover roll): level L samples the
             classes of levels 0..L (tail_frac of the episodes tail starts, the rest uniform over the other classes); promote when every class
             of the newest level ends >= promote of its episodes held (time-out without a drop) over window_its iterations, after min_its.
Logged: b2_level, per class success / end in-hand error vs v15m / end roll error, tracking errors.

(12-04, user: "Instead of tracking, could you use what's introduced in 3.3 and 3.4 of DexGo paper [arXiv 2611.36195] ... goal distance and kernel
function that replaces the tracking terms in the reward, v15m and AMP terms still stays"; goal picked: v15m for the whole episode) reward 'dexgo':
  goal distance (DexGO eq. 1)  E = || ( psi(e^H_p), psi(e^H_r), e^C_p, e^C_r, P ) ||, H = wrist pose in the world vs the v15m wrist pose,
             C = pipette in the wrist frame vs v15m (the rotation includes the roll about the axis), errors normalised by s_p / s_r; psi (eq. 2)
             keeps an error up to kappa and grows as kappa (1 + log(e / kappa)) beyond; P = mean_j ([|q_j - q*_j| - dq]_+ / s_q)^2 over the 20 fingers
  kernel     (eq. 3) r = exp(-E^2 / (2 sigma^2)), w_kernel, every step, sigma PER START CLASS (task-wise): sigma0, x anneal once the class's
             success rate over `window` episodes exceeds eta, success = E < sigma for hold_steps consecutive steps in the episode (DexGO: 10 -> x0.8,
             eta 0.4); floor sigma_min
  r_reg / r_drop (3.4) the policy actions' second difference -w_dda ||a_t - 2 a_{t-1} + a_{t-2}||^2 (active side); the drop penalty is the env's
             extras.w.term_fail
  obs        (3.5 encoding) the goal errors to v15m (wrist pose, pipette in the wrist, pipette world pose, fingers) in the current wrist frame,
             f(x) = x/|x| log(1 + min(|x|, dmax)/d0) / log(1 + dmax/d0)
The reference stays the base command, the start state and the VOC target; it is not rewarded any more (w_obj / w_rel / w_roll unused).
(12-05) dexgo.eta_up: two-way sigma (a class whose success rate over `window` episodes is < eta_up gets sigma / anneal, up to sigma0): sigma annealed
while the VOC held the pipette was too tight once the VOC was off (end E 11-20 vs sigma 2.6-3.3, kernel ~0). dexgo.sigma_reset: a fork sets every
class's sigma to this value once (b2_latest.json remembers it)."""
import math, sys
from pathlib import Path
import numpy as np, torch

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path.insert(0, str(ROOT/'tracker'))
import tracker_env as TE

DEF = dict(refs='skills/data/b2_refs_roll.npz', target='tracker/grips/p01_left4v_final_v15m.npz', w_obj=20., w_rel=20., w_roll=20., track_after_goal=.5,
           obj_sigma=[.04, 25.], rel_sigma=[.015, 15.], roll_sigma=20., ff_base=True, preview=[5, 15, 40], obs_cmd_scale=.5,
           levels=[['tail', 0, 60], [120], [180, -120], [-60]], tail_frac=.3, promote=.7, window_its=10, min_its=50, start_level=0, max_len_s=None,
           reward='track', w_kernel=60., w_dda=.2,
           dexgo=dict(s_p=.01, s_r_deg=10., kappa_p=5., kappa_r=1.5, dq_deg=5., sq_deg=10., sigma0=10., sigma_min=.5, anneal=.8, eta=.4, hold_steps=5, window=400, obs=True, eta_up=None, sigma_reset=None))


def _qmat(q):   # (n, 4) wxyz -> (n, 3, 3)
    w, x, y, z = q.unbind(-1)
    return torch.stack([1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w), 2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w), 2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)], -1).reshape(*q.shape[:-1], 3, 3)


def _ang(A, B):   # rotation angle between (n, 3, 3) rotations
    return torch.arccos((((A*B).sum((-1, -2))-1)/2).clamp(-1, 1))


def _wrap(x): return torch.remainder(x+math.pi, 2*math.pi)-math.pi


class B2Ref:
    def __init__(self, env, cfg, ws=1):
        self.env = env; C = {**DEF, **cfg}; C['dexgo'] = {**DEF['dexgo'], **(cfg.get('dexgo') or {})}; self.cfg = C; dev = env.device; self.dev = dev; self.ws = ws; N = env.num_envs
        P = lambda x: (Path(x) if Path(x).is_absolute() else ROOT/x)
        R = np.load(P(C['refs'])); m = env.mjm
        names = [m.actuator(int(i)).name for i in R['act_idx']]; self.act = torch.as_tensor([env.action_names.index(n) for n in names], device=dev)
        assert all(n.startswith(('R_arm', 'r_')) for n in names), names
        T = lambda k, dt=torch.float32: torch.as_tensor(np.asarray(R[k]), dtype=dt, device=dev)
        self.cmd, self.roll = T('cmd'), torch.deg2rad(T('roll')+float(R['phiv'])); op, wp = T('opose'), T('wpose')   # stored vs v15m -> absolute azimuth
        self.Op, self.OR, Wp, WR = op[:, :3], _qmat(op[:, 3:]), wp[:, :3], _qmat(wp[:, 3:])
        self.Lp = (WR.transpose(-1, -2)@(self.Op-Wp)[..., None])[..., 0]; self.LR = WR.transpose(-1, -2)@self.OR   # reference pipette in the wrist frame
        self.off, self.len, self.gf = T('off', torch.long), T('len', torch.long), T('goal_from', torch.long)
        self.q0, self.v0, self.c0 = T('qpos'), T('qvel'), T('start_cmd')
        ro = np.asarray(R['roll_off'], float); kind = np.asarray(R['kind']).astype(str)
        keys = ['tail']+sorted({float(x) for x in ro[np.isfinite(ro)]}); self.keys = keys
        cl = np.array([0 if k == 'tail' else keys.index(float(r)) for k, r in zip(kind, ro)]); ok = np.ones(len(cl), bool)
        if C['max_len_s']: ok &= np.asarray(R['len'])*.02 <= float(C['max_len_s'])
        self.cls = torch.as_tensor(cl, device=dev); self.members = [torch.as_tensor(np.flatnonzero((cl == i) & ok), device=dev) for i in range(len(keys))]
        lv = []
        for L in C['levels']: lv.append([keys.index('tail' if x == 'tail' else float(x)) for x in L])
        self.levels = lv; self.level = int(C['start_level']); self.its_at_level = 0; self.win = []
        g = np.load(P(C['target'])); rel = torch.as_tensor(np.asarray(g['rel']), dtype=torch.float32, device=dev)
        self.vp, self.vR = rel[:3, 3], rel[:3, :3]; Gv = torch.linalg.inv(rel); self.vphi = float(torch.atan2(Gv[1, 3], Gv[0, 3]))
        self.dx = C['reward'] == 'dexgo'; Dg = C['dexgo']
        if self.dx:   # (12-04) DexGO goal = v15m: wrist world pose W, pipette in the wrist rel, fingers q
            Wv = torch.as_tensor(np.asarray(g['W']), dtype=torch.float32, device=dev); self.gWp, self.gWR = Wv[:3, 3], Wv[:3, :3]
            self.gOp = (Wv@rel)[:3, 3]; self.gOR = (Wv@rel)[:3, :3]
            qn = {str(n_): float(v_) for n_, v_ in zip(g['names'], g['q'])}; fi = [i for i, n_ in enumerate(env.action_names) if n_ in qn]; assert len(fi) == 20, len(fi)
            self.gqa = env.aq[torch.as_tensor(fi, device=dev)]; self.gq = torch.as_tensor([qn[env.action_names[i]] for i in fi], dtype=torch.float32, device=dev)
            self.sig = torch.full((len(keys),), float(Dg['sigma0']), device=dev); self.an = torch.zeros(len(keys), 2, device=dev); self.an_it = torch.zeros(len(keys), 2, device=dev)
            self.run = torch.zeros(N, dtype=torch.long, device=dev); self.ach = torch.zeros(N, dtype=torch.bool, device=dev)
            self.a1 = torch.zeros(N, len(self.act), device=dev); self.a2 = torch.zeros(N, len(self.act), device=dev); self.Eend = torch.zeros(len(keys), 2, device=dev)
            self.Elast = torch.zeros(N, device=dev)
        # ---- env state + hooks
        self.ref = torch.zeros(N, dtype=torch.long, device=dev); self.gen = torch.Generator(device=dev); self.gen.manual_seed(int(env.cfg.get('seed', 0)) if isinstance(env.cfg, dict) else 0)
        env.tf_T = torch.full((N,), 10, dtype=torch.long, device=dev); env.max_episode_length = int(self.len.max())+2
        env.tf_ff_base = bool(C['ff_base']); self.pv = [int(x) for x in C['preview']]
        self.st = {}; self.cst = torch.zeros(len(keys), 6, device=dev)   # per class: episodes, held, end in-hand mm, end in-hand deg, end |roll| deg, end tilt deg
        self.last = torch.zeros(N, 4, device=dev)
        self._o_apply, self._o_step, self._o_obs, self._o_acc = env._tf_apply, env._tf_step, env._observe, env._accumulate
        env._tf_apply = self._tf_apply; env._tf_step = self._step; env._voc_apply = self._voc; env._observe = self._observe; env._accumulate = self._acc
        env.x_skill_z = torch.zeros(N, self._nfeat(), device=dev)
        self._tf_apply(torch.arange(N, device=dev)); env._launch(env.g_kin); env.obs = env._observe()
        self.summary = {'refs': str(P(C['refs'])), 'n_refs': int(len(self.len)), 'classes': {str(k): int(len(mm)) for k, mm in zip(keys, self.members)},
                        'levels': [[str(keys[i]) for i in L] for L in lv], 'obs_extra': int(env.x_skill_z.shape[1]), 'max_len_s': round(float(self.len.max())*.02, 2)}

    # ------------------------------------------------------------------ indices
    def _idx(self, t): return self.off[self.ref]+torch.minimum(t, self.len[self.ref]-1)

    def _nfeat(self): return 27+27*len(self.pv)+6*(1+len(self.pv))*2+2+len(self.pv)+3+(38 if (self.dx and self.cfg['dexgo']['obs']) else 0)

    @staticmethod
    def _enc(x, d0, dmax):   # DexGO eq. 5 on (n, 3) vectors
        n = x.norm(dim=-1, keepdim=True).clamp(min=1e-9); return x/n*torch.log1p(n.clamp(max=dmax)/d0)/math.log1p(dmax/d0)

    def _goal(self, W, O, Lp, LR):
        """DexGO eq. 1-2 goal distance to v15m and its parts"""
        D = self.cfg['dexgo']; sr = math.radians(float(D['s_r_deg']))
        psi = lambda e, k: torch.where(e <= k, e, k*(1+torch.log(e.clamp(min=1e-9)/k)))
        hp = psi((W[:, :3, 3]-self.gWp).norm(dim=-1)/float(D['s_p']), float(D['kappa_p'])); hr = psi(_ang(W[:, :3, :3], self.gWR)/sr, float(D['kappa_r']))
        cp = (Lp-self.vp).norm(dim=-1)/float(D['s_p']); cr = _ang(LR, self.vR)/sr
        dq = (self.env.qpos[:, self.gqa]-self.gq).abs(); P = (((dq-math.radians(float(D['dq_deg']))).clamp(min=0)/math.radians(float(D['sq_deg'])))**2).mean(1)
        return torch.sqrt(hp**2+hr**2+cp**2+cr**2+P**2), (hp, hr, cp, cr, P)

    # ------------------------------------------------------------------ env hooks
    def _sample(self, n):
        allowed = sorted({c for L in self.levels[:self.level+1] for c in L}); tail = 0 in allowed; other = [c for c in allowed if c != 0 and len(self.members[c])]
        u = torch.rand(n, device=self.dev, generator=self.gen); out = torch.empty(n, dtype=torch.long, device=self.dev)
        tf = float(self.cfg['tail_frac']) if (tail and other) else (1. if tail else 0.)
        mt = u < tf
        if bool(mt.any()): M = self.members[0]; out[mt] = M[torch.randint(len(M), (int(mt.sum()),), device=self.dev, generator=self.gen)]
        if bool((~mt).any()):
            k = int((~mt).sum()); ci = torch.randint(len(other), (k,), device=self.dev, generator=self.gen); res = torch.empty(k, dtype=torch.long, device=self.dev)
            for a, c in enumerate(other):
                s = ci == a
                if bool(s.any()): M = self.members[c]; res[s] = M[torch.randint(len(M), (int(s.sum()),), device=self.dev, generator=self.gen)]
            out[~mt] = res
        return out

    def _tf_apply(self, ids):
        e = self.env; e.tf_base[ids] = e.tf_cmd0; e.tf_racc[ids] = 0.
        if not len(ids): return
        j = self._sample(len(ids)) if getattr(self, 'fixed', None) is None else self.fixed[ids]   # fixed: (N,) reference per world (evaluation)
        self.ref[ids] = j; e.tf_T[ids] = self.len[j]-1
        b = e.tf_base[ids]; b[:, self.act] = self.c0[j][:, self.act]; e.tf_base[ids] = b
        e.qpos[ids] = self.q0[j]; e.qvel[ids] = self.v0[j]; e.ctrl[ids] = e.tf_base[ids].clamp(e.lo, e.hi); z = torch.zeros(len(ids), e.nu, device=self.dev)
        e.x_af[ids] = z; e.prev[ids] = z; e.prev2[ids] = z; e.res[ids] = z; e.prev_a[ids] = 0.
        e.x_rlast[ids] = e.tf_base[ids] if e.tf_ff_base else z; e.x_rprev[ids] = e.x_rlast[ids]
        ca = e.ctrl[ids][:, e.x_arm]; e.x_prev_arm[ids] = ca; e.x_tick[ids] = ca; e.x_tickq[ids] = ca
        if getattr(e, 'x_q1', None) is not None:
            e.x_q1[ids] = e.qpos[ids][:, e.aq]; e.x_q2[ids] = e.x_q1[ids]
            if getattr(e, 'x_q3', None) is not None: e.x_q3[ids] = e.x_q1[ids]
        L = getattr(e, 'x_lag', None)
        if L is not None: L['buf'][:, ids] = ca[None]; L['y'][ids] = ca
        if getattr(e, 'x_prev_fing', None) is not None: e.x_prev_fing[ids] = e.ctrl[ids][:, e.finger_mask]
        if self.dx: self.run[ids] = 0; self.ach[ids] = False; self.a1[ids] = 0.; self.a2[ids] = 0.

    def _step(self, actions):
        e = self.env; e.tf_base[:, self.act] = self.cmd[self._idx(e.episode_length_buf+1)]   # the command of the frame this step ends at
        return self._o_step(actions)

    def _voc(self):
        e = self.env
        if not bool((e.voc_scale > 0).any()): return
        k = e.frame.clamp(max=e.nframes-1); g = torch.tensor([0., 0., 9.81], device=self.dev); i = self._idx(e.episode_length_buf+1)
        for s in TE.SIDES:
            if s == 'right': Op, OR = self.Op[i], self.OR[i]
            else: O = TE.X.ref_o(e, s, k); Op, OR = O[:, :3, 3], O[:, :3, :3]
            b, a, v = e.obj_id[s], e.obj_q[s], e.obj_v[s]; p = e.qpos[:, a:a+3]; R = e.xmat[:, b]
            lin = e.qvel[:, v:v+3]; w = (R@e.qvel[:, v+3:v+6, None])[..., 0]; rv = TE._rotvec(OR@R.transpose(1, 2))
            F = e.obj_mass[s]*(e._voc_kp*(Op-p)-e._voc_kd*lin+g); Tq = e.obj_inert[s]*(e._voc_kp*rv-e._voc_kd*w)
            e.xfrc[:, b, :3] = e.voc_scale[:, None]*F; e.xfrc[:, b, 3:] = e.voc_scale[:, None]*Tq

    def _state(self):
        W, O = self.env._poses('right'); Lp = (W[:, :3, :3].transpose(-1, -2)@(O[:, :3, 3]-W[:, :3, 3])[..., None])[..., 0]; LR = W[:, :3, :3].transpose(-1, -2)@O[:, :3, :3]
        gp = (O[:, :3, :3].transpose(-1, -2)@(W[:, :3, 3]-O[:, :3, 3])[..., None])[..., 0]; phi = torch.atan2(gp[:, 1], gp[:, 0])
        return W, O, Lp, LR, phi

    def _observe(self):
        e = self.env; t = e.episode_length_buf; i0 = self._idx(t); W, O, Lp, LR, phi = self._state(); s = float(self.cfg['obs_cmd_scale'])
        q = e.qpos[:, e.aq][:, self.act]; parts = [((self.cmd[i0]-q)/s).clamp(-5, 5)]
        ii = [i0]+[self._idx(t+o) for o in self.pv]
        parts += [((self.cmd[i]-self.cmd[i0])/s).clamp(-5, 5) for i in ii[1:]]
        for i in ii:
            parts += [((self.Lp[i]-Lp)/.05).clamp(-5, 5), TE._rotvec(self.LR[i]@LR.transpose(-1, -2)), ((self.Op[i]-O[:, :3, 3])/.1).clamp(-5, 5), TE._rotvec(self.OR[i]@O[:, :3, :3].transpose(-1, -2))]
        er = _wrap(self.roll[i0]-phi); parts += [torch.sin(er)[:, None], torch.cos(er)[:, None]]
        parts += [_wrap(self.roll[i]-self.roll[i0])[:, None] for i in ii[1:]]
        gf = self.gf[self.ref]; ln = self.len[self.ref]
        parts += [((gf-t).float()/100.).clamp(-2, 2)[:, None], ((ln-1-t).float()/100.).clamp(-2, 2)[:, None], (t >= gf).float()[:, None]]
        if self.dx and self.cfg['dexgo']['obs']:   # goal errors to v15m in the current wrist frame (DexGO 3.5 encoding)
            RwT = W[:, :3, :3].transpose(-1, -2); en = self._enc
            parts += [en((RwT@(self.gWp-W[:, :3, 3])[..., None])[..., 0], .01, .5), en(TE._rotvec(RwT@self.gWR), .05, math.pi),
                      en(self.vp-Lp, .005, .3), en(TE._rotvec(LR.transpose(-1, -2)@self.vR), .05, math.pi),
                      en((RwT@(self.gOp-O[:, :3, 3])[..., None])[..., 0], .01, .5), en(TE._rotvec(O[:, :3, :3].transpose(-1, -2)@self.gOR), .05, math.pi)]
            dq = self.gq-e.qpos[:, self.gqa]; parts.append(torch.sign(dq)*torch.log1p(dq.abs().clamp(max=1.5)/.05)/math.log1p(1.5/.05))
        e.x_skill_z[:] = torch.nan_to_num(torch.cat(parts, 1), 0., 0., 0.)
        return self._o_obs()

    def _acc(self, done, success, reasons):
        self._o_acc(done, success, reasons)
        if bool(done.any()):
            c = self.cls[self.ref[done]]; ones = torch.ones_like(c, dtype=torch.float32); sc = success[done].float()
            self.cst[:, 0].index_add_(0, c, ones); self.cst[:, 1].index_add_(0, c, sc)
            for k_ in range(4): self.cst[:, 2+k_].index_add_(0, c, sc*self.last[done, k_])
            if self.dx:
                self.an_it[:, 0].index_add_(0, c, ones); self.an_it[:, 1].index_add_(0, c, self.ach[done].float())
                self.Eend[:, 0].index_add_(0, c, ones); self.Eend[:, 1].index_add_(0, c, self.Elast[done])

    # ------------------------------------------------------------------ reward (train_tracker's wrapped reward: after the step, before the resets)
    @torch.no_grad()
    def step_reward(self, info):
        e = self.env; t = e.episode_length_buf; i = self._idx(t); W, O, Lp, LR, phi = self._state(); C = self.cfg
        ep_o = (O[:, :3, 3]-self.Op[i]).norm(dim=-1); er_o = _ang(O[:, :3, :3], self.OR[i]); ep_l = (Lp-self.Lp[i]).norm(dim=-1); er_l = _ang(LR, self.LR[i]); erl = _wrap(phi-self.roll[i]).abs()
        so, sl = C['obj_sigma'], C['rel_sigma']; d2r = math.pi/180.
        r_obj = .5*torch.exp(-(ep_o/so[0])**2)+.5*torch.exp(-(er_o/(so[1]*d2r))**2); r_rel = .5*torch.exp(-(ep_l/sl[0])**2)+.5*torch.exp(-(er_l/(sl[1]*d2r))**2)
        r_roll = torch.exp(-(erl/(float(C['roll_sigma'])*d2r))**2)
        gate = t >= self.gf[self.ref]; tw = torch.where(gate, torch.full_like(r_obj, float(C['track_after_goal'])), torch.ones_like(r_obj))
        add = tw*(float(C['w_obj'])*r_obj+float(C['w_rel'])*r_rel+float(C['w_roll'])*r_roll)
        # end-state metrics vs v15m (kept per world; taken at the episode end by _acc)
        self.last[:, 0] = (Lp-self.vp).norm(dim=-1)*1e3; self.last[:, 1] = _ang(LR, self.vR)/d2r; self.last[:, 2] = _wrap(phi-self.vphi).abs()/d2r
        self.last[:, 3] = torch.arccos(O[:, 2, 2].clamp(-1, 1))/d2r
        for k_, v in (('n', len(t)), ('ro', r_obj.sum()), ('rr', r_rel.sum()), ('rl', r_roll.sum()), ('eo', ep_o.sum()), ('el', ep_l.sum()), ('erl', erl.sum()), ('g', gate.sum())):
            self.st[k_] = self.st.get(k_, 0.)+float(v)
        if not self.dx: return add, gate, {'t_b2_obj': r_obj, 't_b2_rel': r_rel, 't_b2_roll': r_roll}
        # (12-04) DexGO 3.3 / 3.4: annealed kernel on the goal distance to v15m (every step, sigma of the world's start class) + action 2nd difference
        D = C['dexgo']; E, (hp, hr, cp, cr, P) = self._goal(W, O, Lp, LR); sg = self.sig[self.cls[self.ref]]; ker = torch.exp(-E**2/(2*sg**2))
        a0 = e.prev_a[:, self.act]; dda = ((a0-2*self.a1+self.a2)**2).sum(1); self.a2 = self.a1.clone(); self.a1 = a0.clone()
        self.run = torch.where(E < sg, self.run+1, torch.zeros_like(self.run)); self.ach |= self.run >= int(D['hold_steps']); self.Elast = E
        add = float(C['w_kernel'])*ker-float(C['w_dda'])*dda
        for k_, v in (('E', E.sum()), ('ker', ker.sum()), ('dda', dda.sum()), ('hp', hp.sum()), ('hr', hr.sum()), ('cp', cp.sum()), ('cr', cr.sum()), ('P', P.sum())):
            self.st[k_] = self.st.get(k_, 0.)+float(v)
        return add, gate, {'t_b2_kernel': ker, 'p_b2_dda': dda}

    # ------------------------------------------------------------------ per iteration: logs + curriculum
    def update(self):
        cs = self.cst.clone(); self.cst.zero_()
        if self.ws > 1:
            import torch.distributed as dist; dist.all_reduce(cs)
        self.win = (self.win+[cs])[-int(self.cfg['window_its']):]; self.its_at_level += 1; W_ = torch.stack(self.win).sum(0)
        out = {'b2_level': self.level}
        for c, k in enumerate(self.keys):
            nm = 'tail' if k == 'tail' else '%+d' % int(k)
            if float(W_[c, 0]) > 0:
                h = max(float(W_[c, 1]), 1.); out[f'b2_held_{nm}'] = float(W_[c, 1]/W_[c, 0]); out[f'b2_end_inhand_mm_{nm}'] = float(W_[c, 2])/h
                out[f'b2_end_inhand_deg_{nm}'] = float(W_[c, 3])/h; out[f'b2_end_roll_deg_{nm}'] = float(W_[c, 4])/h; out[f'b2_end_tilt_deg_{nm}'] = float(W_[c, 5])/h
        newest = self.levels[self.level] if self.level < len(self.levels) else []
        if (self.level+1 < len(self.levels) and self.its_at_level >= int(self.cfg['min_its']) and len(self.win) == int(self.cfg['window_its'])
                and all(float(W_[c, 0]) >= 20 and float(W_[c, 1]/W_[c, 0]) >= float(self.cfg['promote']) for c in newest)):
            self.level += 1; self.its_at_level = 0; self.win = []; out['b2_level_up'] = self.level
        n = max(self.st.get('n', 0.), 1.)
        if self.dx:   # task-wise kernel annealing (DexGO 3.4): per class, every `window` finished episodes
            ai = self.an_it.clone(); self.an_it.zero_(); Ee = self.Eend.clone(); self.Eend.zero_()
            if self.ws > 1:
                import torch.distributed as dist; dist.all_reduce(ai); dist.all_reduce(Ee)
            self.an += ai; D = self.cfg['dexgo']
            for c, k in enumerate(self.keys):
                nm = 'tail' if k == 'tail' else '%+d' % int(k)
                if float(self.an[c, 0]) >= int(D['window']):
                    rate = float(self.an[c, 1]/self.an[c, 0]); out[f'b2_succ_at_sigma_{nm}'] = rate
                    if rate > float(D['eta']) and float(self.sig[c]) > float(D['sigma_min']):
                        self.sig[c] = max(float(self.sig[c])*float(D['anneal']), float(D['sigma_min'])); out[f'b2_sigma_down_{nm}'] = float(self.sig[c])
                    elif D.get('eta_up') is not None and rate < float(D['eta_up']) and float(self.sig[c]) < float(D['sigma0']):   # (12-05) two-way: re-open
                        self.sig[c] = min(float(self.sig[c])/float(D['anneal']), float(D['sigma0'])); out[f'b2_sigma_up_{nm}'] = float(self.sig[c])   # when the task got harder (VOC off)
                    self.an[c] = 0.
                out[f'b2_sigma_{nm}'] = float(self.sig[c])
                if float(Ee[c, 0]) > 0: out[f'b2_E_end_{nm}'] = float(Ee[c, 1]/Ee[c, 0])
            out.update({f'b2_{k_}': self.st.get(k_, 0.)/n for k_ in ('E', 'ker', 'dda', 'hp', 'hr', 'cp', 'cr', 'P')})
        out.update({'b2_r_obj': self.st.get('ro', 0.)/n, 'b2_r_rel': self.st.get('rr', 0.)/n, 'b2_r_roll': self.st.get('rl', 0.)/n, 'b2_obj_err_mm': 1e3*self.st.get('eo', 0.)/n,
                    'b2_rel_err_mm': 1e3*self.st.get('el', 0.)/n, 'b2_roll_err_deg': math.degrees(self.st.get('erl', 0.)/n), 'b2_goal_share': self.st.get('g', 0.)/n}); self.st = {}
        return out

    def state_dict(self):
        d = {'level': self.level, 'its_at_level': self.its_at_level}
        if self.dx: d.update(sigma=self.sig.tolist(), an=self.an.tolist(), sigma_reset_done=bool(getattr(self, 'reset_done', False)))
        return d

    def load_state_dict(self, s):
        self.level = int(s['level']); self.its_at_level = int(s['its_at_level'])
        if self.dx and 'sigma' in s: self.sig[:] = torch.as_tensor(s['sigma'], device=self.dev); self.an[:] = torch.as_tensor(s['an'], device=self.dev)
        D = self.cfg['dexgo']; self.reset_done = bool(s.get('sigma_reset_done', False))
        if self.dx and D.get('sigma_reset') is not None and not self.reset_done:   # (12-05) a fork re-opens sigma once (not again on its own resumes)
            self.sig[:] = float(D['sigma_reset']); self.an[:] = 0.; self.reset_done = True; print('b2 sigma reset to', float(D['sigma_reset']), flush=True)
