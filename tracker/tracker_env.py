"""TRACKER Stage 0 env (11-06): rrline's BimanualGpuEnv (imported, NOT edited) + two per-world additions. Layer: RL ENV (MuJoCo Warp).

  * VOC (virtual object controller, as h13_work/vega/common/vega_env.py _voc): a PD wrench on each object toward its holder-adjusted
    reference pose (X.ref_o), times a per-world scale; a share of the worlds (voc_free_frac) is kept at 0 for a clean readout. The
    curriculum (train_tracker.py) lowers the scale on success.
  * (11-23) penetration-allowance curriculum (pen_allow = {pipette_mm, table_mm}; train_tracker.py tracker.pen_curriculum sets the
    fraction): the explicit right-hand / pipette contact pairs get pair margin -frac x pipette_mm (a contact only engages that deep), the
    right-hand collision geoms get geom margin -frac x table_mm (MuJoCo Warp adds the two geoms' margins for default contacts: hand-table and
    the hand's other default contacts; the table and the pipette-table contacts are untouched). Needs per-world margins (forced on); the
    offsets are re-applied at every DR reset on top of dr.pipette_diameter. Evals (no pen_allow) run with true contacts.
    (11-24, user: "though penetration is allowed, force should still be applied in the normal direction") pen_allow.mode = 'soft' (default):
    instead of a dead zone the contacts are SOFT -- they engage at first touch and push along the normal, with solimp impedance rising from
    dmin (pen_allow.dmin, default 0.5) at zero depth to the nominal dmax at depth = allowance (solimp width), so light loads sink in a little
    and the contact turns stiff near the allowance. frac 1 -> 0 interpolates dmin and width back to the scene's values. Hand-pipette: the
    explicit pairs' pair_solimp. Hand-table: explicit pairs too (tracker/add_hand_table_pairs.py; the furniture geoms have priority, so a
    default hand-table contact ignores the hand's parameters). Contact-count terms are NOT scaled (contacts are real from first touch).
  * time-warp: per-world reference playback speed s ~ U(warp_lo, warp_hi) drawn at every reset. The 100 Hz reference clock advances by
    frame_step * s per control step (fractional accumulator, integer frames); within a step the sim-rate command row advances by s per
    physics step; the arm lead (kv/kp qdot_ref + inverse dynamics / kp) is scaled by s; the RSI start velocity by s.
  * (11-27, user: "let's also do one without time information ... start with the moment when the finger's already grab the pipette while it's
    on the table") timefree = {start_state (npz: qpos, cmd; tracker/make_timefree_start.py), horizon_s, scale}: the AMP-paper setting. The
    reference clock is FROZEN at the start frame (warp 0; give starts = [that frame]): the demo command no longer plays, the motor command is
    a fixed base (the start state's command) + the residual, so every reference-indexed observation is constant (no time / phase signal) and
    the policy chooses when and how fast to lift. Episodes run horizon_s and end as TIME-OUTS (extras time_outs = survived, PPO bootstraps
    them), failures by state only. scale = {actuator-name prefix: rad per action unit, or a per-actuator list}: the residual now has to carry
    the whole lift / turn (the take-4 reference moves the arm wrist joints up to 1.6 rad from the grasp). Reward / termination windows are still
    evaluated at the frozen frame: the config sets them to cover it (goal, contacts from 0; AMP until null; term_relax covers the start frame).
    (11-28, user: "you can do this for no time reference version: ... reference state initialisation: some episodes start directly from lifted,
    in-hand states") timefree.rsi = {from_s, to_s (or ranges [[from_s, to_s(, every_s)], ...]), every_s, frac}: at each reset a share frac of the worlds starts from the take-4 reference
    state at a random frame in [from_s, to_s] (qpos_ref, zero velocity) instead of the table pinch. The clock stays frozen at the start frame
    and the base command stays the single fixed one, so the observations carry neither time nor the RSI frame; the residual state (smoothed
    residual, previous residual / action, arm streamer / lag state) is set to r0 = reference command(k) - base, so the first command already
    equals the reference command at k (else the arm would snap back toward the table pose).
    (11-28, user picked "incremental actions": with the absolute residual a fresh policy (output ~0) pulled the RSI starts back to the table
    pose and dropped them in ~0.3 s) timefree.delta = {actuator prefix: rad per step per action unit}: the residual is ACCUMULATED,
    r_t = clip(r_t-1 + a_t x delta, +-scale) (the same total range as the absolute mode), no EMA on top; action 0 = hold the current command.
    The observation's previous-residual block is r_t, so the policy sees its own command offset. Resets: r = 0 (table) or r0 (RSI).
Defaults (voc_scale 0, warp 1..1) reproduce the parent env exactly, so the copied eval script judges at VOC 0, real time.

Source of the parent (sha256[:16] at copy time 11-06): vega_res_env.py cfcd18203c42e7c7, vega_extras.py 6acb0be996af279d.
"""
import math, sys
from pathlib import Path
import numpy as np, torch
HERE = Path(__file__).resolve().parent; RR = HERE.parent/'rl'
sys.path.insert(0, str(RR))
import vega_res_env as VR
import vega_extras as X

SIDES = VR.SIDES


def _rotvec(R):   # (n, 3, 3) -> rotation vector (n, 3)
    c = ((R.diagonal(dim1=1, dim2=2).sum(-1)-1)/2).clamp(-1, 1); th = torch.arccos(c)
    v = torch.stack([R[:, 2, 1]-R[:, 1, 2], R[:, 0, 2]-R[:, 2, 0], R[:, 1, 0]-R[:, 0, 1]], -1)
    s = torch.sin(th); k = torch.where(s.abs() > 1e-6, th/(2*s), torch.full_like(th, .5))
    return v*k[:, None]


class BimanualGpuEnv(VR.BimanualGpuEnv):
    def __init__(self, task, num_envs, *args, voc_scale=0., voc_kp=400., voc_kd=40., voc_free_frac=0., warp=(1., 1.), idle_finger_mask=False, idle_speed_deg_s=.3, idle_min_s=.3, press_progress_w=0., pen_allow=None, timefree=None, **kw):
        self._pp_w = float(press_progress_w)
        self._tf = dict(timefree) if timefree else None
        if self._tf: warp = (0., 0.)   # (11-27) time-free: the reference clock stays at the start frame
        self._pen_cfg = dict(pen_allow) if pen_allow else None
        self._pen_soft = bool(self._pen_cfg) and self._pen_cfg.get('mode', 'soft') == 'soft'   # (11-24) default: soft contacts (force from first touch)
        if self._pen_cfg and self._pen_soft: self._solimp_fields = True   # per-world pair solimp in the parent's model (vega_res_env dr_fields)
        elif self._pen_cfg: self._margin_fields = True   # (11-23) mode 'margin': per-world geom / pair margins in the parent's model
        self._idle_on = bool(idle_finger_mask); self._idle_speed = float(idle_speed_deg_s); self._idle_min = float(idle_min_s)
        self._warp_lo, self._warp_hi = float(warp[0]), float(warp[1]); self._voc_init = float(voc_scale)
        self._voc_kp, self._voc_kd, self._voc_free_frac = float(voc_kp), float(voc_kd), float(voc_free_frac)
        self._tw_ready = False
        super().__init__(task, num_envs, *args, **kw)
        dev = self.device; N = self.num_envs; m = self.mjm
        r = np.load(Path(task)/'reference.npz')
        self.ctrl_sim_t = torch.as_tensor(r['ctrl_sim'], dtype=torch.float32, device=dev); self.lead_t = self.cmd_sim-self.ctrl_sim_t
        self.tw = torch.ones(N, device=dev); self.tacc = torch.zeros(N, device=dev); self._tw_ready = True
        self.xfrc = self.wp.to_torch(self.d.xfrc_applied)
        self.voc_scale = torch.full((N,), self._voc_init, device=dev); self.voc_free = torch.zeros(N, dtype=torch.bool, device=dev)
        nfree = int(round(self._voc_free_frac*N)); self.voc_free[:nfree] = True; self.voc_scale[self.voc_free] = 0.
        self.obj_mass = {s: float(m.body_subtreemass[self.obj_id[s]]) for s in SIDES}
        self.obj_inert = {s: float(np.mean(m.body_inertia[self.obj_id[s]])) for s in SIDES}
        if self._tf is None: self.max_episode_length = int(math.ceil((self.nframes-1)/(self.frame_step*min(self._warp_lo, 1.))))+2
        else: self._tf_init(r)
        self.cfg['tracker'] = dict(voc_scale=self._voc_init, voc_kp=self._voc_kp, voc_kd=self._voc_kd, voc_free_frac=self._voc_free_frac, warp=[self._warp_lo, self._warp_hi],
                                   idle_finger_mask=self._idle_on, idle_speed_deg_s=self._idle_speed, idle_min_s=self._idle_min)
        if self._tf is not None: self.cfg['tracker']['timefree'] = self._tf_info
        # (11-06, default OFF) idle-finger residual mask: zero the finger residual wherever the reference finger joint is still
        # (|qdot_ref| < idle_speed for >= idle_min s): the structural fix for idle-finger motion (coordinator's proposal for real-robot round 4)
        self.idle_tab = None
        if self._idle_on:
            from scipy.ndimage import binary_opening
            jid = m.actuator_trnid[:, 0]; qd = np.degrees(np.abs(r['qvel_ref'][:, m.jnt_dofadr[jid]]))
            fing = np.array([m.actuator(i).name.startswith(('r_', 'l_')) for i in range(m.nu)]); w = max(1, int(round(self._idle_min/.01)))
            tab = np.zeros_like(qd, dtype=bool)
            for i in np.flatnonzero(fing): tab[:, i] = binary_opening(qd[:, i] < self._idle_speed, structure=np.ones(w, bool))
            if 'grasp_latch_mask' in r.files:   # (11-06) never mask a GRASPING finger: its residual carries the squeeze while the object is held
                tab &= ~r['grasp_latch_mask'].astype(bool)
            self.idle_tab = torch.as_tensor(tab, device=dev); self.cfg['tracker']['idle_frac_of_finger_rows'] = round(float(tab[:, fing].mean()), 3)
        if self._pen_cfg: self._pen_init()
        if self._warp_lo != 1. or self._warp_hi != 1.:   # draw the first episode's speeds (the parent's __init__ reset ran before tw existed)
            self.tw[:] = self._draw_tw(N); self.qvel[:] = self.qvel*self.tw[:, None]
        if self._tf is not None:   # (11-27) the parent's first reset ran before the time-free start state existed
            self._tf_apply(torch.arange(N, device=dev)); self._launch(self.g_kin); self.obs = self._observe()
            if self.obs_mode == 'deployable': self._observe_deployable()

    # ------------------------------------------------------------------ (11-27) time-free mode (see the module docstring)
    def _tf_init(self, r):
        dev = self.device; C = self._tf; acts = self.action_names
        assert len(self.valid_starts) == 1, f'timefree: give exactly one start frame (config starts = [k]), got {len(self.valid_starts)}'
        self.tf_k0 = int(self.valid_starts[0]); self.tf_T = int(round(float(C.get('horizon_s', 12.))/VR.CONTROL_DT)); self.max_episode_length = self.tf_T+2
        base = self.ctrl_sim_t[min(self.tf_k0*self.per_frame, len(self.ctrl_sim_t)-1)].clone(); q0 = None
        if C.get('start_state'):
            p_ = Path(C['start_state']); p_ = p_ if p_.is_absolute() else Path(__file__).resolve().parents[1]/p_; z_ = np.load(p_)
            assert int(z_['k0']) == self.tf_k0 and z_['qpos'].shape == (self.mjm.nq,) and z_['cmd'].shape == (self.nu,), (p_, int(z_['k0']), self.tf_k0)
            q0 = torch.as_tensor(z_['qpos'], dtype=torch.float32, device=dev); base = torch.as_tensor(z_['cmd'], dtype=torch.float32, device=dev)
        self.tf_q0, self.tf_cmd0 = q0, base; self.tf_base = base[None].repeat(self.num_envs, 1)
        self.tf_dscale = None; self.tf_racc = torch.zeros(self.num_envs, self.nu, device=dev)
        if C.get('delta'):   # (11-28) incremental actions
            self.tf_dscale = torch.zeros(self.nu, device=dev)
            for pre, v in C['delta'].items():
                ii = [i for i, n in enumerate(acts) if n.startswith(pre)]; assert ii, f'timefree.delta: no actuator starts with {pre}'
                self.tf_dscale[torch.as_tensor(ii, device=dev)] = float(v)
        R = C.get('rsi'); self.tf_rsi = None
        if R:   # (11-28) reference state initialisation from lifted in-hand frames
            ev = lambda e_: max(1, int(round(float(e_)*100)))   # (11-28) ranges [[from_s, to_s(, every_s)], ...] (several windows, each its own
            rg = R.get('ranges') or [[R['from_s'], R['to_s']]]   # spacing: a window's share of the RSI starts ~ its frame count) or from_s / to_s
            ks = np.unique(np.concatenate([np.arange(int(round(float(w_[0])*100)), int(round(float(w_[1])*100))+1, ev(w_[2] if len(w_) > 2 else R.get('every_s', .1))) for w_ in rg]))
            ks = ks[ks <= self.nframes-1]; kt = torch.as_tensor(ks, device=dev)
            r0 = self.ctrl_sim_t[(kt*self.per_frame).clamp(max=len(self.ctrl_sim_t)-1)]-base[None]
            self.tf_rsi = {'k': kt, 'q': self.qpos_ref[kt].clone(), 'r0': r0, 'frac': float(R.get('frac', .3))}
        for pre, v in (C.get('scale') or {}).items():   # rad per action unit by actuator-name prefix (a float, or a list over the matching actuators)
            ii = [i for i, n in enumerate(acts) if n.startswith(pre)]; assert ii, f'timefree.scale: no actuator starts with {pre}'
            vv = torch.as_tensor(v if isinstance(v, (list, tuple)) else [v]*len(ii), dtype=torch.float32, device=dev); assert len(vv) == len(ii), (pre, len(vv), len(ii))
            self.scale[torch.as_tensor(ii, device=dev)] = vv
        self._tf_info = dict(C, k0=self.tf_k0, steps=self.tf_T, scale_used={a: round(float(self.scale[i]), 3) for i, a in enumerate(acts) if a.startswith(('R_arm', 'r_'))})

    def _tf_apply(self, ids):
        self.tf_base[ids] = self.tf_cmd0; self.tf_racc[ids] = 0.
        if self.tf_q0 is None: self.qvel[ids] = 0.
        else: self.qpos[ids] = self.tf_q0; self.qvel[ids] = 0.; self.ctrl[ids] = self.tf_cmd0
        R = self.tf_rsi
        if R is None or not len(ids): return
        sel = ids[torch.rand(len(ids), device=self.device, generator=self.gen) < R['frac']]
        if not len(sel): return
        j = torch.randint(len(R['k']), (len(sel),), device=self.device, generator=self.gen); r0 = R['r0'][j].clone()
        X.side_freeze(self, r0); r0 = torch.maximum(torch.minimum(r0, self.scale), -self.scale)   # reachable residual (|a| <= 1); inactive side 0
        self.qpos[sel] = R['q'][j]; self.qvel[sel] = 0.; cmd = self.tf_base[sel]+r0; self.ctrl[sel] = cmd.clamp(self.lo, self.hi)
        self.x_af[sel] = r0; self.prev[sel] = r0; self.prev2[sel] = r0; self.res[sel] = r0; self.tf_racc[sel] = r0
        self.prev_a[sel] = 0. if self.tf_dscale is not None else r0/self.scale   # incremental: the previous action of a hold is 0
        self.x_rlast[sel] = r0; self.x_rprev[sel] = r0; ca = self.ctrl[sel][:, self.x_arm]
        self.x_prev_arm[sel] = ca; self.x_tick[sel] = ca; self.x_tickq[sel] = ca
        if getattr(self, 'x_q1', None) is not None:
            self.x_q1[sel] = self.qpos[sel][:, self.aq]; self.x_q2[sel] = self.x_q1[sel]
            if getattr(self, 'x_q3', None) is not None: self.x_q3[sel] = self.x_q1[sel]
        L = getattr(self, 'x_lag', None)
        if L is not None: L['buf'][:, sel] = ca[None]; L['y'][sel] = ca
        self.tf_rsi_last = sel

    # ------------------------------------------------------------------ (11-06, default OFF) dense press-progress reward
    def _reward_and_termination(self, r):
        rew, fail, reasons, info = super()._reward_and_termination(r)
        if self._pp_w > 0:
            # the parent's plunger term exp(-((d - d_ref)/3 mm)^2) gives ~0 reward (no gradient) while the plunger is far from its
            # reference depth; this adds a monotone term in the press window: w * clamp(depth / max(ref, 1 mm), 0, 1.2)
            k = self.frame.clamp(max=self.nframes-1); depth = -self.qpos[:, self.pl_q]; dref = self.plunger_ref[k].clamp(min=1e-3)
            pp = torch.where(self.press[k], self._pp_w*(depth/dref).clamp(0, 1.2), torch.zeros_like(depth))
            info['press_progress'] = pp; rew = rew+(pp*self.reward_scale if self.reward_scale != 1. else pp)
        return rew, fail, reasons, info

    # ------------------------------------------------------------------ curriculum hook
    def set_voc(self, scale):
        self.voc_scale[~self.voc_free] = float(scale)

    # ------------------------------------------------------------------ (11-23) penetration-allowance curriculum
    def _pen_init(self):
        m = self.mjm; dev = self.device
        if ('pair_solimp' if self._pen_soft else 'pair_margin') not in getattr(self, 'mf', {}): raise RuntimeError('pen_allow needs per-world contact fields (a dr config)')
        hg = [g for g in range(m.ngeom) if (m.geom(g).name or '').startswith('collision_hand_right')]; hs = set(hg)
        pip = {m.body(n).id for n in ('right_object', 'plunger_carrier', 'pipette_plunger')}
        pairs = [k for k in range(m.npair) if (int(m.pair_geom1[k]) in hs and int(m.geom_bodyid[m.pair_geom2[k]]) in pip) or (int(m.pair_geom2[k]) in hs and int(m.geom_bodyid[m.pair_geom1[k]]) in pip)]
        self.x_pen = {'geoms': torch.as_tensor(hg, device=dev), 'pairs': torch.as_tensor(pairs, device=dev), 'pip_m': 1e-3*float(self._pen_cfg.get('pipette_mm', 0.)),
                      'tab_m': 1e-3*float(self._pen_cfg.get('table_mm', 0.)), 'frac': 0.}
        self.x_moff = {'geom': torch.zeros(m.ngeom, device=dev), 'pair': torch.zeros(m.npair, device=dev)}
        if self._pen_soft: self._pen_soft_init()
        self.cfg['tracker']['pen_allow'] = dict(self._pen_cfg, hand_geoms=len(hg), hand_pipette_pairs=len(pairs))
        self.set_pen_allow(1.)

    def _pen_soft_init(self):
        m = self.mjm; P = self.x_pen; dev = self.device; hs = set(P['geoms'].tolist())
        hf = [int(k) for k in self.pair_hf.tolist() if int(m.pair_geom1[k]) in hs or int(m.pair_geom2[k]) in hs]   # right hand x furniture pairs
        if P['tab_m'] > 0 and not hf: raise RuntimeError('soft table allowance needs explicit hand-table pairs (tracker/add_hand_table_pairs.py): the '
                                                         'furniture geoms have priority, a default hand-table contact ignores the hand\'s solimp')
        P['hf'] = torch.as_tensor(hf, dtype=torch.long, device=dev)
        P['pair_imp0'] = torch.as_tensor(m.pair_solimp[P['pairs'].cpu().numpy()], dtype=torch.float32, device=dev)
        P['hf_imp0'] = torch.as_tensor(m.pair_solimp[hf], dtype=torch.float32, device=dev) if hf else None
        P['dmin'] = float(self._pen_cfg.get('dmin', .5))

    def _pen_soft_set(self, frac):
        """solimp (dmin, dmax, width, mid, power): dmin and width move from the scene's values (frac 0) to (pen_allow.dmin, allowance) at frac 1"""
        P = self.x_pen
        for ids_, i0_, w_ in ((P['pairs'], P['pair_imp0'], P['pip_m']), (P['hf'], P['hf_imp0'], P['tab_m'])):
            if i0_ is None or not len(ids_): continue
            v_ = i0_.clone(); v_[:, 0] = i0_[:, 0]+frac*(P['dmin']-i0_[:, 0]); v_[:, 2] = i0_[:, 2]+frac*(w_-i0_[:, 2])
            self.mf['pair_solimp'][:, ids_] = v_[None]; self.m0['pair_solimp'][ids_] = v_   # m0 too: a later set_dr() restores m0
        self.x_cscale = 1.   # contacts are real from first touch: contact-count terms not scaled

    def set_pen_allow(self, frac):
        """allowance fraction in [0, 1] for every world now (and at later resets): margins -frac x pipette_mm / table_mm"""
        P = self.x_pen; frac = float(min(1., max(0., frac)))
        if self._pen_soft: self._pen_soft_set(frac); P['frac'] = frac; return
        g = torch.zeros_like(self.x_moff['geom']); g[P['geoms']] = -frac*P['tab_m']; pr = torch.zeros_like(self.x_moff['pair']); pr[P['pairs']] = -frac*P['pip_m']
        self.mf['geom_margin'] += (g-self.x_moff['geom'])[None]; self.mf['pair_margin'] += (pr-self.x_moff['pair'])[None]
        self.x_moff = {'geom': g, 'pair': pr}; P['frac'] = frac
        self.x_cscale = 1.-frac   # contact-count / force rewards scaled by this (vega_extras.reward): contacts only engage past the allowance

    def _draw_tw(self, n):
        if self._warp_lo == self._warp_hi: return torch.full((n,), self._warp_lo, device=self.device)
        return self._warp_lo+(self._warp_hi-self._warp_lo)*torch.rand(n, device=self.device, generator=self.gen)

    def reset_envs(self, mask, frames=None):
        ids = super().reset_envs(mask, frames)
        if not getattr(self, '_tw_ready', False) or not len(ids): return ids
        self.tw[ids] = self._draw_tw(len(ids)); self.tacc[ids] = 0.
        self.qvel[ids] = self.qvel[ids]*self.tw[ids, None]
        self.xfrc[ids] = 0.
        if self._tf is not None: self._tf_apply(ids)
        return ids

    def _voc_apply(self):
        if not bool((self.voc_scale > 0).any()): return
        k = self.frame.clamp(max=self.nframes-1)
        for s in SIDES:
            O = X.ref_o(self, s, k); b, a, v = self.obj_id[s], self.obj_q[s], self.obj_v[s]
            p = self.qpos[:, a:a+3]; R = self.xmat[:, b]
            lin = self.qvel[:, v:v+3]; w = (R@self.qvel[:, v+3:v+6, None])[..., 0]   # free joint: world linear, local angular velocity
            rv = _rotvec(O[:, :3, :3]@R.transpose(1, 2))
            g = torch.tensor([0., 0., 9.81], device=self.device)
            F = self.obj_mass[s]*(self._voc_kp*(O[:, :3, 3]-p)-self._voc_kd*lin+g)
            Tq = self.obj_inert[s]*(self._voc_kp*rv-self._voc_kd*w)
            self.xfrc[:, b, :3] = self.voc_scale[:, None]*F; self.xfrc[:, b, 3:] = self.voc_scale[:, None]*Tq

    # ------------------------------------------------------------------ step (parent's step with the time-warp and the VOC)
    def step(self, actions):
        if self._tf is not None: return self._tf_step(actions)
        if self._warp_lo == 1. and self._warp_hi == 1. and not bool((self.voc_scale > 0).any()) and self.idle_tab is None:
            return super().step(actions)
        a = torch.nan_to_num(actions.to(self.device), 0.).clamp(-1, 1)
        r = a*self.scale
        if self.thumb_press_scale is not None:
            inp = self.press[self.frame.clamp(max=self.nframes-1)]; r[:, self.rthumb] = torch.where(inp[:, None], r[:, self.rthumb]*self.thumb_press_scale, r[:, self.rthumb])
        r = X.smooth_residual(self, X.side_freeze(self, r))   # (11-24) extras.active_sides: the inactive side's residual is 0 here too
        if self.idle_tab is not None: r = torch.where(self.idle_tab[self.frame.clamp(max=self.nframes-1)], torch.zeros_like(r), r)
        self.res = r; self.prev_a = a
        rapp = r
        if self.dr is not None and self.a_buf is not None:
            self.a_buf = torch.roll(self.a_buf, 1, 0); self.a_buf[0] = r; rapp = self.a_buf[self.adelay, self.world]
        off = self.joff*self._offset_weight(self.substeps*self.dt/2)[:, None] if self.dr is not None else None
        if self.base_off is not None: self.mf['body_pos'][:, self.pelvis, :2] = self.m0['body_pos'][self.pelvis, :2]+self.base_off*self._offset_weight(self.substeps*self.dt)[:, None]
        X.holder_step(self, self.frame.clamp(max=self.nframes-1))
        base = self.frame*self.per_frame; X.begin_step(self, rapp, base); X.perturb_step(self)   # (11-12) hand pushes (wrists; VOC forces act on the objects)
        last = len(self.cmd_sim)-1
        for s in range(self.substeps):
            self.x_sub = s
            idx = (base+torch.floor(self.tw*s).long()).clamp(max=last)
            cmd = self.ctrl_sim_t[idx]+self.tw[:, None]*self.lead_t[idx]+rapp
            if off is not None: cmd = cmd-off
            torch.clamp(X.arm_command(self, cmd), self.lo, self.hi, out=self.ctrl)
            self._voc_apply()
            self._launch(self.g_step); self._fold_stats()
            if self.substep_hook is not None: self.substep_hook(s)
        self._launch(self.g_kin)
        adv = self.tacc+self.frame_step*self.tw; inc = torch.floor(adv); self.tacc = adv-inc
        gate_inc = X.frame_advance(self)   # frame_step, or less while a release / closure gate holds the clock (gate off: frame_step)
        inc = inc.long()
        if torch.is_tensor(gate_inc): inc = torch.where(gate_inc < self.frame_step, torch.minimum(inc, gate_inc), inc)
        self.frame += inc; self.episode_length_buf += 1
        st = self.check_overflow()
        rew, fail, reasons, info = self._reward_and_termination(r)
        end = self.frame >= self.nframes-1
        if not self.terminate: fail = fail & end
        success = end & ~fail
        done = fail | success
        self._accumulate(done, success, reasons)
        self.prev2 = self.prev.clone(); self.prev = r.clone()
        ids = self.reset_envs(done) if self.auto_reset else done.nonzero().squeeze(-1)[:0]
        if len(ids): self._launch(self.g_kin)
        self.obs = self._observe()
        if self.obs_mode == 'deployable': self._observe_deployable()
        extras = {'time_outs': torch.zeros_like(done), 'log': {}, 'success': success, 'fail': fail, 'reasons': reasons, 'info': info, 'stats': st}
        return self.obs, rew, done, extras


    def _tf_step(self, actions):
        """(11-27) time-free step: the parent's step with the clock frozen, motor command = tf_base + residual, episodes end at tf_T steps (time-out)"""
        a = torch.nan_to_num(actions.to(self.device), 0.).clamp(-1, 1)
        if self.tf_dscale is not None:   # (11-28) incremental: accumulate, no EMA (x_af kept equal for anything reading it)
            self.tf_racc = torch.maximum(torch.minimum(self.tf_racc+a*self.tf_dscale, self.scale), -self.scale)
            r = X.side_freeze(self, self.tf_racc.clone()); self.tf_racc = r.clone(); self.x_af = r.clone()
        else: r = X.smooth_residual(self, X.side_freeze(self, a*self.scale))
        self.res = r; self.prev_a = a; rapp = r
        if self.dr is not None and self.a_buf is not None:
            self.a_buf = torch.roll(self.a_buf, 1, 0); self.a_buf[0] = r; rapp = self.a_buf[self.adelay, self.world]
        k = self.frame.clamp(max=self.nframes-1); X.holder_step(self, k); X.servo_step(self, k)
        # (12-04) tf_ff_base (skills/b2_residual.py, a moving base command): the arm streamer interpolates / feeds forward the full command's slope
        X.begin_step(self, rapp+self.tf_base if getattr(self, 'tf_ff_base', False) else rapp, self.frame*self.per_frame); X.perturb_step(self)
        cmd = self.tf_base+rapp
        for s in range(self.substeps):
            self.x_sub = s
            torch.clamp(X.arm_command(self, cmd), self.lo, self.hi, out=self.ctrl)
            self._voc_apply()
            self._launch(self.g_step); self._fold_stats(); X.substep_end(self)
            if self.substep_hook is not None: self.substep_hook(s)
        self._launch(self.g_kin)
        self.episode_length_buf += 1; X.multi_step(self)
        st = self.check_overflow()
        rew, fail, reasons, info = self._reward_and_termination(r)
        end = self.episode_length_buf >= self.tf_T
        if not self.terminate: fail = fail & end
        success = end & ~fail; done = fail | success
        self._accumulate(done, success, reasons)
        self.prev2 = self.prev.clone(); self.prev = r.clone()
        ids = self.reset_envs(done) if self.auto_reset else done.nonzero().squeeze(-1)[:0]
        if len(ids) and self.auto_reset:
            nfw = done & ~(torch.isfinite(self.qpos).all(1) & torch.isfinite(self.qvel).all(1)) | done & (reasons == VR.FAILURES.index('nonfinite')+1).any(1)
            if bool(nfw.any()): self._tf_scrub(nfw.nonzero().squeeze(-1))
        if len(ids): self._launch(self.g_kin)
        self.obs = self._observe()
        if self.obs_mode == 'deployable': self._observe_deployable()
        extras = {'time_outs': success, 'log': {}, 'success': success, 'fail': fail, 'reasons': reasons, 'info': info, 'stats': st}
        return self.obs, rew, done, extras

    def _tf_scrub(self, ids):
        """(11-29) L4tf5 at 1.11e8: 2 worlds went non-finite on every step for 6 iterations (48 per 24-step iteration) although each was reset,
        so some per-world state survived the reset. After resetting worlds that ended non-finite: zero the non-finite entries of every per-world
        tensor of the env (attributes and one level of dicts) and of every per-world MuJoCo Warp Data array, and print which ones held them."""
        N = self.num_envs; bad = []
        def fix(name, t):
            if not (torch.is_tensor(t) and t.is_floating_point() and t.ndim >= 1 and t.shape[0] == N): return
            r = t[ids]
            if bool(torch.isfinite(r).all()): return
            bad.append(name); t[ids] = torch.nan_to_num(r, 0., 0., 0.)
        for n_, v_ in list(vars(self).items()):
            if isinstance(v_, dict):
                for k_, w_ in v_.items(): fix(f'{n_}.{k_}', w_)
            else: fix(n_, v_)
        for n_ in dir(self.d):
            if n_.startswith('_'): continue
            try: a_ = getattr(self.d, n_)
            except Exception: continue
            if isinstance(a_, self.wp.array) and a_.ndim >= 1 and a_.shape[0] == N:
                try: fix('d.'+n_, self.wp.to_torch(a_))
                except Exception: pass
        self.x_scrub_n = getattr(self, 'x_scrub_n', 0)+1
        if bad and self.x_scrub_n <= 50: print(f'[tf_scrub] worlds {ids.tolist()[:8]}: non-finite after reset in {bad}', flush=True)


# re-export the parent module's names (CONTROL_DT, OFFSETS, FAILURES, ...) so scripts written for vega_res_env work unchanged
for _n in dir(VR):
    if not _n.startswith('__') and _n not in globals(): globals()[_n] = getattr(VR, _n)


# ---- per-group episode stats for the VOC-free readout worlds (train_tracker.py logs them next to the all-world success)
def _acc(self, done, success, reasons):
    VR.BimanualGpuEnv._accumulate(self, done, success, reasons)
    if not hasattr(self, '_free_done'): self._free_done = torch.zeros((), device=self.device); self._free_succ = torch.zeros((), device=self.device)
    if hasattr(self, 'voc_free'):
        self._free_done = self._free_done+(done & self.voc_free).sum(); self._free_succ = self._free_succ+(success & self.voc_free).sum()   # out-of-place (inference-mode tensors)


def _pop_free(self):
    d = float(getattr(self, '_free_done', torch.zeros(())).item()); s_ = float(getattr(self, '_free_succ', torch.zeros(())).item())
    self._free_done = torch.zeros((), device=self.device); self._free_succ = torch.zeros((), device=self.device)
    return {'episodes': int(d), 'success_fraction': s_/max(d, 1.)}


BimanualGpuEnv._accumulate = _acc; BimanualGpuEnv.pop_free_stats = _pop_free
