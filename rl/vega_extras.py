"""Real-robot line: extras for vega_res_env (layer: RL ENV). Real-robot arm command path, residual smoothing, and the extra reward terms
(shared library h13_work/vega/common/rewards.py: Jiming T1-T3, naturalness, elbow rule). All weights / switches come from the config dict
(rrline/env_rr.yaml); weight 0 = term off (still logged if log=True).
"""
import json, sys
from pathlib import Path
import math
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'common'))
import rewards as RW

DEFAULT = {'real_cmd': True, 'margin_rad': .1, 'speed_cap': 2.5, 'ema_alpha': None, 'cmd_hz': None, 'vel_ff': True, 'clamp_after_ff': False, 'band_on_deviation': False, 'event_gate': None,
           'w': {'contact_set': 0., 'contact_graph': 0., 'wrench_support': 0., 'free_finger_acc': 0., 'action_rate': 0., 'elbow_height': 50., 'joint_margin': 0.,
                 'finger_jerk': 0., 'thumb_prior': 0., 'posture': 0., 'finger_band': 0., 'tube_tilt': 0., 'arm_band': 0., 'finger_still': 0., 'pipette_seat': 0.,
                 'contact_keep': 0., 'contact_drift': 0., 'contact_slip': 0., 'wrench_margin': 0., 'torque_rate_arm': 0., 'torque_rate_finger': 0., 'tip_align': 0.},
           # (11-12) pipette tip vs the tube (tip_init): 'tip': {'obs': privileged teacher observation, sigmas of the tip_align kernel}
           'tip': {'obs': False, 'sigma_coarse_mm': 20., 'sigma_fine_mm': 4., 'sigma_ang_deg': 8., 'obs_scale_mm': 20., 'obs_clip': 5.},
           # (11-09) torque rate (torque_rate_terms): change of the control-step mean actuator torque (averaged over the substeps, so nothing
           # above 25 Hz aliases in) between control steps, / (torque_rate_frac x the actuator's torque limit), squared, mean over the arm /
           # finger actuators, capped at torque_rate_cap. action_rate_norm (None = the old raw rad^2): action rate on the normalised actions,
           # 1 = a change of action_rate_norm per control step on every actuator; both 0 on the first step after a reset
           'torque_rate_frac': .01, 'torque_rate_cap': 25., 'action_rate_norm': None, 'action_rate_cap': None,
           'sigma_graph_mm': 3., 'force_alpha': .1, 'torque_length': .05, 'log': True,
           # (11-08) reference-free contact stability between consecutive control steps (contact_temporal): a link is in contact when its normal
           # force > force_alpha x object weight and stays in contact until it drops below keep_hysteresis x that; drift / slip normalised so
           # 1 = drift_mm / slip_mm per control step
           'keep_hysteresis': .5, 'drift_mm': 1., 'slip_mm': 1.,
           # reference.npz phase gates (task timeline, not contact labels) during which the three are off, e.g. deliberate in-hand regrasps
           'temporal_off_gates': [],
           # (11-08) task-wrench margin (margin_term): per-contact normal force <= margin_fmax (N), circular friction cones mu = margin_mu,
           # disturbance margin_rho (N; torques as tau / torque_length); solved every margin_every control steps (held in between), only while the
           # reference holds the object (gate_pipette_held / gate_tube_held) if margin_gate; log_margin computes it for logging at weight 0
           'margin_fmax': 3., 'margin_mu': 1.5, 'margin_rho': .3, 'margin_iters': 100, 'margin_every': 4, 'margin_gate': True, 'log_margin': False,
           # (11-09) weights of the base tracking terms per side (vega_res_env._reward_and_termination): object = object axis points in the wrist
           # frame (grasp), link / joint = finger links in the wrist frame / finger joints, wrist = wrist world pose, world = object world pose;
           # wrist / world carry their own x2 inside the term; the defaults are the original hard-coded weights (unchanged reward)
           'track_w': {'object': 8., 'link': 1., 'joint': 1., 'wrist': 1., 'world': 1.}}


def merge(a, b):
    out = dict(a)
    for k, v in (b or {}).items(): out[k] = merge(a[k], v) if isinstance(v, dict) and isinstance(a.get(k), dict) else v
    return out


def init(env, cfg):
    m = env.mjm; dev = env.device; X = merge(DEFAULT, cfg); env.xcfg = X; env.cfg['extras'] = X; env.x_hold = None
    acts = env.action_names; arm = [i for i, n in enumerate(acts) if not n.startswith(('r_', 'l_'))]
    env.x_arm = torch.as_tensor(arm, device=dev); jid = m.actuator_trnid[arm, 0]
    jr = torch.as_tensor(m.jnt_range[jid], dtype=torch.float32, device=dev)
    env.x_alo, env.x_ahi = jr[:, 0]+X['margin_rad'], jr[:, 1]-X['margin_rad']
    env.x_prev_arm = env.ctrl[:, env.x_arm].clone(); env.x_af = torch.zeros(env.num_envs, env.nu, device=dev)
    # real-robot streaming (cmd_hz, 11-05): arm targets held at cmd_hz; residual upsampled linearly from the 50 Hz policy; velocity feedforward
    # through the position actuator (ctrl = q* + kv/kp * qd*, nominal gains: kp (q*-q) + kv (qd*-qd))
    env.x_rlast = torch.zeros(env.num_envs, env.nu, device=dev); env.x_rprev = torch.zeros_like(env.x_rlast); env.x_tick = env.ctrl[:, env.x_arm].clone()
    env.x_tickq = env.x_tick.clone(); env.x_sub = 0; env.x_base = torch.zeros(env.num_envs, dtype=torch.long, device=dev)
    env.x_ffr = torch.as_tensor(-m.actuator_biasprm[arm, 2]/np.maximum(m.actuator_gainprm[arm, 0], 1e-9), dtype=torch.float32, device=dev)
    env.x_elbow = torch.as_tensor([m.body('L_arm_l4').id, m.body('R_arm_l4').id], device=dev); env.x_shoulder = torch.as_tensor([m.body('L_arm_l1').id, m.body('R_arm_l1').id], device=dev)
    env.x_q1 = None; env.x_q2 = None; env.x_q3 = None
    torque_init(env)
    # (11-24, user: "no tracking on left hand any more, totally remove any reward/cost related to left hand, just keep it static since it's not
    # used") extras.active_sides (default both): the inactive side's residual is 0 (side_freeze: it executes its reference command, static here),
    # every reward / cost term below counts the active sides only, its termination checks are off (vega_res_env) and so is its tracking
    sides_ = tuple(X.get('active_sides') or ('right', 'left')); assert set(sides_) <= {'right', 'left'} and sides_, sides_; env.x_sides = sides_
    pre_ = tuple(p_ for s_ in sides_ for p_ in {'right': ('R_', 'r_'), 'left': ('L_', 'l_')}[s_])
    on_ = [n.startswith(pre_) for n in acts]; env.x_act_on = torch.as_tensor([i for i, o in enumerate(on_) if o], device=dev).long()
    env.x_act_off = torch.as_tensor([i for i, o in enumerate(on_) if not o], device=dev).long()
    env.x_arm_on = torch.as_tensor([j for j, i in enumerate(arm) if on_[i]], device=dev).long()                       # positions in x_arm
    env.x_fing_on = torch.as_tensor([j for j, i in enumerate(env.x_fing.tolist()) if on_[i]], device=dev).long()     # positions in x_fing
    env.x_sd_on = [sd for sd, s_ in ((0, 'right'), (1, 'left')) if s_ in sides_]                                    # contact sides: 0 = right (pipette), 1 = left (tube)
    env.x_elb_on = torch.as_tensor([j for j, s_ in enumerate(('left', 'right')) if s_ in sides_], device=dev).long()
    arm_lag_init(env); arm_comp_init(env); term_relax_init(env)   # (11-17) real arm response, its compensation in the reference command, regrasp-window termination
    # contacts (Jiming terms) and the free-finger mask from the physics-demo labels
    cp = env.task/'contact_ref.npz'; env.x_cref = None
    if cp.exists():
        z = np.load(cp, allow_pickle=True); links = [str(x) for x in z['links']]; li = {n: i for i, n in enumerate(links)}
        T = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=dev)
        env.x_cref = {'mask': torch.as_tensor(z['mask'], device=dev), 'pts': T(z['pts']), 'u': T(z['u_req']), 'free': T(z['free_mask']), 'fing_acts': torch.as_tensor(z['fing_acts'], device=dev).long(),
                      'wn': T(z['w_req_norm']) if 'w_req_norm' in z.files else torch.ones(len(z['u_req']), 2, device=dev)}
        def subtree(root):
            s = {root}
            for b in range(m.nbody):
                p = b
                while p > 0:
                    if p in s: s.add(b); break
                    p = int(m.body_parentid[p])
            return s
        pip = subtree(m.body('right_object').id) | subtree(m.body('plunger_carrier').id); tube = subtree(m.body('left_object').id)
        gl = np.full(m.ngeom, -1); gs = np.full(m.ngeom, -1)
        for g in range(m.ngeom):
            b = int(m.geom_bodyid[g]); n = m.body(b).name
            if n in li: gl[g] = li[n]
            if b in pip: gs[g] = 0
            elif b in tube: gs[g] = 1
        env.x_gl, env.x_gs = torch.as_tensor(gl, device=dev), torch.as_tensor(gs, device=dev)
        env.x_lside = torch.as_tensor(z['side_of_link'], device=dev).long(); env.x_L = len(links); env.x_link_names = links
        env.x_mass = torch.as_tensor([sum(m.body_mass[b] for b in pip), sum(m.body_mass[b] for b in tube)], dtype=torch.float32, device=dev)
        env.x_objb = torch.as_tensor([m.body('right_object').id, m.body('left_object').id], device=dev)
        tt = env.wp.to_torch; d = env.d
        env.x_cgeom, env.x_cworld = tt(d.contact.geom), tt(d.contact.worldid); env.x_cpos, env.x_cframe, env.x_cefc = tt(d.contact.pos), tt(d.contact.frame), tt(d.contact.efc_address)
        env.x_force = tt(d.efc.force); env.x_xipos = tt(d.xipos)
        temporal_init(env)


def torque_init(env):
    """(11-09) state of torque_rate_terms: a view of the actuator torques (nworld, nu), their per-control-step sum, the previous step's mean."""
    m = env.mjm; dev = env.device; N, nu = env.num_envs, env.nu
    env.x_trq = env.wp.to_torch(env.d.actuator_force); env.x_tsum = torch.zeros(N, nu, device=dev); env.x_tn = 0
    env.x_tprev = torch.zeros(N, nu, device=dev); env.x_tvalid = torch.zeros(N, dtype=torch.bool, device=dev)
    env.x_tmax = torch.as_tensor(np.abs(m.actuator_forcerange).max(1), dtype=torch.float32, device=dev).clamp_min(1e-6)
    env.x_fing = torch.as_tensor([i for i, n in enumerate(env.action_names) if n.startswith(('r_', 'l_'))], device=dev)


def substep_end(env):
    """Called after every physics substep (vega_res_env.step)."""
    if getattr(env, 'x_trq', None) is not None: env.x_tsum += env.x_trq; env.x_tn += 1


def torque_rate_terms(env):
    """(11-09, user: shivering of the wrists and of the fingers not in contact) Penalties (N,): torque_rate_arm / torque_rate_finger = mean over
    the arm / finger actuators of ((tau_t - tau_{t-1}) / (torque_rate_frac x torque limit))^2, tau_t the mean actuator torque over control step t
    (the substep average is an anti-alias low-pass: any chatter up to 25 Hz is seen, the PD ringing above it is not). Capped at torque_rate_cap.
    A steady grip or gravity load costs nothing (constant torque); the first step after a reset costs nothing."""
    X = env.xcfg; z = torch.zeros(env.num_envs, device=env.device)
    if getattr(env, 'x_trq', None) is None or env.x_tn == 0: return {'torque_rate_arm': z, 'torque_rate_finger': z}
    tq = env.x_tsum/env.x_tn; d = (tq-env.x_tprev)/(float(X['torque_rate_frac'])*env.x_tmax); cap = float(X['torque_rate_cap'])
    out = {'torque_rate_arm': (d[:, env.x_arm][:, env.x_arm_on]**2).mean(1).clamp(max=cap), 'torque_rate_finger': (d[:, env.x_fing][:, env.x_fing_on]**2).mean(1).clamp(max=cap)}
    out = {n_: torch.where(env.x_tvalid, torch.nan_to_num(t, 0., 0., 0.), z) for n_, t in out.items()}
    env.x_tprev = tq; env.x_tsum = torch.zeros_like(env.x_tsum); env.x_tn = 0; env.x_tvalid = torch.ones_like(env.x_tvalid)
    return out


def action_rate_term(env, r):
    """action_rate: old form mean((r - r_prev)^2) in rad^2 when action_rate_norm is None (configs before 11-09: numerically ~1e-5, i.e. off);
    else mean(((r - r_prev) / (scale x action_rate_norm))^2) on the normalised actions, capped at action_rate_cap, 0 on the first step after a reset."""
    an = env.xcfg.get('action_rate_norm'); ia_ = env.x_act_on; r, pv_ = r[:, ia_], env.prev[:, ia_]   # (11-24) active sides only
    if not an: return RW.action_rate(r, pv_)
    s = (env.scale[ia_]*float(an)).clamp_min(1e-9)
    v = RW.action_rate(r/s, pv_/s)
    if env.xcfg.get('action_rate_cap'): v = v.clamp(max=float(env.xcfg['action_rate_cap']))   # rare jumps (raw max ~1200) would dominate the variance
    return torch.where(env.episode_length_buf <= 1, torch.zeros_like(v), v)


def temporal_init(env):
    """(11-08) state for contact_temporal / margin_term, and the plunger slide (contacts(rest_plunger=True) undo its stroke)."""
    m = env.mjm; dev = env.device; N, L = env.num_envs, env.x_L
    assert 0. < env.xcfg['keep_hysteresis'] <= 1., 'keep_hysteresis is the release threshold as a fraction of the contact threshold'
    env.x_gb = torch.as_tensor(m.geom_bodyid, device=dev).long(); env.x_plb = -1
    try:
        b, j = m.body('pipette_plunger').id, m.joint('pipette_plunger').id
        env.x_plb, env.x_plq, env.x_plq0 = b, int(m.jnt_qposadr[j]), float(m.qpos0[m.jnt_qposadr[j]])
        env.x_plax = torch.as_tensor(m.jnt_axis[j], dtype=torch.float32, device=dev)
    except KeyError: pass
    env.x_kon = torch.zeros(N, L, dtype=torch.bool, device=dev); env.x_kpts = torch.zeros(N, L, 3, device=dev); env.x_kvalid = torch.zeros(N, dtype=torch.bool, device=dev)
    env.x_mdreq = torch.zeros(N, 2, device=dev); env.x_mdmean = torch.zeros(N, 2, device=dev); env.x_mstep = 0; env.x_mgate = None


def reset(env, ids):
    env.x_af[ids] = 0; env.x_prev_arm[ids] = env.ctrl[ids][:, env.x_arm]
    env.x_rlast[ids] = 0; env.x_rprev[ids] = 0; env.x_tick[ids] = env.ctrl[ids][:, env.x_arm]; env.x_tickq[ids] = env.x_tick[ids]
    if env.x_q1 is not None: env.x_q1[ids] = env.qpos[ids][:, env.aq]; env.x_q2[ids] = env.x_q1[ids]
    if getattr(env, 'x_q3', None) is not None: env.x_q3[ids] = env.x_q1[ids]
    if getattr(env, 'x_tvalid', None) is not None: env.x_tvalid[ids] = False   # (11-09) no previous torque right after a reset
    if getattr(env, 'x_kvalid', None) is not None:   # (11-08) no "previous step" right after a reset; stale margins cleared
        env.x_kvalid[ids] = False; env.x_kon[ids] = False; env.x_mdreq[ids] = 0; env.x_mdmean[ids] = 0


def side_freeze(env, r):
    """(11-24) extras.active_sides: the inactive side's residual actions are 0 (in place on r)."""
    if len(getattr(env, 'x_act_off', ())): r[:, env.x_act_off] = 0.
    return r


def side_mean(env, L):
    """mean over the active contact sides of a per-side list [right, left] of (N,) tensors."""
    return sum(L[sd] for sd in env.x_sd_on)/len(env.x_sd_on)


def arm_freeze(env, r):
    """(11-18 g) extras.arm_freeze = {from_s, ramp_s}: the arm residual (both arms) ramps to 0 over [from_s - ramp_s, from_s] and stays 0, so
    from from_s the arms execute the reference command alone (finger-only regrasp task: the reference arm is constant there). In place on r."""
    f = arm_freeze_w2(env)
    if f is None: return r
    r[:, env.x_arm] = r[:, env.x_arm]*f; return r


def arm_freeze_w2(env):
    """(11-20, user: "do not fully fix the wrist, some fine motion on the wrist is allowable") per-world, per-arm-column weight (N, n_arm) of the
    policy's arm output: max(arm_freeze_w, keep) on the columns named by arm_freeze.keep_prefix (default 'R_arm': right arm only), arm_freeze_w
    elsewhere. arm_freeze.keep (default 0 = the old full freeze) is the fraction of the arm residual that stays available after from_s
    (AR 0.1 rad x 0.25 = +-0.025 rad per joint, ~ +-7 mm / +-2 deg at the wrist)."""
    f = arm_freeze_w(env)
    if f is None: return None
    C = env.xcfg['arm_freeze']; keep = float(C.get('keep', 0.))
    if getattr(env, 'x_afz_keep', None) is None:
        pre = tuple(C.get('keep_prefix', ['R_arm'])) if not isinstance(C.get('keep_prefix'), str) else (C['keep_prefix'],)
        env.x_afz_keep = torch.as_tensor([keep if env.action_names[i].startswith(pre) else 0. for i in env.x_arm.tolist()], device=env.device)
    return torch.maximum(f[:, None], env.x_afz_keep[None])


def arm_freeze_w(env):
    """per-world weight of the policy's arm output under extras.arm_freeze: 1 before from_s - ramp_s, 0 from from_s on (None: no freeze)"""
    C = env.xcfg.get('arm_freeze')
    if not C: return None
    if getattr(env, 'x_afz', None) is None:
        t = torch.arange(env.nframes, device=env.device).float()*.01
        env.x_afz = ((float(C['from_s'])-t)/max(float(C.get('ramp_s', .5)), 1e-6)).clamp(0, 1)
    return env.x_afz[env.frame.clamp(max=env.nframes-1)]


def direct_arm_freeze(env, dc):
    """(11-19, user: "make sure that the arm and wrist keep static when grasping") direct-student worlds under extras.arm_freeze (unless
    arm_freeze.direct is false): the student's ARM command is blended (same ramp as the teacher's residual) into the reference arm command with
    zero residual (+ re-anchoring delta + frozen alignment servo = direct_label of a zero action), so from from_s the arm streams the reference
    alone, exactly as the teacher's arm does. The real runtime must do the same (ignore the arm outputs from from_s). Returns a new tensor."""
    C = env.xcfg.get('arm_freeze')
    if not C or not C.get('direct', True): return dc
    f = arm_freeze_w2(env)   # (11-20) with arm_freeze.keep: that fraction of the student's own arm command stays
    if not bool((f < 1).any()): return dc
    lab = direct_label(env, torch.zeros_like(dc)); dc = dc.clone(); ia = env.x_arm
    dc[:, ia] = f*dc[:, ia]+(1-f)*lab[:, ia]; return dc


def smooth_residual(env, r):
    al = env.xcfg['ema_alpha']
    if al is None: return r
    env.x_af = al*r+(1-al)*env.x_af; return env.x_af


def begin_step(env, rapp, base):
    """Called once per control step before the physics substeps: the residual actually applied this step and the demo command row."""
    env.x_rprev = env.x_rlast; env.x_rlast = rapp; env.x_base = base


def _arm_cap(env):
    """(12-02, user: "during the approach phase, the wrist joint should be limited under 1 rad/s") arm speed cap, rad/s: the scalar speed_cap, or with
    extras.wrist_speed_cap {rad_s, joints (default R_arm_j5-j7 = the active arm's forearm roll + wrist pitch / yaw), to_s (default 3.3 = the planner
    handoff)} a per-world (N, n_arm) tensor with the listed joints at rad_s while the episode frame < to_s. The same limiter for teacher- and
    student-driven worlds; deployable: the arm streamer applies it."""
    X = env.xcfg; wc = X.get('wrist_speed_cap')
    if not wc: return float(X['speed_cap'])
    W = getattr(env, 'x_wcap', None)
    if W is None:
        ia = env.x_arm.tolist(); names = wc.get('joints', ['R_arm_j5', 'R_arm_j6', 'R_arm_j7'])
        W = env.x_wcap = {'pos': torch.as_tensor([ia.index(env.action_names.index(n)) for n in names], device=env.device), 'k': int(round(float(wc.get('to_s', 3.3))/.01))}
        print('wrist speed cap: %s at %.2f rad/s before %.2f s (other arm joints %.2f rad/s)' % (names, float(wc['rad_s']), W['k']*.01, float(X['speed_cap'])), flush=True)
    cap = torch.full((env.num_envs, len(env.x_arm)), float(X['speed_cap']), device=env.device)
    cap[:, W['pos']] = torch.where((env.frame < W['k'])[:, None], torch.full_like(cap[:, W['pos']], float(wc['rad_s'])), cap[:, W['pos']])
    return cap


def _clampv(x, c):
    return x.clamp(-c, c) if not torch.is_tensor(c) else torch.maximum(torch.minimum(x, c), -c)


def arm_command(env, cmd):
    """Real-robot arm path (11-05): targets >= margin inside every arm joint limit, change <= speed_cap per second.
    cmd_hz None: updated every physics step. cmd_hz (e.g. 100): the real streamer -- target held for 1/cmd_hz s; the 50 Hz residual is
    upsampled linearly (previous -> current over the control step); the demo command is sampled at the tick (it already contains the demo's
    kv/kp qdot + tau_ff/kp); velocity feedforward added for the residual's slope only, capped at speed_cap."""
    X = env.xcfg
    if getattr(env, 'x_hold', None): cmd = cmd+env.x_hdelta
    if getattr(env, 'x_servo_app', None) is not None: cmd = cmd+env.x_servo_app   # (11-18 e) the teacher's alignment servo (0 for direct-student worlds)
    fcap = X.get('finger_speed_cap')
    if fcap:   # (12-02, user: "the gripping is a bit too fast and abrupt, could you slow down a bit?") finger command rate limit, rad/s per joint at every
        # physics step (the arm has speed_cap); the teacher closed the grasp at 12-13 rad/s right after the handoff (reference ~1 rad/s). The first
        # physics step of an episode starts from the command itself. Deployable: the same limiter in the hand command stream.
        fm = env.finger_mask; lim = float(fcap)*env.dt; prev = getattr(env, 'x_prev_fing', None)
        if prev is None: prev = cmd[:, fm].clone()
        fresh = (env.episode_length_buf == 0) & (getattr(env, 'x_sub', 0) == 0)
        prev = torch.where(fresh[:, None], cmd[:, fm], prev); cf = prev+(cmd[:, fm]-prev).clamp(-lim, lim); env.x_prev_fing = cf
        cmd = cmd.clone(); cmd[:, fm] = cf
    if not X['real_cmd']: return cmd
    ia = env.x_arm; hz = X.get('cmd_hz'); cap = _arm_cap(env)
    if not hz:
        ca = cmd[:, ia].clamp(env.x_alo, env.x_ahi); lim = cap*env.dt
        ca = env.x_prev_arm+_clampv(ca-env.x_prev_arm, lim); env.x_prev_arm = ca
        cmd = cmd.clone(); cmd[:, ia] = ca; return cmd
    hold = max(1, int(round(1./(hz*env.dt)))); s = env.x_sub
    if s % hold == 0:
        nt = max(1, env.substeps//hold); i = s//hold; dr = (env.x_rlast-env.x_rprev)[:, ia]
        q = cmd[:, ia]-dr*(1.-(i+1)/nt)
        # the demo command already carries its own feedforward (stage: ctrl = q + kv/kp qdot + tau_ff/kp), so sampling it at the tick IS the
        # streamed (q, qdot, tau) command; only the residual gets the velocity feedforward (its 50 Hz slope)
        v = dr/(env.substeps*env.dt)
        q = q.clamp(env.x_alo, env.x_ahi); lim = cap*hold*env.dt
        q = env.x_prev_arm+_clampv(q-env.x_prev_arm, lim); env.x_prev_arm = q; env.x_tickq = q
        v = _clampv(v, cap)
        if getattr(env, 'x_dmask', None) is not None: v = torch.where(env.x_dmask[:, None], torch.zeros_like(v), v)   # (11-18) direct student
        env.x_tick = q+env.x_ffr*v if X['vel_ff'] else q
        # (11-06 round 3) the sim actuator is position-only, so the velocity feed-forward lands in the position target: clamp AFTER adding it,
        # so the commanded target itself keeps >= margin_rad from every arm limit (round 1/2: clamp(q) + ff reached 5.24 deg < 5.73 deg)
        if X.get('clamp_after_ff'): env.x_tick = env.x_tick.clamp(env.x_alo, env.x_ahi)
        if getattr(env, 'x_lag', None) is not None: env.x_tick = arm_lag_step(env, env.x_tick, hold*env.dt).clamp(env.x_alo, env.x_ahi)
    cmd = cmd.clone(); cmd[:, ia] = env.x_tick; return cmd


def contacts(env, alpha=None, rest_plunger=False, excl=None):
    """Hand-link contacts on their own side's object with normal force > alpha (default force_alpha) x object weight: per link (N, L) mask and
    force-weighted mean contact point in the object frame, plus the raw contacts (normal, position, world, side).
    rest_plunger (11-08): points on the plunger are taken with the plunger stroke undone (on the plunger as if at rest), so pressing the plunger
    does not count as the thumb moving relative to the other fingers.
    excl (12-10): (link mask (L,), geom mask (ngeom,)) bool tensors: contacts of a masked link with a masked object geom are ignored (the fingertips
    on the pipette hook: the user's rule that every fingertip must touch the body or the plunger, the hook alone does not count)."""
    n = int(env.nacon.reshape(-1)[0]); N = env.num_envs; L = env.x_L; dev = env.device
    cur = torch.zeros(N, L, dtype=torch.bool, device=dev); pts = torch.zeros(N, L, 3, device=dev); wsum = torch.zeros(N, L, device=dev)
    empty = (cur, pts, (torch.zeros(0, 3, device=dev), torch.zeros(0, 3, device=dev), torch.zeros(0, dtype=torch.long, device=dev), torch.zeros(0, dtype=torch.long, device=dev)))
    if n == 0: return empty
    g = env.x_cgeom[:n].long(); w = env.x_cworld[:n].long(); f = env.x_force[w, env.x_cefc[:n, 0].long()]
    l0, l1 = env.x_gl[g[:, 0]], env.x_gl[g[:, 1]]; s0, s1 = env.x_gs[g[:, 0]], env.x_gs[g[:, 1]]
    link = torch.where(l0 >= 0, l0, l1); side = torch.where(l0 >= 0, s1, s0); sgn = torch.where(l0 >= 0, 1., -1.)
    ok = (link >= 0) & (side >= 0); ok = ok & (env.x_lside[link.clamp_min(0)] == side)
    if excl is not None: ok = ok & ~(excl[0][link.clamp_min(0)] & excl[1][torch.where(l0 >= 0, g[:, 1], g[:, 0])])
    thr = (env.xcfg['force_alpha'] if alpha is None else alpha)*env.x_mass*9.81; ok = ok & (f > thr[side.clamp_min(0)])
    if not ok.any(): return empty
    og = torch.where(l0 >= 0, g[:, 1], g[:, 0])[ok]                    # the object-side geom of each contact
    w, link, side, f, sgn = w[ok], link[ok], side[ok], f[ok], sgn[ok]
    pos = env.x_cpos[:n][ok]; nrm = env.x_cframe[:n][ok][:, 0]*sgn[:, None]
    cur.index_put_((w, link), torch.ones_like(w, dtype=torch.bool))
    ob = env.x_objb[side]; Rw = env.xmat[w, ob]; po = env.xpos[w, ob]; rel = pos-po
    if rest_plunger and getattr(env, 'x_plb', -1) >= 0:
        onp = (env.x_gb[og] == env.x_plb)[:, None]; ax = env.xmat[w, env.x_plb]@env.x_plax      # slide axis in the world (the slide does not rotate the body)
        rel = rel-torch.where(onp, ax*(env.qpos[w, env.x_plq]-env.x_plq0)[:, None], torch.zeros_like(rel))
    loc = (rel[:, None]@Rw)[:, 0]
    flat = w*L+link; pts.view(-1, 3).index_add_(0, flat, loc*f[:, None]); wsum.view(-1).index_add_(0, flat, f)
    return cur, pts/wsum.clamp_min(1e-9)[..., None], (nrm, pos, w, side)


def contact_temporal(env, cur, k=None):
    """(11-08, user) Reference-free contact stability between consecutive control steps, from the policy's own contacts (no demo labels).
    State per link: in contact when cur (force > force_alpha x weight), and stays in contact until the force drops below keep_hysteresis x that
    (so a light touch hovering at the threshold is not counted as on / off chatter). Penalties (N,), each the mean of the two hands, 0 on the first
    step after a reset:
      contact_keep  -- fraction of the previous step's contacts that are lost now (events: a deliberate release costs one step, chatter every flip);
      contact_drift -- mean |d_ij(t) - d_ij(t-1)| over pairs of links in contact at both steps (object-frame points, plunger stroke undone),
                       / drift_mm (1 = 1 mm per step), capped at 5: the grasp shape on the object should not change;
      contact_slip  -- mean |p_i(t) - p_i(t-1)| of each such link's point on the object / slip_mm, capped at 5: catches the whole grasp sliding
                       along the object (pairwise distances do not change then).
    A link that is not in contact costs nothing, so these never reward touching more; pair them with a term that does (tracking, wrench_margin).
    temporal_off_gates: names of reference.npz gates (frame k) during which all three are 0 (the state is still updated)."""
    X = env.xcfg; z = torch.zeros(env.num_envs, device=env.device)
    lo, pts, _ = contacts(env, alpha=X['force_alpha']*X['keep_hysteresis'], rest_plunger=True)
    prev, pprev, valid = env.x_kon, env.x_kpts, env.x_kvalid
    if X['temporal_off_gates'] and k is not None:
        if getattr(env, 'x_tgate', None) is None:
            ref = np.load(env.task/'reference.npz'); miss = [g_ for g_ in X['temporal_off_gates'] if g_ not in ref.files]
            assert not miss, f'temporal_off_gates not in reference.npz: {miss}'
            env.x_tgate = torch.as_tensor(np.any([ref[g_].astype(bool) for g_ in X['temporal_off_gates']], 0), device=env.device)
        valid = valid & ~env.x_tgate[k]
    on = cur | (prev & lo)
    lost, drift, slip = [], [], []
    for sd in (0, 1):
        m_ = env.x_lside == sd
        lost.append(RW.contact_lost(prev[:, m_], lo[:, m_]))
        drift.append(RW.contact_graph(pts[:, m_], on[:, m_], pprev[:, m_], prev[:, m_])[0])
        slip.append(RW.contact_slip(pts[:, m_], on[:, m_], pprev[:, m_], prev[:, m_]))
    out = {'contact_keep': side_mean(env, lost), 'contact_drift': (side_mean(env, drift)*1e3/X['drift_mm']).clamp(max=5.),
           'contact_slip': (side_mean(env, slip)*1e3/X['slip_mm']).clamp(max=5.)}
    out = {n_: torch.where(valid, torch.nan_to_num(t, 0., 0., 0.), z) for n_, t in out.items()}
    env.x_kon, env.x_kpts, env.x_kvalid = on, pts, torch.ones_like(env.x_kvalid)
    return out


def margin_term(env, k, nrm, pos, cw, cside):
    """(11-08) Task-wrench margin penalty (N,) in [0, 1): mean over the hands of tanh(d_mean / margin_rho), d_mean = RW.wrench_margin's mean
    distance (N) of the required wrench +- margin_rho on each wrench axis from what the current contacts can supply (forces <= margin_fmax in
    friction cones). 0 = holds the required wrench (gravity + the reference object's inertia) with margin_rho to spare in every axis. Solved every
    margin_every control steps, held in between. Gated by the reference holding phase (object in hand) when margin_gate."""
    X = env.xcfg; N = env.num_envs; dev = env.device
    if env.x_mstep % max(1, int(X['margin_every'])) == 0:
        wq = env.x_cref['u'][k]*env.x_cref['wn'][k][..., None]           # (N, 2, 6) required wrench [m (a - g); I alpha / L] of the reference
        for sd in env.x_sd_on:
            sel = cside == sd; ns = int(sel.sum())
            dr, dm = RW.wrench_margin(nrm[sel], pos[sel], env.x_xipos[:, env.x_objb[sd]], wq[:, sd], torch.full((ns,), float(X['margin_mu']), device=dev), cw[sel], N,
                                      X['torque_length'], float(X['margin_fmax']), float(X['margin_rho']), int(X['margin_iters']))
            env.x_mdreq[:, sd] = torch.nan_to_num(dr, 0., 0., 0.); env.x_mdmean[:, sd] = torch.nan_to_num(dm, 0., 0., 0.)
    env.x_mstep += 1
    if X['margin_gate']:
        if env.x_mgate is None:
            ref = np.load(env.task/'reference.npz'); F = len(env.x_cref['u'])
            env.x_mgate = torch.as_tensor(np.stack([ref['gate_pipette_held'] if 'gate_pipette_held' in ref.files else np.ones(F),
                                                    ref['gate_tube_held'] if 'gate_tube_held' in ref.files else np.ones(F)], 1).astype(np.float32), device=dev)
        gate = env.x_mgate[k]
    else: gate = torch.ones(N, 2, device=dev)
    pen = (gate*torch.tanh(env.x_mdmean/float(X['margin_rho'])))[:, env.x_sd_on].mean(1)
    return pen, {'_margin_req_pipette_N': env.x_mdreq[:, 0], '_margin_req_tube_N': env.x_mdreq[:, 1],
                 '_margin_mean_pipette_N': env.x_mdmean[:, 0], '_margin_mean_tube_N': env.x_mdmean[:, 1]}


def reward(env, r, k):
    """Extra reward (N,) and info. Positive kernels added, penalties subtracted (weights from the config)."""
    X = env.xcfg; Wt = X['w']; N = env.num_envs; dev = env.device; terms, pen = {}, {}
    temporal = any(Wt[n_] > 0 for n_ in ('contact_keep', 'contact_drift', 'contact_slip'))
    margin = Wt['wrench_margin'] > 0 or X['log_margin']
    if env.x_cref is not None and (Wt['contact_set'] > 0 or Wt['contact_graph'] > 0 or Wt['wrench_support'] > 0 or X['log'] or temporal or margin):
        cur, pts, (nrm, pos, cw, cside) = contacts(env); ref = env.x_cref['mask'][k]; pref = env.x_cref['pts'][k]
        if temporal or X['log']: pen.update(contact_temporal(env, cur, k))                     # (11-08) reference-free contact stability
        if margin: pen['wrench_margin'], mi_ = margin_term(env, k, nrm, pos, cw, cside); terms.update(mi_)
        miss, unint, err = [], [], []
        for sd in (0, 1):
            msk = env.x_lside == sd; mi, un = RW.contact_set(cur[:, msk], ref[:, msk]); miss.append(mi); unint.append(un)
            e, _ = RW.contact_graph(pts[:, msk], cur[:, msk], pref[:, msk], ref[:, msk]); err.append(e)
        pen['contact_set'] = side_mean(env, miss)+sum(unint[sd] for sd in env.x_sd_on).clamp(max=6)/6
        terms['contact_graph'] = torch.exp(-(side_mean(env, err)*1e3)/X['sigma_graph_mm'])
        u = env.x_cref['u'][k]; sup = []
        for sd in (0, 1):
            sel = cside == sd; com = env.x_xipos[:, env.x_objb[sd]]
            sup.append(RW.cone_support(nrm[sel], pos[sel], com, u[:, sd], torch.full((int(sel.sum()),), 1.5, device=dev), cw[sel], N, X['torque_length']))
        terms['wrench_support'] = torch.tanh(side_mean(env, sup))
        terms['_missed_contact'] = side_mean(env, miss)
    if env.x_cref is not None and 'fing_on' not in env.x_cref:   # (11-24) the active sides' finger actuators of the contact reference
        fa0_ = env.x_cref['fing_acts']; ok_ = torch.isin(fa0_, env.x_act_on); env.x_cref['fing_on'] = ok_; env.x_cref['fing_acts_on'] = fa0_[ok_]
    fa_ = env.x_cref['fing_acts_on'] if env.x_cref is not None else None
    qf = env.qpos[:, env.aq][:, fa_] if env.x_cref is not None else None
    if qf is not None:
        if env.x_q1 is None: env.x_q1 = env.qpos[:, env.aq].clone(); env.x_q2 = env.x_q1.clone()
        q1f, q2f = env.x_q1[:, fa_], env.x_q2[:, fa_]; fr_ = env.x_cref['free'][k]
        if fr_.shape[-1] == len(env.x_cref['fing_on']): fr_ = fr_[..., env.x_cref['fing_on']]
        pf = RW.free_finger_acc(qf, q1f, q2f, fr_, env.frame_step*.01)
        pen['free_finger_acc'] = torch.where(env.episode_length_buf <= 2, torch.zeros_like(pf), pf)/1e4
        if getattr(env, 'x_q3', None) is None: env.x_q3 = env.x_q2.clone()
        q3f = env.x_q3[:, fa_]; jk = ((qf-3*q1f+3*q2f-q3f)**2).mean(1)/1e-4   # third difference per control step, normalised: 1 = 0.01 rad (0.57 deg) jitter
        pen['finger_jerk'] = torch.where(env.episode_length_buf <= 3, torch.zeros_like(jk), jk)
        if X['w'].get('finger_band', 0.) > 0:   # (11-06, round 2) causal ~3-10 Hz band (MA 2 steps - MA 8 steps at 50 Hz) of EVERY finger joint, latched ones included
            hb = getattr(env, 'x_fhist', None); qfb = qf
            if X.get('band_on_deviation'):   # (11-06 round 3) on q - q_ref: the plain-q band also charged the INTENDED motion (MA2 - MA8 ~ v x 0.06 s)
                qfb = qf-env.qpos_ref[k][:, env.aq][:, fa_]
            if hb is None or hb.shape[1] != qfb.shape[0]: hb = env.x_fhist = qfb[None].repeat(8, 1, 1)
            hb = env.x_fhist = torch.cat([hb[1:], qfb[None]], 0); bp = hb[-2:].mean(0)-hb.mean(0)
            pen['finger_band'] = torch.where(env.episode_length_buf <= 8, torch.zeros(qf.shape[0], device=qf.device), (bp**2).mean(1)/1e-4)   # 1 = 0.01 rad (0.57 deg) band amplitude
        env.x_q3 = env.x_q2.clone(); env.x_q2 = env.x_q1.clone(); env.x_q1 = env.qpos[:, env.aq].clone()
    if qf is not None:
        # (11-06) right thumb prior: squared deviation of the four right thumb joints from the reference at this frame (the reference carries the
        # natural start / relaxed end poses), and an arm posture prior (arm joints vs the reference), both mean squared rad
        qa_all = env.qpos[:, env.aq]; qr = env.q_ref_all[k] if hasattr(env, 'q_ref_all') else None
        if qr is None:
            env.q_ref_all = env.qpos_ref[:, env.aq]; qr = env.q_ref_all[k]
        if not hasattr(env, 'x_thumb_r'):
            env.x_thumb_r = torch.as_tensor([i for i, nm in enumerate(env.action_names) if nm.startswith('r_thumb')], device=dev)
        pen['thumb_prior'] = ((qa_all[:, env.x_thumb_r]-qr[:, env.x_thumb_r])**2).mean(1)
        ia_ = env.x_arm[env.x_arm_on]; pen['posture'] = ((qa_all[:, ia_]-qr[:, ia_])**2).mean(1)
    if Wt.get('finger_still', 0.) > 0:   # (11-06 round 3, user: fingers must not move when nothing calls for it; all 40 finger joints, both hands)
        if not hasattr(env, 'x_fdof'):
            mm = env.mjm; on_ = set(env.x_act_on.tolist()); fd_ = [i for i in range(mm.nu) if mm.joint(int(mm.actuator_trnid[i, 0])).name.startswith(('l_', 'r_')) and i in on_]
            env.x_fdof = torch.as_tensor([int(mm.jnt_dofadr[mm.actuator_trnid[i, 0]]) for i in fd_], device=dev)
        vr = env.qvel_ref[k][:, env.x_fdof]; v_ = env.qvel[:, env.x_fdof]; still = torch.exp(-(vr/.05)**2)   # 1 where the reference finger is still (|qdot_ref| << 0.05 rad/s)
        pen['finger_still'] = (still*(v_/.1)**2).sum(1)/still.sum(1).clamp_min(1.)                    # 1 = 0.1 rad/s (5.7 deg/s) RMS while the reference is still
    if Wt.get('pipette_seat', 0.) > 0:   # (11-06 round 3, teacher-only privileged) pipette pose vs its (holder-adjusted) reference from 1 s before it is back in the stand to 1.5 s after (finger opening)
        if not hasattr(env, 'x_pseat'):
            g_ = np.load(env.task/'reference.npz')['gate_pipette_in_stand'].astype(bool); st_ = np.flatnonzero(np.diff(np.r_[0, g_.astype(int)]) == 1)
            w_ = np.zeros(len(g_), bool)
            if len(st_) > 1: w_[max(0, st_[1]-100):min(len(g_), st_[1]+150)] = True
            env.x_pseat = torch.as_tensor(w_, device=dev)
        _, Op_ = env._poses('right'); Opr_ = ref_o(env, 'right', k)
        pe_ = (Op_[:, :3, 3]-Opr_[:, :3, 3]).norm(dim=-1); te_ = torch.arccos((Op_[:, :3, 2]*Opr_[:, :3, 2]).sum(-1).clamp(-1, 1))
        pen['pipette_seat'] = torch.where(env.x_pseat[k], ((pe_/.005)**2+(te_/.05)**2).clamp(max=50.), torch.zeros_like(pe_))   # 1 = 5 mm or 2.9 deg
    if Wt.get('arm_band', 0.) > 0:   # (11-06 round 3) causal ~3-10 Hz band (MA 2 - MA 8 control steps) of the 14 arm joints: damps DR-gain ringing (zeta down to 0.37 drawn)
        ia_ = env.x_arm[env.x_arm_on]; qa_b = env.qpos[:, env.aq][:, ia_]-env.qpos_ref[k][:, env.aq][:, ia_]; hb = getattr(env, 'x_ahist', None)   # deviation from the reference (smoke 11-06: on q it was ~53 from the intended arm speed alone)
        if hb is None or hb.shape[1] != qa_b.shape[0]: hb = qa_b[None].repeat(8, 1, 1)
        hb = env.x_ahist = torch.cat([hb[1:], qa_b[None]], 0); bpa = hb[-2:].mean(0)-hb.mean(0)
        pen['arm_band'] = torch.where(env.episode_length_buf <= 8, torch.zeros(qa_b.shape[0], device=dev), (bpa**2).mean(1)/4e-6)   # 1 = 0.002 rad (~1 mm at the wrist)
    if Wt.get('tube_tilt', 0.) > 0 and 'left' in env.x_sides:   # (11-06 round 3) tube axis tilt in the LEFT hand vs the reference in-hand pose, while the reference holds it
        if not hasattr(env, 'x_tube_held'): env.x_tube_held = torch.as_tensor(np.load(env.task/'reference.npz')['gate_tube_held'].astype(bool), device=dev)
        Wl, Ol = env._poses('left'); loc = torch.linalg.inv(Wl)@Ol; rz = env.rel_ref['left'][k][:, :3, 2]
        tilt = torch.arccos((loc[:, :3, 2]*rz).sum(-1).clamp(-1, 1))   # rad; seat misses were ~8 deg in hand -> jam ~5 mm high
        pen['tube_tilt'] = torch.where(env.x_tube_held[k], (tilt/.05)**2, torch.zeros_like(tilt))   # 1 = 0.05 rad (2.9 deg)
        terms['_tube_tilt_deg'] = torch.rad2deg(tilt)
    if getattr(env, 'x_tip', None) is not None:   # (11-12) pipette tip / axis in the TUBE frame vs the reference's, gated approach .. extraction end
        rel, ax = tip_state(env); T = env.x_tip; c = T['cfg']; g = T['gate'][k]; e = rel-T['ref'][k]; lat = e[:, :2].norm(dim=-1)
        dd = torch.sqrt(lat**2+(.5*e[:, 2])**2); ang = torch.arccos((ax*T['ax'][k]).sum(-1).clamp(-1, 1))
        kern = (.5*torch.exp(-(dd/(c['sigma_coarse_mm']*1e-3))**2)+.5*torch.exp(-(dd/(c['sigma_fine_mm']*1e-3))**2))*torch.exp(-(ang/math.radians(c['sigma_ang_deg']))**2)
        terms['tip_align'] = torch.where(g, kern, torch.zeros_like(kern))
        terms['_tip_lat_mm_gated'] = torch.where(g, lat*1e3, torch.zeros_like(lat)); terms['_tip_gate'] = g.float()
        inb = (rel[:, :2].norm(dim=-1) < .0129-.0018) & (rel[:, 2] < .0638-.005); terms['_tip_in_bore_ref_in'] = (T['inref'][k] & inb).float()
    ifc = X.get('inhand_fine')
    if ifc and Wt.get('inhand_fine', 0.) > 0:   # (11-15, pickup) FINE in-hand pose term: the object term exp(-(axis err / 4 cm)^2) is flat below
        # ~1 cm (a 1 cm error costs 6 %), so nothing drives the final grip from ~7 mm to a few mm. Mean error of the 6 axis points (+-5 cm) of the
        # RIGHT object in the wrist frame vs the reference, kernel exp(-(err / sigma)^2), gated to reference times >= from_s (in-hand adjustment + hold)
        if not hasattr(env, 'x_ifg'): env.x_ifg = torch.as_tensor(np.asarray(env.times) >= float(ifc.get('from_s', 0.)), device=dev)
        W_, O_ = env._poses('right'); loc_ = torch.linalg.inv(W_)@O_
        e_ = (env.axis@loc_[:, :3, :3].transpose(1, 2)+loc_[:, None, :3, 3]-env.rel_axis_ref['right'][k]).norm(dim=-1).mean(1)
        kern_ = mix_kern(env, e_, ifc.get('sigma_mm', 6.), 1e-3)   # (11-15) a list = mixture of kernels (fine part ramped in: fine_ramp)
        g_ = env.x_ifg[k]; terms['inhand_fine'] = torch.where(g_, kern_, torch.zeros_like(e_))
        terms['_inhand_axis_mm'] = torch.where(g_, e_*1e3, torch.zeros_like(e_))
        if Wt.get('inhand_axial', 0.) > 0:   # (11-15, pickup v7b) the pipette's offset ALONG ITS OWN AXIS in the hand vs the reference (the v7 teacher held it ~5 mm
            # higher than the reference: the hook ~5 mm above the index finger instead of resting on it); kernel exp(-(e / axial_sigma)^2) from axial_from_s
            if not hasattr(env, 'x_iag'): env.x_iag = torch.as_tensor(np.asarray(env.times) >= float(ifc.get('axial_from_s', ifc.get('from_s', 0.))), device=dev)
            rr_ = env.rel_ref['right'][k]; ea_ = ((loc_[:, :3, 3]-rr_[:, :3, 3])*rr_[:, :3, 2]).sum(-1).abs()
            terms['inhand_axial'] = torch.where(env.x_iag[k], mix_kern(env, ea_, ifc.get('axial_sigma_mm', 3.), 1e-3), torch.zeros_like(ea_))
            terms['_inhand_axial_mm'] = torch.where(env.x_iag[k], ea_*1e3, torch.zeros_like(ea_))
        if Wt.get('inhand_radial', 0.) > 0 or Wt.get('inhand_spin', 0.) > 0:   # (11-17, pickup v10b) the v10 teacher holds the pipette ~13 mm off the palm
            # (sideways, in the plane normal to its axis) and ~12 deg short in spin about its own axis. The axis-point terms cannot see the spin at all.
            # radial: the pipette frame's offset normal to the reference axis; spin: the angle about the reference axis between the pipette x axes
            # (projected onto the plane normal to that axis); kernels exp(-(e / sigma)^2) (lists = mixtures) from radial_from_s
            if not hasattr(env, 'x_irg'): env.x_irg = torch.as_tensor(np.asarray(env.times) >= float(ifc.get('radial_from_s', ifc.get('axial_from_s', ifc.get('from_s', 0.)))), device=dev)
            rr_ = env.rel_ref['right'][k]; az_ = rr_[:, :3, 2]; d_ = loc_[:, :3, 3]-rr_[:, :3, 3]
            er_ = (d_-(d_*az_).sum(-1, keepdim=True)*az_).norm(dim=-1)
            xa_ = loc_[:, :3, 0]-(loc_[:, :3, 0]*az_).sum(-1, keepdim=True)*az_; xr_ = rr_[:, :3, 0]-(rr_[:, :3, 0]*az_).sum(-1, keepdim=True)*az_
            es_ = torch.arccos(((xa_*xr_).sum(-1)/(xa_.norm(dim=-1)*xr_.norm(dim=-1)).clamp(min=1e-6)).clamp(-1, 1)); g2_ = env.x_irg[k]
            if Wt.get('inhand_radial', 0.) > 0: terms['inhand_radial'] = torch.where(g2_, mix_kern(env, er_, ifc.get('radial_sigma_mm', [3., 10.]), 1e-3), torch.zeros_like(er_))
            if Wt.get('inhand_spin', 0.) > 0: terms['inhand_spin'] = torch.where(g2_, mix_kern(env, es_, ifc.get('spin_sigma_deg', [5., 15.]), math.pi/180.), torch.zeros_like(es_))
            terms['_inhand_radial_mm'] = torch.where(g2_, er_*1e3, torch.zeros_like(er_)); terms['_inhand_spin_deg'] = torch.where(g2_, torch.rad2deg(es_), torch.zeros_like(es_))
    upc = X.get('pip_upright')
    if upc and Wt.get('pip_upright', 0.) > 0:   # (11-15, pickup) pipette axis vs its reference axis in the world (the tilt failures), from from_s on
        if not hasattr(env, 'x_upg'):   # (11-26) optional to_s: the left take-4 reference ends ~23 deg tilted while the goal wants it upright
            tt_ = np.asarray(env.times); env.x_upg = torch.as_tensor((tt_ >= float(upc.get('from_s', 0.))) & (tt_ < float(upc.get('to_s') or np.inf)), device=dev)
        _, Ou_ = env._poses('right'); Our_ = ref_o(env, 'right', k); au_ = torch.arccos((Ou_[:, :3, 2]*Our_[:, :3, 2]).sum(-1).clamp(-1, 1))
        terms['pip_upright'] = torch.where(env.x_upg[k], mix_kern(env, au_, upc.get('sigma_deg', 5.), math.pi/180.), torch.zeros_like(au_))
        terms['_pip_axis_err_deg'] = torch.where(env.x_upg[k], torch.rad2deg(au_), torch.zeros_like(au_))
    if float(Wt.get('min_contacts', 0.)) > 0 and env.x_cref is not None:   # (11-17, user: less in-air time in the regrasp) per missing link while fewer than
        mc_ = X.get('min_contacts_cfg', {}) or {}                          # `links` right-hand links press on the pipette (force > force_alpha x weight)
        if getattr(env, 'x_mcwin', None) is None:
            t_ = np.asarray(env.times); env.x_mcwin = torch.as_tensor((t_ >= float(mc_.get('from_s', 4.2))) & (t_ <= float(mc_.get('to_s', 7.0))), device=dev)
        cur_ = contacts(env)[0]; nl_ = (cur_ & (env.x_lside == 0)[None]).sum(1)
        pen['min_contacts'] = torch.where(env.x_mcwin[k], (int(mc_.get('links', 2))-nl_).clamp(min=0).float(), torch.zeros(N, device=dev))
        terms['_links_on_pipette'] = torch.where(env.x_mcwin[k], nl_.float(), torch.zeros(N, device=dev))
    if float(Wt.get('finger_contacts', 0.)) > 0 and env.x_cref is not None:   # (11-20 d, user: "each finger should be encouraged to make more contacts")
        fcc_ = X.get('finger_contacts_cfg', {}) or {}                       # reward = fraction of the 5 right-hand fingers with >= 1 link pressing on the
        if getattr(env, 'x_fcwin', None) is None:                          # pipette (force > force_alpha x weight), in [from_s, to_s] (reference time)
            t_ = np.asarray(env.times); env.x_fcwin = torch.as_tensor((t_ >= float(fcc_.get('from_s', 6.5))) & (t_ <= float(fcc_.get('to_s', 1e9))), device=dev)
            env.x_fcmap = torch.stack([torch.as_tensor([n_.startswith(f'right_{f_}_') for n_ in env.x_link_names], device=dev) for f_ in ('thumb', 'index_finger', 'middle_finger', 'ring_finger', 'pinky')]).float()
        on_ = ((contacts(env)[0].float()@env.x_fcmap.T) > 0).float()
        terms['finger_contacts'] = torch.where(env.x_fcwin[k], on_.mean(1), torch.zeros(N, device=dev))
        terms['_fingers_on_pipette'] = torch.where(env.x_fcwin[k], on_.sum(1), torch.zeros(N, device=dev))
    fpc = X.get('final_pose')
    if fpc and (float(Wt.get('final_pose', 0.)) > 0 or float(Wt.get('final_pose_end', 0.)) > 0 or X['log']):
        # (11-23, user: "add a huge final reward to the final holding pose" = the real-robot grip csv) the 20 right-finger joints vs the grip csv
        # (column fpc.column, default real_reached_rad): kernel exp(-(mean |q - q_grip| / sigma_rad)^2), only while the pipette is held (its origin
        # within held_dist_m of the wrist). final_pose: dense, weight ramping 0 -> 1 over [from_s, from_s + ramp_s] (reference time);
        # final_pose_end: the same kernel once, on the episode's last step (reference end reached)
        if getattr(env, 'x_fp', None) is None:
            import csv as _csv
            p_ = Path(fpc['csv']); p_ = p_ if p_.is_absolute() else Path(__file__).resolve().parents[1]/p_
            rows_ = {r_['joint']: float(r_[fpc.get('column', 'real_reached_rad')]) for r_ in _csv.DictReader(open(p_))}
            ai_ = [i for i, n_ in enumerate(env.action_names) if n_ in rows_]; assert len(ai_) == len(rows_), f'grip csv joints not all actuated: {set(rows_)-set(env.action_names)}'
            t_ = torch.as_tensor(np.asarray(env.times), dtype=torch.float32, device=dev)
            env.x_fp = {'ai': torch.as_tensor(ai_, device=dev), 'q': torch.as_tensor([rows_[env.action_names[i]] for i in ai_], dtype=torch.float32, device=dev),
                        'w': ((t_-float(fpc['from_s']))/max(float(fpc.get('ramp_s', .5)), 1e-6)).clamp(0, 1)}
        e_ = (env.qpos[:, env.aq][:, env.x_fp['ai']]-env.x_fp['q']).abs().mean(1)
        Wf_, Of_ = env._poses('right'); held_ = ((Of_[:, :3, 3]-Wf_[:, :3, 3]).norm(dim=-1) < float(fpc.get('held_dist_m', .16))).float()
        if fpc.get('lift_min_m') is not None:   # (11-24) held also means lifted: origin >= its rest height + lift_min_m (a pipette dropped on the
            held_ = held_*(Of_[:, 2, 3] >= float(env.O_ref['right'][0][2, 3])+float(fpc['lift_min_m'])).float()   # table next to the hand earned the grip reward)
        sg_ = fpc.get('sigma_rad', .15); sg_ = sg_ if isinstance(sg_, (list, tuple)) else [sg_]   # a list = equal mixture (wide: gradient from far, narrow: precision)
        kern_ = sum(torch.exp(-(e_/float(x_))**2) for x_ in sg_)/len(sg_)*held_; wfp_ = env.x_fp['w'][k]
        if fpc.get('upright_sigma_deg') is not None:   # (11-24) the grip counts only with the pipette upright: x kernel of its tilt from vertical
            terms['_final_pose_tilt_deg'] = torch.rad2deg(torch.arccos(Of_[:, 2, 2].clamp(-1, 1)))
            kern_ = kern_*mix_kern(env, torch.arccos(Of_[:, 2, 2].clamp(-1, 1)), fpc['upright_sigma_deg'], math.pi/180.)
        terms['final_pose'] = wfp_*kern_
        terms['final_pose_end'] = torch.where(env.frame >= env.nframes-1, kern_, torch.zeros_like(kern_))
        terms['_final_pose_err_deg'] = torch.where(wfp_ > 0, torch.rad2deg(e_), torch.zeros_like(e_))
    gc_ = X.get('goal')
    if gc_ and float(Wt.get('goal', 0.)) > 0:
        # (11-25, user: "for AMP, make the goal reward w^G the final optimal holding position of hand and pipette"; picked: in-hand pose + upright,
        # every step with gates, replacing final_pose / final_pose_end / pip_upright) r^G in [0, 1] every step = weighted mean (goal.parts) of
        #   inhand   pipette pose in the right-wrist frame vs the reference's LAST frame: 0.5 position kernel + 0.5 rotation (geodesic) kernel;
        #            ungated (the reach / grasp guide: ~0 while the pipette is on the table away from the hand)
        #   upright  pipette tilt from vertical (world), only while held + lifted
        #   grip     the 20 right finger joints vs the grip csv (as final_pose), mean |dq|, only while held + lifted
        # held = pipette origin within held_dist_m of the wrist; lifted = >= lift_min_m above its rest height. Kernels: mix_kern mixtures (wide sigma =
        # gradient from far, e.g. at the 45 deg tilt where g1e settled; narrow = precision).
        if getattr(env, 'x_goal', None) is None:
            tp_ = gc_.get('target')
            if tp_:   # (11-26, user: "put the final pose as v15, and final pose target in AMP to be both hand pose and pipette relative position to
                #  the hand") a final holding pose from tracker/glove_final_target.py: rel (pipette in the right-wrist frame), q (+ names, right
                #  fingers), W (right-wrist pose in the world). Replaces the reference-last-frame in-hand target and the csv fingers, adds 'wrist'.
                p_ = Path(tp_); p_ = p_ if p_.is_absolute() else Path(__file__).resolve().parents[1]/p_; z_ = np.load(p_)
                qn_ = {str(n_): float(v_) for n_, v_ in zip(z_['names'], z_['q'])}
                ai_ = [i for i, n_ in enumerate(env.action_names) if n_ in qn_]; assert len(ai_) == len(qn_), f'goal target joints not all actuated: {set(qn_)-set(env.action_names)}'
                env.x_goal = {'ai': torch.as_tensor(ai_, device=dev), 'q': torch.as_tensor([qn_[env.action_names[i]] for i in ai_], dtype=torch.float32, device=dev),
                              'T': torch.as_tensor(z_['rel'], dtype=torch.float32, device=dev), 'W': torch.as_tensor(z_['W'], dtype=torch.float32, device=dev),
                              'z0': float(env.O_ref['right'][0][2, 3])}
                if any(float((gc_.get('parts') or {}).get(n_, 0.)) > 0 for n_ in ('tips', 'cgraph', 'touch')):
                    assert 'qpos' in z_.files, 'goal parts tips / cgraph / touch need the target qpos'; goal_graph_init(env, np.asarray(z_['qpos'], dtype=np.float64))
                if float((gc_.get('parts') or {}).get('touch', 0.)) > 0:   # (12-01) the target's contact links as indices of the per-link contact mask (contacts(env))
                    assert getattr(env, 'x_link_names', None) is not None, 'goal part touch needs the contact links (task contact_ref)'
                    miss_ = [n_ for n_ in env.x_goal['cg_names'] if n_ not in env.x_link_names]; assert not miss_, f'touch: target links without a contact slot {miss_}'
                    env.x_goal['touch_ids'] = torch.as_tensor([env.x_link_names.index(n_) for n_ in env.x_goal['cg_names']], device=dev)
                    print('goal touch:', len(env.x_goal['cg_names']), 'target links must press on the pipette (normal force > force_alpha x its weight)', flush=True)
                if float((gc_.get('parts') or {}).get('imesh', 0.)) > 0:
                    assert 'qpos' in z_.files, 'goal part imesh needs the target qpos'; imesh_init(env, np.asarray(z_['qpos'], dtype=np.float64), gc_)
            else:
                import csv as _csv
                p_ = Path(gc_['csv']); p_ = p_ if p_.is_absolute() else Path(__file__).resolve().parents[1]/p_
                rows_ = {r_['joint']: float(r_[gc_.get('column', 'real_reached_rad')]) for r_ in _csv.DictReader(open(p_))}
                ai_ = [i for i, n_ in enumerate(env.action_names) if n_ in rows_]; assert len(ai_) == len(rows_), f'grip csv joints not all actuated: {set(rows_)-set(env.action_names)}'
                env.x_goal = {'ai': torch.as_tensor(ai_, device=dev), 'q': torch.as_tensor([rows_[env.action_names[i]] for i in ai_], dtype=torch.float32, device=dev),
                              'T': (torch.linalg.inv(env.W_ref['right'][-1])@env.O_ref['right'][-1]).float(), 'z0': float(env.O_ref['right'][0][2, 3])}
        Wg_, Og_ = env._poses('right'); Lg_ = torch.linalg.inv(Wg_)@Og_; G_ = env.x_goal['T']
        ep_ = (Lg_[:, :3, 3]-G_[:3, 3]).norm(dim=-1)
        er_ = torch.arccos(((torch.einsum('nij,ij->n', Lg_[:, :3, :3], G_[:3, :3])-1.)/2.).clamp(-1, 1))   # trace(G^T L)
        tl_ = torch.arccos(Og_[:, 2, 2].clamp(-1, 1)); eq_ = (env.qpos[:, env.aq][:, env.x_goal['ai']]-env.x_goal['q']).abs().mean(1)
        gt_ = (((Og_[:, :3, 3]-Wg_[:, :3, 3]).norm(dim=-1) < float(gc_.get('held_dist_m', .1))) & (Og_[:, 2, 3] >= env.x_goal['z0']+float(gc_.get('lift_min_m', .05)))).float()
        k_in = .5*(mix_kern(env, ep_, gc_.get('inhand_pos_sigma_mm', [10., 30.]), 1e-3)+mix_kern(env, er_, gc_.get('inhand_rot_sigma_deg', [15., 45.]), math.pi/180.))
        ung_ = set(gc_.get('ungated') or ())   # (11-28, user picked for the time-free run, stuck lifted 6 cm and horizontal: the wrist-pose and upright
        # parts every step, ungated, with wide kernels, so turning the hand / tilting the pipette up pays from the start)
        assert ung_ <= {'upright', 'wrist', 'grip', 'tips', 'cgraph', 'imesh', 'touch'}, ung_
        k_up = (1. if 'upright' in ung_ else gt_)*mix_kern(env, tl_, gc_.get('upright_sigma_deg', [10., 45.]), math.pi/180.)
        k_gr = (1. if 'grip' in ung_ else gt_)*mix_kern(env, eq_, gc_.get('grip_sigma_rad', [.12, .4]), 1.)
        pw_ = gc_.get('parts', {}) or {}; a_, b_, c_ = (float(pw_.get(n_, 1.)) for n_ in ('inhand', 'upright', 'grip'))
        k_wr = torch.zeros_like(k_gr); d_ = 0.
        if 'W' in env.x_goal:   # (11-26) hand pose = wrist pose in the world vs the target's W (+ the fingers = 'grip'), only while held + lifted
            Wt_ = env.x_goal['W']; ew_ = (Wg_[:, :3, 3]-Wt_[:3, 3]).norm(dim=-1)
            erw_ = torch.arccos(((torch.einsum('nij,ij->n', Wg_[:, :3, :3], Wt_[:3, :3])-1.)/2.).clamp(-1, 1))
            k_wr = (1. if 'wrist' in ung_ else gt_)*.5*(mix_kern(env, ew_, gc_.get('wrist_pos_sigma_mm', [20., 60.]), 1e-3)+mix_kern(env, erw_, gc_.get('wrist_rot_sigma_deg', [15., 45.]), math.pi/180.))
            d_ = float(pw_.get('wrist', 1.))
            terms['_goal_wrist'] = k_wr; terms['_goal_wrist_mm_gated'] = gt_*ew_*1e3; terms['_goal_wrist_deg_gated'] = gt_*torch.rad2deg(erw_)
        k_pl = torch.zeros_like(k_gr); e_ = float(pw_.get('place', 0.))
        if e_ > 0:   # (11-27, user picked for the time-free run, which never lifted: "an every-step, ungated reward on the pipette's world position vs where
            # mirrored v15 holds it (wrist target x in-hand target), with wide kernels 30 / 100 / 300 mm" -- the AMP paper's target-location kind of task reward)
            assert 'W' in env.x_goal, 'goal.parts.place needs goal.target (W)'
            if 'Opos' not in env.x_goal: env.x_goal['Opos'] = (env.x_goal['W']@env.x_goal['T'])[:3, 3]
            el_ = (Og_[:, :3, 3]-env.x_goal['Opos']).norm(dim=-1); k_pl = mix_kern(env, el_, gc_.get('place_pos_sigma_mm', [30., 100., 300.]), 1e-3)
            terms['_goal_place'] = k_pl; terms['_goal_place_mm'] = el_*1e3
        f_, g_ = float(pw_.get('tips', 0.)), float(pw_.get('cgraph', 0.)); k_tp = torch.zeros_like(k_gr); k_cg = torch.zeros_like(k_gr)
        if f_ > 0 or g_ > 0:   # (11-30, user: "replace the final goal term [finger joint pose] with the final pose graph of fingertips to the wrist in 6d
            # and contact points pose graph as well, this should apply all the time like the finger pose do"): see goal_graph_init. Gated as 'grip'.
            G2_ = env.x_goal
            if f_ > 0:   # tips: each fingertip body's 6D pose in the right-wrist frame vs the target's; per tip 0.5 pos + 0.5 rot kernel, mean over tips
                Rw_ = Wg_[:, None, :3, :3]; bp_ = env.xpos[:, G2_['tip_ids']]; bR_ = env.xmat[:, G2_['tip_ids']]
                pr_ = (Rw_.transpose(-1, -2)@(bp_-Wg_[:, None, :3, 3])[..., None])[..., 0]; Rr_ = Rw_.transpose(-1, -2)@bR_
                etp_ = (pr_-G2_['tip_p']).norm(dim=-1); etr_ = rot_angle_nd(Rr_, G2_['tip_R'])
                k_tp = (1. if 'tips' in ung_ else gt_)*(.5*(mix_kern(env, etp_, gc_.get('tips_pos_sigma_mm', [10., 30., 100.]), 1e-3)
                                                          +mix_kern(env, etr_, gc_.get('tips_rot_sigma_deg', [15., 45.]), math.pi/180.))).mean(1)
                terms['_goal_tips'] = k_tp; terms['_goal_tips_mm_gated'] = gt_*etp_.mean(1)*1e3; terms['_goal_tips_deg_gated'] = gt_*torch.rad2deg(etr_.mean(1))
            if g_ > 0:   # cgraph: each target contact point (fixed on its hand link) as a 6D frame (point + link orientation) in the PIPETTE frame vs the target's
                Ro_ = Og_[:, None, :3, :3]; lp_ = env.xpos[:, G2_['cg_ids']]; lR_ = env.xmat[:, G2_['cg_ids']]
                aw_ = lp_+(lR_@G2_['cg_a'][None, :, :, None])[..., 0]
                pa_ = (Ro_.transpose(-1, -2)@(aw_-Og_[:, None, :3, 3])[..., None])[..., 0]; Ra_ = Ro_.transpose(-1, -2)@lR_
                ecp_ = (pa_-G2_['cg_p']).norm(dim=-1); ecr_ = rot_angle_nd(Ra_, G2_['cg_R'])
                k_cg = (1. if 'cgraph' in ung_ else gt_)*(.5*(mix_kern(env, ecp_, gc_.get('cgraph_pos_sigma_mm', [10., 30., 100.]), 1e-3)
                                                            +mix_kern(env, ecr_, gc_.get('cgraph_rot_sigma_deg', [15., 45.]), math.pi/180.))).mean(1)
                terms['_goal_cgraph'] = k_cg; terms['_goal_cgraph_mm_gated'] = gt_*ecp_.mean(1)*1e3; terms['_goal_cgraph_deg_gated'] = gt_*torch.rad2deg(ecr_.mean(1))
        h_ = float(pw_.get('imesh', 0.)); k_im = torch.zeros_like(k_gr)
        if h_ > 0:   # (11-30, user: "use the method proposed in this paper to do pose graph", arXiv 2606.16272 TopoRetarget): interaction-mesh Laplacian
            # error vs the target (imesh_init), in the PIPETTE frame; reward = kernel of its RMS over the vertices; gated as grip
            M_ = env.x_goal['im']; kw_ = env.xpos[:, M_['kb']]+(env.xmat[:, M_['kb']]@M_['koff'][None, :, :, None])[..., 0]
            ko_ = (Og_[:, None, :3, :3].transpose(-1, -2)@(kw_-Og_[:, None, :3, 3])[..., None])[..., 0]
            V_ = torch.cat([ko_, M_['obj'][None].expand(ko_.shape[0], -1, -1)], 1)
            D_ = torch.zeros_like(V_).index_add_(1, M_['src'], M_['w'][None, :, None]*(V_[:, M_['src']]-V_[:, M_['dst']]))
            eim_ = ((D_-M_['D0'][None])**2).sum(-1).mean(1).sqrt()
            k_im = (1. if 'imesh' in ung_ else gt_)*mix_kern(env, eim_, gc_.get('imesh_sigma_mm', [2., 6., 20.]), 1e-3)
            terms['_goal_imesh'] = k_im; terms['_goal_imesh_mm_gated'] = gt_*eim_*1e3
        u_ = float(pw_.get('touch', 0.)); k_to = torch.zeros_like(k_gr)
        if u_ > 0:   # (12-01, user: "add touch term"; at L4agMCEAd2 4e8 middle_middle / ring_proximal_abd sat 6 mm off the barrel, where the cgraph kernel
            # (finest 10 mm) barely changes): fraction of the target's contact links (cg_names, incl. the palm on the ejector) actually PRESSING on the
            # pipette, i.e. normal force > force_alpha x its weight (contacts(env), the per-link mask of min_contacts / finger_contacts); 0 / 1 per link,
            # mean over the links, gated as grip. cgraph shapes where each link sits; touch pays for closing the last millimetres. Extra contacts are free.
            on_ = contacts(env)[0][:, env.x_goal['touch_ids']].float()
            k_to = (1. if 'touch' in ung_ else gt_)*on_.mean(1)
            terms['_goal_touch'] = k_to; terms['_goal_touch_links_gated'] = gt_*on_.sum(1)
        terms['goal'] = (a_*k_in+b_*k_up+c_*k_gr+d_*k_wr+e_*k_pl+f_*k_tp+g_*k_cg+h_*k_im+u_*k_to)/max(a_+b_+c_+d_+e_+f_+g_+h_+u_, 1e-6)
        if gc_.get('from_s') is not None:   # (11-26) goal only from from_s on (a reference whose own regrasp reaches the target later: before it the target fights the reference)
            terms['goal'] = terms['goal']*(env.frame.float()*.01 >= float(gc_['from_s'])).float()
        terms['_goal_inhand'] = k_in; terms['_goal_upright'] = k_up; terms['_goal_grip'] = k_gr; terms['_goal_gate'] = gt_
        terms['_goal_inhand_mm'] = ep_*1e3; terms['_goal_inhand_deg'] = torch.rad2deg(er_)
        terms['_goal_tilt_deg_gated'] = gt_*torch.rad2deg(tl_); terms['_goal_grip_deg_gated'] = gt_*torch.rad2deg(eq_)
    cs_ = getattr(env, 'x_cscale', None)   # (11-23) tracker_env penetration curriculum: contacts engage only past the allowance, so the contact-count /
    if cs_ is not None and cs_ < 1.:      # force terms are scaled by (1 - allowance fraction): off while contacts are virtual, full once they are real
        for n_ in ('min_contacts', 'wrench_margin'):
            if n_ in pen: pen[n_] = pen[n_]*cs_
        if 'finger_contacts' in terms: terms['finger_contacts'] = terms['finger_contacts']*cs_
    pen['action_rate'] = action_rate_term(env, r)
    pen.update(torque_rate_terms(env))                                                       # (11-09)
    eo_ = env.x_elb_on; pen['elbow_height'] = RW.elbow_above_shoulder(env.xpos[:, env.x_elbow[eo_], 2], env.xpos[:, env.x_shoulder[eo_], 2], 0.)
    ao_ = env.x_arm_on; qa = env.qpos[:, env.aq][:, env.x_arm[ao_]]
    pen['joint_margin'] = RW.joint_margin(qa, env.x_alo[ao_]-X['margin_rad'], env.x_ahi[ao_]+X['margin_rad'], X['margin_rad'])
    extra = sum(float(Wt[n])*t for n, t in terms.items() if n in Wt)-sum(float(Wt[n])*t for n, t in pen.items() if n in Wt)
    info = {**{f't_{n}': t.detach() for n, t in terms.items()}, **{f'p_{n}': t.detach() for n, t in pen.items()}}
    return torch.nan_to_num(extra, 0., 0., 0.), info


# ---------------------------------------------------------------- (11-12) pipette tip vs the tube
# The task reference (tracker/build_demo_task.py tip_insert) carries the tip's own path in the TUBE frame: tip_in_tube_ref, pip_axis_in_tube_ref,
# pip_tip_local (the tip in the pipette frame), gate_tip_align (approach .. extraction end), gate_tip_in_tube. Tracking each wrist / object in the
# world frame does not put the tip in the 25.8 mm bore: in physics the two hands are ~10 mm apart from their references relative to each other and
# the tube sits 3-18 mm off its in-hand template. The reward w.tip_align scores the tip / axis in the tube frame directly; extras.tip.obs gives
# the (privileged) teacher the tip / axis in the tube frame and the error to the reference at the OFFSETS frames.
def tip_init(env):
    X = env.xcfg; env.x_tip = None
    if not (X['tip'].get('obs') or float(X['w'].get('tip_align', 0.)) > 0): return
    r = np.load(env.task/'reference.npz'); assert 'tip_in_tube_ref' in r.files, f'{env.task}: no tip_in_tube_ref (task built before 11-12)'
    tt = lambda a, dt=torch.float32: torch.as_tensor(np.asarray(a), dtype=dt, device=env.device)
    env.x_tip = {'ref': tt(r['tip_in_tube_ref']), 'ax': tt(r['pip_axis_in_tube_ref']), 'pt': tt(r['pip_tip_local']), 'gate': tt(r['gate_tip_align'], torch.bool),
                 'inref': tt(r['gate_tip_in_tube'], torch.bool), 'cfg': X['tip']}


def tip_state(env, pt=None):
    """(N, 3) pipette tip and (N, 3) pipette axis, both in the tube frame"""
    _, Op = env._poses('right'); _, Ou = env._poses('left'); pt = env.x_tip['pt'] if pt is None else pt
    tip = Op[:, :3, :3]@pt+Op[:, :3, 3]
    return ((tip-Ou[:, :3, 3])[:, None, :]@Ou[:, :3, :3])[:, 0], (Op[:, :3, 2][:, None, :]@Ou[:, :3, :3])[:, 0]


def obs_extra(env, k, offsets):
    """(11-12) teacher observation (extras.tip.obs): tip / axis in the tube frame, then per offset frame the reference tip minus the tip (scaled,
    clipped) and the alignment gate; 6 + 4 x len(offsets) values"""
    T = getattr(env, 'x_tip', None); zsk = getattr(env, 'x_skill_z', None)
    zl = [zsk] if zsk is not None else []   # (12-03) skills/skill_llc.py: the commanded skill latent z (time-free skill LLC), last in the observation
    if T is None or not T['cfg'].get('obs'): return zl
    rel, ax = tip_state(env); s = float(T['cfg']['obs_scale_mm'])*1e-3; cl = float(T['cfg']['obs_clip']); last = env.nframes-1; out = [(rel/s).clamp(-cl, cl), ax]
    for o in offsets:
        j = (k+o*env.frame_step).clamp(max=last); out += [((T['ref'][j]-rel)/s).clamp(-cl, cl), T['gate'][j, None].float()]
    return out+zl


# ---------------------------------------------------------------- (11-12) external pushes on the hands (user: "external perturbation to the hand
# during the training"). extras 'perturb': per world and per body (default both wrists) a push starts with probability rate_hz x dt per control step
# (none active, start_delay_s after the reset); force magnitude U(force_n) in a uniformly random direction, torque U(torque_nm) about a random
# axis, duration U(dur_s), half-sine envelope; applied as d.xfrc_applied (world frame, at the body's COM), constant over the substeps of a control
# step. 'scale' multiplies force and torque (training scripts ramp it: tracker.perturb_ramp_steps / distill perturb_ramp_iters). Evaluation
# scripts drop extras.perturb unless asked (--perturb).
PERTURB = {'rate_hz': .2, 'force_n': [2., 15.], 'torque_nm': [0., .5], 'dur_s': [.1, .4], 'bodies': ['right_wrist', 'left_wrist'], 'start_delay_s': .5, 'scale': 1.}


def perturb_init(env):
    pc = env.xcfg.get('perturb'); env.x_pert = None
    if not pc: return
    pc = merge(PERTURB, pc); dev = env.device; N = env.num_envs; ids = torch.as_tensor([env.mjm.body(b).id for b in pc['bodies']], device=dev); B = len(ids)
    xf = env.wp.to_torch(env.d.xfrc_applied); assert tuple(xf.shape) == (N, env.mjm.nbody, 6), xf.shape
    z = lambda *s: torch.zeros(*s, device=dev)
    env.x_pert = {'cfg': pc, 'ids': ids, 'xfrc': xf, 'W': z(N, B, 6), 't': z(N, B), 'T': z(N, B), 'scale': float(pc['scale']), 'pushes': 0, 'steps': 0, 'active': 0.}


def perturb_reset(env, ids):
    P = getattr(env, 'x_pert', None)
    if P is None or not len(ids): return
    P['t'][ids] = 0.; P['T'][ids] = 0.; P['W'][ids] = 0.; P['xfrc'][ids[:, None], P['ids'][None, :]] = 0.


def perturb_step(env):
    P = getattr(env, 'x_pert', None)
    if P is None: return
    c = P['cfg']; g = env.gen; N, B = P['t'].shape; dt = env.substeps*env.dt; dev = env.device
    idle = P['t'] >= P['T']
    start = idle & (env.episode_length_buf[:, None].float()*dt >= float(c['start_delay_s'])) & (torch.rand(N, B, device=dev, generator=g) < float(c['rate_hz'])*dt)
    n = int(start.sum())
    if n:
        u = lambda lo_hi: float(lo_hi[0])+(float(lo_hi[1])-float(lo_hi[0]))*torch.rand(n, device=dev, generator=g)
        df = torch.randn(n, 3, device=dev, generator=g); df = df/df.norm(dim=-1, keepdim=True).clamp_min(1e-9)
        dq = torch.randn(n, 3, device=dev, generator=g); dq = dq/dq.norm(dim=-1, keepdim=True).clamp_min(1e-9)
        P['W'][start] = torch.cat([df*u(c['force_n'])[:, None], dq*u(c['torque_nm'])[:, None]], 1); P['T'][start] = u(c['dur_s']); P['t'][start] = 0.
        P['pushes'] += n
    act = P['t'] < P['T']; env_ = torch.where(act, torch.sin(math.pi*(P['t']/P['T'].clamp_min(1e-6)).clamp(0, 1)), torch.zeros_like(P['t']))
    P['xfrc'][:, P['ids']] = P['W']*(env_*P['scale'])[..., None]
    P['t'] = torch.where(act, P['t']+dt, P['t']); P['steps'] += 1; P['active'] += float(act.float().mean())


def perturb_stats(env):
    """mean fraction of (world, body) pairs being pushed, pushes started per world-second, since the last call"""
    P = getattr(env, 'x_pert', None)
    if P is None or not P['steps']: return {}
    out = {'push_active_frac': round(P['active']/P['steps'], 4), 'pushes_per_world_s': round(P['pushes']/(P['steps']*env.num_envs*env.substeps*env.dt), 4), 'push_scale': P['scale']}
    P['pushes'] = 0; P['steps'] = 0; P['active'] = 0.
    return out


# ---------------------------------------------------------------- holder offsets with object-relative re-anchoring (rack / stand moved per episode)
HOLDER = {'stand': {'side': 'right', 'gate': 'gate_pipette_in_stand', 'geoms': ('furn_stand_',), 'obj': 'right_object'},
          'rack': {'side': 'left', 'gate': 'gate_tube_in_rack', 'geoms': ('furn_rackv_', 'furn_rack_plate_'), 'obj': 'left_object'}}


class _IK:
    """ArmIK of the shared layer for a scene with the Lift baked in and DAID wrist names (no code change in arm_ik.py)."""
    def __new__(cls, m, device):
        import arm_ik as AK
        self = object.__new__(AK.ArmIK); self.device, self.dtype = device, torch.float32
        import mujoco
        d = mujoco.MjData(m); d.qpos[:] = m.qpos0; mujoco.mj_kinematics(m, d); ac = m.body(AK.ARM_ROOT).id
        T0 = np.eye(4); T0[:3, :3] = d.xmat[ac].reshape(3, 3); T0[:3, 3] = d.xpos[ac]; self.T_root = torch.as_tensor(T0, dtype=torch.float32, device=device)
        old = dict(AK.WRIST); AK.WRIST.clear(); AK.WRIST.update({'L': 'left_wrist', 'R': 'right_wrist'})
        try:
            self.chain, self.qadr, self.lo, self.hi, self.jnames = {}, {}, {}, {}, {}
            for s, wn in AK.WRIST.items():
                b = m.body(wn).id; bodies = []
                while b != ac: bodies.append(b); b = int(m.body_parentid[b])
                ch, qa, lo, hi, jn = [], [], [], [], []
                for b in bodies[::-1]:
                    pos = torch.as_tensor(m.body_pos[b], dtype=torch.float32, device=device); Rb = AK._qmat(torch.as_tensor(m.body_quat[b], dtype=torch.float32, device=device))
                    js = list(range(m.body_jntadr[b], m.body_jntadr[b]+m.body_jntnum[b])) if m.body_jntnum[b] > 0 else []
                    if js:
                        j = js[0]; ch.append((pos, Rb, torch.as_tensor(m.jnt_pos[j], dtype=torch.float32, device=device), torch.as_tensor(m.jnt_axis[j], dtype=torch.float32, device=device), len(qa)))
                        qa.append(int(m.jnt_qposadr[j])); lo.append(m.jnt_range[j, 0]); hi.append(m.jnt_range[j, 1]); jn.append(m.joint(j).name)
                    else: ch.append((pos, Rb, None, None, None))
                assert len(qa) == 7, (s, jn)
                self.chain[s] = ch; self.qadr[s] = qa; self.jnames[s] = jn
                self.lo[s] = torch.as_tensor(lo, dtype=torch.float32, device=device); self.hi[s] = torch.as_tensor(hi, dtype=torch.float32, device=device)
        finally:
            AK.WRIST.clear(); AK.WRIST.update(old)
        return self


def _rz(th):
    c, s = torch.cos(th), torch.sin(th); R = torch.zeros(th.shape[0], 3, 3, device=th.device); R[:, 0, 0] = c; R[:, 0, 1] = -s; R[:, 1, 0] = s; R[:, 1, 1] = c; R[:, 2, 2] = 1; return R


def _rlog(R):
    """(12-02) batched rotation matrices (N, 3, 3) -> rotation vectors (N, 3)"""
    c = ((R.diagonal(dim1=-2, dim2=-1).sum(-1)-1)/2).clamp(-1+1e-7, 1-1e-7); th = torch.arccos(c)
    v = torch.stack([R[:, 2, 1]-R[:, 1, 2], R[:, 0, 2]-R[:, 2, 0], R[:, 1, 0]-R[:, 0, 1]], -1)
    return v*torch.where(th > 1e-4, th/(2*torch.sin(th)).clamp(min=1e-9), torch.full_like(th, .5))[:, None]


def _rexp(v):
    """(12-02) rotation vectors (N, 3) -> rotation matrices"""
    return _rodrigues(v, v.norm(dim=1))


def _rodrigues(axis, ang):
    """(12-02) batched rotation matrices (N, 3, 3) about axis (N, 3) (normalised here) by ang (N,) rad, right-hand rule"""
    a = axis/axis.norm(dim=1, keepdim=True).clamp(min=1e-9); K = torch.zeros(a.shape[0], 3, 3, device=a.device)
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 0], K[:, 1, 2], K[:, 2, 0], K[:, 2, 1] = -a[:, 2], a[:, 1], a[:, 2], -a[:, 0], -a[:, 1], a[:, 0]
    s, c = torch.sin(ang)[:, None, None], torch.cos(ang)[:, None, None]
    return torch.eye(3, device=a.device)[None]+s*K+(1-c)*(K@K)


def _H(w, d, th, c):
    """Weighted holder transform (N, 4, 4): rotate by w*th about the vertical through c, then translate by w*d."""
    N = w.shape[0]; R = _rz(w*th); T = torch.zeros(N, 4, 4, device=w.device); T[:, :3, :3] = R
    T[:, :3, 3] = c[None]-(R@c[None, :, None])[..., 0]; T[:, :2, 3] += w[:, None]*d; T[:, 3, 3] = 1; return T


def _qmul(a, b):
    w1, x1, y1, z1 = a.unbind(-1); w2, x2, y2, z2 = b.unbind(-1)
    return torch.stack([w1*w2-x1*x2-y1*y2-z1*z2, w1*x2+x1*w2+y1*z2-z1*y2, w1*y2-x1*z2+y1*w2+z1*x2, w1*z2+x1*y2-y1*x2+z1*w2], -1)


def _qmat(q):   # wxyz (..., 4) -> rotation matrix (..., 3, 3)
    q = q/q.norm(dim=-1, keepdim=True); w, x, y, z = q.unbind(-1)
    return torch.stack([1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y), 2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x), 2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)], -1).reshape(*q.shape[:-1], 3, 3)


ENGAGE_DEPTH = {'stand': .1061+.015, 'rack': .0533+.015}   # insertion depth + 15 mm


def engaged_gate(z, xy, gate, depth):
    """(11-06 engage fix; 11-13 any number of segments) in-holder gate extended to the frames where the object is still ENGAGED with its holder:
    above its own hole (xy within 15 mm of the segment's seated xy) and within the insertion depth of the segment's seated height. Segments =
    runs of the gate, also split where the seated object jumps > 10 mm between consecutive gated frames (a multi-object reference that hands the
    tracked object over to another one in another hole); each frame belongs to the nearest segment (boundary at a gap's midpoint). With two
    segments and no jump this is the 11-06 rule exactly."""
    gate = np.asarray(gate, bool); nf = len(gate); fr = np.arange(nf); gi = np.flatnonzero(gate)
    if not len(gi): return gate.copy()
    brk = np.flatnonzero((np.diff(gi) > 1) | (np.linalg.norm(np.diff(xy[gi], axis=0), axis=1) > .010))
    segs = np.split(gi, brk+1); lo = [0]
    for s0, s1 in zip(segs[:-1], segs[1:]): lo.append((s0[-1]+s1[0])//2 if s1[0]-s0[-1] > 1 else int(s1[0]))
    lo.append(nf); eng = gate.copy()
    for si, sg_ in enumerate(segs):
        zr = float(np.median(z[sg_])); xyr = np.median(xy[sg_], 0); part = (fr >= lo[si]) & (fr < lo[si+1])
        eng |= part & (z-zr < depth) & (np.linalg.norm(xy-xyr, axis=1) < .015)
    return eng


def holder_weight(z, xy, gate, depth, blend_frames, engage=True):
    """holder re-anchoring weight per reference frame: 1 while engaged, ramping to 0 over blend_frames away from it"""
    g = engaged_gate(z, xy, gate, depth) if engage else np.asarray(gate, bool); nf = len(g); idx = np.flatnonzero(g)
    dist = np.min(np.abs(np.arange(nf)[:, None]-idx[None]), 1) if len(idx) else np.full(nf, 10**6)
    return np.clip(1-dist/blend_frames, 0, 1)


def holder_init(env):
    hc = env.xcfg.get('holder'); env.x_hold = None
    if not hc: return
    m = env.mjm; dev = env.device; r = np.load(env.task/'reference.npz'); nf = env.nframes; bf = max(1, int(round(float(hc.get('blend_s', 1.5))/.01)))
    import mujoco
    d = mujoco.MjData(m); d.qpos[:] = r['qpos_ref'][0]; mujoco.mj_kinematics(m, d); H = {}
    for name, h in HOLDER.items():
        g = [i for i in range(m.ngeom) if m.geom_bodyid[i] == 0 and (m.geom(i).name or '').startswith(h['geoms'])]
        oq = int(m.jnt_qposadr[m.joint(h['obj']+'_joint').id])
        # (11-14) pickup tasks (tracker/build_pickup_task.py): the 'stand' holder is the pipette's place on the flat table. <name>_centre
        # 'object' = rotate about the object's own start position (default: the holder geoms' centre); <name>_geoms false = no holder geometry
        # moves with it (the unused stand stays where it is); <name>_engage_mm = how far above its start height the object still counts as
        # engaged (default ENGAGE_DEPTH: the stand / rack insertion depth + 15 mm)
        if hc.get(name+'_centre') == 'object': c = torch.as_tensor(np.r_[r['qpos_ref'][0, oq:oq+2], 0.], dtype=torch.float32, device=dev)
        else: c = torch.as_tensor(d.geom_xpos[g].mean(0), dtype=torch.float32, device=dev); c[2] = 0.
        if hc.get(name+'_geoms', True) is False: g = []
        gate = r[h['gate']].astype(bool); fr = np.arange(nf)
        # (11-06 fix) the holder transform must be complete while the object is still ENGAGED with the holder, not only on the in-holder gate:
        # the old weight ramped during the extraction / the descent (rack w 0.65-0.91 while the tube went 143 -> 92 mm into the new hole), so a
        # moved hole (or holder) was reached with a sideways slide inside the hole. Engaged = gate, or the object within its insertion depth
        # (+ 15 mm) of its seated height of that segment; the 1.5 s ramp now happens above the holder.
        if hc.get('engage_fix', True):
            dep = float(hc[name+'_engage_mm'])*1e-3 if name+'_engage_mm' in hc else ENGAGE_DEPTH[name]
            gate = engaged_gate(r['qpos_ref'][:, oq+2], r['qpos_ref'][:, oq:oq+2], gate, dep)
        idx = np.flatnonzero(gate)
        dist = np.min(np.abs(fr[:, None]-idx[None]), 1) if len(idx) else np.full(nf, 10**6)
        w = np.clip(1-dist/bf, 0, 1)
        H[name] = {'g': torch.as_tensor(g, dtype=torch.long, device=dev), 'c': c, 'w': torch.as_tensor(w, dtype=torch.float32, device=dev),
                   'xy': float(hc.get(name+'_xy_mm', 0.))*1e-3, 'yaw': np.radians(float(hc.get(name+'_yaw_deg', 0.))),
                   'd': torch.zeros(env.num_envs, 2, device=dev), 'th': torch.zeros(env.num_envs, device=dev), 'obj_q': int(m.jnt_qposadr[m.joint(h['obj']+'_joint').id]),
                   'dm': torch.zeros(env.num_envs, 2, device=dev), 'thm': torch.zeros(env.num_envs, device=dev),
                   'm_xy': float(hc.get('meas_xy_mm', 0.))*1e-3, 'm_yaw': np.radians(float(hc.get('meas_yaw_deg', 0.))),
                   'm_z': float(hc.get('table_meas_mm', 0.) or 0.)*1e-3, 'dzm': torch.zeros(env.num_envs, device=dev) if (name == 'stand' and hc.get('table_meas_mm') is not None) else None,
                   'tilt': torch.zeros(env.num_envs, 2, device=dev) if (name == 'stand' and hc.get('table_tilt_deg')) else None,
                   'tilt_r': np.radians(np.asarray(hc.get('table_tilt_deg') or [0., 0.], float)), 'ztab': float(m.geom_pos[m.geom('furn_table_0').id, 2]+m.geom_size[m.geom('furn_table_0').id, 2])}
    gc = hc.get('grip')   # (12-02) per-episode hand grip location on the pipette, see _grip_T
    if gc and 'stand' in H:
        h_ = H['stand']; O0 = torch.as_tensor(np.asarray(env.O_ref['right'][0].cpu() if torch.is_tensor(env.O_ref['right']) else env.O_ref['right'][0]), dtype=torch.float32, device=dev)
        rs_ = gc.get('ramp_s', [1., 2.]); tt_ = torch.arange(env.nframes, device=dev, dtype=torch.float32)*.01   # 0 at the start pose (hand far away), full from ramp_s[1]
        h_['grip'] = {'ax_r': float(gc.get('axis_mm', 0.))*1e-3, 'roll_r': np.radians(float(gc.get('roll_deg', 0.))), 'p0': O0[:3, 3].clone(), 'a': O0[:3, 2].clone(),
                      'ax': torch.zeros(env.num_envs, device=dev), 'roll': torch.zeros(env.num_envs, device=dev),
                      'ramp': ((tt_-float(rs_[0]))/max(1e-6, float(rs_[1])-float(rs_[0]))).clamp(0, 1)}
        print('holder: grip location random, +-%.0f mm along the pipette axis, +-%.0f deg roll about it (axis %s)' % (h_['grip']['ax_r']*1e3, np.degrees(h_['grip']['roll_r']), np.round(O0[:3, 2].cpu().numpy(), 2).tolist()), flush=True)
    mr = hc.get('meas_refine')   # (12-02) wrist-camera refinement of the pipette (stand) estimate, see _meas_blend
    if mr and 'stand' in H:
        h_ = H['stand']; N_ = env.num_envs
        h_['ref'] = {'k0': float(mr['at_s'])/.01, 'nb': max(1., float(mr.get('blend_s', .3))/.01), 'xy': float(mr.get('xy_mm', 3.))*1e-3, 'yaw': np.radians(float(mr.get('yaw_deg', 1.)))}
        for kk in ('dm0', 'dmr'): h_[kk] = torch.zeros(N_, 2, device=dev)
        for kk in ('thm0', 'thmr'): h_[kk] = torch.zeros(N_, device=dev)
        print('holder: meas_refine from %.2f s over %.2f s to %.1f mm / %.1f deg' % (float(mr['at_s']), float(mr.get('blend_s', .3)), h_['ref']['xy']*1e3, np.degrees(h_['ref']['yaw'])), flush=True)
    if hc.get('cv') and 'stand' in H:   # (12-02) CV approach (cv_init / cv_step): the head-camera estimate kept in dm0 / thm0, dm / thm = the live CV estimate
        assert not mr, 'holder.cv replaces holder.meas_refine'
        h_ = H['stand']; h_['cv'] = {'k0': float(hc['cv'].get('from_s', 1.))/.01, 'xy': float(hc['cv'].get('mid_xy_mm', 3.))*1e-3, 'yaw': np.radians(float(hc['cv'].get('mid_yaw_deg', 1.)))}
        h_['dm0'] = torch.zeros(env.num_envs, 2, device=dev); h_['thm0'] = torch.zeros(env.num_envs, device=dev)
        h_['cvb'] = torch.zeros(env.num_envs, 2, device=dev); h_['cvbt'] = torch.zeros(env.num_envs, device=dev)   # 'ideal' CV: per-episode bias
        h_['cv'].update(bxy=float(hc['cv'].get('bias_mm', 2.))*1e-3, byaw=np.radians(float(hc['cv'].get('bias_deg', .7))))
    # (11-06) hole pairs: per episode the tube is picked from / placed into another rack hole (holes_lib PAIRS); the rack-tied reference
    # (objects, left wrist) is translated by the hole offset (pick offset before the out-of-rack gap's midpoint, place offset after),
    # composed BEFORE the rack placement transform (offsets are in the rack's own, unrotated frame); the rack geometry does not move for it
    hp = hc.get('hole_pairs'); env.x_holes = None
    if hp:
        prof = json.loads((Path(__file__).resolve().parents[1]/'common/rack_visual/profile.json').read_text()); cen = {k: np.array(f['lower']['centre_xy_m']) for k, f in prof['fits'].items()}
        if hc.get('hole_centres', 'scene') == 'scene':
            # (11-06 fix) profile.json is in the rack_visual source frame, which is yawed ~190 deg vs this scene's rack (profile r0c2-r0c3 =
            # (+35.9, +6.4) mm, scene = (-36.4, 0)): every pick / place offset pointed at the mirrored neighbour. Use this scene's own bore
            # rings (mean of the furn_rackv_low_<hole>_s* geoms, world frame at the nominal rack pose = the rack's unrotated frame here).
            import re as _re; acc = {}
            for i in range(m.ngeom):
                mm = _re.match(r'furn_rackv_low_(r\d+c\d+)_s\d+$', m.geom(i).name or '')
                if mm: acc.setdefault(mm.group(1), []).append(d.geom_xpos[i, :2].copy())
            cen = {k: np.mean(v, 0) for k, v in acc.items()}
        pairs = [tuple(x) for x in hp]
        g = r['gate_tube_in_rack'].astype(bool); idx = np.flatnonzero(g); gap = np.flatnonzero(np.diff(idx) > 1)
        k_mid = int((idx[gap[0]]+idx[gap[0]+1])//2) if len(gap) else nf//2
        # (11-10) the reference's own pick / place holes: task.json 'ref_holes' (tracker/build_demo_task.py tasks: the same hole twice);
        # tasks without it are the T1 demo's r0c3 -> r1c3
        tjp = env.task/'task.json'; rh = (json.loads(tjp.read_text()).get('ref_holes') if tjp.exists() else None) or ['r0c3', 'r1c3']
        env.x_holes = {'pairs': pairs, 'pick': torch.as_tensor(np.array([cen[a]-cen[rh[0]] for a, b in pairs]), dtype=torch.float32, device=dev),
                       'place': torch.as_tensor(np.array([cen[b]-cen[rh[1]] for a, b in pairs]), dtype=torch.float32, device=dev), 'k_mid': k_mid, 'ref_holes': rh,
                       'idx': torch.zeros(env.num_envs, dtype=torch.long, device=dev)}
    env.x_hold = H; env.x_ik = _IK(m, dev)
    # (11-11) extras.holder.meas_model: the robot's holder / object estimate = the head-camera estimator's error model instead of independent
    # Gaussians: {"errors": "ego/errors.npz" (task-relative; perception/ego_holders.py: one JOINT row per characterised scene: stand dx dy dyaw,
    # rack dx dy dyaw, tube dx dy dz), "scale": 1 (multiplies the row), "extra_xy_mm" / "extra_yaw_deg" / "extra_tube_mm": independent Gaussian
    # added on top (randomisation margin), "pipette_xy_mm" / "pipette_yaw_deg": the pipette's slack in the stand (not observed)}. Per episode one
    # row j for the stand, the rack and the tube together; the pipette is the stand estimate applied to it; the tube's spin is not observed (0).
    mm = hc.get('meas_model'); env.x_ego = None
    if mm:
        ep = Path(mm['errors']); ep = ep if ep.is_absolute() else env.task/ep; z = np.load(ep)
        assert list(z['cols']) == ['stand_dx', 'stand_dy', 'stand_dyaw', 'rack_dx', 'rack_dy', 'rack_dyaw', 'tube_dx', 'tube_dy', 'tube_dz'], z['cols']
        env.x_ego = {'E': torch.as_tensor(z['errors'], dtype=torch.float32, device=dev)*float(mm.get('scale', 1.)), 'j': torch.zeros(env.num_envs, dtype=torch.long, device=dev),
                     'xy': float(mm.get('extra_xy_mm', 0.))*1e-3, 'yaw': np.radians(float(mm.get('extra_yaw_deg', 0.))), 'tube': float(mm.get('extra_tube_mm', 0.))*1e-3,
                     'pxy': float(mm.get('pipette_xy_mm', 0.))*1e-3, 'pyaw': np.radians(float(mm.get('pipette_yaw_deg', 0.)))}
    # (11-12) extras.student.scan = {"bank": policy_bank.npz (task-relative or absolute; perception/train_scan_net.py), "obs": "embedding" |
    # "estimate"}: the "initial head-depth image only" student. Per episode one bank row = one rendered start scene: its TRUE holder poses,
    # pick hole and object slack become the episode's scene; the scan network's PREDICTION (from that scene's noisy head-camera depth) is the
    # robot's holder estimate (re-anchors the arm command, as the hand-written estimate did). obs "embedding": the actor sees the scan
    # network's 64-d embedding INSTEAD of the measured poses / re-anchoring delta / re-anchored wrist targets; "estimate": the old inputs,
    # computed from the network's prediction. Rows are limited to pick holes of the config's hole_pairs.
    sc_ = (env.xcfg.get('student') or {}).get('scan'); env.x_scan = None
    if sc_:
        bp = Path(sc_['bank']); bp = bp if bp.is_absolute() else env.task/bp; zb = np.load(bp); hn = [str(x) for x in zb['holes']]
        pairs = env.x_holes['pairs'] if env.x_holes is not None else None
        pair_of = {a: i for i, (a, b) in reversed(list(enumerate(pairs)))} if pairs else {}
        ok = np.array([hn[h] in pair_of for h in zb['hole']]) if pairs else np.ones(len(zb['hole']), bool)
        Tb = lambda k: torch.as_tensor(np.asarray(zb[k])[ok], dtype=torch.float32, device=dev)
        env.x_scan = {'stand': Tb('stand'), 'rack': Tb('rack'), 'pstand': Tb('pred_stand'), 'prack': Tb('pred_rack'), 'ptube': Tb('pred_tube'),
                      'emb': Tb('emb'), 'pip_slack': Tb('pip_slack'), 'tube_slack': Tb('tube_slack'), 'n': int(ok.sum()), 'obs': sc_.get('obs', 'embedding'),
                      'pair': torch.as_tensor([pair_of.get(hn[h], 0) for h in zb['hole'][ok]], dtype=torch.long, device=dev),
                      'j': torch.zeros(env.num_envs, dtype=torch.long, device=dev)}
        assert env.x_scan['n'] > 0, 'scan bank has no rows for these hole pairs'
    env.x_arm_side = {'L': torch.as_tensor([i for i, n in enumerate(env.action_names) if n.startswith('L_arm')], device=dev),
                      'R': torch.as_tensor([i for i, n in enumerate(env.action_names) if n.startswith('R_arm')], device=dev)}
    import mujoco as _mj   # (12-14) a scene without the plunger carrier's own joints (ONiLAB pipette: one rigid body, skills/make_onilab_rl_task.py): nothing to move with the holder
    env.x_carrier_q = torch.as_tensor([int(m.jnt_qposadr[m.joint(j).id]) for j in ('pc_x', 'pc_y', 'pc_z', 'pc_rx', 'pc_ry', 'pc_rz')], device=dev) if _mj.mj_name2id(m, _mj.mjtObj.mjOBJ_JOINT, 'pc_x') >= 0 else None
    env.x_carrier_b = m.body('plunger_carrier').id
    env.x_hdelta = torch.zeros(env.num_envs, env.nu, device=dev)
    planner_init(env); wcv_init(env)
    env.g0 = {k: env.mf[k][0].clone() for k in ('geom_pos', 'geom_quat')}
    env.x_wg = torch.as_tensor([i for i in range(m.ngeom) if m.geom_bodyid[i] == 0], dtype=torch.long, device=dev)   # (11-17 b) the static table + furniture


def _tilt_T(w, tilt, piv):
    """(11-17 b) table tilt: rotation by w * (pitch about the world y axis, roll about the world x axis) about the pivots piv (N, 3), (N, 4, 4)"""
    R = _qmat(_tilt_q(w, tilt)); T = torch.zeros(R.shape[0], 4, 4, device=R.device); T[:, :3, :3] = R   # (from the quaternion: one convention)
    T[:, :3, 3] = piv-(R@piv[..., None])[..., 0]; T[:, 3, 3] = 1; return T


def _tilt_q(w, tilt):   # the same rotation as a wxyz quaternion: q_y(pitch) * q_x(roll)
    p, r = w*tilt[:, 0]/2, w*tilt[:, 1]/2; z = torch.zeros_like(p)
    return _qmul(torch.stack([torch.cos(p), z, torch.sin(p), z], -1), torch.stack([torch.cos(r), torch.sin(r), z, z], -1))


def holder_T(env, name, k, ids=None, meas=False):
    """meas=True: the robot's estimate of the holder offset (true offset + per-episode measurement error; drives the command re-anchoring).
    Rack + hole pairs: H_rack(w) . Trans(w * hole offset) (pick offset before the out-of-rack midpoint, place offset after; known exactly)."""
    h = env.x_hold[name]; sl = slice(None) if ids is None else ids
    T = _H(h['w'][k], h['dm' if meas else 'd'][sl], h['thm' if meas else 'th'][sl], h['c'])
    hs_ = env.x_hold.get('stand')
    if not meas and hs_ is not None and hs_.get('tilt') is not None:   # (11-17 b) table tilt (extras.holder.table_tilt_deg): true poses only, NOT
        # measured (no re-anchoring); everything on the table (the stand / pipette place AND the rack with its tube) about the pipette's start point
        if name == 'stand': c3 = torch.cat([h['c'][:2], h['c'].new_tensor([h['ztab']])]); piv = (T[:, :3, :3]@c3[:, None])[..., 0]+T[:, :3, 3]
        else: piv = torch.cat([hs_['c'][None, :2]+hs_['d'][sl], torch.full((T.shape[0], 1), hs_['ztab'], device=T.device)], 1)
        T = _tilt_T(h['w'][k]*torch.ones(T.shape[0], device=T.device), hs_['tilt'][sl], piv)@T
    if meas and h.get('dzm') is not None:   # (11-17) measured table height vs the robot (holder.table_meas_mm): the command re-anchored vertically too
        T = T.clone(); T[:, 2, 3] = T[:, 2, 3]+h['w'][k]*h['dzm'][sl]*env._bz_weight()[sl]
    if meas and h.get('grip') is not None:   # (12-02) the command keeps the randomized grip location while the pipette is engaged with its place
        T = T@_grip_T(h, h['w'][k]*h['grip']['ramp'][k], ids)
    X = getattr(env, 'x_holes', None)
    if name == 'rack' and X is not None:
        kk = k if torch.is_tensor(k) else torch.as_tensor(k, device=T.device)
        pi = X['idx'][sl]; off = torch.where((kk < X['k_mid'])[..., None], X['pick'][pi], X['place'][pi])
        S = torch.eye(4, device=T.device).repeat(T.shape[0], 1, 1); S[:, :2, 3] = h['w'][k][:, None]*off if h['w'][k].dim() else h['w'][k]*off
        T = T@S
    return T


def ref_w(env, s, k):
    T = env.W_ref[s][k]
    if not getattr(env, 'x_hold', None): return T
    return holder_T(env, 'stand' if s == 'right' else 'rack', k)@T


def rot_angle_nd(A, B):
    """(11-30) geodesic angle between rotation matrices with any leading dims (B broadcast)"""
    c = ((A.transpose(-1, -2)@B).diagonal(dim1=-2, dim2=-1).sum(-1)-1)/2; return torch.arccos(c.clamp(-1, 1))


def goal_graph_init(env, qpos_t):
    """(11-30) goal parts 'tips' / 'cgraph' from the goal target's full qpos (CPU forward on env.mjm):
      tips    the 5 right fingertip bodies' poses in the right-wrist frame (tip_p (5, 3), tip_R (5, 3, 3))
      cgraph  every right-hand link touching the pipette at the target: the mean contact point fixed in that link (cg_a, link frame) and, in the
              pipette frame, that point and the link orientation (cg_p (L, 3), cg_R (L, 3, 3)); the target's contacts only (the thumb is free in v15)"""
    import mujoco
    m = env.mjm; d = mujoco.MjData(m); d.qpos[:] = qpos_t; mujoco.mj_forward(m, d); dev = env.device; G = env.x_goal
    wr, ob = m.body('right_wrist').id, m.body('right_object').id
    tips = [m.body(f'right_{n}_tip').id for n in ('thumb', 'index_finger', 'middle_finger', 'ring_finger', 'pinky')]
    Rw, pw = d.xmat[wr].reshape(3, 3), d.xpos[wr]; Ro, po = d.xmat[ob].reshape(3, 3), d.xpos[ob]
    G['tip_ids'] = torch.as_tensor(tips, device=dev)
    G['tip_p'] = torch.as_tensor(np.stack([Rw.T@(d.xpos[b]-pw) for b in tips]), dtype=torch.float32, device=dev)
    G['tip_R'] = torch.as_tensor(np.stack([Rw.T@d.xmat[b].reshape(3, 3) for b in tips]), dtype=torch.float32, device=dev)
    pts = {}
    for i in range(d.ncon):
        c = d.contact[i]; b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
        o1, o2 = m.body_rootid[b1] == m.body_rootid[ob], m.body_rootid[b2] == m.body_rootid[ob]
        if o1 == o2: continue
        h = b2 if o1 else b1
        if m.body(h).name.startswith('right_') and m.body(h).name != 'right_object': pts.setdefault(h, []).append(np.array(c.pos))
    assert pts, 'goal target: no hand-pipette contacts'
    L = sorted(pts); a, p_, R_ = [], [], []
    for h in L:
        Rh, ph = d.xmat[h].reshape(3, 3), d.xpos[h]; c_ = np.mean(pts[h], 0)
        a.append(Rh.T@(c_-ph)); p_.append(Ro.T@(c_-po)); R_.append(Ro.T@Rh)
    G['cg_ids'] = torch.as_tensor(L, device=dev); G['cg_names'] = [m.body(h).name for h in L]
    G['cg_a'] = torch.as_tensor(np.stack(a), dtype=torch.float32, device=dev)
    G['cg_p'] = torch.as_tensor(np.stack(p_), dtype=torch.float32, device=dev); G['cg_R'] = torch.as_tensor(np.stack(R_), dtype=torch.float32, device=dev)
    print('goal graph: tips', [m.body(b).name for b in tips], '| contact links', G['cg_names'], flush=True)


def imesh_init(env, qpos_t, gc):
    """(11-30) goal part 'imesh': the interaction mesh of TopoRetarget (arXiv 2606.16272, Sec. 3.3, Eqs. 5-7) at the goal target, used as a reward
    target instead of a retargeting energy. Vertices: the 21 hand keypoints (sites right_baseline_kp_0..20, MediaPipe layout) + imesh_n_obj (50)
    pipette surface points (farthest-point sample of its collision-mesh vertices), all in the PIPETTE frame (the paper: robot base frame, per frame
    of a trajectory; here one target grasp, so the hand-pipette relation only; world placement is the wrist / upright parts' job). Edges: Delaunay
    tetrahedralization of the target vertices (fixed, as the target is). Weights (Eq. 5): w~_ij = exp(-kappa |v_i - v_j|) on the target, normalised
    over i's neighbours, kappa imesh_kappa (30 / m). Laplacian (Eq. 6): D_i = sum_j w_ij (v_i - v_j); error (Eq. 7) E = mean_i |D_i(V) - D_i(V*)|^2,
    the reward kernel acts on sqrt(E). The object points are rigid in the pipette frame, so only the hand keypoints move."""
    import mujoco
    from scipy.spatial import Delaunay
    m = env.mjm; d = mujoco.MjData(m); d.qpos[:] = qpos_t; mujoco.mj_forward(m, d); dev = env.device
    ob = m.body('right_object').id; Ro, po = d.xmat[ob].reshape(3, 3), d.xpos[ob]
    ks = [m.site(f'right_baseline_kp_{i}').id for i in range(21)]
    kb = [int(m.site_bodyid[i]) for i in ks]; koff = np.stack([m.site_pos[i] for i in ks])
    kp = np.stack([Ro.T@(d.site_xpos[i]-po) for i in ks])
    pts = []
    for g in range(m.ngeom):
        if m.geom_bodyid[g] == ob and m.geom_contype[g] and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            mi = m.geom_dataid[g]; v = m.mesh_vert[m.mesh_vertadr[mi]:m.mesh_vertadr[mi]+m.mesh_vertnum[mi]]
            vw = d.geom_xpos[g]+v@d.geom_xmat[g].reshape(3, 3).T; pts.append((vw-po)@Ro)
    P = np.concatenate(pts); n_o = int(gc.get('imesh_n_obj', 50)); sel = [int(np.argmax(np.linalg.norm(P-P.mean(0), axis=1)))]
    dmin = np.linalg.norm(P-P[sel[0]], axis=1)
    for _ in range(n_o-1): j = int(np.argmax(dmin)); sel.append(j); dmin = np.minimum(dmin, np.linalg.norm(P-P[j], axis=1))
    obj = P[sel]; V = np.concatenate([kp, obj])
    E = set()
    for t in Delaunay(V).simplices:
        for a in range(4):
            for b in range(a+1, 4): E.add((min(t[a], t[b]), max(t[a], t[b])))
    src, dst = [], []
    for i_, j_ in sorted(E): src += [i_, j_]; dst += [j_, i_]
    src, dst = np.array(src), np.array(dst); kap = float(gc.get('imesh_kappa', 30.))
    wt = np.exp(-kap*np.linalg.norm(V[src]-V[dst], axis=1)); den = np.zeros(len(V)); np.add.at(den, src, wt); w = wt/den[src]
    D0 = np.zeros_like(V); np.add.at(D0, src, w[:, None]*(V[src]-V[dst]))
    tf = lambda x_: torch.as_tensor(np.asarray(x_), dtype=torch.float32, device=dev)
    env.x_goal['im'] = {'kb': torch.as_tensor(kb, device=dev), 'koff': tf(koff), 'obj': tf(obj), 'src': torch.as_tensor(src, device=dev),
                        'dst': torch.as_tensor(dst, device=dev), 'w': tf(w), 'D0': tf(D0)}
    print(f'goal imesh: {len(V)} vertices (21 hand keypoints + {len(obj)} pipette points), {len(E)} Delaunay edges, kappa {kap}', flush=True)


def mix_kern(env, e, sig, unit):
    """(11-16) kernel exp(-(e / sigma)^2) for one sigma; for a LIST of sigmas a mixture: the coarse ones weighted 1, the finest one weighted
    env.x_fine_r (curriculum 0 -> 1 over tracker.fine_ramp_steps, 1 when not ramped), divided by the number of sigmas. The coarse kernel carries the
    gradient at cm-level errors, the fine one is switched on late in training (precision only once the coarse level is reached)."""
    sg = sorted(float(x) for x in (sig if isinstance(sig, (list, tuple)) else [sig]))
    if len(sg) == 1: return torch.exp(-(e/(sg[0]*unit))**2)
    r = float(getattr(env, 'x_fine_r', 1.))
    return (r*torch.exp(-(e/(sg[0]*unit))**2)+sum(torch.exp(-(e/(x*unit))**2) for x in sg[1:]))/len(sg)


def ref_o(env, s, k):
    T = env.O_ref[s][k]
    if not getattr(env, 'x_hold', None): return T
    return holder_T(env, 'stand' if s == 'right' else 'rack', k)@T


def _arm_delta(env, q_seed, Hs, iters=None):
    """IK correction of both arms: target = H . FK(q_seed); returns Δq (N, nu) on the arm columns. iters: {side: n} (default 4)."""
    out = torch.zeros(q_seed.shape[0], env.nu, device=env.device)
    for side, name in (('R', 'stand'), ('L', 'rack')):
        cols = env.x_arm_side[side]; qs = q_seed[:, cols]; T = env.x_ik.fk(side, qs); Tt = Hs[name]@T
        q, _, _ = env.x_ik.solve(side, Tt, qs, qs, iters=(iters or {}).get(side, 4), margin=0.); out[:, cols] = q-qs
    return out


def planner_init(env):
    """(12-02, user: "the planner itself needs improving: approach to a pre-grasp offset and keep the fingers open until the handoff").
    extras.planner modifies the re-anchored reference command BEFORE the handoff (the scripted approach that the student imitates; the policy's
    residual is zero / ignored there): {"handoff_s": 3.3,
      "open_s": 2.45       -- right-hand (relabelled: physical left) finger command held at the reference's most open pre-shape from this time
                              until the handoff (null: reference fingers), released linearly over "release_s" (default 0.1 s) after it,
      "standoff_mm": 40    -- pre-grasp offset of the wrist target, BACK along the reference approach direction (the wrist motion
                              dir_s [ta, tb], default [2.2, 3.0] s, reversed; in the measured holder frame, so it follows the pipette),
      "standoff_in_s": [t0, t1]  -- ramped in (default [1.0, 2.0] s, the hand is far away there),
      "approach_s": [t2, t3]     -- straight final approach: standoff -> 0 over [t2, t3] (t3 <= handoff)}.
    Arm: IK of R arm to H_meas . Trans(s(t) n) . FK(q_ref) (holder_step); fingers: delta to the open pose in env.x_hdelta (arm_command adds it)."""
    pc = env.xcfg.get('planner'); env.x_plan = None
    if not pc: return
    dev = env.device; nf = env.nframes; fk = lambda s: int(round(float(s)/.01)); hk = fk(pc['handoff_s'])
    fc = torch.as_tensor([i for i, n in enumerate(env.action_names) if n.startswith('r_')], device=dev)
    ok = fk(pc['open_s']) if pc.get('open_s') is not None else None
    tt = torch.arange(nf, device=dev, dtype=torch.float32)*.01; d = float(pc.get('standoff_mm', 0.))*1e-3
    if d > 0:
        t0, t1 = pc.get('standoff_in_s', [1., 2.]); t2, t3 = pc['approach_s']
        up = ((tt-t0)/max(1e-6, t1-t0)).clamp(0, 1); down = ((t3-tt)/max(1e-6, t3-t2)).clamp(0, 1)
        sched = d*torch.minimum(up, down)*(tt < hk*.01).float()
    else: sched = torch.zeros(nf, device=dev)
    ta, tb = pc.get('dir_s', [2.2, 3.0]); Wr = torch.as_tensor(env.W_ref['right'], dtype=torch.float32, device=dev)
    v = Wr[fk(ta), :3, 3]-Wr[fk(tb), :3, 3]; n = v/v.norm()
    rel = max(1, fk(pc.get('release_s', .1)))
    env.x_plan = {'hk': hk, 'fc': fc, 'ok': ok, 'orow': (ok*env.per_frame if ok is not None else None), 's': sched, 'n': n, 'rel': rel, 'ap': None}
    ap = pc.get('aperture')
    if ap:   # (12-02, user: "for the approach phase, open the gap between thumb and index fingers bigger to have an easier initial grip")
        # extra thumb-index opening of gap_mm on the reference finger command: direction = the gradient of the thumb-tip / index-tip distance over
        # the 8 thumb + index joints at the reference pose at grad_s (least-norm joint change for gap_mm); ramped in over ramp_s, held, ramped back
        # to the reference over close_s (ends before the handoff, so the RL teacher takes over from the reference finger state)
        import mujoco
        m = env.mjm; dk = mujoco.MjData(m); kq = fk(ap.get('grad_s', 2.6)); qr = env.qpos_ref[kq].cpu().numpy()
        th, ix = m.site('right_thumb_tip').id, m.site('right_index_tip').id
        J = ['r_thumb_cmc_flex', 'r_thumb_cmc_abd', 'r_thumb_mcp', 'r_thumb_ip', 'r_index_finger_mcp_flex', 'r_index_finger_mcp_abd', 'r_index_finger_pip', 'r_index_finger_dip']
        def gap(qq): dk.qpos[:] = qq; mujoco.mj_kinematics(m, dk); return float(np.linalg.norm(dk.site_xpos[th]-dk.site_xpos[ix]))
        g0 = gap(qr); gr = []
        for j in J:
            qq = qr.copy(); qq[m.jnt_qposadr[m.joint(j).id]] += 1e-3; gr.append((gap(qq)-g0)/1e-3)
        gr = np.array(gr); dq = gr*float(ap['gap_mm'])*1e-3/float(gr@gr)
        cols = [env.action_names.index(j) for j in J]
        r0, r1 = ap.get('ramp_s', [1.8, 2.2]); c0, c1 = ap.get('close_s', [2.8, 3.2]); assert c1 <= hk*.01+1e-6, 'aperture must close before the handoff'
        w = torch.minimum(((tt-r0)/max(1e-6, r1-r0)).clamp(0, 1), ((c1-tt)/max(1e-6, c1-c0)).clamp(0, 1))
        env.x_plan['ap'] = {'cols': torch.as_tensor(cols, device=dev), 'dq': torch.as_tensor(dq, dtype=torch.float32, device=dev), 'w': w}
        print('planner aperture: +%.0f mm thumb-index gap (reference %.0f mm at %.2f s), dq %s, ramp %s s, close %s s' % (
            float(ap['gap_mm']), g0*1e3, kq*.01, dict(zip([j[2:] for j in J], np.round(dq, 3).tolist())), [r0, r1], [c0, c1]), flush=True)
    ro = pc.get('approach_rot')
    if ro:   # (12-02, user: "a better approaching angle is to have the camera pointing toward the table"; picked option B of the wrist-camera
        # view search, scratchpad left/tilt): during the approach the right (relabelled: physical left) hand is rotated about a point fixed in
        # the hand (the reference thumb-index midpoint at pivot_s, in the wrist frame) by, in this order, roll_deg about the finger axis (-z of
        # the wrist), the fingers lowered to pitch_deg below horizontal (never raised; about the horizontal axis across the fingers) and
        # heading_deg about the vertical (+ = counter-clockwise seen from above), all in the world frame of the reference command's wrist pose
        # (FK of cmd_sim), ramped in over in_s and back out over out_s (ends before the handoff: the RL teacher takes over from the reference
        # pose). Arm: IK of the R arm to H_meas . Trans(standoff) . D_k . FK(q_ref) (planner_step); the reset starts on the rotated pose too.
        import mujoco
        m = env.mjm; dk = mujoco.MjData(m); kp = fk(ro.get('pivot_s', 2.0)); dk.qpos[:] = env.qpos_ref[kp].cpu().numpy(); mujoco.mj_kinematics(m, dk)
        wb = m.body('right_wrist').id; Rw0 = dk.xmat[wb].reshape(3, 3)
        mid = .5*(dk.site_xpos[m.site('right_thumb_tip').id]+dk.site_xpos[m.site('right_index_tip').id])
        pl = torch.as_tensor(Rw0.T@(mid-dk.xpos[wb]), dtype=torch.float32, device=dev)
        rows = (torch.arange(nf, device=dev)*env.per_frame).clamp(max=len(env.cmd_sim)-1)
        Tc = env.x_ik.fk('R', env.cmd_sim[rows][:, env.x_arm_side['R']].float())
        a0, a1 = ro.get('in_s', [0.2, 1.0]); b0, b1 = ro['out_s']; assert b1 <= hk*.01+1e-6, 'approach_rot must end before the handoff'
        w = torch.minimum(((tt-a0)/max(1e-6, a1-a0)).clamp(0, 1), ((b1-tt)/max(1e-6, b1-b0)).clamp(0, 1))
        fdir = -Tc[:, :3, 2]; zax = torch.zeros_like(fdir); zax[:, 2] = 1.; hax = torch.cross(fdir, zax, dim=1)   # about +hax the fingers rise
        dp = (math.radians(float(ro.get('pitch_deg', 0.)))-torch.asin((-fdir[:, 2]).clamp(-1, 1))).clamp(min=0)
        A = _rodrigues(zax, w*math.radians(float(ro.get('heading_deg', 0.))))@_rodrigues(hax, -w*dp)@_rodrigues(fdir, w*math.radians(float(ro.get('roll_deg', 0.))))
        piv = Tc[:, :3, 3]+(Tc[:, :3, :3]@pl[:, None])[..., 0]
        D = torch.eye(4, device=dev).repeat(nf, 1, 1); D[:, :3, :3] = A; D[:, :3, 3] = piv-(A@piv[..., None])[..., 0]
        env.x_plan['rot'] = {'D': D, 'w': w, 'iters': int(ro.get('ik_iters', 15))}
        km = int(torch.argmax(w)); ang = math.degrees(math.acos(max(-1., min(1., (float(A[km].trace())-1)/2))))
        print('planner approach_rot: heading %+.0f, fingers down to %.0f, roll %+.0f deg about the hand point %s mm (wrist frame), in %s s, out %s s; '
              'total rotation %.0f deg at %.2f s' % (float(ro.get('heading_deg', 0.)), float(ro.get('pitch_deg', 0.)), float(ro.get('roll_deg', 0.)),
                                                     np.round(pl.cpu().numpy()*1e3, 0).tolist(), [a0, a1], [b0, b1], ang, km*.01), flush=True)
    wc = env.xcfg.get('wrist_speed_cap')
    if wc and wc.get('retime', True):   # (12-02) the 1 rad/s wrist cap made the executed wrist lag the plan by 0.3-0.37 rad at 2.0-2.4 s (the
        # demo's fast pronation into the grasp, plan up to 3.5-6 rad/s) with the fingers a few cm from the pipette: expert 87 -> 34 % held. Retime:
        # the nominal planned wrist trajectory (reference command, + approach_rot by IK, nominal holder) rate-limited BACKWARD from the handoff at
        # plan_rad_s (default 0.9 x rad_s) -- moves start earlier and arrive on time; its difference to the nominal plan is added to the wrist
        # joints of every world's planned command (planner_step; the reset starts on it too)
        names = wc.get('joints', ['R_arm_j5', 'R_arm_j6', 'R_arm_j7']); assert all(n.startswith('R_arm') for n in names), names
        ac = [env.action_names.index(n) for n in names]; rc = env.x_arm_side['R'].tolist(); pos = [rc.index(c) for c in ac]
        rows = (torch.arange(hk+1, device=dev)*env.per_frame).clamp(max=len(env.cmd_sim)-1); qs = env.cmd_sim[rows][:, env.x_arm_side['R']].float()
        if env.x_plan.get('rot') is not None: qs, _, _ = env.x_ik.solve('R', env.x_plan['rot']['D'][:hk+1]@env.x_ik.fk('R', qs), qs, qs, iters=env.x_plan['rot']['iters'], margin=0.)
        w = qs[:, pos].cpu().numpy().astype(np.float64); vb = float(wc.get('plan_rad_s', .9*float(wc['rad_s'])))*.01; wb = w.copy()
        for kk in range(hk-1, -1, -1): wb[kk] = wb[kk+1]+np.clip(w[kk]-wb[kk+1], -vb, vb)
        dw = torch.zeros(nf, len(ac), device=dev); dw[:hk+1] = torch.as_tensor(wb-w, dtype=torch.float32, device=dev)
        env.x_plan['rt'] = {'cols': torch.as_tensor(ac, device=dev), 'dw': dw}; dmax = np.abs(wb-w).max(1); on = np.flatnonzero(dmax > .02)
        print('planner wrist retime: %s backward-limited at %.2f rad/s (nominal plan peak %.1f rad/s); leads the plan over %s s, max %.2f rad' % (
            names, vb/.01, float(np.abs(np.diff(w, axis=0)).max()/.01), np.round(on[[0, -1]]*.01, 2).tolist() if len(on) else '-', float(dmax.max())), flush=True)
    print('planner: handoff %.2f s | fingers %s | standoff %.0f mm along %s (in %s s, approach %s s)' % (
        hk*.01, ('open pose of %.2f s held' % (ok*.01)) if ok is not None else 'reference', d*1e3, np.round(n.cpu().numpy(), 2).tolist(),
        pc.get('standoff_in_s', [1., 2.]) if d > 0 else '-', pc.get('approach_s') if d > 0 else '-'), flush=True)


def wcv_init(env):
    """(12-02, user: "let the arm and hand start at this position (wrist position could be changed, but roll and pitch should be fixed), with the
    yaw of wrist varied, put the pipette between thumb and index (1-2 cm randomization), totally abandon the head camera initial detection, and
    totally rely on the wrist camera to approach and grasp"). extras.wcv = {joints {sim joint name: rad} (the real-robot start pose, physical
    names mapped: left_arm_jN -> R_arm_jN, left_<finger> -> r_<finger>), cmd_joints (the commanded values, default = joints), start_s (the
    reference time these episodes start at: the CSV hand orientation = the reference's at 2.3-2.5 s), height_mm (thumb-index midpoint above the
    pipette grasp point; default = the CSV pose's), height_rand_mm, xy_mm (disc radius of the hand offset), yaw_deg (+- wrist yaw about the
    vertical through the grasp point), blend_s [b0, b1] (the start offset decays to 0 over it, cosine)}. Episodes starting at start_s begin with
    the right (physical left) arm at the start pose by IK over the TRUE pipette (+ the random offset), fingers at the CSV values, and the robot's
    pipette estimate = "exactly under the gap" (the nominal hand-relative place; no head camera): the CV corrects it from the first image.
    The planner label = the reference re-anchored with the live estimate + the decaying joint-space start offset (planner_step)."""
    Wc = env.xcfg.get('wcv'); env.x_wcv = None
    if not Wc: return
    import mujoco
    assert getattr(env, 'x_plan', None) is not None, 'wcv needs extras.planner (handoff)'
    m = env.mjm; dev = env.device; d = mujoco.MjData(m); N = env.num_envs; fk_ = lambda s: int(round(float(s)/.01))
    ks = fk_(Wc.get('start_s', 2.4)); hk = env.x_plan['hk']; J = Wc['joints']; JC = Wc.get('cmd_joints') or J
    th, ix, wb, ob = m.site('right_thumb_tip').id, m.site('right_index_tip').id, m.body('right_wrist').id, m.body('right_object').id
    d.qpos[:] = env.qpos_ref[hk].cpu().numpy(); mujoco.mj_kinematics(m, d)   # grasp point: the pipette-axis point nearest the thumb-index midpoint at the handoff
    mid = .5*(d.site_xpos[th]+d.site_xpos[ix]); Ro = d.xmat[ob].reshape(3, 3); po = d.xpos[ob]; ax = Ro[:, 2]; gl = Ro.T@(po+ax*((mid-po)@ax)-po)
    qs = env.qpos_ref[ks].cpu().numpy().copy()
    for n_, v in J.items(): qs[m.jnt_qposadr[m.joint(n_).id]] = float(v)
    d.qpos[:] = qs; mujoco.mj_kinematics(m, d); Rw = d.xmat[wb].reshape(3, 3).copy(); pw = d.xpos[wb].copy(); mid = .5*(d.site_xpos[th]+d.site_xpos[ix])
    gp = d.xpos[ob]+d.xmat[ob].reshape(3, 3)@gl; h0 = float(Wc['height_mm'])*1e-3 if Wc.get('height_mm') is not None else float(mid[2]-gp[2])
    W0 = np.eye(4); W0[:3, :3] = Rw; W0[:3, 3] = pw+(gp+np.array([0., 0., h0])-mid)
    fing = [n_ for n_ in J if n_.startswith('r_')]; arm = ['R_arm_j%d' % i for i in range(1, 8)]
    tf = lambda x_: torch.as_tensor(np.asarray(x_), dtype=torch.float32, device=dev)
    b0, b1 = Wc.get('blend_s', [ks*.01, 3.0]); tt = torch.arange(env.nframes, device=dev, dtype=torch.float32)*.01
    u = ((tt-b0)/max(1e-6, b1-b0)).clamp(0, 1); sched = .5*(1+torch.cos(math.pi*u))
    env.x_wcv = dict(ks=ks, W0=tf(W0), gp=tf(gp), h0=h0, xy=float(Wc.get('xy_mm', 15.))*1e-3, yaw=math.radians(float(Wc.get('yaw_deg', 15.))),
                     hr=float(Wc.get('height_rand_mm', 10.))*1e-3, sched=sched,
                     qa_arm=torch.as_tensor([m.jnt_qposadr[m.joint(n_).id] for n_ in arm], device=dev), arm0=tf([float(J[n_]) for n_ in arm]),
                     qa_f=torch.as_tensor([m.jnt_qposadr[m.joint(n_).id] for n_ in fing], device=dev), f0=tf([float(J[n_]) for n_ in fing]),
                     ac_f=torch.as_tensor([env.action_names.index(n_) for n_ in fing], device=dev), fc0=tf([float(JC.get(n_, J[n_])) for n_ in fing]),
                     on=torch.zeros(N, dtype=torch.bool, device=dev), off=torch.zeros(N, env.nu, device=dev),
                     pert=torch.zeros(N, 4, device=dev))
    wp_ = Wc.get('warp')   # (12-02) {until_s, rate}: the reference clock runs at rate from start_s to until_s (the first yaw-offset worlds pushed the pipette:
    # the CV-driven yaw correction + the reference's own wrist turn exceeded the 1 rad/s cap while the hand was already descending)
    if wp_: env.x_wcv['wk'] = fk_(wp_['until_s']); env.x_wcv['wrate'] = float(wp_.get('rate', .5))
    hc_ = Wc.get('heuristic')   # (12-02, user: "this is bad, actually just use a heuristic planner to reach the grip position (slow and stable), and let
    # the student learn that"): from the start pose, minimum-jerk in the wrist's task space (command space: FK of the arm command): ALIGN at the
    # start height to above the grip pose (xy + yaw + the orientation change) over align_s, DESCEND straight down to it over descend_s, SETTLE
    # (hold) for settle_s; the fingers go from the start pre-shape to the reference's at the handoff during the descent. The grip pose = the
    # reference command's wrist at the handoff, re-anchored with the LIVE CV estimate (so the hand follows the estimate as it converges). Arm
    # IK each step seeded with the previous solution, null space toward the reference's handoff arm configuration (no joint jump at the
    # handoff to the RL teacher). Durations are real time; frames per second = 100 x warp.rate (the clock should reach the handoff at the end).
    if hc_:
        fps_ = 100.*(env.x_wcv['wrate'] if 'wrate' in env.x_wcv else 1.)
        dir_ = hc_.get('mode') == 'direct'; NM = float(hc_.get('move_s', 3.8))*fps_
        NA, NB, NI, NC = [float(hc_.get(k_, v_))*fps_ for k_, v_ in (('align_s', 1.), ('descend_s', 1.6), ('insert_s', 0.), ('settle_s', .4))]
        if dir_: NA, NB, NI = NM, 0., 0.
        tk = fk_(hc_.get('target_s', hk*.01))   # (12-02) the heuristic ends at the reference's pose at target_s (re-anchored); the reference itself plays target_s -> handoff
        if abs(ks+NA+NB+NI+NC-tk) > 1.5: print('WARNING wcv heuristic: start %d + phases %.0f frames != target %d' % (ks, NA+NB+NI+NC, tk), flush=True)
        cH = env.cmd_sim[min(tk*env.per_frame, len(env.cmd_sim)-1)].float().clone(); rc_ = env.x_arm_side['R']; A_ = env.x_plan.get('ap')
        if A_ is not None: cH[A_['cols']] += A_['w'][tk]*A_['dq']   # the planner aperture at target_s (the label continues from it)
        # (12-02) insert: the last part along the reference's own final approach direction (wrist from insert_dir_s to the handoff, command space):
        # descend to a standoff point standoff_mm back along it, then straight in (a vertical descent landed the fingers ON the pipette: 55 % held)
        ta_ = fk_(hc_.get('insert_dir_s', 2.9)); c0_ = env.cmd_sim[min(ta_*env.per_frame, len(env.cmd_sim)-1)].float()
        n0 = env.x_ik.fk('R', c0_[rc_][None])[0][:3, 3]-env.x_ik.fk('R', cH[rc_][None])[0][:3, 3]+1e-9; n0 = n0/n0.norm().clamp(min=1e-6)
        gs_ = hc_.get('grasp_s'); gf_ = hc_.get('grasp_fingers')
        fG = torch.as_tensor([float(gf_[n_]) for n_ in [env.action_names[i] for i in env.x_wcv['ac_f'].tolist()]], dtype=torch.float32, device=dev) if (gs_ and gf_) else None
        env.x_wcv['heur'] = dict(gk=(fk_(gs_) if (gs_ and gf_) else tk), fG=fG, direct=dir_, NM=NM, fc_from=float(hc_.get('finger_close_from', .7)), tk=tk, NA=NA, NB=NB, NI=NI, NC=NC, qnom=cH[rc_].clone(), Tg=env.x_ik.fk('R', cH[rc_][None])[0], fH=cH[env.x_wcv['ac_f']].clone(), iters=int(hc_.get('ik_iters', 10)),
                                 nsr=float(hc_.get('null_rate', .1)), n0=n0, so=float(hc_.get('standoff_mm', 0.))*1e-3)
        print('wcv heuristic: target %.2f s | insert direction (reference %.2f-%.2f s, world, nominal) %s, standoff %.0f mm' % (tk*.01, ta_*.01, tk*.01, np.round(n0.cpu().numpy(), 2).tolist(), float(hc_.get('standoff_mm', 0.))), flush=True)
        env.x_wcv['Ws'] = torch.eye(4, device=dev).repeat(N, 1, 1); env.x_wcv['qprev'] = torch.zeros(N, len(rc_), device=dev)
        env.x_wcv['q0'] = torch.zeros(N, len(rc_), device=dev)
        env.x_wcv['hoff'] = torch.zeros(N, len(rc_), device=dev); env.x_wcv['hcap'] = torch.zeros(N, dtype=torch.bool, device=dev); env.x_wcv['heur']['nh'] = max(1., float(hc_.get('handoff_blend_s', .3))*100.)
        env.x_wcv['heur'].update(nhold=float(hc_.get('handoff_hold_s', 0.))*100., aim=hc_.get('aim', 'command'), gain=float(hc_.get('servo_gain', .06)), servo_from=float(hc_.get('servo_from', .5)),
                                 max_m=float(hc_.get('servo_max_mm', 30.))*1e-3, max_rad=math.radians(float(hc_.get('servo_max_deg', 10.))))
        env.x_wcv['Wsa'] = torch.eye(4, device=dev).repeat(N, 1, 1); env.x_wcv['Dp'] = torch.zeros(N, 3, device=dev); env.x_wcv['Dr'] = torch.zeros(N, 3, device=dev)
        print('wcv heuristic planner: align %.2f s, descend %.2f s, settle %.2f s (%.0f / %.0f / %.0f frames from %.2f s, handoff %.2f s)' % (
            NA/fps_, NB/fps_, NC/fps_, NA, NB, NC, ks*.01, hk*.01), flush=True)
    d.qpos[:] = qs; mujoco.mj_kinematics(m, d)
    print('wcv start: %d joints from the real pose at %.2f s | thumb-index midpoint %.0f mm above the grasp point (%.0f mm along the pipette from its origin) '
          '| hand offset disc %.0f mm, yaw +-%.0f deg, height +-%.0f mm | start offset blended out over %s s' % (
              len(J), ks*.01, h0*1e3, 1e3*np.linalg.norm(gl), Wc.get('xy_mm', 15.), float(Wc.get('yaw_deg', 15.)), float(Wc.get('height_rand_mm', 10.)), [b0, b1]), flush=True)


def wcv_prior(env, ids, frames):
    """(12-02) wcv episodes (frames == start_s): draw the hand offset (disc xy, yaw, height) and set the robot's pipette estimate to "exactly
    under the gap" (no head camera); called before the reset's arm IK so the re-anchored command starts from this estimate."""
    Wc = getattr(env, 'x_wcv', None)
    if Wc is None: return
    h = env.x_hold['stand']; dev = env.device
    if getattr(env, 'x_cvest', None) is None: env.x_cvest = {'dm': h['dm'].clone(), 'thm': h['thm'].clone()}
    env.x_cvest['dm'][ids] = h['dm'][ids]; env.x_cvest['thm'][ids] = h['thm'][ids]   # the CV's own estimate (the student's input; cv_step updates it)
    if Wc.get('privileged'):   # (12-02, user: "this planner has privileged information of where the hand and pipette are") the expert (planner +
        # teacher re-anchoring) uses the TRUE placement; the student only sees env.x_cvest
        h['dm'][ids] = h['d'][ids]; h['thm'][ids] = h['th'][ids]
    sel = frames == Wc['ks']; Wc['on'][ids] = sel
    if not bool(sel.any()): return
    w = ids[sel]; n = len(w); g_ = env.gen
    r_ = Wc['xy']*torch.sqrt(torch.rand(n, device=dev, generator=g_)); a_ = 2*math.pi*torch.rand(n, device=dev, generator=g_)
    dp = torch.stack([r_*torch.cos(a_), r_*torch.sin(a_)], 1); dyaw = Wc['yaw']*(2*torch.rand(n, device=dev, generator=g_)-1)
    dz = Wc['hr']*(2*torch.rand(n, device=dev, generator=g_)-1); Wc['pert'][w] = torch.cat([dp, dz[:, None], dyaw[:, None]], 1)
    one = torch.ones(n, device=dev); Ht = _H(one, h['d'][w], h['th'][w], h['c']); P = _H(one, dp, dyaw, Wc['gp'])
    # prior: the pipette at the nominal hand-relative place, H(dm, thm) = Ht . P (a rotation th + dyaw about the vertical + a translation)
    cxy = h['c'][:2]; HP = Ht@P; img = (HP[:, :2, :2]@cxy[:, None])[..., 0]+HP[:, :2, 3]
    E = env.x_cvest if Wc.get('privileged') else h
    E['dm'][w] = img-cxy; E['thm'][w] = h['th'][w]+dyaw
    if not Wc.get('privileged'): env.x_cvest['dm'][w] = E['dm'][w]; env.x_cvest['thm'][w] = E['thm'][w]
    for k_ in ('dm0', 'thm0'):   # the CV's gate reference (cv_step max_mm / max_deg): the prior
        if h.get(k_) is not None: h[k_][w] = E[k_[:-1]][w]
    if getattr(env, 'x_cv', None) is not None: env.x_cv['nupd'][w] = 0; env.x_cv['nin'][w] = 0.


def wcv_reset(env, ids, frames, q):
    """(12-02) wcv episodes: start pose by IK over the TRUE pipette + the drawn hand offset, CSV fingers; q = the reset qpos rows (modified in
    place); command path set to the start command; the planner's start offset stored (label = start command at start_s exactly)."""
    Wc = getattr(env, 'x_wcv', None)
    if Wc is None: return
    sel = frames == Wc['ks']
    if not bool(sel.any()): return
    w = ids[sel]; n = len(w); dev = env.device; h = env.x_hold['stand']; pe = Wc['pert'][w]
    one = torch.ones(n, device=dev); Ht = _H(one, h['d'][w], h['th'][w], h['c'])                       # nominal -> true pipette placement
    P = _H(one, pe[:, :2], pe[:, 3], Wc['gp']); P[:, 2, 3] += pe[:, 2]                                 # hand offset about the nominal grasp point
    Wt = Ht@P@Wc['W0'][None]
    cols = env.x_arm_side['R']; seed = Wc['arm0'][None].expand(n, -1).contiguous()
    qa, rp, rr = env.x_ik.solve('R', Wt, seed, seed, iters=40, margin=0.)
    Wc['ik_res'] = (float(rp.max()), float(rr.max()))
    row = (frames[sel]*env.per_frame).clamp(max=len(env.cmd_sim)-1); c = env.cmd_sim[row].clone()
    qc, _, _ = env.x_ik.solve('R', Wt@torch.linalg.inv(env.x_ik.fk('R', env.qpos_ref[frames[sel]][:, env.aq[cols]].float()))@env.x_ik.fk('R', c[:, cols]),
                              c[:, cols], c[:, cols], iters=40, margin=0.)   # the command whose FK carries the same feed-forward offset as the reference's
    sl = sel.nonzero().squeeze(-1)
    qrow = q[sl]; qrow[:, Wc['qa_arm']] = qa; qrow[:, Wc['qa_f']] = Wc['f0'][None]; q[sl] = qrow
    cs = c.clone(); cs[:, cols] = qc; cs[:, Wc['ac_f']] = Wc['fc0'][None]
    # command path: start exactly at the start command; the planner adds off x sched(k) to its label (re-anchored reference + aperture + retime)
    hd = env.x_hdelta[w].clone(); A = env.x_plan.get('ap')
    if A is not None: hd[:, A['cols']] += A['w'][frames[sel]][:, None]*A['dq'][None]
    Wc['off'][w] = cs-(c+hd); env.x_hdelta[w] = cs-c
    if Wc.get('heur') is not None:   # (12-02) heuristic planner state: the ACTUAL start wrist (FK of the arm qpos), the command seed, and the command-vs-actual
        # offset at the start (gravity feed-forward of the command: the integral servo starts from it, so the first command is the start command)
        Wc['Ws'][w] = env.x_ik.fk('R', qc); Wc['qprev'][w] = qc; Wc['q0'][w] = qc; Wc['hcap'][w] = False; Wc['hoff'][w] = 0.
        Ta_ = env.x_ik.fk('R', qa); Tc_ = env.x_ik.fk('R', qc); Wc['Wsa'][w] = Ta_   # (12-03) aim 'actual': the actual start wrist; the correction starts at command - actual
        Wc['Dp'][w] = Tc_[:, :3, 3]-Ta_[:, :3, 3]; Wc['Dr'][w] = _rlog(Tc_[:, :3, :3]@Ta_[:, :3, :3].transpose(1, 2))
    ia = env.x_arm; ca = cs[:, ia].clamp(env.x_alo, env.x_ahi)
    env.x_prev_arm[w] = ca; env.x_tick[w] = ca; env.x_tickq[w] = ca; cc = cs.clone(); cc[:, ia] = ca; env.ctrl[w] = torch.clamp(cc, env.lo, env.hi)
    if getattr(env, 'x_prev_fing', None) is not None: env.x_prev_fing[w] = env.ctrl[w][:, env.finger_mask]


def planner_step(env, k, q_seed, Hs):
    P = env.x_plan; pre = k < P['hk']
    if P['ok'] is not None:   # fingers: open pose held until the handoff, released linearly over rel frames after it
        w = torch.where(pre, torch.ones_like(k, dtype=torch.float32), (1.-(k-P['hk']).float()/P['rel']).clamp(0, 1))*(k >= P['ok']).float()
        fc = P['fc']; dfc = env.cmd_sim[P['orow']][fc][None]-q_seed[:, fc]
        env.x_hdelta[:, fc] = env.x_hdelta[:, fc]+w[:, None]*dfc
    A = P.get('ap')
    if A is not None:   # (12-02) wider thumb-index aperture during the approach, back to the reference before the handoff
        wa = (A['w'][k]*pre.float())[:, None]; env.x_hdelta[:, A['cols']] = env.x_hdelta[:, A['cols']]+wa*A['dq'][None]
    s = P['s'][k]; Ro = P.get('rot'); act = pre & (s > 0)
    if Ro is not None: act = act | (pre & (Ro['w'][k] > 0))
    if act.any():   # pre-grasp standoff of the right (physical left) wrist, in the measured holder frame; (12-02) + the approach rotation
        cols = env.x_arm_side['R']; qs = q_seed[act][:, cols]; T = env.x_ik.fk('R', qs)
        S = torch.eye(4, device=env.device).repeat(int(act.sum()), 1, 1); S[:, :3, 3] = s[act, None]*P['n'][None]
        if Ro is not None: T = Ro['D'][k[act]]@T
        q, _, _ = env.x_ik.solve('R', Hs['stand'][act]@S@T, qs, qs, iters=(Ro['iters'] if Ro is not None else 6), margin=0.)
        dq = env.x_hdelta[act]; dq[:, cols] = q-qs; env.x_hdelta[act] = dq
    Rt = P.get('rt')
    if Rt is not None:   # (12-02) wrist retime (planner_init): the backward rate-limited wrist trajectory, before the handoff
        env.x_hdelta[:, Rt['cols']] = env.x_hdelta[:, Rt['cols']]+Rt['dw'][k]*pre.float()[:, None]
    Wc = getattr(env, 'x_wcv', None)
    if Wc is not None and Wc.get('heur') is None:   # (12-02) wcv start: the start offset (start pose vs the re-anchored reference at start_s), cosine-decayed over blend_s
        env.x_hdelta = env.x_hdelta+Wc['off']*(Wc['sched'][k]*(Wc['on'] & pre).float())[:, None]
    hon = (Wc['on'] & (k < Wc['heur']['gk'])) if (Wc is not None and Wc.get('heur') is not None) else None   # (12-03) gk = the end of the scripted grasp (= tk without one)
    if hon is not None and bool(hon.any()):   # (12-02) heuristic planner (wcv_init): align, descend, (insert), settle -> the reference pose at target_s
        Hh = Wc['heur']; w = hon.nonzero().squeeze(-1); kk = k[w]; tau = (kk-Wc['ks']).float()
        mj = lambda x_: (lambda c_: c_*c_*c_*(10-15*c_+6*c_*c_))(x_.clamp(0, 1))
        if Hh['direct']:   # (12-03, user: "directly go from the csv hand pose to the grip rather than stop somewhere in the middle"): one min-jerk move
            sM = mj(tau/Hh['NM']); sA = sM; sB = torch.zeros_like(tau); sI = torch.zeros_like(tau)
        else:
            sA = mj(tau/Hh['NA']); sB = mj((tau-Hh['NA'])/Hh['NB']); sI = mj((tau-Hh['NA']-Hh['NB'])/max(Hh['NI'], 1e-6)) if Hh['NI'] > 0 else torch.ones_like(tau)
        # PRIVILEGED (user: "this planner has privileged information of where the hand and pipette are"): the grip pose re-anchored with the
        # holder estimate = the TRUE placement (wcv.privileged; + the episode's grip-location draw), in COMMAND space like the reference's
        # re-anchoring (FK of the arm command), so the last planner command IS the teacher's base command at the handoff (no jump)
        aim_ = Hh['aim'] == 'actual'
        if aim_:   # (12-03, user: "it didn't aim to the pipette correctly, it has the privileged information of where the pipette is"): the target =
            # the reference's wrist at target_s relative to the pipette, placed on the pipette's CURRENT pose (tracked planar pose + its height
            # change; no grip-location draw), in the ACTUAL wrist space, from the actual start wrist; the command is corrected by an integral of
            # the true wrist error (Dp / Dr, world frame) -- the arm's own errors (encoder offsets, gains, sag) no longer move the grip
            h_ = env.x_hold['stand']; Ht = _H(torch.ones(len(w), device=env.device), h_['dm'][w], h_['thm'][w], h_['c'])
            if Wc.get('dz') is not None: Ht[:, 2, 3] += Wc['dz'][w]
            Wg = Ht@env.W_ref['right'][Hh['tk']][None].float(); Ws = Wc['Wsa'][w]
        else:
            Wg = holder_T(env, 'stand', torch.full_like(kk, Hh['tk']), w, meas=True)@Hh['Tg'][None]; Ws = Wc['Ws'][w]
        ps, pg = Ws[:, :3, 3], Wg[:, :3, 3]; th_ = env.x_hold['stand']['thm'][w]; c_, s_ = torch.cos(th_), torch.sin(th_)
        n_ = torch.stack([c_*Hh['n0'][0]-s_*Hh['n0'][1], s_*Hh['n0'][0]+c_*Hh['n0'][1], Hh['n0'][2].expand_as(c_)], -1)   # the approach direction, rotated with the placement
        pso = pg+Hh['so']*n_; pa = pso.clone(); pa[:, 2] = ps[:, 2]                                                      # standoff point, the point above it at the start height
        if Hh['direct']: pa = pg.clone()   # straight line start -> grip (position and orientation together)
        Tt = torch.eye(4, device=env.device).repeat(len(w), 1, 1); Tt[:, :3, 3] = ps+sA[:, None]*(pa-ps)+sB[:, None]*(pso-pa)+sI[:, None]*(pg-pso)
        Tt[:, :3, :3] = Ws[:, :3, :3]@_rexp(sA[:, None]*_rlog(Ws[:, :3, :3].transpose(1, 2)@Wg[:, :3, :3]))
        if aim_:   # the desired ACTUAL wrist -> the command target: + the integral correction (from servo_from of the move on; starts at the command-vs-actual offset)
            Wa = env._poses('right')[0][w]; tot_ = max(1., Hh['NA']+Hh['NB']+Hh['NI']); st = (tau >= Hh['servo_from']*tot_).float()[:, None]
            Dp = Wc['Dp'][w]+Hh['gain']*st*(Tt[:, :3, 3]-Wa[:, :3, 3]); Dr = Wc['Dr'][w]+Hh['gain']*st*_rlog(Tt[:, :3, :3]@Wa[:, :3, :3].transpose(1, 2))
            Dp = Dp*(Hh['max_m']/Dp.norm(dim=1, keepdim=True).clamp(min=Hh['max_m'])); Dr = Dr*(Hh['max_rad']/Dr.norm(dim=1, keepdim=True).clamp(min=Hh['max_rad']))
            Wc['Dp'][w] = Dp; Wc['Dr'][w] = Dr; Tt = Tt.clone(); Tt[:, :3, 3] = Tt[:, :3, 3]+Dp; Tt[:, :3, :3] = _rexp(Dr)@Tt[:, :3, :3]
        sN = mj(tau/max(1., Hh['NA']+Hh['NB']+Hh['NI'])); q0 = Wc['q0'][w]; qn = q0+sN[:, None]*(Hh['qnom'][None]-q0)   # null space: start config -> the reference's, gradually
        seed = Wc['qprev'][w]; qn = seed+Hh['nsr']*(qn-seed)   # a gentle null-space pull (the full one fought the task: label jitter 0.1-1.7 rad/s step to step)
        q, _, _ = env.x_ik.solve('R', Tt, seed, qn, iters=Hh['iters'], margin=0.); Wc['qprev'][w] = q
        row = (kk*env.per_frame).clamp(max=len(env.cmd_sim)-1); c = env.cmd_sim[row]; cols = env.x_arm_side['R']; hd = env.x_hdelta[w]
        sF = sI if Hh['NI'] > 0 else sB   # fingers: open (start pre-shape) until the insert, then the reference's handoff pre-shape
        if Hh['direct']: sF = mj((tau-Hh['fc_from']*Hh['NM'])/max(1e-6, Hh['NM']+Hh['NC']-Hh['fc_from']*Hh['NM']))   # direct: fingers open until fc_from of the move, closed by the end of the settle
        fc_ = Wc['fc0'][None]+sF[:, None]*(Hh['fH'][None]-Wc['fc0'][None])
        if Hh['fG'] is not None:   # (12-03, user: "isn't rf5 directly starts from the grip"): the planner also closes the hand, slowly, from the pre-grasp at
            # target_s to grasp_fingers (Rf5's own median finger command at grasp_s) over [target_s, grasp_s], arm held at the grip; Rf5 from grasp_s
            sG = mj((kk-Hh['tk']).float()/max(1., Hh['gk']-Hh['tk'])); fc_ = fc_+sG[:, None]*(Hh['fG'][None]-fc_)
        hd[:, cols] = q-c[:, cols]; hd[:, Wc['ac_f']] = fc_-c[:, Wc['ac_f']]; env.x_hdelta[w] = hd
    if hon is not None and bool((Wc['on'] & ~hon).any()):   # (12-02) after the heuristic (target_s): its last arm command vs the base command from
        # then on (holder IK from the reference command; a different null-space solution in a few worlds, up to 0.4 rad):
        # captured at the first step after it, cosine-decayed over handoff_blend_s
        Hh = Wc['heur']; cols = env.x_arm_side['R']; w = (Wc['on'] & ~hon).nonzero().squeeze(-1); kk = k[w]
        row = (kk*env.per_frame).clamp(max=len(env.cmd_sim)-1); base = env.cmd_sim[row][:, cols]+env.x_hdelta[w][:, cols]
        new_ = ~Wc['hcap'][w]
        if bool(new_.any()): wn = w[new_]; Wc['hoff'][wn] = Wc['qprev'][wn]-base[new_]; Wc['hcap'][wn] = True
        u = ((kk-Hh['gk']-Hh['nhold']).float()/Hh['nh']).clamp(0, 1); sh = .5*(1+torch.cos(math.pi*u))   # held handoff_hold_s, then decayed over handoff_blend_s
        hd = env.x_hdelta[w]; hd[:, cols] += Wc['hoff'][w]*sh[:, None]; env.x_hdelta[w] = hd


def _track_true(env, k):
    """(12-02, wcv.privileged) before the handoff the expert's stand estimate (dm, thm) = the pipette's CURRENT planar pose (it rolls / slides on
    the tilted table: 85 / 256 worlds moved > 5 mm before the grasp, the planner aimed at the reset place -> 76 % held); frozen from the handoff"""
    h = env.x_hold['stand']; pre = k < env.x_plan['hk']
    if not bool(pre.any()): return
    Wc = env.x_wcv
    if 'trk' not in Wc:   # the pipette's long axis (body z) and origin at its reset place, nominal (no holder offset)
        import mujoco
        m = env.mjm; d_ = mujoco.MjData(m); d_.qpos[:] = env.qpos_ref[0].cpu().numpy(); mujoco.mj_kinematics(m, d_); ob_ = m.body('right_object').id
        Wc['trk'] = dict(ob=ob_, p0=torch.as_tensor(d_.xpos[ob_], dtype=torch.float32, device=env.device), a0=float(np.arctan2(d_.xmat[ob_].reshape(3, 3)[1, 2], d_.xmat[ob_].reshape(3, 3)[0, 2])))
    T_ = Wc['trk']; ax = env.xmat[:, T_['ob']][..., :, 2] if env.xmat.dim() == 4 else env.xmat[:, T_['ob']].view(-1, 3, 3)[:, :, 2]
    th = torch.atan2(ax[:, 1], ax[:, 0])-T_['a0']; th = torch.atan2(torch.sin(th), torch.cos(th)); c = h['c']   # yaw of the long axis (a roll about it does not change it)
    ca, sa = torch.cos(th), torch.sin(th); r = (T_['p0'][:2]-c[:2])[None]; rr = torch.stack([ca*r[:, 0]-sa*r[:, 1], sa*r[:, 0]+ca*r[:, 1]], -1)
    d = env.xpos[:, T_['ob'], :2]-c[:2][None]-rr
    dz = env.xpos[:, T_['ob'], 2]-T_['p0'][2]; Wc['dz'] = torch.where(pre, dz, Wc['dz']) if Wc.get('dz') is not None else torch.where(pre, dz, torch.zeros_like(dz))
    h['dm'] = torch.where(pre[:, None], d, h['dm']); h['thm'] = torch.where(pre, th, h['thm'])


def holder_step(env, k):
    """Per control step: the IK correction of the demo's arm command for the moved holders (applied in arm_command)."""
    if not getattr(env, 'x_hold', None): return
    Wc_ = getattr(env, 'x_wcv', None)
    if Wc_ is not None and Wc_.get('privileged') and Wc_.get('track', True): _track_true(env, k)   # (12-02) privileged expert: the pipette's current pose
    row = (env.frame*env.per_frame).clamp(max=len(env.cmd_sim)-1); q_seed = env.cmd_sim[row]
    for h_ in env.x_hold.values():
        if h_.get('ref') is not None: _meas_blend(env, h_, k)   # (12-02) refined (wrist camera) estimate blended in
    cv_step(env, k)   # (12-02) CV approach: live wrist-camera estimate of the stand offset
    Hs = {n: holder_T(env, n, k, meas=True) for n in env.x_hold}
    active = (env.x_hold['stand']['w'][k] > 0) | (env.x_hold['rack']['w'][k] > 0)
    env.x_hdelta.zero_()
    if active.any():
        dq = _arm_delta(env, q_seed[active], {n: T[active] for n, T in Hs.items()}); env.x_hdelta[active] = dq
    if getattr(env, 'x_plan', None) is not None: planner_step(env, k, q_seed, Hs)   # (12-02) scripted approach planner


def _grip_T(h, w, ids=None):
    """(12-02, user: "some variation of the initial pipette location and initial hand grip location on the pipette could be randomized")
    extras.holder.grip {axis_mm, roll_deg}: per episode the hand grips the pipette shifted along its long axis (uniform +-axis_mm) and rolled
    about it (+-roll_deg); a nominal-world transform about the pipette's rest pose, applied to the hand only (arm start IK at the reset, and
    the re-anchored command, both scaled by the holder weight w), never to the pipette, its place, or the reference used by the rewards."""
    G = h['grip']; sl = slice(None) if ids is None else ids; ax, ro = G['ax'][sl]*w, G['roll'][sl]*w; a = G['a']; p0 = G['p0']; n = ax.shape[0]
    K = torch.zeros(3, 3, device=a.device); K[0, 1], K[0, 2], K[1, 0], K[1, 2], K[2, 0], K[2, 1] = -a[2], a[1], a[2], -a[0], -a[1], a[0]
    s, c = torch.sin(ro)[:, None, None], torch.cos(ro)[:, None, None]
    R = torch.eye(3, device=a.device)[None]+s*K[None]+(1-c)*(K@K)[None]
    T = torch.eye(4, device=a.device).repeat(n, 1, 1); T[:, :3, :3] = R
    T[:, :3, 3] = p0[None]-(R@p0[None, :, None])[..., 0]+ax[:, None]*a[None]
    return T


def _meas_blend(env, h, k, ids=None):
    """(12-02) extras.holder.meas_refine {at_s, blend_s, xy_mm, yaw_deg}: the "CV method" for the approach -- the coarse head-camera estimate
    (meas_xy_mm / meas_yaw_deg) drives the reach; from at_s (the wrist ~10-15 cm from the pipette, the D405's working range) a wrist-camera
    fit of the pipette refines it to xy_mm / yaw_deg error, blended in linearly over blend_s; the re-anchored command follows the estimate."""
    R_ = h['ref']; sl = slice(None) if ids is None else ids
    w = ((k.float()-R_['k0'])/R_['nb']).clamp(0, 1)
    h['dm'][sl] = h['dm0'][sl]+w[:, None]*(h['dmr'][sl]-h['dm0'][sl]); h['thm'][sl] = h['thm0'][sl]+w*(h['thmr'][sl]-h['thm0'][sl])


def holder_reset(env, ids, frames):
    """Sample per-episode holder offsets, move the holder geoms, and make the start state consistent (arms by IK, held / seated objects rigidly)."""
    if not getattr(env, 'x_hold', None) or not len(ids): return
    n = len(ids); dev = env.device; gpos, gquat = env.mf['geom_pos'], env.mf['geom_quat']; XE = getattr(env, 'x_ego', None)
    wg = env.x_wg; gpos[ids[:, None], wg[None]] = env.g0['geom_pos'][wg]; gquat[ids[:, None], wg[None]] = env.g0['geom_quat'][wg]   # (11-17 b) base poses (tilt below)
    if XE is not None: XE['j'][ids] = torch.randint(len(XE['E']), (n,), device=dev, generator=env.gen)
    XS = getattr(env, 'x_scan', None)
    if XS is not None:
        XS['j'][ids] = torch.randint(XS['n'], (n,), device=dev, generator=env.gen); js = XS['j'][ids]
    for name, h in env.x_hold.items():
        h['d'][ids] = h['xy']*(2*torch.rand(n, 2, device=dev, generator=env.gen)-1); h['th'][ids] = h['yaw']*(2*torch.rand(n, device=dev, generator=env.gen)-1)
        nf_ = float((env.xcfg.get('holder') or {}).get(name+'_yaw_neg_frac', 0.))   # (11-15, pickup) this fraction of worlds draws the yaw from [-yaw, 0] only (hard side)
        if nf_ > 0:
            sel_ = torch.rand(n, device=dev, generator=env.gen) < nf_; h['th'][ids] = torch.where(sel_, -h['th'][ids].abs(), h['th'][ids])
        if h.get('tilt') is not None:   # (11-17 b) table tilt, uniform +- [pitch, roll]
            h['tilt'][ids] = (2*torch.rand(n, 2, device=dev, generator=env.gen)-1)*torch.as_tensor(h['tilt_r'], dtype=torch.float32, device=dev)
        if name == 'rack' and getattr(env, 'x_holes', None) is not None:
            X = env.x_holes; X['idx'][ids] = torch.randint(len(X['pairs']), (n,), device=dev, generator=env.gen)
            fp = getattr(env, 'x_hole_fixed', None)
            if fp is not None: X['idx'][ids] = fp[ids]
        if XS is not None:   # (11-12) the bank row's scene
            h['d'][ids] = XS[name][js, :2]; h['th'][ids] = XS[name][js, 2]
            if name == 'rack' and getattr(env, 'x_holes', None) is not None: env.x_holes['idx'][ids] = XS['pair'][js]
        fx = getattr(env, 'x_hold_fixed', None)   # diagnostics only: per-world fixed offsets {name: (d (N, 2) m, th (N,) rad)}
        if fx and name in fx: h['d'][ids] = fx[name][0][ids]; h['th'][ids] = fx[name][1][ids]
        if XS is not None:   # (11-12) the scan network's prediction for this row's scene
            h['dm'][ids] = XS['p'+name][js, :2]; h['thm'][ids] = XS['p'+name][js, 2]
        elif XE is not None:   # (11-11) head-camera estimate: a row of the estimator's error model (+ the extra randomisation)
            e = XE['E'][XE['j'][ids]][:, (0 if name == 'stand' else 3):][:, :3]
            h['dm'][ids] = h['d'][ids]+e[:, :2]+XE['xy']*torch.randn(n, 2, device=dev, generator=env.gen); h['thm'][ids] = h['th'][ids]+e[:, 2]+XE['yaw']*torch.randn(n, device=dev, generator=env.gen)
        else:
            h['dm'][ids] = h['d'][ids]+h['m_xy']*torch.randn(n, 2, device=dev, generator=env.gen); h['thm'][ids] = h['th'][ids]+h['m_yaw']*torch.randn(n, device=dev, generator=env.gen)
        if h.get('ref') is not None:   # (12-02) meas_refine: coarse estimate kept in dm0, refined (wrist camera) estimate drawn, blend by frame
            R_ = h['ref']; h['dm0'][ids] = h['dm'][ids]; h['thm0'][ids] = h['thm'][ids]
            h['dmr'][ids] = h['d'][ids]+R_['xy']*torch.randn(n, 2, device=dev, generator=env.gen); h['thmr'][ids] = h['th'][ids]+R_['yaw']*torch.randn(n, device=dev, generator=env.gen)
            _meas_blend(env, h, frames, ids)
        if h.get('cv') is not None:   # (12-02) CV approach: dm0 = head camera; episodes started after the CV window opened begin with a converged-CV-like
            # estimate (mid_xy_mm / mid_yaw_deg; sim only: deployment starts at frame 0), the CV then keeps updating until freeze_s
            V_ = h['cv']; h['dm0'][ids] = h['dm'][ids]; h['thm0'][ids] = h['thm'][ids]; late = (frames.float() >= V_['k0'])
            h['cvb'][ids] = V_['bxy']*torch.randn(n, 2, device=dev, generator=env.gen); h['cvbt'][ids] = V_['byaw']*torch.randn(n, device=dev, generator=env.gen)
            dmc = h['d'][ids]+V_['xy']*torch.randn(n, 2, device=dev, generator=env.gen); thc = h['th'][ids]+V_['yaw']*torch.randn(n, device=dev, generator=env.gen)
            h['dm'][ids] = torch.where(late[:, None], dmc, h['dm'][ids]); h['thm'][ids] = torch.where(late, thc, h['thm'][ids])
            if getattr(env, 'x_cv', None) is not None: env.x_cv['nupd'][ids] = late.long(); env.x_cv['nin'][ids] = 0.
        if h.get('dzm') is not None:   # table height relative to the robot = -(robot base offset), measured with table_meas_mm noise
            bz_ = env.base_offz[ids] if getattr(env, 'base_offz', None) is not None else torch.zeros(n, device=dev)
            h['dzm'][ids] = -bz_+h['m_z']*torch.randn(n, device=dev, generator=env.gen)
        Hfull = _H(torch.ones(n, device=dev), h['d'][ids], h['th'][ids], h['c'])
        g = h['g']
        if not len(g): continue   # (11-14) no holder geometry (pickup task: the pipette's table place)
        p0 = env.g0['geom_pos'][g]; q0 = env.g0['geom_quat'][g]
        gpos[ids[:, None], g[None]] = (Hfull[:, None, :3, :3]@p0[None, :, :, None])[..., 0]+Hfull[:, None, :3, 3]
        qz = torch.stack([torch.cos(h['th'][ids]/2), torch.zeros(n, device=dev), torch.zeros(n, device=dev), torch.sin(h['th'][ids]/2)], -1)
        gquat[ids[:, None], g[None]] = _qmul(qz[:, None].expand(-1, len(g), -1), q0[None].expand(n, -1, -1))
        # MJWarp never recomputes the world body's (static) geom poses in kinematics (checked 11-05: per-world geom_pos changed, geom_xpos
        # stayed): write the data-side poses too; they persist because nothing overwrites them
        gx, gm = env.wp.to_torch(env.d.geom_xpos), env.wp.to_torch(env.d.geom_xmat)
        gx[ids[:, None], g[None]] = gpos[ids[:, None], g[None]]
        gm[ids[:, None], g[None]] = _qmat(gquat[ids[:, None], g[None]]).reshape(gm[ids[:, None], g[None]].shape)
    hs = env.x_hold.get('stand')
    if hs is not None and hs.get('tilt') is not None:   # (11-17 b) the table and everything on it, tilted about the pipette's start point on the table top
        piv = torch.cat([hs['c'][None, :2]+hs['d'][ids], torch.full((n, 1), hs['ztab'], device=dev)], 1); one = torch.ones(n, device=dev)
        Tt = _tilt_T(one, hs['tilt'][ids], piv); p_ = gpos[ids[:, None], wg[None]]
        gpos[ids[:, None], wg[None]] = (Tt[:, None, :3, :3]@p_[..., None])[..., 0]+Tt[:, None, :3, 3]
        gquat[ids[:, None], wg[None]] = _qmul(_tilt_q(one, hs['tilt'][ids])[:, None].expand(-1, len(wg), -1), gquat[ids[:, None], wg[None]])
        gx, gm = env.wp.to_torch(env.d.geom_xpos), env.wp.to_torch(env.d.geom_xmat)
        gx[ids[:, None], wg[None]] = gpos[ids[:, None], wg[None]]
        gm[ids[:, None], wg[None]] = _qmat(gquat[ids[:, None], wg[None]]).reshape(gm[ids[:, None], wg[None]].shape)
    if XS is not None:   # (11-12) objects still in their holder: the bank row's slack (the scan shows it) instead of the DR draw
        qr = env.qpos_ref[frames]
        for sd, key in (('right', 'pip_slack'), ('left', 'tube_slack')):
            sel = frames < env.f_pre[sd]
            if not bool(sel.any()): continue
            w = ids[sel]; a = env.obj_q[sd]; sl = XS[key][js[sel]]
            env.qpos[w, a:a+2] = qr[sel, a:a+2]+sl[:, :2]; env.qpos[w, a+2] = qr[sel, a+2]
            qz = torch.stack([torch.cos(sl[:, 2]/2), torch.zeros_like(sl[:, 2]), torch.zeros_like(sl[:, 2]), torch.sin(sl[:, 2]/2)], -1)
            env.qpos[w, a+3:a+7] = _qmul(qz, qr[sel, a+3:a+7])
    wcv_prior(env, ids, frames)   # (12-02) wcv start: the hand offset and the "under the gap" estimate (before the re-anchored command below)
    # consistent start: arms by IK toward the moved targets, objects rigidly with their holder / hand, carrier with the pipette
    Hs = {nm: holder_T(env, nm, frames, ids) for nm in env.x_hold}
    q = env.qpos[ids]; qa = env.qpos_ref[frames][:, env.aq]
    Ha = Hs
    if getattr(env, 'base_offz', None) is not None and not getattr(env, 'bz_ramp', True) and 'stand' in Hs:   # (11-17 b) the base is already
        # offset at the reset: the arm reaches the (table-fixed) targets from the raised / lowered base (as the re-anchored command will)
        Ha = dict(Hs); T_ = Hs['stand'].clone(); T_[:, 2, 3] = T_[:, 2, 3]-env.x_hold['stand']['w'][frames]*env.base_offz[ids]; Ha['stand'] = T_
    Hg = Ha
    if hs is not None and hs.get('grip') is not None:   # (12-02) the hand starts at its randomized grip location on the pipette (arms only)
        G = hs['grip']; G['ax'][ids] = G['ax_r']*(2*torch.rand(n, device=dev, generator=env.gen)-1); G['roll'][ids] = G['roll_r']*(2*torch.rand(n, device=dev, generator=env.gen)-1)
        Hg = dict(Ha); Hg['stand'] = Ha['stand']@_grip_T(hs, hs['w'][frames]*G['ramp'][frames], ids)
    Pr = (getattr(env, 'x_plan', None) or {}).get('rot'); itr = None
    if Pr is not None:   # (12-02) planner approach rotation: episodes started during the approach begin on the rotated hand pose (arm and command)
        Dr = Pr['D'][frames.clamp(max=Pr['D'].shape[0]-1)]; Hg = dict(Hg); Hg['stand'] = Hg['stand']@Dr; itr = {'R': Pr['iters']}
    dq = _arm_delta(env, qa, Hg, itr); q[:, env.aq[env.x_arm]] += dq[:, env.x_arm]
    # the command path starts from the re-anchored command too (else the rate limit drags the arm back toward the nominal command for ~0.1 s)
    Hm = {nm: holder_T(env, nm, frames, ids, meas=True) for nm in env.x_hold}
    if Pr is not None: Hm['stand'] = Hm['stand']@Dr
    row = (frames*env.per_frame).clamp(max=len(env.cmd_sim)-1); c = env.cmd_sim[row]; dqc = _arm_delta(env, c, Hm, itr)
    Rt = (getattr(env, 'x_plan', None) or {}).get('rt')
    if Rt is not None:   # (12-02) wrist retime: episodes started before the handoff begin on the retimed wrist (arm state and command path)
        dw = Rt['dw'][frames.clamp(max=Rt['dw'].shape[0]-1)]*(frames < env.x_plan['hk']).float()[:, None]
        dqc[:, Rt['cols']] += dw; q[:, env.aq[Rt['cols']]] += dw
    env.x_hdelta[ids] = dqc; ca = (c+dqc)[:, env.x_arm].clamp(env.x_alo, env.x_ahi)
    env.x_prev_arm[ids] = ca; env.x_tick[ids] = ca; env.x_tickq[ids] = ca; cc = c+dqc; cc[:, env.x_arm] = ca; env.ctrl[ids] = torch.clamp(cc, env.lo, env.hi)
    for nm, h in env.x_hold.items():
        a = h['obj_q']; T = Hs[nm]; p = q[:, a:a+3]; q[:, a:a+3] = (T[:, :3, :3]@p[..., None])[..., 0]+T[:, :3, 3]
        qz = torch.stack([torch.cos(h['th'][ids]*h['w'][frames]/2), torch.zeros(n, device=dev), torch.zeros(n, device=dev), torch.sin(h['th'][ids]*h['w'][frames]/2)], -1)
        q[:, a+3:a+7] = _qmul(qz, q[:, a+3:a+7])
        if hs is not None and hs.get('tilt') is not None: q[:, a+3:a+7] = _qmul(_tilt_q(h['w'][frames], hs['tilt'][ids]), q[:, a+3:a+7])   # (11-17 b) R = R_tilt Rz
        if nm == 'stand' and Ha is not Hs: q[:, a+2] += (1-h['w'][frames])*env.base_offz[ids]   # (11-17 b) a lifted pipette moves with the hand (base offset)
    # plunger carrier (slides x y z, hinges x y z in that order): follow the pipette's transform
    if env.x_carrier_q is not None:
        T = Hs['stand']; cq = env.x_carrier_q; c = q[:, cq]
        ca, sa, cb, sb, cc, sc = torch.cos(c[:, 3]), torch.sin(c[:, 3]), torch.cos(c[:, 4]), torch.sin(c[:, 4]), torch.cos(c[:, 5]), torch.sin(c[:, 5])
        Rx = torch.zeros(n, 3, 3, device=dev); Rx[:, 0, 0] = 1; Rx[:, 1, 1] = ca; Rx[:, 1, 2] = -sa; Rx[:, 2, 1] = sa; Rx[:, 2, 2] = ca
        Ry = torch.zeros(n, 3, 3, device=dev); Ry[:, 1, 1] = 1; Ry[:, 0, 0] = cb; Ry[:, 0, 2] = sb; Ry[:, 2, 0] = -sb; Ry[:, 2, 2] = cb
        Rz = torch.zeros(n, 3, 3, device=dev); Rz[:, 2, 2] = 1; Rz[:, 0, 0] = cc; Rz[:, 0, 1] = -sc; Rz[:, 1, 0] = sc; Rz[:, 1, 1] = cc
        Rn = T[:, :3, :3]@(Rx@Ry@Rz); pc = env.xpos[ids, env.x_carrier_b] if False else None
        c[:, 3] = torch.atan2(-Rn[:, 1, 2], Rn[:, 2, 2]); c[:, 4] = torch.asin(Rn[:, 0, 2].clamp(-1, 1)); c[:, 5] = torch.atan2(-Rn[:, 0, 1], Rn[:, 0, 0])
        p = c[:, :3]; c[:, :3] = (T[:, :3, :3]@p[..., None])[..., 0]+T[:, :3, 3]          # slides are world-aligned from the world origin
        if Ha is not Hs: c[:, 2] += (1-env.x_hold['stand']['w'][frames])*env.base_offz[ids]   # (11-17 b) with the pipette
        q[:, cq] = c
    wcv_reset(env, ids, frames, q)   # (12-02) wcv start: arm / fingers at the real start pose over the pipette, command path from it
    env.qpos[ids] = q


# ---------------------------------------------------------------------------------------------- deployable student (11-05)
# extras 'student': {'meas_pos_mm': 5, 'meas_yaw_deg': 2}: the actor (obs_mode deployable) additionally sees, measured ONCE at the episode
# start with noise: each object's pose vs its nominal reference (dx dy dz [m], dyaw [rad]); each holder's offset as the robot estimates it
# (the same estimate that re-anchors the arm command; zeros + noise when holders are off); and the re-anchoring arm command delta itself.
STUDENT_PARTS = [('obj_meas_right_dpos_dyaw', 4), ('obj_meas_left_dpos_dyaw', 4), ('holder_meas_stand_dxy_dyaw', 3), ('holder_meas_rack_dxy_dyaw', 3)]


def student_init(env):
    sc = env.xcfg.get('student'); env.x_meas = None
    if not sc: return
    m = env.mjm; dev = env.device
    env.x_objq = {s: int(m.jnt_qposadr[m.joint(n).id]) for s, n in (('right', 'right_object_joint'), ('left', 'left_object_joint'))}
    env.x_meas = torch.zeros(env.num_envs, 14, device=dev); env.x_hd_seen = torch.zeros(env.num_envs, len(env.x_arm), device=dev)
    env.x_noref = sc.get('obs') == 'no_ref'; env.x_noprev = sc.get('prev_out', True) is False   # (11-18 f) prev_out false: zero previous-output inputs
    env.x_prevnoise = float(sc.get('prev_out_noise', 0.))   # (11-18 f) N(0, s) on each new previous-output input (normalised units): no exact copying, the
                                                            # history still tells the commanded-vs-measured offset that closed-loop correction needs
    # (12-02, user: "just remove this from the observation: reference joint pose / command (4 future times), phase, progress") extras.student.ref_obs
    # false: the actor keeps the joint history (q, qdot, previous output), the measurements, the re-anchoring delta, the wrist reference and the depth
    # images; the reference tables (q_reference, base_command, plunger_reference at t+0/2/5/12), phase_onehot and clip_progress are dropped. The
    # executed command is unchanged (reference + re-anchoring + residual): the controller still plays the reference, only the network no longer sees it.
    env.x_noreftab = sc.get('ref_obs', True) is False
    if env.x_noreftab and getattr(env, 'actor_layout', None) is not None:
        keep = [L for L in env.actor_layout if L['name'].startswith(('q_measured', 'qdot_measured', 'prev_action'))]
        assert [L['start'] for L in keep] == [i*env.nu for i in range(len(keep))], 'history block must come first'
        env.actor_layout = keep; env.actor_dim = sum(L['size'] for L in keep)
    if env.x_noref:
        # (11-18, user: "it just needs (x, y, z) where the pipette is roughly located") actor input = joint history + episode progress + the
        # head camera's rough pipette position (+ the wrist depth images): no reference tables, no holder offsets, no wrist reference. The arm
        # command is still the reference re-anchored with the same estimate (the residual alone reaches ~28 mm). Position: the pipette body origin
        # at its table place, in the robot base frame (base_link at its nominal pose), the stand estimate (dm, thm) applied to the nominal place
        # and z shifted by the measured table height (holder dzm); measured once at the episode start, also for episodes started mid-task.
        assert getattr(env, 'actor_layout', None) is not None and getattr(env, 'x_hold', None) and 'stand' in env.x_hold, 'no_ref: deployable obs + extras.holder'
        import mujoco; d_ = mujoco.MjData(m); d_.qpos[:] = env.qpos_ref[0].cpu().numpy(); mujoco.mj_kinematics(m, d_); b_ = m.body('base_link').id
        env.x_base_T = (torch.as_tensor(d_.xpos[b_], dtype=torch.float32, device=dev), torch.as_tensor(d_.xmat[b_].reshape(3, 3), dtype=torch.float32, device=dev))
        a_ = env.x_objq['right']; env.x_pip0 = env.qpos_ref[0, a_:a_+3].float().clone(); env.x_pxyz = torch.zeros(env.num_envs, 3, device=dev)
        Rb_, cb_ = env.x_base_T[1], env.x_base_T[0]; env.x_pxyz_nominal = (Rb_.T@(env.x_pip0-cb_)).tolist()
        lay = [{'name': n_, 'start': i*env.nu, 'size': env.nu} for i, n_ in enumerate(f'{x}[t-{i}]' for i in range(env.H) for x in ('q_measured', 'qdot_measured', 'prev_action'))]
        # (12-02) no_ref options: progress (default true) = the episode progress input; pip_yaw (default false) = also the head camera's pipette yaw
        # estimate (rad, relative to its nominal table place: the stand estimate thm), needed once the placement yaw is randomized
        env.x_noref_prog = sc.get('progress', True) is not False; env.x_pyaw = torch.zeros(env.num_envs, 1, device=dev) if sc.get('pip_yaw') else None
        o = len(lay)*env.nu
        if env.x_noref_prog: lay.append({'name': 'clip_progress', 'start': o, 'size': 1}); o += 1
        env.x_nohead = bool(sc.get('no_head'))   # (12-02, user: "totally abandon the head camera initial detection") no head-camera input at all
        if not env.x_nohead:
            lay.append({'name': 'pipette_xyz_est_base_m (head camera, once at the start; nominal %s)' % [round(x, 4) for x in env.x_pxyz_nominal], 'start': o, 'size': 3}); o += 3
            if env.x_pyaw is not None: lay.append({'name': 'pipette_yaw_est_rad (head camera, once at the start; vs the nominal place)', 'start': o, 'size': 1}); o += 1
        # (12-02, user picked "CV estimate as input": the real CV (full-res wrist D405, xy + yaw, 10-30 Hz) runs outside the network) cv_input: the LIVE
        # stand estimate of holder.cv (head camera until the wrist CV sees the pipette, then each CV frame blended in with cv.gain, frozen from
        # cv.freeze_s) as the pipette position (base frame, like the head-camera input) + yaw + a flag (1 once the CV has updated in this episode)
        env.x_cvin = bool(sc.get('cv_input')) and bool(((env.xcfg.get('holder') or {}).get('cv')))
        if sc.get('cv_input'): assert env.x_cvin, 'student.cv_input needs extras.holder.cv'
        if env.x_cvin:
            for nm_, n_ in (('pipette_xyz_cv_base_m (live CV estimate, see holder.cv)', 3), ('pipette_yaw_cv_rad (live CV estimate, vs the nominal place)', 1), ('cv_seen (0/1)', 1)):
                lay.append({'name': nm_, 'start': o, 'size': n_}); o += n_
        env.actor_layout = lay; env.actor_dim = o
        direct_init(env); depth_init(env); return
    if getattr(env, 'actor_layout', None) is not None:
        o = env.actor_dim
        extra = [(f'wrist_ref_rel_{s}[t+{c}] (pos 3, rot cols 6)', 9) for c in WRIST_REF_OFFSETS for s in ('right', 'left')] if sc.get('wrist_ref') else []
        parts = STUDENT_PARTS+[('holder_reanchor_arm_cmd_delta', len(env.x_arm))]+extra
        XS = getattr(env, 'x_scan', None)
        if XS is not None and XS['obs'] == 'embedding': parts = [('scan_embedding (head depth at the start; perception/train_scan_net.py)', int(XS['emb'].shape[1]))]
        for name, n in parts:
            env.actor_layout.append({'name': name, 'start': o, 'size': n}); o += n
        env.actor_dim = o
    depth_init(env)


def _yaw_quat(q):   # wxyz -> yaw of the body z-rotation part (world frame)
    w, x, y, z = q.unbind(-1); return torch.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))


def measure(env, ids, frames):
    if getattr(env, 'x_meas', None) is None or not len(ids): return
    depth_reset(env, ids)
    sc = env.xcfg['student']; n = len(ids); dev = env.device; g = env.gen
    sp, sy = float(sc.get('meas_pos_mm', 5.))*1e-3, np.radians(float(sc.get('meas_yaw_deg', 2.)))
    q = env.qpos[ids]; qr = env.qpos_ref[frames]; out = []; XE = getattr(env, 'x_ego', None) if getattr(env, 'x_hold', None) else None
    for s in ('right', 'left'):
        a = env.x_objq[s]; dp = q[:, a:a+3]-qr[:, a:a+3]; dy = _yaw_quat(q[:, a+3:a+7])-_yaw_quat(qr[:, a+3:a+7]); dy = torch.atan2(torch.sin(dy), torch.cos(dy))
        XS = getattr(env, 'x_scan', None)
        if XS is not None and s == 'right':   # (11-12) the stand prediction applied to the pipette (its slack in the stand is not observed)
            h = env.x_hold['stand']; one = torch.ones(n, device=dev)
            Tm = _H(one, h['dm'][ids], h['thm'][ids], h['c'])@torch.linalg.inv(_H(one, h['d'][ids], h['th'][ids], h['c']))
            pm = (Tm[:, :3, :3]@q[:, a:a+3, None])[..., 0]+Tm[:, :3, 3]; out += [pm-qr[:, a:a+3], (dy+h['thm'][ids]-h['th'][ids])[:, None]]
        elif XS is not None:                  # (11-12) the predicted tube position; spin not observed
            out += [XS['ptube'][XS['j'][ids]]-qr[:, a:a+3], torch.zeros(n, 1, device=dev)]
        elif XE is None: out += [dp+sp*torch.randn(n, 3, device=dev, generator=g), (dy+sy*torch.randn(n, device=dev, generator=g))[:, None]]
        elif s == 'right':   # (11-11) pipette = the stand estimate applied to it (+ its unobserved slack in the stand)
            h = env.x_hold['stand']; one = torch.ones(n, device=dev)
            Tm = _H(one, h['dm'][ids], h['thm'][ids], h['c'])@torch.linalg.inv(_H(one, h['d'][ids], h['th'][ids], h['c']))
            pm = (Tm[:, :3, :3]@q[:, a:a+3, None])[..., 0]+Tm[:, :3, 3]; pm[:, :2] += XE['pxy']*torch.randn(n, 2, device=dev, generator=g)
            out += [pm-qr[:, a:a+3], (dy+h['thm'][ids]-h['th'][ids]+XE['pyaw']*torch.randn(n, device=dev, generator=g))[:, None]]
        else:                # (11-11) tube = the estimator's tube fit (row j) + extra; its spin is not observed
            out += [dp+XE['E'][XE['j'][ids]][:, 6:9]+XE['tube']*torch.randn(n, 3, device=dev, generator=g), torch.zeros(n, 1, device=dev)]
    for nm in ('stand', 'rack'):
        if getattr(env, 'x_hold', None): h = env.x_hold[nm]; out += [h['dm'][ids], h['thm'][ids][:, None]]
        else: out += [sp*torch.randn(n, 2, device=dev, generator=g), sy*torch.randn(n, 1, device=dev, generator=g)]
    env.x_meas[ids] = torch.cat(out, 1)
    if getattr(env, 'x_noref', False):   # (11-18) the rough pipette position (student_init, no_ref)
        h = env.x_hold['stand']; dm_, thm_ = (h['dm0'], h['thm0']) if (h.get('ref') is not None or h.get('cv') is not None) else (h['dm'], h['thm'])   # (12-02) the COARSE head-camera
        Tm = _H(torch.ones(n, device=dev), dm_[ids], thm_[ids], h['c'])                                                     # estimate, also for mid-task starts
        pm = (Tm[:, :3, :3]@env.x_pip0[None, :, None])[..., 0]+Tm[:, :3, 3]
        if h.get('dzm') is not None: pm[:, 2] = pm[:, 2]+h['dzm'][ids]
        cb_, Rb_ = env.x_base_T; env.x_pxyz[ids] = (pm-cb_[None])@Rb_
        if getattr(env, 'x_pyaw', None) is not None: env.x_pyaw[ids] = thm_[ids][:, None]   # (12-02) the yaw estimate (same head-camera estimate)


WRIST_REF_OFFSETS = (0, 2, 5, 12)   # = vega_res_env.OFFSETS (control steps)


def student_parts(env):
    if getattr(env, 'x_meas', None) is None: return []
    depth_update(env)   # (11-10) renders every cfg.every calls; the image lives in env.x_depth['obs'], not in the vector
    if getattr(env, 'x_noref', False):
        out = [] if getattr(env, 'x_nohead', False) else [env.x_pxyz]+([env.x_pyaw] if getattr(env, 'x_pyaw', None) is not None else [])
        if getattr(env, 'x_cvin', False):   # (12-02) live CV estimate (holder.cv) as an input, same conversion as the head-camera input (measure)
            h = env.x_hold['stand']; E = getattr(env, 'x_cvest', None) or h; N_ = env.num_envs; Tm = _H(torch.ones(N_, device=env.device), E['dm'], E['thm'], h['c'])
            pm = (Tm[:, :3, :3]@env.x_pip0[None, :, None])[..., 0]+Tm[:, :3, 3]
            if h.get('dzm') is not None: pm[:, 2] = pm[:, 2]+h['dzm']
            cb_, Rb_ = env.x_base_T; out += [(pm-cb_[None])@Rb_, E['thm'][:, None], (env.x_cv['nupd'] > 0).float()[:, None]]
        return out
    XS = getattr(env, 'x_scan', None)
    if XS is not None and XS['obs'] == 'embedding': return [XS['emb'][XS['j']]]
    hd = env.x_hdelta[:, env.x_arm] if getattr(env, 'x_hold', None) else torch.zeros(env.num_envs, len(env.x_arm), device=env.device)
    out = [env.x_meas, hd]
    if env.xcfg['student'].get('wrist_ref'):
        # (11-10) end-effector reference for the student: the reference wrist pose re-anchored with the robot's OWN holder estimate
        # (holder_T meas=True), relative to the wrist pose from forward kinematics of the MEASURED arm joints (encoder offset + noise:
        # env.h_q[0]); position + first two rotation columns, like the teacher's wrist term (which uses the true wrist and holders)
        k = env.frame.clamp(max=env.nframes-1); last = env.nframes-1; qm = env.h_q[0]; Wm = {}
        for s, L in (('right', 'R'), ('left', 'L')):
            T = env.x_ik.fk(L, qm[:, env.x_arm_side[L]]); Ti = torch.zeros_like(T); Rt = T[:, :3, :3].transpose(1, 2)
            Ti[:, :3, :3] = Rt; Ti[:, :3, 3] = -(Rt@T[:, :3, 3, None])[..., 0]; Ti[:, 3, 3] = 1.; Wm[s] = Ti
        for c in WRIST_REF_OFFSETS:
            j = (k+c*env.frame_step).clamp(max=last)
            for s in ('right', 'left'):
                rel = Wm[s]@holder_T(env, 'stand' if s == 'right' else 'rack', j, meas=True)@env.W_ref[s][j]
                out += [rel[:, :3, 3], rel[:, :3, :2].flatten(1)]
    return out




# ---------------------------------------------------------------------------------------------- (11-18 e) teacher alignment servo
# extras.align_servo = {from_s, to_s (default: event_gate.descent_s), gain, max_rad}. The gate alone did not teach the teacher to align before
# the descent (in sim the grasp tolerates 10 mm; even a perfect re-anchoring with the true placement leaves 6.8 mm p50 from the arm's own DR --
# gains, encoder offsets, base, tilt -- and the arm-band penalty charges every correction), so the TEACHER gets a privileged closed-loop servo:
# in [from, to) (incl. the gate hold) the right-arm command gets an integral correction toward the wrist pose re-anchored with the TRUE placement,
# measured on the TRUE wrist: dq += gain x IK(D . FK(q_cmd)) - q_cmd, D = W_target W^-1 (gain 0.04 / control step: ~0.5 s time constant, ~50 deg
# phase margin with the arm lag). Frozen from the gate, scaled by the holder weight (fades after the lift like the re-anchoring). Starts at or after
# from_s begin at the open-loop value (true minus measured re-anchoring). It runs in every world; it is APPLIED only where the teacher drives
# (x_dmask False / None) and it is part of the teacher's absolute command (direct_label: x_servo_lab), so a direct student learns the alignment.
# (11-20) The same for a RESIDUAL student with extras.student.residual_go (worlds in env.x_smask): no servo applied there, its label is the
# teacher's action plus the servo in action units (residual_label), and its own "go" decides the descent gate.
def _student_mask(env):
    """worlds a student drives WITHOUT the privileged servo / gate truth: direct (x_dmask) or residual-go (x_smask); None = all teacher"""
    dm = getattr(env, 'x_dmask', None)
    return dm if dm is not None else getattr(env, 'x_smask', None)


def residual_label(env, a):
    """(11-20) residual student label: the teacher's action a plus the alignment servo it gets on top (x_servo_lab, rad) in action units
    (/ group scale), clamped to [-1, 1]; the student's worlds run without the servo. The servo fades with the holder weight after the lift."""
    lab = a.clamp(-1, 1).clone(); sl = getattr(env, 'x_servo_lab', None)
    if sl is not None: lab = lab+sl/env.scale
    return lab.clamp(-1, 1)


def _servo_cfg(env):
    if not hasattr(env, 'x_servo'):
        S = env.xcfg.get('align_servo'); env.x_servo = None
        if S and getattr(env, 'x_hold', None):
            G = env.xcfg.get('event_gate') or {}
            env.x_servo = {'from': int(round(float(S['from_s'])*100)), 'to': int(round(float(S.get('to_s', G.get('descent_s', 4.33)))*100)),
                           'gain': float(S.get('gain', .04)), 'max': float(S.get('max_rad', .2)), 'pred': bool(S.get('pred', True))}
            env.x_servo_dq = torch.zeros(env.num_envs, env.nu, device=env.device); env.x_servo_lab = torch.zeros_like(env.x_servo_dq)
            env.x_servo_app = torch.zeros_like(env.x_servo_dq)
    return env.x_servo


def _servo_apply(env, k):
    w = env.x_hold['stand']['w'][k]; env.x_servo_lab = env.x_servo_dq*w[:, None]; dm = _student_mask(env)
    env.x_servo_app = env.x_servo_lab if dm is None else torch.where(dm[:, None], torch.zeros_like(env.x_servo_lab), env.x_servo_lab)


def servo_reset(env, ids, frames):
    S = _servo_cfg(env)
    if S is None or not len(ids): return
    env.x_servo_dq[ids] = 0.; late = frames >= S['from']
    if bool(late.any()):   # open-loop start value: true minus measured re-anchoring at the start command
        i2, f2 = ids[late], frames[late]; c = env.cmd_sim[(f2*env.per_frame).clamp(max=len(env.cmd_sim)-1)]
        Ht = {nm: holder_T(env, nm, f2, i2) for nm in env.x_hold}; Hm = {nm: holder_T(env, nm, f2, i2, meas=True) for nm in env.x_hold}
        if getattr(env, 'base_offz', None) is not None and not getattr(env, 'bz_ramp', True):
            T_ = Ht['stand'].clone(); T_[:, 2, 3] = T_[:, 2, 3]-env.x_hold['stand']['w'][f2]*env.base_offz[i2]; Ht['stand'] = T_
        dq = _arm_delta(env, c, Ht)-_arm_delta(env, c, Hm); cols = env.x_arm_side['R']
        z = torch.zeros_like(dq); z[:, cols] = dq[:, cols].clamp(-S['max'], S['max']); env.x_servo_dq[i2] = z
    _servo_apply(env, env.frame.clamp(max=env.nframes-1))
    add = env.x_servo_app[ids]; ia = env.x_arm   # the reset command already includes it (no rate-limited jump at the start)
    env.ctrl[ids] = torch.maximum(torch.minimum(env.ctrl[ids]+add, env.hi), env.lo)
    env.x_prev_arm[ids] = env.x_prev_arm[ids]+add[:, ia]; env.x_tick[ids] = env.x_tick[ids]+add[:, ia]; env.x_tickq[ids] = env.x_tickq[ids]+add[:, ia]


def servo_step(env, k):
    S = _servo_cfg(env)
    if S is None: return
    win = (k >= S['from']) & (k < S['to'])
    if bool(win.any()):
        w_ = win.nonzero().squeeze(-1); cols = env.x_arm_side['R']; kw = k[w_]
        Wt = holder_T(env, 'stand', kw, w_)@env.W_ref['right'][kw]; W = env._poses('right')[0][w_]
        row = (kw*env.per_frame).clamp(max=len(env.cmd_sim)-1); qs = (env.cmd_sim[row]+env.x_hdelta[w_]+env.x_servo_lab[w_])[:, cols]
        dm = _student_mask(env)   # (11-20) residual-go worlds too: integrate the LABEL's predicted wrist error, not the student's own
        if S['pred'] and dm is not None and bool(dm[w_].any()) and getattr(env, 'x_tick', None) is not None:
            # (11-18 f) direct-student worlds: the student does not execute this label, so integrating ITS wrist error wound the label up (32 mm
            # median at the gate vs 7 mm when the teacher drives). Use the wrist pose the LABEL command would give instead: this world's
            # command -> wrist offset (actual wrist vs FK of the lagged executed arm command + joint offset) applied to FK of the label command.
            # The integral then converges to the teacher's own fixed point whatever the student does.
            if 'rpos' not in S: ia = env.x_arm.tolist(); S['rpos'] = torch.as_tensor([ia.index(c) for c in cols.tolist()], device=env.device)
            ql = env.x_tick[w_][:, S['rpos']]
            if env.dr is not None and getattr(env, 'joff', None) is not None: ql = ql+(env.joff*env._offset_weight(env.substeps*env.dt/2)[:, None])[w_][:, cols]
            Wp = W@torch.linalg.inv(env.x_ik.fk('R', ql))@env.x_ik.fk('R', qs); W = torch.where(dm[w_][:, None, None], Wp, W)
        D = Wt@torch.linalg.inv(W)
        q, _, _ = env.x_ik.solve('R', D@env.x_ik.fk('R', qs), qs, qs, iters=4, margin=0.)
        dq = env.x_servo_dq[w_]; dq[:, cols] = (dq[:, cols]+S['gain']*(q-qs)).clamp(-S['max'], S['max']); env.x_servo_dq[w_] = dq
    _servo_apply(env, k)


# ---------------------------------------------------------------------------------------------- (11-18) direct student
# extras.student.direct = true (with obs 'no_ref'; user: "don't do residual, do direct"): the student outputs the ABSOLUTE actuator command
# (normalised: cmd = x_dmu + x_dsd * y, constants from the reference command, stored in the checkpoint) plus one "go" logit for the descent gate.
# The env executes it for the worlds in env.x_dmask (distill: the student-driven ones) the way the real streamer would: EMA (ema_alpha) on the
# command, linear 100 Hz upsampling previous -> current, the arm speed cap / limits / lag model, no velocity feed-forward (the teacher's command
# already carries its own), the joint-offset DR as for every command; no reference command, no re-anchoring delta. Teacher-driven worlds run
# the residual path; the student's label is the teacher's command as an absolute one (direct_label). prev_action (student input) = the
# normalised command of the step (all worlds).
def direct_init(env):
    sc = env.xcfg.get('student') or {}; env.x_direct = bool(sc.get('direct')); env.x_dmask = None
    if not env.x_direct: return
    dev = env.device; c = env.cmd_sim.float()
    env.x_dmu = c.mean(0); env.x_dsd = c.std(0).clamp(min=float(sc.get('direct_sd_min', .05)))
    env.x_dema = torch.zeros(env.num_envs, env.nu, device=dev); env.x_dprev = torch.zeros_like(env.x_dema); env.x_dcmd = torch.zeros_like(env.x_dema)


def direct_label(env, a):
    """the absolute command that residual action a stands for at this control step: reference command at the step's last physics row + holder
    re-anchoring delta + scaled residual (thumb press scaling as in step); clamped to the actuator range"""
    r = a.clamp(-1, 1)*env.scale
    if env.thumb_press_scale is not None:
        inp = env.press[env.frame.clamp(max=env.nframes-1)]; r[:, env.rthumb] = torch.where(inp[:, None], r[:, env.rthumb]*env.thumb_press_scale, r[:, env.rthumb])
    r = arm_freeze(env, r)   # (11-18 g)
    row = (env.frame*env.per_frame+env.substeps-1).clamp(max=len(env.cmd_sim)-1); c = env.cmd_sim[row]+r
    if getattr(env, 'x_hold', None): c = c+env.x_hdelta
    if getattr(env, 'x_servo_lab', None) is not None: c = c+env.x_servo_lab   # (11-18 e) the teacher's command includes its alignment servo
    return torch.maximum(torch.minimum(c, env.hi), env.lo)


# ---------------------------------------------------------------------------------------------- event gate (11-06 round 3, default off)
# extras 'event_gate': {'tol_mm': 3, 'tol_deg': 3, 'cap_s': 1.0, 'events': ['closure', 'release']}. At each hand event the REFERENCE CLOCK is held
# (the arm keeps its command for the frame just before the event) until the wrist is within tol of its pose at the event frame, at most cap_s per
# event; then the fingers close / open. Deployable: wrist pose = forward kinematics of the measured arm joints; the target uses the robot's own
# holder estimate (holder_T meas=True), never the object state. Events from the task gates: grasp closures = 0.6 s before tube_held / pipette_held
# start (the closure windows), releases = end of tube_held (tube place) and the return of the pipette to the stand (fingers start opening).
def _gate_init(env):
    G = env.xcfg.get('event_gate'); env.x_gate = None
    if not G: return
    r = np.load(env.task/'reference.npz'); dev = env.device; ev = []
    def first(g): i = np.flatnonzero(g.astype(bool)); return int(i[0]) if len(i) else None
    def last(g): i = np.flatnonzero(g.astype(bool)); return int(i[-1]) if len(i) else None
    if 'closure' in G.get('events', ['closure', 'release']):
        for side, gn in (('right', 'gate_pipette_held'), ('left', 'gate_tube_held')):
            f = first(r[gn]);
            if f is not None: ev.append((side, max(0, f-60), 'closure'))
    if 'release' in G.get('events', ['closure', 'release']):
        f = last(r['gate_tube_held'])
        if f is not None: ev.append(('left', f, 'release'))
        st = np.flatnonzero(np.diff(np.r_[0, r['gate_pipette_in_stand'].astype(int)]) == 1)
        if len(st) > 1: ev.append(('right', int(st[1]), 'release'))
    if 'descent' in G.get('events', []):   # (11-18) before the descent onto the pipette (G['descent_s'], reference time; v16: 4.33 s)
        ev.append(('right', int(round(float(G['descent_s'])*100)), 'descent'))
    env.x_gate = {'events': ev, 'held': torch.zeros(env.num_envs, len(ev), dtype=torch.long, device=dev), 'tol_m': float(G.get('tol_mm', 3.))*1e-3,
                  'tol_rad': math.radians(float(G.get('tol_deg', 3.))), 'cap': int(round(float(G.get('cap_s', 1.))/CONTROL_DT_GATE)), 'truth': bool(G.get('truth', False))}
    env.x_gate_hold = torch.zeros(env.num_envs, dtype=torch.bool, device=dev); env.x_go = None
    gd = [g for (_, g, kd) in ev if kd == 'descent']; env.x_gate['g_descent'] = gd[0] if gd else None   # (11-18 d) alignment shaping (vega_res_env)
    env.x_gate['align_w'] = float(G.get('align_w', 0.)); env.x_gate['align_from'] = int(round(float(G.get('align_from_s', 0.))*100))


CONTROL_DT_GATE = .02
import math


def frame_advance(env):
    """per-world frame increment: frame_step, or up to the frame before a gated event while the wrist is not yet at its event pose (<= cap)"""
    step = env.frame_step
    if not hasattr(env, 'x_gate'): _gate_init(env)
    G = env.x_gate; Wc = getattr(env, 'x_wcv', None)
    if G is None and (Wc is None or Wc.get('wk') is None): return step
    inc = torch.full_like(env.frame, step)
    if Wc is not None and Wc.get('wk') is not None:   # (12-02) wcv time warp: the reference clock at warp.rate from start_s until warp.until_s (align above the pipette before the descent)
        inc = torch.where(Wc['on'] & (env.frame < Wc['wk']), torch.full_like(inc, max(1, int(round(step*Wc['wrate'])))), inc)
    if G is None: return inc
    env.x_gate_hold = torch.zeros_like(env.x_gate_hold)
    for e, (side, g, kind) in enumerate(G['events']):
        cross = (env.frame < g) & (env.frame+step >= g)
        if not bool(cross.any()): continue
        ok = gate_aligned(env, side, g)
        go = getattr(env, 'x_go', None); dm = _student_mask(env)
        if kind == 'descent' and go is not None and dm is not None: ok = torch.where(dm, go, ok)   # (11-18) student-driven worlds: the student's own "go"
        hold = cross & ~ok & (G['held'][:, e] < G['cap'])
        G['held'][:, e] += hold.long(); inc = torch.where(hold, (g-1-env.frame).clamp(min=0), inc); env.x_gate_hold |= hold
    return inc


def gate_aligned(env, side, g):
    """wrist within tol of its pose at event frame g. truth (11-18): that pose re-anchored with the TRUE placement (hand vs the real pipette;
    privileged: the teacher's gate and the student's "go" label); else with the robot's own holder estimate (arm caught up with its command)"""
    G = env.x_gate; gk = torch.full_like(env.frame, g); Wt = env.W_ref[side][gk]
    if getattr(env, 'x_hold', None): Wt = holder_T(env, 'stand' if side == 'right' else 'rack', gk, meas=not G['truth'])@Wt
    W, _ = env._poses(side); pe = (W[:, :3, 3]-Wt[:, :3, 3]).norm(dim=-1); ae = rot_angle_(W[:, :3, :3], Wt[:, :3, :3])
    env.x_gate_err = (pe, ae)
    return (pe <= G['tol_m']) & (ae <= G['tol_rad'])


def gate_label(env):
    """(11-18) for the student's "go" output at the current observation: (at the descent gate, may still hold) and (aligned, truth)"""
    if not hasattr(env, 'x_gate'): _gate_init(env)
    G = env.x_gate
    if G is None: return None, None
    for e, (side, g, kind) in enumerate(G['events']):
        if kind != 'descent': continue
        at = (env.frame < g) & (env.frame+env.frame_step >= g) & (G['held'][:, e] < G['cap'])
        return at, gate_aligned(env, side, g)
    return None, None


def rot_angle_(A, B):
    c = ((A.transpose(1, 2)@B).diagonal(dim1=1, dim2=2).sum(-1)-1)/2; return torch.arccos(c.clamp(-1, 1))


def gate_reset(env, ids):
    if getattr(env, 'x_gate', None) is not None and len(ids): env.x_gate['held'][ids] = 0


# ---------------------------------------------------------------------------------------------- (11-10) wrist depth cameras for the student
# extras.student.depth = {...} (DEPTH_DEFAULT; true = defaults). One stereo-depth camera per hand on a bracket on the wrist body (perception/
# wristcam_sim.py 'forearm' mount: 6 cm back, 4.8 cm off the palm, looking at the grasp; right-hand wrist frame, left mirrored), rendered
# by MuJoCo Warp's batched ray-cast renderer at the policy resolution every `every` control steps (render geom groups 1 = robot + object
# visuals, 3 = furniture; collision copies moved to group 4 at load), with the stereo noise model of wristcam_sim.NOISE interpolated per
# episode between `noise_lo` (FFS-like) and `noise_hi` (D405 on-chip-like); disparity noise rescaled from 256 px to the render width
# (correlated part x r, white part x r^2 for the r x r averaging, r = width / 256). Per-episode depth scale error and camera mount error
# (applied to the rendered camera pose). The student sees the image of the PREVIOUS render (latency `every` steps); nothing for the first
# render interval of an episode. Stored as int16 mm (0 = invalid) in env.x_depth['obs'] (N, 2 cameras [right, left], H, W).
# (12-22) default mount = mount C, the user's camera position / direction for all future training: position (-5, 65, 60) mm, look-at
# (-5, 35, -105.5) mm = optical axis (0, -0.178, -0.984): 10.3 deg toward the palm, no tilt toward the little finger. Older defaults:
# [[-.005, .065, .06], [-.01, .045, -.08]] up to 12-22 (student_kin_tc_s5_depth* pin it); mount A [[...], [-.075, .035, -.09]] in its configs.
DEPTH_DEFAULT = dict(res=[64, 48], every=2, f256=156., baseline=.018, zmin=.044, mount=[[-.005, .065, .06], [-.005, .035, -.1055]],
                     noise_lo=dict(white=.1, corr=.15, edge_fat=.5, edge_drop=.5, holes=.10, obj_holes=.10, speckle=.01, scale=.005, extr=[1., .5]),
                     noise_hi=dict(white=.25, corr=.4, edge_fat=.5, edge_drop=.6, holes=.35, obj_holes=.25, speckle=.03, scale=.01, extr=[2., 1.]),
                     aux_inhand=1., mount_rand=None, zmax=2., hand_holes=None, lat_renders=None, drop_p=0., hand_zmin=None, glove=None, blank_rows=0,
                     lat_w=None)
# (11-17 b, the camera report of 17 Nov: gloved hands at 640x480 and 480x270) hand_zmin [lo, hi]: per episode, hand pixels nearer than this are
# invalid (the gloved hand returns no depth nearer than ~5.5 cm at either resolution; the sim put half the own palm there); glove = {never
# [lo, hi], flicker [lo, hi], q [lo, hi], drift}: per episode, a fraction `never` of the hand pixels has no depth for seconds (a persistent
# blurred field per camera, refreshed by `drift` of its variance per render) and a further fraction `flicker` loses its depth in a render with
# probability q (fresh blobs); the rest keeps its depth (real: per frame 46-73 % of glove pixels without depth, ~1/3 never in 5 s, ~1/3 in some
# frames); replaces hand_holes. blank_rows: the top and bottom rows that are always invalid (D405 480x270 mode: 58 deg vertical vs 63 deg).
# lat_w: weights of the latencies lat_renders[0]..[1] (default uniform).
# (11-17, the real cameras as far as known; all default off) mount_rand may also be a LIST [right, left] of such dicts (per-camera ranges:
# the real left mount is ~18 mm off, the right camera's residual roll after the deployed 180 deg image flip ~4 deg); zmax: depth beyond it is
# invalid (both in sim and on the robot: cuts the lab background, which the sim does not have); hand_holes [lo, hi]: per episode, the
# fraction of OWN-HAND pixels lost as blobs, uniform in [lo, hi] (real right camera: hand 5-6 % of the image vs 14.5 % in sim; black knit
# gloves give no stereo match); lat_renders [lo, hi]: per episode, the image the student sees is lo..hi renders old (1 = the previous render
# = the old fixed latency); drop_p: per render and world, the probability that the new frame is lost (the student keeps the old one).
# (11-12) mount_rand = {'xyz_mm': [x, y, z], 'rpy_deg': [r, p, y]} (None = off): per episode and per camera, an installation offset of the
# camera on top of the small extr error above: position uniform in +-xyz_mm along the WRIST axes (x thumb / little finger, y palm, z forearm),
# rotation uniform in +-rpy_deg about the camera's own axes (roll = about the viewing axis, pitch = about the image horizontal (tilt),
# yaw = about the image vertical (pan)), composed Rz(roll) Rx(pitch) Ry(yaw) in the MuJoCo camera frame. The student is not told the offset.
DEPTH_CAMS = ('wristcam_right', 'wristcam_left')


def depth_cfg(extras):
    dc = ((extras or {}).get('student') or {}).get('depth')
    if not dc: return None
    return merge(DEPTH_DEFAULT, dc if isinstance(dc, dict) else {})


def load_model(path, extras):
    """The task scene; with the student's depth cameras added (no change to the physics) when extras.student.depth is set."""
    import mujoco, math
    dc = depth_cfg(extras)
    if dc is None: return mujoco.MjModel.from_xml_path(str(path))
    sp = mujoco.MjSpec.from_file(str(path)); (pos, tgt) = dc['mount']; W, H = dc['res']; f = dc['f256']*W/256.
    # (12-01) lr_swapped: tasks whose LEFT / RIGHT labels are swapped (tracker/make_lr_template.py, the L4 left-hand line): 'right_wrist' is the
    # PHYSICAL left wrist (frame S R S, S = diag(1, -1, 1)), so its camera takes the mirrored mount (s = -1), the real left-wrist camera; without it
    # the camera sat on the back of the hand and never saw the pipette (scratchpad left/stu/wristcam_mount_check.png)
    sw = -1. if dc.get('lr_swapped') else 1.
    for side, s in (('right', sw), ('left', -sw)):
        p = np.array(pos)*[1, s, 1]; fw = np.array(tgt)*[1, s, 1]-p; fw /= np.linalg.norm(fw)
        zc = -fw; xc = np.cross([0, s, 0], zc); xc /= np.linalg.norm(xc); yc = np.cross(zc, xc); q = np.zeros(4)
        mujoco.mju_mat2Quat(q, np.stack([xc, yc, zc], 1).ravel())
        sp.body(f'{side}_wrist').add_camera(name=f'wristcam_{side}', pos=p, quat=q, fovy=math.degrees(2*math.atan(H/2/f)))
    m = sp.compile()
    for i in range(m.ngeom):   # group 3 on moving bodies = collision proxies overlapping the visuals: out of the rendered groups
        if m.geom_group[i] == 3 and int(m.geom_bodyid[i]) != 0: m.geom_group[i] = 4
    return m


def _gauss_kernel(sigma, dev):
    r = max(1, int(math.ceil(2.5*sigma))); x = torch.arange(-r, r+1, dtype=torch.float32, device=dev); k = torch.exp(-.5*(x/sigma)**2)
    k2 = k[:, None]*k[None]; k2 = k2/k2.sum(); return k2[None, None], float(torch.sqrt((k2**2).sum()))


def depth_init(env):
    dc = depth_cfg(env.xcfg); env.x_depth = None
    if dc is None: return
    import warp as wp, mujoco_warp as mjw
    m = env.mjm; W, H = dc['res']; N = env.num_envs; dev = env.device
    with wp.ScopedDevice(env.wpdev):
        rc = mjw.create_render_context(m, nworld=N, cam_res=(W, H), render_rgb=False, render_depth=True, render_seg=True, enabled_geom_groups=[1, 3],
                                       cam_active=list(DEPTH_CAMS), use_textures=False, use_shadows=False)
        zb = [wp.zeros((N, H, W), dtype=float) for _ in DEPTH_CAMS]; sb = [wp.zeros((N, H, W), dtype=wp.vec2i) for _ in DEPTH_CAMS]
    objb = {m.body(n).id for n in ('right_object', 'left_object', 'pipette_plunger')}
    pipv = torch.tensor([int(m.geom_bodyid[i]) in {m.body(n).id for n in ('right_object', 'pipette_plunger')} for i in range(m.ngeom)]+[False], device=dev)
    objg = torch.tensor([int(m.geom_bodyid[i]) in objb for i in range(m.ngeom)]+[False], device=dev)   # last = background (-1)
    def subtree(root):
        s = {root}
        for b in range(m.nbody):
            p = b
            while p > 0:
                if p in s: s.add(b); break
                p = int(m.body_parentid[p])
        return s
    pipb = set().union(*[subtree(m.body(n).id) for n in ('right_object', 'left_object', 'pipette_plunger', 'plunger_carrier')])
    handb = (subtree(m.body('right_wrist').id) | subtree(m.body('left_wrist').id))-pipb
    handg = torch.tensor([int(m.geom_bodyid[i]) in handb for i in range(m.ngeom)]+[False], device=dev)   # (11-17) own-hand geoms (glove holes)
    r = W/256.; K = {k: _gauss_kernel(s*r, dev) for k, s in (('corr', 3.), ('holes', 4.), ('obj', 3.), ('hand', 2.5))}
    lo, hi = dc['noise_lo'], dc['noise_hi']; LR = dc.get('lat_renders') or [1, 1]; nring = int(LR[1])+1
    env.x_depth = dict(cfg=dc, rc=rc, cams=[m.camera(n).id for n in DEPTH_CAMS], zb=zb, sb=sb, objg=objg, handg=handg, pipv=pipv, W=W, H=H, f=dc['f256']*r, r=r, K=K, tick=0,
                       ring=torch.zeros(nring, N, 2, H, W, dtype=torch.int16, device=dev), lat=torch.ones(N, dtype=torch.long, device=dev),
                       ph=torch.zeros(N, device=dev), nren=torch.zeros(N, dtype=torch.long, device=dev), hz=torch.zeros(N, device=dev),
                       gl=torch.zeros(3, N, device=dev), gP=torch.zeros(N, 2, H, W, device=dev) if dc.get('glove') else None,
                       lo={k: torch.tensor(v, dtype=torch.float32, device=dev) for k, v in lo.items()},
                       hi={k: torch.tensor(v, dtype=torch.float32, device=dev) for k, v in hi.items()},
                       obs=torch.zeros(N, 2, H, W, dtype=torch.int16, device=dev),
                       # (12-02) nominal camera pose (pos 3 + R 9, world; WITHOUT the episode's mount error = the robot's calibrated extrinsics on its
                       # FK) of each render, kept in step with the image ring (lost frames keep theirs): obs_pose = the pose of the image in obs
                       pring=torch.zeros(nring, N, 2, 12, device=dev), obs_pose=torch.zeros(N, 2, 12, device=dev),
                       vring=torch.zeros(nring, N, device=dev), obs_vis=torch.zeros(N, device=dev),   # (12-02) valid pipette pixels, camera 0
                       Rwc=torch.tensor(np.stack([_quat2mat(m.cam_quat[m.camera(n).id]) for n in DEPTH_CAMS]), dtype=torch.float32, device=dev),
                       alpha=torch.zeros(N, device=dev), scale=torch.zeros(N, device=dev),
                       Re=torch.eye(3, device=dev).repeat(N, 2, 1, 1), te=torch.zeros(N, 2, 3, device=dev))
    cv_init(env)


def _p(X, k):   # per-world noise parameter, interpolated between the two levels by the episode's alpha
    return X['lo'][k]+X['alpha'][:, None]*(X['hi'][k]-X['lo'][k]) if X['lo'][k].dim() else X['lo'][k]+X['alpha']*(X['hi'][k]-X['lo'][k])


def depth_reset(env, ids):
    X = getattr(env, 'x_depth', None)
    if X is None or not len(ids): return
    n = len(ids); dev = env.device; g = env.gen
    X['alpha'][ids] = torch.rand(n, device=dev, generator=g)
    X['scale'][ids] = _p(X, 'scale')[ids]*torch.randn(n, device=dev, generator=g)
    ex = _p(X, 'extr')[ids]                                                     # (n, 2): mm, deg
    for j in range(2):
        u = torch.randn(n, 3, device=dev, generator=g); u = u/u.norm(dim=1, keepdim=True); X['te'][ids, j] = u*ex[:, :1]*1e-3
        a = torch.randn(n, 3, device=dev, generator=g); a = a/a.norm(dim=1, keepdim=True); th = torch.deg2rad(ex[:, 1])
        Kx = torch.zeros(n, 3, 3, device=dev); Kx[:, 0, 1], Kx[:, 0, 2], Kx[:, 1, 2] = -a[:, 2], a[:, 1], -a[:, 0]; Kx = Kx-Kx.transpose(1, 2)
        X['Re'][ids, j] = torch.eye(3, device=dev)+torch.sin(th)[:, None, None]*Kx+(1-torch.cos(th))[:, None, None]*(Kx@Kx)
    mr = X['cfg'].get('mount_rand')
    if mr:   # (11-12) installation offset (see DEPTH_DEFAULT): te / Re are in the nominal camera frame (applied in depth_update)
        for j in range(2):
            mj = mr[j] if isinstance(mr, (list, tuple)) else mr   # (11-17) per-camera ranges [right, left]
            xyz = torch.tensor(mj.get('xyz_mm', [0, 0, 0]), dtype=torch.float32, device=dev)*1e-3
            rpy = torch.deg2rad(torch.tensor(mj.get('rpy_deg', [0, 0, 0]), dtype=torch.float32, device=dev))
            dp = (2*torch.rand(n, 3, device=dev, generator=g)-1)*xyz                       # wrist frame
            X['te'][ids, j] += dp@X['Rwc'][j]                                               # -> camera frame (Rwc^T dp)
            r_, p_, y_ = ((2*torch.rand(n, 3, device=dev, generator=g)-1)*rpy).unbind(1)
            X['Re'][ids, j] = _rot(2, r_)@_rot(0, p_)@_rot(1, y_)@X['Re'][ids, j]
    if X['cfg'].get('model') == 'simple':   # (12-02) depth_simple: per-episode noise sigma (mm at 0.15 m) and pixel dropout fraction
        S_ = X['cfg'].get('simple') or {}; N_ = env.num_envs
        if 'sig' not in X: X['sig'] = torch.zeros(N_, device=dev); X['drop'] = torch.zeros(N_, device=dev)
        a_, b_ = [float(v) for v in S_.get('sigma_mm', [.5, 3.])]; X['sig'][ids] = a_+(b_-a_)*torch.rand(n, device=dev, generator=g)
        a_, b_ = [float(v) for v in S_.get('dropout_p', [0., .03])]; X['drop'][ids] = a_+(b_-a_)*torch.rand(n, device=dev, generator=g)
    hh = X['cfg'].get('hand_holes')   # (11-17) per-episode own-hand pixel loss, latency (renders), see DEPTH_DEFAULT
    if hh: X['ph'][ids] = float(hh[0])+(float(hh[1])-float(hh[0]))*torch.rand(n, device=dev, generator=g)
    LR = X['cfg'].get('lat_renders') or [1, 1]; LW = X['cfg'].get('lat_w')
    if LW: X['lat'][ids] = int(LR[0])+torch.multinomial(torch.as_tensor(LW, dtype=torch.float32, device=dev), n, replacement=True, generator=g)
    else: X['lat'][ids] = torch.randint(int(LR[0]), int(LR[1])+1, (n,), device=dev, generator=g)
    U = lambda r: float(r[0])+(float(r[1])-float(r[0]))*torch.rand(n, device=dev, generator=g)
    hz = X['cfg'].get('hand_zmin')   # (11-17 b) near limit of the gloved hand, glove holes (see DEPTH_DEFAULT)
    if hz: X['hz'][ids] = U(hz)
    gc = X['cfg'].get('glove')
    if gc:
        X['gl'][0, ids] = U(gc['never']); X['gl'][1, ids] = U(gc['flicker']); X['gl'][2, ids] = U(gc['q'])
        X['gP'][ids] = _blur(torch.randn(n*2, 1, X['H'], X['W'], device=dev, generator=g), X['K']['hand']).view(n, 2, X['H'], X['W'])
    X['obs'][ids] = 0; X['ring'][:, ids] = 0; X['nren'][ids] = 0; X['pring'][:, ids] = 0; X['obs_pose'][ids] = 0; X['vring'][:, ids] = 0; X['obs_vis'][ids] = 0


def _rot(ax, th):   # (n, 3, 3) rotations about axis ax (0 x, 1 y, 2 z) by th (n,)
    c, s_ = torch.cos(th), torch.sin(th); R = torch.zeros(len(th), 3, 3, device=th.device); i, k = [a for a in range(3) if a != ax]
    R[:, ax, ax] = 1; R[:, i, i] = c; R[:, k, k] = c; R[:, i, k] = -s_; R[:, k, i] = s_; return R


def _quat2mat(q):
    import mujoco
    R = np.zeros(9); mujoco.mju_quat2Mat(R, np.asarray(q, float)); return R.reshape(3, 3)


def _blur(x, KS):
    k, nrm = KS; return torch.nn.functional.conv2d(x, k, padding=k.shape[-1]//2)/nrm


def depth_simple(env, z):
    """(12-02, user: "for depth image randomization, apply depth clipping, pixel-level Gaussian noise, and random artifacts to the raw rendered depth
    image, and depth clipping, hole filling, spatial smoothing and temporal smoothing to the raw real-world depth image" -- the real side:
    perception/depth_preproc.py). extras.student.depth.model = 'simple', depth.simple = {
      clip_m [zmin, zmax]   saturate to the range (no hit / beyond = zmax; nearer than zmin = zmin)            default [0.07, 0.40]
      sigma_mm [lo, hi]     per-episode Gaussian sigma at 0.15 m, growing with depth^2 (stereo), per pixel      default [0.5, 3.0]
      dropout_p [lo, hi]    per-episode fraction of single pixels lost (0 = invalid)                           default [0.0, 0.03]
      holes_n [lo, hi], holes_px [lo, hi]   per image, rectangular holes (0) of side lo..hi px                 default [0, 4], [2, 8]
      flying_n [lo, hi], flying_px [lo, hi] per image, small patches at a random depth in the range           default [0, 2], [1, 3]}
    z: true depth (N, C, H, W) m, 0 = no hit. Returns m, 0 = invalid."""
    X = env.x_depth; S_ = X['cfg'].get('simple') or {}; g = env.gen; dev = env.device; N, C, H, W = z.shape
    lo, hi = [float(v) for v in S_.get('clip_m', [.07, .40])]
    zc = torch.where(z <= 0, torch.full_like(z, hi), z).clamp(lo, hi)
    sig = X['sig'].view(N, 1, 1, 1)*1e-3*(zc/.15)**2
    zc = (zc+sig*torch.randn(z.shape, device=dev, generator=g)).clamp(lo, hi)
    u = torch.rand(z.shape, device=dev, generator=g); zc = torch.where(u < X['drop'].view(N, 1, 1, 1), torch.zeros_like(zc), zc)
    vv = torch.arange(H, device=dev).view(1, 1, H, 1); uu = torch.arange(W, device=dev).view(1, 1, 1, W)
    def rects(nr, pr):
        n_ = torch.randint(int(nr[0]), int(nr[1])+1, (N, C), device=dev, generator=g); m_ = torch.zeros(z.shape, dtype=torch.bool, device=dev)
        for i in range(int(nr[1])):
            cy = torch.randint(0, H, (N, C, 1, 1), device=dev, generator=g); cx = torch.randint(0, W, (N, C, 1, 1), device=dev, generator=g)
            hy = torch.randint(int(pr[0]), int(pr[1])+1, (N, C, 1, 1), device=dev, generator=g); hx = torch.randint(int(pr[0]), int(pr[1])+1, (N, C, 1, 1), device=dev, generator=g)
            m_ |= (n_ > i).view(N, C, 1, 1) & ((vv-cy).abs()*2 < hy) & ((uu-cx).abs()*2 < hx)
        return m_
    zc = torch.where(rects(S_.get('holes_n', [0, 4]), S_.get('holes_px', [2, 8])), torch.zeros_like(zc), zc)
    fm = rects(S_.get('flying_n', [0, 2]), S_.get('flying_px', [1, 3]))
    zc = torch.where(fm, lo+(hi-lo)*torch.rand((N, C, 1, 1), device=dev, generator=g).expand_as(zc), zc)
    return zc


def depth_noise(env, z, obj, hand=None):
    """Simulated stereo depth (m, 0 = invalid) from true depth z (N, 2, H, W), the held-object mask and the own-hand mask."""
    X = env.x_depth; dc = X['cfg']; g = env.gen; dev = env.device; N, C, H, W = z.shape; r = X['r']; fB = X['f']*dc['baseline']
    P = lambda k: _p(X, k).view(N, 1, 1, 1)
    bg = z <= 0; zt = torch.where(bg, torch.full_like(z, 2.), z).clamp(min=1e-3)
    rn = lambda: torch.randn(N*C, 1, H, W, device=dev, generator=g)
    n = P('white')*r*r*rn().view(N, C, H, W)+P('corr')*r*_blur(rn(), X['K']['corr']).view(N, C, H, W)
    zn = fB/(fB/zt+n).clamp(min=1e-3)*(1+X['scale'].view(N, 1, 1, 1))
    jump = torch.zeros_like(z, dtype=torch.bool); dv = (zt[:, :, 1:]-zt[:, :, :-1]).abs() > .005; dh = (zt[..., 1:]-zt[..., :-1]).abs() > .005
    jump[:, :, 1:] |= dv; jump[:, :, :-1] |= dv; jump[..., 1:] |= dh; jump[..., :-1] |= dh
    u = torch.rand(z.shape, device=dev, generator=g); fat = jump & (u < P('edge_fat'))
    zfg = -torch.nn.functional.max_pool2d(-zt.view(N*C, 1, H, W), 3, 1, 1).view(N, C, H, W)
    zn = torch.where(fat, zfg*(1+X['scale'].view(N, 1, 1, 1)), zn)
    bad = jump & ~fat & (torch.rand(z.shape, device=dev, generator=g) < P('edge_drop'))
    gh = _blur(rn(), X['K']['holes']).view(N, C, H, W) > torch.special.ndtri(1-P('holes').clamp(1e-4, .9999))
    bad |= (gh & ~hand) if (dc.get('glove') and hand is not None) else gh   # (11-17 b) on the gloved hand the glove model below replaces these
    bad |= obj & (_blur(rn(), X['K']['obj']).view(N, C, H, W) > torch.special.ndtri(1-P('obj_holes').clamp(1e-4, .9999)))
    sp = torch.rand(z.shape, device=dev, generator=g) < P('speckle'); zn = zn+sp*(torch.rand(z.shape, device=dev, generator=g)*.04-.02)
    if dc.get('hand_holes') and hand is not None:   # (11-17) gloves: blobs of the own hand lost with the episode's fraction ph
        thr = torch.special.ndtri(1-X['ph'].clamp(1e-4, .9999)).view(N, 1, 1, 1)
        bad |= hand & (_blur(rn(), X['K']['hand']).view(N, C, H, W) > thr)
    if dc.get('glove') and hand is not None:   # (11-17 b) gloves: persistent (never) + flickering hand holes
        e = float(dc['glove'].get('drift', .004)); X['gP'] = math.sqrt(1-e)*X['gP']+math.sqrt(e)*_blur(rn(), X['K']['hand']).view(N, C, H, W)
        a_, s_, q_ = (X['gl'][i].clamp(1e-4, .9999).view(N, 1, 1, 1) for i in range(3))
        t_nev = torch.special.ndtri(1-a_); t_val = torch.special.ndtri((1-a_-s_).clamp(1e-4, .9999))
        flk = (X['gP'] > t_val) & (_blur(rn(), X['K']['hand']).view(N, C, H, W) > torch.special.ndtri(1-q_))
        bad |= hand & ((X['gP'] > t_nev) | flk)
    if dc.get('hand_zmin') and hand is not None: bad |= hand & (zt < X['hz'].view(N, 1, 1, 1))
    br = int(dc.get('blank_rows', 0) or 0)
    if br > 0: bad[:, :, :br] = True; bad[:, :, H-br:] = True
    bad |= bg | (zn < dc['zmin']) | (zn > float(dc.get('zmax', 2.)))
    return torch.where(bad, torch.zeros_like(zn), zn)


def depth_update(env):
    X = getattr(env, 'x_depth', None)
    if X is None: return
    X['tick'] += 1
    if X['tick'] % int(X['cfg']['every']): return
    import warp as wp, mujoco_warp as mjw
    with wp.ScopedDevice(env.wpdev):
        mjw.camlight(env.m, env.d)
        cx, cm = wp.to_torch(env.d.cam_xpos), wp.to_torch(env.d.cam_xmat)        # camera mount error of the episode (camera frame)
        pn = []
        for j, c in enumerate(X['cams']):
            R = cm[:, c].clone(); pn.append(torch.cat([cx[:, c].clone(), R.reshape(-1, 9)], 1))   # (12-02) nominal pose, before the mount error
            cx[:, c] += (R@X['te'][:, j, :, None])[..., 0]; cm[:, c] = R@X['Re'][:, j]
        pn = torch.stack(pn, 1)
        mjw.refit_bvh(env.m, env.d, X['rc']); mjw.render(env.m, env.d, X['rc'])
        for j in range(2): mjw.get_depth(X['rc'], j, 1., X['zb'][j]); mjw.get_segmentation(X['rc'], j, X['sb'][j])
    z = torch.stack([wp.to_torch(b) for b in X['zb']], 1)
    seg = torch.stack([wp.to_torch(b)[..., 0] for b in X['sb']], 1).long(); seg = torch.where(seg < 0, torch.full_like(seg, len(X['objg'])-1), seg)
    zn = depth_simple(env, z) if X['cfg'].get('model') == 'simple' else depth_noise(env, z, X['objg'][seg], X['handg'][seg])   # (12-02) user's randomization
    new = (zn*1000.).round().clamp(0, 32767).to(torch.int16); R_ = X['ring']; dp_ = float(X['cfg'].get('drop_p', 0.))
    if dp_ > 0:   # (11-17) lost frames: the world keeps its previous frame (not on an episode's first render)
        lost = (torch.rand(new.shape[0], device=env.device, generator=env.gen) < dp_) & (X['nren'] > 0)
    nv = (X['pipv'][seg[:, 0]] & (zn[:, 0] > 0)).sum((1, 2)).float()   # (12-02) valid pipette pixels in camera 0 (the CV's visibility)
    if dp_ > 0:
        new = torch.where(lost[:, None, None, None], R_[0], new); pn = torch.where(lost[:, None, None], X['pring'][0], pn); nv = torch.where(lost, X['vring'][0], nv)
    # ring[i] = the render i ago (ring[0] = this one); the student sees ring[lat] (lat = 1: the previous render, the old behaviour)
    X['ring'] = R_ = torch.cat([new[None], R_[:-1]], 0); X['nren'] += 1; L = X['lat']
    X['pring'] = torch.cat([pn[None], X['pring'][:-1]], 0); X['vring'] = torch.cat([nv[None], X['vring'][:-1]], 0)
    X['obs'] = R_[L, torch.arange(len(L), device=L.device)]; X['obs_pose'] = X['pring'][L, torch.arange(len(L), device=L.device)]; X['obs_vis'] = X['vring'][L, torch.arange(len(L), device=L.device)]


# ---------------------------------------------------------------------------------------------- (12-02) CV approach: pipette from the wrist depth
# extras.holder.cv = {mode 'ideal' | 'icp', from_s, freeze_s, gain; ideal: min_px, bias_mm, bias_deg, noise_mm, noise_deg, mid_xy_mm, mid_yaw_deg;
# icp: h_mm [lo, hi], box_mm [along lo, along hi, perp lo, perp hi], cell_mm, n_pts, n_min, iters, trim_mm, search_mm, search_step_mm, search_deg,
# max_mm, max_deg} (user: "for the approach, don't use teacher's policy for student imitation learning, let student directly learn the CV's
# approaching to the pipette"). Replaces holder.meas_refine (a noise model the student cannot see): from from_s to freeze_s, every new wrist
# image (camera 0 = the active hand, the image the student sees, with its latency, noise, glove holes and the episode's camera mount error) is
# back-projected with the NOMINAL camera pose of that render (calibrated extrinsics on the arm FK), the points h_mm above the table inside a box
# around the current estimate are kept, and a 2D ICP aligns the pipette's top-view footprint (sampled from its visual meshes at the start pose)
# to them -> the stand offset estimate (dm, thm) that re-anchors the reach (holder_T meas=True) is updated every frame (closed loop). Starts from
# the head-camera estimate; frozen from freeze_s (the fingers reach the pipette). Deployable as is: the same computation on the real image.
def cv_init(env):
    hc = env.xcfg.get('holder') or {}; C = hc.get('cv'); env.x_cv = None
    if not C or getattr(env, 'x_depth', None) is None or not getattr(env, 'x_hold', None): return
    import mujoco
    m = env.mjm; dev = env.device; h = env.x_hold['stand']; r = np.load(env.task/'reference.npz')
    d = mujoco.MjData(m); d.qpos[:] = r['qpos_ref'][0]; mujoco.mj_kinematics(m, d)
    pipb = set()
    for root in ('right_object', 'plunger_carrier', 'pipette_plunger'):
        rid = m.body(root).id
        for b in range(m.nbody):
            p = b
            while p > 0:
                if p == rid: pipb.add(b); break
                p = int(m.body_parentid[p])
    rng = np.random.default_rng(0); P = []
    for g in range(m.ngeom):   # surface samples of the pipette's visual meshes (the rendered group 1), world frame at the start pose
        if int(m.geom_bodyid[g]) not in pipb or m.geom_group[g] != 1 or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH: continue
        mid = m.geom_dataid[g]; v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid]+m.mesh_vertnum[mid]]
        f = m.mesh_face[m.mesh_faceadr[mid]:m.mesh_faceadr[mid]+m.mesh_facenum[mid]]; A, B, Cc = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
        ar = .5*np.linalg.norm(np.cross(B-A, Cc-A), axis=1); ns = max(200, int(ar.sum()/(1e-3)**2*4))   # ~4 samples per mm^2
        i = rng.choice(len(f), ns, p=ar/ar.sum()); u, w = rng.random((2, ns)); s = np.sqrt(u)
        pts = (1-s)[:, None]*A[i]+(s*(1-w))[:, None]*B[i]+(s*w)[:, None]*Cc[i]
        P.append((d.geom_xmat[g].reshape(3, 3)@pts.T).T+d.geom_xpos[g])
    P = np.concatenate(P); hlo, hhi = [float(x)*1e-3 for x in C.get('h_mm', [10, 40])]; cell = float(C.get('cell_mm', 4.))*1e-3
    ij = np.floor(P[:, :2]/cell).astype(np.int64); key = ij[:, 0]*100000+ij[:, 1]; top = {}
    for k_, z_, xy in zip(key, P[:, 2], P[:, :2]):
        if k_ not in top or z_ > top[k_][0]: top[k_] = (z_, xy)
    fp = np.array([((np.floor(xy/cell)+.5)*cell) for z_, xy in top.values() if z_ > h['ztab']+hlo])   # top-view footprint cells above h_mm
    c0 = h['c'][:2].cpu().numpy()
    env.x_cv = dict(cfg=C, M=torch.as_tensor(fp-c0, dtype=torch.float32, device=dev), c=h['c'][:2].clone(),
                    k0=int(round(float(C.get('from_s', 1.))*100)), k1=int(round(float(C.get('freeze_s', 2.7))*100)),
                    seen=torch.zeros(env.num_envs, dtype=torch.long, device=dev), nin=torch.zeros(env.num_envs, device=dev),
                    nupd=torch.zeros(env.num_envs, dtype=torch.long, device=dev))
    a_ = np.asarray(C.get('box_mm', [-60, 170, -60, 50]), float)*1e-3; env.x_cv['box'] = a_
    print('cv approach: footprint %d cells (%.0f mm) above %.0f mm, window %.2f-%.2f s, box %s mm' % (len(fp), cell*1e3, hlo*1e3, env.x_cv['k0']/100, env.x_cv['k1']/100,
          (a_*1e3).round().tolist()), flush=True)


def cv_measure(env, dm, thm, cam=0, ids=None):
    """One ICP pass on the current student image: returns (dm', thm', inliers) from the start (dm, thm) (N, 2), (N,). ids: only these worlds
    (dm / thm then hold their rows; (12-02) the grid search is costly, the CV runs for the worlds with a new image in the window only)."""
    CV = env.x_cv; C = CV['cfg']; DX = env.x_depth; dev = env.device; H, W, f = DX['H'], DX['W'], DX['f']
    sel_ = slice(None) if ids is None else ids; N = env.num_envs if ids is None else len(ids)
    z = DX['obs'][sel_, cam].float()*1e-3; pose = DX['obs_pose'][sel_, cam]; cp, cR = pose[:, :3], pose[:, 3:].view(N, 3, 3)
    if 'uv' not in CV:
        v, u = torch.meshgrid(torch.arange(H, device=dev), torch.arange(W, device=dev), indexing='ij')
        CV['uv'] = torch.stack([(u+.5-W/2)/f, -(v+.5-H/2)/f], -1).view(-1, 2)   # planar depth, row 0 = top (scratchpad left/cv/check_proj.py)
    zz = z.view(N, -1); pc = torch.cat([CV['uv'][None]*zz[..., None], -zz[..., None]], -1)
    pw = torch.einsum('nij,npj->npi', cR, pc)+cp[:, None]; ok = zz > 0
    c = CV['c']; ca, sa = torch.cos(thm), torch.sin(thm)
    # the box in the estimated pipette frame: along = the pipette's nominal long axis (start pose) rotated by thm
    if 'ax0' not in CV:
        Mm = CV['M']; U, S_, V = torch.linalg.svd(Mm-Mm.mean(0)); CV['ax0'] = V[0]*torch.sign(V[0][0]+1e-9)
    ax = CV['ax0']; e1 = torch.stack([ca*ax[0]-sa*ax[1], sa*ax[0]+ca*ax[1]], -1); e2 = torch.stack([-e1[:, 1], e1[:, 0]], -1)
    q = pw[..., :2]-(c+dm)[:, None]; al = (q*e1[:, None]).sum(-1); pe = (q*e2[:, None]).sum(-1); b = CV['box']
    inb = ok & (al > b[0]) & (al < b[1]) & (pe > b[2]) & (pe < b[3])
    big = ok & (al > b[0]-.06) & (al < b[1]+.06) & (pe > b[2]-.06) & (pe < b[3]+.06)
    zt = torch.where(big, pw[..., 2], torch.full_like(zz, 9.)); nb = big.sum(1)
    ztab = torch.where(nb > 50, torch.quantile(zt.clamp(max=9.), .1, dim=1), torch.full((N,), env.x_hold['stand']['ztab'], device=dev))
    hlo, hhi = [float(x)*1e-3 for x in C.get('h_mm', [10, 40])]; hz = pw[..., 2]-ztab[:, None]
    sel = inb & (hz > hlo) & (hz < hhi)
    K = int(C.get('n_pts', 128)); sc = torch.where(sel, torch.rand(sel.shape, device=dev, generator=env.gen), torch.full_like(zz, -1.))
    tv, ti = sc.topk(K, dim=1); okp = tv >= 0; O = torch.gather(pw[..., :2], 1, ti[..., None].expand(-1, -1, 2))
    M = CV['M']; d_, th_ = dm.clone(), thm.clone(); trims = [float(C.get('trim_mm', 6.))*1e-3*t for t in (3., 2., 1.5)]
    if C.get('search_mm', 28):   # coarse search first (the ICP alone locks onto partial views / noise): translation grid around the start x a few yaws,
        # score = observed points that fall on the footprint (occupancy grid, model frame, 2 mm cells); the ICP then refines from the best
        if 'G' not in CV:
            gs = .002; lo_ = M.min(0).values-.01; n_ = (((M.max(0).values+.01)-lo_)/gs).ceil().long()+1; G = torch.zeros(int(n_[0]), int(n_[1]), device=dev)
            ij = ((M-lo_)/gs).round().long(); G[ij[:, 0], ij[:, 1]] = 1.
            CV['G'] = torch.nn.functional.max_pool2d(G[None, None], 3, 1, 1)[0, 0]; CV['Glo'] = lo_; CV['Gs'] = gs
            sr, st = float(C.get('search_mm', 28))*1e-3, float(C.get('search_step_mm', 4))*1e-3; g1 = torch.arange(-sr, sr+1e-9, st, device=dev)
            CV['hyp'] = torch.stack(torch.meshgrid(g1, g1, indexing='ij'), -1).view(-1, 2); CV['yaws'] = torch.deg2rad(torch.tensor(C.get('search_deg', [-4., 0., 4.]), device=dev))
        G, lo_, gs, hyp = CV['G'], CV['Glo'], CV['Gs'], CV['hyp']; n0, n1 = G.shape; best = torch.full((N,), -1., device=dev); bd, bt = d_.clone(), th_.clone()
        for dy in CV['yaws']:
            th_h = thm+dy; ca, sa = torch.cos(th_h), torch.sin(th_h)
            for s0 in range(0, N, 512):
                sl = slice(s0, min(N, s0+512)); q = O[sl, None]-(c+dm[sl])[:, None, None]-hyp[None, :, None]   # (n, Hn, K, 2)
                mx = ca[sl, None, None]*q[..., 0]+sa[sl, None, None]*q[..., 1]; my = -sa[sl, None, None]*q[..., 0]+ca[sl, None, None]*q[..., 1]
                ii = ((mx-lo_[0])/gs).round().long(); jj = ((my-lo_[1])/gs).round().long()
                ins = (ii >= 0) & (ii < n0) & (jj >= 0) & (jj < n1) & okp[sl, None]
                sc_ = (G[ii.clamp(0, n0-1), jj.clamp(0, n1-1)]*ins).sum(-1)-hyp.norm(dim=1)[None]*1e-2   # tie-break: nearer the start
                v_, i_ = sc_.max(1); bet = v_ > best[sl]
                best[sl] = torch.where(bet, v_, best[sl]); bd[sl] = torch.where(bet[:, None], dm[sl]+hyp[i_], bd[sl]); bt[sl] = torch.where(bet, th_h[sl], bt[sl])
        d_, th_ = bd, bt; CV['score'] = best
    nin = torch.zeros(N, device=dev)
    for it in range(int(C.get('iters', 8))):
        ca, sa = torch.cos(th_), torch.sin(th_); Rm = torch.stack([torch.stack([ca, -sa], -1), torch.stack([sa, ca], -1)], -2)
        Mw = c+d_[:, None]+torch.einsum('nij,mj->nmi', Rm, M)                                # (N, M, 2)
        D2 = torch.cdist(O, Mw); dn, jn = D2.min(2); Mn = torch.gather(Mw, 1, jn[..., None].expand(-1, -1, 2))
        tr = trims[min(it, len(trims)-1)]; wgt = (okp & (dn < tr)).float(); nin = wgt.sum(1); sw = nin.clamp(min=1)[:, None]
        mo = (wgt[..., None]*O).sum(1)/sw; mm = (wgt[..., None]*Mn).sum(1)/sw; A_ = Mn-mm[:, None]; B_ = O-mo[:, None]
        dl = torch.atan2((wgt*(A_[..., 0]*B_[..., 1]-A_[..., 1]*B_[..., 0])).sum(1), (wgt*(A_*B_).sum(-1)).sum(1))
        cd, sd = torch.cos(dl), torch.sin(dl); Rd = torch.stack([torch.stack([cd, -sd], -1), torch.stack([sd, cd], -1)], -2)
        good = nin >= 3
        d_new = torch.einsum('nij,nj->ni', Rd, c+d_-mm)+mo-c
        d_ = torch.where(good[:, None], d_new, d_); th_ = torch.where(good, th_+dl, th_)
    return d_, th_, nin


def cv_step(env, k):
    """per control step (holder_step): a new student image since the last update and k in [from, freeze) -> a measurement ('ideal' or 'icp'),
    blended into the live estimate (dm, thm) with gain per frame"""
    CV = getattr(env, 'x_cv', None)
    if CV is None: return
    h = env.x_hold['stand']; DX = env.x_depth; C = CV['cfg']; E = getattr(env, 'x_cvest', None) or h   # (12-02) the CV's own estimate when separate (wcv privileged)
    new = (DX['nren'] != CV['seen']) & (k >= CV['k0']) & (k < CV['k1']) & (DX['nren'] > DX['lat'])
    CV['seen'] = DX['nren'].clone()
    if not bool(new.any()): return
    if C.get('mode', 'ideal') == 'icp':   # the image-based ICP above (on the sim's 96 x 72 depth: too noisy at 25-35 cm, pipette at the image edge until ~2.3 s)
        ix_ = new.nonzero().squeeze(-1); d1, t1, nin = E['dm'].clone(), E['thm'].clone(), torch.zeros(env.num_envs, device=env.device)
        d1[ix_], t1[ix_], nin[ix_] = cv_measure(env, E['dm'][ix_], E['thm'][ix_], ids=ix_)
        if C.get('axial', 'fit') == 'prior':   # (12-02, wcv) the wrist camera sees only a stretch of the pipette: the fit slides ALONG it (19 mm p50 vs
            # 2.8 mm across, 1-1.5 deg yaw with a calibrated mount); keep the estimate's position along the measured axis, update yaw + the lateral offset
            ax = CV['ax0']; ca, sa = torch.cos(t1), torch.sin(t1); e1 = torch.stack([ca*ax[0]-sa*ax[1], sa*ax[0]+ca*ax[1]], -1)
            dd = d1-E['dm']; d1 = E['dm']+dd-(dd*e1).sum(1, keepdim=True)*e1
        ok = new & (nin >= float(C.get('n_min', 25)))
        ok &= ((d1-h['dm0']).norm(dim=1) < float(C.get('max_mm', 40.))*1e-3) & ((t1-h['thm0']).abs() < math.radians(float(C.get('max_deg', 10.))))
    else:   # 'ideal' (default): a wrist-camera pipette detector with a real CV's accuracy (per-episode bias + per-frame noise), measuring only when
        # the pipette is visible in THE STUDENT'S image (>= min_px valid pipette pixels in camera 0, same latency / drops) -> the label is a
        # function of what the student sees (with the camera mount known to calibration accuracy: depth.mount_rand small)
        nin = DX['obs_vis']; ok = new & (nin >= float(C.get('min_px', 40))); g_ = env.gen
        d1 = h['d']+h['cvb']+float(C.get('noise_mm', 1.5))*1e-3*torch.randn(h['d'].shape, device=env.device, generator=g_)
        t1 = h['th']+h['cvbt']+math.radians(float(C.get('noise_deg', .7)))*torch.randn(h['th'].shape, device=env.device, generator=g_)
    g = float(C.get('gain', .3))
    E['dm'] = torch.where(ok[:, None], E['dm']+g*(d1-E['dm']), E['dm']); E['thm'] = torch.where(ok, E['thm']+g*(t1-E['thm']), E['thm'])
    CV['nin'] = torch.where(new, nin, CV['nin']); CV['nupd'] += ok.long()


def inhand_targets(env):
    """(N, 36) privileged auxiliary target: each held object's six axis points (+-5 cm) in its wrist frame (the teacher's object term)."""
    out = []
    for s in ('right', 'left'):
        W, O = env._poses(s); R = W[:, :3, :3].transpose(1, 2); lo = R@O[:, :3, :3]; lp = (R@(O[:, :3, 3]-W[:, :3, 3])[..., None])[..., 0]
        out.append((env.axis@lo.transpose(1, 2)+lp[:, None]).flatten(1))
    return torch.cat(out, 1)


# ---------------------------------------------------------------------------------------------- (11-13) composite references (two tubes)
# task.json 'composite' (tracker/build_two_tube_task.py): the scene has a second tube body (tube2, its free joint after all others); the env
# tracks ONE tube (left_object). Before the handover frame left_object is tube 1 and tube2 waits in hole 2; at the handover (left hand open and
# away over hole 1) the two bodies' states are swapped: left_object becomes the tube in hole 2 (the reference's tube jumps there at the same
# frame), tube2 keeps tube 1 parked in hole 1. Identical tubes, so the swap is a relabelling, not a motion. tube2 moves with the rack (holder
# DR) and gets the same in-hole slack draw as the tube. The student re-measures the tube at the handover (a second head-camera look).
def multi_init(env):
    env.x_multi = None
    tj = env.task/'task.json'; cp = json.loads(tj.read_text()).get('composite') if tj.exists() else None
    if not cp: return
    m = env.mjm; j2 = m.joint(cp['tube2_joint']).id; jl = m.joint('left_object_joint').id
    env.x_multi = {'swap': int(cp['swap_frame']), 'q2': int(m.jnt_qposadr[j2]), 'v2': int(m.jnt_dofadr[j2]), 'ql': int(m.jnt_qposadr[jl]), 'vl': int(m.jnt_dofadr[jl]),
                   'done': torch.zeros(env.num_envs, dtype=torch.bool, device=env.device), 'n_swaps': 0, 'remeasure': True}


def multi_reset(env, ids, frames):
    M = getattr(env, 'x_multi', None)
    if M is None or not len(ids): return
    M['done'][ids] = frames >= M['swap']; a = M['q2']; n = len(ids); dev = env.device
    H = getattr(env, 'x_hold', None)
    if H:   # tube2 sits in the rack the whole episode: the full rack transform
        h = H['rack']; T = _H(torch.ones(n, device=dev), h['d'][ids], h['th'][ids], h['c']); p = env.qpos[ids, a:a+3]
        env.qpos[ids, a:a+3] = (T[:, :3, :3]@p[..., None])[..., 0]+T[:, :3, 3]
        qz = torch.stack([torch.cos(h['th'][ids]/2), torch.zeros(n, device=dev), torch.zeros(n, device=dev), torch.sin(h['th'][ids]/2)], -1)
        env.qpos[ids, a+3:a+7] = _qmul(qz, env.qpos[ids, a+3:a+7])
    d = env.dr or {}
    if 'object_start_xy_mm' in d:   # the same in-hole slack draw as _sample_dr gives the tube (tube2 waits in hole 2 before the handover)
        sel = frames < M['swap']; w = ids[sel]; k = len(w)
        if k:
            g = env.gen_dr; r_, th = float(d['object_start_xy_mm'])*1e-3*torch.sqrt(torch.rand(k, device=dev, generator=g)), 2*math.pi*torch.rand(k, device=dev, generator=g)
            env.qpos[w, a] += r_*torch.cos(th); env.qpos[w, a+1] += r_*torch.sin(th); yaw = math.radians(float(d.get('object_start_yaw_deg', 0.)))*(2*torch.rand(k, device=dev, generator=g)-1)
            qz = torch.stack([torch.cos(yaw/2), torch.zeros(k, device=dev), torch.zeros(k, device=dev), torch.sin(yaw/2)], -1); env.qpos[w, a+3:a+7] = _qmul(qz, env.qpos[w, a+3:a+7])


def multi_step(env):
    """after the frame advance: swap the two tube states in the worlds that just reached the handover frame"""
    M = getattr(env, 'x_multi', None)
    if M is None: return
    cross = (~M['done']) & (env.frame >= M['swap'])
    if not bool(cross.any()): return
    w = cross.nonzero().squeeze(-1); ql, q2, vl, v2 = M['ql'], M['q2'], M['vl'], M['v2']
    for buf, a, b, n in ((env.qpos, ql, q2, 7), (env.qvel, vl, v2, 6), (env.qacc_ws, vl, v2, 6)):
        x = buf[w, a:a+n].clone(); buf[w, a:a+n] = buf[w, b:b+n]; buf[w, b:b+n] = x
    M['done'][w] = True; M['n_swaps'] += len(w); env._launch(env.g_kin)
    if M['remeasure'] and getattr(env, 'x_meas', None) is not None: _measure_left(env, w, env.frame[w].clamp(max=env.nframes-1))


def _measure_left(env, ids, frames):
    """the student's tube estimate (x_meas columns 4..7), as measure() makes it at a reset, for the tube now in the left hand's next hole"""
    assert getattr(env, 'x_scan', None) is None, 'composite tasks: the scan student has no second look'
    sc = env.xcfg['student']; n = len(ids); dev = env.device; g = env.gen; a = env.x_objq['left']; q = env.qpos[ids]; qr = env.qpos_ref[frames]
    dp = q[:, a:a+3]-qr[:, a:a+3]; XE = getattr(env, 'x_ego', None) if getattr(env, 'x_hold', None) else None
    if XE is None:
        dy = _yaw_quat(q[:, a+3:a+7])-_yaw_quat(qr[:, a+3:a+7]); dy = torch.atan2(torch.sin(dy), torch.cos(dy))
        sp, sy = float(sc.get('meas_pos_mm', 5.))*1e-3, np.radians(float(sc.get('meas_yaw_deg', 2.)))
        out = [dp+sp*torch.randn(n, 3, device=dev, generator=g), (dy+sy*torch.randn(n, device=dev, generator=g))[:, None]]
    else:   # a fresh row of the head-camera estimator's error model for the tube fit (+ extra); spin not observed
        j = torch.randint(len(XE['E']), (n,), device=dev, generator=g)
        out = [dp+XE['E'][j][:, 6:9]+XE['tube']*torch.randn(n, 3, device=dev, generator=g), torch.zeros(n, 1, device=dev)]
    env.x_meas[ids, 4:8] = torch.cat(out, 1)


# ---------------------------------------------------------------------------------------------- (11-17) real Vega-U arm response
# Measured on the robot (user's real-vs-sim report, 11-12 / 11-16; one joint at a time, 0.1 rad, streamed at 100 Hz, set_joint_pos_vel with
# velocity feed-forward = the runtime default): j1 j2 j5 j6 j7 lag 49-75 ms / amplitude 0.77 at 1 Hz, 43-57 ms / 0.67-0.72 at 2 Hz, dead time
# 40-60 ms, 0.1 rad step to 90 % in 470-590 ms; j3 j4 27-37 ms / 1.00 at 1 Hz, 38-39 ms / 0.91 at 2 Hz, step 110-120 ms. The training sim
# tracked with ~0 lag. Model per arm joint on the streamed target c (100 Hz ticks): dead time d, then y' = (c(t-d) - y) / tau + alpha c'(t-d)
# (first-order lag with partial velocity feed-forward); d 40 ms, tau 0.25 s, alpha 0.66 (j1 j2 j5-7) reproduces 74 ms / 0.78 at 1 Hz and
# 53 ms / 0.70 at 2 Hz; d 30 ms, tau 0.035 s, alpha 0.95 (j3 j4) 33 ms / 1.00 and step t90 110 ms. Position-only rows (no feed-forward) fit
# worse (not used on the robot). DR keys (dr dict, ranges): arm_delay_ticks (10 ms ticks, per world), arm_tau_j34, arm_tau_other (s),
# arm_ff_j34, arm_ff_other (alpha), per world and joint. Non-arm actuators of the arm group (waist / head, if any) pass through unchanged.
def arm_lag_init(env):
    d = getattr(env, 'dr', None) or {}; env.x_lag = None
    if 'arm_delay_ticks' not in d: return
    N = env.num_envs; dev = env.device; ia = env.x_arm.tolist(); names = [env.action_names[i] for i in ia]; na = len(ia)
    B = torch.tensor([('_arm_j3' in n or '_arm_j4' in n) for n in names], device=dev); A = torch.tensor(['_arm_j' in n for n in names], device=dev)
    D = int(math.ceil(float(d['arm_delay_ticks'][1])))+1
    env.x_lag = dict(buf=env.x_tick[None].repeat(D+1, 1, 1), y=env.x_tick.clone(), d=torch.zeros(N, dtype=torch.long, device=dev),
                     tau=torch.full((N, na), .25, device=dev), alpha=torch.ones(N, na, device=dev), B=B, arm=A, D=D)


def arm_lag_sample(env, ids, uni):
    """per-world draw (called from vega_res_env._sample_dr); uni(shape, [lo, hi]) uniform"""
    L = env.x_lag; d = env.dr; n = len(ids); na = L['tau'].shape[1]
    L['d'][ids] = torch.round(uni((n,), d['arm_delay_ticks'])).long().clamp(0, L['D']-1)
    L['tau'][ids] = torch.where(L['B'][None], uni((n, na), d.get('arm_tau_j34', [.035, .035])), uni((n, na), d.get('arm_tau_other', [.25, .25])))
    L['alpha'][ids] = torch.where(L['B'][None], uni((n, na), d.get('arm_ff_j34', [.95, .95])), uni((n, na), d.get('arm_ff_other', [.66, .66])))
    return L['d'][ids].float()


def arm_lag_step(env, c, dt_tick):
    L = env.x_lag; L['buf'] = torch.roll(L['buf'], 1, 0); L['buf'][0] = c; w = env.world
    cd = L['buf'][L['d'], w]; cp = L['buf'][L['d']+1, w]
    y = L['y']+(dt_tick/L['tau']).clamp(max=1.)*(cd-L['y'])+L['alpha']*(cd-cp); L['y'] = y
    return torch.where(L['arm'][None], y, c)


def lag_reset(env, ids):
    L = getattr(env, 'x_lag', None)
    if L is None or not len(ids): return
    L['buf'][:, ids] = env.x_tick[ids][None]; L['y'][ids] = env.x_tick[ids]


def arm_comp_init(env):
    """extras.arm_lag_comp = {delay_s, tau_j34, tau_other, ff_j34, ff_other}: the reference arm command (env.cmd_sim, sim rate) is pre-compensated
    for the nominal arm response: the inverse of the lag model, u: alpha tau u' + u = c + tau c' (a stable low-pass of c + tau c'), sent delay_s early,
    so that the nominal arm follows the original command (the policy residual is not compensated). The real runtime must stream the same u."""
    C = env.xcfg.get('arm_lag_comp')
    if not C: return
    from scipy.signal import lfilter
    cs = env.cmd_sim.cpu().numpy().astype(np.float64); dt = float(env.dt); nd = int(round(float(C['delay_s'])/dt))
    for i in env.x_arm.tolist():
        n = env.action_names[i]
        if '_arm_j' not in n: continue
        b = ('_arm_j3' in n or '_arm_j4' in n); tau = float(C['tau_j34' if b else 'tau_other']); a = float(C['ff_j34' if b else 'ff_other'])
        c = cs[:, i]; w = c+tau*np.gradient(c, dt); k = 1.-math.exp(-dt/(a*tau))
        u, _ = lfilter([k], [1., -(1.-k)], w, zi=[(1.-k)*c[0]])
        cs[:, i] = np.r_[u[nd:], np.repeat(u[-1], nd)] if nd else u
    env.cmd_sim = torch.as_tensor(cs, dtype=env.cmd_sim.dtype, device=env.cmd_sim.device); env.cfg['arm_lag_comp'] = dict(C)


def term_relax_init(env):
    """extras.term_relax = {from_s, to_s, drop_dist_m}: over that reference-time window the right object's deviation terminations (relative /
    world position, orientation, axis points vs the reference) are replaced by a real drop: object farther than drop_dist_m from the wrist.
    (The swing regrasp trips the 5 cm / 45 deg tests transiently while the pipette stays in the hand: PPO v12 58 flagged, 2 real drops.)"""
    # (11-18) extras.rel_term = {from_s}: the right object's RELATIVE checks (pipette vs the wrist: position, orientation, axis points) only from
    # from_s on (v16: the end of the descent); before, only the world-frame checks (pipette knocked away). With the ready pose ~25 cm from the
    # pipette, the head-camera estimate error (10 mm / 3 deg, levered by the distance) tripped the 5 cm relative test at t = 0 in ~5 % of worlds.
    R_ = env.xcfg.get('rel_term'); env.x_relgate = None
    if R_: env.x_relgate = torch.as_tensor(np.asarray(env.times) >= float(R_.get('from_s', 0.)), device=env.device)
    C = env.xcfg.get('term_relax'); env.x_trelax = None
    if not C: return
    t = np.asarray(env.times); env.x_trelax = torch.as_tensor((t >= float(C['from_s'])) & (t <= float(C['to_s'])), device=env.device)
    # (11-24) term_relax.min_rise_m: inside the window the pipette must also stay lifted (origin >= its rest height + min_rise_m); without it a
    # pipette left lying on the table within drop_dist_m of the wrist was not a failure (kin_p01g1: never lifted, 0.94 "success")
    env.x_trelax_z = float(env.O_ref['right'][0][2, 3])+float(C['min_rise_m']) if C.get('min_rise_m') is not None else None
    env.x_trelax_zg = torch.as_tensor(t >= float(C.get('min_rise_from_s', C['from_s'])), device=env.device)   # from when (reference time) it applies
