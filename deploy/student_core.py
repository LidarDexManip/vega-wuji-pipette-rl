"""Real-robot runtime (layer: POLICY CORE). The deployable student of the d02 line for ONE robot: no physics, no GPU needed.

What the student saw and did in training is computed by the TRAINING CODE ITSELF, called on a one-world stand-in for the env (`_Shim`):
  observation   rl/vega_res_env.BimanualGpuEnv._observe_deployable  (joint history, reference tables, phase, clip progress)
                + rl/vega_extras.student_parts                      (measured objects / holders, re-anchoring delta, wrist references)
  action        rl/vega_extras.smooth_residual (EMA), thumb press scale, group scales  (= vega_res_env.step)
  arm command   rl/vega_extras.holder_step + arm_command            (holder re-anchoring by IK, 100 Hz ticks, joint-limit margin,
                                                                      speed cap, residual slope feed-forward)
Only the physics is replaced: the joint state comes from the robot's encoders, the two wrist depth images from the real cameras, and the
holder / object estimate from the head camera (deploy/zed_calib.py + perception/ego_holders.estimate) once at the start.
deploy/test_parity.py checks this core against the training env step by step (observation, action, every physics-substep command).

Timing (= training): policy 50 Hz (20 ms); reference frames 100 Hz (2 per step); 8 physics substeps of 2.5 ms per step; the arm target is a
100 Hz tick (substeps 0 and 4); the finger target follows the reference every substep in simulation (the robot samples it at the ticks).
Depth images: the student saw a render from 2-3 steps earlier, a new one every 2nd step, and zeros for the first 2 steps of an episode.

  core = StudentCore(ckpt, config_json, task_dir)
  core.reset(q54, qd54, meas)            # meas: holder / object estimate (Measurement), start frame 0
  out = core.step(q54, qd54, depth)      # -> action (54), obs, ticks: arm / finger targets for the next 20 ms
"""
from __future__ import annotations

import json, math, sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'rl'), str(ROOT/'common'), str(ROOT)]
import vega_extras as X                       # noqa: E402  (training code, used as is)
import vega_res_env as E                      # noqa: E402
from deploy import scene as S                 # noqa: E402

SIDES = ('right', 'left')
TICKS_PER_STEP = 2                            # 100 Hz arm streaming, 50 Hz policy


@dataclass
class Measurement:
    """The robot's ONE-TIME estimate at the episode start (training: vega_extras.measure / holder_reset, meas=True).
    Holders: the env's (dx, dy, dyaw) offsets of the stand / rack from their nominal scene poses (vega_extras._H about the holder centre).
    Objects: (dx, dy, dz, dyaw) of the pipette / tube vs the reference at the start frame. The pick / place holes select the hole pair."""
    stand: tuple = (0., 0., 0.)               # dx m, dy m, dyaw rad
    rack: tuple = (0., 0., 0.)
    obj_right: tuple = (0., 0., 0., 0.)       # pipette: dx dy dz m, dyaw rad
    obj_left: tuple = (0., 0., 0., 0.)        # tube: dx dy dz m, dyaw (the camera does not see the tube's spin: 0)
    pick_hole: str = ''                       # '' = the reference's own hole (task.json ref_holes)
    place_hole: str = ''
    table_dz: float = 0.                      # (p01) table height vs the robot: real - scene, m (< 0: lower); extras.holder.table_meas_mm
    source: dict = field(default_factory=dict)

    @staticmethod
    def from_estimate(est, core):
        """perception/ego_holders.estimate output -> Measurement, as vega_extras.measure builds it from the estimator's error model:
        pipette = the stand estimate applied to its seat (slack not observed); tube = the estimator's tube position; tube spin 0."""
        st = (est['stand']['d'][0], est['stand']['d'][1], est['stand']['dth'])
        rk = (est['rack']['d'][0], est['rack']['d'][1], est['rack']['dth'])
        k0 = 0; qr = core.qpos_ref_np[k0]; ar, al = core.obj_adr['right'], core.obj_adr['left']
        c = core.holder_c['stand']; th = st[2]; R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
        p = qr[ar:ar+3].astype(float); pm = p.copy(); pm[:2] = R@(p[:2]-c[:2])+c[:2]+np.asarray(st[:2])
        right = (*(pm-p), th)
        hole = (est.get('tube_fit') or {}).get('hole')
        if 'tube' in est: left = (*(np.asarray(est['tube'])-qr[al:al+3]), 0.)
        else: left = (0., 0., 0., 0.)
        return Measurement(stand=st, rack=rk, obj_right=right, obj_left=left, pick_hole=hole or '', place_hole=hole or '', source={'estimate': est})

    def vector(self):
        """the 14 measured values in the actor's order: obj right (4), obj left (4), stand (3), rack (3)"""
        return np.r_[self.obj_right, self.obj_left, self.stand, self.rack].astype(np.float32)


def _lag_comp(x, names, dt, C):
    """rl/vega_extras.arm_comp_init's pre-compensation of the arm columns of x (rows at the sim rate): u: alpha tau u' + u = x + tau x',
    advanced by delay_s"""
    from scipy.signal import lfilter
    x = np.array(x, np.float64); nd = int(round(float(C['delay_s'])/dt))
    for i, n in enumerate(names):
        if '_arm_j' not in n: continue
        b = ('_arm_j3' in n or '_arm_j4' in n); tau = float(C['tau_j34' if b else 'tau_other']); a = float(C['ff_j34' if b else 'ff_other'])
        c = x[:, i]; w = c+tau*np.gradient(c, dt); k = 1.-math.exp(-dt/(a*tau))
        u, _ = lfilter([k], [1., -(1.-k)], w, zi=[(1.-k)*c[0]])
        x[:, i] = np.r_[u[nd:], np.repeat(u[-1], nd)] if nd else u
    return x


class _Shim:
    """The attributes of a one-world vega_res_env.BimanualGpuEnv that the observation / command functions read and write."""


class StudentCore:
    def __init__(self, ckpt, config, task, device='cpu', residual_scale=1., img_latency='sim'):
        cfg = json.loads(Path(config).read_text()) if not isinstance(config, dict) else config
        self.cfg = cfg; self.device = dev = device; self.task = Path(task)
        self.residual_scale = float(residual_scale)            # 1 = the policy as trained; 0 = reference playback (bring-up only)
        # wrist images: 'sim' = the training env's bookkeeping (a new render shown one render interval later: parity tests); 'direct' = a real
        # camera frame shown at once (it is already ~30 ms old at 60 fps: with the 20 ms hold that is the trained 1-render latency, 40-60 ms)
        assert img_latency in ('sim', 'direct'); self.img_latency = img_latency
        ck = torch.load(ckpt, map_location=dev, weights_only=False)
        sys.path.insert(0, str(ROOT/'rl')); from distill import Student, StudentCNN
        if ck.get('depth'):
            W, H = ck['depth']['res']; self.net = StudentCNN(ck['nin'], ck['nout'], ck['hidden'], (H, W), aux=ck.get('aux', 0))
            self.img_hw = (H, W); self.depth_every = int(ck['depth'].get('every', 2))
        else:
            self.net = Student(ck['nin'], ck['nout'], ck['hidden']); self.img_hw = None; self.depth_every = None
        self.net.load_state_dict(ck['student']); self.net.to(dev).eval()
        self.ckpt_layout = ck['actor_layout']; self.action_names = list(ck['action_names'])
        # (11-20) residual student with its own descent "go" (distill RGO): output nu = a logit, > 0 = descend now; at the descent gate
        # (extras.event_gate) the reference clock waits for it (at most cap_s). Direct (absolute-command) students are not supported here.
        assert not ck.get('direct'), 'direct (absolute-command) students are not supported by this core'
        self.residual_go = bool(ck.get('residual_go'))

        m = S.load_model(self.task); self.mjm = m
        r = np.load(self.task/'reference.npz'); self.ref = r
        sh = self.sh = _Shim(); sh.mjm = m; sh.task = self.task; sh.device = dev; sh.num_envs = 1
        f32 = dict(dtype=torch.float32, device=dev); T = lambda x: torch.as_tensor(np.asarray(x), **f32)
        sh.dt = float(m.opt.timestep); assert math.isclose(float(r['sim_dt']), sh.dt)
        sh._bz_weight = lambda extra_s=0.: torch.ones(1, device=dev)   # (11-17 b) base_z_ramp false (p01 configs): the table height counts from the reset
        sh.substeps = int(round(E.CONTROL_DT/sh.dt)); sh.per_frame = int(round(.01/sh.dt)); sh.frame_step = int(round(E.CONTROL_DT/.01))
        # ---- layout, scales, ranges (vega_res_env.__init__)
        sh.nu = m.nu; acts = [m.actuator(i).name for i in range(m.nu)]; sh.action_names = acts
        assert acts == self.action_names, 'checkpoint action order != task actuators'
        assert ck['nout'] == m.nu+(1 if self.residual_go else 0), f"checkpoint outputs {ck['nout']} != {m.nu} actuators (+1 go)"
        jid = m.actuator_trnid[:, 0]; sh.aq = torch.as_tensor(m.jnt_qposadr[jid], device=dev); sh.av = torch.as_tensor(m.jnt_dofadr[jid], device=dev)
        finger = np.array([n.startswith(('r_', 'l_')) for n in acts])
        arm_scale = cfg.get('arm_scale') or .08; finger_scale = cfg.get('finger_scale') or .25
        sh.scale = T(np.where(finger, finger_scale, arm_scale))
        gs = cfg.get('group_scale')
        if gs:
            sel = {'FL': lambda n: n.startswith('l_'), 'FR': lambda n: n.startswith('r_'), 'AL': lambda n: n.startswith('L_arm'), 'AR': lambda n: n.startswith('R_arm'), 'W': lambda n: False}
            for k, v in gs.items(): sh.scale[torch.as_tensor([i for i, n in enumerate(acts) if sel[k](n)], device=dev)] = float(v)
        kp, kv = m.actuator_gainprm[:, 0], -m.actuator_biasprm[:, 2]
        sh.lo, sh.hi = T(m.actuator_ctrlrange[:, 0]), T(m.actuator_ctrlrange[:, 1])
        sh.finger_mask = T(finger).bool()
        sh.rthumb = torch.as_tensor([i for i, n in enumerate(acts) if n.startswith('r_thumb_')], device=dev)
        self.thumb_press_scale = cfg.get('thumb_press_scale')
        # ---- reference and the sim-rate command (demo command + the servo lead kv/kp qdot_ref + inverse-dynamics feed-forward tau/kp)
        sh.nframes = len(r['timestamps']); sh.qpos_ref, sh.qvel_ref = T(r['qpos_ref']), T(r['qvel_ref'])
        self.verbatim = bool(r['ctrl_sim_verbatim']) if 'ctrl_sim_verbatim' in r.files else False
        arm = ~finger; qd = r['qvel_ref'][:, m.jnt_dofadr[jid]]
        tau = E.BimanualGpuEnv.reference_torques(m, r)
        self.lead_vel = np.zeros_like(r['ctrl_sim']); self.lead_tau = np.zeros_like(r['ctrl_sim'])
        for i in np.flatnonzero(arm):
            self.lead_vel[:, i] = np.interp(r['sim_times'], r['timestamps'], qd[:, i])           # rad/s, the reference joint velocity
            self.lead_tau[:, i] = np.interp(r['sim_times'], r['timestamps'], tau[:, i])          # N m, M qdd + c (gravity: gravcomp)
        lead_v = self.lead_vel*(kv/kp)[None]; lead_t = self.lead_tau/kp[None]; lead_v[:, ~arm] = 0.; lead_t[:, ~arm] = 0.
        self.kp, self.kv = kp, kv
        if not self.verbatim:
            # the env adds the servo lead kv/kp qd_ref and the inverse-dynamics feed-forward tau/kp to the kinematic arm command
            sh.cmd_sim = T(r['ctrl_sim']+lead_v+lead_t)
            self.lead_q_vel, self.lead_q_tau, self.p_vel = lead_v, lead_t, self.lead_vel
        else:
            # (11-17, tasks from rl/bake_arm_comp.py) ctrl_sim already IS the env's command: lead + feed-forward, then the arm-response
            # pre-compensation u = L^-1(c) (vega_extras.arm_comp_init: inverse lag filter + time advance; task.json / reference arm_lag_comp).
            # The env applies it as is. For the robot the same split as above, through the same (linear) filter: q* = u - L^-1(kv/kp qd_ref)
            # - L^-1(tau/kp) = L^-1(q_ref), qd* = its time derivative; the tau part is handed back as arm_tau_ff (the runner folds it in).
            sh.cmd_sim = T(r['ctrl_sim'])
            C = json.loads(str(r['arm_lag_comp'])) if 'arm_lag_comp' in r.files else None
            filt = (lambda x: _lag_comp(x, acts, float(r['sim_dt']), C)) if C else (lambda x: x)
            self.lead_q_vel, self.lead_q_tau = filt(lead_v), filt(lead_t)
            p_ref = r['ctrl_sim']-self.lead_q_vel-self.lead_q_tau; self.p_vel = np.gradient(p_ref, float(r['sim_dt']), axis=0); self.p_vel[:, ~arm] = 0.
            self.arm_lag_comp = C
        sh.ctrl_frame = T(r['controls']); sh.phase = torch.as_tensor(r['phase'], device=dev).long(); sh.press = sh.phase == 2
        sh.plunger_ref = T(r['plunger'])
        import mujoco
        d = mujoco.MjData(m); Wl = {s: [] for s in SIDES}
        wid = {s: m.body(E.WRIST_BODY[s]).id for s in SIDES}
        for k in range(sh.nframes):
            d.qpos[:] = r['qpos_ref'][k]; mujoco.mj_kinematics(m, d)
            for s in SIDES: Wl[s].append(np.r_[np.c_[d.xmat[wid[s]].reshape(3, 3), d.xpos[wid[s]]], [[0, 0, 0, 1]]])
        sh.W_ref = {s: T(np.array(Wl[s])) for s in SIDES}
        # ---- deployable actor (vega_res_env._actor_init) and the real-robot command path state (vega_extras.init, the parts it needs)
        sh.obs_mode = 'deployable'; sh.dr_on = False; sh.obs_noise = {}; sh.obs = None
        E.BimanualGpuEnv._actor_init(sh)
        sh.xcfg = X.merge(X.DEFAULT, cfg.get('extras') or {}); sh.cfg = {}
        sh.x_arm = torch.as_tensor([i for i, n in enumerate(acts) if not n.startswith(('r_', 'l_'))], device=dev)
        jr = torch.as_tensor(m.jnt_range[m.actuator_trnid[sh.x_arm.cpu().numpy(), 0]], **f32)
        sh.x_alo, sh.x_ahi = jr[:, 0]+sh.xcfg['margin_rad'], jr[:, 1]-sh.xcfg['margin_rad']
        armi = sh.x_arm.cpu().numpy()
        sh.x_ffr = torch.as_tensor(-m.actuator_biasprm[armi, 2]/np.maximum(m.actuator_gainprm[armi, 0], 1e-9), **f32)
        z = lambda *s: torch.zeros(*s, **f32)
        sh.x_af = z(1, sh.nu); sh.x_rlast = z(1, sh.nu); sh.x_rprev = z(1, sh.nu); sh.x_prev_arm = z(1, len(armi)); sh.x_tick = z(1, len(armi))
        sh.x_tickq = z(1, len(armi)); sh.x_sub = 0; sh.x_base = torch.zeros(1, dtype=torch.long, device=dev); sh.x_hold = None
        # holders, hole pairs, arm IK (vega_extras.holder_init, unchanged; it needs the DR geom fields only to copy them)
        sh.mf = {'geom_pos': T(m.geom_pos)[None], 'geom_quat': T(m.geom_quat)[None]}
        X.holder_init(sh)
        assert sh.x_hold, 'the student config has no extras.holder: nothing to re-anchor (unexpected for the d02 students)'
        sh.x_holes_pairs = sh.x_holes['pairs'] if sh.x_holes is not None else None
        di = X.depth_init; X.depth_init = lambda env: setattr(env, 'x_depth', None)   # the renderer (MuJoCo Warp): real cameras instead
        try: X.student_init(sh)                                  # actor layout (+ measured parts, wrist references) and x_meas
        finally: X.depth_init = di
        assert [(l['name'], l['size']) for l in sh.actor_layout] == [(l['name'], l['size']) for l in self.ckpt_layout], 'actor layout differs from the checkpoint'
        assert sh.actor_dim == ck['nin']
        sh.x_prevnoise = 0.   # (11-18 f) student.prev_out_noise: training-only noise on the previous-output inputs
        # (11-20) residual-go: this world is student-driven (vega_extras._student_mask: no alignment servo, the gate waits for the student's go)
        sh.x_smask = torch.ones(1, dtype=torch.bool, device=dev) if self.residual_go else None; sh.x_go = None

        def _poses(side):   # the gate's wrist pose (vega_res_env._poses): FK of the measured arm joints (only logged: the go decides)
            L = 'R' if side == 'right' else 'L'; return sh.x_ik.fk(L, sh.h_q[0][:, sh.x_arm_side[L]]), None
        sh._poses = _poses
        self.go = None; self.go_logit = None; self.gate_hold = False
        # ---- per-episode state
        sh.frame = torch.zeros(1, dtype=torch.long, device=dev); sh.start = sh.frame.clone(); sh.episode_length_buf = sh.frame.clone()
        sh.prev_a = z(1, sh.nu); sh.qpos = z(1, m.nq); sh.qvel = z(1, m.nv)
        self.qpos_ref_np = r['qpos_ref']; self.aq_np = sh.aq.cpu().numpy(); self.arm_idx = armi; self.finger_idx = np.flatnonzero(finger)
        self.obj_adr = {s: int(m.jnt_qposadr[m.joint(E.OBJECT_JOINT[s]).id]) for s in SIDES}
        self.holder_c = {nm: sh.x_hold[nm]['c'].cpu().numpy() for nm in sh.x_hold}
        self.hole_names = sorted({h for p in (sh.x_holes_pairs or []) for h in p})
        self.ref_holes = sh.x_holes['ref_holes'] if sh.x_holes is not None else None
        self.img = None; self.img_pend = None; self.n_img_calls = 0; self.started = False

    # ------------------------------------------------------------------------------------------------------------------------ episode
    def start_pose(self, meas: Measurement, frame0=0):
        """Joint targets (54) the robot must be at before step 0: the reference pose of the start frame with both arms moved by IK to the
        MEASURED holders (training: holder_reset moves the arms to the TRUE holders; the robot only has its estimate)."""
        sh = self.sh; self._set_meas(meas)
        f = torch.as_tensor([frame0], device=self.device)
        Hm = {nm: X.holder_T(sh, nm, f, None, meas=True) for nm in sh.x_hold}
        qa = sh.qpos_ref[f][:, sh.aq]; dq = X._arm_delta(sh, qa, Hm); q = qa.clone(); q[:, sh.x_arm] += dq[:, sh.x_arm]
        return q[0].cpu().numpy().astype(np.float64)

    def _set_meas(self, meas: Measurement):
        sh = self.sh; dev = self.device
        for nm, v in (('stand', meas.stand), ('rack', meas.rack)):
            sh.x_hold[nm]['dm'][:] = torch.as_tensor(v[:2], dtype=torch.float32, device=dev); sh.x_hold[nm]['thm'][:] = float(v[2])
            sh.x_hold[nm]['d'][:] = sh.x_hold[nm]['dm']; sh.x_hold[nm]['th'][:] = sh.x_hold[nm]['thm']     # true offsets unknown: = estimate
        if sh.x_holes is not None:
            pick = meas.pick_hole or self.ref_holes[0]; place = meas.place_hole or self.ref_holes[1]
            pairs = [tuple(p) for p in sh.x_holes_pairs]
            if (pick, place) not in pairs:
                raise ValueError(f'hole pair {pick}->{place} was never trained; trained pairs: {pairs}')
            sh.x_holes['idx'][:] = pairs.index((pick, place))
        dzm = sh.x_hold.get('stand', {}).get('dzm')
        if dzm is not None: dzm[:] = float(meas.table_dz)
        elif meas.table_dz: raise ValueError('the config has no extras.holder.table_meas_mm: the student does not use a table height')
        sh.x_meas = torch.as_tensor(meas.vector(), device=dev)[None]

    def reset(self, q, qd, meas: Measurement, frame0=0):
        """Episode start (vega_res_env.reset_envs + vega_extras.reset / holder_reset / measure, for the command path and the actor state).
        q / qd: measured joint positions / velocities (54, actuator order). Returns the first observation."""
        sh = self.sh; dev = self.device; self._set_meas(meas)
        f = torch.as_tensor([frame0], dtype=torch.long, device=dev)
        sh.frame[:] = f; sh.start[:] = f; sh.episode_length_buf[:] = 0; sh.prev_a.zero_()
        sh.x_af.zero_(); sh.x_rlast.zero_(); sh.x_rprev.zero_()
        if getattr(sh, 'x_gate', None) is not None: X.gate_reset(sh, torch.zeros(1, dtype=torch.long, device=dev))
        sh.x_go = None; self.go = None; self.go_logit = None; self.gate_hold = False
        Hm = {nm: X.holder_T(sh, nm, f, None, meas=True) for nm in sh.x_hold}
        row = (f*sh.per_frame).clamp(max=len(sh.cmd_sim)-1); c = sh.cmd_sim[row]; dqc = X._arm_delta(sh, c, Hm)
        sh.x_hdelta = dqc.clone(); ca = (c+dqc)[:, sh.x_arm].clamp(sh.x_alo, sh.x_ahi)
        sh.x_prev_arm = ca.clone(); sh.x_tick = ca.clone(); sh.x_tickq = ca.clone()
        self.img = None; self.img_pend = None; self.n_img_calls = 0; self.started = True
        return self._observe(q, qd, None)

    # ------------------------------------------------------------------------------------------------------------------------ step
    @torch.no_grad()
    def act(self, obs, img):
        x = torch.as_tensor(obs, dtype=torch.float32, device=self.device)[None]
        if self.img_hw is None: a = self.net(x)
        else: a = self.net(x, torch.as_tensor(img, device=self.device)[None])
        return a[0].clamp(-1, 1)

    def step(self, obs, img, q, qd, depth_new):
        """One 20 ms control step. obs / img: the observation of the current state (from reset() or the previous step()); q, qd: the joint
        state measured at the END of this step's 20 ms (fed to the next observation; pass None and call observe() later on the robot);
        depth_new: the latest wrist depth pair (2, H, W) int16 mm or None. Returns dict(action, ticks, obs_next, img_next)."""
        sh = self.sh
        a = self.act(obs, img)
        ticks, ctrl_sub = self.command(a)
        out = {'action': a.cpu().numpy(), 'ticks': ticks, 'ctrl_substeps': ctrl_sub}
        if q is not None: o, im = self._observe(q, qd, depth_new); out.update(obs_next=o, img_next=im)
        return out

    def command(self, a):
        """vega_res_env.step without the physics: action -> residual (scales, thumb press, EMA) -> per-substep actuator targets; the
        reference clock advances by one step. Returns the 100 Hz ticks and all 8 substep commands (sim actuator semantics)."""
        sh = self.sh; dev = self.device
        a = torch.nan_to_num(torch.as_tensor(a, dtype=torch.float32, device=dev).reshape(1, -1), 0.)
        if self.residual_go:   # (11-20) = record_pickup / distill: x_go = output[nu] > 0, the env steps on output[:nu]
            self.go_logit = float(a[0, sh.nu]); sh.x_go = a[:, sh.nu] > 0; self.go = bool(sh.x_go[0]); a = a[:, :sh.nu]
        a = a.clamp(-1, 1)
        r = a*sh.scale
        if self.thumb_press_scale is not None:
            inp = sh.press[sh.frame.clamp(max=sh.nframes-1)]; r[:, sh.rthumb] = torch.where(inp[:, None], r[:, sh.rthumb]*self.thumb_press_scale, r[:, sh.rthumb])
        r = X.smooth_residual(sh, X.arm_freeze(sh, r)); sh.res = r; sh.prev_a = a   # (11-18 g) extras.arm_freeze (no-op without it)
        rapp = r*self.residual_scale
        k = sh.frame.clamp(max=sh.nframes-1); X.holder_step(sh, k)
        base = sh.frame*sh.per_frame; X.begin_step(sh, rapp, base)
        ctrl_sub = []; ticks = []; hold = max(1, int(round(1./(sh.xcfg['cmd_hz']*sh.dt)))) if sh.xcfg.get('cmd_hz') else 1
        for s in range(sh.substeps):
            sh.x_sub = s
            row = (base+s).clamp(max=len(sh.cmd_sim)-1)
            cmd = sh.cmd_sim[row]+rapp
            ctrl = torch.clamp(X.arm_command(sh, cmd), sh.lo, sh.hi)
            ctrl_sub.append(ctrl[0].cpu().numpy())
            if s % hold == 0:
                ticks.append(self._tick(int(row[0]), ctrl[0], rapp[0], s, hold))
        sh.frame += X.frame_advance(sh); sh.episode_length_buf += 1
        self.gate_hold = bool(sh.x_gate_hold[0]) if getattr(sh, 'x_gate', None) is not None else False   # the reference clock waits (go not given)
        return ticks, np.stack(ctrl_sub)

    def _tick(self, row, ctrl, rapp, s, hold):
        """One 100 Hz command for the robot. `ctrl` is the simulation's position-actuator target (it folds the servo lead kv/kp qd*,
        the inverse-dynamics term tau/kp and the residual-slope feed-forward into the position). For a servo that takes (q*, qd*, tau*)
        the same command is split back: q* = ctrl - kv/kp (qd_ref + v_res) - tau_ff/kp on the arm joints."""
        sh = self.sh; ia = self.arm_idx
        kp, kv = self.kp[ia], self.kv[ia]
        v_res = ((sh.x_rlast-sh.x_rprev)[0, sh.x_arm]/(sh.substeps*sh.dt)).clamp(-sh.xcfg['speed_cap'], sh.xcfg['speed_cap']).cpu().numpy()
        c = ctrl.cpu().numpy().astype(np.float64); vr = v_res if sh.xcfg['vel_ff'] else 0.
        qd_star = self.p_vel[row, ia]+vr
        q_star = c[ia]-self.lead_q_vel[row, ia]-self.lead_q_tau[row, ia]-kv/kp*vr
        return {'t': s*sh.dt, 'frame': int(sh.frame[0]), 'ctrl_sim': c, 'arm_q': q_star, 'arm_qd': qd_star, 'arm_tau_ff': self.lead_q_tau[row, ia]*kp,
                'finger_q': c[self.finger_idx]}

    # ------------------------------------------------------------------------------------------------------------------------ observation
    def observe(self, q, qd, depth_new):
        return self._observe(q, qd, depth_new)

    def _observe(self, q, qd, depth_new):
        """vega_res_env._observe_deployable for the measured state. q: (54) joint positions; qd: (54) joint velocities (only the arm
        entries are used: the fingers get the first difference of q at 50 Hz, as in training). depth_new: (2, H, W) int16 mm, right then
        left camera, or None (no new frame)."""
        sh = self.sh; dev = self.device
        qq = torch.as_tensor(np.asarray(q, np.float32), device=dev); vv = torch.as_tensor(np.asarray(qd, np.float32), device=dev)
        sh.qpos[0, sh.aq] = qq; sh.qvel[0, sh.av] = vv
        E.BimanualGpuEnv._observe_deployable(sh)
        img = self._image(depth_new)
        return sh.obs_actor[0].clone(), img

    def _image(self, depth_new):
        """Training: a new render every `every` observe calls, shown one interval later (pend -> obs), zeros right after a reset."""
        if self.img_hw is None: return None
        H, W = self.img_hw
        if self.img is None: self.img = torch.zeros(2, H, W, dtype=torch.int16, device=self.device); self.img_pend = self.img.clone()
        self.n_img_calls += 1
        if self.img_latency == 'direct':
            if self.n_img_calls % self.depth_every == 0 and self.n_img_calls > self.depth_every and depth_new is not None:
                d = torch.as_tensor(np.asarray(depth_new), device=self.device).to(torch.int16)
                assert tuple(d.shape) == (2, H, W), f'depth must be (2, {H}, {W}) int16 mm, got {tuple(d.shape)}'
                self.img = d
            return self.img.clone()
        if self.n_img_calls % self.depth_every == 0:
            self.img = self.img_pend
            if depth_new is not None:
                d = torch.as_tensor(np.asarray(depth_new), device=self.device).to(torch.int16)
                assert tuple(d.shape) == (2, H, W), f'depth must be (2, {H}, {W}) int16 mm, got {tuple(d.shape)}'
                self.img_pend = d
        return self.img.clone()

    # ------------------------------------------------------------------------------------------------------------------------ helpers
    @property
    def frame(self): return int(self.sh.frame[0])

    @property
    def nframes(self): return self.sh.nframes

    @property
    def done(self): return self.frame >= self.sh.nframes-1

    def phase_name(self):
        k = min(self.frame, self.sh.nframes-1); return str(self.ref['phase_names'][int(self.ref['phase'][k])]) if int(self.ref['phase'][k]) >= 0 else '-'

    def wrist_poses(self, q):
        """world poses (4x4) of both wrists from the measured arm joints (training's FK, vega_extras._IK)"""
        sh = self.sh; qq = torch.as_tensor(np.asarray(q, np.float32), device=self.device)[None]
        return {s: sh.x_ik.fk(L, qq[:, sh.x_arm_side[L]])[0].cpu().numpy() for s, L in (('right', 'R'), ('left', 'L'))}
