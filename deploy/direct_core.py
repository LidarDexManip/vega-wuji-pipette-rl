"""Real-robot runtime (layer: POLICY CORE) for DIRECT students (distill: extras.student.direct, obs 'no_ref'; e.g. student_p01L4Ad2cDt, the
left-hand pipette pick-up and regrasp). One network from the start pose to the end: it outputs the ABSOLUTE actuator command, so nothing else
runs on the robot (no reference playback, no IK re-anchoring, no planner). See the Direct Student Deployment Guide (12-01).

What the student saw and did in training (rl/vega_res_env.py _observe_deployable and step, rl/vega_extras.py student_init / measure /
direct_init / arm_command), reproduced here for one robot (deploy/test_direct_parity.py checks it against the training env):
  observation  (q, qdot, previous output) x 3 steps of history, the episode progress (frame / last), the head camera's pipette estimate
               (body origin in base_link, m; yaw vs the nominal place, rad) measured once at the start; 491 floats, raw (the network
               normalises). Finger qdot = first difference of q at 50 Hz (0 at the first step); at the first step the history is the current
               state and the previous output = (start command - cmd_mu) / cmd_sd.
  image        one depth image (int16 mm, 72 x 96), physical LEFT wrist D405 = scene camera 0 'wristcam_right' (relabelled L4 scene,
               depth.lr_swapped): a new one every 2nd step, as the camera delivers it (the network does not mirror camera 0).
  command      cmd = cmd_mu + cmd_sd y[:54] (y unclamped; y[54] = an unused gate logit); EMA e = a cmd + (1 - a) e (a = 0.25; e = cmd at
               the first step); fingers: linear ramp e_prev -> e over the step's 8 physics substeps; arm: two 100 Hz ticks (the midpoint, then
               e), each clamped to the joint range - 0.1 rad and rate-limited to speed_cap (2.5 rad/s = 0.025 rad per tick); no velocity
               feed-forward in the position target. All targets clamped to the actuator ranges.
On the robot (deploy/run_student.py -> deploy/hw/bridge.py): per step two ticks; arm (q at the tick, qd = the slope of the streamed target,
set_joint_pos_vel), fingers at the same two instants (halfway and at the end of the ramp). The inactive side (extras.active_sides: the
physical right arm / hand) is held at its start values (hold_idle; the guide: training's reference never moves it).

Action order = the scene's actuators. In the relabelled L4 scene 'R_arm_*' / 'r_*' (indices 0-26) are the PHYSICAL LEFT arm / hand and
'L_arm_*' / 'l_*' (27-53) the physical right: the same positions as the bridge's [left, right] arrays, same joint values and signs
(tracker/make_lr_template.py renames, it does not mirror the model).

  core = DirectCore(ckpt, config_json, task_dir_or_None)
  obs, img = core.reset(q54, qd54, DirectMeasurement(dx, dy, dyaw, table_dz))
  y = core.act(obs, img); ticks, ctrl_sub = core.command(y); obs, img = core.observe(q54, qd54, depth_or_None)
"""
from __future__ import annotations

import json, math, sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'rl'), str(ROOT/'common'), str(ROOT)]
import vega_extras as X                       # noqa: E402  (training code: DEFAULT / merge / _H)
from deploy.hw import bridge as B             # noqa: E402  (the robot's joint ranges, [left 7, right 7] / [left 20, right 20])

CONTROL_DT = .02
SIM_DT = .0025                                # physics step of the p01 scenes (checked against the task when it is given)
H_HIST = 3
NFRAMES_DEFAULT = 1075                        # student_p01L4Ad2cDt: 10.74 s at 100 frames / s, 537 policy steps (the guide; the task's
                                              # reference.npz gives the real number when it is present)
BASE_WORLD = (np.array([.8908, 0., 0.]), math.pi)   # base_link in the L4 scene: world position, yaw (the guide; checked against the task)
SIM_CAMS = ('right', 'left')                  # vega_extras.DEPTH_CAMS order: camera 0 = wristcam_right, 1 = wristcam_left (scene names)


def is_direct(ckpt):
    return bool(torch.load(ckpt, map_location='cpu', weights_only=True).get('direct'))


def _rz(th):
    c, s = math.cos(th), math.sin(th); return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


@dataclass
class DirectMeasurement:
    """The head camera's ONE-TIME pipette estimate (deploy/p01_start.py): the pipette's table place vs the task's nominal one, in the scene's
    world frame (the stand offset dm / thm of training: shift (dx, dy), rotation dyaw about the pipette's own start point), and the table
    height vs the robot (real - scene, m)."""
    dx: float = 0.
    dy: float = 0.
    dyaw: float = 0.
    table_dz: float = 0.
    source: dict = field(default_factory=dict)

    @staticmethod
    def from_p01_start(mj):
        assert mj.get('kind') == 'p01_pickup', 'not a deploy/p01_start.py measurement'
        dx, dy, dyaw = (float(x) for x in mj['stand']); return DirectMeasurement(dx, dy, dyaw, float(mj['table_dz']), source=mj)


class DirectCore:
    direct = True
    residual_go = False

    def __init__(self, ckpt, config, task=None, device='cpu', hold_idle=True, img_latency='direct', nframes=None):
        cfg = json.loads(Path(config).read_text()) if not isinstance(config, dict) else config
        self.cfg = cfg; self.device = dev = device; self.task = Path(task) if task else None; self.hold_idle = bool(hold_idle)
        # wrist image bookkeeping: 'direct' = a real camera frame used at once (it is already ~30 ms old: with the 20 ms hold that is the
        # trained 1-render latency); 'sim' = the training env's render queue (parity tests)
        assert img_latency in ('sim', 'direct'); self.img_latency = img_latency
        ck = torch.load(ckpt, map_location='cpu', weights_only=True)
        assert ck.get('direct'), f'{ckpt}: not a direct student (residual students: deploy/student_core.py)'
        sc = (cfg.get('extras') or {}).get('student') or {}
        assert sc.get('direct') and sc.get('obs') == 'no_ref', 'the config is not a direct no_ref student config'
        xc = X.merge(X.DEFAULT, cfg.get('extras') or {}); self.xcfg = xc
        for k in ('arm_freeze', 'event_gate'):
            if xc.get(k): raise NotImplementedError(f'extras.{k} needs the reference on the robot: not supported by the direct core')
        assert xc['real_cmd'] and xc.get('cmd_hz'), 'direct core: the real streamer path (extras.real_cmd, cmd_hz) expected'
        self.alpha = float(xc.get('direct_ema_alpha', xc.get('ema_alpha')) or 1.); self.speed_cap = float(xc['speed_cap']); self.margin = float(xc['margin_rad'])
        assert math.isclose(self.alpha, float(ck['ema_alpha'])) and math.isclose(self.speed_cap, float(ck['speed_cap'])), 'config and checkpoint disagree (EMA / speed cap)'
        # ---- network (rl/distill.py, unchanged)
        sys.path.insert(0, str(ROOT/'rl')); from distill import StudentCNN
        dc = dict(ck['depth']); W, H = dc['res']; self.img_hw = (H, W); self.depth_every = int(dc.get('every', 2))
        self.net_cams = tuple(int(c) for c in dc.get('net_cams', (0, 1))); self.lr_swapped = bool(dc.get('lr_swapped'))
        self.net = StudentCNN(ck['nin'], ck['nout'], ck['hidden'], (H, W), aux=ck.get('aux', 0), cams=self.net_cams)
        self.net.load_state_dict(ck['student']); self.net.to(dev).eval()
        # ---- layout: the 54 actuators, the 491 inputs
        self.action_names = names = list(ck['action_names']); self.nu = nu = len(names); assert ck['nout'] == nu+1
        lay = [(f'{x}[t-{i}]', nu) for i in range(H_HIST) for x in ('q_measured', 'qdot_measured', 'prev_action')]
        self.progress = sc.get('progress', True) is not False; self.pip_yaw = bool(sc.get('pip_yaw'))
        lay += ([('clip_progress', 1)] if self.progress else [])+[('pipette_xyz_est_base_m', 3)]+([('pipette_yaw_est_rad', 1)] if self.pip_yaw else [])
        # (12-02) student.cv_input (e.g. student_p01L4Ad2cDtCV): the LIVE wrist-CV pipette estimate (vega_extras holder.cv / cv_step): starts at
        # the head-camera estimate; from from_s every wrist-CV measurement moves it gain of the way (xy + yaw; z from the head camera); frozen
        # from freeze_s. Inputs: its xyz (base_link) + yaw like the head-camera inputs, and cv_seen (1 once a measurement was blended in)
        self.cv_input = bool(sc.get('cv_input'))
        if self.cv_input:
            cvc = ((xc.get('holder') or {}).get('cv')) or {}; assert cvc, 'student.cv_input needs extras.holder.cv'
            self.cv_cfg = {'from_s': float(cvc.get('from_s', 1.)), 'freeze_s': float(cvc.get('freeze_s', 2.7)), 'gain': float(cvc.get('gain', .3))}
            self.cv_k0, self.cv_k1 = int(round(self.cv_cfg['from_s']*100)), int(round(self.cv_cfg['freeze_s']*100))
            cf = ck.get('cv_fusion') or {}
            for k_ in ('from_s', 'freeze_s', 'gain'):
                if k_ in cf: assert math.isclose(float(cf[k_]), self.cv_cfg[k_]), f'config and checkpoint disagree on cv_fusion.{k_}'
            lay += [('pipette_xyz_cv_base_m', 3), ('pipette_yaw_cv_rad', 1), ('cv_seen', 1)]
        # (12-02) extras.finger_speed_cap (rad/s per finger joint, every physics substep; vega_extras.arm_command)
        self.fcap = float(xc.get('finger_speed_cap') or 0.)
        if ck.get('finger_speed_cap') is not None: assert math.isclose(self.fcap, float(ck['finger_speed_cap'])), 'config and checkpoint disagree on finger_speed_cap'
        got = [(l['name'].split(' ')[0], l['size']) for l in ck['actor_layout']]
        assert got == lay and sum(n for _, n in lay) == ck['nin'], f'checkpoint actor layout {got} != the direct no_ref layout {lay}'
        self.ckpt_layout = ck['actor_layout']
        side = {'R': 'left' if self.lr_swapped else 'right', 'L': 'right' if self.lr_swapped else 'left'}   # scene prefix -> physical side
        exp = [('R_arm' if self.lr_swapped else 'L_arm', 7), ('r_' if self.lr_swapped else 'l_', 20), ('L_arm' if self.lr_swapped else 'R_arm', 7), ('l_' if self.lr_swapped else 'r_', 20)]
        blocks, i = [], 0
        for pre, n in exp: blocks.append(all(x.startswith(pre) for x in names[i:i+n])); i += n
        assert all(blocks), f'unexpected actuator order (physical left arm / hand first expected, lr_swapped={self.lr_swapped}): {names[:3]} ...'
        finger = np.array([n.startswith(('r_', 'l_')) for n in names]); self.finger = finger
        self.arm_idx = np.flatnonzero(~finger); self.finger_idx = np.flatnonzero(finger)   # = the bridge's [left, right] arrays, in order
        act_sides = xc.get('active_sides')                                                    # scene names: ['right'] = the physical left
        if act_sides:
            pre = tuple(p for s in act_sides for p in (('R_arm', 'r_') if s == 'right' else ('L_arm', 'l_')))
            self.active = np.array([n.startswith(pre) for n in names])
        else: self.active = np.ones(nu, bool)
        self.idle = ~self.active
        # ---- constants from the checkpoint
        f32 = dict(dtype=torch.float32, device=dev); T = lambda x: torch.as_tensor(np.asarray(x, np.float32), device=dev)
        self.mu, self.sd = ck['cmd_mu'].to(**f32), ck['cmd_sd'].to(**f32); self.start_cmd = ck['start_cmd'].to(**f32)
        self.pxyz_nominal = np.asarray(ck['pipette_xyz_nominal'], np.float64)
        # ---- ranges, timing, base / pipette geometry: the task scene when given, else the robot's URDF ranges (bridge) and the guide
        arm_lo_p = np.r_[B.ARM_LO]; arm_hi_p = np.r_[B.ARM_HI]; hand_lo_p = np.r_[B.HAND_LO]; hand_hi_p = np.r_[B.HAND_HI]
        lo = np.zeros(nu); hi = np.zeros(nu); jlo = np.zeros(len(self.arm_idx)); jhi = np.zeros(len(self.arm_idx))
        lo[self.arm_idx], hi[self.arm_idx] = arm_lo_p, arm_hi_p; lo[self.finger_idx], hi[self.finger_idx] = hand_lo_p, hand_hi_p; jlo[:], jhi[:] = arm_lo_p, arm_hi_p
        self.mjm = None; self.qpos_ref_np = None; dt = SIM_DT; self.clip_prog = None; nf = nframes
        cb, yaw_b = BASE_WORLD; Rb = _rz(yaw_b); self.notes = []
        if self.task is not None:
            import mujoco
            from deploy import scene as S
            m = S.load_model(self.task); self.mjm = m; r = np.load(self.task/'reference.npz'); self.qpos_ref_np = r['qpos_ref']
            acts = [m.actuator(i).name for i in range(m.nu)]; assert acts == names, 'checkpoint action order != the task actuators'
            dt = float(m.opt.timestep); nf = len(r['timestamps']) if nframes is None else nframes
            if 'clip_progress' in r.files: self.clip_prog = np.asarray(r['clip_progress'], np.float32)
            slo, shi = m.actuator_ctrlrange[:, 0], m.actuator_ctrlrange[:, 1]; jr = m.jnt_range[m.actuator_trnid[self.arm_idx, 0]]
            bad = [names[i] for i in range(nu) if abs(slo[i]-lo[i]) > 1e-3 or abs(shi[i]-hi[i]) > 1e-3]
            if bad: self.notes.append(f'scene actuator ranges differ from the robot URDF (bridge) at {bad}: the scene is used, the bridge still clamps')
            lo, hi, jlo, jhi = slo.astype(float), shi.astype(float), jr[:, 0].astype(float), jr[:, 1].astype(float)
            d = mujoco.MjData(m); d.qpos[:] = r['qpos_ref'][0]; mujoco.mj_kinematics(m, d); b = m.body('base_link').id
            cb = d.xpos[b].copy(); Rb = d.xmat[b].reshape(3, 3).copy()
            a_ = int(m.jnt_qposadr[m.joint('right_object_joint').id]); p0 = r['qpos_ref'][0, a_:a_+3].astype(float)
            nom = Rb.T@(p0-cb)
            assert np.abs(nom-self.pxyz_nominal).max() < 1e-4, f'task nominal pipette {nom} != the checkpoint {self.pxyz_nominal}'
            c0 = np.abs(np.asarray(r['ctrl_sim'][0], float)-self.start_cmd.cpu().numpy()).max()
            if c0 > 1e-4: self.notes.append(f'task ctrl_sim[0] differs from the checkpoint start_cmd by {c0:.2e} rad (the checkpoint value is used)')
        if nf is None: nf = NFRAMES_DEFAULT; self.notes.append(f'no task: episode length {nf} frames ({(nf-1)/100:.2f} s) and progress = frame / {nf-1} (the guide)')
        self.nframes = int(nf); self.dt = dt; self.substeps = int(round(CONTROL_DT/dt)); self.per_frame = int(round(.01/dt)); self.frame_step = int(round(CONTROL_DT/.01))
        self.hold = max(1, int(round(1./(float(xc['cmd_hz'])*dt)))); self.nticks = max(1, self.substeps//self.hold)
        self.lo, self.hi = T(lo), T(hi); self.alo, self.ahi = T(jlo+self.margin), T(jhi-self.margin)
        self.cb, self.Rb = cb.astype(np.float64), Rb.astype(np.float64)
        self.p0 = self.Rb@self.pxyz_nominal+self.cb                                       # nominal pipette body origin, world
        assert (cfg['extras'].get('holder') or {}).get('stand_centre') == 'object', 'pipette estimate: holder.stand_centre "object" expected'
        self.cen = np.r_[self.p0[:2], 0.]                                                 # rotation centre of the stand offset (vega_extras.holder_init)
        self.fmask = torch.as_tensor(finger, device=dev); self.ia = torch.as_tensor(self.arm_idx, device=dev)
        # (12-02) extras.planner: training's arm_command adds env.x_hdelta to EVERY world's command; for direct worlds vega_res_env.step takes the
        # arm part out again (cd arm = dema - hdelta), the FINGER part it does not -> the executed finger command = the student's + the planner's
        # finger delta (aperture: the extra thumb-index opening w(t) dq before the handoff). Reproduced here (deploy/test_direct_parity.py).
        self.fdelta_w = None; pc = xc.get('planner') or {}
        if pc.get('open_s') is not None: raise NotImplementedError('extras.planner.open_s: its finger delta is not reproduced by the direct core')
        ap = pc.get('aperture')
        if ap:
            assert self.mjm is not None, 'extras.planner.aperture: the direct core needs the task scene (--task) for the finger delta'
            import mujoco
            m = self.mjm; dk = mujoco.MjData(m); kq = int(round(float(ap.get('grad_s', 2.6))/.01)); qr = self.qpos_ref_np[kq].astype(np.float64)
            th, ix = m.site('right_thumb_tip').id, m.site('right_index_tip').id
            J = ['r_thumb_cmc_flex', 'r_thumb_cmc_abd', 'r_thumb_mcp', 'r_thumb_ip', 'r_index_finger_mcp_flex', 'r_index_finger_mcp_abd', 'r_index_finger_pip', 'r_index_finger_dip']
            def gap(qq): dk.qpos[:] = qq; mujoco.mj_kinematics(m, dk); return float(np.linalg.norm(dk.site_xpos[th]-dk.site_xpos[ix]))
            g0 = gap(qr); gr = []
            for j in J:
                qq = qr.copy(); qq[m.jnt_qposadr[m.joint(j).id]] += 1e-3; gr.append((gap(qq)-g0)/1e-3)
            gr = np.array(gr); dq = gr*float(ap['gap_mm'])*1e-3/float(gr@gr)
            tt = np.arange(self.nframes)*.01; r0, r1 = ap.get('ramp_s', [1.8, 2.2]); c0, c1 = ap.get('close_s', [2.8, 3.2])
            w = np.minimum(np.clip((tt-r0)/max(1e-6, r1-r0), 0, 1), np.clip((c1-tt)/max(1e-6, c1-c0), 0, 1))
            w = w*(np.arange(self.nframes) < int(round(float(pc['handoff_s'])/.01)))            # planner_step: only before the handoff
            fd = np.zeros((self.nframes, nu), np.float32); fd[:, [names.index(j) for j in J]] = w[:, None]*dq[None].astype(np.float32)
            self.fdelta_w = torch.as_tensor(fd, device=dev); self.aperture_info = {'gap_mm': float(ap['gap_mm']), 'ref_gap_mm': g0*1e3, 'dq': dict(zip(J, np.round(dq, 4).tolist()))}
        self.started = False; self.frame = 0; self.ep_len = 0; self.go_logit = None; self.gate_hold = False; self.last = {}; self.prev_fing = None
        self.img = None; self.img_pend = None; self.n_img_calls = 0; self.pipette_est = None

    # ------------------------------------------------------------------------------------------------------------------------ episode
    def start_pose(self, meas=None):
        """the 54 joint targets the robot must rest at before step 0: reference frame 0 (training starts every episode there; the pipette
        placement does not move it)"""
        return self.start_cmd.cpu().numpy().astype(np.float64)

    def pipette_inputs(self, meas: DirectMeasurement):
        """the observation's pipette estimate (vega_extras.measure, no_ref): the nominal place moved by the stand offset (shift (dx, dy), rotation
        dyaw about the pipette's start point), z + the table height, in base_link; and the yaw offset"""
        one = torch.ones(1); Tm = X._H(one, torch.tensor([[meas.dx, meas.dy]], dtype=torch.float32), torch.tensor([meas.dyaw], dtype=torch.float32),
                                       torch.as_tensor(self.cen, dtype=torch.float32))[0].double().numpy()
        pm = Tm[:3, :3]@self.p0+Tm[:3, 3]; pm[2] += meas.table_dz
        return np.r_[self.Rb.T@(pm-self.cb), meas.dyaw].astype(np.float32)

    def reset(self, q, qd, meas: DirectMeasurement, start_cmd=None):
        """Episode start. q / qd: measured joints (54, actuator order); start_cmd: the actuator command at the reset (default: the checkpoint's
        start command; the robot must be resting there). Returns the first observation and image."""
        dev = self.device; z = lambda *s: torch.zeros(*s, dtype=torch.float32, device=dev)
        self.ctrl0 = (self.start_cmd if start_cmd is None else torch.as_tensor(np.asarray(start_cmd, np.float32), device=dev)).clone()
        self.ctrl_last = self.ctrl0.clone(); self.dema = self.ctrl0.clone(); self.dprev = self.ctrl0.clone()
        self.prev_arm = self.ctrl0[self.ia].clone()                                       # vega_extras.reset: x_prev_arm = ctrl
        self.prev_tick_arm = self.ctrl0[self.ia].clone()
        self.prev_a = (self.ctrl0-self.mu)/self.sd                                       # vega_res_env.reset_envs (direct): the start command
        self.h_q, self.h_v, self.h_a = z(H_HIST, self.nu), z(H_HIST, self.nu), z(H_HIST, self.nu); self.qm_prev = z(self.nu)
        pe = self.pipette_inputs(meas); self.pipette_est = pe; self.pxyz = torch.as_tensor(pe[:3], device=dev); self.pyaw = torch.as_tensor(pe[3:], device=dev)
        self.meas = meas; self.prev_fing = None
        if self.cv_input:   # the live CV estimate starts at the head camera's (vega_extras.holder_reset: dm = dm0)
            self.cv_dm = np.array([meas.dx, meas.dy], np.float64); self.cv_th = float(meas.dyaw); self.cv_nupd = 0; self.cv_hist = []
        self.frame = 0; self.ep_len = 0; self.go_logit = None; self.last = {}
        self.img = None; self.img_pend = None; self.n_img_calls = 0; self.started = True
        return self._observe(q, qd, None)

    def reset_obs(self, q, qd):
        """(12-02) the first observation again after changing the clock / CV state right after reset() (mid-episode resume)"""
        self.ep_len = 0; self.img = None; self.img_pend = None; self.n_img_calls = 0; return self._observe(q, qd, None)

    # ------------------------------------------------------------------------------------------------------------------------ step
    @torch.no_grad()
    def act(self, obs, img):
        """raw network output (55): y[:54] the normalised absolute command, y[54] an unused gate logit (NOT clamped: training executes it as is)"""
        x = torch.as_tensor(obs, dtype=torch.float32, device=self.device)[None]
        return self.net(x, torch.as_tensor(img, device=self.device)[None])[0]

    def command(self, y):
        """vega_res_env.step for a direct-student world, without the physics: y -> absolute command -> EMA -> the 8 substep targets (sim
        actuator semantics) and the two 100 Hz ticks for the robot. Advances the episode clock by one step."""
        nu = self.nu; y = torch.nan_to_num(torch.as_tensor(y, dtype=torch.float32, device=self.device).reshape(-1), 0.)
        self.go_logit = float(y[nu]) if y.numel() > nu else None
        dc = self.mu+self.sd*y[:nu]                                                       # env.x_dcmd (eval_pickup / distill)
        fresh = self.ep_len == 0
        self.dprev = self.ctrl_last.clone() if fresh else self.dema.clone()               # x_dprev: from the reset command, then the last EMA
        self.dema = dc.clone() if fresh else self.alpha*dc+(1-self.alpha)*self.dema
        self.prev_a = (dc-self.mu)/self.sd
        dr = (self.dema-self.dprev)[self.ia]                                              # arm upsampling: x_rlast - x_rprev
        lim = self.speed_cap*self.hold*self.dt; ctrl_sub = []; tick_arm = []; ctrl = None; arm_tick = None
        flim = self.fcap*self.dt
        fdel = self.fdelta_w[min(self.frame, self.nframes-1)] if self.fdelta_w is not None else None   # holder_step / planner_step at the step's frame
        for s in range(self.substeps):
            cd = self.dprev+(self.dema-self.dprev)*((s+1)/self.substeps)                  # fingers (and the arm before arm_command)
            if fdel is not None: cd = cd+fdel                                             # the planner's finger delta (zero on the arm columns)
            if self.fcap:   # finger rate limit (vega_extras.arm_command): the episode's first substep starts from the command itself
                pf = cd[self.fmask] if (fresh and s == 0) or self.prev_fing is None else self.prev_fing
                cf = pf+(cd[self.fmask]-pf).clamp(-flim, flim); self.prev_fing = cf; cd = cd.clone(); cd[self.fmask] = cf
            if s % self.hold == 0:                                                        # vega_extras.arm_command at a 100 Hz tick
                i = s//self.hold; q = self.dema[self.ia]-dr*(1.-(i+1)/self.nticks)
                q = q.clamp(self.alo, self.ahi); q = self.prev_arm+(q-self.prev_arm).clamp(-lim, lim); self.prev_arm = q
                arm_tick = q.clamp(self.alo, self.ahi)                                    # direct worlds: no velocity feed-forward; clamp_after_ff
                tick_arm.append(arm_tick)
            cmd = cd.clone(); cmd[self.ia] = arm_tick
            ctrl = torch.clamp(cmd, self.lo, self.hi); ctrl_sub.append(ctrl)
        self.ctrl_last = ctrl
        self.last = {'y': y.cpu().numpy(), 'cmd': dc.cpu().numpy(), 'ema': self.dema.cpu().numpy()}
        ticks = []
        for k in range(self.nticks):
            c = ctrl_sub[(k+1)*self.hold-1].clone()                                       # fingers: halfway, then the end of the ramp
            c[self.ia] = tick_arm[k]                                                      # arm: the tick computed at substep k * hold
            if self.hold_idle: c[torch.as_tensor(self.idle, device=self.device)] = self.ctrl0[torch.as_tensor(self.idle, device=self.device)]
            cn = c.cpu().numpy().astype(np.float64); qa = cn[self.arm_idx]
            qd = (qa-self.prev_tick_arm.cpu().numpy())/(self.hold*self.dt)                # the slope of the streamed target (set_joint_pos_vel)
            self.prev_tick_arm = torch.as_tensor(qa, dtype=torch.float32, device=self.device)
            ticks.append({'t': k*self.hold*self.dt, 'frame': self.frame, 'ctrl_sim': cn, 'arm_q': qa, 'arm_qd': qd,
                          'arm_tau_ff': np.zeros(len(self.arm_idx)), 'finger_q': cn[self.finger_idx]})
        self.frame += self.frame_step; self.ep_len += 1
        return ticks, np.stack([x.cpu().numpy() for x in ctrl_sub])

    # ------------------------------------------------------------------------------------------------------------------------ observation
    def observe(self, q, qd, depth_new):
        return self._observe(q, qd, depth_new)

    def _observe(self, q, qd, depth_new):
        """vega_res_env._observe_deployable (no_ref, direct) for the measured state; q, qd: (54) (finger qd unused: first difference).
        depth_new: (2, H, W) int16 mm in the network's camera order (camera_input()) or None."""
        dev = self.device; fresh = self.ep_len == 0
        qm = torch.as_tensor(np.asarray(q, np.float32), device=dev); vm = torch.as_tensor(np.asarray(qd, np.float32), device=dev).clone()
        fd = (qm-self.qm_prev)/CONTROL_DT
        if fresh: fd = torch.zeros_like(fd)
        vm[self.fmask] = fd[self.fmask]; self.qm_prev = qm.clone()
        self.h_q = torch.roll(self.h_q, 1, 0); self.h_v = torch.roll(self.h_v, 1, 0); self.h_a = torch.roll(self.h_a, 1, 0)
        self.h_q[0] = qm; self.h_v[0] = vm; self.h_a[0] = self.prev_a
        if fresh: self.h_q[:] = qm; self.h_v[:] = vm; self.h_a[:] = self.prev_a
        parts = [x[i] for i in range(H_HIST) for x in (self.h_q, self.h_v, self.h_a)]
        k = min(self.frame, self.nframes-1); last = self.nframes-1
        if self.progress:
            pr = self.clip_prog[k] if self.clip_prog is not None else torch.tensor(k, dtype=torch.float32)/last
            parts.append(torch.as_tensor(pr, dtype=torch.float32, device=dev).reshape(1))
        parts.append(self.pxyz)
        if self.pip_yaw: parts.append(self.pyaw)
        if self.cv_input:
            ce = self.cv_inputs(); parts += [torch.as_tensor(ce[:3], device=dev), torch.as_tensor(ce[3:4], device=dev),
                                             torch.tensor([float(self.cv_nupd > 0)], dtype=torch.float32, device=dev)]
        obs = torch.nan_to_num(torch.cat(parts), 0., 0., 0.).clamp(-1e3, 1e3)
        return obs, self._image(depth_new)

    def _image(self, depth_new):
        """= deploy/student_core.StudentCore._image (training: a new render every `every` observe calls, shown one interval later; zeros at first)"""
        H, W = self.img_hw
        if self.img is None: self.img = torch.zeros(2, H, W, dtype=torch.int16, device=self.device); self.img_pend = self.img.clone()
        self.n_img_calls += 1
        new = None
        if depth_new is not None:
            new = torch.as_tensor(np.asarray(depth_new), device=self.device).to(torch.int16)
            assert tuple(new.shape) == (2, H, W), f'depth must be (2, {H}, {W}) int16 mm, got {tuple(new.shape)}'
        if self.img_latency == 'direct':
            if self.n_img_calls % self.depth_every == 0 and self.n_img_calls > self.depth_every and new is not None: self.img = new
            return self.img.clone()
        if self.n_img_calls % self.depth_every == 0:
            self.img = self.img_pend
            if new is not None: self.img_pend = new
        return self.img.clone()

    def camera_input(self, phys):
        """the robot's wrist images (2, H, W) [physical right, physical left] (deploy/wristcam.py) -> the network's camera order: scene camera c
        (0 = wristcam_right, 1 = wristcam_left) is the physical camera of that scene side (swapped in lr_swapped scenes); cameras the network
        does not take are zeros"""
        if phys is None: return None
        out = np.zeros_like(np.asarray(phys))
        for c in self.net_cams:
            ps = SIM_CAMS[c] if not self.lr_swapped else {'right': 'left', 'left': 'right'}[SIM_CAMS[c]]
            out[c] = phys[0 if ps == 'right' else 1]
        return out

    # ------------------------------------------------------------------------------------------------------------------------ live CV
    def cv_estimate(self):
        """the live CV estimate as a DirectMeasurement (the stand offset dm / thm, the head camera's table height)"""
        return DirectMeasurement(float(self.cv_dm[0]), float(self.cv_dm[1]), float(self.cv_th), self.meas.table_dz)

    def cv_inputs(self):
        """the observation's live-CV inputs (vega_extras.measure, cv_input: same conversion as the head-camera estimate): xyz base_link, yaw"""
        return self.pipette_inputs(self.cv_estimate())

    def cv_window(self):
        """the CV may update at this step (vega_extras.cv_step: frame k in [from_s, freeze_s), checked at the start of the step)"""
        return self.cv_input and self.cv_k0 <= self.frame < self.cv_k1

    def cv_update(self, dxy, dyaw, frame=None):
        """one wrist-CV measurement of the stand offset (dx, dy) m / dyaw rad (the same parametrisation as the head camera), applied at the start
        of a step before command() (training: holder_step -> cv_step before the physics): blended with the gain inside the window, ignored
        outside. frame: the step's start frame when called after command() (parity tests). Returns True when it was blended in."""
        k = self.frame if frame is None else frame
        if not (self.cv_input and self.cv_k0 <= k < self.cv_k1): return False
        g = self.cv_cfg['gain']; self.cv_dm = self.cv_dm+g*(np.asarray(dxy, np.float64)-self.cv_dm); self.cv_th = self.cv_th+g*(float(dyaw)-self.cv_th)
        self.cv_nupd += 1; self.cv_hist.append((k, float(dxy[0]), float(dxy[1]), float(dyaw), *self.cv_dm.tolist(), self.cv_th)); return True

    def cv_set(self, dxy, dyaw, nupd):
        """parity tests: take the training env's live estimate as is"""
        self.cv_dm = np.asarray(dxy, np.float64).copy(); self.cv_th = float(dyaw); self.cv_nupd = int(nupd)

    # ------------------------------------------------------------------------------------------------------------------------ helpers
    @property
    def done(self): return self.frame >= self.nframes-1

    @property
    def steps_total(self): return (self.nframes-1)//self.frame_step

    def phase_name(self):
        """the reference's phases (the guide's timeline for the L4 task), by the episode clock"""
        t = self.frame/100.
        for t1, nm in ((2.0, 'reach'), (2.4, 'open'), (3.1, 'contact'), (3.4, 'grasp'), (1e9, 'carry/regrasp')):
            if t < t1: return nm

    def wrist_poses(self, q):
        """world poses (4x4) of both wrist bodies (scene names) for the measured joints: needs the task scene"""
        import mujoco
        assert self.mjm is not None, 'wrist poses need the task scene'
        m = self.mjm; d = mujoco.MjData(m); d.qpos[:] = self.qpos_ref_np[0]
        d.qpos[m.jnt_qposadr[m.actuator_trnid[:, 0]]] = np.asarray(q, float); mujoco.mj_kinematics(m, d)
        return {s: np.r_[np.c_[d.xmat[m.body(f'{s}_wrist').id].reshape(3, 3), d.xpos[m.body(f'{s}_wrist').id]], [[0, 0, 0, 1]]] for s in ('right', 'left')}

    def describe(self):
        return (f'direct student: {self.nu} actuators, active {int(self.active.sum())} (hold the other {int(self.idle.sum())}: {self.hold_idle}), '
                f'{self.steps_total} steps ({(self.nframes-1)/100:.2f} s), EMA {self.alpha}, arm cap {self.speed_cap} rad/s, network cameras {self.net_cams} '
                f'(lr_swapped {self.lr_swapped}), task {self.task or "none"}'
                + (f', finger cap {self.fcap} rad/s' if self.fcap else '')
                + (f', planner finger delta (aperture +{self.aperture_info["gap_mm"]:.0f} mm) as trained' if self.fdelta_w is not None else '')
                + (f', live CV input (from {self.cv_cfg["from_s"]} s, frozen {self.cv_cfg["freeze_s"]} s, gain {self.cv_cfg["gain"]})' if self.cv_input else ''))
