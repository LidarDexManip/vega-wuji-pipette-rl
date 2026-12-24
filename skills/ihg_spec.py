"""(12-11) The user's residual-RL spec for a time-indexed in-hand reference (skills/inhand_goal.py ihg.spec, ref_mode 'track').
User: "Reference observation: (hand joint angle position and velocity, wrist relative motion (position+orientation), object relative motion
(position+orientation)). Proprioceptive observation: (Current hand joint positions and velocities, wrist linear and angular velocity, and the
previous action. Privileged global wrist position and velocity.) Object observation: (Current object position+orientation in wrist coordination.)
Output: Hand target joint angle and wrist target position and orientation. Add domain randomization and VOC, rewards including tracking and
action rate cost etc" + "reward including hand joint tracking, object relative tracking, final goal pose reaching, and action rate cost and
pipette drop cost, also the contact volume stability".

  action   the active arm's first 6 action slots = the WRIST TARGET residual [dx dy dz (world, m), rx ry rz (world rotation vector, rad)],
           incremental (delta_m / delta_rad per step per unit, clipped to +-scale_m / +-scale_rad), on top of the reference wrist pose; mapped to
           the 7 arm joints every control step by damped least squares on the wrist Jacobian at the current state (hinge joints: xaxis /
           xanchor), arm command = reference command + J^+ [dp; rot_w dr]; the arm's own joint residual is held at 0 (7th slot unused). The
           fingers keep the env's incremental joint residual on the reference command (hand target joint angles).
  actor    reference, per preview offset o (control steps ahead): q_ref (20), qdot_ref (20, finite difference of the reference at 50 Hz),
           wrist motion Wd[k] relative to its start (pos + 6D), the wrist target in the current wrist frame (pos + 6D), the pipette relation
           L_ref[k] (pipette in the wrist frame, pos + 6D) and its error vs now (pos + rotation vector); the progress k / T.
           proprio: finger q (20), qdot (20), wrist linear + angular velocity in the wrist frame (J qdot_arm), the previous action (26 used
           slots), the command offsets (wrist residual 6 + finger residual 20).
           object: the pipette pose in the wrist frame (pos + 6D).  Gaussian observation noise (obs_noise) on q / qdot / wrist velocity / object.
           (12-23, user "sure" to: "加一个配置开关，让老师的那两个观测通道（相对位姿误差和手腕目标）也带 2 mm / 2° 的噪声") Until then the two
           reference-relative blocks of each preview offset (wrist target in the current wrist frame, relation error vs now) were built from
           the TRUE state and reached the actor noise-free. obs_noise.ref_obj true: the relation error is taken from the SAME noisy pipette
           estimate as the object block (obj_mm / obj_deg, one sample per step, shared by the offsets). obs_noise.wrist_mm / wrist_deg > 0:
           the wrist target is seen from a wrist-pose estimate W E, E = Gaussian noise of that size per axis in the wrist frame (one sample
           per step, shared by the offsets). Defaults (false, 0, 0) = the earlier behaviour, same random draws. The critic keeps the
           noise-free blocks; the roll-error block keeps its own independent obj_deg noise; the gate still reads the true pipette pose.
  critic  the actor's inputs noise-free + PRIVILEGED: global wrist position, 6D orientation, linear + angular velocity (world); pipette world
           position, 6D, linear + angular velocity; per-link hand-pipette contacts; the env's DR vector; the VOC scale. Asymmetric actor-critic
           via the env's obs_mode 'deployable' groups (top-level config "deployable": true).
  funnel   fin_funnel {ramp_s, min} (12-13): the finger residual limit shrinks to min x scale before the motion end (see step_actions)
  absolute fin_abs true (12-14, user: "remove the 0.05 per step limit, it can be any value, just penalize the residual in the reward"): the finger
           residual is no longer accumulated in steps of timefree.delta; each step it IS action x timefree.scale (any value inside +- scale
           from one step to the next; the wrist offset stays incremental). Pair it with the reward's res term.
           wrist_action.abs true (12-15, user: "for the wrist ... also remove the accumulated timestep changes limit like what fingers did"):
           the wrist offset is action x scale_m / scale_rad each step (delta_m / delta_rad unused). No extra reward term.
           wrist_action.vmax_m / vmax_rad (12-14, user: "the wrist motion is a little too big, limit the wrist velocity. The wrist motion is
           allowed, but shouldn't be this much amplitude"): with abs, the offset in effect moves toward action x scale at no more than
           vmax_m m/s / vmax_rad rad/s (0 = no limit). This limits the POLICY's part of the wrist motion; the reference's own wrist path is
           limited offline (skills/wrist_limit_ref.py), so the commanded wrist speed is at most the sum of the two limits.
  VOC      voc 'pd': a PD wrench (per unit mass / inertia: voc_kp, voc_kd) + gravity compensation on the pipette toward the reference pipette
           world pose W0 . Wd[k] . L_ref[k], x env.voc_scale (train_tracker's schedule: tracker.voc_zero_by_steps; voc_free_frac worlds never).
  reward   (x reward_scale; logged as b2_<name>)
             q       hand joint tracking       w_q exp(-mean((q - q_ref)^2) / s_q^2)
             obj     object relative tracking  w_obj exp(-((ep / s_obj_mm)^2 + (er / s_obj_deg)^2) / 2), pipette in the wrist frame vs L_ref[k]
             wrist   wrist relative tracking   w_wrist exp(-((ep / s_w_mm)^2 + (er / s_w_deg)^2) / 2), wrist vs W0 . Wd[k]
             fgoal   final goal pose reaching  w_fgoal exp(-((ep_f / s_goal_mm)^2 + (er_f / s_goal_deg)^2 + mean((q - q_goal)^2) / s_goal_q^2) / 2) in the
                                               final phase (k >= the reference's motion end) + w_reach once when the goal is reached (achieve)
             rate    action rate cost          - w_rate || a_t - a_t-1 ||^2 over the 26 used slots
             stab    contact volume stability  w_stab (existing ihg term: min(1, (V / V_goal)^(1/3)), stab_ref, gated by stab_on_succ, ramped)
             style   (AMP runs) w_style x the conditional AMP reward (ConsMimic takes it as its style stream)
             drop    the env's failure termination: extras.w.term_fail (drop = the pipette farther than term_relax.drop_dist_m from the wrist or
                     not lifted by min_rise_m)
             (12-12, user: "change the reach term as you suggested, and make sure it play a role in the reward term; reduce the wrist tracking
              weight ...; add the axial axis tracking in object tracking term (pipette position in hand); add weight to acc term")
             q       q_wide_deg set: two layers, .5 exp(-ms / s_q^2) + .5 exp(-ms / q_wide^2) (a gradient when the fingers are 20-40 deg off)
             obj_ax  w_obj_ax > 0: axial tracking inside the object term. s = the hand's place along the pipette's long (z) axis = -(z_pip . Lp),
                     e = |s - s_ref[k]|;  w_obj_ax (.5 max(0, 1 - e / ax_lin_mm) + .5 exp(-.5 (e / ax_s_mm)^2)): the linear layer never vanishes
                     inside ax_lin_mm (the old obj kernel is 0 beyond ~25 mm), the narrow layer gives the precision
             obj_side (12-20, user: "sure do 1 and 2 changes as you suggested" - 1 = a sideways tracking reward built like the slide term) w_obj_side > 0:
                     e = the part of (Lp - Lp_ref[k]) perpendicular to the reference's long axis z_ref[k] (wrist frame): how far the pipette is
                     beside its reference, whatever its slide, twist or tilt;  w_obj_side (.5 max(0, 1 - e / side_lin_mm) + .5 exp(-.5 (e /
                     side_s_mm)^2)). Paid with the gate's rate as obj_ax. Logged b2_obj_side, spec_sside, spec_side_mm.
             obj_tip (12-22, user: "do whatever you can ... to make [grasp-to-pinch] success rate to 85%"; found: in takes 10-15 the reference's four
                     fingertips come round the pipette from its far side to its flank while the policy's stay hooked on the far side and drag the
                     pipette round with them - joint angles and pipette pose are tracked separately, so nothing says WHERE ON THE PIPETTE a finger is)
                     w_obj_tip > 0: per finger, e = the mean distance (mm) of its distal and middle pad centres, IN THE PIPETTE FRAME, to their place
                     in the reference frame of now (reference finger angles + reference pipette relation; pad centres by the world model's hand
                     kinematics, wmd.core.hand_pts);  w_obj_tip mean_f (.5 max(0, 1 - e / tipo_lin_mm) + .5 exp(-.5 (e / tipo_s_mm)^2)). Paid with
                     the gate's rate as obj_ax. Logged b2_obj_tip, spec_stip, spec_tipo_mm.
             fgoal   fgoal_mode 'sum' replaces the product (dead unless the pose AND the fingers are already right) by two additive terms,
                     each two layers (narrow s_goal_* + wide s_goal_wide_*):
                       fg_pose  w_fg_pose g(k) k2((ep_f, er_f))        pipette relation vs the FINAL goal
                       fg_q     w_fg_q    g(k) k2(rms(q - q_goal))     finger shape vs the final goal (the user's CSV grip)
                       fg_in    w_fg_in   g(k) sigmoid((in_mm - ep_f) / in_tau_mm) sigmoid((in_deg - er_f) / in_tau_deg)   (12-22, the 85 % goal) the SUCCESS ZONE:
                                ~1 well inside the success tolerance (6 mm / 10 deg; in_mm / in_deg = 5 / 8 leave a margin), ~0 outside, steep in between.
                                Found 12-22: most failed worlds of every category stop 1-4 mm / 2-8 deg outside the tolerance and stay there; there
                                the two-layer kernels are nearly flat (3 mm layer dead, 40 mm layer flat) and the reach bonus is one step's worth.
                                in_wrist_mm > 0 (12-22): the zone also asks for the WRIST part of the success test (15 mm / 15 deg): the term is
                                multiplied by sigmoid((in_wrist_mm - ep_w) / in_tau_wrist_mm) sigmoid((in_wrist_deg - er_w) / in_tau_wrist_deg).
                                Found 12-22: clips 7 (slide up) and 53 / 58 / 57 / 67 / 70 (rotation) end with the pipette right (1-2 mm) and the
                                wrist 15-20 mm off: in the final hold the policy slowly adds wrist rotation, arm joint 7 reaches the real robot's
                                joint-limit margin (vega_extras.arm_command), the other joints still move their share and the wrist drifts.
             gate_x  - w_gate_x min(D - 1, gate_x_cap)+   (12-22, the 85 % goal) a CLOSED gate. D = the gate's errors as a deficit (main progress gap,
                     for gate.extra members also twist and sideways error; each (error - lower tol) / (upper - lower); the largest), so the gate's
                     rate is 1 - clamp(D, 0, 1) and D - 1 says how far past the closing limit the pipette is (1 = one more tolerance band: 8 mm
                     / 20 deg). Found 12-22: with the gate closed every tracking term is x 0, so all closed states pay the same; the
                     policy without noise then holds perfectly still until the stall time-out (take 15 at nominal torsion: sideways error 17 mm,
                     limit 16 mm, frozen for 2.5 s). The term only subtracts, only while closed, and gets smaller as the pipette comes back.
                     Logged b2_gate_x, spec_sgx (mean penalty), spec_gx_closed (share of steps past the limit).
                     g(k) = smoothstep from fg_ramp_s before the motion end (0) to the motion end (1), 1 in the final hold: the term starts
                     during the regrasp (PPO gamma 0.99 discounts the final hold to 16-28 % at the regrasp), not only after it
             (12-12, user: "final pipette in hand pose is reached, but final finger pose still has error" -> the finger part of the final goal)
             fg_tip  w_fg_tip > 0: WHERE each finger sits ON THE PIPETTE vs the final goal grip. Per finger f: e_f = the mean distance (mm) of
                     its distal and middle link origins, in the pipette frame, to their place in the goal state (fingers = the goal's angles,
                     pipette = the goal relation);  w_fg_tip g(k) mean_f (.5 max(0, 1 - e_f / tip_lin_mm) + .5 exp(-.5 (e_f / tip_s_mm)^2)).
                     Full only when the pipette pose AND the fingers are right (the pose terms accept any grip, the angle terms any pipette pose).
             fg_q    fg_per_finger: the kernel per finger (rms of its 4 joints) and the mean of the 5, instead of one rms over the 20 joints
                     (one finger getting home is paid its own fifth, whatever the others do)
             acc     (12-11) pipette smoothness / sudden-drop cost: - w_acc min(acc_cap, |a|^2 / acc_a0^2 + |alpha|^2 / acc_al0^2), a / alpha = the
                     pipette's WORLD linear / angular acceleration over the control step (finite difference of its velocity; a free fall = 9.81
                     m/s^2); skipped on the first step after a reset. The reference itself stays below ~0.5 m/s^2 / ~12 rad/s^2.
                     (12-14) acc_dead_a (m/s^2) / acc_dead_al (rad/s^2): a dead zone, |a| -> max(0, |a| - acc_dead_a) (same for alpha), so only
                     spikes are paid, not the jitter of the exploration noise; acc_cap <= 0 = no cap (user: 6 m/s^2, 100 rad/s^2, no cap).
             res     (12-14) finger residual cost: - w_res min(res_cap, mean_j((r_j / s_res_deg)^2)), r = the finger command's offset from the
                     reference command (rad -> deg), the 20 finger joints; logged b2_res, spec_sres, spec_res_deg (rms, deg)
             obj_roll (12-15, user: "和 obj_ax 同样的两层结构，比较的是绕移液器长轴的累计转角（不取模）与参考的累计转角 ... 观测里 ... 加一个不取模的量 ...
                     最终姿态和成功判据按累计转角算，少一圈不再算到位") the pipette's CUMULATIVE roll about its own long (z) axis in the wrist frame, not
                     wrapped: the sum of the per-step twists since the episode start (+ the start's twist from the reference's first frame), vs the
                     same sum along the reference up to frame k.  e = |roll - roll_ref[k]| (deg);
                     w_obj_roll (.5 max(0, 1 - e / roll_lin_deg) + .5 exp(-.5 (e / roll_s_deg)^2)); logged b2_obj_roll, spec_sroll, spec_roll_deg.
                     spec.roll = {"obs": true, "final": true}: obs adds (roll_ref[k + o] - roll) / pi for each preview offset (actor: + obj_deg noise);
                     final makes the final-goal angle error max(shortest angle, |roll - roll_ref[end]|) - used by fg_pose, 'reached' and the
                     success test, so a pose that is a whole turn short no longer counts.
             cvol    (12-16, user: "adding a contact volumn reference tracking term, which basically check how much of the overlap between the actual and
                     reference contact volumn to the reference contact polyhedron ratio. make sure this term could take up 20% to 对回报差异 [share of the
                     return differences]. Also, if the ratio is over than, say, 80%, then it's generally as good as 100%, but should start to have big
                     panelty when ratio is below 80%. This 80% is a variable up to your decision")
                     r = |A n R_k| / |R_k|, both in HAND (wrist) coordinates: A = the convex hull of the pressing links' contact points (the stab
                     term's points), R_k = the reference's contact hull at frame k (cvol_ref, skills/contact_overlap_ref.py);
                     - w_cvol max(0, 1 - r / cvol_thr): 0 from the threshold up, linear below it, full cost without overlap. Frames whose reference
                     hull is below cvol_vmin cm^3 cost nothing. Logged b2_cvol, spec_ovl (mean r), spec_ovl_ok (share of worlds at r >= thr).
                     cvol_sched (12-16, user: "maybe a curriculum start from 30%  then to 50% then to 80%?") = [[from env step, cvol_thr, w_cvol], ...]
                     replaces the two fixed values; the trainer passes its step count every iteration (set_steps). Outside training: the last row.
  family   (12-14, user: "I want to use one policy to learn all" the dual RGB-D dataset's motions) the reference may be a FAMILY (skills/
           video_family.py: cmd (G, T, n), one reference per goal; ihg.ref_len_per_goal: each world's episode = its own reference's length):
           base command, observation previews, tracking targets and the final-goal ramp use each world's own reference. A single
           reference behaves as before.
"""
import math
import torch

SPEC_DEF = dict(obs=True, offsets=[1, 2, 5, 12], wrist_action=dict(scale_m=.03, scale_rad=.15, delta_m=.002, delta_rad=.01, rot_w=.3, damp=1e-4, abs=False, vmax_m=0., vmax_rad=0.),
                obs_noise=dict(q=.01, qd=.2, wv=.02, ww=.1, obj_mm=2., obj_deg=2., ref_obj=False, wrist_mm=0., wrist_deg=0.), voc='pd', voc_kp=400., voc_kd=40., fin_funnel=None, fin_pre=None, fin_open=None, fin_abs=False, roll=None,
                rew=dict(w_q=15., s_q_deg=10., w_obj=30., s_obj_mm=10., s_obj_deg=15., w_wrist=10., s_w_mm=20., s_w_deg=15., w_fgoal=30., s_goal_mm=6.,
                         s_goal_deg=10., s_goal_q_deg=10., w_reach=100., w_rate=.5, w_acc=0., acc_a0=2., acc_al0=20., acc_cap=25., acc_dead_a=0., acc_dead_al=0., w_res=0., s_res_deg=15., res_cap=25.,
                         q_wide_deg=None, w_obj_ax=0., ax_lin_mm=50., ax_s_mm=6., fgoal_mode='product', w_fg_pose=0., w_fg_q=0., s_goal_wide_mm=15.,
                         s_goal_wide_deg=20., s_goal_q_wide_deg=20., fg_ramp_s=2.7,
                         w_fg_tip=0., tip_lin_mm=80., tip_s_mm=8., fg_per_finger=False, w_obj_roll=0., roll_lin_deg=450., roll_s_deg=15.,
                         w_cvol=0., cvol_ref=None, cvol_thr=.5, cvol_vmin=2., cvol_sched=None, w_obj_side=0., side_lin_mm=80., side_s_mm=6., w_obj_tip=0., tipo_lin_mm=60., tipo_s_mm=12.,
                         w_fg_in=0., in_mm=5., in_deg=8., in_tau_mm=1., in_tau_deg=1.7, w_gate_x=0., gate_x_cap=3., in_wrist_mm=0., in_wrist_deg=12., in_tau_wrist_mm=2., in_tau_wrist_deg=2.))


def _six(R): return R[..., :, :2].transpose(-1, -2).flatten(-2)   # 6D rotation (first two columns)


def _rodrigues(v):   # (n, 3) rotation vectors -> (n, 3, 3)
    th = v.norm(dim=-1, keepdim=True).clamp(min=1e-9); k = v/th; K = torch.zeros(v.shape[0], 3, 3, device=v.device)
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 0], K[:, 1, 2], K[:, 2, 0], K[:, 2, 1] = -k[:, 2], k[:, 1], k[:, 2], -k[:, 0], -k[:, 1], k[:, 0]
    s, c = torch.sin(th)[..., None], torch.cos(th)[..., None]; return torch.eye(3, device=v.device)+s*K+(1-c)*(K@K)


class Spec:
    def __init__(self, ihg, cfg):
        S = {**SPEC_DEF, **cfg}
        for k in ('wrist_action', 'obs_noise', 'rew'): S[k] = {**SPEC_DEF[k], **(cfg.get(k) or {})}
        self.h = ihg; e = ihg.env; self.cfg = S; dev = ihg.dev; N = e.num_envs; self.dev = dev
        assert ihg.ref and not ihg.ref_ff, 'ihg.spec needs a time-indexed reference (ref_mode track)'
        # (12-14, user: "I want to use one policy to learn all" the dataset's motions) a reference FAMILY (cmd (G, T, n), skills/video_family.py): every table
        # is indexed [goal of the world, frame] (_at); a single reference keeps [frame]
        self.multi = bool(ihg.ref_multi); assert not (self.multi and S.get('fin_pre')), 'fin_pre: single reference only'
        acts = e.action_names; self.arm = torch.as_tensor([acts.index(f'R_arm_j{i}') for i in range(1, 8)], device=dev)
        self.fing = torch.as_tensor([i for i, n in enumerate(acts) if n.startswith('r_')], device=dev); assert len(self.fing) == 20
        self.used = torch.cat([self.arm[:6], self.fing])
        if S.get('act_used_only'): e.x_act_slots = self.used   # (12-17, user: "the network outputs only the hand in use") actor output = these 26 slots; gpu_train.RslEnv maps them into the full vector
        m = e.mjm; jid = m.actuator_trnid[self.arm.cpu().numpy(), 0]; self.jid = torch.as_tensor(jid, device=dev); self.av_arm = e.av[self.arm]
        self.ra = torch.as_tensor([int((ihg.ref_act == int(i)).nonzero()[0]) for i in self.arm.tolist()], device=dev)   # arm columns of the ref cmd
        tt = e.wp.to_torch; self.xanchor, self.xaxis = tt(e.d.xanchor), tt(e.d.xaxis); self.wb = e.wrist_id['right']; self.ob = e.obj_id['right']
        fn = ihg.fq; self.fv = torch.as_tensor([int(e.av[(e.aq == int(a)).nonzero()[0]]) for a in fn.tolist()], device=dev)   # finger qvel addresses (goal order)
        rq_ = ihg.r_q; self.rqd = torch.zeros_like(rq_); self.rqd[..., 1:-1, :] = (rq_[..., 2:, :]-rq_[..., :-2, :])*25.; self.rqd[..., 0, :] = (rq_[..., 1, :]-rq_[..., 0, :])*50.; self.rqd[..., -1, :] = 0.
        self.rW = ihg.r_W if ihg.r_W is not None else torch.eye(4, device=dev).expand(ihg.r_L.shape).clone()
        self.off = [int(o) for o in S['offsets']]
        wa = S['wrist_action']; self.wa = wa; self.wa_on = bool(wa)
        self.dp = torch.zeros(N, 3, device=dev); self.dr = torch.zeros(N, 3, device=dev); self.a_prev = torch.zeros(N, len(self.used), device=dev)
        self.a_cur = torch.zeros_like(self.a_prev); self.rate = torch.zeros(N, device=dev); self.paid = torch.zeros(N, dtype=torch.bool, device=dev)
        self.v_prev = torch.zeros(N, 3, device=dev); self.w_prev = torch.zeros(N, 3, device=dev); self.vfresh = torch.ones(N, dtype=torch.bool, device=dev)
        self.rew = S['rew'] is not None and bool(S['rew'])
        # (12-15) cumulative (unwrapped) roll about the pipette's long axis: the reference's table (frame 0 = 0) and each world's running sum
        ro = S.get('roll') or {}; self.roll_obs = bool(ro.get('obs')); self.roll_final = bool(ro.get('final')); rR = ihg.r_L[..., :3, :3]
        self.rroll = torch.cat([torch.zeros_like(rR[..., :1, 0, 0]), self._tw(rR[..., :-1, :, :], rR[..., 1:, :, :]).cumsum(-1)], -1)   # ((G,) T) rad
        self.roll = torch.zeros(N, device=dev); self.LRp = torch.eye(3, device=dev).repeat(N, 1, 1); self.roll_k = torch.full((N,), -1, dtype=torch.long, device=dev)
        self.rfresh = torch.ones(N, dtype=torch.bool, device=dev)
        if self.rew:
            for k in ('w_q', 'w_obj', 'w_wrist', 'w_fgoal', 'w_reach', 'w_rate', 'w_acc', 'w_obj_ax', 'w_fg_pose', 'w_fg_q', 'w_fg_tip', 'w_res', 'w_obj_roll', 'w_cvol', 'w_obj_side', 'w_obj_tip', 'w_fg_in', 'w_gate_x'): ihg.cfg[k] = float(S['rew'][k])   # the trainer's b2_<x> accounting
        self.FN = ['thumb', 'index_finger', 'middle_finger', 'ring_finger', 'pinky']; self.tip = self.rew and float(S['rew']['w_fg_tip']) > 0.
        if self.rew and (self.tip or S['rew']['fg_per_finger']):   # per-finger tables: joint columns (goal order) and the distal / middle link bodies
            import numpy as np, mujoco
            assert S['rew']['fgoal_mode'] == 'sum', 'w_fg_tip / fg_per_finger need fgoal_mode sum'
            jn = [m.joint(int(np.flatnonzero(m.jnt_qposadr == int(a))[0])).name for a in ihg.fq.tolist()]
            self.fgrp = torch.as_tensor([[j for j, n in enumerate(jn) if n.startswith('r_'+f)] for f in self.FN], device=dev); assert tuple(self.fgrp.shape) == (5, 4), jn
            tb = np.array([[m.body(f'right_{f}_{p_}').id for p_ in ('distal', 'middle')] for f in self.FN]); self.tb = torch.as_tensor(tb, device=dev)
            d_ = mujoco.MjData(m); G = []; fqn = ihg.fq.cpu().numpy()
            for gi in range(len(ihg.gq)):   # the goal state: fingers at the goal's angles (link places in the wrist frame depend on them only), pipette at the goal relation
                d_.qpos[:] = m.qpos0; d_.qpos[fqn] = ihg.gq[gi].cpu().numpy(); mujoco.mj_kinematics(m, d_)
                Rw = d_.xmat[self.wb].reshape(3, 3); L = ihg.gL[gi].cpu().numpy().astype(float); pl = (d_.xpos[tb.reshape(-1)]-d_.xpos[self.wb])@Rw
                G.append(((pl-L[:3, 3])@L[:3, :3]).reshape(5, 2, 3))
            self.tipg = torch.as_tensor(np.array(G), dtype=torch.float32, device=dev)   # (goals, 5 fingers, 2 links, 3) in the pipette frame
        self.rtip = None
        if self.rew and float(S['rew']['w_obj_tip']) > 0.:   # (12-22) where each finger sits on the pipette: the reference's pad centres (distal + middle of the 5 fingers) in the pipette frame
            from wmd import core as CO
            assert getattr(ihg, 'rh', None) is not None and ihg.fq.tolist() == list(range(7, 27)), 'w_obj_tip needs the contact links (w_stab / stab_ref) and the finger joints at qpos 7..26'
            self.hk = CO.hand_tree(e, int(self.wb), ihg.rh); nm_ = [e.x_link_names[i_] for i_ in ihg.rh.tolist()]
            self.tipo_i = torch.as_tensor([nm_.index(f'right_{f_}_{p_}') for f_ in self.FN for p_ in ('distal', 'middle')], device=dev)   # (10,): finger f -> columns 2f, 2f + 1
            rq_ = ihg.r_q; rL_ = ihg.r_L; Pw_ = CO.hand_pts(self.hk, rq_.reshape(-1, 20))[:, self.tipo_i].reshape(*rq_.shape[:-1], 10, 3)
            self.rtip = torch.einsum('...ji,...nj->...ni', rL_[..., :3, :3], Pw_-rL_[..., None, :3, 3])   # ((G,) T, 10, 3) pipette frame
        self.cv = None
        if self.rew and (float(S['rew']['w_cvol']) or S['rew']['cvol_sched']):   # (12-16) the reference's contact hulls as uniform sample points (cm, hand frame) per clip and frame
            import numpy as np
            from pathlib import Path
            f_ = Path(S['rew']['cvol_ref']); Z = np.load(f_ if f_.is_absolute() else Path(__file__).resolve().parents[1]/f_); X_, V_ = Z['X'], Z['V']
            if not self.multi: X_, V_ = X_[0], V_[0]
            pad = ihg.r_L.shape[-3]-V_.shape[-1]   # ihg.ref_pad_s repeats the reference's last frame
            if pad > 0: X_ = np.concatenate([X_, np.repeat(X_[..., -1:, :, :], pad, -3)], -3); V_ = np.concatenate([V_, np.repeat(V_[..., -1:], pad, -1)], -1)
            assert V_.shape == tuple(ihg.r_L.shape[:-2]), ('cvol_ref does not match the reference', V_.shape, tuple(ihg.r_L.shape)); assert getattr(ihg, 'rh', None) is not None, 'w_cvol uses the stab contact points (w_stab / stab_ref)'
            self.cv = (torch.as_tensor(X_, dtype=torch.float32, device=dev), torch.as_tensor(V_ >= float(S['rew']['cvol_vmin']), device=dev)); self.set_steps(None)
        self.obs = bool(S['obs'])
        if self.obs:
            assert e.obs_mode == 'deployable', "ihg.spec.obs needs the top-level config 'deployable': true (asymmetric actor / critic groups)"
            e._observe_deployable = self.observe

    def set_steps(self, steps):
        """(12-16) the stage of the contact-overlap curriculum at this env step count (None = the last one); returns (threshold, weight) or None without the term"""
        if getattr(self, 'cv', None) is None: return None
        R = self.cfg['rew']; sc = R['cvol_sched']
        if sc:
            row = [r_ for r_ in sc if steps is None or float(r_[0]) <= float(steps)] or [sc[0]]; R['cvol_thr'], R['w_cvol'] = float(row[-1][1]), float(row[-1][2]); self.h.cfg['w_cvol'] = R['w_cvol']
        return float(R['cvol_thr']), float(R['w_cvol'])

    def _at(self, X, k): return X[self.h.g, k] if self.multi else X[k]   # reference table at each world's frame k (family: its own reference)

    @staticmethod
    def _tw(A, B):   # twist of A^T B about the local z axis (rad), as skills/video_family.py
        dR = A.transpose(-1, -2)@B; return torch.atan2(dR[..., 1, 0]-dR[..., 0, 1], dR[..., 0, 0]+dR[..., 1, 1])

    def roll_now(self, LR):
        """each world's cumulative roll (rad); safe to call several times in one control step. The first call of an episode starts the sum at
        the start state's twist from the reference's first frame."""
        k = self.h.env.episode_length_buf.long(); upd = (k != self.roll_k) | self.rfresh
        if bool(upd.any()):
            f = self.rfresh; base = torch.where(f[:, None, None], self._at(self.h.r_L, torch.zeros_like(k))[:, :3, :3], self.LRp); tw = self._tw(base, LR)
            self.roll = torch.where(upd, torch.where(f, tw, self.roll+tw), self.roll); self.LRp = torch.where(upd[:, None, None], LR, self.LRp)
            self.roll_k = torch.where(upd, k, self.roll_k); self.rfresh = self.rfresh & ~upd
        return self.roll

    def roll_end_err(self, LR): return (self.roll_now(LR)-(self.rroll[self.h.g, -1] if self.multi else self.rroll[-1])).abs()   # vs the reference's total (rad)

    # ---------------------------------------------------------------- wrist Jacobian (world frame, 7 hinge joints)
    def jac(self):
        e = self.h.env; pw = e.xpos[:, self.wb]; ax = self.xaxis[:, self.jid]; an = self.xanchor[:, self.jid]
        Jp = torch.cross(ax, pw[:, None]-an, dim=-1); return torch.cat([Jp.transpose(1, 2), ax.transpose(1, 2)], 1)   # (N, 6, 7)

    def twist(self):   # wrist linear / angular velocity (world)
        v = (self.jac()@self.h.env.qvel[:, self.av_arm, None])[..., 0]; return v[:, :3], v[:, 3:]

    # ---------------------------------------------------------------- action: wrist target pose residual -> arm joints
    def step_actions(self, actions, k):
        """called by InHandGoal._step_ref after the base command = the reference of frame k: returns the actions with the arm slots zeroed"""
        e = self.h.env; wa = self.wa; a = torch.nan_to_num(actions.to(self.dev), 0.).clamp(-1, 1)
        A = a[:, self.used]; self.rate = ((A-self.a_prev)**2).sum(1); self.a_prev = A.clone(); self.a_cur = A
        if wa.get('abs'):   # (12-15) absolute wrist offset: no per-step limit ...
            tp = A[:, :3]*float(wa['scale_m']); tr = A[:, 3:6]*float(wa['scale_rad']); dtc = e.substeps*e.dt
            def slew(cur, tgt, lim):   # ... unless vmax_m / vmax_rad > 0 (12-14): the offset moves toward its target at most lim per control step (vector norm)
                if lim <= 0.: return tgt
                d_ = tgt-cur; n_ = d_.norm(dim=1, keepdim=True).clamp_min(1e-9); return cur+d_*(n_.clamp(max=lim)/n_)
            self.dp = slew(self.dp, tp, float(wa.get('vmax_m') or 0.)*dtc); self.dr = slew(self.dr, tr, float(wa.get('vmax_rad') or 0.)*dtc)
        else:
            self.dp = (self.dp+A[:, :3]*float(wa['delta_m'])).clamp(-float(wa['scale_m']), float(wa['scale_m']))
            self.dr = (self.dr+A[:, 3:6]*float(wa['delta_rad'])).clamp(-float(wa['scale_rad']), float(wa['scale_rad']))
        J = self.jac(); rw = float(wa['rot_w']); J = torch.cat([J[:, :3], rw*J[:, 3:]], 1); er = torch.cat([self.dp, rw*self.dr], 1)
        dq = (J.transpose(1, 2)@torch.linalg.solve(J@J.transpose(1, 2)+float(wa['damp'])*torch.eye(6, device=self.dev), er[..., None]))[..., 0]
        e.tf_base[:, self.arm] = self._at(self.h.r_cmd, k)[:, self.ra]+dq
        fabs = bool(self.cfg.get('fin_abs'))
        if fabs: e.tf_racc[:, self.fing] = a[:, self.fing]*e.scale[self.fing][None]   # (12-14) absolute finger residual: no per-step limit (the env adds 0 below)
        fo = self.cfg.get('fin_open')
        if fo:   # (12-13, test) loosen the grip for a while: the flexion joints' base command opened by deg between t0 and t1 (smooth in / out)
            if getattr(self, 'fo_i', None) is None:
                self.fo_i = torch.as_tensor([i for i, n in enumerate(e.action_names) if n.startswith('r_') and not n.endswith('abd') and (fo.get('cmc') or 'cmc' not in n) and any(f in n for f in fo.get('fingers', ['']))], device=self.dev)
            t_ = k.float()*e.substeps*e.dt; u_ = ((t_-float(fo['t0']))/float(fo['ramp_s'])).clamp(0., 1.); d_ = ((float(fo['t1'])-t_)/float(fo['ramp_out_s'])).clamp(0., 1.)
            e.tf_base[:, self.fo_i] -= math.radians(float(fo['deg']))*((u_*u_*(3.-2.*u_))*(d_*d_*(3.-2.*d_)))[:, None]
        fp = self.cfg.get('fin_pre')
        if fp:   # (12-13, test) chosen fingers go to the reference's END command (the goal grip) early: base command blended to r_cmd[-1] over
            # ramp_s from t_s, their residual limit shrunk to min x scale at the same time ("the index is in place before the pipette slides down")
            if getattr(self, 'fp_i', None) is None:
                acts = e.action_names; ra_ = self.h.ref_act.tolist(); ii = [i for i, n in enumerate(acts) if any(n.startswith('r_'+f) for f in fp['fingers'])]
                self.fp_i = torch.as_tensor(ii, device=self.dev); self.fp_c = torch.as_tensor([ra_.index(i) for i in ii], device=self.dev)
            a_ = ((k.float()*e.substeps*e.dt-float(fp['t_s']))/max(1e-3, float(fp['ramp_s']))).clamp(0., 1.); a_ = (a_*a_*(3.-2.*a_))[:, None]
            e.tf_base[:, self.fp_i] = (1.-a_)*self.h.r_cmd[k][:, self.fp_c]+a_*self.h.r_cmd[-1][self.fp_c][None]
            lim = e.scale[self.fp_i][None]*(1.-(1.-float(fp.get('min', 0.)))*a_); e.tf_racc[:, self.fp_i] = torch.maximum(torch.minimum(e.tf_racc[:, self.fp_i], lim), -lim)
        fu = self.cfg.get('fin_funnel')
        if fu:   # (12-13) finger residual funnel: the fingers' accumulated residual limit shrinks from the full scale to min x scale over ramp_s before
            # the motion end (smoothstep) and stays there in the final hold: the final finger command = the reference's (the goal grip) +- min x scale
            K = self.h._refK(); nr = max(1., float(fu['ramp_s'])/(e.substeps*e.dt)); g = ((k.float()-(K-nr))/nr).clamp(0., 1.); g = g*g*(3.-2.*g)
            lim = e.scale[self.fing][None]*(1.-(1.-float(fu['min']))*g)[:, None]; e.tf_racc[:, self.fing] = torch.maximum(torch.minimum(e.tf_racc[:, self.fing], lim), -lim)
        out = a.clone(); out[:, self.arm] = 0.
        if fabs: out[:, self.fing] = 0.
        return out

    def reset(self, ids):
        self.dp[ids] = 0.; self.dr[ids] = 0.; self.a_prev[ids] = 0.; self.a_cur[ids] = 0.; self.paid[ids] = False; self.vfresh[ids] = True; self.rfresh[ids] = True

    # ---------------------------------------------------------------- VOC toward the reference pipette world pose
    def voc(self):
        e = self.h.env
        if not bool((e.voc_scale > 0).any()): return
        b, v = e.obj_id['right'], e.obj_v['right']; R = e.xmat[:, b]; p = e.xpos[:, b]; lin = e.qvel[:, v:v+3]; w = (R@e.qvel[:, v+3:v+6, None])[..., 0]
        Gp, GR = self.h._goal_world(1); import tracker_env as TE
        rv = TE._rotvec(GR@R.transpose(1, 2)); g = torch.tensor([0., 0., 9.81], device=self.dev); kp, kd = float(self.cfg['voc_kp']), float(self.cfg['voc_kd'])
        e.xfrc[:, b, :3] = e.voc_scale[:, None]*e.obj_mass['right']*(kp*(Gp-p)-kd*lin+g); e.xfrc[:, b, 3:] = e.voc_scale[:, None]*e.obj_inert['right']*(kp*rv-kd*w)

    # ---------------------------------------------------------------- observations (actor / critic)
    def observe(self):
        h = self.h; e = h.env; N = e.num_envs; dev = self.dev; nz = self.cfg['obs_noise']; W, O, Lp, LR = h._state(); RwT = W[:, :3, :3].transpose(1, 2)
        T_ = h.ref-1; kb = h.kc(); ref = []; import tracker_env as TE
        Lc = torch.eye(4, device=dev).repeat(N, 1, 1); Lc[:, :3, :3] = LR; Lc[:, :3, 3] = Lp
        for o in self.off:
            k = (kb+o).clamp(max=T_); Wd = self._at(self.rW, k); Wt = h.W0@Wd; Lr = self._at(h.r_L, k)
            Wl = torch.linalg.solve(W, Wt); dL = torch.linalg.solve(Lc, Lr)
            ref += [self._at(h.r_q, k), self._at(self.rqd, k), Wd[:, :3, 3], _six(Wd[:, :3, :3]), Wl[:, :3, 3], _six(Wl[:, :3, :3]), Lr[:, :3, 3], _six(Lr[:, :3, :3]), dL[:, :3, 3], TE._rotvec(dL[:, :3, :3])]
        ref.append((kb.float()/h.gT().float())[:, None])   # progress in the world's own episode (= k / T for a single reference)
        rerr = torch.stack([self._at(self.rroll, (kb+o).clamp(max=T_)) for o in self.off], 1)-self.roll_now(LR)[:, None] if self.roll_obs else None   # (12-15) unwrapped roll error
        q, qd = e.qpos[:, h.fq], e.qvel[:, self.fv]; vl, va = self.twist(); vlw, vaw = (RwT@vl[..., None])[..., 0], (RwT@va[..., None])[..., 0]
        pw = W[:, :3, 3]; fresh = kb <= 1   # check of the Jacobian twist: finite difference of the wrist position over the control step
        if getattr(self, 'pw_prev', None) is not None:
            ok = ~fresh; fd = (pw-self.pw_prev)/.02; h.st['jv_err'] = h.st.get('jv_err', 0.)+float(((fd-vl).norm(dim=-1)*ok).sum()); h.st['jv_mag'] = h.st.get('jv_mag', 0.)+float((fd.norm(dim=-1)*ok).sum())
        self.pw_prev = pw.clone()
        offs = torch.cat([self.dp, self.dr, e.prev[:, self.fing]], 1)
        clean = ref+[q, qd, vlw, vaw, self.a_cur, offs, Lp, _six(LR)]+([rerr/math.pi] if self.roll_obs else [])
        rn = lambda x, s: x+float(s)*torch.randn_like(x)
        Rn = LR@_rodrigues(math.radians(float(nz['obj_deg']))*torch.randn(N, 3, device=dev)) if float(nz['obj_deg']) else LR
        own = [rn(q, nz['q']), rn(qd, nz['qd']), rn(vlw, nz['wv']), rn(vaw, nz['ww'])]; Lpn = rn(Lp, float(nz['obj_mm'])*1e-3)   # the draws in their earlier order
        own += [self.a_cur, offs, Lpn, _six(Rn)]+([rn(rerr, math.radians(float(nz['obj_deg'])))/math.pi] if self.roll_obs else [])
        refn = ref; wmm, wdg = float(nz.get('wrist_mm') or 0.), float(nz.get('wrist_deg') or 0.)
        if nz.get('ref_obj') or wmm or wdg:   # (12-23) the actor's wrist-target / relation-error blocks from the estimates, see the header
            Lx, Wx = Lc, W
            if nz.get('ref_obj'): Lx = Lc.clone(); Lx[:, :3, :3] = Rn; Lx[:, :3, 3] = Lpn
            if wmm or wdg:
                E = torch.eye(4, device=dev).repeat(N, 1, 1); E[:, :3, :3] = _rodrigues(math.radians(wdg)*torch.randn(N, 3, device=dev)); E[:, :3, 3] = wmm*1e-3*torch.randn(N, 3, device=dev); Wx = W@E
            refn = list(ref)   # per offset 10 entries: q_ref, qd_ref, Wd pos, Wd 6D, [4:6] wrist target pos, 6D, L_ref pos, 6D, [8:10] relation error pos, rotation vector
            for i, o in enumerate(self.off):
                k = (kb+o).clamp(max=T_); Wl = torch.linalg.solve(Wx, h.W0@self._at(self.rW, k)); dL = torch.linalg.solve(Lx, self._at(h.r_L, k))
                refn[10*i+4:10*i+6] = [Wl[:, :3, 3], _six(Wl[:, :3, :3])]; refn[10*i+8:10*i+10] = [dL[:, :3, 3], TE._rotvec(dL[:, :3, :3])]
        noisy = refn+own
        import vega_extras as X
        cur = X.contacts(e)[0][:, h.rh].float() if getattr(h, 'rh', None) is not None else X.contacts(e)[0].float()
        lo, ao = e.qvel[:, e.obj_v['right']:e.obj_v['right']+3], (O[:, :3, :3]@e.qvel[:, e.obj_v['right']+3:e.obj_v['right']+6, None])[..., 0]
        priv = [W[:, :3, 3], _six(W[:, :3, :3]), vl, va, O[:, :3, 3], _six(O[:, :3, :3]), lo, ao, cur, e.voc_scale[:, None].float()]
        priv.append(e.dr_vec if e.dr_on else torch.zeros(N, 7+4*e.nu, device=dev))   # same critic size with DR off (evaluation)
        e.obs_actor = torch.nan_to_num(torch.cat(noisy, 1), 0., 0., 0.).clamp(-1e3, 1e3)
        e.obs_critic = torch.nan_to_num(torch.cat(clean+priv, 1), 0., 0., 0.).clamp(-1e3, 1e3)

    # ---------------------------------------------------------------- reward
    def reward(self, W, O, Lp, LR, ep_w, er_w, ep_c, er_c, dq, ep_f, er_f, rs, rl, rst, ssc, fin_ph):
        h = self.h; C = h.cfg; R = self.cfg['rew']; e = h.env
        ms = (dq**2).mean(1); kq = torch.exp(-ms/math.radians(float(R['s_q_deg']))**2)
        if R.get('q_wide_deg'): kq = .5*kq+.5*torch.exp(-ms/math.radians(float(R['q_wide_deg']))**2)
        ko = torch.exp(-.5*((ep_c*1e3/float(R['s_obj_mm']))**2+(torch.rad2deg(er_c)/float(R['s_obj_deg']))**2))
        kw = torch.exp(-.5*((ep_w*1e3/float(R['s_w_mm']))**2+(torch.rad2deg(er_w)/float(R['s_w_deg']))**2))
        dqg = e.qpos[:, h.fq]-h.gq[h.g]
        summ = R['fgoal_mode'] == 'sum'; zero = torch.zeros_like(kq); ka = zero; kgp = zero; kgq = zero; kgt = zero; kgi = zero
        if summ:   # additive final-goal terms (pose, finger shape), two layers each, ramped in before the motion end
            K = h._refK(); kk = h.kc().float(); nr = max(1., float(R['fg_ramp_s'])/(e.substeps*e.dt)); g = ((kk-(K-nr))/nr).clamp(0., 1.); g = g*g*(3.-2.*g)
            epm, erd, rq = ep_f*1e3, torch.rad2deg(er_f), torch.rad2deg((dqg**2).mean(1).sqrt())
            kgp = g*(.5*torch.exp(-.5*((epm/float(R['s_goal_mm']))**2+(erd/float(R['s_goal_deg']))**2))+.5*torch.exp(-.5*((epm/float(R['s_goal_wide_mm']))**2+(erd/float(R['s_goal_wide_deg']))**2)))
            if float(R['w_fg_in']): kgi = g*torch.sigmoid((float(R['in_mm'])-epm)/float(R['in_tau_mm']))*torch.sigmoid((float(R['in_deg'])-erd)/float(R['in_tau_deg']))   # (12-22) the success zone
            if float(R['w_fg_in']) and float(R['in_wrist_mm']) > 0:   # (12-22) ... and the wrist part of the success test
                kgi = kgi*torch.sigmoid((float(R['in_wrist_mm'])-ep_w*1e3)/float(R['in_tau_wrist_mm']))*torch.sigmoid((float(R['in_wrist_deg'])-torch.rad2deg(er_w))/float(R['in_tau_wrist_deg']))
            if R['fg_per_finger']: rq = torch.rad2deg((dqg[:, self.fgrp]**2).mean(-1).sqrt())   # (N, 5): each finger's own rms
            kgq = .5*torch.exp(-.5*(rq/float(R['s_goal_q_deg']))**2)+.5*torch.exp(-.5*(rq/float(R['s_goal_q_wide_deg']))**2); kg = zero
            kgq = g*(kgq.mean(-1) if R['fg_per_finger'] else kgq)
            if R['fg_per_finger']:
                fph = fin_ph.float(); h.st['fin_n'] = h.st.get('fin_n', 0.)+float(fph.sum())
                for i_ in range(5): h.st[f'fq_f{i_}'] = h.st.get(f'fq_f{i_}', 0.)+float((rq[:, i_]*fph).sum())
            if self.tip:   # each finger's distal + middle link in the pipette frame vs the goal grip
                P = e.xpos[:, self.tb.reshape(-1)]; Pl = ((P-O[:, None, :3, 3])@O[:, :3, :3]).reshape(-1, 5, 2, 3)
                et = (Pl-self.tipg[h.g]).norm(dim=-1).mean(-1)*1e3   # (N, 5) mm
                kgt = g*(.5*(1.-et/float(R['tip_lin_mm'])).clamp(min=0.)+.5*torch.exp(-.5*(et/float(R['tip_s_mm']))**2)).mean(-1)
                fph = fin_ph.float(); h.st['tip_n'] = h.st.get('tip_n', 0.)+float(fph.sum())
                for i_ in range(5): h.st[f'tip_f{i_}'] = h.st.get(f'tip_f{i_}', 0.)+float((et[:, i_]*fph).sum())
        else: kg = torch.exp(-.5*((ep_f*1e3/float(R['s_goal_mm']))**2+(torch.rad2deg(er_f)/float(R['s_goal_deg']))**2+(dqg**2).mean(1)/math.radians(float(R['s_goal_q_deg']))**2))*fin_ph.float()
        if float(R['w_obj_ax']):   # axial tracking: the hand's place along the pipette's long axis vs the reference frame of now
            Lr = h._tgt()[0]; ea = ((-(LR[:, :, 2]*Lp).sum(-1))-(-(Lr[:, :3, 2]*Lr[:, :3, 3]).sum(-1))).abs()*1e3
            ka = .5*(1.-ea/float(R['ax_lin_mm'])).clamp(min=0.)+.5*torch.exp(-.5*(ea/float(R['ax_s_mm']))**2); h.st['ax_mm'] = h.st.get('ax_mm', 0.)+float(ea.sum())
        kd = zero
        if float(R['w_obj_side']):   # (12-20) sideways tracking: the pipette's offset from its reference place, perpendicular to the reference's long axis
            Lr = h._tgt()[0]; dv = Lp-Lr[:, :3, 3]; zr = Lr[:, :3, 2]; esd = (dv-zr*(dv*zr).sum(-1, keepdim=True)).norm(dim=-1)*1e3
            kd = .5*(1.-esd/float(R['side_lin_mm'])).clamp(min=0.)+.5*torch.exp(-.5*(esd/float(R['side_s_mm']))**2); h.st['side_mm'] = h.st.get('side_mm', 0.)+float(esd.sum())
        kt = zero
        if self.rtip is not None:   # (12-22) each finger's place on the pipette vs the reference frame of now
            from wmd import core as CO
            Po = torch.einsum('nji,nkj->nki', LR, CO.hand_pts(self.hk, e.qpos[:, h.fq])[:, self.tipo_i]-Lp[:, None])
            et = (Po-self._at(self.rtip, h.kc().clamp(max=h.ref-1))).norm(dim=-1).reshape(-1, 5, 2).mean(-1)*1e3   # (N, 5) mm
            kt = (.5*(1.-et/float(R['tipo_lin_mm'])).clamp(min=0.)+.5*torch.exp(-.5*(et/float(R['tipo_s_mm']))**2)).mean(-1); h.st['tipo_mm'] = h.st.get('tipo_mm', 0.)+float(et.mean(1).sum())
        kr = zero
        if float(R['w_obj_roll']):   # (12-15) cumulative roll about the pipette's long axis vs the reference's, two layers as obj_ax
            erl = torch.rad2deg((self.roll_now(LR)-self._at(self.rroll, h.kc().clamp(max=h.ref-1))).abs())
            kr = .5*(1.-erl/float(R['roll_lin_deg'])).clamp(min=0.)+.5*torch.exp(-.5*(erl/float(R['roll_s_deg']))**2); h.st['roll_deg'] = h.st.get('roll_deg', 0.)+float(erl.sum())
        kcv = zero
        if self.cv is not None:   # (12-16) overlap of the actual contact hull with the reference's, in the hand frame
            import contact_volume as CV
            cm, cp = h.ct_now; kf = h.kc().clamp(max=h.ref-1); val = self._at(self.cv[1], kf)
            ovl = CV.overlap((torch.einsum('nij,nlj->nli', LR, cp[:, h.rh])+Lp[:, None])*100., cm[:, h.rh] & val[:, None], self._at(self.cv[0], kf), K=int(C['stab_K']))
            self.ovl_now = (ovl, val)   # for evaluation tools
            kcv = (1.-ovl/float(R['cvol_thr'])).clamp(min=0.)*val.float(); nv = max(1., float(val.sum())); n_ = len(ovl)
            h.st['scvol'] = h.st.get('scvol', 0.)+float(kcv.sum()); h.st['ovl'] = h.st.get('ovl', 0.)+float((ovl*val).sum())*n_/nv; h.st['ovl_ok'] = h.st.get('ovl_ok', 0.)+float(((ovl >= float(R['cvol_thr'])) & val).sum())*n_/nv
        new = h.reached & ~self.paid; self.paid |= h.reached; rb = new.float()
        ov = e.obj_v['right']; lin = e.qvel[:, ov:ov+3]; ang = (O[:, :3, :3]@e.qvel[:, ov+3:ov+6, None])[..., 0]   # pipette world velocities
        ok = ~self.vfresh; dt = e.substeps*e.dt; acc = (lin-self.v_prev)/dt; alp = (ang-self.w_prev)/dt
        self.v_prev = lin.clone(); self.w_prev = ang.clone(); self.vfresh[:] = False
        ra = ((acc.norm(dim=-1)-float(R['acc_dead_a'])).clamp(min=0.)/float(R['acc_a0']))**2+((alp.norm(dim=-1)-float(R['acc_dead_al'])).clamp(min=0.)/float(R['acc_al0']))**2   # (12-14) dead zone: only the part above acc_dead_a / acc_dead_al is paid
        ra = (ra.clamp(max=float(R['acc_cap'])) if float(R['acc_cap']) > 0 else ra)*ok.float()   # acc_cap <= 0: no cap
        N = ok.shape[0]; nok = max(1., float(ok.sum())); h.st['acc_lin'] = h.st.get('acc_lin', 0.)+float((acc.norm(dim=-1)*ok).sum())*N/nok
        h.st['acc_ang'] = h.st.get('acc_ang', 0.)+float((alp.norm(dim=-1)*ok).sum())*N/nok; h.st['acc_big'] = h.st.get('acc_big', 0.)+float(((acc.norm(dim=-1) > 4.)&ok).sum())*N/nok
        rfin = e.tf_racc[:, self.fing]; rres = ((torch.rad2deg(rfin)/float(R['s_res_deg']))**2).mean(1).clamp(max=float(R['res_cap']))   # (12-14) finger residual cost
        h.st['sres'] = h.st.get('sres', 0.)+float(rres.sum()); h.st['res_deg'] = h.st.get('res_deg', 0.)+float(torch.rad2deg((rfin**2).mean(1).sqrt()).sum())
        if getattr(h, 'gate', None) is not None and h.gate['pay'] == 'advance':   # (12-16) a waiting reference: its own tracking terms are paid per reference frame passed
            gr = h.g_rate; kq, ko, ka, kr, kw, kd, kt = kq*gr, ko*gr, ka*gr, kr*gr, kw*gr, kd*gr, kt*gr
        rgx = (h.g_D-1.).clamp(0., float(R['gate_x_cap'])) if float(R['w_gate_x']) and getattr(h, 'gate', None) is not None else zero   # (12-22) a closed gate: how far past the closing limit
        add = (float(R['w_q'])*kq+float(R['w_obj'])*ko+float(R['w_obj_ax'])*ka+float(R['w_obj_roll'])*kr+float(R['w_obj_side'])*kd+float(R['w_obj_tip'])*kt+float(R['w_wrist'])*kw+(float(R['w_fg_pose'])*kgp+float(R['w_fg_q'])*kgq+float(R['w_fg_tip'])*kgt+float(R['w_fg_in'])*kgi if summ else float(R['w_fgoal'])*kg)
               +float(R['w_reach'])*rb-float(R['w_rate'])*self.rate-float(R['w_acc'])*ra-float(R['w_res'])*rres-float(R['w_cvol'])*kcv-float(R['w_gate_x'])*rgx
               +float(C['w_stab'])*ssc*rst+float(C['w_style'])*rs+float(C['w_lat'])*rl)
        bx = {'t_b2_q': kq, 't_b2_obj': ko, 't_b2_wrist': kw, 't_b2_fgoal': kg, 't_b2_reach': rb, 'p_b2_rate': self.rate, 'p_b2_acc': ra, 't_b2_style': rs, 't_b2_lat': rl}
        if h.gV is not None: bx['t_b2_stab'] = rst*ssc
        if float(R['w_res']): bx['p_b2_res'] = rres
        if self.cv is not None: bx['p_b2_cvol'] = kcv
        if float(R['w_obj_ax']): bx['t_b2_obj_ax'] = ka
        if float(R['w_obj_roll']): bx['t_b2_obj_roll'] = kr
        if float(R['w_obj_side']): bx['t_b2_obj_side'] = kd
        if self.rtip is not None: bx['t_b2_obj_tip'] = kt
        if summ: bx.pop('t_b2_fgoal'); bx['t_b2_fg_pose'] = kgp; bx['t_b2_fg_q'] = kgq; kg = .5*(kgp+kgq)   # 'sg' logs the mean of the two
        if self.tip: bx['t_b2_fg_tip'] = kgt
        if float(R['w_fg_in']): bx['t_b2_fg_in'] = kgi
        if float(R['w_gate_x']): bx['p_b2_gate_x'] = rgx; h.st['sgx'] = h.st.get('sgx', 0.)+float(rgx.sum()); h.st['gx_closed'] = h.st.get('gx_closed', 0.)+float((rgx > 0).float().sum())
        for k_, v in (('sq', kq), ('so', ko), ('sw', kw), ('sg', kg), ('srate', self.rate), ('sacc', ra), ('sax', ka), ('sroll', kr), ('sside', kd), ('stip', kt), ('sgp', kgp), ('sgq', kgq), ('sgt', kgt), ('sgi', kgi)): h.st[k_] = h.st.get(k_, 0.)+float(v.sum())
        return add, bx
