"""(12-06) In-hand goal policy: ONE teacher policy that moves the pipette in the hand from a basic holding grip to a nearby goal grip, the wrist
staying put, each goal type in the motion style of ONE demo skill.

User: "from those basic grasps at different locations of the pipette you previously generated, use AMP to copy one type of motion (grasp,
vertical, rotate, flip) only (maybe use KL divergence in latent space z or other methods to distinguish from other types of motion) to a nearby
hand pose on the pipette (the same grasp pose but with the pipette in hand moved 0.3-3 cm vertically or 5 to 45 degree in yaw along the axis,
or 180 degree flipped) as the final goal pose, and do the same teacher's training as before"; then: "use one policy to learn motion to all
different new pose. We don't need to do regrasp for now. we want to make sure the wrist doesn't move too much during the motion and at the
beginning and final the wrist should at the same position in the world coordinate."

Hooks for tracker/train_tracker.py (config "ihg"; same interface as skills/b2_residual.py, so it rides on the B2 slot), on top of tracker_env's
time-free mode (clock frozen; incremental actions recommended: action 0 = hold the command):
  starts   each episode: a settled basic-pose grip (skills/data/skill_starts_hp.npz) and one of its goal grips (skills/make_inhand_goals.py ->
           skills/data/inhand_goals.npz): axial (the pipette slides along its axis, 3-30 mm), roll (turned about its axis, 5-45 deg) or flip
           (reversed in the hand). Base command = the start's command (active side), residual from 0.
  goal     wrist world pose = its pose at the start (W0); pipette in the wrist frame = the goal relation Lg; fingers = the goal fit's fingers.
  skill    goal type -> demo skill: axial -> vertical, roll -> rotate, flip -> flip (grasp = regrasp, not used: user "no regrasp for now").
  rewards  (x reward_scale; logged t_b2_* / p_b2_*)
    kernel   DexGO (arXiv 2611.36195, 3.3-3.4) w_kernel exp(-E^2 / 2 sigma^2) every step, E = || psi(wrist pos err / s_p), psi(wrist rot err / s_r),
             relation pos err / s_pc, relation rot err / s_r, finger term P ||; sigma PER GOAL CLASS (ax_s, ax_l, ro_s, ro_l, flip), annealed
             x0.8 when the class's success-at-sigma rate > eta, re-opened when < eta_up.
    style    conditional AMP: D(f, c), f = the fingers' motion over the last 1 / 2 / 4 / 8 control steps (q_t - q_t-k, no absolute posture: the
             robot's basic pose is not the glove's posture), c = one-hot of the goal's skill; demos = the same windows of THAT skill's glove
             takes only (skills/data/skill4_series_50hz.npz). reward softplus(d) / softplus(1), capped. time_dilate > 1: the policy is compared
             with the demos played that many times slower (its windows look time_dilate x further back). amp_aug > 0: each demo window
             is shrunk by a log-uniform factor in [amp_aug, 1] (same pattern, smaller; pair with an --amp-aug encoder).
             amp_obj (12-07, user: "could we don't consider hand-object interaction, but just how much pipette move compared to it's last
             moment (delta)" -> "could you do both?"): D also sees the pipette's motion RELATIVE TO THE HAND over the last k steps (amp_obj.k),
             Delta = L_{t-k}^-1 L_t (L = pipette in the wrist frame) in the pipette's own frame: axial slide (mm, signed), lateral shift (mm)
             and swing of the long axis (deg) - roll-free (the release's roll is unvalidated) and blind to any constant hand-side
             registration error (it cancels in L_{t-k}^-1 L_t). Demos: series with oL / om (build_skill4_data.py --object), windows whose
             frames all have a usable pose; amp_aug shrinks only the finger part.
    latent   the frozen four-skill encoder (skills/skill_latent4.py --finger-rel, fingers only) on the last 0.5 s (16 frames at 30 Hz,
             interpolated from the 50 Hz history): every skill c is N(mu_c, s^2 I) in z, so -|z - mu_c|^2 / 2 s^2 is the window's log-
             likelihood under the goal's skill (the KL / cross-entropy of a point estimate against that Gaussian): r = exp(-max(0, |z - mu_c|^2
             - margin) / (2 lat_sigma2)). A still hand or another skill's motion sits far from mu_c (still: |z - mu|^2 ~ 24 for every skill).
    touch    (12-06, ihg2) w_touch x the share of the palm + 5 distal links pressing on the pipette (vega_extras.contacts), every step: ihg1 at
             5e7 ended with only 3.3-3.7 of the 6 in contact (the gravity-compensating VOC let the fingers loosen), but the goal is "the same
             grasp pose", which the starts / goal fits define with all six touching.
    tips     (12-07, user: "the rule of all fingertips in contact with the pipette should apply for all start and final pose in the training")
             {success, w_hold, palm}: success also needs the 5 distal links (+ palm) in contact at the end; w_hold x their share in contact
             in the final-pose phase (ref mode: the hold after the reference motion; else once the goal is reached). The starts / goals
             themselves are built with all of them touching (hand_pose_grip / make_inhand_goals / hp_ref_poses).
    stab     (12-07, user) w_stab x min(1, (V / V_goal)^(1/3)), V = volume of the convex hull of the hand links' contact points on the pipette
             (skills/contact_volume.py; on a line / in a plane = 0), V_goal = the goal grip's (stab_ref); off until the trained axial / roll
             classes succeed >= stab_on_succ, then ramped in (stab_ramp_its) - motion style first, grasp stability once the goal is reachable.
    post_reach (12-07) style / latent after the goal is reached: 'off' 0 (ihg1-7), 'mean' the world's mean over its own motion phase, 'full' 1.
  ref      (12-07, user: "pick one as the reference and give it ... out of human demonstration") one demo window (skills/build_demo_ref.py:
           start, goal = its end, per-frame command / relation / fingers): the base command follows the reference frame by frame (residual on
           top), the kernel's target (and the observed goal errors) = the reference frame of now (obs: the next one); the episode = the reference
           (motion + hold); success / reached / progress against its end. Sigma annealing counts E < sigma only in the hold (frames past the
           motion), as the target early on is the start itself.
           ref_mode 'ff' (12-08, user: "just use one reference to train all +-10/+-15/+-20/+-25/+-30 mm, instead of Dexgo kernal reward, let's
           use back the original final goal reward we previously used"): the reference is the feed-forward base command only; kernel / obs
           targets = each world's own final goal. A multi-goal reference (skills/ref_family.py, cmd (G, T, n): the same demo window's gait on
           each goal's start -> goal blend; slides against the demo direction play the window backwards) gives goal i the command i.
  goalrew  (12-08, same request) the original final-goal reward of the p01 L4 line (rl/vega_extras.py extras.goal: parts inhand / wrist /
           cgraph / imesh / touch, mixture kernels, GR_DEF), each world against its own goal (goal state = the goals file's qpos), every
           step while held; x w_goal (set w_kernel 0 to replace the DexGO kernel).
           mode 'rel' (12-08, user: the new goal is only < 3 cm / < 90 deg away, so "doing nothing already pays well" - the start earned
           66-80 % of the goal reward - must be fixed; then "could you make it generalize to all motions?"): the goal distance is measured
           RELATIVE to this episode's own start, so holding still pays ~0 for ANY goal (slide, turn, flip, ungrasp, regrasp):
             D = sum_p w_p e_p / unit_p over the parts pos (pipette position in the hand vs the goal, mm), rot (its rotation, deg), cgraph
             (the goal's contact points on the pipette, mm), fingers (RMS finger-joint error to the goal grip, rad); d = D / max(D_start,
             d0_min): exactly 1 at the start of every goal, 0 at the goal. A part that is already at its goal at the start (the pipette
             in an ungrasp, the fingers in a slide) adds nothing at the start and anything it drifts counts against d: a keep constraint.
             parts_by_cat (skills8) overrides the part weights per category.
             near  w_near x exp(-d^2 / 2 sigma^2) x (contact match) x held: 0.0003 at d = 1, 0.73 at d = 0.2. Contact match = the share
                   of the 5 distal links (+ the palm with match_palm) whose contact state equals the goal grip's (touching where the goal
                   touches, off where it does not: all on for a holding grip, the released fingers off for an ungrasp); success needs all
                   of them to match (replaces 'all 5 tips', the same for a holding grip). Replaces tips.w_hold, which paid a still grip.
             prog  w_prog x (D_{t-1} - D_t), D = min(d, d_cap): telescopes to D_0 - D_T, so holding still, jitter and any round trip earn
                   exactly 0 (no per-step clip: a clip lets a fast move away + a slow return pay) and moving away costs what moving closer pays.
             wrist a penalty only: -w_wrist x [min((mm / wrist_mm)^2, cap) + min((deg / wrist_deg)^2, cap)].
           Budget (x reward_scale .01, 211-step episode): success (goal at ~2.7 s, 1.5 s hold, 5 tips) ~75; holding still ~0.2 (axial d_0 ~0.9);
           a drop -18 (term_fail 1800); twisting the pipette away costs up to -60 (D capped at 3) and is paid back only by turning it back.
  skills8  (12-08, user: "for AMP, let's divide in to more categories: vertically upward, vertically downward, rotate clockwise, rotate
           anticlockwise, ungrasp, regrasp, flip outward, flip inward") path to skills/label_skill8.py's labels: the conditional AMP uses the
           eight categories SK8 instead of the take kinds. Demo windows = frames with that label (the motion of the 0.4 s before them, any
           take). Each world's category = its start -> goal motion: up / down by the HAND's motion along the pipette (12-09 convention, from the
           labels file's meta; old files: the pipette's motion), ccw / cw by the twist about +z (+ = counter-clockwise seen from the plunger end),
           flip by the goals file's flip_dir (+1 out).
           ungrasp / regrasp have demos but no goal maps to them yet. Needs w_lat 0 (the latent encoder knows only the four take kinds).
  ref_mode 'ff_delta' (12-08, random starts): the reference's change from its first frame is added to each world's own start command (the
           category references are built on one start; the starts differ). ref_pad_s holds its last frame longer (a longer episode).
  ref_len_per_goal (12-14) a reference family whose members differ in length (skills/video_family.py, 'frames' (G,)): a world's episode
           ends at its own reference's length + ref_pad_s instead of the longest one's.
  gate     (12-16, user: "From OP11CL do [the goal advances by the clock] suggestion and see it that improves"; the suggestion: the reference
           runs on by the clock even when the policy is behind and is then never caught again -> the goal moves on only when it is reached)
           the reference frame of each world = its own progress index instead of the episode clock. Every control step it moves on by
           rate in [0, 1] frames: 1 while the pipette is at most tol[0] behind the frame asked next, falling linearly to 0 at tol[1]
           (the reference waits); 1 whenever the next frame asks no new progress. "Behind" is measured on each clip's main motion: the
           cumulative roll (deg, tol_deg) for a rotation clip, the hand's place along the pipette's long axis (mm, tol_mm) for a slide
           clip, against the running maximum of the reference's own progress. Everything indexed by the reference uses this index: base
           command, wrist target, observation frames, reward targets, final phase, episode end (the index reaching the reference's end).
             pay 'advance': the terms that track the reference frame (q, obj, obj_ax, obj_roll, wrist) are multiplied by rate: paid per
                 reference frame passed, not per clock step (waiting earns none of them); 'clock': unchanged
             time_scale: the episode also ends (time-out) at time_scale x the reference's own length on the clock
             stall_s / stall_frames: ... or when the index moved less than stall_frames frames in stall_s seconds
           Logged ihg_gate_rate (+ per class), ihg_gate_end_done / _stall / _cap (shares of the episode ends), ihg_gate_end_phase_<class>.
  adapt    (12-22, user: "do whatever you can ... to make [grasp-to-pinch] success rate to 85% and all other categories success rate >=85%")
           member sampling by failure rate instead of uniform inside the class: p(member) ~ prior x (floor + (1 - floor) (1 - s)^power), prior =
           the old draw (class uniform, member uniform in its class), s = the member's own training success (real episodes only; counts decayed
           by `decay` per iteration, + `pseudo` episodes at `prior`). Clips that fail get more worlds, solved ones keep `floor` of their share.
           Logged ihg_adapt_share_<class>; the counts are saved with the curriculum state (b2_latest.json).
           chain {floor, power} (12-22): a backward curriculum over the members that start in the middle of the same clip (labels 'X', 'X@38',
           'X@50', ...: the same clip from later reference frames). A member's weight is also x (floor + (1 - floor) s_next^power), s_next = the
           best training success among the `look` (3) next LATER starts of the same clip (1 for the latest start and for clips without such
           members): the worlds go to the starts just before the part that already works, and move earlier as it grows.
           group [[regex, share], ...] (12-22): the members whose label matches get `share` of their class's prior in total (split evenly),
           the class's other members the rest. Logged ihg_adapt_share_grp<i> (the final share of all worlds).
           cls_boost {class: factor} (12-22): the class's prior x factor (before the failure weighting).
           boost [[regex, factor], ...] (12-22): the members whose label matches get their weight x factor on top (e.g. the six true starts of
           takes 10-15 once the backward curriculum has reached them: the evaluation only uses those). Logged ihg_adapt_share_bst<i>.
  gate.extra (12-22, same request) {match: regex on the reference labels, tol_deg: [lo, hi], tol_mm: [lo, hi]}: for the matching members the
           reference also waits for the pipette's twist about its long axis (cumulative, deg) and for its sideways place (mm, perpendicular to
           the reference's long axis), both as the ERROR to the frame asked next: rate = min(main rate, twist rate, sideways rate), each 1
           below lo and 0 above hi. (Grasp-to-pinch of takes 10-15: the main-motion gate watches the slide only, so the reference ran on while
           the pipette was dragged round with the fingers instead of the fingertips coming round the pipette.)
  stab_mode (12-08, user: "and the contact reward (using volumn one I designed before)") 'always' = w_stab x the volume ratio every step once
           the gate is on (the 12-07 design); 'near' = also x exp(-d^2 / 2 sigma^2) of goalrew rel, so a still grip far from the goal earns
           nothing (with 'always' holding still would collect ~1/3 of a success's return again).
  obs      (12-08) + d (the relative goal distance, 1 at the start) and the start's D / 10 when goalrew mode is rel.
  style_still_zero (12-08, same request) AMP reward minus the reward D gives a perfectly still window (all-zero motion features) of the same
           skill, clamped at 0: a still hand earns no style reward.
  classes  default ax_s / ax_l (|mm| below / above ax_split_mm), ro_s / ro_l (ro_split_deg), flip. ax_sign_split (12-08): ax_pos (the demo's
           slide direction) / ax_neg (against it), by the goal value's sign. ax_dir_split (12-07, single-motion runs):
           the axial classes by the pipette's WORLD direction instead: ax_up (rises > ax_dir_mm, against gravity) / ax_dn (sinks) / ax_lvl
           (in between: the pipette lies ~horizontal); needs dz_world_mm
           in the goals file (make_inhand_goals.py). Logged per class: axial progress = the slide done / the slide asked (end and best).
    style and latent are paid only until the goal is reached (post_reach 'off') (relation within achieve.pos_mm / rot_deg for achieve.steps steps), then the hand
    just holds. dda = action second difference (DexGO r_reg); drop = the env's extras.w.term_fail.
  VOC      gravity compensation (+ light damping) of the pipette, x env.voc_scale (train_tracker's VOC schedule; voc_free_frac worlds never get it).
  obs      (env.x_skill_z slot) goal errors in the current wrist frame (DexGO 3.5 log encoding): wrist vs W0, relation vs Lg, pipette world vs the
           goal world pose, fingers vs the goal fingers; skill one-hot; signed goal size; time fraction; latent distance to mu_c; reached flag.
  curriculum levels of goal classes; promote when every class of the newest level succeeds >= promote over window_its iterations (after
           min_its; forced after max_its). Success = not dropped, relation error at the time-out below min(pos_mm / rot_deg, max(min_mm / min_deg,
           frac x the start's relation error)) (a 5 deg roll goal is already inside a fixed 10 deg tolerance), wrist within wrist_mm / wrist_deg.
           "Reached" (style / latent off) uses the same goal-relative test (achieve) for achieve.steps steps."""
import json, math, sys
from pathlib import Path
import numpy as np, torch, torch.nn as nn

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT/'tracker'))
import tracker_env as TE

CLASSES = ['ax_s', 'ax_l', 'ro_s', 'ro_l', 'flip']; SKILL_OF = {'ax_s': 'vertical', 'ax_l': 'vertical', 'ro_s': 'rotate', 'ro_l': 'rotate', 'flip': 'flip',
                                                        'ax_up': 'vertical', 'ax_dn': 'vertical', 'ax_lvl': 'vertical', 'ax_pos': 'vertical', 'ax_neg': 'vertical'}
SKILLS = ['vertical', 'rotate', 'flip']   # conditional-AMP one-hot order
SK8 = ['up', 'down', 'cw', 'ccw', 'ungrasp', 'regrasp', 'flip_out', 'flip_in']
RELP = ['pos', 'rot', 'cgraph', 'fingers']   # (12-08) goalrew rel parts   # (12-08) skills8: the eight direction categories (skills/label_skill8.py)


def goal_classes(Gz, C):
    """goal class per goal + the class names (logs / levels / sigma0; the name fixes the skill, SKILL_OF)"""
    kind, val = np.asarray(Gz['kind']), np.asarray(Gz['value'], float); ro = np.where(np.abs(val) < float(C.get('ro_split_deg', 15.)), 0, 1)
    if C.get('goal_cls'):   # (12-17) one class per motion category, from the goals file (video_family.py --cls); names in the order of levels, + flip
        cn = [str(x) for x in Gz['cls']]; names = [c for L in C['levels'] for c in L if c != 'flip']+['flip']
        assert set(cn) <= set(names), 'goal classes missing from ihg.levels'; return np.array([names.index(c) for c in cn]), names
    if C.get('ax_sign_split'):   # (12-08) by the slide's sign: ax_pos = the demo direction (the fist towards the pipette's +z), ax_neg = against it
        ax = np.where(val > 0, 0, 1); names = ['ax_pos', 'ax_neg', 'ro_s', 'ro_l', 'flip']
    elif C.get('ax_dir_split'):   # pipette origin height change at the start > +ax_dir_mm up, < -ax_dir_mm down, else level (pipette ~horizontal)
        dz, t = np.asarray(Gz['dz_world_mm']), float(C.get('ax_dir_mm', 10.)); ax = np.where(dz > t, 0, np.where(dz < -t, 1, 2)); names = ['ax_up', 'ax_dn', 'ax_lvl', 'ro_s', 'ro_l', 'flip']
    else: ax = np.where(np.abs(val) < float(C.get('ax_split_mm', 10.)), 0, 1); names = list(CLASSES)
    na = len(names)-3; return np.where(kind == 2, na+2, np.where(kind == 0, ax, na+ro)), names


DEF = dict(starts='skills/data/skill_starts_hp.npz', goals='skills/data/inhand_goals.npz', encoder='skills/runs/sl4_rel_final/model.pt',
           series='skills/data/skill4_series_50hz.npz', horizon_s=8., ax_split_mm=10., ro_split_deg=15., ax_dir_split=False, ax_dir_mm=10., goal_cls=False,
           levels=[['ax_s', 'ro_s'], ['ax_l', 'ro_l'], ['flip']], promote=.4, window_its=10, min_its=50, max_its=1500, start_level=0,
           w_kernel=60., w_dda=.2, w_style=20., w_lat=20., w_touch=0., lat_margin=2.5, lat_sigma2=4., amp_k=[1, 2, 4, 8], time_dilate=1., amp_aug=0.,
           gate=None, adapt=None, post_reach='off', tips=None, tips_off_hook=False, w_stab=0., stab_ref=None, stab_floor=2., stab_on_succ=.3, stab_ramp_its=300, stab_K=14, ref_mode='track', w_goal=0., goalrew=None, amp_obj=None, style_still_zero=False, skills8=None, ref_pad_s=0., stab_mode='always', spec=None,
           achieve=dict(pos_mm=6., rot_deg=10., frac=.35, min_mm=2., min_deg=3., steps=10), success=dict(pos_mm=6., rot_deg=10., frac=.35, min_mm=2., min_deg=3., wrist_mm=15., wrist_deg=15.),
           dexgo=dict(s_p=.01, s_pc=.005, s_r_deg=10., kappa_p=5., kappa_r=1.5, dq_deg=8., sq_deg=15., sigma0=dict(ax_s=3., ax_l=6., ro_s=2.5, ro_l=5., flip=25.), sigma_min=.5, anneal=.8, eta=.4, eta_up=.05,
                      hold_steps=5, window=400),
           disc=dict(hidden=[512, 256], lr=1e-4, gp=10., wd=1e-4, logit_reg=.05, updates=2, batch=4096, buffer=262144, demo_noise=.05, reward_max=1.5),
           voc_kd=5.)
SP1 = math.log1p(math.e)
# (12-08) goalrew defaults = the original final-goal reward of the p01 L4 line (rl/vega_extras.py extras.goal, kin_p01L4agMCEAJsctRhf_left_g3):
# its parts / mixture-kernel sigmas, minus 'upright' (the in-hand goals are not upright) and the lift gate (the pipette starts in the hand)
GR_DEF = dict(parts=dict(inhand=2., wrist=1., cgraph=8., imesh=4., touch=3.), held_dist_m=.14, inhand_pos_sigma_mm=[10., 30., 100.], inhand_rot_sigma_deg=[10., 30.],
              wrist_pos_sigma_mm=[20., 60.], wrist_rot_sigma_deg=[15., 45.], cgraph_pos_sigma_mm=[10., 30., 100.], cgraph_rot_sigma_deg=[15., 45., 120.],
              imesh_kappa=30., imesh_n_obj=50, imesh_sigma_mm=[3., 10., 30.], mode='abs',
              rel=dict(parts=dict(pos=1., rot=1., cgraph=1., fingers=1.), units=dict(pos_mm=5., rot_deg=10., cgraph_mm=5., fingers_rad=.1), parts_by_cat={},
                       d0_min=1., sigma=.25, w_near=60., w_prog=3000., d_cap=3., contact_mult=True, match_palm=False, wrist_mm=10., wrist_deg=10., w_wrist=10., cap=4.))


def _ang(A, B): return torch.arccos((((A*B).sum((-1, -2))-1)/2).clamp(-1, 1))


def _enc(x, d0, dmax):   # DexGO eq. 5 on (n, k) vectors
    n = x.norm(dim=-1, keepdim=True).clamp(min=1e-9); return x/n*torch.log1p(n.clamp(max=dmax)/d0)/math.log1p(dmax/d0)


def rel_motion(pa, Ra, pb, Rb):
    """(12-07, amp_obj) pipette motion relative to the hand from a to b (pipette in the wrist frame: positions (..., 3) m, rotations (..., 3, 3)),
    in the pipette's frame at a: [axial slide mm (signed, +z = towards the plunger), lateral shift mm, swing of the long axis deg]"""
    RaT = Ra.transpose(-1, -2); t = (RaT@(pb-pa)[..., None])[..., 0]*1e3; c = (Ra[..., :, 2]*Rb[..., :, 2]).sum(-1)
    return torch.stack([t[..., 2], t[..., :2].norm(dim=-1), torch.rad2deg(torch.arccos(c.clamp(-1., 1.)))], -1)


class InHandGoal:
    def __init__(self, env, cfg, ws=1):
        self.env = env; C = {**DEF, **cfg}
        for k in ('dexgo', 'disc', 'achieve', 'success'): C[k] = {**DEF[k], **(cfg.get(k) or {})}
        self.cfg = C; dev = env.device; self.dev = dev; self.ws = ws; N = env.num_envs
        P = lambda x: (Path(x) if Path(x).is_absolute() else ROOT/x)
        acts = env.action_names; self.act = torch.as_tensor([i for i, n in enumerate(acts) if n.startswith(('R_arm', 'r_'))], device=dev)
        # ---- starts + goals
        S = np.load(P(C['starts']), allow_pickle=True); self.sq = torch.as_tensor(S['qpos'], dtype=torch.float32, device=dev); self.scmd = torch.as_tensor(S['cmd'], dtype=torch.float32, device=dev)
        Gz = np.load(P(C['goals'])); gi = json.loads(str(Gz['info'])); fn = gi['finger_names']
        fi = [acts.index(n) for n in fn]; self.fq = env.aq[torch.as_tensor(fi, device=dev)]   # qpos address of the 20 fingers (goal order)
        self.gj = torch.as_tensor(Gz['j'], device=dev).long(); self.gL = torch.as_tensor(Gz['L'], dtype=torch.float32, device=dev); self.gq = torch.as_tensor(Gz['q'], dtype=torch.float32, device=dev)
        kind, val = np.asarray(Gz['kind']), np.asarray(Gz['value'], float); cl, self.CN = goal_classes(Gz, C); CN = self.CN
        self.gcls = torch.as_tensor(cl, device=dev).long(); self.gval = torch.as_tensor(np.where(kind == 0, val/30., np.where(kind == 1, val/45., 1.)), dtype=torch.float32, device=dev)
        self.members = [torch.as_tensor(np.flatnonzero(cl == c), device=dev) for c in range(len(CN))]
        gz = -(self.gL[:, :3, 2]*self.gL[:, :3, 3]).sum(-1); self.gz = torch.where(torch.as_tensor(kind == 0, device=dev), gz, torch.nan)   # wrist origin's pipette-z in the goal (axial progress)
        self.skill_of_cls = torch.as_tensor([SKILLS.index(SKILL_OF.get(c, 'rotate' if c.startswith('rot') else 'vertical')) for c in CN], device=dev); self.c_flip = CN.index('flip')
        # (12-08) skills8: eight AMP categories by direction; each world's category comes from its start -> goal motion (_state, first state)
        self.sk8 = bool(C.get('skills8')); self.SK = SK8 if self.sk8 else SKILLS; self.nsk = len(self.SK); self.gkind = torch.as_tensor(kind, device=dev).long()
        # (12-11, user: "a separate training adding AMP with relative motion of hand joint plus hand joint velocity" on the video regrasp reference)
        # skill8_force: every world's AMP category is this skills8 name (e.g. 'regrasp') instead of the one derived from its start -> goal motion
        self.sk8_force = C.get('skill8_force'); assert self.sk8_force is None or (self.sk8 and self.sk8_force in SK8), 'skill8_force needs skills8 and a SK8 name'
        self.skw = torch.zeros(N, dtype=torch.long, device=dev)
        self.gflip = torch.as_tensor(np.asarray(Gz['flip_dir']) if 'flip_dir' in Gz.files else np.ones(len(kind)), device=dev)   # flip goals: +1 out / -1 in
        if self.sk8:
            Lz = np.load(P(C['skills8'])); assert [str(x) for x in Lz['names']] == SK8, Lz['names']; self.lab8 = torch.as_tensor(np.asarray(Lz['lab']).astype(np.int64), device=dev); self.sk8_meta = json.loads(str(Lz['meta']))
            self.sk8_hand = self.sk8_meta.get('convention', 'pipette') == 'hand'   # (12-09) up / down named by the hand's motion (labels file's convention; old files = pipette)
            assert not float(C['w_lat']), 'skills8: the latent reward knows only the four take kinds (set w_lat 0)'
        self.levels = [[CN.index(c) for c in L] for L in C['levels']]; self.level = int(C['start_level']); self.its_at_level = 0; self.win = []
        # ---- latent encoder (frozen) + its skill centres
        import skill_latent4 as SL
        ck = torch.load(P(C['encoder']), map_location=dev, weights_only=False); A0 = ck['args']; assert A0.get('finger_rel'), 'use a --finger-rel encoder (robot posture != glove posture)'
        import argparse; net = SL.make_net(argparse.Namespace(**A0)).to(dev); net.load_state_dict(ck['net']); net.eval(); [p.requires_grad_(False) for p in net.parameters()]
        self.E = net.E; self.emu, self.esd = ck['mu'].to(dev), ck['sd'].to(dev); self.H = int(A0['H']); self.WR = SL.WR
        Pm = ck['protos'].to(dev); self.mu_skill = torch.stack([Pm[SL.KINDS.index(s)] for s in SKILLS]) if not self.sk8 else torch.zeros(self.nsk, Pm.shape[1], device=dev)   # (3, d)
        # time_dilate (12-06, ihg3): the glove demos move the fingers faster than the policy can (60-76 % of demo steps have a joint moving more than
        # the 0.05 rad/step finger action delta), so the policy's motion is compared with the demos played time_dilate x slower: its style
        # features look k x time_dilate steps back and its latent window spans time_dilate x 0.5 s (the demo side is unchanged).
        dil = float(C['time_dilate']); self.dil = dil
        span = (self.H-1)/30./.02*dil; self.hb = torch.as_tensor([span*(self.H-1-i)/(self.H-1) for i in range(self.H)], device=dev)   # steps back of each 30 Hz frame
        ks = [int(k) for k in C['amp_k']]; self.ampk = ks; self.ampk_pol = [k*dil for k in ks]; self.K = max(int(math.ceil(span))+2, int(math.ceil(max(self.ampk_pol)))+2)
        # ---- conditional AMP demos: finger-motion windows of each skill's glove takes (50 Hz series, all speeds)
        Z = np.load(P(C['series'])); q = torch.as_tensor(Z['q'], dtype=torch.float32, device=dev); st, ln, kd = Z['starts'], Z['lens'], Z['kind']
        AO = C.get('amp_obj'); self.ko = None; self.nfing = 20*len(ks)
        # (12-10, user: "do an AMP version but using relative finger joint angle and velocity as the observation of AMP") amp_vel: the finger part =
        # the relative angles q_t - q_t-k (amp_k) + the 20 finger joint VELOCITIES (rad/s; demos: central difference of the 50 Hz series within
        # each take; policy: the simulator's joint velocity x time_dilate). amp_aug shrinks both (a smaller motion of the same timing is slower).
        self.amp_vel = bool(C.get('amp_vel'))
        if self.amp_vel:
            self.nfing += 20; qd_np = np.zeros(Z['q'].shape, np.float32)
            for s0_, n_ in zip(st, ln):
                if int(n_) >= 2: qd_np[int(s0_):int(s0_)+int(n_)] = np.gradient(Z['q'][int(s0_):int(s0_)+int(n_)].astype(np.float64), axis=0)*50.
            qd = torch.as_tensor(qd_np, device=dev); fi_v = [acts.index(n) for n in fn]; self.fv = env.av[torch.as_tensor(fi_v, device=dev)]   # qvel address of the 20 fingers
        assert not self.sk8 or len(self.lab8) == len(q), 'skills8 labels do not match the series (label_skill8.py on THIS series)'
        if AO:   # (12-07) + the pipette's motion relative to the hand over amp_obj.k steps (rel_motion); demo windows with a usable pose throughout
            assert 'oL' in Z.files, 'amp_obj needs a series with the pipette relation (build_skill4_data.py --object)'
            self.ko = [int(k) for k in (AO.get('k') if isinstance(AO, dict) else None) or [8, 16, 32]]
            oL = torch.as_tensor(Z['oL'], dtype=torch.float32, device=dev); om = torch.as_tensor(Z['om'], device=dev); bad_c = torch.cumsum((~om).long(), 0)
        m0 = max(ks+(self.ko or []))
        feats, labs = [], []
        for s0, n, k_ in zip(st, ln, kd):
            if (k_ not in SKILLS and not self.sk8) or n <= m0+1: continue
            t = torch.arange(int(s0)+m0, int(s0)+int(n), device=dev); ff = torch.cat([q[t]-q[t-k] for k in ks]+([qd[t]] if self.amp_vel else []), 1)
            if self.ko:
                i0 = t-m0-1; prev = torch.where(i0 >= 0, bad_c[i0.clamp(min=0)], torch.zeros_like(t)); ok = (bad_c[t]-prev) == 0   # every frame of [t - m0, t] usable
                ff = torch.cat([ff]+[rel_motion(oL[t-k, :3, 3], oL[t-k, :3, :3], oL[t, :3, 3], oL[t, :3, :3]) for k in self.ko], 1)[ok]; t = t[ok]
                if not len(t): continue
            if self.sk8:   # (12-08) the frame's direction category (label_skill8.py; -1 = no clear motion -> not a demo)
                lb = self.lab8[t]; keep = lb >= 0; ff, lb = ff[keep], lb[keep]
                if not len(lb): continue
                feats.append(ff); labs.append(lb); continue
            feats.append(ff); labs.append(torch.full((len(t),), SKILLS.index(k_), device=dev))
        f = torch.cat(feats); lab = torch.cat(labs); self.fmu = f.mean(0); self.fsd = f.std(0).clamp(min=1e-3)
        self.demo = torch.cat([self._fn(f), nn.functional.one_hot(lab, self.nsk).float()], 1); self.demo_lab = lab
        self.demo_idx = [torch.nonzero(lab == c)[:, 0] for c in range(self.nsk)]
        miss = [s_ for s_, i_ in zip(self.SK, self.demo_idx) if not len(i_)]; assert not miss, f'AMP skills without demo windows: {miss}'
        # amp_aug (12-06, ihg5): the robot's finger motion is 4-6x smaller than the glove demos' (0.5 s windows: summed joint range 1-2.7 vs 6.5-9.3 rad),
        # so the discriminator sees each demo window shrunk by a log-uniform factor in [amp_aug, 1]: the same motion pattern, smaller and slower
        self.amp_lo = float(C['amp_aug']); self.demo_raw = f if self.amp_lo > 0 else None
        Dc = C['disc']; F = self.demo.shape[1]; L_ = []; i_ = F
        for h in Dc['hidden']: L_ += [nn.Linear(i_, h), nn.ReLU()]; i_ = h
        self.out = nn.Linear(i_, 1); self.D = nn.Sequential(*L_, self.out).to(dev)
        self.opt = torch.optim.Adam([{'params': [p for p in self.D.parameters() if p is not self.out.weight and p is not self.out.bias], 'weight_decay': float(Dc['wd'])},
                                     {'params': [self.out.weight, self.out.bias]}], lr=float(Dc['lr']))
        self.buf = torch.zeros(int(Dc['buffer']), F, device=dev); self.bn = 0; self.bp = 0
        # ---- (12-22) adapt: member sampling by failure rate (see the header); mw = the sampling probabilities (G,), shared with the world model's env
        self.adapt = None; self.mw = None
        if C.get('adapt'):
            self.adapt = {**dict(floor=.2, power=1., decay=.9, prior=.5, pseudo=2.), **C['adapt']}; G_ = len(cl)
            self.aN = torch.zeros(G_, device=dev); self.aK = torch.zeros(G_, device=dev); self.a_it = torch.zeros(G_, 2, device=dev); self.mw = torch.zeros(G_, device=dev)
            self.a_next = None; self.a_grp = []; self.a_boost = torch.ones(G_, device=dev)
            for nm_, f_ in (self.adapt.get('cls_boost') or {}).items(): self.a_boost[self.members[CN.index(nm_)]] = float(f_)   # (12-22) a class's prior x f
            self._adapt_w()   # chain / group tables: _adapt_tables(), once the reference labels are loaded
        # ---- per-world state
        self.g = torch.zeros(N, dtype=torch.long, device=dev); self.W0 = torch.eye(4, device=dev).repeat(N, 1, 1); self.need = torch.ones(N, dtype=torch.bool, device=dev); self.e0 = torch.ones(N, 2, device=dev)
        self.hist = torch.zeros(N, self.K, 20, device=dev); self.hp = torch.zeros(N, dtype=torch.long, device=dev)
        if self.ko:   # (12-07) amp_obj: ring of the pipette in the wrist frame (position 3 + rotation 9), refilled with the current pose after a reset
            self.ko_pol = [k*dil for k in self.ko]; self.KO = int(math.ceil(max(self.ko_pol)))+2
            self.ohist = torch.zeros(N, self.KO, 12, device=dev); self.ohp = torch.zeros(N, dtype=torch.long, device=dev); self.ofill = torch.ones(N, dtype=torch.bool, device=dev)
        self.run = torch.zeros(N, dtype=torch.long, device=dev); self.reached = torch.zeros(N, dtype=torch.bool, device=dev)
        self.krun = torch.zeros(N, dtype=torch.long, device=dev); self.kach = torch.zeros(N, dtype=torch.bool, device=dev)
        self.a1 = torch.zeros(N, len(self.act), device=dev); self.a2 = torch.zeros(N, len(self.act), device=dev)
        self.last = torch.zeros(N, 6, device=dev); self.wmax = torch.zeros(N, device=dev); self.lat_d2 = torch.zeros(N, device=dev)
        s0 = C['dexgo']['sigma0']; self.sig0 = torch.as_tensor([float(s0.get(c, max(s0.values()))) if isinstance(s0, dict) else float(s0) for c in CN], device=dev); self.sig = self.sig0.clone(); self.an = torch.zeros(len(CN), 2, device=dev); self.an_it = torch.zeros(len(CN), 2, device=dev)
        self.cst = torch.zeros(len(CN), 13, device=dev); self.st = {}
        self.z0 = torch.zeros(N, device=dev); self.prog = torch.zeros(N, device=dev); self.pmax = torch.zeros(N, device=dev)
        self.gen = torch.Generator(device=dev); self.gen.manual_seed(int(env.cfg.get('seed', 0)) if isinstance(env.cfg, dict) else 0)
        self.tw = None
        # ---- link contact slots (palm + 5 distal): logged at the episode end
        nm = list(getattr(env, 'x_link_names', []) or []); want = ['right_wrist', 'right_thumb_distal', 'right_index_finger_distal', 'right_middle_finger_distal', 'right_ring_finger_distal', 'right_pinky_distal']
        self.cl_ids = torch.as_tensor([nm.index(w) for w in want], device=dev) if all(w in nm for w in want) else None
        # ---- (12-07, user: "the rule of all fingertips in contact with the pipette should apply for all start and final pose in the training")
        # tips = {success, w_hold, palm}: success also needs all 5 distal links (+ the palm when palm) in contact with the pipette at the end;
        # w_hold x the share of them in contact, paid in the final-pose phase only (ref mode: the hold after the reference motion; else after
        # the goal is reached). Needs the contact slots (cl_ids).
        self.tips = None
        # (12-10, user: "when we ask all fingertips to make contact with the pipette, we mean ... they can contact with the hook, but they should also
        # every finger tip in contact with the body or the plunger of the pipette, not including the hook") tips_off_hook: the 5 distal links'
        # contact slots ignore their contacts on the hook (right_object_26..35), for the tips success / hold, the touch and contact-match terms;
        # the contact-volume points (w_stab) still use every contact
        self.tipx = None
        if C.get('tips_off_hook'):
            mm = env.mjm; Lm = torch.zeros(len(nm), dtype=torch.bool, device=dev); Gm = torch.zeros(mm.ngeom, dtype=torch.bool, device=dev)
            for w_ in want[1:]: Lm[nm.index(w_)] = True
            old_ = {'right_object_%d' % i_ for i_ in range(26, 36)}; hk_ = [g_ for g_ in range(mm.ngeom) if mm.geom(g_).name in old_]
            if not hk_: hk_ = [g_ for g_ in range(mm.ngeom) if mm.geom(g_).name.startswith('right_object_') and 'hook' in mm.geom(g_).name]   # (12-14) ONiLAB model: its hook pieces, by name
            assert hk_, 'tips_off_hook: the scene has no hook geoms (right_object_26..35 or right_object_*hook*)'; Gm[torch.as_tensor(hk_, device=dev)] = True
            self.tipx = (Lm, Gm)
        if C.get('tips'):
            self.tips = {'success': True, 'w_hold': 0., 'palm': False, **C['tips']}; assert self.cl_ids is not None, 'tips needs the palm + distal contact slots (task contact_ref)'
            self.cfg['w_tips_hold'] = float(self.tips['w_hold'])   # the trainer's reward accounting weights t_b2_<x> by cfg['w_<x>']
        # ---- (12-07) style / latent after the goal is reached (post_reach): 'off' = 0 (before), 'mean' = the world's own mean over its motion
        # phase (reaching never loses reward, and better style while moving keeps paying), 'full' = 1
        self.rs_acc = torch.zeros(N, device=dev); self.rl_acc = torch.zeros(N, device=dev); self.n_acc = torch.zeros(N, device=dev)
        # ---- (12-07) contact stability (w_stab): grasp-polyhedron volume (skills/contact_volume.py) of the right-hand links' contact points on the
        # pipette vs the goal grip's (stab_ref, per goal, floored at stab_floor cm^3): r = min(1, (V / V_goal)^(1/3)); off until the trained axial /
        # roll classes succeed >= stab_on_succ (window mean), then ramped in over stab_ramp_its iterations
        self.stab_on = False; self.stab_its = 0; self.gV = None
        assert C['stab_mode'] in ('always', 'near') and (C['stab_mode'] != 'near' or (C.get('goalrew') or {}).get('mode') == 'rel'), "stab_mode 'near' needs goalrew mode 'rel'"
        if float(C['w_stab']):
            Zv = np.load(P(C['stab_ref'])); assert len(Zv['V_goal']) == len(Gz['j']), 'stab_ref does not match the goals file'
            self.gV = torch.as_tensor(np.maximum(Zv['V_goal'], float(C['stab_floor'])), dtype=torch.float32, device=dev)
            self.rh = torch.as_tensor(np.flatnonzero(env.x_lside.cpu().numpy() == 0), device=dev)
        # ---- (12-07) ref: ONE human demo window as a time-indexed reference (skills/build_demo_ref.py): every step the active side's base command =
        # the reference command of the frame the step ends at (residual on top), and the kernel's target (relation, fingers) = that frame
        self.ref = None
        if C.get('ref'):
            Rz = np.load(P(C['ref'])); self.ref_act = torch.as_tensor([env.action_names.index(str(x)) for x in Rz['act_names']], device=dev)
            f32 = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=dev)
            self.r_cmd = f32(Rz['cmd']); self.r_L = torch.eye(4, device=dev).repeat(*self.r_cmd.shape[:-1], 1, 1); self.r_L[..., :3, :3] = f32(Rz['LR']); self.r_L[..., :3, 3] = f32(Rz['Lp'])
            self.r_q = f32(Rz['qf']); self.ref_labels = [str(x) for x in Rz['labels']] if 'labels' in Rz.files else None; self.ref_multi = self.r_cmd.dim() == 3; self.ref = int(self.r_cmd.shape[-2]); self.ref_meta = json.loads(str(Rz['meta']))
            # (12-11, user: "also wrist motion is also part of the output") optional wrist motion Wd = W(start)^-1 W(k): the wrist target becomes
            # W0 . Wd[k] (kernel, observation, success) instead of W0; the arm part of cmd carries the motion (build_video_ref.py --wrist video)
            self.r_W = f32(Rz['Wd']) if 'Wd' in Rz.files else None
            if self.adapt is not None and (self.adapt.get('chain') or self.adapt.get('group') or self.adapt.get('boost')): self._adapt_tables()   # (12-22) needs the labels
            # (12-10) motion_frames per goal (G,) (skills/gait_family.py: the gait references differ in length; shorter ones hold their last frame)
            mf = np.asarray(Rz['motion_frames']); self.ref_K = int(mf.max()); self.ref_Kg = torch.as_tensor(mf, device=dev).long() if mf.ndim else None
            # (12-14) ref_len_per_goal: a family of references of different lengths (skills/video_family.py, 'frames' (G,) = each one's own length):
            # a world's episode ends at ITS reference's length (+ ref_pad_s) instead of the longest one's (a 3 s slide next to a 15 s rotation)
            self.ref_Tg = None
            if C.get('ref_len_per_goal'):
                assert mf.ndim and 'frames' in Rz.files, 'ref_len_per_goal needs a reference family with frames (G,)'
                self.ref_Tg = torch.as_tensor(np.asarray(Rz['frames'])+int(round(float(C['ref_pad_s'])/.02)), device=dev).long()
            # (12-08) ref_mode 'ff': the reference is the feed-forward base command only; kernel / observation targets and the reward = each world's own
            # final goal. A multi-goal reference (skills/ref_family.py: cmd (G, T, n)) gives every goal its own command; a single one is shared by all.
            self.ref_ff = C['ref_mode'] in ('ff', 'ff_delta'); assert C['ref_mode'] in ('track', 'ff', 'ff_delta'), C['ref_mode']; self.ref_delta = C['ref_mode'] == 'ff_delta'
            if float(C['ref_pad_s']) > 0:   # (12-08) hold the reference's last frame for ref_pad_s more (a longer episode)
                npad = int(round(float(C['ref_pad_s'])/.02)); pad = lambda x, ax: torch.cat([x, x.narrow(ax, x.shape[ax]-1, 1).repeat_interleave(npad, ax)], ax)
                tc = self.r_cmd.dim()-2; self.r_cmd, self.r_L, self.r_q = pad(self.r_cmd, tc), pad(self.r_L, tc), pad(self.r_q, tc); self.ref = int(self.r_cmd.shape[-2])
                if self.r_W is not None: self.r_W = pad(self.r_W, tc)
            if self.ref_multi: assert len(self.r_cmd) == len(self.gL) and torch.allclose(self.gL, self.r_L[:, -1], atol=1e-4), 'multi-goal ref: goal i must be reference i\'s end (ref_family.py)'
            elif not self.ref_ff: assert len(self.gL) == 1 and torch.allclose(self.gL[0], self.r_L[-1], atol=1e-4), 'ref mode: the goals file must hold the reference end (build_demo_ref.py _goal.npz)'
            if self.ref_multi and isinstance(self.ref_meta, list): self.ref_meta = {'family': len(self.ref_meta), 'values_mm': [m_.get('value_mm') for m_ in self.ref_meta], **{k_: self.ref_meta[0].get(k_) for k_ in ('take', 't0', 't1', 'slow', 'hold_s', 'demo_fingers', 'motion_s', 'frames')}}
            self.ref_meta = dict(self.ref_meta, mode=C['ref_mode'])
        # ---- (12-08, user: "instead of Dexgo kernal reward, let's use back the original final goal reward we previously used") goalrew: rl/vega_extras.py's
        # extras.goal reward (11-25..12-01, the L4 / JsctRhf teachers), per world against ITS goal: weighted mean (parts) of mixture kernels on
        #   inhand  pipette in the wrist frame vs the goal relation (0.5 position + 0.5 rotation)       wrist  wrist vs its start pose W0 (same split)
        #   cgraph  each goal contact point (fixed on its hand link) as a 6D frame in the PIPETTE frame vs the goal's (goal_graph_init at the goal state)
        #   imesh   interaction-mesh Laplacian error (21 hand keypoints + 50 pipette points, Delaunay edges of the goal state; imesh_init)
        #   touch   share of the goal's contact links pressing on the pipette
        # every step, gated by held (pipette within held_dist_m of the wrist); x w_goal (replaces w_kernel)
        self.gr = None
        if C.get('goalrew'):
            gc = {**GR_DEF, **C['goalrew'], 'parts': {**GR_DEF['parts'], **(C['goalrew'].get('parts') or {})}}
            if gc['mode'] == 'rel':   # (12-08) start-relative goal reward: only the contact-graph targets are needed
                rc = {**GR_DEF['rel'], **(C['goalrew'].get('rel') or {})}; rc['parts'] = {**GR_DEF['rel']['parts'], **(rc.get('parts') or {})}
                assert self.tips is None or not float(self.tips['w_hold']), "goalrew rel: tips.w_hold must be 0 (the tips pay inside 'near')"
                assert self.cl_ids is not None, 'goalrew rel: needs the palm + distal contact slots (contact match)'
                rc['units'] = {**GR_DEF['rel']['units'], **(rc.get('units') or {})}; assert not rc['parts_by_cat'] or C.get('skills8'), 'parts_by_cat needs skills8'
                gc = {**gc, 'rel': rc, 'parts': {'cgraph': 1.}}   # the contact graph targets (and the goal contact links) are always needed
                C['w_goal_near'], C['w_goal_prog'], C['w_goal_wrist'] = float(rc['w_near']), float(rc['w_prog']), float(rc['w_wrist'])
                self.gd_prev = torch.zeros(N, device=dev); self.gD0 = torch.ones(N, device=dev); self.gfirst = torch.ones(N, dtype=torch.bool, device=dev)
                self.cmatch_all = torch.zeros(N, dtype=torch.bool, device=dev)
            else: assert gc['mode'] == 'abs', gc['mode']
            self._goal_init(Gz, gc)
            if gc['mode'] == 'rel':   # (12-08) each goal's contact state on the palm + 5 distal slots (the goal state's physics contacts)
                slot = ['right_wrist', 'right_thumb_distal', 'right_index_finger_distal', 'right_middle_finger_distal', 'right_ring_finger_distal', 'right_pinky_distal']
                self.gcmask = torch.as_tensor([[n_ in set(cn) for n_ in slot] for cn in self.gr['cg_names']], device=dev)
                Wp = torch.as_tensor([[float(rc['parts'].get(p_, 0.)) for p_ in RELP]], device=dev)
                if rc['parts_by_cat']: Wp = torch.as_tensor([[float({**rc['parts'], **(rc['parts_by_cat'].get(c_) or {})}.get(p_, 0.)) for p_ in RELP] for c_ in SK8], device=dev)
                self.relw = Wp; self.summary_rel = {'goal_contacts_per_goal': [int(x) for x in self.gcmask.sum(1).tolist()]}
        # ---- env hooks
        T = self.ref if self.ref else int(round(float(C['horizon_s'])/.02)); env.tf_T = torch.full((N,), T, dtype=torch.long, device=dev); env.max_episode_length = T+2; env.tf_ff_base = False
        self._o_obs, self._o_acc = env._observe, env._accumulate
        env._tf_apply = self._tf_apply; env._voc_apply = self._voc; env._observe = self._observe; env._accumulate = self._acc
        if self.ref: self._o_step = env._tf_step; env._tf_step = self._step_ref
        env.x_skill_z = torch.zeros(N, 38+self.nsk+7, device=dev)
        # (12-11) the user's residual-RL spec (skills/ihg_spec.py): wrist-pose action, reference / proprio / object actor obs + privileged critic, PD VOC, rewards
        self.spec = None; self.gate = None
        if C.get('spec') is not None:
            import ihg_spec; self.spec = ihg_spec.Spec(self, C['spec'])
        if C.get('gate') is not None: self._gate_init(C['gate'])   # (12-16) the reference waits for the pipette
        self._tf_apply(torch.arange(N, device=dev)); env._launch(env.g_kin); env.obs = env._observe()
        if self.spec is not None and self.spec.obs: self.spec.observe()
        self.summary = {'starts': int(len(self.sq)), 'goals': {c: int(len(m)) for c, m in zip(CN, self.members)}, 'ref': self.ref_meta if self.ref else None, 'tips': self.tips, 'levels': C['levels'], 'horizon_steps': T,
                        'demo_windows': {s: int(len(i)) for s, i in zip(self.SK, self.demo_idx)}, 'disc_input': int(F), 'amp_vel': self.amp_vel, 'encoder': str(P(C['encoder'])), 'amp_obj_k': self.ko,
                        'obs_extra': int(env.x_skill_z.shape[1]), 'contact_links': self.cl_ids is not None, **getattr(self, 'summary_rel', {})}
        if self.gate is not None: self.summary['gate'] = self.gate_summary
        if C.get('init_disc'):   # (12-08) warm start (with the trainer's init_ckpt): the AMP discriminator + its optimiser of that checkpoint (ihg_model_<steps>.pt)
            self.load_torch(torch.load(P(C['init_disc']), map_location=dev, weights_only=False)); self.summary['init_disc'] = str(C['init_disc'])

    def _fn(self, f): return ((f-self.fmu)/self.fsd).clamp(-10., 10.)

    def _refK(self):   # (12-10) each world's reference motion length (frames); a scalar for a single / equal-length reference
        return self.ref_Kg[self.g] if getattr(self, 'ref_Kg', None) is not None else self.ref_K

    def _skill(self):
        """each world's AMP skill index: skills8 = its direction category (set at its first state), else the goal class's take kind"""
        return self.skw if self.sk8 else self.skill_of_cls[self.gcls[self.g]]

    # ------------------------------------------------------------------ (12-08) goalrew: per-goal targets of the original final-goal reward
    def _goal_init(self, Gz, gc):
        import vega_extras as X
        from types import SimpleNamespace
        e = self.env; dev = self.dev; pw = gc['parts']; Q = np.asarray(Gz['qpos'], np.float64); G = len(Q); per = []
        assert 'upright' not in pw or not float(pw['upright']), 'goalrew: no upright part for in-hand goals'
        for i in range(G):
            ns = SimpleNamespace(mjm=e.mjm, device=dev, x_goal={}); X.goal_graph_init(ns, Q[i])
            if float(pw.get('imesh', 0.)) > 0: X.imesh_init(ns, Q[i], gc)
            per.append(ns.x_goal)
        Lm = max(len(x['cg_ids']) for x in per); gr = {'cfg': gc, 'G': G}
        gr['cg_ids'] = torch.zeros(G, Lm, dtype=torch.long, device=dev); gr['cg_m'] = torch.zeros(G, Lm, device=dev)
        gr['cg_a'] = torch.zeros(G, Lm, 3, device=dev); gr['cg_p'] = torch.zeros(G, Lm, 3, device=dev); gr['cg_R'] = torch.eye(3, device=dev).repeat(G, Lm, 1, 1)
        nm = list(getattr(e, 'x_link_names', []) or []); gr['to_ids'] = torch.zeros(G, Lm, dtype=torch.long, device=dev)
        for i, x in enumerate(per):
            n_ = len(x['cg_ids']); gr['cg_ids'][i, :n_] = x['cg_ids']; gr['cg_m'][i, :n_] = 1.; gr['cg_a'][i, :n_] = x['cg_a']; gr['cg_p'][i, :n_] = x['cg_p']; gr['cg_R'][i, :n_] = x['cg_R']
            if float(pw.get('touch', 0.)) > 0:
                miss = [n for n in x['cg_names'] if n not in nm]; assert not miss, f'goalrew touch: goal contact links without a contact slot {miss}'
                gr['to_ids'][i, :n_] = torch.as_tensor([nm.index(n) for n in x['cg_names']], device=dev)
        gr['cg_names'] = [x['cg_names'] for x in per]
        if float(pw.get('imesh', 0.)) > 0:
            M0 = per[0]['im']
            for x in per[1:]: assert torch.equal(x['im']['kb'], M0['kb']) and torch.allclose(x['im']['obj'], M0['obj']), 'imesh: the vertices must be the same for every goal'
            Em = max(len(x['im']['src']) for x in per); gr['im'] = {'kb': M0['kb'], 'koff': M0['koff'], 'obj': M0['obj'], 'src': torch.zeros(G, Em, dtype=torch.long, device=dev),
                                                                  'dst': torch.zeros(G, Em, dtype=torch.long, device=dev), 'w': torch.zeros(G, Em, device=dev), 'D0': torch.stack([x['im']['D0'] for x in per])}
            for i, x in enumerate(per):
                n_ = len(x['im']['src']); gr['im']['src'][i, :n_] = x['im']['src']; gr['im']['dst'][i, :n_] = x['im']['dst']; gr['im']['w'][i, :n_] = x['im']['w']
        self.gr = gr; self.cfg['w_goal'] = float(self.cfg['w_goal'])
        print('ihg goalrew: %d goals, parts %s, contact links per goal %s' % (G, {k: v for k, v in pw.items() if float(v)}, [len(x) for x in gr['cg_names']]), flush=True)

    def _goal_reward(self, W, O, ep_w, er_w, ep_f, er_f, cur):
        """the original final-goal reward (vega_extras extras.goal) per world against its own goal; returns r in [0, 1] and the part kernels / errors"""
        import vega_extras as X
        e = self.env; gr = self.gr; gc = gr['cfg']; pw = gc['parts']; g = self.g; n = len(g); ar = torch.arange(n, device=self.dev)[:, None]; mk = lambda x, s, u: X.mix_kern(e, x, s, u)
        held = ((O[:, :3, 3]-W[:, :3, 3]).norm(dim=-1) < float(gc['held_dist_m'])).float(); k = {}; info = {}
        k['inhand'] = .5*(mk(ep_f, gc['inhand_pos_sigma_mm'], 1e-3)+mk(er_f, gc['inhand_rot_sigma_deg'], math.pi/180.))
        k['wrist'] = .5*(mk(ep_w, gc['wrist_pos_sigma_mm'], 1e-3)+mk(er_w, gc['wrist_rot_sigma_deg'], math.pi/180.))
        if float(pw.get('cgraph', 0.)) > 0:
            ecp, ecr, msk = self._cg_err(O)
            kc = .5*(mk(ecp, gc['cgraph_pos_sigma_mm'], 1e-3)+mk(ecr, gc['cgraph_rot_sigma_deg'], math.pi/180.)); den = msk.sum(1).clamp(min=1.)
            k['cgraph'] = (kc*msk).sum(1)/den; info['cg_mm'] = (ecp*msk).sum(1)/den*1e3
        if float(pw.get('imesh', 0.)) > 0:
            M = gr['im']; kw = e.xpos[:, M['kb']]+(e.xmat[:, M['kb']]@M['koff'][None, :, :, None])[..., 0]
            ko = (O[:, None, :3, :3].transpose(-1, -2)@(kw-O[:, None, :3, 3])[..., None])[..., 0]; V = torch.cat([ko, M['obj'][None].expand(n, -1, -1)], 1)
            src, dst = M['src'][g], M['dst'][g]; ix = lambda t: t[..., None].expand(-1, -1, 3)
            D = torch.zeros_like(V).scatter_add_(1, ix(src), M['w'][g][..., None]*(V.gather(1, ix(src))-V.gather(1, ix(dst))))
            eim = ((D-M['D0'][g])**2).sum(-1).mean(1).sqrt(); k['imesh'] = mk(eim, gc['imesh_sigma_mm'], 1e-3); info['im_mm'] = eim*1e3
        if float(pw.get('touch', 0.)) > 0:
            msk = gr['cg_m'][g]; on = cur.gather(1, gr['to_ids'][g]).float(); k['touch'] = (on*msk).sum(1)/msk.sum(1).clamp(min=1.)
        ws = {p_: float(pw.get(p_, 0.)) for p_ in k}; r = sum(ws[p_]*k[p_] for p_ in k)/max(sum(ws.values()), 1e-6)
        return r*held, k, info

    def _cg_err(self, O):
        """each goal contact point (fixed on its hand link) vs the goal's, in the PIPETTE frame: position (m) / rotation (rad) errors (N, L), mask"""
        import vega_extras as X
        e = self.env; gr = self.gr; g = self.g; ar = torch.arange(len(g), device=self.dev)[:, None]
        ids = gr['cg_ids'][g]; msk = gr['cg_m'][g]; Ro = O[:, None, :3, :3]; lp = e.xpos[ar, ids]; lR = e.xmat[ar, ids]
        aw = lp+(lR@gr['cg_a'][g][..., None])[..., 0]; pa = (Ro.transpose(-1, -2)@(aw-O[:, None, :3, 3])[..., None])[..., 0]; Ra = Ro.transpose(-1, -2)@lR
        return (pa-gr['cg_p'][g]).norm(dim=-1), X.rot_angle_nd(Ra, gr['cg_R'][g]), msk

    def _goal_reward_rel(self, W, O, ep_w, er_w, ep_f, er_f, cur):
        """(12-08) goalrew mode 'rel' (GR_DEF['rel']): near / prog / wrist penalty; the goal distance relative to this episode's start (d = 1 there
        for every goal type), parts pos / rot / cgraph / fingers, near x the contact match to the goal grip"""
        gc = self.gr['cfg']; rc = gc['rel']; un = rc['units']; g = self.g
        held = ((O[:, :3, 3]-W[:, :3, 3]).norm(dim=-1) < float(gc['held_dist_m'])).float()
        ecp, _, msk = self._cg_err(O); cg = (ecp*msk).sum(1)/msk.sum(1).clamp(min=1.)
        fe = (self.env.qpos[:, self.fq]-self.gq[g]).pow(2).mean(1).sqrt()
        u = torch.stack([ep_f*1e3/float(un['pos_mm']), torch.rad2deg(er_f)/float(un['rot_deg']), cg*1e3/float(un['cgraph_mm']), fe/float(un['fingers_rad'])], 1)
        Wp = self.relw[self.skw] if len(self.relw) > 1 else self.relw.expand(len(g), -1); D = (Wp*u).sum(1)/Wp.sum(1).clamp(min=1e-6)
        f = self.gfirst
        if bool(f.any()): self.gD0[f] = D[f].clamp(min=float(rc['d0_min']))
        d = D/self.gD0; dc = d.clamp(max=float(rc['d_cap']))
        if bool(f.any()): self.gd_prev[f] = dc[f]; self.gfirst[f] = False   # the first state of the episode: no progress yet
        prog = (self.gd_prev-dc)*held; self.gd_prev = dc.clone()
        on = cur[:, self.cl_ids]; eq = on == self.gcmask[g]
        if not rc['match_palm']: eq = eq[:, 1:]
        match = eq.float().mean(1); self.cmatch_all = eq.all(1)
        near = torch.exp(-d**2/(2*float(rc['sigma'])**2))*held
        if rc['contact_mult']: near = near*match
        cap = float(rc['cap']); pen = ((ep_w*1e3/float(rc['wrist_mm']))**2).clamp(max=cap)+((torch.rad2deg(er_w)/float(rc['wrist_deg']))**2).clamp(max=cap)
        return near, prog, pen, {'d': d, 'match': match, **{'u_'+p_: u[:, i_] for i_, p_ in enumerate(RELP)}}

    # ------------------------------------------------------------------ env hooks
    def _adapt_tables(self):
        """(12-22) adapt.chain / adapt.group: per member the member with the next later start of the same clip, and the label groups"""
        import re as re_
        AD = self.adapt; G_ = len(self.mw); lab_ = [str(x) for x in (self.ref_labels or [])]; assert len(lab_) == G_, 'adapt.chain / group need a reference family with labels'
        if AD.get('chain'):   # the member with the next later start of the same clip (-1 = none: the factor is 1)
            ch_ = {}
            for i_, l_ in enumerate(lab_):
                if not l_.endswith('+'): ch_.setdefault(l_.split('@')[0], []).append((int(l_.split('@')[1]) if '@' in l_ else 0, i_))
            AD['chain'] = {**dict(floor=.25, power=.5, look=3), **AD['chain']}; nl_ = int(AD['chain']['look'])
            nx_ = torch.full((G_, nl_), -1, dtype=torch.long, device=self.dev)   # the next `look` later starts (a start in the middle of a fast phase may never work: look past it)
            for v_ in ch_.values():
                v_ = [i_ for _, i_ in sorted(v_)]
                for n_, i0_ in enumerate(v_):
                    for j_, i1_ in enumerate(v_[n_+1:n_+1+nl_]): nx_[i0_, j_] = i1_
            self.a_next = nx_
        for rx_, sh_ in (AD.get('group') or []):
            m_ = torch.as_tensor([bool(re_.search(rx_, l_)) for l_ in lab_], device=self.dev); assert bool(m_.any()), f'adapt.group: nothing matches {rx_}'; self.a_grp.append((m_, float(sh_)))
        self.a_bst = []
        for rx_, f_ in (AD.get('boost') or []):   # (12-22) members whose label matches: weight x f, on top of cls_boost (called once: _adapt_tables runs at construction only)
            m_ = torch.as_tensor([bool(re_.search(rx_, l_)) for l_ in lab_], device=self.dev); assert bool(m_.any()), f'adapt.boost: nothing matches {rx_}'; self.a_boost[m_] *= float(f_); self.a_bst.append(m_)
        self._adapt_w()

    def _adapt_w(self):
        """(12-22) the member sampling probabilities from the decayed success counts"""
        AD = self.adapt; allowed = sorted({c for L in self.levels[:self.level+1] for c in L if len(self.members[c])}); pr = torch.zeros_like(self.mw)
        for c in allowed: pr[self.members[c]] = 1./(len(allowed)*len(self.members[c]))
        for m_, sh_ in getattr(self, 'a_grp', []):   # (12-22) a label group's fixed share of its class's prior
            for c in allowed:
                ii = self.members[c]; mm = m_[ii]
                if bool(mm.any()) and not bool(mm.all()): tot = pr[ii].sum(); pr[ii[mm]] = tot*sh_/int(mm.sum()); pr[ii[~mm]] = tot*(1.-sh_)/int((~mm).sum())
        s = (self.aK+float(AD['pseudo'])*float(AD['prior']))/(self.aN+float(AD['pseudo'])); fl = float(AD['floor'])
        w = pr*self.a_boost*(fl+(1.-fl)*(1.-s).clamp(0., 1.)**float(AD['power']))
        if getattr(self, 'a_next', None) is not None:   # (12-22) backward curriculum along the mid-reference starts of a clip
            CH = AD['chain']; has = self.a_next[:, 0] >= 0; sn = torch.where(self.a_next >= 0, s[self.a_next.clamp(min=0)], torch.zeros_like(s)[:, None]).amax(1)
            sn = torch.where(has, sn, torch.ones_like(s)).clamp(0., 1.)   # the best of the next later starts; 1 for the latest start and for clips without such members
            w = w*(float(CH['floor'])+(1.-float(CH['floor']))*sn**float(CH['power']))
        self.mw.copy_(w/w.sum()); self.a_s = s

    def _sample(self, n):
        if self.mw is not None: return torch.multinomial(self.mw, n, replacement=True, generator=self.gen)
        allowed = sorted({c for L in self.levels[:self.level+1] for c in L if len(self.members[c])})
        ci = torch.as_tensor(allowed, device=self.dev)[torch.randint(len(allowed), (n,), device=self.dev, generator=self.gen)]; out = torch.empty(n, dtype=torch.long, device=self.dev)
        for c in allowed:
            s = ci == c
            if bool(s.any()): M = self.members[c]; out[s] = M[torch.randint(len(M), (int(s.sum()),), device=self.dev, generator=self.gen)]
        return out

    def _tf_apply(self, ids):
        e = self.env; e.tf_base[ids] = e.tf_cmd0; e.tf_racc[ids] = 0.
        if not len(ids): return
        g = self._sample(len(ids)) if getattr(self, 'fixed', None) is None else self.fixed[ids]   # fixed: (N,) goal per world (evaluation)
        self.g[ids] = g; j = self.gj[g]
        if getattr(self, 'ref_Tg', None) is not None: e.tf_T[ids] = self.ref_Tg[g]   # (12-14) the episode length of this world's own reference
        if getattr(self, 'gate', None) is not None: self._gate_reset(ids)
        b = e.tf_base[ids]; b[:, self.act] = self.scmd[j][:, self.act]; e.tf_base[ids] = b
        e.qpos[ids] = self.sq[j]; e.qvel[ids] = 0.; e.ctrl[ids] = e.tf_base[ids].clamp(e.lo, e.hi); z = torch.zeros(len(ids), e.nu, device=self.dev)
        e.x_af[ids] = z; e.prev[ids] = z; e.prev2[ids] = z; e.res[ids] = z; e.prev_a[ids] = 0.
        e.x_rlast[ids] = z; e.x_rprev[ids] = z
        ca = e.ctrl[ids][:, e.x_arm]; e.x_prev_arm[ids] = ca; e.x_tick[ids] = ca; e.x_tickq[ids] = ca
        if getattr(e, 'x_q1', None) is not None:
            e.x_q1[ids] = e.qpos[ids][:, e.aq]; e.x_q2[ids] = e.x_q1[ids]
            if getattr(e, 'x_q3', None) is not None: e.x_q3[ids] = e.x_q1[ids]
        L = getattr(e, 'x_lag', None)
        if L is not None: L['buf'][:, ids] = ca[None]; L['y'][ids] = ca
        if getattr(e, 'x_prev_fing', None) is not None: e.x_prev_fing[ids] = e.ctrl[ids][:, e.finger_mask]
        self.need[ids] = True; self.run[ids] = 0; self.reached[ids] = False; self.krun[ids] = 0; self.kach[ids] = False
        self.a1[ids] = 0.; self.a2[ids] = 0.; self.wmax[ids] = 0.; self.prog[ids] = 0.; self.pmax[ids] = 0.; self.rs_acc[ids] = 0.; self.rl_acc[ids] = 0.; self.n_acc[ids] = 0.
        self.hist[ids] = self.sq[j][:, self.fq][:, None]; self.hp[ids] = 0
        if self.ko: self.ofill[ids] = True
        if getattr(self, 'gfirst', None) is not None: self.gfirst[ids] = True
        if getattr(self, 'spec', None) is not None: self.spec.reset(ids)

    def _voc(self):
        e = self.env
        if getattr(self, 'spec', None) is not None and self.spec.cfg['voc'] == 'pd': return self.spec.voc()
        if not bool((e.voc_scale > 0).any()): return
        b, v = e.obj_id['right'], e.obj_v['right']; R = e.xmat[:, b]; lin = e.qvel[:, v:v+3]; w = (R@e.qvel[:, v+3:v+6, None])[..., 0]
        g = torch.tensor([0., 0., 9.81], device=self.dev); kd = float(self.cfg['voc_kd'])
        e.xfrc[:, b, :3] = e.voc_scale[:, None]*e.obj_mass['right']*(g-kd*lin); e.xfrc[:, b, 3:] = e.voc_scale[:, None]*e.obj_inert['right']*(-kd*w)

    def _state(self):
        W, O = self.env._poses('right')
        Lp = (W[:, :3, :3].transpose(-1, -2)@(O[:, :3, 3]-W[:, :3, 3])[..., None])[..., 0]; LR = W[:, :3, :3].transpose(-1, -2)@O[:, :3, :3]
        if bool(self.need.any()):   # first state of the episode: the wrist goal W0 and the start's relation errors (goal-size relative tolerances)
            w = self.need.nonzero().squeeze(-1); self.W0[w] = W[w]; self.need[w] = False; gL = self.gL[self.g[w]]
            self.e0[w, 0] = (Lp[w]-gL[:, :3, 3]).norm(dim=-1); self.e0[w, 1] = _ang(LR[w], gL[:, :3, :3]); self.z0[w] = -(LR[w][:, :, 2]*Lp[w]).sum(-1)
            if self.sk8:   # (12-08) skills8: up / down from the goal's slide ax along the pipette's own axis (+ = plunger-ward; hand convention (12-09): ax > 0 =
                # the hand moves down the pipette = 'down'; old pipette-convention labels: ax > 0 = 'up'), ccw / cw = its twist about
                # +z (+ = counter-clockwise seen from the plunger end), flip = the goals file's flip_dir (+1 out, default)
                RsT = LR[w].transpose(-1, -2); ax = (RsT@(gL[:, :3, 3]-Lp[w])[..., None])[:, 2, 0]; dR = RsT@gL[:, :3, :3]
                tw = torch.atan2(dR[:, 1, 0]-dR[:, 0, 1], dR[:, 0, 0]+dR[:, 1, 1]); kd = self.gkind[self.g[w]]; I8 = SK8.index
                ske = torch.where(ax >= 0, I8('down'), I8('up')) if self.sk8_hand else torch.where(ax >= 0, I8('up'), I8('down')); skr = torch.where(tw >= 0, I8('ccw'), I8('cw')); skf = torch.where(self.gflip[self.g[w]] >= 0, I8('flip_out'), I8('flip_in'))
                self.skw[w] = torch.where(kd == 0, ske, torch.where(kd == 1, skr, skf))
                if self.sk8_force is not None: self.skw[w] = I8(self.sk8_force)
        return W, O, Lp, LR

    def _tol(self, T):
        """per-world relation tolerance (m, rad): min(absolute, max(floor, frac x the start error))"""
        f = float(T['frac']); pt = torch.clamp(f*self.e0[:, 0], min=float(T['min_mm'])*1e-3).clamp(max=float(T['pos_mm'])*1e-3)
        rt = torch.clamp(f*self.e0[:, 1], min=math.radians(float(T['min_deg']))).clamp(max=math.radians(float(T['rot_deg']))); return pt, rt

    def _step_ref(self, actions):
        e = self.env; k = (self.kc()+1).clamp(max=self.ref-1)   # the frame this step ends at
        if self.ref_delta:   # (12-08) ff_delta: the reference's change from its first frame, on each world's own start command (starts of any grip)
            dl = (self.r_cmd[self.g, k]-self.r_cmd[self.g, 0]) if self.ref_multi else (self.r_cmd[k]-self.r_cmd[0])[None]
            e.tf_base[:, self.ref_act] = self.scmd[self.gj[self.g]][:, self.ref_act]+dl
        else: e.tf_base[:, self.ref_act] = self.r_cmd[self.g, k] if self.ref_multi else self.r_cmd[k]
        if self.spec is not None and self.spec.wa_on: actions = self.spec.step_actions(actions, k)   # (12-11) wrist target pose -> arm joints
        return self._o_step(actions)

    # ------------------------------------------------------------------ (12-16) progress-gated reference (config 'gate')
    def kc(self):
        """each world's reference frame index: the episode clock, or (gate) the frame its own progress has reached"""
        return self.ph if getattr(self, 'gate', None) is not None else self.env.episode_length_buf

    def gT(self):   # each world's episode length in reference frames (the denominator of the progress observation)
        return self.g_T[self.g] if getattr(self, 'gate', None) is not None else self.env.tf_T

    def _gate_init(self, G):
        dev = self.dev; N = self.env.num_envs; assert self.ref and not self.ref_ff and self.spec is not None, 'gate needs ref_mode track + spec'
        G = {**dict(tol_mm=[6., 12.], tol_deg=[15., 30.], time_scale=1.5, stall_s=3., stall_frames=5., pay='advance'), **G}; assert G['pay'] in ('advance', 'clock'), G['pay']
        L = self.r_L if self.ref_multi else self.r_L[None]; rr = torch.rad2deg(self.spec.rroll if self.ref_multi else self.spec.rroll[None])
        s = -(L[..., :3, 2]*L[..., :3, 3]).sum(-1)*1e3; nG, T = s.shape; ar = torch.arange(nG, device=dev)   # the hand's place along the pipette's long axis (mm)
        K = ((self.ref_Kg if getattr(self, 'ref_Kg', None) is not None else torch.full((nG,), self.ref_K, device=dev)).clamp(max=T)-1).long()   # the motion's last frame
        ds, dr = s[ar, K]-s[:, 0], rr[ar, K]-rr[:, 0]; rot = dr.abs()/float(G['tol_deg'][1]) > ds.abs()/float(G['tol_mm'][1])   # each clip's main motion
        x = torch.where(rot[:, None], rr-rr[:, :1], s-s[:, :1]); sg = torch.sign(torch.where(rot, dr, ds)); sg = torch.where(sg == 0, torch.ones_like(sg), sg)
        self.gP = torch.cummax(sg[:, None]*x, 1).values; self.g_rot = rot; self.g_sgn = sg; self.g_s0 = s[:, 0]   # the progress asked up to each frame (never decreasing)
        tl = lambda i: torch.where(rot, torch.full_like(ds, float(G['tol_deg'][i])), torch.full_like(ds, float(G['tol_mm'][i]))); self.g_lo, self.g_hi = tl(0), tl(1)
        self.g_T = self.ref_Tg if getattr(self, 'ref_Tg', None) is not None else torch.full((nG,), self.ref, dtype=torch.long, device=dev)
        self.g_cap = (self.g_T.float()*float(G['time_scale'])).round().long(); self.env.max_episode_length = int(self.g_cap.max())+2
        self.ph = torch.zeros(N, dtype=torch.long, device=dev); self.phf = torch.zeros(N, device=dev); self.g_rate = torch.ones(N, device=dev); self.g_D = torch.zeros(N, device=dev)
        self.g_mph = torch.zeros(N, device=dev); self.g_mt = torch.zeros(N, dtype=torch.long, device=dev)
        self.gst = torch.zeros(len(self.CN), 4, device=dev); self.gse = torch.zeros(3, device=dev); self.gate = G
        self.gate_summary = {'main_motion': ['roll' if r_ else 'axial' for r_ in rot.tolist()], 'asked': [round(float(v), 1) for v in self.gP[:, -1].tolist()], 'cap_steps': self.g_cap.tolist(), **G}
        self.g_x = None; self.gxs = torch.zeros(2, device=dev); X_ = G.get('extra')   # (12-22) extra: these members also wait for the twist and the sideways place
        if X_:
            import re; assert self.ref_multi and self.ref_labels is not None, 'gate.extra needs a reference family with labels'
            pat = re.compile(X_['match']); gx = torch.as_tensor([bool(pat.search(l_)) for l_ in self.ref_labels], device=dev); assert bool(gx.any()), 'gate.extra.match selects no reference'
            self.g_x = gx; self.gx = tuple(float(v_) for v_ in (*X_['tol_deg'], *X_['tol_mm'])); self.gate_summary['extra_members'] = int(gx.sum())

    def _gate_reset(self, ids):
        self.ph[ids] = 0; self.phf[ids] = 0.; self.g_rate[ids] = 1.; self.g_mph[ids] = 0.; self.g_mt[ids] = 0; self.g_D[ids] = 0.; self.env.tf_T[ids] = self.g_cap[self.g[ids]]

    def _gate_step(self, Lp, LR):
        """once per control step, after the physics and the clock's increment, before the reward: move each world's reference index on, set the episode end"""
        e = self.env; G = self.gate; g = self.g; T1 = self.ref-1; c = e.episode_length_buf
        x = torch.where(self.g_rot[g], torch.rad2deg(self.spec.roll_now(LR)), -(LR[:, :, 2]*Lp).sum(-1)*1e3-self.g_s0[g]); p = self.g_sgn[g]*x   # the progress done
        P0, P1 = self.gP[g, self.ph.clamp(max=T1)], self.gP[g, (self.ph+1).clamp(max=T1)]
        rate = ((self.g_hi[g]-(P1-p))/(self.g_hi[g]-self.g_lo[g])).clamp(0., 1.); rate = torch.where(P1 > P0, rate, torch.ones_like(rate))
        gD = torch.where(P1 > P0, ((P1-p)-self.g_lo[g])/(self.g_hi[g]-self.g_lo[g]), torch.zeros_like(rate))   # (12-22) the same errors as a deficit: rate = 1 - clamp(gD, 0, 1); gD - 1 = how far past the closing limit (spec.rew.w_gate_x)
        if self.g_x is not None:   # (12-22) extra members: + the twist and sideways ERROR to the frame asked next
            k1 = (self.ph+1).clamp(max=T1); Lr = self.r_L[g, k1]; er_ = torch.rad2deg((self.spec.roll_now(LR)-self.spec.rroll[g, k1]).abs())
            dv = Lp-Lr[:, :3, 3]; zr = Lr[:, :3, 2]; es_ = (dv-zr*(dv*zr).sum(-1, keepdim=True)).norm(dim=-1)*1e3; a0, a1, m0, m1 = self.gx
            rx = torch.minimum(((a1-er_)/(a1-a0)).clamp(0., 1.), ((m1-es_)/(m1-m0)).clamp(0., 1.)); xm = self.g_x[g]; rate = torch.where(xm, torch.minimum(rate, rx), rate)
            gD = torch.where(xm, torch.maximum(gD, torch.maximum((er_-a0)/(a1-a0), (es_-m0)/(m1-m0))), gD)
            self.gxs += torch.stack([(rx*xm).sum(), xm.float().sum()])
        self.phf = self.phf+rate; self.ph = self.phf.floor().long(); self.g_rate = rate; self.g_D = gD
        adv = (self.phf-self.g_mph) >= float(G['stall_frames']); self.g_mph = torch.where(adv, self.phf, self.g_mph); self.g_mt = torch.where(adv, c, self.g_mt)
        Tg = self.g_T[g]; cap = self.g_cap[g]; fin = self.ph >= Tg; stall = ~fin & ((c-self.g_mt) >= int(round(float(G['stall_s'])/.02))); late = ~fin & ~stall & (c >= cap)
        end = fin | stall | late; e.tf_T = torch.where(end, c, cap+1)   # the env ends the episode (time-out) at clock >= tf_T
        cl = self.gcls[g]; nc = self.gst.shape[0]; ef = end.float(); bc = lambda w_: torch.bincount(cl, weights=w_, minlength=nc)
        self.gst += torch.stack([bc(torch.ones_like(rate)), bc(rate), bc(ef), bc(ef*(self.phf/Tg.float()).clamp(max=1.))], 1); self.gse += torch.stack([fin.float().sum(), stall.float().sum(), late.float().sum()])

    def _tgt(self, ahead=0):
        """the kernel / observation target: relation (N, 4, 4) + fingers (N, 20) = the goal, or (ref) the reference frame of now (+ ahead)"""
        if self.ref is None or self.ref_ff: return self.gL[self.g], self.gq[self.g]
        k = (self.kc()+ahead).clamp(max=self.ref-1)
        return (self.r_L[self.g, k], self.r_q[self.g, k]) if self.ref_multi else (self.r_L[k], self.r_q[k])

    def _wtgt(self, ahead=0):
        """(12-11) the wrist target (world): W0, or W0 . Wd[k] when the reference carries the wrist motion"""
        if self.ref is None or self.ref_ff or getattr(self, 'r_W', None) is None: return self.W0
        k = (self.kc()+ahead).clamp(max=self.ref-1); return self.W0@(self.r_W[self.g, k] if self.ref_multi else self.r_W[k])

    def _goal_world(self, ahead=0):
        Gw = self._wtgt(ahead)@self._tgt(ahead)[0]; return Gw[:, :3, 3], Gw[:, :3, :3]

    def _errors(self, W, O, Lp, LR):
        """wrist vs W0, relation + fingers vs the target (_tgt), and the relation vs the final goal (reached / success)"""
        gL, gq = self._tgt(); Wt = self._wtgt(); ep_w = (W[:, :3, 3]-Wt[:, :3, 3]).norm(dim=-1); er_w = _ang(W[:, :3, :3], Wt[:, :3, :3])
        ep_c = (Lp-gL[:, :3, 3]).norm(dim=-1); er_c = _ang(LR, gL[:, :3, :3]); dq = self.env.qpos[:, self.fq]-gq
        if self.ref is None: return ep_w, er_w, ep_c, er_c, dq, ep_c, er_c
        fL = self.gL[self.g]; return ep_w, er_w, ep_c, er_c, dq, (Lp-fL[:, :3, 3]).norm(dim=-1), _ang(LR, fL[:, :3, :3])

    def _observe(self):
        e = self.env; W, O, Lp, LR = self._state(); gL, gq = self._tgt(1); RwT = W[:, :3, :3].transpose(-1, -2); Gp, GR = self._goal_world(1)
        Wt = self._wtgt(1); parts = [_enc((RwT@(Wt[:, :3, 3]-W[:, :3, 3])[..., None])[..., 0], .005, .3), _enc(TE._rotvec(RwT@Wt[:, :3, :3]), .05, math.pi),
                 _enc(gL[:, :3, 3]-Lp, .003, .3), _enc(TE._rotvec(LR.transpose(-1, -2)@gL[:, :3, :3]), .05, math.pi),
                 _enc((RwT@(Gp-O[:, :3, 3])[..., None])[..., 0], .005, .5), _enc(TE._rotvec(O[:, :3, :3].transpose(-1, -2)@GR), .05, math.pi)]
        dq = gq-e.qpos[:, self.fq]; parts.append(torch.sign(dq)*torch.log1p(dq.abs().clamp(max=1.5)/.05)/math.log1p(1.5/.05))
        c = self.gcls[self.g]; parts += [nn.functional.one_hot(self._skill(), self.nsk).float(), self.gval[self.g][:, None],
                                         (self.kc().float()/self.gT().float())[:, None], (self.lat_d2/25.).clamp(max=4.)[:, None], self.reached.float()[:, None],
                                         (c == self.c_flip).float()[:, None]]
        rel = self.gr is not None and self.gr['cfg']['mode'] == 'rel'   # (12-08) + the relative goal distance d (1 at the start) and the start's D / 10
        parts += [torch.where(self.gfirst, torch.ones_like(self.gd_prev), self.gd_prev)[:, None], torch.where(self.gfirst, torch.zeros_like(self.gD0), self.gD0/10.)[:, None]] if rel else [torch.zeros(len(self.g), 2, device=self.dev)]
        e.x_skill_z[:] = torch.nan_to_num(torch.cat(parts, 1), 0., 0., 0.)
        return self._o_obs()

    def _acc(self, done, success, reasons):
        self._o_acc(done, success, reasons)
        if bool(done.any()):
            c = self.gcls[self.g[done]]; one = torch.ones_like(c, dtype=torch.float32); L = self.last[done]; S = self.cfg['success']; pt, rt = self._tol(S)
            ok = success[done] & (L[:, 0] < pt[done]*1e3) & (L[:, 1] < torch.rad2deg(rt[done])) & (L[:, 2] < S['wrist_mm']) & (L[:, 3] < S['wrist_deg'])
            tall = (L[:, 5] >= 5) & ((L[:, 4] >= 6) if (self.tips or {}).get('palm') else True)   # (12-07) all 5 fingertips (+ palm) touching at the end
            if self.gr is not None and self.gr['cfg']['mode'] == 'rel': tall = self.cmatch_all[done]   # (12-08) contacts match the goal grip's (= all 5 tips for a holding grip)
            if self.tips is not None and self.tips['success']: ok = ok & tall
            held = success[done].float()
            for k_, v in enumerate((one, held, ok.float(), held*L[:, 0], held*L[:, 1], held*L[:, 2], held*L[:, 3], held*self.wmax[done], self.reached[done].float(), held*L[:, 4],
                                    held*self.prog[done], held*self.pmax[done], held*tall.float())):
                self.cst[:, k_].index_add_(0, c, v)
            self.an_it[:, 0].index_add_(0, c, one); self.an_it[:, 1].index_add_(0, c, self.kach[done].float())
            if self.adapt is not None: gg_ = self.g[done]; self.a_it[:, 0].index_add_(0, gg_, one); self.a_it[:, 1].index_add_(0, gg_, ok.float())

    # ------------------------------------------------------------------ history / latent / style features
    def _push(self):
        q = self.env.qpos[:, self.fq]; self.hp = (self.hp+1) % self.K; self.hist[torch.arange(len(q), device=self.dev), self.hp] = q

    def _back(self, k):   # q k steps back (float k: linear interpolation), (N, ..., 20)
        k0 = torch.floor(k).long(); a = (k-k0.float())[..., None]; n = len(self.hp); ar = torch.arange(n, device=self.dev).view(-1, *([1]*(k.dim()-1)))
        i0 = (self.hp.view(-1, *([1]*(k.dim()-1)))-k0) % self.K; i1 = (i0-1) % self.K
        return (1-a)*self.hist[ar, i0]+a*self.hist[ar, i1]

    def _latent(self):
        kb = self.hb[None].expand(len(self.hp), -1); q = self._back(kb)   # (N, H, 20) oldest first
        q = q-q[:, :1]; x = torch.zeros(len(q), self.H, len(self.emu), device=self.dev); x[..., :20] = q
        xn = (x-self.emu)/self.esd; xn[..., self.WR] = 0.; m = torch.zeros(len(q), self.H, device=self.dev)
        z = self.E(torch.cat([xn, m[..., None]], -1).flatten(1)); return z

    def _opush(self, Lp, LR):   # (12-07) amp_obj ring
        x = torch.cat([Lp, LR.flatten(1)], 1); f = self.ofill
        if bool(f.any()): self.ohist[f] = x[f][:, None]; self.ofill[:] = False
        self.ohp = (self.ohp+1) % self.KO; self.ohist[torch.arange(len(x), device=self.dev), self.ohp] = x

    def _style_feat(self):
        q = self.env.qpos[:, self.fq]; f = torch.cat([q-self._back(torch.full((len(q),), float(k), device=self.dev)) for k in self.ampk_pol]+([self.env.qvel[:, self.fv]*self.dil] if self.amp_vel else []), 1)
        if not self.ko: return f
        ar = torch.arange(len(q), device=self.dev); cur = self.ohist[ar, self.ohp]; out = [f]
        for k in self.ko_pol:
            old = self.ohist[ar, (self.ohp-int(round(k))) % self.KO]
            out.append(rel_motion(old[:, :3], old[:, 3:].view(-1, 3, 3), cur[:, :3], cur[:, 3:].view(-1, 3, 3)))
        return torch.cat(out, 1)

    # ------------------------------------------------------------------ reward (train_tracker's wrapped reward: after the step, before the resets)
    @torch.no_grad()
    def step_reward(self, info):
        e = self.env; C = self.cfg; D = C['dexgo']; W, O, Lp, LR = self._state(); n = e.num_envs
        if self.gate is not None: self._gate_step(Lp, LR)   # (12-16) the reference index of this step (before anything reads it)
        self._push()
        if self.ko: self._opush(Lp, LR)
        sty = self._style_feat(); z = self._latent()   # the history now ends at s_t
        ep_w, er_w, ep_c, er_c, dq, ep_f, er_f = self._errors(W, O, Lp, LR); sr = math.radians(float(D['s_r_deg']))
        if getattr(self, 'spec', None) is not None and self.spec.roll_final: er_f = torch.maximum(er_f, self.spec.roll_end_err(LR))   # (12-15) the final angle error counts whole turns
        psi = lambda x, k: torch.where(x <= k, x, k*(1+torch.log(x.clamp(min=1e-9)/k)))
        hp, hr = psi(ep_w/float(D['s_p']), float(D['kappa_p'])), psi(er_w/sr, float(D['kappa_r'])); cp, cr = ep_c/float(D['s_pc']), er_c/sr
        P = (((dq.abs()-math.radians(float(D['dq_deg']))).clamp(min=0)/math.radians(float(D['sq_deg'])))**2).mean(1)
        E = torch.sqrt(hp**2+hr**2+cp**2+cr**2+P**2); c = self.gcls[self.g]; sg = self.sig[c]; ker = torch.exp(-E**2/(2*sg**2))
        inn = (E < sg) if self.ref is None else (E < sg) & (self.kc() >= self._refK())   # ref mode: sigma success only in the hold (the reference end)
        self.krun = torch.where(inn, self.krun+1, torch.zeros_like(self.krun)); self.kach |= self.krun >= int(D['hold_steps'])
        A = C['achieve']; pt, rt = self._tol(A); near = (ep_f < pt) & (er_f < rt)   # the final goal (ref mode: not the current frame)
        self.run = torch.where(near, self.run+1, torch.zeros_like(self.run)); self.reached |= self.run >= int(A['steps']); active = ~self.reached
        # latent: log-likelihood of the window under the goal skill's Gaussian (margin = typical within-skill spread)
        sk = self._skill(); d2 = ((z-self.mu_skill[sk])**2).sum(-1) if not self.sk8 else torch.zeros(n, device=self.dev); self.lat_d2 = d2   # skills8: no latent (obs input 0)
        rl0 = torch.exp(-(d2-float(C['lat_margin'])).clamp(min=0)/(2*float(C['lat_sigma2'])))
        # conditional AMP on the finger-motion window
        x = torch.cat([self._fn(sty), nn.functional.one_hot(sk, self.nsk).float()], 1); d = self.D(x).squeeze(-1)
        rs0 = (nn.functional.softplus(d)/SP1).clamp(max=float(C['disc']['reward_max'])); af = active.float()
        if C['style_still_zero']:   # (12-08) minus what D pays a perfectly still window of the same skill (all-zero motion features)
            ns = self.nsk; xs = torch.cat([self._fn(torch.zeros(ns, sty.shape[1], device=self.dev)), torch.eye(ns, device=self.dev)], 1)
            rss = (nn.functional.softplus(self.D(xs).squeeze(-1))/SP1).clamp(max=float(C['disc']['reward_max'])); self.st['style_still'] = self.st.get('style_still', 0.)+float(rss[sk].sum())
            rs0 = (rs0-rss[sk]).clamp(min=0.)
        self.rs_acc += rs0*af; self.rl_acc += rl0*af; self.n_acc += af
        pr = C['post_reach']
        if pr == 'mean': ps, pl = self.rs_acc/self.n_acc.clamp(min=1.), self.rl_acc/self.n_acc.clamp(min=1.)
        elif pr == 'full': ps, pl = torch.ones_like(rs0), torch.ones_like(rl0)
        else: ps, pl = torch.zeros_like(rs0), torch.zeros_like(rl0)
        rs = torch.where(active, rs0, ps); rl = torch.where(active, rl0, pl)
        xa = x[active]
        if len(xa):
            i = (torch.arange(len(xa), device=self.dev)+self.bp) % len(self.buf); self.buf[i] = xa; self.bp = int((self.bp+len(xa)) % len(self.buf)); self.bn = min(self.bn+len(xa), len(self.buf))
        a0 = e.prev_a[:, self.act]; dda = ((a0-2*self.a1+self.a2)**2).sum(1); self.a2 = self.a1.clone(); self.a1 = a0.clone()
        self.wmax = torch.maximum(self.wmax, ep_w*1e3)
        dz = self.gz[self.g]-self.z0; self.prog = torch.nan_to_num((-(LR[:, :, 2]*Lp).sum(-1)-self.z0)/torch.where(dz.abs() > 2e-3, dz, torch.nan), 0., 0., 0.); self.pmax = torch.maximum(self.pmax, self.prog)
        self.last[:, 0] = ep_f*1e3; self.last[:, 1] = torch.rad2deg(er_f); self.last[:, 2] = ep_w*1e3; self.last[:, 3] = torch.rad2deg(er_w)
        touch = torch.zeros(n, device=self.dev); rst = torch.zeros(n, device=self.dev); Vh = torch.zeros(n, device=self.dev); cur = None
        if self.cl_ids is not None or self.gV is not None or self.gr is not None:
            import vega_extras as X
            cur, pts = X.contacts(self.env)[:2]; cur_all = cur; self.ct_now = (cur_all, pts)   # (12-16) for the spec's contact-overlap term
            if self.tipx is not None: cur = X.contacts(self.env, excl=self.tipx)[0]   # (12-10) fingertips on the hook alone do not count
            if self.cl_ids is not None: self.last[:, 4] = cur[:, self.cl_ids].float().sum(1); touch = self.last[:, 4]/len(self.cl_ids); self.last[:, 5] = cur[:, self.cl_ids[1:]].float().sum(1)
            if self.gV is not None:
                import contact_volume as CV
                Vh = CV.hull_volume(pts[:, self.rh]*100., cur_all[:, self.rh], K=int(C['stab_K'])); rst = ((Vh/self.gV[self.g]).clamp(min=0.)**(1./3.)).clamp(max=1.)
        ssc = self.stab_scale()
        add = float(C['w_kernel'])*ker+float(C['w_style'])*rs+float(C['w_lat'])*rl-float(C['w_dda'])*dda+float(C['w_touch'])*touch+float(C['w_stab'])*ssc*rst*float(C['stab_mode'] == 'always')
        rg = torch.zeros(n, device=self.dev); gk, gi = {}, {}
        rel = self.gr is not None and self.gr['cfg']['mode'] == 'rel'
        if rel:   # (12-08) start-relative goal reward: holding still pays ~0
            rg, rp, rw, gi = self._goal_reward_rel(W, O, ep_w, er_w, ep_f, er_f, cur)
            add = add+float(C['w_goal_near'])*rg+float(C['w_goal_prog'])*rp-float(C['w_goal_wrist'])*rw; gk = {'prog': rp, 'wpen': rw}
            if self.gV is not None and C['stab_mode'] == 'near':   # (12-08) the contact-volume stability term near the goal only (x the d kernel): a still grip far from it earns nothing
                rst = rst*torch.exp(-gi['d']**2/(2*float(self.gr['cfg']['rel']['sigma'])**2)); add = add+float(C['w_stab'])*ssc*rst
        elif self.gr is not None:   # (12-08) the original final-goal reward, per world vs its own goal
            rg, gk, gi = self._goal_reward(W, O, ep_w, er_w, ep_f, er_f, cur); add = add+float(C['w_goal'])*rg
        tsh = torch.zeros(n, device=self.dev); fin_ph = (self.kc() >= self._refK()) if self.ref else self.reached
        if self.tips is not None:   # (12-07) final-pose phase: share of the 5 fingertips (+ palm) touching
            tsh = (self.last[:, 5]+(self.last[:, 4]-self.last[:, 5] if self.tips['palm'] else 0.))/(6. if self.tips['palm'] else 5.); add = add+float(self.tips['w_hold'])*tsh*fin_ph.float()
        for k_, v in (('n', n), ('E', E.sum()), ('ker', ker.sum()), ('dda', dda.sum()), ('hp', hp.sum()), ('hr', hr.sum()), ('cp', cp.sum()), ('cr', cr.sum()), ('P', P.sum()),
                      ('act', af.sum()), ('rs', (rs0*af).sum()), ('rl', (rl0*af).sum()), ('d2', (d2*af).sum()), ('dm', (d*af).sum()), ('wmm', (ep_w*1e3).sum()), ('touch', touch.sum()),
                      ('stab', rst.sum()), ('stabV', Vh.sum()), ('post_s', (rs*(1-af)).sum()), ('post_l', (rl*(1-af)).sum()), ('tips', (self.last[:, 5]/5.).sum()),
                      ('tips_fin', (tsh*fin_ph.float()).sum()), ('n_fin', fin_ph.float().sum()), ('goal', rg.sum()),
                      *[('goal_'+p_, v_.sum()) for p_, v_ in gk.items()], *[('goal_'+p_, v_.sum()) for p_, v_ in gi.items()]):
            self.st[k_] = self.st.get(k_, 0.)+float(v)
        gate = torch.ones(n, dtype=torch.bool, device=self.dev)
        bx = {'t_b2_kernel': ker, 't_b2_style': rs, 't_b2_lat': rl, 'p_b2_dda': dda}
        if float(C['w_touch']): bx['t_b2_touch'] = touch
        if self.gV is not None: bx['t_b2_stab'] = rst*ssc
        if self.tips is not None and float(self.tips['w_hold']): bx['t_b2_tips_hold'] = tsh*fin_ph.float()
        if rel: bx['t_b2_goal_near'] = rg; bx['t_b2_goal_prog'] = rp; bx['p_b2_goal_wrist'] = rw
        elif self.gr is not None: bx['t_b2_goal'] = rg
        if self.spec is not None and self.spec.rew:   # (12-11) the user's reward list replaces the DexGO kernel / dda (skills/ihg_spec.py)
            add, bx = self.spec.reward(W, O, Lp, LR, ep_w, er_w, ep_c, er_c, dq, ep_f, er_f, rs, rl, rst, ssc, fin_ph)
        return add, gate, bx

    def stab_scale(self): return min(1., self.stab_its/max(float(self.cfg['stab_ramp_its']), 1.)) if self.stab_on else 0.

    # ------------------------------------------------------------------ per iteration: discriminator, logs, sigma, curriculum
    def update(self):
        out = {'ihg_level': self.level}; Dc = self.cfg['disc']; B = int(Dc['batch'])
        if self.bn >= B:
            U = int(Dc['updates']); acc = {'ihg_d_loss': 0., 'ihg_d_gp': 0., 'ihg_d_demo': 0., 'ihg_d_agent': 0.}
            for _ in range(U):
                xa = self.buf[torch.randint(self.bn, (B,), device=self.dev)]; la = xa[:, -self.nsk:].argmax(1)
                # demos with the agent batch's skill mix (each agent sample's skill -> a demo window of that skill)
                xd = torch.empty_like(xa)
                for s_ in range(self.nsk):
                    m_ = la == s_
                    if not bool(m_.any()): continue
                    I = self.demo_idx[s_]; ii = I[torch.randint(len(I), (int(m_.sum()),), device=self.dev)]
                    if self.demo_raw is None: xd[m_] = self.demo[ii]
                    else:   # (12-07) only the finger part is shrunk (amp_obj: the pipette's relative motion keeps its size)
                        sc = torch.exp(math.log(self.amp_lo)*torch.rand(len(ii), 1, device=self.dev)); raw = self.demo_raw[ii].clone(); raw[:, :self.nfing] = raw[:, :self.nfing]*sc
                        xd[m_] = torch.cat([self._fn(raw), self.demo[ii][:, -self.nsk:]], 1)
                if Dc['demo_noise']: xd[:, :-self.nsk] = xd[:, :-self.nsk]+float(Dc['demo_noise'])*torch.randn_like(xd[:, :-self.nsk])
                xd = xd.clone().requires_grad_(True); dd, da = self.D(xd).squeeze(-1), self.D(xa).squeeze(-1)
                g = torch.autograd.grad(dd.sum(), xd, create_graph=True)[0]; gp = g.pow(2).sum(1).mean()
                loss = ((dd-1.)**2).mean()+((da+1.)**2).mean()+.5*float(Dc['gp'])*gp+float(Dc['logit_reg'])*self.out.weight.pow(2).sum()
                self.opt.zero_grad(); loss.backward(); self.opt.step()
                for k, v in (('ihg_d_loss', loss), ('ihg_d_gp', gp), ('ihg_d_demo', dd.mean()), ('ihg_d_agent', da.mean())): acc[k] += float(v.detach())/U
            out.update(acc)
        cs = self.cst.clone(); self.cst.zero_(); ai = self.an_it.clone(); self.an_it.zero_()
        if self.ws > 1:
            import torch.distributed as dist; dist.all_reduce(cs); dist.all_reduce(ai)
        self.win = (self.win+[cs])[-int(self.cfg['window_its']):]; self.its_at_level += 1; W_ = torch.stack(self.win).sum(0)
        for c, nm in enumerate(self.CN):
            if float(W_[c, 0]) > 0:
                h = max(float(W_[c, 1]), 1.); out[f'ihg_held_{nm}'] = float(W_[c, 1]/W_[c, 0]); out[f'ihg_succ_{nm}'] = float(W_[c, 2]/W_[c, 0]); out[f'ihg_reached_{nm}'] = float(W_[c, 8]/W_[c, 0])
                for k_, lab in ((3, 'end_rel_mm'), (4, 'end_rel_deg'), (5, 'end_wrist_mm'), (6, 'end_wrist_deg'), (7, 'max_wrist_mm'), (9, 'end_contacts')): out[f'ihg_{lab}_{nm}'] = float(W_[c, k_])/h
                if nm.startswith('ax'): out[f'ihg_end_prog_{nm}'] = float(W_[c, 10])/h; out[f'ihg_max_prog_{nm}'] = float(W_[c, 11])/h
                out[f'ihg_end_tips_all_{nm}'] = float(W_[c, 12])/h
        if self.adapt is not None:   # (12-22) member sampling by failure rate
            d_ = float(self.adapt['decay']); self.aN = d_*self.aN+self.a_it[:, 0]; self.aK = d_*self.aK+self.a_it[:, 1]; self.a_it.zero_(); self._adapt_w()
            for c, nm in enumerate(self.CN):
                if len(self.members[c]): out[f'ihg_adapt_share_{nm}'] = float(self.mw[self.members[c]].sum())
            out['ihg_adapt_w_max'] = float(self.mw.max())*len(self.mw); out['ihg_adapt_w_min'] = float(self.mw.min())*len(self.mw)
            for i_, (m_, _) in enumerate(getattr(self, 'a_grp', [])): out[f'ihg_adapt_share_grp{i_}'] = float(self.mw[m_].sum())
            for i_, m_ in enumerate(getattr(self, 'a_bst', [])): out[f'ihg_adapt_share_bst{i_}'] = float(self.mw[m_].sum())   # (12-22) adapt.boost groups: their share of all worlds
        newest = self.levels[self.level] if self.level < len(self.levels) else []
        if self.level+1 < len(self.levels) and self.its_at_level >= int(self.cfg['min_its']) and len(self.win) == int(self.cfg['window_its']):
            if all(float(W_[c, 0]) >= 20 and float(W_[c, 2]/W_[c, 0]) >= float(self.cfg['promote']) for c in newest) or self.its_at_level >= int(self.cfg['max_its']):
                self.level += 1; self.its_at_level = 0; self.win = []; out['ihg_level_up'] = self.level
        if self.gV is not None:   # contact stability gate: mean success of the trained axial / roll classes (flip excluded)
            tr = [c for L in self.levels[:self.level+1] for c in L if c != self.c_flip and float(W_[c, 0]) >= 20]
            rate = float(np.mean([float(W_[c, 2]/W_[c, 0]) for c in tr])) if tr else 0.; out['ihg_stab_gate_rate'] = rate
            if not self.stab_on and len(self.win) == int(self.cfg['window_its']) and rate >= float(self.cfg['stab_on_succ']): self.stab_on = True; out['ihg_stab_switched_on'] = 1.
            if self.stab_on: self.stab_its += 1
            out['ihg_stab_scale'] = self.stab_scale()
        self.an += ai; D = self.cfg['dexgo']
        for c, nm in enumerate(self.CN):
            if float(self.an[c, 0]) >= int(D['window']):
                rate = float(self.an[c, 1]/self.an[c, 0]); out[f'ihg_succ_at_sigma_{nm}'] = rate
                if rate > float(D['eta']) and float(self.sig[c]) > float(D['sigma_min']): self.sig[c] = max(float(self.sig[c])*float(D['anneal']), float(D['sigma_min']))
                elif D.get('eta_up') is not None and rate < float(D['eta_up']) and float(self.sig[c]) < float(self.sig0[c]): self.sig[c] = min(float(self.sig[c])/float(D['anneal']), float(self.sig0[c]))
                self.an[c] = 0.
            out[f'ihg_sigma_{nm}'] = float(self.sig[c])
        if getattr(self, 'gate', None) is not None:   # (12-16) the progress-gated reference: mean rate, how the episodes ended, how far the index got
            gs, ge = self.gst.cpu().numpy(), self.gse.cpu().numpy(); self.gst.zero_(); self.gse.zero_(); ne = max(float(ge.sum()), 1.)
            if self.g_x is not None: out['ihg_gate_rate_extra'] = float(self.gxs[0]/self.gxs[1].clamp(min=1.)); self.gxs.zero_()
            out['ihg_gate_rate'] = float(gs[:, 1].sum()/max(gs[:, 0].sum(), 1.)); out.update({f'ihg_gate_end_{k_}': float(ge[i_]/ne) for i_, k_ in enumerate(('done', 'stall', 'cap'))})
            for c, nm in enumerate(self.CN):
                if gs[c, 0] > 0: out[f'ihg_gate_rate_{nm}'] = float(gs[c, 1]/gs[c, 0])
                if gs[c, 2] > 0: out[f'ihg_gate_end_phase_{nm}'] = float(gs[c, 3]/gs[c, 2])
        n = max(self.st.get('n', 0.), 1.); na = max(self.st.get('act', 0.), 1.)
        out.update({f'ihg_{k_}': self.st.get(k_, 0.)/n for k_ in ('E', 'ker', 'dda', 'hp', 'hr', 'cp', 'cr', 'P', 'wmm', 'touch', 'stab', 'stabV', 'tips')})
        out['ihg_tips_final_phase'] = self.st.get('tips_fin', 0.)/max(self.st.get('n_fin', 0.), 1.)
        if getattr(self, 'spec', None) is not None: out.update({f'ihg_spec_{k_}': self.st.get(k_, 0.)/n for k_ in ('sq', 'so', 'sw', 'sg', 'srate', 'sacc', 'sax', 'sroll', 'roll_deg', *(('sside', 'side_mm') if float(self.cfg.get('w_obj_side', 0.)) else ()), *(('stip', 'tipo_mm') if float(self.cfg.get('w_obj_tip', 0.)) else ()), 'sgp', 'sgq', 'sgt', *(('sgi',) if float(self.cfg.get('w_fg_in', 0.)) else ()), *(('sgx', 'gx_closed') if float(self.cfg.get('w_gate_x', 0.)) else ()), 'ax_mm', 'acc_lin', 'acc_ang', 'acc_big', 'jv_err', 'jv_mag', 'sres', 'res_deg', *(('scvol', 'ovl', 'ovl_ok') if self.spec.cv is not None else ()))})
        if getattr(self, 'spec', None) is not None and self.st.get('tip_n', 0.) > 0: out.update({f'ihg_spec_tip_mm_{f_[:5]}': self.st.get(f'tip_f{i_}', 0.)/max(self.st['tip_n'], 1.) for i_, f_ in enumerate(self.spec.FN)})   # (12-12) final phase: each finger's distance to its place on the pipette
        if getattr(self, 'spec', None) is not None and self.st.get('fin_n', 0.) > 0: out.update({f'ihg_spec_fq_deg_{f_[:5]}': self.st.get(f'fq_f{i_}', 0.)/max(self.st['fin_n'], 1.) for i_, f_ in enumerate(self.spec.FN)})   # final phase: each finger's joint rms vs the goal grip
        if 'style_still' in self.st: out['ihg_style_still'] = self.st['style_still']/n   # (12-08) D's reward for a still window (subtracted)
        if self.sk8:   # (12-08) which AMP category the worlds of each goal class got (should be one per direction)
            cg = self.gcls[self.g]
            for c_ in range(len(self.CN)):
                for k_ in range(self.nsk):
                    n_ = int(((cg == c_) & (self.skw == k_)).sum())
                    if n_: out[f'ihg_skill_{self.CN[c_]}_{self.SK[k_]}'] = float(n_)
        if self.gr is not None: out.update({'ihg_'+k_: v_/n for k_, v_ in self.st.items() if k_.startswith('goal')})
        nr = max(n-self.st.get('act', 0.), 1.); out.update({'ihg_post_style': self.st.get('post_s', 0.)/nr, 'ihg_post_lat': self.st.get('post_l', 0.)/nr})
        out.update({'ihg_active': na/n, 'ihg_style_r': self.st.get('rs', 0.)/na, 'ihg_lat_r': self.st.get('rl', 0.)/na, 'ihg_lat_d2': self.st.get('d2', 0.)/na, 'ihg_d_agent_step': self.st.get('dm', 0.)/na})
        self.st = {}
        return out

    def state_dict(self):
        d = {'level': self.level, 'its_at_level': self.its_at_level, 'sigma': self.sig.tolist(), 'an': self.an.tolist(), 'stab_on': self.stab_on, 'stab_its': self.stab_its}
        if self.adapt is not None: d['adapt'] = {'N': self.aN.tolist(), 'K': self.aK.tolist()}   # (12-22) per member: decayed episodes / successes
        return d

    def load_state_dict(self, s):
        self.level = int(s['level']); self.its_at_level = int(s['its_at_level'])
        if 'sigma' in s: self.sig[:] = torch.as_tensor(s['sigma'], device=self.dev); self.an[:] = torch.as_tensor(s['an'], device=self.dev)
        self.stab_on = bool(s.get('stab_on', False)); self.stab_its = int(s.get('stab_its', 0))
        if self.adapt is not None and s.get('adapt') and len(s['adapt']['N']) <= len(self.aN):   # (12-22) a family grown by appended members keeps the counts of the old ones
            n_ = len(s['adapt']['N']); self.aN[:n_] = torch.as_tensor(s['adapt']['N'], device=self.dev); self.aK[:n_] = torch.as_tensor(s['adapt']['K'], device=self.dev); self._adapt_w()

    def torch_state(self): return {'D': self.D.state_dict(), 'opt': self.opt.state_dict()}

    def load_torch(self, s): self.D.load_state_dict(s['D']); self.opt.load_state_dict(s['opt'])
