"""Pickup task (tracker/build_pickup_task.py: pick the pipette up from the flat table and hold it): teacher / student / zero residual, from the
start of the reference (11-14). Same env, DR, seed (123) and deterministic actor mean as eval_rr.py; pushes off unless --perturb.

Per world:
  end_ok    no trainer failure until the end (pipette > 5 cm / 45 deg off its reference, in the hand or in the world, etc.)
  lifted    the pipette rose >= 8 cm above its rest height at some point
  hold      at the end: pipette vs its reference <= 20 mm and its axis <= 15 deg; pipette in the hand (wrist frame) <= 15 mm / 15 deg
  thumb     at the end: the right thumb tip in the pipette frame <= 15 mm from the reference's (the thumb at the plunger)
  success   end_ok & lifted & hold & thumb
Also: first failure time / reason, the in-hand drift over the final hold, the largest in-hand error over the whole episode.

  cd rl; python -I eval_pickup.py CONFIG.json (--ckpt TEACHER.pt | --student STUDENT.pt | neither = zero residual) [--voc 1] [--n 64] [--out OUT.json]
"""
import argparse, json, math, sys, time
from pathlib import Path
from types import SimpleNamespace
from collections import Counter
import numpy as np, torch
HERE = Path(__file__).resolve().parent
import os as _os
ROOT = Path(_os.environ.get('G1PS_ROOT', str(HERE.parent/'deps_from_g1ps')))
sys.path[:0] = [str(HERE), str(HERE.parent/'tracker'), str(ROOT/'tools/rl')]
import vega_res_env as E
import gpu_train as GT

p = argparse.ArgumentParser(); p.add_argument('config', type=Path); p.add_argument('--ckpt', type=Path); p.add_argument('--student', type=Path)
p.add_argument('--task', type=Path, help='default: the config\'s task'); p.add_argument('--n', type=int, default=64); p.add_argument('--out', type=Path)
p.add_argument('--no-dr', action='store_true'); p.add_argument('--perturb', action='store_true'); p.add_argument('--no-holder', action='store_true', help='pipette at its nominal place')
p.add_argument('--voc', type=float, help='virtual object controller scale (tracker env; zero-residual checks)')
p.add_argument('--pen-allow', type=float, help='(11-24) tracker env: penetration allowance fraction of the config\'s tracker.pen_curriculum (1 = full); default none = true contacts');
p.add_argument('--start-frame', type=int, default=0); p.add_argument('--dump-worlds', type=Path, help='per-world outcome + DR draws (npz)');
p.add_argument('--dr-set', nargs='+', default=[], metavar='KEY=JSON', help='(12-03) override dr entries, e.g. arm_tau_other=[0.4,0.4] (real Vega-U arm lag tests)')
p.add_argument('--arm-trace', action='store_true', help='(12-03) with --dump-worlds: also save the active arm\'s streamed target (before the lag model) and joint position per control step')
p.add_argument('--depth-ablate', choices=['zero', 'freeze', 'shuffle', 'shuffle_pre', 'shuffle_post'], help='(12-02) depth student, test time: zero = all '
               'pixels invalid; freeze = the first image forever; shuffle = each world sees another world\'s camera stream; shuffle_pre / shuffle_post = only '
               'before / after --ablate-split'); p.add_argument('--ablate-split', type=int, default=330)
p.add_argument('--handoff-frame', type=int, help='(12-02, user: "use a heuristic planner or CV method for that approach rather than letting the '
               'teacher policy learn it") before this reference frame every world runs with ZERO residual, i.e. the reference reach re-anchored to the '
               'measured pipette pose (extras.holder) = a scripted approach planner; the policy acts from this frame on'); p.add_argument('--mount-rand', type=float, nargs=2, metavar=('XYZ_MM', 'RPY_DEG'))
p.add_argument('--student-env', action='store_true', help='(12-02) with --ckpt TEACHER and a STUDENT config: the teacher (+ --handoff-frame planner) in the '
               'deployable student env, as distill rolls it out (depth renders: the holder.cv approach, the student\'s camera)')
a0 = p.parse_args(); t_start = time.time()
C = json.loads(a0.config.read_text()); rel = lambda x: (Path(x) if Path(x).is_absolute() else (a0.config.parent/x)).resolve()
task = (a0.task or rel(C['task'])).resolve()
if a0.mount_rand is not None and (C.get('extras') or {}).get('student', {}).get('depth'):
    C['extras']['student']['depth']['mount_rand'] = ({'xyz_mm': [a0.mount_rand[0]]*3, 'rpy_deg': [a0.mount_rand[1]]*3} if any(a0.mount_rand) else None)
dr = None if a0.no_dr else (C.get('dr') if isinstance(C.get('dr'), dict) or C.get('dr') is None else json.loads(rel(C['dr']).read_text()))
if a0.dr_set:
    dr = dict(dr or {})
    for kv_ in a0.dr_set: k_, v_ = kv_.split('=', 1); dr[k_] = json.loads(v_); print('dr override', k_, '=', dr[k_], flush=True)
ex = {k_: v_ for k_, v_ in C.get('extras', {}).items() if a0.perturb or k_ != 'perturb'}
if a0.no_holder and ex.get('holder'): ex['holder'] = {**ex['holder'], 'stand_xy_mm': 0, 'stand_yaw_deg': 0, 'meas_xy_mm': 0, 'meas_yaw_deg': 0}
r = np.load(task/'reference.npz'); t = r['timestamps']; nfr = len(t); N = a0.n
kw = dict(dr=dr, extras=ex, reward_scale=C.get('reward_scale', .01))
for k in ('arm_scale', 'finger_scale', 'group_scale', 'thumb_press_scale', 'plunger_weight'):
    if C.get(k) is not None: kw[k] = C[k]
if a0.student or a0.student_env: kw['obs_mode'] = 'deployable'
if a0.voc is not None:
    import tracker_env as TE; TR = C.get('tracker', {})
    env = TE.BimanualGpuEnv(task, N, seed=123, nconmax=200, njmax=1600, naconmax_per_world=400, terminate=False, auto_reset=False,
                            voc_scale=a0.voc, voc_kp=TR.get('voc_kp', 2000.), voc_kd=TR.get('voc_kd', 90.), voc_free_frac=0.,
                            **({'pen_allow': {k_: TR['pen_curriculum'][k_] for k_ in ('pipette_mm', 'table_mm', 'mode', 'dmin') if k_ in TR['pen_curriculum']}} if a0.pen_allow is not None else {}), **kw)
    if a0.pen_allow is not None: env.set_pen_allow(a0.pen_allow)
else:
    assert a0.pen_allow is None, '--pen-allow needs --voc (tracker env)'
    env = E.BimanualGpuEnv(task, N, seed=123, nconmax=200, njmax=1600, naconmax_per_world=400, terminate=False, auto_reset=False, **kw)
policy = None
if a0.ckpt and a0.student_env:   # (12-02) the teacher reads env.obs (privileged) through distill's TeacherView, as in distill / record_pickup
    import distill as D; policy = D.load_teacher(env, rel(C['teacher_config']), a0.ckpt)
elif a0.ckpt:
    a = SimpleNamespace(steps_per_env=C.get('steps_per_env', 24), lr=3e-4, init_std=C.get('init_std', .1), no_value_clip=True, deployable=False)
    venv, runner = GT.make_runner(env, a, None); runner.load(str(a0.ckpt), map_location=env.device); pol = runner.get_inference_policy(device=env.device)
    policy = lambda: pol(env.get_observations())
if a0.student:
    import distill as D
    ck = torch.load(a0.student, map_location=env.device)
    if ck.get('depth'):
        DX = env.x_depth; assert DX is not None, 'student uses depth images: the config needs extras.student.depth'
        stu = D.StudentCNN(ck['nin'], ck['nout'], ck['hidden'], (DX['H'], DX['W']), aux=ck.get('aux', 0), cams=(ck.get('depth') or {}).get('net_cams', (0, 1))).to(env.device)
    else: stu = D.Student(ck['nin'], ck['nout'], ck['hidden']).to(env.device)
    stu.load_state_dict(ck['student']); stu.eval()
    assert ck['nin'] == env.obs_actor.shape[1], (ck['nin'], env.obs_actor.shape)
    policy = (lambda: stu(env.obs_actor, env.x_depth['obs'])) if ck.get('depth') else (lambda: stu(env.obs_actor))
    if a0.depth_ablate and ck.get('depth'):   # (12-02, user: "how much does the vision (depth camera) play a role in student policy") test-time ablation
        AB = {'first': None}; perm_ = torch.roll(torch.arange(N, device=env.device), 1)   # shuffle = world i sees world i-1's camera stream
        def img_ab():
            img = env.x_depth['obs']; k_ = env.frame[:, None, None, None]; mode = a0.depth_ablate
            if AB['first'] is None and float((img != 0).float().mean()) > .05: AB['first'] = img.clone()   # the first real render (the start view)
            if mode == 'zero': return torch.zeros_like(img)
            if mode == 'freeze': return AB['first'] if AB['first'] is not None else img
            if mode == 'shuffle': return img[perm_]
            if mode == 'shuffle_pre': return torch.where(k_ < a0.ablate_split, img[perm_], img)
            if mode == 'shuffle_post': return torch.where(k_ >= a0.ablate_split, img[perm_], img)
            raise ValueError(mode)
        policy = lambda: stu(env.obs_actor, img_ab())
        print('depth ablation:', a0.depth_ablate, 'split frame', a0.ablate_split, flush=True)
    if ck.get('direct'):   # (12-02, as record_pickup) direct student: every world executes its ABSOLUTE command (env.x_dcmd), no reference / re-anchoring
        assert getattr(env, 'x_direct', False), 'config must have extras.student.direct'
        mu_, sd_ = ck['cmd_mu'].to(env.device), ck['cmd_sd'].to(env.device); pol_d = policy; env.x_dmask = torch.ones(N, dtype=torch.bool, device=env.device)
        def policy():
            y = pol_d(); env.x_dcmd = mu_+sd_*y[:, :env.nu]; env.x_go = y[:, env.nu] > 0; return torch.zeros(N, env.nu, device=env.device)
dev = env.device; m = env.mjm
env.reset_envs(torch.ones(N, dtype=torch.bool, device=dev), frames=torch.full((N,), a0.start_frame, dtype=torch.long, device=dev)); env._launch(env.g_kin); env.obs = env._observe()
if env.obs_mode == 'deployable': env._observe_deployable()
steps = (nfr-1-a0.start_frame)//env.frame_step
_W = getattr(env, 'x_wcv', None)   # (12-02) wcv time warp: the slowed reference clock needs extra control steps (the loop stops when every world is at the end)
if _W is not None and _W.get('wk') is not None: steps += int(math.ceil(max(0, _W['wk']-a0.start_frame)*(1./_W['wrate']-1.)/env.frame_step))+2
tj = json.loads((task/'task.json').read_text()); hold_from = float(tj['pickup']['hold_from_s']); k_hold = int(np.searchsorted(t, hold_from))
z_rest = float(np.asarray(r['pipette_rest'])[2, 3]); th_site = m.site('right_thumb_tip').id
import mujoco
dk = mujoco.MjData(m); dk.qpos[:] = r['qpos_ref'][nfr-1]; mujoco.mj_kinematics(m, dk); ob = m.body('right_object').id
th_ref = dk.xmat[ob].reshape(3, 3).T@(dk.site_xpos[th_site]-dk.xpos[ob])
sx = env.wp.to_torch(env.d.site_xpos)
first_fail = torch.full((N,), -1, dtype=torch.long, device=dev); fail_reason = torch.zeros(N, 2, dtype=torch.long, device=dev)
zmax = torch.zeros(N, device=dev); inhand_max = torch.zeros(N, device=dev); hold_drift = torch.zeros(N, device=dev); rel_hold0 = None
c_np = lambda x: x.detach().cpu().numpy().copy()
TR_ = None
if a0.arm_trace:   # (12-03) active arm (the first arm prefix of active_sides; relabelled L4 scene: R_arm = physical left)
    tr_side = (C['extras'].get('active_sides') or ['right'])[0]; tr_pre = 'R_arm_j' if tr_side == 'right' else 'L_arm_j'; tr_ia = env.x_arm.tolist()
    tr_ai = [env.action_names.index(f'{tr_pre}{j}') for j in range(1, 8)]; TR_ = {'pos': [tr_ia.index(i_) for i_ in tr_ai], 'qi': env.aq[tr_ai], 'c': [], 'q': [], 'k': []}
for i in range(steps):
    if i > 0 and bool((env.frame >= nfr-1).all()): break
    with torch.inference_mode():
        act = policy().clamp(-1, 1) if policy is not None else torch.zeros(N, env.nu, device=dev)
        if a0.handoff_frame is not None: act = torch.where((env.frame < a0.handoff_frame)[:, None], torch.zeros_like(act), act)   # (12-02) scripted approach
        obs, rew, done, ex_ = env.step(act)
    k = env.frame.clamp(max=nfr-1); live = first_fail < 0; f_any = (ex_['reasons'] > 0).any(1)
    newly = f_any & live; first_fail[newly] = k[newly]; fail_reason[newly] = ex_['reasons'][newly].long()
    W, O = env._poses('right'); zmax = torch.maximum(zmax, O[:, 2, 3]-z_rest)
    loc = E.rinv(W)@O; rr = env.rel_ref['right'][k]; ie = (loc[:, :3, 3]-rr[:, :3, 3]).norm(dim=-1)
    inhand_max = torch.where(first_fail < 0, torch.maximum(inhand_max, ie), inhand_max)
    if TR_ is not None: TR_['c'].append(c_np(env.x_tickq[:, TR_['pos']])); TR_['q'].append(c_np(env.qpos[:, TR_['qi']])); TR_['k'].append(c_np(k))
    if int(k[0]) >= k_hold:
        if rel_hold0 is None: rel_hold0 = loc.clone()
        hold_drift = torch.maximum(hold_drift, (loc[:, :3, 3]-rel_hold0[:, :3, 3]).norm(dim=-1))
kend = torch.full((N,), nfr-1, dtype=torch.long, device=dev); W, O = env._poses('right'); Or = E.X.ref_o(env, 'right', kend)
pe = (O[:, :3, 3]-Or[:, :3, 3]).norm(dim=-1); ae = torch.arccos((O[:, :3, 2]*Or[:, :3, 2]).sum(-1).clamp(-1, 1))
loc = E.rinv(W)@O; rr = env.rel_ref['right'][nfr-1]; ipe = (loc[:, :3, 3]-rr[None, :3, 3]).norm(dim=-1); iae = E.rot_angle(loc[:, :3, :3], rr[None, :3, :3].expand(N, 3, 3))
thumb = ((sx[:, th_site]-O[:, :3, 3])[:, None, :]@O[:, :3, :3])[:, 0]; the = (thumb-torch.as_tensor(th_ref, dtype=torch.float32, device=dev)).norm(dim=-1)
tilt = torch.rad2deg(torch.arccos(O[:, 2, 2].clamp(-1, 1)))
c = lambda x: x.cpu().numpy()
gx_ = getattr(env, 'x_goal', None); goal_ = {}
if gx_ is not None and 'W' in gx_:   # (11-26) end state vs extras.goal.target (tracker/glove_final_target.py): pipette in the wrist, wrist in the world, fingers
    Tg_ = gx_['T']; Wt_ = gx_['W']
    goal_ = {'goal_inhand_mm': c((loc[:, :3, 3]-Tg_[None, :3, 3]).norm(dim=-1))*1e3, 'goal_inhand_deg': np.degrees(c(E.rot_angle(loc[:, :3, :3], Tg_[None, :3, :3].expand(N, 3, 3)))),
             'goal_wrist_mm': c((W[:, :3, 3]-Wt_[None, :3, 3]).norm(dim=-1))*1e3, 'goal_wrist_deg': np.degrees(c(E.rot_angle(W[:, :3, :3], Wt_[None, :3, :3].expand(N, 3, 3)))),
             'goal_fingers_deg': np.degrees(c((env.qpos[:, env.aq][:, gx_['ai']]-gx_['q']).abs().mean(1)))}
end_ok = c(first_fail < 0); lifted = c(zmax >= .08); hold = c((pe <= .02) & (ae <= math.radians(15)) & (ipe <= .015) & (iae <= math.radians(15))) & end_ok
thumb_ok = c(the <= .015) & end_ok; succ = end_ok & lifted & hold & thumb_ok
ff = c(first_fail); fr = c(fail_reason)
reasons = Counter(','.join(('pipette:' if j == 0 else 'tube:')+E.FAILURES[fr[w, j]-1] for j in (0, 1) if fr[w, j] > 0) for w in range(N) if ff[w] >= 0)
q = lambda x: [round(float(np.percentile(x, 50)), 1), round(float(np.percentile(x, 90)), 1), round(float(x.max()), 1)] if len(x) else None
res = {'config': str(a0.config), 'task': str(task), 'policy': str(a0.ckpt or a0.student or 'zero residual'), 'voc': a0.voc, 'n': N, 'dr': not a0.no_dr, 'perturb': a0.perturb,
       'holder_random': not a0.no_holder, 'start_frame': a0.start_frame, 'pen_allow': a0.pen_allow,
       'success': int(succ.sum()), 'end_ok': int(end_ok.sum()), 'lifted': int(lifted.sum()), 'hold_ok': int(hold.sum()), 'thumb_ok': int(thumb_ok.sum()),
       'first_fail_s_p10_50_90': [round(float(t[int(np.percentile(ff[ff >= 0], x))]), 2) for x in (10, 50, 90)] if (ff >= 0).any() else None,
       'fail_reasons': reasons.most_common(6),
       'end_mm_p50_p90_max': {'pipette_pos': q(c(pe)[end_ok]*1e3), 'pipette_axis_deg': q(np.degrees(c(ae)[end_ok])), 'inhand_pos': q(c(ipe)[end_ok]*1e3),
                              'inhand_deg': q(np.degrees(c(iae)[end_ok])), 'thumb_vs_ref': q(c(the)[end_ok]*1e3), 'tilt_from_vertical_deg': q(c(tilt)[end_ok]),
                              **{k_: q(v_[end_ok]) for k_, v_ in goal_.items()}},
       'hold_drift_mm_p50_p90_max': q(c(hold_drift)[end_ok]*1e3), 'inhand_err_max_mm_p50_p90_max': q(c(inhand_max)*1e3), 'lift_max_mm_p50': round(float(np.median(c(zmax)))*1e3, 1),
       'pushes': (int(env.x_pert['pushes']) if getattr(env, 'x_pert', None) else 0), 'push_active_frac': (round(env.x_pert['active']/max(1, env.x_pert['steps']), 3) if getattr(env, 'x_pert', None) else 0), 'wall_s': round(time.time()-t_start, 1)}
print(json.dumps(res, indent=1))
if a0.dump_worlds:   # (11-15) per-world outcome and randomisation draws (dr_vec: 0 hand-object friction, 1 furniture friction, 3 pipette mass factor, 7.. kp / kv factors)
    hold_ = c((pe <= .02) & (ae <= math.radians(15)) & (ipe <= .015) & (iae <= math.radians(15)))
    h_ = env.x_hold['stand'] if getattr(env, 'x_hold', None) else None
    np.savez(a0.dump_worlds, end_ok=end_ok, hold=hold_ & end_ok, first_fail=ff, reason=fr, dr_vec=c(env.dr_vec) if env.dr_on else np.zeros((N, 1)),
             place_d=c(h_['d']) if h_ else np.zeros((N, 2)), place_th=c(h_['th']) if h_ else np.zeros(N), meas_d=c(h_['dm']) if h_ else np.zeros((N, 2)),
             inhand_mm=c(ipe)*1e3, inhand_deg=np.degrees(c(iae)), tilt_deg=c(tilt), lift_mm=c(zmax)*1e3, inhand_err_max_mm=c(inhand_max)*1e3, nu=env.nu, action_names=np.array(env.action_names), **goal_,
             **({'torsion_m': c(env.x_tors)} if getattr(env, 'x_tors_rng', None) is not None else {}),   # (12-01) per-world torsion draw (dr.torsion_hand_object [lo, hi])
             **({'arm_cmd_t': np.array(TR_['c']), 'arm_q_t': np.array(TR_['q']), 'arm_k_t': np.array(TR_['k'])} if TR_ is not None else {}),
             **({'lag_d': c(env.x_lag['d']), 'lag_tau': c(env.x_lag['tau']), 'lag_alpha': c(env.x_lag['alpha'])} if getattr(env, 'x_lag', None) is not None else {}),
             **({'wcv_pert': c(env.x_wcv['pert'])} if getattr(env, 'x_wcv', None) is not None else {}), **({'cv_d': c(env.x_cvest['dm']), 'cv_th': c(env.x_cvest['thm'])} if getattr(env, 'x_cvest', None) is not None else {}))   # (12-02) wcv start hand offset (dx, dy, dz m, dyaw rad)
if a0.out: a0.out.parent.mkdir(parents=True, exist_ok=True); a0.out.write_text(json.dumps(res, indent=1)+'\n')
