"""(12-22) Evaluate the GOAL-ONLY student (skills/ihg_student.py) with the teacher's own protocol (skills/eval_ihg.py + the teacher session's
mk_eval_cfg.py / tab136.py): every clip of the 136-clip family --per-goal times, one episode each, deterministic, VOC 0, nominal physics or
(--dr) the original randomisation + pushes; success = no drop + final pipette-in-hand pose within 6 mm / 10 deg (rotation counted over whole
turns) + wrist within 15 mm / 15 deg at the episode end. Layer: EVALUATION on the RL env (MuJoCo Warp).

  --mode student       the student's command (needs --student CKPT)
  --mode teacher       the teacher through its own path (= skills/eval_ihg.py; the reference numbers in this harness)
  --mode teacher_cmd   the teacher's total command sent through the student's motor path (path check: must match 'teacher')
  --mode teacher_cmd_re   same, and the teacher's own bookkeeping (previous action, offsets) recomputed from the command as for a student
The record (--record) has the fields of skills/eval_ihg.py's record, so the teacher session's tab136.py and the 3D replay tools read it.

  .venv-rl-head/bin/python -I skills/eval_ihg_student.py --student runs/.../student_300.pt --per-goal 12 [--dr] [--record REC.npz] [--out SUMMARY.json]"""
import argparse, json, sys
from pathlib import Path
import numpy as np, torch
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent; sys.path.insert(0, str(HERE))
import ihg_student as IS

p = argparse.ArgumentParser(); p.add_argument('--mode', default='student', choices=['student', 'teacher', 'teacher_cmd', 'teacher_cmd_re']); p.add_argument('--student', type=Path)
p.add_argument('--teacher-config', default='tracker/configs/kin_p01L4ihgH136WMn2_left_g3.json'); p.add_argument('--teacher-ckpt', default='tracker/runs/kin_p01L4ihgH136WMn2_left_g3/model_8004698112.pt')
p.add_argument('--base', default='tracker/configs/kin_p01L4ihgH136WMb_left_g3.json'); p.add_argument('--per-goal', type=int, default=12); p.add_argument('--dr', action='store_true'); p.add_argument('--seed', type=int, default=7)
p.add_argument('--record', type=Path); p.add_argument('--contacts', action='store_true', help='record the contact points / volume too (3D replay sidecars)'); p.add_argument('--out', type=Path); p.add_argument('--device', default='cuda:0')
p.add_argument('--clips', help='only these clips, e.g. "0,5,17" (default: all)')
p.add_argument('--light', action='store_true', help='with --record: no joint trajectories in the record (large-sample failure analyses; not for videos / replays)')
p.add_argument('--nom-frac', type=float, default=0., help='(check, with --dr) this share of the worlds gets the nominal physics inside the randomised env (ihg_student.nominal_worlds); 1.0 must reproduce the nominal evaluation')
p.add_argument('--teacher-pose-noise', help='(diagnostic, --mode teacher) "MM,DEG": the teacher\'s pipette-vs-reference error and object block are rebuilt from one noisy pose measurement per step (its own observation takes that error from the true pose)')
p.add_argument('--phase-oracle', action='store_true', help='(diagnostic) the command network of a phase=est student is fed the TRUE reference index instead of its own estimate: what a perfect estimate would give; not a goal-only evaluation'); a = p.parse_args()
P = lambda x: (Path(x) if Path(x).is_absolute() else ROOT/x)
C = IS.eval_config(P(a.teacher_config), a.base); IC = C['ihg']; Gz = np.load(P(IC['goals']), allow_pickle=True); cl, CN = IS.IH.goal_classes(Gz, IC)
clips = np.arange(len(cl)) if not a.clips else np.array([int(x) for x in a.clips.split(',')]); pick = np.repeat(clips, a.per_goal); N = len(pick)
TRc = {k: [] for k in ('w', 'c', 'r', 'q', 'wc', 'ph', 'cm', 'cp', 'cv', 'pb')}; box = {}
def hook():
    env, B = box['env'], box['B']; TRc['w'].append(B.last[:, 2].cpu().numpy()); TRc['c'].append(B.last[:, 0].cpu().numpy()); TRc['r'].append(B.last[:, 1].cpu().numpy())
    if not a.record: return
    if not a.light: TRc['q'].append(env.qpos.float().cpu().numpy())
    TRc['ph'].append(torch.stack([B.phf, B.g_rate], 1).float().cpu().numpy()); TRc['wc'].append(torch.cat([B.spec.dp, B.spec.dr], 1).float().cpu().numpy())
    if a.contacts and B.gV is not None:
        import vega_extras as XE, contact_volume as CV
        cu_, pt_ = XE.contacts(env)[:2]; cu_, pt_ = cu_[:, B.rh], pt_[:, B.rh]; TRc['cm'].append(cu_.cpu().numpy()); TRc['cp'].append(pt_.to(torch.float16).cpu().numpy())
        TRc['cv'].append(CV.hull_volume(pt_*100., cu_, K=int(B.cfg['stab_K'])).float().cpu().numpy())
env, B = IS.make_env(C, N, device=a.device, seed=a.seed, dr=a.dr, voc=0., fixed=pick, hook=hook, nom_frac=a.nom_frac); box['env'], box['B'] = env, B; dev = env.device
teacher = IS.Teacher(env, P(a.teacher_ckpt)) if a.mode != 'student' else None; io = None; stu = None; ck = None
if a.mode != 'teacher':
    ck = torch.load(a.student, map_location=dev, weights_only=False) if a.mode == 'student' else None
    assert ck is None or ck.get('phase') != 'learned', 'a GS2-type checkpoint (one network with a belief output): removed 12-23, see skills/ihg_student.py'
    io = IS.StudentIO(env, B, norm=ck['norm'] if ck else None, noise=ck.get('noise') if ck else None, seed=a.seed, phase=ck.get('phase') if ck else None, est=ck.get('est_cfg') if ck else None, filt=ck.get('filt') if ck else None); est = None
    assert not a.phase_oracle or io.phase == 'est', '--phase-oracle needs a phase=est student'
    if ck is not None:
        assert ck['nin'] == io.nin and ck['nout'] == io.nout, ('student checkpoint does not match this observation', ck['nin'], io.nin)
        stu = IS.StudentNet(io.nin, io.nout, ck['hidden']).to(dev); stu.load_state_dict(ck['student']); stu.eval()
        if io.phase == 'est':
            est = IS.StudentNet(io.nin, int(ck.get('est_nout', 1)), ck['est_hidden']).to(dev); est.load_state_dict(ck['est']); est.eval()
tpn = [float(x) for x in a.teacher_pose_noise.split(',')] if (a.teacher_pose_noise and a.mode == 'teacher') else None; tgen = torch.Generator(device=dev); tgen.manual_seed(a.seed+991)
first = torch.full((N,), -1, dtype=torch.long, device=dev); held = torch.zeros(N, dtype=torch.bool, device=dev); endm = torch.zeros(N, 6, device=dev)
reached = torch.zeros(N, dtype=torch.bool, device=dev); wmax = torch.zeros(N, device=dev); T = int(env.tf_T.max()); prog = torch.zeros(N, 2, device=dev); ones = torch.ones(N, dtype=torch.bool, device=dev)
dr0 = {}; push = torch.zeros(N, 3, device=dev)   # (12-23) with --record --dr: the first episode's randomisation draws, and its pushes (control steps with a push on, the largest force N / torque Nm)
if a.record and a.dr:
    L_ = getattr(env, 'x_lag', None); z_ = np.zeros(N, np.float32)
    dr0 = dict(dr_vec=env.dr_vec.float().cpu().numpy(), dr_tors=env.x_tors.float().cpu().numpy() if getattr(env, 'x_tors', None) is not None else z_, dr_pdiam=env.x_pdiam.float().cpu().numpy(),
               dr_lag_d=L_['d'].float().cpu().numpy() if L_ else z_, dr_lag_tau=L_['tau'].float().cpu().numpy() if L_ else z_[:, None], dr_lag_alpha=L_['alpha'].float().cpu().numpy() if L_ else z_[:, None], dr_joff=env.joff.float().cpu().numpy())
with torch.inference_mode():
    for t in range(T+2):
        rch, wm_, pr_ = B.reached.clone(), B.wmax.clone(), torch.stack([B.prog, B.pmax], 1)
        if a.mode == 'teacher':
            ob = env.get_observations()
            if tpn is not None:
                if t == 0: IS.teacher_obs_pose_noise(env, B, 0., 0., tgen, check=True)
                ob = ob.clone(); ob['policy'] = IS.teacher_obs_pose_noise(env, B, tpn[0], tpn[1], tgen)
            obs, rew, done, ex = env.step(teacher.venv.full(teacher.pol(ob)))
        elif a.mode == 'student':
            if est is not None: io.est_update(est(io.est_obs)[:, 0], ones if a.phase_oracle else None)   # the student's own estimate of the index (its recurrent state); the true index is recorded next to it, fed only with --phase-oracle
            y = stu(io.obs)
            if io.phase and a.record: TRc['pb'].append(torch.stack([(env.episode_length_buf.float()-io.w) if est is not None else io.phi, B.phf], 1).float().cpu().numpy())
            obs, rew, done, ex = io.step(io.to_cmd(y)); io.observe()
        else: A = teacher(); obs, rew, done, ex = io.step(io.label(A), A, ones if a.mode == 'teacher_cmd' else None); io.observe()
        Pp = getattr(env, 'x_pert', None)
        if Pp is not None and dr0:
            act_ = (Pp['t'] < Pp['T']) & (first < 0)[:, None]; push[:, 0] += act_.any(1).float()
            push[:, 1] = torch.maximum(push[:, 1], (Pp['W'][..., :3].norm(dim=-1)*act_).amax(1)); push[:, 2] = torch.maximum(push[:, 2], (Pp['W'][..., 3:].norm(dim=-1)*act_).amax(1))
        new = done & (first < 0)
        if bool(new.any()): first[new] = t+1; held[new] = ex['success'][new]; endm[new] = B.last[new]; reached[new] = (rch | B.reached)[new]; wmax[new] = torch.maximum(wm_, B.wmax)[new]; prog[new] = pr_[new]
        if bool((first >= 0).all()): break
S = B.cfg['success']; pt, rt = B._tol(S); pt, rt = pt.cpu().numpy()*1e3, np.degrees(rt.cpu().numpy())
first, held, endm, reached, wmax, prog = first.cpu().numpy(), held.cpu().numpy(), endm.cpu().numpy(), reached.cpu().numpy(), wmax.cpu().numpy(), prog.cpu().numpy()
pose = held & (endm[:, 0] < pt) & (endm[:, 1] < rt); ok = pose & (endm[:, 2] < S['wrist_mm']) & (endm[:, 3] < S['wrist_deg'])
tall = (endm[:, 5] >= 5) & ((endm[:, 4] >= 6) if (B.tips or {}).get('palm') else True)
if B.tips is not None and B.tips['success']: ok = ok & tall
c_ = cl[pick]; lab = B.ref_labels; who = {'student': 'student '+str(a.student), 'teacher': 'teacher (own path)'+(' with pipette pose noise %g mm / %g deg on its error channel' % tuple(tpn) if tpn else ''), 'teacher_cmd': 'teacher command through the student path', 'teacher_cmd_re': 'teacher command through the student path, bookkeeping recomputed'}[a.mode]
if io is not None and io.phase: who += ' | phase ' + io.phase + (' (the TRUE reference index is fed: not a goal-only student)' if io.phase == 'oracle' else ' but the TRUE reference index is fed (diagnostic, not a goal-only evaluation)' if a.phase_oracle else ' (own estimate)')
print('ihg student eval: %s | %s | %d clips x %d = %d worlds | seed %d' % (who, 'DR + pushes' if a.dr else 'nominal', len(clips), a.per_goal, N, a.seed))
print('ALL  with wrist %5.1f | pose only %5.1f | held %5.1f | reached during the episode %5.1f' % (100*ok.mean(), 100*pose.mean(), 100*held.mean(), 100*reached.mean()))
rows = []
for c, nm in enumerate(CN):
    s_ = c_ == c
    if not s_.any(): continue
    h = held[s_]; e_ = endm[s_][h] if h.any() else np.full((1, 6), np.nan)
    rows.append(dict(cls=nm, n=int(s_.sum()), success=float(ok[s_].mean()), pose=float(pose[s_].mean()), held=float(h.mean()), reached=float(reached[s_].mean()), end_rel_mm=float(np.median(e_[:, 0])), end_rel_deg=float(np.median(e_[:, 1])),
                     end_wrist_mm=float(np.median(e_[:, 2])), end_wrist_deg=float(np.median(e_[:, 3])), end_s=float(np.median(first[s_])*.02)))
    r = rows[-1]; print('   %-10s n %4d | with wrist %5.1f | pose only %5.1f | held %5.1f | end rel p50 %5.1f mm %5.1f deg | wrist p50 %5.1f mm %5.1f deg | episode p50 %4.1f s' % (
        nm, r['n'], 100*r['success'], 100*r['pose'], 100*r['held'], r['end_rel_mm'], r['end_rel_deg'], r['end_wrist_mm'], r['end_wrist_deg'], r['end_s']))
per = [(int(g), int(ok[pick == g].sum()), int((pick == g).sum())) for g in clips]
print('   clips at full %d | at zero %d | below 75 %%: %s' % (sum(k_ == n_ for _, k_, n_ in per), sum(k_ == 0 for _, k_, n_ in per), ' '.join('%d:%d' % (g, k_) for g, k_, n_ in per if k_ < .75*n_)))
if a.record:
    a.record.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.record, qpos=np.stack(TRc['q']).astype(np.float32) if TRc['q'] else np.zeros((1, N, 1), np.float32), wrist=np.stack(TRc['w']), rel_mm=np.stack(TRc['c']), rel_deg=np.stack(TRc['r']), pick=pick, cls=c_, cls_names=np.array(CN), prog=prog, first=first,
                        held=held, ok=ok, tips_all=tall, end_contacts=endm[:, 4], end_tips=endm[:, 5], goalL=Gz['L'][pick], goal_q=Gz['q'][pick], start_j=Gz['j'][pick], tol_mm=pt, tol_deg=rt, ckpt=str(a.student if a.mode == 'student' else a.teacher_ckpt),
                        mode=a.mode, voc=0., dr=a.dr, wrist_cmd=np.stack(TRc['wc']), ph=np.stack(TRc['ph']), end_wrist_mm=endm[:, 2], end_wrist_deg=endm[:, 3], **dr0, **({'push': push.cpu().numpy()} if dr0 else {}), **({'phase_belief': np.stack(TRc['pb'])} if TRc['pb'] else {}),
                        **({'ct_mask': np.stack(TRc['cm']), 'ct_pts': np.stack(TRc['cp']), 'ct_vol': np.stack(TRc['cv']), 'ct_links': np.array([env.x_link_names[int(i)] for i in B.rh]), 'ct_vgoal': B.gV[B.fixed].cpu().numpy(), 'ct_K': int(B.cfg['stab_K'])} if TRc['cm'] else {}))
    print('recorded', a.record)
if a.out:
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(dict(mode=a.mode, student=str(a.student), dr=a.dr, seed=a.seed, per_goal=a.per_goal, worlds=N, success=float(ok.mean()), pose=float(pose.mean()), held=float(held.mean()), rows=rows,
                                     per_clip=[dict(clip=g, label=lab[g] if lab else None, ok=k_, n=n_) for g, k_, n_ in per]), indent=1))
