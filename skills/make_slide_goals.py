"""(12-08, user: "let's use this reference to training a vertical up motion from the beginning pose from a random pipette position in hand")
Many starts + slide goals in the user's basic holding pose (CSV), batch version of skills/hp_ref_poses.py (same fit / settle):
  wrist   = the demo start's arm pose (skills/data/demo_ref_v2_start.npz), fixed for every start
  start   = HandFit of the CSV pose at part (demo part + dz) and roll (demo roll + dr), (dz, dr) on a grid or random (--n-random), settled in
            physics (pin 0.3 s, free --free-s, close-until-contact, palm push); kept only with palm + 5 distal touching and drift <= --max-drift
  goals   = per kept start, the settled relation slid by each of --slides-mm (signed like hp_ref_poses --axial-mm: + = the fist moves towards the
            pipette's +z (plunger) = vertical UP in the user's convention (12-09: the hand moves up the pipette; the pipette moves tip-ward
            through the hand); - = vertical DOWN), refit (cross shift / tilt <= 5 mm /
            5 deg), settled without the palm push; kept with palm + 5 distal touching
Outputs (the starts / goals formats of skills/inhand_goal.py): <out>_start.npz (qpos (S, nq), cmd (S, nu), part_mm, roll_deg) and
<out>_goal.npz (j, kind 0, value = the requested slide mm, L / q = the settled goal relation / fingers, qpos = the settled goal state, ctrl,
dz_world_mm, axis_up, slide_settled_mm, info). Parallel over (dz, dr) with --procs workers.
   .venv-rl-head/bin/python -I skills/make_slide_goals.py skills/data/vup_rand --slides-mm=10,15,20,25,30 --dz-mm -30:30:5 --dr-deg -20:20:10 --procs 30"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT/'skills'))
G = {}


def rng_list(s):   # 'a:b:step' or 'x,y,z'
    if ':' in s: a_, b_, st_ = (float(x) for x in s.split(':')); return list(np.arange(a_, b_+1e-9, st_))
    return [float(x) for x in s.split(',')]


HOOK = tuple('right_object_%d' % i for i in range(26, 36))   # the finger-rest plate on top of the pipette (x 1..32 mm, z 100..114 mm; = pickup_power_grip.HOOK without the ejector flange)


def init(free_s, task, w_vol=0., vol_ref=30., picks=None, max_dev=np.inf, max_tdev=np.inf, thumb_inits=0, min_sep=0., n_settle=3, tips_off_hook=False):
    import mujoco
    from hand_pose_grip import HandFit, load_pose
    from scipy.spatial.transform import Rotation as Rot
    m = mujoco.MjModel.from_xml_path(str(ROOT/task/'scene.xml')); d = mujoco.MjData(m)
    acts = [m.actuator(i).name for i in range(m.nu)]; fin = [i for i, n in enumerate(acts) if n.startswith('r_')]; fn = [acts[i] for i in fin]
    fq = np.array([m.jnt_qposadr[m.actuator_trnid[i, 0]] for i in fin]); arm = [acts.index(f'R_arm_j{j}') for j in range(1, 8)]
    va = np.array([m.jnt_dofadr[m.actuator_trnid[i, 0]] for i in arm])
    base = load_pose(ROOT/'skills/data/wuji_left_hand_pose_20261204_164600.csv', fn); hf = HandFit(m, mujoco.MjData(m), fq, fn, base, squeeze=.15, w_vol=w_vol, vol_ref=vol_ref)
    H = np.load(ROOT/'skills/data/skill_starts_hp.npz', allow_pickle=True); Lb = H['hp_L_base']
    wb, ob = m.body('right_wrist').id, m.body('right_object').id; oq = int(m.jnt_qposadr[m.body('right_object').jntadr[0]]); ov = int(m.jnt_dofadr[m.body('right_object').jntadr[0]])
    pc = int(m.jnt_qposadr[m.joint('pc_x').id]); must_g = [hf.hand[i] for i in hf.must]
    # (12-09) the training reward's contact volume (skills/contact_volume.py): geom / pair margins raised to 1 mm, per hand link the mean
    # contact point within 1 mm, convex hull. Scored on a copy of the model so the settle physics is untouched.
    m2 = mujoco.MjModel.from_xml_path(str(ROOT/task/'scene.xml')); m2.geom_margin[:] = np.maximum(m2.geom_margin, 1e-3)
    if m2.npair: m2.pair_margin[:] = np.maximum(m2.pair_margin, 1e-3)
    def sub(r):
        s_ = {r}
        for b in range(m2.nbody):
            q_ = b
            while q_ > 0:
                if q_ in s_: s_.add(b); break
                q_ = int(m2.body_parentid[q_])
        return s_
    vr = dict(m=m2, d=mujoco.MjData(m2), hand=sub(m2.body('right_wrist').id), pip=sub(m2.body('right_object').id) | sub(m2.body('plunger_carrier').id))
    Sd = np.load(ROOT/'skills/data/demo_ref_v2_start.npz'); qd, cd = Sd['qpos'][0].astype(float), Sd['cmd'][0].astype(float)
    def T(b): X = np.eye(4); X[:3, :3] = d.xmat[b].reshape(3, 3); X[:3, 3] = d.xpos[b]; return X
    d.qpos[:] = qd; mujoco.mj_kinematics(m, d); Wd = T(wb); Ld = np.linalg.inv(Wd)@T(ob); hf.use_arm(qd); zd, _ = hf.part(Ld); rd = hf.roll(Ld)
    G.update(mujoco=mujoco, Rot=Rot, m=m, d=d, fin=fin, fq=fq, arm=arm, va=va, hf=hf, Lb=Lb, wb=wb, ob=ob, oq=oq, ov=ov, pc=pc, must_g=must_g, qd=qd, cd=cd, zd=zd, rd=rd, T=T, free_s=free_s, base=base, vr=vr, picks=list(picks) if picks else [(w_vol, 1., 0., 1.)], max_dev=max_dev, max_tdev=max_tdev, thumb_inits=thumb_inits, min_sep=min_sep, n_settle=n_settle)
    hf.opp_hold_z = not (min_sep > 0)   # (12-10) one-step thumb-opposite mode: the thumb height is free (the volume term picks it)
    if tips_off_hook: assert len(hf.set_tip_excl(HOOK)) == len(HOOK), 'hook geoms missing from the hand pairs'   # (12-10, user) every distal link must touch the body / plunger, the hook alone does not count


def state(qarm, qf, L):
    g = G; q = qarm.copy(); q[g['fq']] = qf; g['d'].qpos[:] = q; g['mujoco'].mj_kinematics(g['m'], g['d']); O = g['T'](g['wb'])@L; oq, pc = g['oq'], g['pc']
    q[oq:oq+3] = O[:3, 3]; qt = np.zeros(4); g['mujoco'].mju_mat2Quat(qt, O[:3, :3].reshape(-1)); q[oq+3:oq+7] = qt; q[pc:pc+3] = O[:3, 3]; q[pc+3:pc+6] = g['Rot'].from_matrix(O[:3, :3]).as_euler('XYZ'); return q


def touching():
    g = G; m, d, hf = g['m'], g['d'], g['hf']; got = np.zeros(6, bool)
    for i in range(d.ncon):
        c = d.contact[i]; g1, g2 = int(c.geom1), int(c.geom2)
        b1, b2 = m.geom_bodyid[g1], m.geom_bodyid[g2]
        for k, gk in enumerate(g['must_g']):   # (12-09) by LINK (body): the glove hand has several geoms per link
            bk = m.geom_bodyid[gk]
            if k > 0 and (g1 in hf.tip_excl or g2 in hf.tip_excl): continue   # (12-10) a distal link on the hook does not count (it must also touch the body / plunger)
            if (b1 == bk and b2 in hf.pip_bodies) or (b2 == bk and b1 in hf.pip_bodies): got[k] = True
    return got


def settle(q, ctrl, palm_push, pin_s=.3, close=.35):   # = hp_ref_poses.settle
    g = G; mj, m, d, hf, T = g['mujoco'], g['m'], g['d'], g['hf'], g['T']; wb, ob, oq, ov, fin, arm = g['wb'], g['ob'], g['oq'], g['ov'], g['fin'], g['arm']
    mj.mj_resetData(m, d); d.qpos[:] = q; d.ctrl[:] = ctrl; mj.mj_forward(m, d); p0 = q[oq:oq+7].copy(); add = np.zeros(5); push = [0.]
    jp = np.zeros((3, m.nv)); jr = np.zeros((3, m.nv)); mj.mj_jacBody(m, d, jp, jr, wb); Ja = np.r_[jp, jr][:, g['va']]
    dn = T(wb)[:3, :3]@hf.palm_dir(np.linalg.inv(T(wb))@T(ob))*1e-3; mj.mj_forward(m, d)
    dqa = Ja.T@np.linalg.solve(Ja@Ja.T+1e-6*np.eye(6), np.r_[dn, 0, 0, 0])
    def close_step(t):
        if t % 4: return
        got = touching()
        for f in range(5):
            if not got[1+f] and add[f] < close: add[f] += .015; d.ctrl[fin] = np.clip(d.ctrl[fin]+.015*hf.press_dir_at(d.qpos, f), hf.lo, hf.hi)
        if palm_push and not got[0] and push[0] < 5.: push[0] += 1.; d.ctrl[arm] += dqa
    for t in range(int(round(pin_s/m.opt.timestep))): mj.mj_step(m, d); d.qpos[oq:oq+7] = p0; d.qvel[ov:ov+6] = 0.; close_step(t)
    mj.mj_forward(m, d); L_pin = np.linalg.inv(T(wb))@T(ob)
    for t in range(int(round(g['free_s']/m.opt.timestep))): mj.mj_step(m, d); close_step(t)
    mj.mj_forward(m, d); L1 = np.linalg.inv(T(wb))@T(ob); got = touching()
    drift = (float(np.linalg.norm(L1[:3, 3]-L_pin[:3, 3])*1e3), float(np.degrees(np.linalg.norm(g['Rot'].from_matrix(L_pin[:3, :3].T@L1[:3, :3]).as_rotvec()))))
    return dict(q=d.qpos.copy(), ctrl=d.ctrl.copy(), L=L1, got=got, drift=drift)


def twist_deg(La, Lb):   # turn of the pipette about its own z from La to Lb (deg, + = counter-clockwise seen from the plunger end)
    R_ = La[:3, :3].T@Lb[:3, :3]; return float(np.degrees(np.arctan2(R_[1, 0]-R_[0, 1], R_[0, 0]+R_[1, 1])))


def grip_stats(q):   # (12-09) settled grip: contact-polyhedron volume (cm^3; vol = the reward's definition, vol_np = HandFit.contact_volume), mean |finger - CSV pose| (rad), links within 1 mm
    g = G; hf = g['hf']; d = hf.d; d.qpos[:] = q; g['mujoco'].mj_kinematics(hf.m, d); D, P = hf.dists(points=True)
    e = np.abs(q[g['fq']]-hf.base); eo, _, zt = hf.thumb_opp(P); _, _, zi = (lambda P_: (0, 0, float((hf.T(hf.ob)[:3, :3].T@(P_[hf.tips[1], 3:]-hf.T(hf.ob)[:3, 3]))[2])))(P)
    return dict(sep=float(180.-abs(np.degrees(eo))), dzt=float((zt-zi)*1e3), vol=reward_volume(q), vol_np=hf.contact_volume(D, P), dev=float(e.mean()), dev_f=float(e[~hf.thumb].mean()), dev_t=float(e[hf.thumb].mean()),
                nlink=int((D < hf.vol_margin*1e-3).sum()))


def reward_volume(q):   # cm^3, the skills/contact_volume.py definition (= the training reward's reference)
    from scipy.spatial import ConvexHull
    v = G['vr']; m2, d2 = v['m'], v['d']; d2.qpos[:] = q; G['mujoco'].mj_fwdPosition(m2, d2); acc = {}
    for i in range(d2.ncon):
        c = d2.contact[i]
        if c.dist > 1e-3: continue
        b1, b2 = int(m2.geom_bodyid[c.geom1]), int(m2.geom_bodyid[c.geom2])
        k = b1 if (b1 in v['hand'] and b2 in v['pip']) else b2 if (b2 in v['hand'] and b1 in v['pip']) else None
        if k is not None: acc.setdefault(k, []).append(c.pos.copy())
    if len(acc) < 4: return 0.
    try: return float(ConvexHull(np.array([np.mean(x, 0) for x in acc.values()])).volume*1e6)
    except Exception: return 0.


def job(args):
    """(12-09, contact volume) every grip (start and each goal) is fitted + settled once per candidate in G['picks'] = (w_vol, thumb CSV-sigma
    multiplier, w_opp); kept = the valid candidate with the largest SETTLED contact volume.
    Plain / volume mode (min_sep 0): valid = palm + 5 distal in contact, drift <= max_drift, and a volume candidate's mean |finger - CSV| within
    max(max_dev, the plain fit's) (thumb: max(max_tdev, the plain fit's)). picks = [w_vol] (one candidate) reproduces the single fit.
    (12-10) ONE-STEP thumb-opposite mode (min_sep > 0): each pick is ONE optimisation (touch + CSV prior on the index / middle / ring / little
    fingers + a loose thumb prior + the thumb contact opposite the index contact (no height hold: the height comes from the volume term) + the
    contact volume) solved from 1 + thumb_inits thumb starting offsets; the n_settle fits with the thumb >= min_sep from the index and the largest
    fitted volume are settled; valid also needs the thumb >= min_sep after settle and absolute caps (other fingers max_dev, thumb max_tdev)."""
    dz, dr, slides, max_drift, kind = args; g = G; hf, fin = g['hf'], g['fin']; t0 = time.time(); mj = g['mujoco']; picks, max_dev = g['picks'], g['max_dev']
    nI, min_sep = g.get('thumb_inits', 0), g.get('min_sep', 0.); tj = np.where(hf.thumb)[0]
    rng = np.random.default_rng(abs(hash((round(dz, 4), round(dr, 4)))) % (2**32))
    best = lambda C: max(C, key=lambda c: (c['ok'], c['st']['vol'])) if C else None
    def dev_ok(C, w, st):
        if min_sep > 0: return st['dev_f'] <= max_dev and st['dev_t'] <= g['max_tdev']
        if w == picks[0]: return True
        b = C[0]['st'] if C and C[0]['w'] == picks[0] else None
        return st['dev_f'] <= max(max_dev, b['dev_f'] if b else max_dev) and st['dev_t'] <= max(g['max_tdev'], b['dev_t'] if b else g['max_tdev'])
    def grips(Lfit, q_from, cmd_from, palm_push):
        fits, err = [], None
        for w in picks:
            hf.w_vol, hf.w_opp = w[0], w[2]; hf.set_thumb(w[1], w[3] if len(w) > 3 else 1.)
            for th in [None]+[rng.uniform(-.6, .6, len(tj)) for _ in range(nI)]:
                x0 = None
                if th is not None: x0 = np.zeros(4+len(hf.fa)); x0[4+tj] = th
                try: f = hf.fit(Lfit, x0=x0)
                except Exception as e: err = e; continue
                hf.set(f['qf'], f['L']); _, P = hf.dists(points=True); f['sep_fit'] = 180.-abs(np.degrees(hf.thumb_opp(P)[0])); f['w'] = w; fits.append(f)
        if min_sep > 0: fits = sorted([f for f in fits if f['ok'] and f['sep_fit'] >= min_sep], key=lambda f: -f['vol'])[:g.get('n_settle', 3)]
        C = []
        for f in fits:
            w = f['w']
            try:
                hf.w_vol, hf.w_opp = w[0], w[2]; hf.set_thumb(w[1], w[3] if len(w) > 3 else 1.); cmd = cmd_from.copy(); cmd[fin] = hf.command(f['qf'], f['L'])
                s_ = settle(state(q_from, f['qf'], f['L']), cmd, palm_push); st = grip_stats(s_['q'])
            except Exception as e: err = e; continue
            C.append(dict(w=w, f=f, s=s_, st=st, ok=bool(s_['got'].all() and s_['drift'][0] <= max_drift and (min_sep <= 0 or st['sep'] >= min_sep) and dev_ok(C, w, st))))
        return C, err
    hf.use_arm(g['qd'])   # (12-09) every start fit from the demo arm (before: the previous job's settled arm, so results depended on the job order)
    hf.shift_max, hf.tilt_max = .015, np.radians(25)   # HandFit defaults for the start fit (hp_ref_poses)
    L0 = hf.place(g['Lb'], g['zd']+dz*1e-3, g['rd']+dr, False); C, err = grips(L0, g['qd'], g['cd'], True)
    c = best(C)
    if c is None: return dict(dz=dz, dr=dr, ok=False, why=('start: no thumb-opposite fit' if min_sep > 0 and err is None else 'start fit/settle: %r' % err))
    f0, s0 = c['f'], c['s']
    out = dict(dz=dz, dr=dr, start_contacts=int(s0['got'].sum()), start_drift=s0['drift'], ok=c['ok'], goals=[])
    if not out['ok']:
        out['why'] = ('start contacts %d/6 drift %.1f mm' % (s0['got'].sum(), s0['drift'][0])) if not (s0['got'].all() and s0['drift'][0] <= max_drift) else \
            'start thumb not opposite after settle' if (min_sep > 0 and c['st']['sep'] < min_sep) else 'start CSV deviation'
        return out
    out['start'] = dict(q=s0['q'], ctrl=s0['ctrl'], L=s0['L'], vol_fit=f0['vol'], w_pick=c['w'], **c['st']); hf.use_arm(s0['q']); z0, _ = hf.part(s0['L'])
    for sl in slides:
        hf.shift_max, hf.tilt_max = 5e-3, np.radians(5.); Lreq = hf.slide(s0['L'], -sl*1e-3) if kind == 'axial' else hf.turn(s0['L'], np.radians(sl))
        C, err = grips(Lreq, s0['q'], s0['ctrl'], False); c = best(C)
        if c is None: out['goals'].append(dict(slide=sl, ok=False, why=repr(err))); continue
        fg, sg = c['f'], c['s']
        d = g['d']; d.qpos[:] = s0['q']; mj.mj_kinematics(g['m'], d); P0 = g['T'](g['ob']); d.qpos[:] = sg['q']; mj.mj_kinematics(g['m'], d); Pg = g['T'](g['ob'])
        zf = lambda L: -(L[:3, 2]@L[:3, 3])
        out['goals'].append(dict(slide=sl, ok=c['ok'], q=sg['q'], ctrl=sg['ctrl'], L=sg['L'], contacts=int(sg['got'].sum()), drift=sg['drift'], dz_world_mm=float((Pg[2, 3]-P0[2, 3])*1e3),
                                 axis_up=float(P0[2, 2]), slide_settled_mm=float((hf.part(sg['L'])[0]-z0)*1e3), slide_wrist_mm=float((zf(sg['L'])-zf(s0['L']))*1e3),
                                 twist_settled_deg=twist_deg(s0['L'], sg['L']), vol_fit=fg['vol'], w_pick=c['w'], **c['st']))
    hf.set_thumb(1.); hf.w_opp = 0.; out['secs'] = time.time()-t0; return out


def main():
    p = argparse.ArgumentParser(); p.add_argument('out'); p.add_argument('--slides-mm', default='-10,-15,-20,-25,-30'); p.add_argument('--dz-mm', default='-30:30:5')
    p.add_argument('--dr-deg', default='-20:20:10'); p.add_argument('--n-random', type=int, default=0, help='random (dz, dr) in the ranges instead of the grid')
    p.add_argument('--free-s', type=float, default=1.5); p.add_argument('--max-drift', type=float, default=3.); p.add_argument('--procs', type=int, default=8)
    p.add_argument('--task', default='tasks/task_p01L4vtec_left_take4'); p.add_argument('--seed', type=int, default=0)
    p.add_argument('--w-vol', type=float, default=0., help='(12-09) contact-polyhedron volume residual weight in the grip fits (0 = off)'); p.add_argument('--vol-ref', type=float, default=30., help='cm^3')
    p.add_argument('--vol-pick', default='', help='(12-09) comma list of volume weights: fit + settle each, keep the valid one with the largest settled contact volume')
    p.add_argument('--max-csv-dev', type=float, default=np.inf, help='(12-09) volume candidates: mean |finger - CSV pose| (rad) of the 16 non-thumb joints at most max(this, the plain fit\'s)')
    p.add_argument('--thumb-inits', type=int, default=0, help='(12-10) extra random thumb starting offsets per fit (multi-start)')
    p.add_argument('--min-thumb-sep', type=float, default=0., help='(12-10) one-step thumb-opposite mode: the thumb contact at least this many deg round the barrel from the index contact (180 = opposite), fitted AND settled')
    p.add_argument('--n-settle', type=int, default=3, help='(12-10) thumb-opposite mode: settle this many best fits')
    p.add_argument('--jobs-from', default='', help='(12-10) npz with part_mm / roll_deg: run exactly these (dz, dr)')
    p.add_argument('--tips-off-hook', type=int, default=1, help='(12-10, user) 1: each fingertip must touch the body or the plunger; a fingertip on the hook (right_object_26..35) alone does not count (the hook may be touched as well)')
    p.add_argument('--max-thumb-dev', type=float, default=np.inf, help='(12-09) volume candidates: mean |thumb - CSV pose| (rad) of the 4 thumb joints at most max(this, the plain fit\'s)')
    p.add_argument('--kind', default='axial', choices=['axial', 'roll'], help='(12-09) roll: --slides-mm are TURN angles in deg about the barrel axis (+ = counter-clockwise seen from the plunger end, HandFit.turn)'); a = p.parse_args()
    picks = [tuple(float(y) for y in (x.split(':')+['1', '0', '1'][len(x.split(':'))-1:])[:4]) for x in a.vol_pick.split(',')] if a.vol_pick else None   # 'w[:thumb_sigma_mult[:w_opp[:finger_sigma_mult]]]'
    slides = rng_list(a.slides_mm); DZ, DR = rng_list(a.dz_mm), rng_list(a.dr_deg)
    if a.jobs_from:
        Jf = np.load(a.jobs_from); jobs = [(float(z), float(r_), slides, a.max_drift, a.kind) for z, r_ in zip(Jf['part_mm'], Jf['roll_deg'])]
    elif a.n_random:
        r = np.random.default_rng(a.seed); jobs = [(float(r.uniform(min(DZ), max(DZ))), float(r.uniform(min(DR), max(DR))), slides, a.max_drift, a.kind) for _ in range(a.n_random)]
    else: jobs = [(dz, dr, slides, a.max_drift, a.kind) for dz in DZ for dr in DR]
    import multiprocessing as mp
    t0 = time.time()
    with mp.get_context('fork').Pool(a.procs, initializer=init, initargs=(a.free_s, a.task, a.w_vol, a.vol_ref, picks, a.max_csv_dev, a.max_thumb_dev, a.thumb_inits, a.min_thumb_sep, a.n_settle, bool(a.tips_off_hook))) as pool: res = list(pool.imap(job, jobs))
    init(a.free_s, a.task, a.w_vol, a.vol_ref, picks, a.max_csv_dev, a.max_thumb_dev, a.thumb_inits, a.min_thumb_sep, a.n_settle, bool(a.tips_off_hook)); fn = [G['m'].actuator(i).name for i in G['fin']]
    S, Gl = [], []
    for r_ in res:
        if not r_['ok']: continue
        j = len(S); S.append(dict(r_['start'], part_mm=r_['dz'], roll_deg=r_['dr']))
        for gg in r_['goals']:
            if gg.get('ok'): Gl.append(dict(gg, j=j))
    print('starts kept %d / %d; goals kept %d / %d (%.0f s)' % (len(S), len(res), len(Gl), sum(len(r_['goals']) for r_ in res if r_['ok']), time.time()-t0))
    why = {}
    for r_ in res:
        if not r_['ok']: k = r_.get('why', '?').split(' drift')[0]; why[k] = why.get(k, 0)+1
    print('start rejects:', why)
    for sl in slides:
        gs = [x for x in Gl if x['slide'] == sl]
        if gs: print('  %s %+.0f: %d goals | settled slide p50 %.1f mm, twist p50 %+.1f deg, world dz p50 %+.1f mm' % (a.kind, sl, len(gs), np.median([x['slide_settled_mm'] for x in gs]), np.median([x['twist_settled_deg'] for x in gs]), np.median([x['dz_world_mm'] for x in gs])))
    pc = lambda v: '%.1f / %.1f / %.1f' % tuple(np.percentile(v, [10, 50, 90]))
    if picks: print('picked (w_vol, thumb sigma x) (starts / goals):', {w: (sum(tuple(s['w_pick']) == w for s in S), sum(tuple(x['w_pick']) == w for x in Gl)) for w in picks})
    print('thumb vs index round the barrel (180 = opposite) p10/50/90: starts %s, goals %s | thumb above the index contact mm p50: starts %.0f, goals %.0f' % (pc([s['sep'] for s in S]), pc([x['sep'] for x in Gl]) if Gl else '-', np.median([s['dzt'] for s in S]), np.median([x['dzt'] for x in Gl]) if Gl else 0))
    print('mean |thumb - CSV| rad p50 / p90: starts %.3f / %.3f, goals %.3f / %.3f' % (np.median([s['dev_t'] for s in S]), np.percentile([s['dev_t'] for s in S], 90), np.median([x['dev_t'] for x in Gl]) if Gl else 0, np.percentile([x['dev_t'] for x in Gl], 90) if Gl else 0))
    print('nearest-point volume (fit objective) cm^3 p10/50/90: fit starts %s, goals %s | settled starts %s, goals %s' % (pc([s['vol_fit'] for s in S]), pc([x['vol_fit'] for x in Gl]) if Gl else '-', pc([s['vol_np'] for s in S]), pc([x['vol_np'] for x in Gl]) if Gl else '-'))
    print('w_vol %g | settled REWARD contact volume cm^3 p10/50/90: starts %s, goals %s | links within 1 mm p50: starts %.0f, goals %.0f | mean |finger - CSV| rad p50: starts %.3f, goals %.3f'
          % (a.w_vol, pc([s['vol'] for s in S]), pc([x['vol'] for x in Gl]) if Gl else '-', np.median([s['nlink'] for s in S]), np.median([x['nlink'] for x in Gl]) if Gl else 0,
             np.median([s['dev'] for s in S]), np.median([x['dev'] for x in Gl]) if Gl else 0))
    assert S and Gl, 'nothing kept'
    np.savez_compressed(a.out+'_start.npz', qpos=np.array([s['q'] for s in S]), cmd=np.array([s['ctrl'] for s in S]), part_mm=np.array([s['part_mm'] for s in S]), roll_deg=np.array([s['roll_deg'] for s in S]),
                        vol_cm3=np.array([s['vol'] for s in S]), vol_np_cm3=np.array([s['vol_np'] for s in S]), vol_fit_cm3=np.array([s['vol_fit'] for s in S]), w_pick=np.array([s['w_pick'] for s in S]), thumb_index_sep_deg=np.array([s['sep'] for s in S]), thumb_above_index_mm=np.array([s['dzt'] for s in S]), csv_dev_thumb_rad=np.array([s['dev_t'] for s in S]), csv_dev_rad=np.array([s['dev'] for s in S]), n_links=np.array([s['nlink'] for s in S]))
    info = dict(finger_names=fn, source='make_slide_goals.py', kind=a.kind, slides_mm=slides, dz_mm=a.dz_mm, dr_deg=a.dr_deg, n_random=a.n_random, thumb_inits=a.thumb_inits, min_thumb_sep=a.min_thumb_sep, w_vol=a.w_vol, vol_ref=a.vol_ref, vol_pick=picks, max_csv_dev=a.max_csv_dev, max_thumb_dev=a.max_thumb_dev, tips_off_hook=bool(a.tips_off_hook), sign='value + = the fist moves towards the pipette +z (plunger) = vertical UP (user convention: the hand moves up the pipette); - = vertical DOWN')
    np.savez_compressed(a.out+'_goal.npz', j=np.array([x['j'] for x in Gl]), kind=np.full(len(Gl), 0 if a.kind == 'axial' else 1), value=np.array([x['slide'] for x in Gl]), L=np.array([x['L'] for x in Gl]),
                        q=np.array([x['q'][G['fq']] for x in Gl]), qpos=np.array([x['q'] for x in Gl]), ctrl=np.array([x['ctrl'] for x in Gl]), dz_world_mm=np.array([x['dz_world_mm'] for x in Gl]),
                        axis_up=np.array([x['axis_up'] for x in Gl]), slide_settled_mm=np.array([x['slide_settled_mm'] for x in Gl]), twist_settled_deg=np.array([x['twist_settled_deg'] for x in Gl]),
                        vol_cm3=np.array([x['vol'] for x in Gl]), vol_np_cm3=np.array([x['vol_np'] for x in Gl]), vol_fit_cm3=np.array([x['vol_fit'] for x in Gl]), w_pick=np.array([x['w_pick'] for x in Gl]), thumb_index_sep_deg=np.array([x['sep'] for x in Gl]), thumb_above_index_mm=np.array([x['dzt'] for x in Gl]), csv_dev_thumb_rad=np.array([x['dev_t'] for x in Gl]), csv_dev_rad=np.array([x['dev'] for x in Gl]), n_links=np.array([x['nlink'] for x in Gl]), info=json.dumps(info))
    print('wrote', a.out+'_start.npz', a.out+'_goal.npz')


if __name__ == '__main__':
    main()
