"""Two tubes on the rack: compose a longer reference from a built single-tube demo task (11-13, user: "pick up the pipette, pick up one tube,
aim and press, put the tube back, pick up another tube, aim and press again, put it back, put the pipette back").

Nothing new is retargeted. Every arm / finger / object path is a piece of the source reference (tasks/task_d02_straight_v3), re-timed per hand:

  S1  source 0 .. A           whole first cycle up to the pipette tip leaving tube 1 (A = --split)
  S2  left  A .. Lend         tube 1 back into its hole, hand opens and retreats (source end)
      right A -> hold         eases out along its own path (--ease frames) and holds the pipette in the air
  S3a left  transition        joint-space minimum jerk from the retreat pose over hole 1 to the hover pose over hole 2 (--transition)
      tube handover           the tracked tube becomes tube 2 here (the env swaps the two tube bodies' states; identical tubes)
  S3b left  C0 .. A           second cycle: approach, grasp, lift tube 2, carry to the same meeting pose, tip in, press, tip out
      right hold -> path      cross-fade (joint space, minimum jerk) from the held pose onto its own source path over source frames --xfade
  S5  left  A .. Lend         tube 2 back into hole 2; right holds again
  S6  right hold -> Rend      eases back onto its source path: pipette back into the stand, release, retreat; left holds over hole 2

Hole 2 = the left hand's source path translated by the hole offset x the env's own rack re-anchoring weight (vega_extras.holder_weight: 1 while
the tube is engaged with the rack, 1.5 s ramp to 0 in the air) and the left arm re-solved by IK (seeded with, and pulled toward, the source
joints). That is the path the teacher / students were trained on for a pick-and-place in that hole (training hole_pairs = every hole into
itself), so the second cycle is in-distribution for the arms; the long holds and the sequence are not.

Scene: + body tube2 (a copy of left_object, its own free joint after all others, the same hand contact pairs). The env tracks ONE tube
(left_object); task.json 'composite' tells vega_extras.multi_* to place tube2 with the rack and to swap the two tube states at the handover.

  .venv-rl-head/bin/python -I tracker/build_two_tube_task.py [--src tasks/task_d02_straight_v3] [--out tasks/task_d02_two_tubes] [--hole2 r1c2]
"""
import argparse, copy, json, math, re, shutil, sys, time
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np, mujoco, torch
from scipy.spatial.transform import Rotation as Rot

HERE = Path(__file__).resolve().parent; V = HERE.parent
sys.path[:0] = [str(V/'rl'), str(V/'common'), str(HERE)]
import vega_extras as X
import build_kin_task as BK
import build_demo_task as BD


def mj(x):
    x = np.clip(x, 0., 1.); return x*x*x*(10-15*x+6*x*x)


def lin(a, s):
    """a sampled at fractional frames s (linear)"""
    s = np.asarray(s, float); i0 = np.clip(np.floor(s).astype(int), 0, len(a)-1); i1 = np.clip(i0+1, 0, len(a)-1); f = (s-i0).reshape((-1,)+(1,)*(a.ndim-1))
    return a[i0]*(1-f)+a[i1]*f


def T_lerp(A, B, s):
    """per-row blend of two transform stacks: position lerp, rotation slerp (via rotvec of A^-1 B)"""
    s = np.asarray(s, float); out = np.repeat(np.eye(4)[None], len(s), 0)
    dR = Rot.from_matrix(np.einsum('nji,njk->nik', A[:, :3, :3], B[:, :3, :3])).as_rotvec()
    out[:, :3, :3] = A[:, :3, :3]@Rot.from_rotvec(dR*s[:, None]).as_matrix(); out[:, :3, 3] = A[:, :3, 3]*(1-s[:, None])+B[:, :3, 3]*s[:, None]; return out


def T_at(A, s):
    """transform stack A at fractional frames s"""
    s = np.asarray(s, float); i0 = np.clip(np.floor(s).astype(int), 0, len(A)-1); i1 = np.clip(i0+1, 0, len(A)-1); return T_lerp(A[i0], A[i1], s-i0)


def inv(T):
    out = np.zeros_like(T); R = np.swapaxes(T[..., :3, :3], -1, -2); out[..., :3, :3] = R; out[..., :3, 3] = -(R@T[..., :3, 3, None])[..., 0]; out[..., 3, 3] = 1; return out


def poses(m, Q, bodies):
    d = mujoco.MjData(m); out = {b: np.zeros((len(Q), 4, 4)) for b in bodies}; ids = {b: m.body(b).id for b in bodies}
    for k in range(len(Q)):
        d.qpos[:] = Q[k]; mujoco.mj_kinematics(m, d)
        for b, i in ids.items(): out[b][k, :3, :3] = d.xmat[i].reshape(3, 3); out[b][k, :3, 3] = d.xpos[i]; out[b][k, 3, 3] = 1
    return out


def static_from(P, k0, tol=5e-4):
    """first frame >= k0 after which the position stays within tol of the last frame"""
    dev = np.linalg.norm(P[:, :3, 3]-P[-1, :3, 3], axis=1); bad = np.flatnonzero(dev[k0:] > tol); return k0+(int(bad[-1])+1 if len(bad) else 0)


def add_tube2(src_xml, dst_xml, pose):
    tree = ET.parse(src_xml); root = tree.getroot(); wb = root.find('worldbody')
    lo = next(b for b in root.iter('body') if b.get('name') == 'left_object')
    assert lo in list(wb), 'left_object is expected to be a child of worldbody'
    t2 = copy.deepcopy(lo); t2.set('name', 'tube2')
    for el in t2.iter():
        n = el.get('name')
        if n and el is not t2: el.set('name', n.replace('left_object', 'tube2') if 'left_object' in n else 'tube2_'+n)
    t2.set('pos', ' '.join(f'{x:.9g}' for x in pose[:3, 3])); t2.set('quat', ' '.join(f'{x:.12g}' for x in Rot.from_matrix(pose[:3, :3]).as_quat(scalar_first=True)))
    wb.append(t2)
    con = root.find('contact'); new = []; hand = 0
    for p in list(con.findall('pair')):
        g1, g2 = p.get('geom1', ''), p.get('geom2', '')
        if not (g1.startswith('left_object_') or g2.startswith('left_object_')): continue
        other = g2 if g1.startswith('left_object_') else g1
        if other.startswith(('right_object', 'pipette', 'plunger')): continue   # the pipette never comes near the parked tube
        q = copy.deepcopy(p)
        for k_ in ('geom1', 'geom2', 'name'):
            if q.get(k_): q.set(k_, q.get(k_).replace('left_object', 'tube2'))
        new.append(q); hand += 1
    for q in new: con.append(q)
    assert root.find('keyframe') is None, 'scene has keyframes: their qpos would need tube2'
    tree.write(dst_xml); return hand


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--src', type=Path, default=V/'tasks/task_d02_straight_v3'); ap.add_argument('--out', type=Path, default=V/'tasks/task_d02_two_tubes')
    ap.add_argument('--hole2', default='r1c2', help='rack hole of the second tube (the first one is the source task\'s ref_holes[0])')
    ap.add_argument('--split', type=int, default=1285, help='source frame where cycle 1 hands over (pipette tip out of the tube, both hands apart)')
    ap.add_argument('--ease', type=int, default=30, help='frames for the right hand to ease out of / back into its path (min-jerk rate)')
    ap.add_argument('--c0', type=int, default=300, help='source frame the second left cycle starts from (left hand still hovering)')
    ap.add_argument('--transition', type=int, default=150, help='frames of the left hand\'s move from hole 1 to hole 2')
    ap.add_argument('--xfade', type=int, nargs=2, default=[450, 640], help='source frames (left clock) over which the right hand blends back onto its path')
    ap.add_argument('--tail', type=int, default=50); ap.add_argument('--force', action='store_true'); a = ap.parse_args()
    if a.out.exists() and not a.force: raise SystemExit(f'{a.out} exists (--force)')
    a.out.mkdir(parents=True, exist_ok=True)
    src = a.src; r = dict(np.load(src/'reference.npz')); cz = dict(np.load(src/'contact_ref.npz', allow_pickle=True)); tj = json.loads((src/'task.json').read_text())
    m = mujoco.MjModel.from_xml_path(str(src/'scene.xml')); nfO = len(r['timestamps']); last = nfO-1; QO = r['qpos_ref'].astype(float); CO = r['controls'].astype(float)
    jq = lambda n: int(m.jnt_qposadr[m.joint(n).id]); acts = [str(x) for x in r['actuator_names']]
    ik = X._IK(m, 'cpu'); qa = {sd: np.array(ik.qadr[sd]) for sd in 'LR'}
    fing = {sd: np.array([jq(n) for n in (m.joint(j).name for j in range(m.njnt)) if n.startswith(pre)]) for sd, pre in (('R', 'r_'), ('L', 'l_'))}
    fact = {sd: np.array([i for i, n in enumerate(acts) if n.startswith(pre)]) for sd, pre in (('R', 'r_'), ('L', 'l_'))}
    armact = {sd: np.array([i for i, n in enumerate(acts) if n.startswith(pre)]) for sd, pre in (('R', 'R_arm'), ('L', 'L_arm'))}
    assert all(int(m.jnt_qposadr[m.actuator_trnid[i, 0]]) == q_ for sd in 'LR' for i, q_ in zip(armact[sd], qa[sd]))
    PO = poses(m, QO, ['right_wrist', 'left_wrist', 'right_object', 'left_object']); WR, WL, P, U = (PO[b] for b in ('right_wrist', 'left_wrist', 'right_object', 'left_object'))
    relP, relU = inv(WR)@P, inv(WL)@U
    gO = {k: v.astype(bool) for k, v in r.items() if k.startswith('gate_')}
    # rack hole centres (the env's 'scene' hole_centres) and the hole-2 offset
    d = mujoco.MjData(m); d.qpos[:] = QO[0]; mujoco.mj_kinematics(m, d); acc = {}
    for i in range(m.ngeom):
        mm = re.match(r'furn_rackv_low_(r\d+c\d+)_s\d+$', m.geom(i).name or '')
        if mm: acc.setdefault(mm.group(1), []).append(d.geom_xpos[i, :2].copy())
    cen = {k: np.mean(v, 0) for k, v in acc.items()}; h1 = tj.get('ref_holes', ['r1c1'])[0]; h2 = a.hole2
    assert h2 in cen and h2 != h1, (h2, sorted(cen)); D = np.r_[cen[h2]-cen[h1], 0.]
    oq = jq('left_object_joint'); w_rack = X.holder_weight(QO[:, oq+2], QO[:, oq:oq+2], gO['gate_tube_in_rack'], X.ENGAGE_DEPTH['rack'], 150)
    A, E, C0 = a.split, a.ease, a.c0; Lend = static_from(WL, int(np.flatnonzero(gO['gate_tube_held'])[-1])); Rend = static_from(WR, int(np.flatnonzero(gO['gate_pipette_held'])[-1]))
    assert C0 < a.xfade[0] < a.xfade[1] < 720 < A < Lend, (C0, a.xfade, A, Lend)
    # ---- clocks: per composite frame the source frame of each hand (sR, sL), of the shared arrays (sS), and the blend weights
    out_rate = 1-mj((np.arange(E)+.5)/E); in_rate = mj((np.arange(E)+.5)/E); hold = A+out_rate.sum()
    sR, sL, sS, shift, xf, tr = [], [], [], [], [], []   # shift: left hand world offset; xf: right cross-fade weight (None = path); tr: left transition weight
    def push(r_, l_, s_, sh=0., x_=None, t_=None): sR.append(r_); sL.append(l_); sS.append(s_); shift.append(sh); xf.append(x_); tr.append(t_)
    for k in range(A+1): push(k, k, k)                                                       # S1
    s_ = float(A)
    for k in range(A+1, Lend+1):                                                             # S2
        s_ = s_+out_rate[k-A-1] if k-A-1 < E else hold; push(s_, k, k)
    F_swap = len(sR)
    for i in range(a.transition): push(hold, Lend, C0, 1., None, mj((i+1)/a.transition))     # S3a (left hand: hole 1 -> hole 2)
    x0, x1 = a.xfade
    for tau in range(C0, A+1):                                                               # S3b + S4
        if tau < x0: push(hold, tau, tau, w_rack[tau])
        elif tau <= x1: push(hold, tau, tau, w_rack[tau], mj((tau-x0)/(x1-x0)))
        else: push(tau, tau, tau, w_rack[tau])
    s_ = float(A)
    for tau in range(A+1, Lend+1):                                                           # S5
        s_ = s_+out_rate[tau-A-1] if tau-A-1 < E else hold; push(s_, tau, tau, w_rack[tau])
    s_ = hold
    for i in range(E): s_ += in_rate[i]; push(s_, Lend, s_, w_rack[Lend])                    # S6: right eases back in
    while s_ < Rend: s_ = min(s_+1, Rend); push(s_, Lend, s_, w_rack[Lend])
    for i in range(a.tail): push(Rend, Lend, Rend, w_rack[Lend])
    sR, sL, sS, shift = (np.array(x, float) for x in (sR, sL, sS, shift)); nf = len(sR); seg = {'S1': [0, A], 'S2': [A+1, F_swap-1], 'S3a': [F_swap, F_swap+a.transition-1]}
    k3 = F_swap+a.transition; seg['S3b_S4'] = [k3, k3+A-C0]; seg['S5'] = [seg['S3b_S4'][1]+1, seg['S3b_S4'][1]+Lend-A]; seg['S6'] = [seg['S5'][1]+1, nf-a.tail-1]; seg['tail'] = [nf-a.tail, nf-1]
    cyc2 = np.arange(nf) >= F_swap
    # ---- left arm: source joints, IK where shifted (hole 2), joint-space transition S3a
    qL = lin(QO[:, qa['L']], sL); sel = cyc2 & (shift > 0)
    Tt = T_at(WL, sL[sel]); Tt[:, :3, 3] += shift[sel, None]*D[None]
    qs = torch.as_tensor(qL[sel], dtype=torch.float32); qsol, ep, er = ik.solve('L', torch.as_tensor(Tt, dtype=torch.float32), qs, qs, iters=80, margin=0.)
    qL[sel] = qsol.numpy(); ik_err = (float(ep.max())*1e3, float(np.degrees(er.max())))
    qL_hover2 = qL[F_swap+a.transition]; qL_ret1 = QO[Lend, qa['L']]
    for i in range(a.transition): qL[F_swap+i] = qL_ret1+(qL_hover2-qL_ret1)*tr[F_swap+i]
    # ---- right arm: source joints; cross-fade from the held pose onto the path
    qR = lin(QO[:, qa['R']], sR); qRh = lin(QO[:, qa['R']], np.array([hold]))[0]; xfw = np.array([x if x is not None else -1. for x in xf])
    xs = xfw >= 0; qR[xs] = (1-xfw[xs, None])*qRh+xfw[xs, None]*lin(QO[:, qa['R']], sL[xs])
    # ---- fingers (qpos) and finger commands, plunger
    Q = np.zeros((nf, m.nq)); Q[:] = m.qpos0
    Q[:, qa['R']] = qR; Q[:, qa['L']] = qL
    fR, cR = lin(QO[:, fing['R']], sR), lin(CO[:, fact['R']], sR); fL, cL = lin(QO[:, fing['L']], sL), lin(CO[:, fact['L']], sL)
    fRh, cRh = lin(QO[:, fing['R']], np.array([hold]))[0], lin(CO[:, fact['R']], np.array([hold]))[0]
    fR[xs] = (1-xfw[xs, None])*fRh+xfw[xs, None]*lin(QO[:, fing['R']], sL[xs]); cR[xs] = (1-xfw[xs, None])*cRh+xfw[xs, None]*lin(CO[:, fact['R']], sL[xs])
    trw = np.array([t if t is not None else -1. for t in tr]); ts_ = trw >= 0
    fL[ts_] = (1-trw[ts_, None])*QO[Lend, fing['L']]+trw[ts_, None]*QO[C0, fing['L']]; cL[ts_] = (1-trw[ts_, None])*CO[Lend, fact['L']]+trw[ts_, None]*CO[C0, fact['L']]
    Q[:, fing['R']] = fR; Q[:, fing['L']] = fL
    plq = jq('pipette_plunger'); pl = lin(QO[:, plq], sR); pl[xs] = (1-xfw[xs])*lin(QO[:, plq], np.array([hold]))[0]+xfw[xs]*lin(QO[:, plq], sL[xs]); Q[:, plq] = pl
    # ---- objects from the new wrists: pipette rigid in the right hand unless in the stand; tube rigid in the left hand unless in the rack
    Wn = poses(m, Q, ['right_wrist', 'left_wrist']); kR = np.rint(sR).astype(int); kL = np.rint(sL).astype(int)
    rP = T_at(relP, sR); rP[xs] = T_lerp(T_at(relP, np.full(xs.sum(), hold)), T_at(relP, sL[xs]), xfw[xs]); Pn = Wn['right_wrist']@rP
    inst = gO['gate_pipette_in_stand'][kR]; Pn[inst] = T_at(P, sR[inst])
    Un = Wn['left_wrist']@T_at(relU, sL); inr = gO['gate_tube_in_rack'][kL] | ts_
    sU = np.where(ts_, float(C0), sL); Ur = T_at(U, sU[inr]); Ur[:, :3, 3] += (shift[inr, None]*D[None]); Un[inr] = Ur
    for n_, Tr in (('right_object_joint', Pn), ('left_object_joint', Un)):
        a_ = jq(n_); Q[:, a_:a_+3] = Tr[:, :3, 3]; qq = Rot.from_matrix(Tr[:, :3, :3]).as_quat(scalar_first=True)
        for i in range(1, nf):
            if qq[i]@qq[i-1] < 0: qq[i] = -qq[i]
        Q[:, a_+3:a_+7] = qq
    eul = np.unwrap(Rot.from_matrix(Pn[:, :3, :3]).as_euler('XYZ'), axis=0)
    for i, n_ in enumerate(('pc_x', 'pc_y', 'pc_z')): Q[:, jq(n_)] = Pn[:, i, 3]
    for i, n_ in enumerate(('pc_rx', 'pc_ry', 'pc_rz')): Q[:, jq(n_)] = eul[:, i]
    # check: on S1 (and wherever both hands follow the source unshifted) the composite equals the source
    s1_err = float(np.abs(Q[:A+1]-QO[:A+1]).max())
    # ---- tube 2 (new scene body, qpos appended): hole 2 before the handover, then tube 1's seated pose in hole 1
    T2 = np.repeat(U[:1], nf, 0).copy(); T2[:, :3, 3] += D; T2[F_swap:] = U[Lend]
    q2 = np.c_[T2[:, :3, 3], Rot.from_matrix(T2[:, :3, :3]).as_quat(scalar_first=True)]
    npair_hand = add_tube2(src/'scene.xml', a.out/'scene.xml', T2[0]); m2 = mujoco.MjModel.from_xml_path(str(a.out/'scene.xml'))
    assert m2.nq == m.nq+7 and m2.nv == m.nv+6 and int(m2.jnt_qposadr[m2.joint('tube2_joint').id]) == m.nq, 'tube2 must be the last joint'
    Q2 = np.c_[Q, q2]; Vq = BK.qvel_from_qpos(m2, Q2, .01)
    for n_ in ('left_object_joint', 'tube2_joint'):   # the handover jump is a relabelling, not a motion
        dv = int(m2.jnt_dofadr[m2.joint(n_).id]); Vq[F_swap-2:F_swap+2, dv:dv+6] = 0.
    # ---- commands
    C = np.zeros((nf, m.nu)); C[:, armact['R']] = qR; C[:, armact['L']] = qL; C[:, fact['R']] = cR; C[:, fact['L']] = cL
    tg = np.round(r['timestamps'][0]+np.arange(nf)*.01, 6); ns = 4*(nf-1); tsim = tg[0]+np.arange(ns)*float(r['sim_dt'])
    ctrl_sim = np.stack([np.interp(tsim, tg, C[:, i]) for i in range(m.nu)], 1)
    # ---- shared timeline arrays (phase / press / tip gates / plunger reference / demo clock / clip progress)
    kS = np.rint(sS).astype(int); phase = r['phase'][kS].astype(np.int8); phase[ts_] = 1
    out = dict(timestamps=tg, controls=C, plunger=lin(r['plunger'].astype(float), sS).astype(np.float32), qpos_ref=Q2.astype(np.float32), qvel_ref=Vq,
               ctrl_sim=ctrl_sim, ctrl_sim_verbatim=np.array(False), sim_times=tsim, sim_dt=r['sim_dt'], phase=phase, phase_names=r['phase_names'],
               actuator_names=r['actuator_names'], qpos_joint_names=np.array([m2.joint(j).name for j in range(m2.njnt)]), pip_tip_local=r['pip_tip_local'],
               demo_time=lin(r['demo_time'], sS), clip_progress=(sS/last).astype(np.float32))
    latch = np.zeros((nf, m.nu), bool); latch[:, fact['R']] = r['grasp_latch_mask'][kR][:, fact['R']]; latch[:, fact['L']] = r['grasp_latch_mask'][kL][:, fact['L']]; out['grasp_latch_mask'] = latch
    sideR = ('gate_pipette_held', 'gate_pipette_in_stand', 'gate_pipette_carried', 'gate_grasp_shift_right', 'gate_grasp_gate_right', 'gate_pipette_perturb')
    sideL = ('gate_tube_held', 'gate_tube_in_rack', 'gate_grasp_shift_left', 'gate_grasp_gate_left', 'gate_tube_perturb', 'gate_regrasp')
    for g_, v_ in gO.items(): out[g_] = v_[kR] if g_ in sideR else (v_[kL] if g_ in sideL else v_[kS])
    out['gate_tube_in_rack'] = out['gate_tube_in_rack'] | ts_; out['gate_tube_held'] = out['gate_tube_held'] & ~ts_; out['gate_press'] = phase == 2
    tip = BD.tip_in_tube(Pn, Un, r['pip_tip_local'].astype(float)); out['tip_in_tube_ref'] = tip.astype(np.float32)
    out['pip_axis_in_tube_ref'] = np.einsum('nji,nj->ni', Un[:, :3, :3], Pn[:, :3, 2]).astype(np.float32)
    np.savez_compressed(a.out/'reference.npz', **out)
    # ---- contact labels per hand (links: side_of_link 0 = right, 1 = left; u_req / w_req_norm: [right, left]; free mask by finger actuator)
    sl = cz['side_of_link']; c2 = dict(cz)
    for key in ('mask', 'pts', 'force', 'dmin'):
        x = np.array(cz[key][kR]); x[:, sl == 1] = cz[key][kL][:, sl == 1]; c2[key] = x
    for key in ('u_req', 'w_req_norm'):
        x = np.array(cz[key][kR]); x[:, 1] = cz[key][kL][:, 1]; c2[key] = x
    fa = cz['fing_acts']; fm = np.array(cz['free_mask'][kR]); lcols = np.array([acts[int(i)].startswith('l_') for i in fa]); fm[:, lcols] = cz['free_mask'][kL][:, lcols]; c2['free_mask'] = fm
    np.savez_compressed(a.out/'contact_ref.npz', **c2)
    vs = np.load(src/'valid_starts.npy'); np.save(a.out/'valid_starts.npy', vs[vs <= A-2])
    if (src/'ego').exists(): shutil.copytree(src/'ego', a.out/'ego', dirs_exist_ok=True)
    # ---- report: smoothness, IK, penetrations, tip path for both presses
    dq = {sd: np.abs(np.gradient(q_, .01, axis=0)) for sd, q_ in (('R', qR), ('L', qL))}; ddq = {sd: np.abs(np.gradient(np.gradient(q_, .01, axis=0), .01, axis=0)) for sd, q_ in (('R', qR), ('L', qL))}
    dqO = np.abs(np.gradient(QO[:, np.r_[qa['R'], qa['L']]], .01, axis=0)).max(); ddqO = np.abs(np.gradient(np.gradient(QO[:, np.r_[qa['R'], qa['L']]], .01, axis=0), .01, axis=0)).max()
    pw = np.flatnonzero(phase == 2); pr = np.split(pw, np.flatnonzero(np.diff(pw) > 1)+1)
    d2 = mujoco.MjData(m2); pen = BD.penetrations(m2, d2, Q2, tg); penO = BD.penetrations(m, mujoco.MjData(m), QO, r['timestamps'])
    tp = BD.tip_path_check(m, tg, Pn, Un, phase == 2)
    rep = {'source': str(src), 'holes': [h1, h2], 'hole2_offset_mm': (D[:2]*1e3).round(1).tolist(), 'frames': nf, 'duration_s': round((nf-1)*.01, 2), 'source_frames': nfO,
           'swap_frame': F_swap, 'segments': seg, 'press_windows': [[int(p_[0]), int(p_[-1])] for p_ in pr], 'source_split_ease_c0_xfade': [A, E, C0, a.xfade], 'source_left_end': Lend, 'source_right_end': Rend,
           'right_hold_source_frame': round(float(hold), 2), 'S1_equals_source_max_abs': s1_err, 'ik_left_hole2_err_mm_deg_max': [round(ik_err[0], 3), round(ik_err[1], 3)],
           'arm_speed_rad_s_max [composite, source]': [round(float(max(v.max() for v in dq.values())), 3), round(float(dqO), 3)],
           'arm_acc_rad_s2_max [composite, source]': [round(float(max(v.max() for v in ddq.values())), 2), round(float(ddqO), 2)],
           'tube2_hand_pairs': npair_hand, 'tip_path': tp, 'penetrations_gt3mm': pen, 'penetrations_gt3mm_source': penO}
    tj2 = dict(tj); tj2.update({'mode': 'TWO TUBES: composite of the source task\'s reference (tracker/build_two_tube_task.py)', 'created': time.strftime('%Y-%m-%d %H:%M:%S'),
               'command': ' '.join(sys.argv), 'frames_100hz': nf, 'ctrl_rows': ns, 'window_ref_s': [float(tg[0]), float(tg[-1])], 'ref_holes': [h1, h1],
               'tube_slip_window_s': [float(tg[np.flatnonzero(out['gate_tube_held'])[0]]), float(tg[np.flatnonzero(out['gate_tube_held'])[-1]])],
               'composite': {'kind': 'two_tubes', 'swap_frame': F_swap, 'tube2_joint': 'tube2_joint', 'holes': [h1, h2], 'hole2_offset_m': D[:2].tolist(),
                             'press_windows': rep['press_windows'], 'segments': seg, 'source': str(src)},
               'build': rep})
    (a.out/'task.json').write_text(json.dumps(tj2, indent=1, default=float)+'\n'); (a.out/'build_report.json').write_text(json.dumps(rep, indent=1, default=float)+'\n')
    print(json.dumps({k: rep[k] for k in rep if k not in ('penetrations_gt3mm_source',)}, default=float)[:6000])


if __name__ == '__main__':
    main()
