"""(11-14) Pickup task with a SYNTHESIZED grasp for the lift (layer: TASK EXPORT; post-processes a tracker/build_pickup_task.py task).

Why: the retargeted demo had no table. Its fingers lift the lying pipette from below (inside the table). After the builder's table fix, the hand
at the lift holds nothing: zero residual and a commanded squeeze both leave the pipette on the table, and the teacher (1.4e8 steps) never lifts
it. Here the window from the approach to just after the lift is replaced:
  pre       [k_c - pre_s, k_c]        wrist from the demo path to 4 cm above the grasp; fingers to the pre-shape (half open around the grasp)
  descend   [k_c, + descend_s]        straight down onto the grasp (fingers pre-shaped: closing from far away pushes the 85 g pipette away)
  close     [.., + close_s]           fingers pre-shape -> grasp
  settle    [.., + settle_s]
  lift      [.., + blend_s]           the pipette follows the demo's own path from its lift on; the pipette-in-hand relation and the fingers
                                      blend from the grasp to the demo's over blend_s (the wrist = pipette . relation^-1)
  then      the demo as built (in-hand adjustment, hold), shifted in time
Grasp: tracker/pickup_grasp.py contact_residuals / solve_contact (thumb near side, index / middle far side, distal links touching the body
at or below its axis, hand >= 1.5 mm above the table, <= 1.5 mm into the pipette), solved at the rest pose from the demo's hand just before
the lift. Squeeze prior on the right finger COMMANDS from the close on (flexion joints + sq rad; thumb joints towards the pipette), ramped
out over the hold; qpos_ref (the tracking target) has no squeeze.

  .venv-rl-head/bin/python -I tracker/pickup_regrasp.py tasks/task_p01_pickup tasks/task_p01_pickup_v2 [--force]
  then: tracker/build_kin_contact_ref.py DST; rl/audit_starts.py DST
"""
import argparse, json, math, shutil, sys, time
from pathlib import Path
import numpy as np, mujoco, torch
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as Rot
HERE = Path(__file__).resolve().parent; V = HERE.parent; sys.path[:0] = [str(HERE), str(V/'rl'), str(V/'common')]
import build_demo_task as B, pickup_grasp as PG
from build_demo_task import minjerk, blend_T

FPS, SIM_DT = B.FPS, B.SIM_DT
BODY_CX = -.0077   # the pipette's geometric axis in its frame (x)


def preshape(m, gp, x, open_m, up_m, names, iters=40):
    """open hand around the grasp: per finger, its tip site moved open_m away from the pipette (thumb towards the robot side, fingers away)
    and up_m up, by DLS on the finger's joints from the grasp posture"""
    q = x[6:].copy(); d = mujoco.MjData(m); d.qpos[:] = gp.Q0; jac = np.zeros((3, m.nv))
    T = gp.wrist(x)@np.linalg.inv(gp.W0)            # the solved wrist vs the problem's base pose (applied to the targets)
    for f in PG.FING:
        site = m.site(f'right_{f}_tip').id; fj = [i for i, n in enumerate(names) if n.startswith(f'r_{f}')]; side = 1. if f == 'thumb' else -1.
        d.qpos[gp.jq] = q; mujoco.mj_kinematics(m, d); tgt = d.site_xpos[site].copy()+np.linalg.inv(T)[:3, :3]@(side*gp.h*open_m+np.array([0, 0, up_m]))
        for _ in range(iters):
            d.qpos[gp.jq] = q; mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d); e = tgt-d.site_xpos[site]
            if np.linalg.norm(e) < 2e-4: break
            mujoco.mj_jacSite(m, d, jac, None, site); J = jac[:, [int(m.jnt_dofadr[m.joint(names[i]).id]) for i in fj]]
            q[fj] = np.clip(q[fj]+np.clip(J.T@np.linalg.solve(J@J.T+1e-4*np.eye(3), e), -.1, .1), gp.lo[fj], gp.hi[fj])
    return q


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('src', type=Path); ap.add_argument('dst', type=Path)
    ap.add_argument('--pre-s', type=float, default=.6); ap.add_argument('--descend-s', type=float, default=.6); ap.add_argument('--close-s', type=float, default=.5)
    ap.add_argument('--settle-s', type=float, default=.2); ap.add_argument('--blend-s', type=float, default=1.)
    ap.add_argument('--hover-s', type=float, default=0., help='(11-17) pause this long at the hover pose before the descent (taken from before the approach: the descent starts at the same time)')
    ap.add_argument('--pre-clear-mm', type=float, default=0., help='(11-17) raise the wrist path of the approach by this much mid-way (sin bump; the hover pose itself unchanged)')
    ap.add_argument('--preshape-from', type=float, default=0., help='(11-17) fingers start opening to the pre-shape only after this fraction of the approach')
    ap.add_argument('--table-clear', type=float, default=5., help='mm, pipette above the table after the lift starts (< 0 = off)')
    ap.add_argument('--blend-delay-s', type=float, default=0., help='keep the grasp relation rigid this long after the lift starts, then blend')
    ap.add_argument('--hover', type=float, default=.04); ap.add_argument('--open-mm', type=float, default=12.); ap.add_argument('--up-mm', type=float, default=3.)
    ap.add_argument('--below-mm', type=float, default=0.); ap.add_argument('--grasp-at', type=float, default=.15, help='solve from the demo hand this long before the lift (s)')
    ap.add_argument('--final-up-mm', type=float, default=16., help='(11-14, user) final grip: the hand this much higher on the pipette (index right below the hook)')
    ap.add_argument('--final-spin-deg', type=float, default=5., help='final grip: pipette spin about its axis in the hand (the hook over the index middle phalanx)')
    ap.add_argument('--thumb-cap-mm', type=float, default=6., help='final grip: thumb tip this far above the plunger cap (on its axis); < 0 = demo thumb')
    ap.add_argument('--final-grip', choices=['shift', 'template'], default='shift', help='shift: demo grip moved by final-up / final-spin; template: upright pipetting grip (11-15)')
    ap.add_argument('--loosen', type=float, default=0., help='template grip: middle / ring / pinky opened this fraction mid-rotation')
    ap.add_argument('--thumb-button', type=int, default=0, help='1: thumb tip onto the plunger button (template thumb-on-cap point), ramped with the final grip')
    ap.add_argument('--final-rel', type=Path, help='npz with rel (pipette in wrist) and q (right fingers): the final grip as given (with --final-grip template)')
    ap.add_argument('--template-alpha', type=float, default=1., help='template grip: fraction of the way from the demo final grip to the template grip')
    ap.add_argument('--hold-shift', type=float, nargs=3, default=[0., 0., .04], help='template grip: pipette hold position offset from the path (m)')
    ap.add_argument('--settle-final', type=float, default=2., help='s of physics settling the final grip (0 = off)')
    ap.add_argument('--close-final', type=int, default=1, help='close middle / ring / pinky / thumb onto the body in the final grip')
    ap.add_argument('--loosen-index', type=float, default=0., help='template grip: index opened this fraction mid-rotation (with --loosen > 0)')
    ap.add_argument('--hold-spin', type=float, nargs='*', default=None, help='template grip: only these pipette spins (deg, about the vertical) at the hold position')
    ap.add_argument('--grasp-npz', type=Path, help='(11-17) use this grasp (npz with W = wrist pose at the rest pipette, q = right fingers) instead of solving the pinch')
    ap.add_argument('--final-ctrl-scale', type=float, default=1., help='(11-17) scale on the final grip commands\' offset from its joint angles (the squeeze); kp_old / kp_new keeps the grip forces when the finger servo gain changes')
    ap.add_argument('--rigid-lift', action='store_true', help='(11-17) keep the grasp relation and fingers through the lift (no blend to the demo grip); the final grip blend starts from the grasp')
    ap.add_argument('--sq', type=float, default=.2, help='squeeze prior on the finger commands (rad)'); ap.add_argument('--force', action='store_true'); a = ap.parse_args()
    if a.dst.exists():
        if not a.force: raise SystemExit(f'{a.dst} exists')
        shutil.rmtree(a.dst)
    a.dst.mkdir(parents=True); shutil.copy2(a.src/'scene.xml', a.dst/'scene.xml')
    r = dict(np.load(a.src/'reference.npz')); tj = json.loads((a.src/'task.json').read_text()); wt = np.load(a.src/'wrist_targets.npz')
    m = mujoco.MjModel.from_xml_path(str(a.dst/'scene.xml')); d = mujoco.MjData(m); tg = r['timestamps']; Q = r['qpos_ref'].astype(float); nf = len(tg)
    names = [m.joint(j).name for j in range(m.njnt) if m.joint(j).name.startswith('r_')]; jq = np.array([int(m.jnt_qposadr[m.joint(n).id]) for n in names])
    P0 = np.asarray(r['pipette_rest']); Wd = wt['right']; Pd = wt['pipette']; rep = {'src': str(a.src), 'args': {k: str(v) for k, v in vars(a).items()}}
    k_c = int(np.searchsorted(tg, tj['pickup']['touch_s'])); k_l = int(np.searchsorted(tg, tj['pickup']['lift_s'])); k_g = int(np.searchsorted(tg, tg[k_l]-a.grasp_at))
    # grasp
    gp = PG.GraspProblem(m, Q[k_g], P0, .72, names, dict(contact_mm=1., below_mm=a.below_mm, side_mm=4., table_mm=1.5, pen_mm=1.5)); gp.P = P0
    t0 = time.time(); x, sol = PG.solve_contact(gp, [np.r_[0, 0, dz, 0, 0, 0, gp.q0] for dz in (0., -.015, -.03)], below=a.below_mm*1e-3)
    if a.grasp_npz:   # (11-17) a given grasp (e.g. a top grasp near the final grip's relation): expressed as x of this problem
        gz = np.load(a.grasp_npz); Wz = gz['W']; x = np.r_[Wz[:3, 3]-gp.W0[:3, 3], Rot.from_matrix(Wz[:3, :3]@gp.W0[:3, :3].T).as_rotvec(), gz['q']]
        sol.cost = float('nan')
    Wg = gp.wrist(x); qg = x[6:]; rep['grasp'] = {'solve_s': round(time.time()-t0, 1), 'cost': round(float(sol.cost), 2), 'dist_pipette_table_mm': PG.report(gp, x),
                                                  'wrist_change_mm': (x[:3]*1e3).round(1).tolist(), 'wrist_change_deg': round(float(np.degrees(np.linalg.norm(x[3:6]))), 1)}
    q_demo = Q[:, jq]; q_pre = preshape(m, gp, x, a.open_mm*1e-3, a.up_mm*1e-3, names)
    # new timeline: original [0, ks) + synthesized segment + original [k_l, nf) shifted
    ks = max(0, k_c-int(round((a.pre_s+a.hover_s)*FPS))); seg = [a.pre_s+a.hover_s, a.descend_s, a.close_s, a.settle_s]; ns = int(round(sum(seg)*FPS)); cut = np.cumsum([0]+seg)*FPS
    npre = max(1., a.pre_s*FPS)   # (11-17) the approach blend runs over pre_s, then the hand waits at the hover pose for hover_s
    n_new = ks+ns+(nf-k_l); tn = np.round(np.arange(n_new)/FPS, 6); Wn = np.zeros((n_new, 4, 4)); Pn = np.zeros((n_new, 4, 4)); qn = np.zeros((n_new, len(names)))
    Wn[:ks] = Wd[:ks]; Pn[:ks] = Pd[:ks]; qn[:ks] = q_demo[:ks]; Wh = Wg.copy(); Wh[:3, 3] += [0, 0, a.hover]
    for j in range(ns):
        i = ks+j; u = lambda s0, s1: float(minjerk((j-cut[s0])/max(1., cut[s1]-cut[s0])))
        Pn[i] = P0
        if j < cut[1]:
            wl = min(1., j/npre); w = float(minjerk(wl)); Wn[i] = blend_T(Wd[min(ks+j, nf-1)], Wh, w); Wn[i][2, 3] += a.pre_clear_mm*1e-3*np.sin(np.pi*wl)
            wf = float(minjerk(np.clip((wl-a.preshape_from)/max(1e-6, 1.-a.preshape_from), 0., 1.))); qn[i] = (1-wf)*q_demo[min(ks+j, nf-1)]+wf*q_pre
        elif j < cut[2]: Wn[i] = blend_T(Wh, Wg, u(1, 2)); qn[i] = q_pre
        elif j < cut[3]: Wn[i] = Wg; qn[i] = q_pre+(qg-q_pre)*u(2, 3)
        else: Wn[i] = Wg; qn[i] = qg
    rel_g = np.linalg.inv(Wg)@P0; nb = int(a.blend_s*FPS); nd = int(a.blend_delay_s*FPS); k0 = ks+ns
    for j in range(nf-k_l):
        i = k0+j; ko = k_l+j; w = float(minjerk((j-nd)/max(1, nb))); rel_d = np.linalg.inv(Wd[ko])@Pd[ko]
        Pn[i] = blend_T(P0@np.linalg.inv(Pd[k_l])@Pd[ko], Pd[ko], w)   # the demo's own motion from the rest pose, blended onto its absolute path
        wr = 0. if a.rigid_lift else w   # (11-17) rigid: the grasp relation and fingers kept; the pipette path still blends onto the demo's
        rel = blend_T(rel_g, rel_d, wr); Wn[i] = Pn[i]@np.linalg.inv(rel); qn[i] = (1-wr)*qg+wr*q_demo[ko]
    # the pipette (and with it the hand) kept >= table_clear above the table after the lift starts (the rigid pinch through the upright turn
    # would put the tip end into the table): lowest point of its furniture-colliding geoms, the deficit max-filtered / smoothed, added to both
    if a.table_clear >= 0:
        ao_ = int(m.jnt_qposadr[m.joint('right_object_joint').id]); tb_ = m.geom('furn_table_0').id
        pgt = [g for g in range(m.ngeom) if m.body(int(m.geom_bodyid[g])).name == 'right_object' and (m.geom_contype[g] & m.geom_conaffinity[tb_] or m.geom_conaffinity[g] & m.geom_contype[tb_])]
        need = np.zeros(n_new); dk = mujoco.MjData(m)
        for i in range(k0, n_new):
            dk.qpos[ao_:ao_+3] = Pn[i, :3, 3]; dk.qpos[ao_+3:ao_+7] = Rot.from_matrix(Pn[i, :3, :3]).as_quat(scalar_first=True); mujoco.mj_kinematics(m, dk)
            need[i] = max(0., a.table_clear*1e-3-min(mujoco.mj_geomDistance(m, dk, g, tb_, .05, None) for g in pgt))
        from scipy.ndimage import maximum_filter1d
        lift_ = gaussian_filter1d(maximum_filter1d(need, 31), 8); lift_[:k0] = 0.; Pn[:, 2, 3] += lift_; Wn[:, 2, 3] += lift_
        rep['lift_clear'] = {'max_mm': round(float(lift_.max())*1e3, 1), 'frames': int((need > 0).sum())}
    # (11-14, user: "the final pose of the hand should be a bit higher with the index finger right below the hook") the pipette slides down
    # along its axis in the hand by final_up and spins about its geometric axis by final_spin; ramped in from the end of the lift blend to
    # the start of the hold; the wrist path is unchanged, the pipette path moves with the grip
    k_hold = int(np.searchsorted(tn, tn[-1]-(tg[-1]-tj['pickup']['hold_from_s']))); k_a = min(k0+nd+nb, k_hold-1)
    cax = np.array([BODY_CX, 0, 0]); wf = np.zeros(n_new)
    for i in range(k_a, n_new): wf[i] = float(minjerk((i-k_a)/max(1, k_hold-k_a)))
    q_final = None; ctrl_final = None
    if a.final_grip == 'template':
        # (11-15, user photo: pipette upright, the four fingers wrapped at ~90 deg, hook on the index, thumb on the plunger) the final grip = the
        # template (KA pipetting demo) latched grasp: pipette along the knuckle line. It cannot be taken on the table (the template relation on the
        # lying pipette puts the hand at table height: IK 60 mm+deg; with the forearm kept off the table the reachable grasp is again ~60 deg
        # away), so the pinch is kept for the lift and the in-hand relation blends to it over [k_a, k_hold] while the pipette turns fully
        # upright at the hold position; the spin of the upright pipette is the reachable one (IK) nearest to the path's
        Gt, qlt, _ = B.template_grasps(B.load_template(), {'right': names, 'left': [n_.replace('r_', 'l_', 1) for n_ in names]}, {}); G_t = Gt['right']; q_final = qlt['right']
        if a.final_rel:   # (11-15, v7) a given final grip (e.g. the one the v6 teacher actually reaches): its relation and fingers, used as is (alpha 1)
            fr_ = np.load(a.final_rel); G_t = fr_['rel']; q_final = fr_['q']; a.template_alpha = 1.
            if 'ctrl' in fr_: ctrl_final = fr_['ctrl'].astype(float)   # (11-16) the grip's own per-joint commands (force-designed, physics-tested)
        armsP = B.Arms(m, d, B.load_template().r, 'cuda:0' if torch.cuda.is_available() else 'cpu'); best_ = None
        yaw0 = math.degrees(math.atan2(Pn[k_hold][1, 0], Pn[k_hold][0, 0]))
        for sp in (a.hold_spin if a.hold_spin else range(0, 360, 10)):
            Ph = np.eye(4); Ph[:3, :3] = Rot.from_euler('z', sp, degrees=True).as_matrix(); Ph[:3, 3] = Pn[k_hold][:3, 3]+np.array(a.hold_shift)
            Wh = Ph@np.linalg.inv(blend_T(np.linalg.inv(Wn[k_hold])@Pn[k_hold], G_t, a.template_alpha)); q0_ = armsP.starts('R', Wh, n=3)
            if not len(q0_): continue
            qq_, rp_, rr_ = armsP.ik.solve('R', torch.as_tensor(Wh, dtype=torch.float32, device=armsP.dev)[None].expand(len(q0_), 4, 4), q0_, q0_, iters=200, lam=.03, k_null=0.)
            j_ = int((rp_*1e3+rr_*57.3).argmin()); c_ = float((rp_*1e3+rr_*57.3)[j_]); mg = float(torch.rad2deg(torch.minimum(qq_[j_]-armsP.ik.lo['R'], armsP.ik.hi['R']-qq_[j_]).min()))
            dsc = mujoco.MjData(m); dsc.qpos[:] = Q[0]; dsc.qpos[armsP.ik.qadr['R']] = qq_[j_].cpu().numpy(); mujoco.mj_forward(m, dsc)
            body_ = {m.body(n_).id for n_ in ('base_link', 'lift_link', 'torso_flip_link') if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n_) >= 0}
            selfhit = any(cn.dist < -.002 and ({int(m.geom_bodyid[cn.geom[0]]), int(m.geom_bodyid[cn.geom[1]])} & body_) and any(m.body(int(m.geom_bodyid[g__])).name.startswith('R_arm') for g__ in cn.geom) for cn in dsc.contact[:dsc.ncon])
            if c_ < 1. and mg > 15. and not selfhit:
                dyaw = abs((sp-yaw0+180) % 360-180)
                if best_ is None or dyaw < best_[0]: best_ = (dyaw, sp, Ph, mg)
        if best_ is None: raise SystemExit('no reachable upright template grip at the hold position')
        P_hold = best_[2]; rel_a = np.linalg.inv(Wn[k_a])@Pn[k_a]; rel_end = np.linalg.inv(Wn[k_hold])@Pn[k_hold]; G_t = blend_T(rel_end, G_t, a.template_alpha)
        for i in range(k_a, n_new):
            Pn[i] = blend_T(Pn[i], P_hold, wf[i]); Wn[i] = Pn[i]@np.linalg.inv(blend_T(rel_a, G_t, wf[i])); qn[i] = (1-wf[i])*qn[i]+wf[i]*((1-a.template_alpha)*qn[k_hold]+a.template_alpha*q_final)
        if a.loosen > 0:   # (11-15) middle / ring / pinky open part of the way to the open hand in the middle of the in-hand rotation (sin^2 bump), the index
            # keeps the hook: the pipette can swing towards the upright grip under gravity instead of being dragged through closed fingers
            lf = [j_ for j_, n_ in enumerate(names) if n_.startswith(('r_middle', 'r_ring', 'r_pinky')) and n_.endswith(('mcp_flex', '_pip', '_dip'))]; q_op = Q[0, jq]
            li = [j_ for j_, n_ in enumerate(names) if n_.startswith('r_index') and n_.endswith(('mcp_flex', '_pip', '_dip'))]
            for i in range(k_a, k_hold+1):
                bump = math.sin(math.pi*(i-k_a)/max(1, k_hold-k_a))**2; lam = a.loosen*bump; qn[i, lf] = (1-lam)*qn[i, lf]+lam*q_op[lf]
                if a.loosen_index > 0: li_ = a.loosen_index*bump; qn[i, li] = (1-li_)*qn[i, li]+li_*q_op[li]   # (11-16) the index too (100-deg in-hand turn)
            rep['loosen'] = a.loosen
        rep['final_grip'] = {'mode': 'template (upright)', 'hold_spin_deg': best_[1], 'hold_joint_margin_deg': round(best_[3], 1), 'ramp_s': [round(float(tn[k_a]), 2), round(float(tn[k_hold]), 2)],
                             'in_hand_rotation_deg': round(float(np.degrees(Rot.from_matrix(rel_a[:3, :3].T@G_t[:3, :3]).magnitude())), 1), 'alpha': a.template_alpha}
    else:
        for i in range(k_a, n_new):
            S = np.eye(4); S[:3, :3] = Rot.from_euler('z', wf[i]*a.final_spin_deg, degrees=True).as_matrix()
            S[:3, 3] = cax-S[:3, :3]@cax; Tz = np.eye(4); Tz[2, 3] = -wf[i]*a.final_up_mm*1e-3; Pn[i] = Pn[i]@S@Tz
        rep['final_grip'] = {'up_mm': a.final_up_mm, 'spin_deg': a.final_spin_deg, 'ramp_s': [round(float(tn[k_a]), 2), round(float(tn[k_hold]), 2)]}
    # smooth the joins (wrist position / fingers; rotations are blended already)
    Wn[:, :3, 3] = gaussian_filter1d(Wn[:, :3, 3], 3, axis=0, mode='nearest'); qn = gaussian_filter1d(qn, 2, axis=0, mode='nearest')
    # arm IK
    tpl = B.load_template(); dev = 'cuda:0' if torch.cuda.is_available() else 'cpu'; arms = B.Arms(m, d, tpl.r, dev)
    seeds = arms.starts('R', Wn[0]); best = None
    for i in range(len(seeds)):
        q, c = arms.seq('R', Wn[None], seeds[i:i+1], every=1, iters=12); cm = float(c.max())
        if best is None or cm < best[0]: best = (cm, q[0].cpu().numpy())
    Qr = best[1]; Tf = arms.ik.fk('R', torch.as_tensor(Qr, dtype=torch.float32, device=dev)).cpu().numpy()
    rp = np.linalg.norm(Wn[:, :3, 3]-Tf[:, :3, 3], axis=1); qd = np.abs(np.gradient(gaussian_filter1d(Qr, 2, axis=0), 1/FPS, axis=0))
    rep['ik'] = {'pos_mm_max': round(float(rp.max())*1e3, 2), 'max_joint_speed_rad_s': round(float(qd.max()), 2), 'max_speed_at_s': round(float(tn[int(np.argmax(qd.max(1)))]), 2)}
    # qpos
    Qn = np.tile(Q[0], (n_new, 1)); Qn[:, arms.ik.qadr['R']] = Qr; Qn[:, jq] = np.clip(qn, gp.lo, gp.hi)
    ao = int(m.jnt_qposadr[m.joint('right_object_joint').id]); Qn[:, ao:ao+3] = Pn[:, :3, 3]; qq = Rot.from_matrix(Pn[:, :3, :3]).as_quat(scalar_first=True)
    for i in range(1, n_new):
        if qq[i]@qq[i-1] < 0: qq[i] = -qq[i]
    Qn[:, ao+3:ao+7] = qq; eul = np.unwrap(Rot.from_matrix(Pn[:, :3, :3]).as_euler('XYZ'), axis=0)
    for i, n in enumerate(('pc_x', 'pc_y', 'pc_z')): Qn[:, int(m.jnt_qposadr[m.joint(n).id])] = Pn[:, i, 3]
    for i, n in enumerate(('pc_rx', 'pc_ry', 'pc_rz')): Qn[:, int(m.jnt_qposadr[m.joint(n).id])] = eul[:, i]
    Qn[:, int(m.jnt_qposadr[m.joint('pipette_plunger').id])] = 0.
    if a.thumb_cap_mm >= 0 or a.thumb_button:   # thumb tip onto the plunger cap (site right_object_cap, + thumb_cap_mm along the pipette axis), ramped with the final grip
        tq = [int(m.jnt_qposadr[m.joint(n).id]) for n in names if n.startswith('r_thumb')]; td = [int(m.jnt_dofadr[m.joint(n).id]) for n in names if n.startswith('r_thumb')]
        tlo = np.array([m.jnt_range[m.joint(n).id][0] for n in names if n.startswith('r_thumb')]); thi = np.array([m.jnt_range[m.joint(n).id][1] for n in names if n.startswith('r_thumb')])
        sc, st = m.site('right_object_cap').id, m.site('right_thumb_tip').id; jac = np.zeros((3, m.nv)); res_ = []; qprev = None
        for i in np.flatnonzero(wf > 0):
            d.qpos[:] = Qn[i]; mujoco.mj_kinematics(m, d); q = Qn[i, tq].copy() if qprev is None else qprev.copy()
            if a.thumb_button:   # (11-15) the template's thumb-on-cap point in the plunger frame (build_demo_task.THUMB_ON_CAP: the KA pipetting demo)
                pb_ = m.body('pipette_plunger').id; tgt = d.xmat[pb_].reshape(3, 3)@B.THUMB_ON_CAP+d.xpos[pb_]
            else: tgt = d.site_xpos[sc]+a.thumb_cap_mm*1e-3*Pn[i][:3, 2]
            for _ in range(40):
                d.qpos[tq] = q; mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d); e = tgt-d.site_xpos[st]
                if np.linalg.norm(e) < 3e-4: break
                mujoco.mj_jacSite(m, d, jac, None, st); J = jac[:, td]; q = np.clip(q+np.clip(J.T@np.linalg.solve(J@J.T+1e-4*np.eye(3), e), -.1, .1), tlo, thi)
            qprev = q; res_.append(np.linalg.norm(e)); Qn[i, tq] = (1-wf[i])*Qn[i, tq]+wf[i]*q
        rep['thumb_on_cap_residual_mm_end'] = round(float(res_[-1])*1e3, 2) if res_ else None
    if a.close_final:   # (11-15) the shifted final grip left middle / ring / pinky / thumb 2-4 mm off the body: zero residual from the hold start, the
        # pipette swung 14 mm / 10 deg (hanging from the index under the hook) and the teacher settled there. Close each of them onto the body:
        # per frame of the final-grip ramp, the largest step along its closing direction (flexion +; thumb: towards the body, finite difference)
        # up to touching (<= 0.3 mm), bisection; ramped with the final grip; the index (under the hook) is left as is
        G_ = PG.finger_geoms(m); pgg = PG.pair_pipette_geoms(m); out_ = {}
        for f in (('middle', 'ring', 'pinky') if a.final_grip == 'template' else ('middle', 'ring', 'pinky', 'thumb')):   # template: the thumb stays on the plunger
            jj = [i for i, n in enumerate(names) if n.startswith(f'r_{f}')]
            if f != 'thumb': dirv = np.array([1. if names[i].endswith(('mcp_flex', '_pip', '_dip')) else 0. for i in jj])
            else:
                d.qpos[:] = Qn[-1]; mujoco.mj_kinematics(m, d); b0 = min(mujoco.mj_geomDistance(m, d, g1, g2, .05, None) for g1 in G_[f] for g2 in pgg); dirv = np.zeros(len(jj))
                for t_, i in enumerate(jj):
                    d.qpos[jq[i]] += .02; mujoco.mj_kinematics(m, d); dd = min(mujoco.mj_geomDistance(m, d, g1, g2, .05, None) for g1 in G_[f] for g2 in pgg); d.qpos[jq[i]] -= .02
                    dirv[t_] = -(dd-b0)/.02
                dirv = dirv/max(1e-9, np.abs(dirv).max())
            steps = np.zeros(n_new)
            for i in np.flatnonzero(wf > 0)[::5].tolist()+[n_new-1]:
                d.qpos[:] = Qn[i]; mujoco.mj_kinematics(m, d); lo_, hi_ = 0., .6
                def dist_at(sv):
                    d.qpos[jq[jj]] = Qn[i, jq[jj]]+sv*dirv; mujoco.mj_kinematics(m, d); return min(mujoco.mj_geomDistance(m, d, g1, g2, .05, None) for g1 in G_[f] for g2 in pgg)
                if dist_at(0.) <= .0003: continue
                for _ in range(14):
                    mid = (lo_+hi_)/2
                    if dist_at(mid) > .0003: lo_ = mid
                    else: hi_ = mid
                steps[i] = hi_
            idx = np.flatnonzero(steps); full = np.interp(np.arange(n_new), idx, steps[idx]) if len(idx) else steps
            full = full*(wf > 0); Qn[:, jq[jj]] = np.clip(Qn[:, jq[jj]]+(wf*full)[:, None]*dirv[None], gp.lo[jj], gp.hi[jj]); out_[f] = round(float(np.degrees(full.max())), 1)
        rep['close_final_max_step_deg'] = out_
    import build_pickup_task as BP
    BP.fix_abduction(m, d, Qn, .0008, rep)   # crossed middle / ring fingers in the blends
    # squeeze prior on the commands: flexion joints of the four fingers +sq, thumb joints towards the pipette (sign at the grasp)
    acts = [m.actuator(i).name for i in range(m.nu)]; dq = np.zeros(m.nu)
    for i, n in enumerate(acts):
        if n.startswith('r_') and n.endswith(('mcp_flex', '_pip', '_dip')) and 'thumb' not in n: dq[i] = a.sq
    gp.place(x); base = min(mujoco.mj_geomDistance(m, gp.d, g, g2, .05, None) for g in gp.tip['thumb'] for g2 in gp.pg)
    for i, n in enumerate(acts):
        if n.startswith('r_thumb'):
            jj = names.index(n); xx = x.copy(); xx[6+jj] += .02; gp.place(xx); dd = min(mujoco.mj_geomDistance(m, gp.d, g, g2, .05, None) for g in gp.tip['thumb'] for g2 in gp.pg)
            dq[i] = -np.sign(dd-base)*a.sq if abs(dd-base) > 1e-5 else 0.
    k_close = ks+int(cut[2]); wsq = np.clip((np.arange(n_new)-k_close)/(a.close_s*FPS), 0, 1); wsq = wsq*wsq*(3-2*wsq)
    controls = Qn[:, m.jnt_qposadr[m.actuator_trnid[:, 0]]]+wsq[:, None]*dq[None]
    if ctrl_final is not None:   # (11-16) final grip commands: ramped in with the final grip (wf), the generic squeeze prior ramped out
        fa_ = [m.actuator(n).id for n in names]; off_ = a.final_ctrl_scale*(ctrl_final-q_final)
        controls[:, fa_] = Qn[:, jq]+((1-wf)*wsq)[:, None]*dq[fa_][None]+wf[:, None]*off_[None]
        rep['final_ctrl'] = {'max_offset_deg': round(float(np.degrees(np.abs(off_).max())), 1), 'end_cmd_err_deg': round(float(np.degrees(np.abs(controls[-1, fa_]-ctrl_final).max())), 2)}
    if a.settle_final > 0:   # (11-15) the final grip as a PHYSICAL equilibrium: from the hold-start state, arm kinematic at the hold pose, fingers on their
        # servos with the hold command (squeeze included), pipette free, settle_final s of physics (zero residual from the reference hold
        # start tilted the pipette ~8 deg in 0.1 s, 10 deg after 1 s: the reference grip was not an equilibrium and the teacher settled
        # there); the settled pipette-in-hand pose and finger angles replace the final grip, ramped in with it
        ds = mujoco.MjData(m); ds.qpos[:] = Qn[k_hold]; mujoco.mj_forward(m, ds); fa_ = [i for i in range(m.nu) if acts[i].startswith('r_')]
        free_q = set(int(x) for x in jq) | set(range(ao, ao+7)) | {int(m.jnt_qposadr[m.joint(n).id]) for n in ('pc_x', 'pc_y', 'pc_z', 'pc_rx', 'pc_ry', 'pc_rz', 'pipette_plunger')}
        dof_ = int(m.jnt_dofadr[m.joint('right_object_joint').id])
        free_v = {int(m.jnt_dofadr[m.joint(n).id]) for n in names} | set(range(dof_, dof_+6)) | {int(m.jnt_dofadr[m.joint(n).id]) for n in ('pc_x', 'pc_y', 'pc_z', 'pc_rx', 'pc_ry', 'pc_rz', 'pipette_plunger')}
        kq_ = np.array([i not in free_q for i in range(m.nq)]); kv_ = np.array([i not in free_v for i in range(m.nv)]); qk = Qn[k_hold].copy(); ds.ctrl[:] = controls[k_hold]
        for _ in range(int(a.settle_final/m.opt.timestep)):
            ds.qpos[kq_] = qk[kq_]; ds.qvel[kv_] = 0; mujoco.mj_step(m, ds)
        mujoco.mj_kinematics(m, ds); wb_ = m.body('right_wrist').id; ob_ = m.body('right_object').id
        Ws = np.eye(4); Ws[:3, :3] = ds.xmat[wb_].reshape(3, 3); Ws[:3, 3] = ds.xpos[wb_]; Ps = np.eye(4); Ps[:3, :3] = ds.xmat[ob_].reshape(3, 3); Ps[:3, 3] = ds.xpos[ob_]
        Dset = np.linalg.inv(Pn[k_hold])@(Wn[k_hold]@np.linalg.inv(Ws)@Ps)        # settled pipette in the old final pipette frame (same wrist)
        dqf = ds.qpos[jq]-Qn[k_hold, jq]
        for i in range(k_a, n_new):
            Pn[i] = Pn[i]@blend_T(np.eye(4), Dset, wf[i]); Qn[i, jq] = Qn[i, jq]+wf[i]*dqf; controls[i, [m.actuator(nm).id for nm in names]] += wf[i]*dqf
            Qn[i, ao:ao+3] = Pn[i, :3, 3]; qq_ = Rot.from_matrix(Pn[i, :3, :3]).as_quat(scalar_first=True); Qn[i, ao+3:ao+7] = qq_ if qq_@Qn[i-1, ao+3:ao+7] >= 0 else -qq_
        eul = np.unwrap(Rot.from_matrix(Pn[:, :3, :3]).as_euler('XYZ'), axis=0)
        for i_, n_ in enumerate(('pc_x', 'pc_y', 'pc_z')): Qn[:, int(m.jnt_qposadr[m.joint(n_).id])] = Pn[:, i_, 3]
        for i_, n_ in enumerate(('pc_rx', 'pc_ry', 'pc_rz')): Qn[:, int(m.jnt_qposadr[m.joint(n_).id])] = eul[:, i_]
        controls[:, [m.actuator(n_).id for n_ in ('R_arm_j1',)]] = controls[:, [m.actuator(n_).id for n_ in ('R_arm_j1',)]]   # (arm untouched)
        rv_ = Rot.from_matrix(Dset[:3, :3]).as_rotvec(); rep['settle_final'] = {'s': a.settle_final, 'shift_mm': (Dset[:3, 3]*1e3).round(1).tolist(), 'axial_mm': round(float(Dset[2, 3])*1e3, 1),
                                                                             'tilt_deg': round(float(np.degrees(np.linalg.norm(rv_[:2]))), 1), 'spin_deg': round(float(np.degrees(rv_[2])), 1),
                                                                             'finger_change_deg_max': round(float(np.degrees(np.abs(dqf).max())), 1)}
    ts = tn[0]+np.arange(4*(n_new-1))*SIM_DT; ctrl_sim = np.stack([np.interp(ts, tn, controls[:, i]) for i in range(m.nu)], 1)
    import build_kin_task as BK
    k_lift = k0; on_table = np.arange(n_new) < k_lift; held = tn >= tn[ks+int(cut[1])]-.3
    g0 = np.zeros(n_new, bool); gates = {k_: (np.zeros(n_new, bool) if r[k_].dtype == bool and r[k_].ndim == 1 else None) for k_ in r if k_.startswith('gate_')}
    gates = {k_: g0.copy() for k_ in gates}; gates.update(gate_pipette_held=held, gate_pipette_in_stand=on_table, gate_tube_in_rack=np.ones(n_new, bool), gate_pipette_carried=held & ~on_table)
    latch = np.zeros((n_new, m.nu), bool)
    for i, n in enumerate(acts):
        if n.startswith('r_'): latch[:, i] = held
    demo_t = np.r_[r['demo_time'][:ks], np.full(ns, r['demo_time'][k_l]), r['demo_time'][k_l:]]
    out = dict(r); out.update(timestamps=tn, controls=controls, plunger=np.zeros(n_new, np.float32), qpos_ref=Qn.astype(np.float32), qvel_ref=BK.qvel_from_qpos(m, Qn, 1/FPS),
                              ctrl_sim=ctrl_sim, sim_times=ts, phase=np.where(on_table, 0, 1).astype(np.int8), grasp_latch_mask=latch, demo_time=demo_t,
                              tip_in_tube_ref=np.zeros((n_new, 3), np.float32), pip_axis_in_tube_ref=np.zeros((n_new, 3), np.float32), **gates)
    np.savez_compressed(a.dst/'reference.npz', **out); np.savez_compressed(a.dst/'wrist_targets.npz', t=tn, right=Wn, pipette=Pn, demo_time=demo_t)
    rep['timeline_s'] = {'pre': round(float(tn[ks]), 2), 'descend': round(float(tn[ks+int(cut[1])]), 2), 'close': round(float(tn[k_close]), 2), 'lift': round(float(tn[k0]), 2),
                         'blend_end': round(float(tn[min(n_new-1, k0+nb)]), 2), 'end': round(float(tn[-1]), 2)}
    rep['reference_penetrations_gt3mm'] = B.penetrations(m, d, Qn, tn)
    tj['pickup'].update(touch_s=float(tn[ks+int(cut[1])]), lift_s=float(tn[k0]), hold_from_s=float(tn[-1]-(tg[-1]-tj['pickup']['hold_from_s'])))
    tj['frames_100hz'] = n_new; tj['ctrl_rows'] = len(ts); tj['window_ref_s'] = [0., float(tn[-1])]; tj['phases']['lift'] = float(tn[k0])
    tj['regrasp'] = rep; tj['mode'] += '; (11-14) synthesized grasp for the lift (tracker/pickup_regrasp.py)'
    (a.dst/'task.json').write_text(json.dumps(tj, indent=1, default=float)+'\n'); (a.dst/'regrasp_report.json').write_text(json.dumps(rep, indent=1, default=float)+'\n')
    print(json.dumps({k: rep.get(k) for k in ('grasp', 'ik', 'timeline_s', 'final_grip', 'thumb_on_cap_residual_mm_end', 'close_final_max_step_deg', 'settle_final', 'lift_clear', 'reference_penetrations_gt3mm')}, default=float)[:3000])


if __name__ == '__main__':
    main()
