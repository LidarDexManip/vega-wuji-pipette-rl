"""(12-09, user: "Could we design a manual reference, where from the beginning pose, the thumb and index finger pinch somewhere upper with the middle,
ring and little finger release, then the middle, ring and little finger follows and regrasp, and then thumb and index finger release and to the
grasp position in the goal.") A scripted vertical-UP finger gait (the hand moves up the pipette by D; the wrist is fixed, so the pipette moves
tip-ward through the hand by D), kinematic, from one start grip to its goal grip (skills/make_slide_goals.py sets). Phases (smooth-step in each):
  1 release + reach  middle / ring / little open (each MCP / PIP / DIP flexion - open_rad); thumb + index lift off (flexion - lift_rad at the
                     phase middle) and re-pinch D higher (their start contact points on the pipette shifted D towards the plunger, same
                     distance from the barrel axis; damped least-squares IK of the distal contact point, joint limits); pipette still
  2 drag             the pipette goes start -> goal relation (lerp + slerp); thumb + index keep their pinch points (IK every frame); M/R/L open
  3 regrasp          middle / ring / little: open -> their goal-grip joints
  4 hand-off         thumb + index: pinch -> lift -> their goal-grip joints
  hold               the goal grip
Command = posture + the grip's own squeeze (settled command - joints) on the fingers that hold in that phase (start squeeze before, goal
squeeze after). Per frame: which fingers touch (within touch_mm) and the deepest penetration. Writes <out>_{ref,start,goal}.npz in the
build_cat_refs.py format (render with skills/render_catref.py <out-prefix> --cats '' via a category name).
--gait down (12-09, vertical DOWN goals, value < 0): per cycle of <= --step-mm (a finger reaches only ~8-16 mm down with the wrist fixed):
  0 M / R / L step down (thumb + index + palm hold), 1 thumb + index step down (M / R / L + palm hold), 2 pull (fingers that got >= half the
  step keep their points while the pipette moves plunger-ward, the rest slide touching); then 3 M / R / L regrasp into the goal grip, hold.
   .venv-rl-head/bin/python -I skills/manual_ref.py skills/data/vup_rand OUT --goal-index 123 [--phase-s 0.8,1.0,0.6,0.6 --hold-s 1]
   .venv-rl-head/bin/python -I skills/manual_ref.py skills/data/vdown_full OUT --goal-index 74 --gait down [--phase-s 0.9,0.9,1.0,0.8 --step-mm 12]"""
import argparse, json, sys
from pathlib import Path
import numpy as np, mujoco
from scipy.spatial.transform import Rotation as Rot, Slerp
sys.path.insert(0, str(Path(__file__).resolve().parent))
from hand_pose_grip import HandFit, FINGERS

ROOT = Path(__file__).resolve().parents[1]
BARREL = np.array([-.0077, 0., 0.])
FLEX = {'thumb': ['thumb_cmc_flex', 'thumb_mcp', 'thumb_ip'], 'index': ['index_finger_mcp_flex', 'index_finger_pip', 'index_finger_dip'],
        'middle': ['middle_finger_mcp_flex', 'middle_finger_pip', 'middle_finger_dip'], 'ring': ['ring_finger_mcp_flex', 'ring_finger_pip', 'ring_finger_dip'],
        'pinky': ['pinky_mcp_flex', 'pinky_pip', 'pinky_dip']}
JOINTS = {'thumb': ['thumb_cmc_flex', 'thumb_cmc_abd', 'thumb_mcp', 'thumb_ip'], 'index': ['index_finger_mcp_flex', 'index_finger_mcp_abd', 'index_finger_pip', 'index_finger_dip'],
          'middle': ['middle_finger_mcp_flex', 'middle_finger_mcp_abd', 'middle_finger_pip', 'middle_finger_dip'], 'ring': ['ring_finger_mcp_flex', 'ring_finger_mcp_abd', 'ring_finger_pip', 'ring_finger_dip'],
          'pinky': ['pinky_mcp_flex', 'pinky_mcp_abd', 'pinky_pip', 'pinky_dip']}


def ss(x): x = np.clip(x, 0., 1.); return x*x*(3-2*x)


def main():
    p = argparse.ArgumentParser(); p.add_argument('prefix', help='make_slide_goals.py output prefix (<prefix>_start.npz / _goal.npz)'); p.add_argument('out')
    p.add_argument('--goal-index', type=int, default=None); p.add_argument('--value', type=float, default=20., help='pick the first goal of this slide value (mm)')
    p.add_argument('--gait', default='triangle', choices=['triangle', 'pinch', 'down'], help='(12-09) triangle: thumb + index + palm hold while middle / ring / little walk up and then pull '
                   'the pipette down; pinch: the first design (thumb + index re-pinch higher and drag; the thumb cannot reach higher in the CSV grip); '
                   'down: vertical DOWN (goal value < 0): M / R / L step down, thumb + index step down, pull, M / R / L regrasp')
    p.add_argument('--task', default='tasks/task_p01L4vtec_left_take4'); p.add_argument('--phase-s', default=''); p.add_argument('--hold-s', type=float, default=1.)
    p.add_argument('--pinch-search-deg', type=float, default=0., help='(12-09) thumb pinch point: search this +- range of angle around the barrel (best reachable)')
    p.add_argument('--open-rad', type=float, default=.45); p.add_argument('--lift-rad', type=float, default=.2); p.add_argument('--touch-mm', type=float, default=1.)
    p.add_argument('--step-mm', type=float, default=12., help='(12-09) gait down: largest slide per cycle (the fingers reach ~8-16 mm down with the wrist fixed)')
    a = p.parse_args(); R_ = lambda x: Path(x) if Path(x).is_absolute() else ROOT/x
    S = np.load(R_(a.prefix+'_start.npz')); G = np.load(R_(a.prefix+'_goal.npz'))
    gi = a.goal_index if a.goal_index is not None else int(np.flatnonzero(np.isclose(G['value'], a.value))[0]); j = int(G['j'][gi]); D = float(G['value'][gi])*1e-3
    m = mujoco.MjModel.from_xml_path(str(R_(a.task)/'scene.xml')); d = mujoco.MjData(m); acts = [m.actuator(i).name for i in range(m.nu)]
    act = [i for i, n in enumerate(acts) if n.startswith(('R_arm', 'r_'))]; fin = [i for i, n in enumerate(acts) if n.startswith('r_')]; fn = [acts[i] for i in fin]
    fq = np.array([m.jnt_qposadr[m.actuator_trnid[i, 0]] for i in fin]); fv = np.array([m.jnt_dofadr[m.actuator_trnid[i, 0]] for i in fin])
    jr = np.array([m.jnt_range[m.actuator_trnid[i, 0]] for i in fin]); lo, hi = m.actuator_ctrlrange[fin, 0], m.actuator_ctrlrange[fin, 1]
    col = {n[2:]: k for k, n in enumerate(fn)}; wb, ob = m.body('right_wrist').id, m.body('right_object').id; oq = int(m.jnt_qposadr[m.body('right_object').jntadr[0]])
    qs, cs = S['qpos'][j].astype(float), S['cmd'][j].astype(float); qg, cg = G['qpos'][gi].astype(float), G['ctrl'][gi].astype(float)
    T = lambda b: np.block([[d.xmat[b].reshape(3, 3), d.xpos[b][:, None]], [np.zeros((1, 3)), np.ones((1, 1))]])
    d.qpos[:] = qs; mujoco.mj_forward(m, d); W0 = T(wb); Ls = np.linalg.inv(W0)@T(ob); Lg = G['L'][gi].astype(float)
    hf = HandFit(m, mujoco.MjData(m), fq, fn, qs[fq]); hf.use_arm(qs); fo = np.array(hf.finger_of)
    fs, fg = qs[fq].copy(), qg[fq].copy(); off_s, off_g = cs[fin]-fs, cg[fin]-fg

    def pose(f, L):   # kinematic state: arm of the start, fingers f, pipette at relation L
        q = qs.copy(); q[fq] = f; Ow = W0@L; q[oq:oq+3] = Ow[:3, 3]; qt = np.zeros(4); mujoco.mju_mat2Quat(qt, Ow[:3, :3].reshape(-1)); q[oq+3:oq+7] = qt
        d.qpos[:] = q; mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)

    # pinch points: the thumb / index distal contact points at the start (hand side in the distal body frame, pipette side in the pipette frame)
    hf.set(fs, Ls); Dd, Pp = hf.dists(points=True)
    tip_b = {f: m.body('right_'+f+('_distal' if f in ('thumb', 'pinky') else '_finger_distal')).id for f in ('thumb', 'index', 'middle', 'ring', 'pinky')}
    pin = {}
    for f, k in zip(('thumb', 'index', 'middle', 'ring', 'pinky'), hf.tips):
        ph, pp = Pp[k, :3], Pp[k, 3:]; hd = hf.d; Rb, pb = hd.xmat[tip_b[f]].reshape(3, 3), hd.xpos[tip_b[f]]; Ro, po = hd.xmat[ob].reshape(3, 3), hd.xpos[ob]
        loc = Rb.T@(ph-pb); pcp = Ro.T@(pp-po); rad = pcp-BARREL; rad[2] = 0.; pin[f] = dict(loc=loc, p0=pcp, p=pcp+np.array([0, 0, D]), rad=float(np.linalg.norm(rad)), d0=float(Dd[k]*1e3))   # p: D higher (+z = plunger)

    def ik(f, fcur, L, it=60):   # move finger f's distal contact point onto its pinch point (pipette at L)
        cols = [col[n] for n in JOINTS[f]]; x = fcur.copy()
        for _ in range(it):
            pose(x, L); Rb, pb = d.xmat[tip_b[f]].reshape(3, 3), d.xpos[tip_b[f]]; pw = Rb@pin[f]['loc']+pb
            Ow = W0@L; tw = Ow[:3, :3]@pin[f]['p']+Ow[:3, 3]; e = tw-pw
            if np.linalg.norm(e) < 2e-4: break
            jp = np.zeros((3, m.nv)); mujoco.mj_jac(m, d, jp, None, pw, tip_b[f]); J = jp[:, fv[cols]]
            dx = J.T@np.linalg.solve(J@J.T+1e-4*np.eye(3), e); x[cols] = np.clip(x[cols]+dx, jr[cols, 0], jr[cols, 1])
        return x, float(np.linalg.norm(e)*1e3)
    from scipy.optimize import least_squares
    gfin = {f: [g for g, fo_ in zip(hf.hand, hf.finger_of) if fo_ == f] for f in ('thumb', 'index', 'middle', 'ring', 'pinky')}
    ftmp = np.zeros(6)
    def fdist(f, cap=.03):   # signed distance (m) of every collision geom of finger f to the pipette (current d)
        out = []
        for h in gfin[f]:
            v = cap
            for pg in hf.pip:
                if np.linalg.norm(d.geom_xpos[h]-d.geom_xpos[pg]) > m.geom_rbound[h]+m.geom_rbound[pg]+cap: continue
                v = min(v, mujoco.mj_geomDistance(m, d, h, pg, cap, ftmp))
            out.append(v)
        return np.array(out)
    def tid():   # (12-09, user: "the thumb and index fingers should pinch on the pipette not each other") thumb-index distance (mm, current d)
        return min(mujoco.mj_geomDistance(m, d, a_, b_, .02, ftmp) for a_ in gfin['thumb'] for b_ in gfin['index'])*1e3
    def solve(f, fcur, L, target=None, keep_contact=False, x_ref=None, w_reg=.03, sep_mm=3., w_contact=3.):
        """(12-09) finger f's 4 joints: reach target (its contact point onto pin[f]['p'] in the pipette frame) and / or keep its distal link touching
        (distance ~ +0.3 mm), every link of f outside the pipette (penetration penalised x20), close to x_ref (deg x w_reg)"""
        cols = [col[n] for n in JOINTS[f]]; x0 = fcur[cols].copy(); xr = (x_ref if x_ref is not None else fcur)[cols]; dist_tip = gfin[f].index(hf.hand[hf.tips[('thumb', 'index', 'middle', 'ring', 'pinky').index(f)]])
        def res(x):
            ff = fcur.copy(); ff[cols] = x; pose(ff, L); dd = fdist(f)*1e3; r = [20*np.clip(-dd, 0, None), w_reg*np.degrees(x-xr)]
            if target is not None:
                Rb, pb = d.xmat[tip_b[f]].reshape(3, 3), d.xpos[tip_b[f]]; pw = Rb@pin[f]['loc']+pb; Ow = W0@L; tw = Ow[:3, :3]@target+Ow[:3, 3]; r.append(3e3*(tw-pw))
            if keep_contact: r.append([w_contact*(dd[dist_tip]-.3)])
            if f in ('thumb', 'index') and sep_mm > 0: r.append([20*max(0., sep_mm-tid())])   # thumb and index never press on each other
            return np.concatenate([np.atleast_1d(np.asarray(v, float)) for v in r])
        sol = least_squares(res, x0, bounds=(jr[cols, 0], jr[cols, 1]), diff_step=1e-3, max_nfev=80); out = fcur.copy(); out[cols] = sol.x
        pose(out, L); dd = fdist(f)*1e3; err = 0.
        if target is not None:
            Rb, pb = d.xmat[tip_b[f]].reshape(3, 3), d.xpos[tip_b[f]]; Ow = W0@L; err = float(np.linalg.norm(Ow[:3, :3]@target+Ow[:3, 3]-(Rb@pin[f]['loc']+pb))*1e3)
        return out, err, float(max(0., -dd.min()))
    ph = [float(x) for x in (a.phase_s or {'triangle': '0.8,0.4,0.9,1.0,0.6', 'down': '0.9,0.9,1.0,0.8'}.get(a.gait, '0.8,1.0,0.6,0.6')).split(',')]; nfr = [max(int(round(t/.02)), 1) for t in ph]; H = int(round(a.hold_s/.02))
    if a.gait == 'down': assert D < 0, 'gait down needs a vertical-DOWN goal (value < 0)'
    MRP = [col[n] for f in ('middle', 'ring', 'pinky') for n in FLEX[f]]; TI = [col[n] for f in ('thumb', 'index') for n in JOINTS[f]]
    TIflex = [col[n] for f in ('thumb', 'index') for n in FLEX[f]]
    f_open = fs.copy(); f_open[MRP] = np.clip(fs[MRP]-a.open_rad, jr[MRP, 0], jr[MRP, 1])
    ones = np.ones(20); zero = np.zeros(20); frames = []; errs = [0.]; err_p = err_i = 0.
    if a.gait == 'triangle':
        # (12-09, user: "for the pinch motion with thumb and index finger, you can leverage the palm to make a triangle contact points to be stable when
        # the middle, ring and little fingers move and move upward") thumb + index + palm hold; M / R / L walk up D, regrasp, pull the pipette down D
        MRPall = [col[n] for f in ('middle', 'ring', 'pinky') for n in JOINTS[f]]; MRPflex = MRP
        # 0 (12-09, user: "move the thumb and index finger to reach higher before this clip"): M / R / L + palm hold; thumb + index lift and re-grasp
        # D higher (as far as each can without entering the pipette: the thumb only ~5 mm from the CSV grip)
        nfr0 = nfr[0]; f_ti = fs.copy(); reach = {}
        for f in ('thumb', 'index'): f_ti, reach[f], _ = solve(f, f_ti, Ls, target=pin[f]['p'])
        # (12-09, user: "when the middle, ring and little fingers are moving, the thumb and index fingers should keep in contact with the pipette"):
        # close each onto the pipette wherever it got to (an unreachable target left the thumb floating)
        for f in ('thumb', 'index'): f_ti, _, _ = solve(f, f_ti, Ls, keep_contact=True, x_ref=f_ti)
        hf.set(f_ti, Ls); Dd2, Pp2 = hf.dists(points=True)
        ti_up = {f: float((np.linalg.inv(W0@Ls)@np.r_[Pp2[k, 3:], 1.])[2]*1e3-pin[f]['p0'][2]*1e3) for f, k in (('thumb', hf.tips[0]), ('index', hf.tips[1]))}
        for k in range(nfr[0]):
            s = ss((k+1)/nfr[0]); f = fs.copy(); f[TI] = fs[TI]+(f_ti[TI]-fs[TI])*s; lift = np.sin(np.pi*s)*a.lift_rad; f[TIflex] = np.clip(f[TIflex]-lift, jr[TIflex, 0], jr[TIflex, 1])
            for f_ in ('thumb', 'index'): f, _, _ = solve(f_, f, Ls, x_ref=f, w_reg=.3)
            w = ones.copy(); w[[c for c in range(20) if c not in TI]] = 1.5; w[TI] = np.clip(1-np.sin(np.pi*min(1., 2*s)) if s < .5 else (s-.5)*2, 0, 1); frames.append((f, Ls, w, zero))
        nfr = nfr[1:]; fb = fs.copy(); fb[TI] = f_ti[TI]   # the rest of the triangle gait starts from the higher thumb / index pinch
        f_up = fb.copy()
        for f in ('middle', 'ring', 'pinky'): f_up, reach[f], _ = solve(f, f_up, Ls, target=pin[f]['p'])
        # (12-09, user: "why does the middle, ring and little finger slide at the bottom") they reach only part of D: close each onto the pipette where it
        # landed (touching, not sinking), then hold exactly that point on the pipette during the pull (not the planned, unreachable one)
        for f in ('middle', 'ring', 'pinky'): f_up, _, _ = solve(f, f_up, Ls, keep_contact=True, x_ref=f_up)
        hold_p = {}
        pose(f_up, Ls); Owi = np.linalg.inv(W0@Ls)
        for f in ('middle', 'ring', 'pinky'): Rb, pb = d.xmat[tip_b[f]].reshape(3, 3), d.xpos[tip_b[f]]; hold_p[f] = (Owi@np.r_[Rb@pin[f]['loc']+pb, 1.])[:3]
        print('reach errors (mm):', {k: round(v, 1) for k, v in reach.items()}, '| thumb / index moved up the pipette (mm):', {k: round(v, 1) for k, v in ti_up.items()}, flush=True)
        firm = ones.copy(); firm[TI] = 1.5   # a firmer thumb / index pinch while M / R / L are off
        for k in range(nfr[0]):   # 1a triangle: squeeze thumb + index
            s = ss((k+1)/nfr[0]); w = ones.copy(); w[TI] = 1+.5*s; frames.append((fb.copy(), Ls, w, zero))
        for k in range(nfr[1]):   # 1b M / R / L release, lift, reach D higher, regrasp (pipette still); every frame pushed out of the pipette
            s = ss((k+1)/nfr[1]); f = fb.copy(); f[MRPall] = fb[MRPall]+(f_up[MRPall]-fb[MRPall])*s; lift = np.sin(np.pi*s)*a.open_rad
            f[MRPflex] = np.clip(f[MRPflex]-lift, jr[MRPflex, 0], jr[MRPflex, 1])
            for f_ in ('middle', 'ring', 'pinky'): f, _, _ = solve(f_, f, Ls, x_ref=f, w_reg=.3)
            w = firm.copy(); w[MRPall] = np.clip(1-np.sin(np.pi*min(1., 2*s)) if s < .5 else (s-.5)*2, 0, 1); frames.append((f, Ls, w, zero))
        rs = Slerp([0., 1.], Rot.from_matrix(np.stack([Ls[:3, :3], Lg[:3, :3]]))); fcur = f_up.copy()
        for k in range(nfr[2]):   # 2 pull: M / R / L keep their new points on the pipette while it moves start -> goal; thumb + index ease off (slide)
            s = ss((k+1)/nfr[2]); L = np.eye(4); L[:3, :3] = rs(s).as_matrix(); L[:3, 3] = (1-s)*Ls[:3, 3]+s*Lg[:3, 3]; e_ = []
            for f in ('middle', 'ring', 'pinky'): fcur, ef, _ = solve(f, fcur, L, target=hold_p[f], keep_contact=True, x_ref=fcur); e_.append(ef)
            for f in ('thumb', 'index'): fcur, _, _ = solve(f, fcur, L, keep_contact=True, x_ref=fb)   # thumb / index slide: touching, not sinking
            errs.append(max(e_)); f = fcur.copy(); w = ones.copy(); w[TI] = 0.; frames.append((f, L, w, zero))
        f_pull = frames[-1][0].copy()
        for k in range(nfr[3]):   # 3 hand-off: every finger to the goal grip (thumb / index lift in between)
            s = ss((k+1)/nfr[3]); f = f_pull+(fg-f_pull)*s; lift = np.sin(np.pi*s)*a.lift_rad; f[TIflex] = np.clip(f[TIflex]-lift, jr[TIflex, 0], jr[TIflex, 1])
            for _rep in range(2):   # hand-off into the CSV goal grip: no pinch separation, weaker pull to the straight path, two passes
                for f_ in ('thumb', 'index', 'middle', 'ring', 'pinky'): f, _, _ = solve(f_, f, Lg, x_ref=f, w_reg=.1, sep_mm=0.)
            ws = ones.copy()*(1-s); ws[TI] = 0.; wg = ones.copy()*s; frames.append((f, Lg, ws, wg))
        err_p = round(max(reach.values()), 2); nfr = [nfr0]+nfr
    moved = None
    if a.gait == 'down':
        # (12-09, user: "generate the vertical down reference, where the middle, ring, little fingers first shuffle down and then thumb and index finger
        # move down, followed by the middle, ring, and little finger regrasp") the hand moves DOWN the pipette by |D| (towards the tip); wrist fixed, so the
        # pipette moves plunger-ward through the hand. With the wrist fixed a finger reaches only ~8 (little) - 16 (index) mm down the pipette, so the
        # cycle [M / R / L step down, thumb + index step down, pull] repeats in steps of <= step_mm, then M / R / L regrasp into the goal grip.
        MRPall = [col[n] for f in ('middle', 'ring', 'pinky') for n in JOINTS[f]]; F5 = ('thumb', 'index', 'middle', 'ring', 'pinky'); reach = {}
        ncy = int(np.ceil(abs(D)*1e3/a.step_mm-1e-6)); Dc = D/ncy
        rs = Slerp([0., 1.], Rot.from_matrix(np.stack([Ls[:3, :3], Lg[:3, :3]])))
        def Lat(u): X = np.eye(4); X[:3, :3] = rs(u).as_matrix(); X[:3, 3] = (1-u)*Ls[:3, 3]+u*Lg[:3, 3]; return X
        def release(s): return np.clip(1-np.sin(np.pi*min(1., 2*s)) if s < .5 else (s-.5)*2, 0, 1)   # squeeze weight of a finger that lets go and re-grips
        def landed(fcur, L, fl=F5):   # where each finger's distal contact point sits on the pipette (pipette frame, relation L)
            pose(fcur, L); Owi = np.linalg.inv(W0@L); out = {}
            for f in fl: Rb, pb = d.xmat[tip_b[f]].reshape(3, 3), d.xpos[tip_b[f]]; out[f] = (Owi@np.r_[Rb@pin[f]['loc']+pb, 1.])[:3]
            return out
        fcur = fs.copy(); Lc = Ls.copy(); cur = {f: pin[f]['p0'].copy() for f in F5}; step = np.array([0., 0., Dc]); cyc = []
        for c in range(ncy):
            # 0 M / R / L step down: thumb + index + palm hold (firmer pinch); M / R / L release, reach |Dc| lower, close onto the pipette where they land
            f0 = fcur.copy(); f_m = fcur.copy(); rc = {}
            for f in ('middle', 'ring', 'pinky'): f_m, rc[f], _ = solve(f, f_m, Lc, target=cur[f]+step)
            for f in ('middle', 'ring', 'pinky'): f_m, _, _ = solve(f, f_m, Lc, keep_contact=True, x_ref=f_m)
            for k in range(nfr[0]):
                s = ss((k+1)/nfr[0]); f = f0.copy(); f[MRPall] = f0[MRPall]+(f_m[MRPall]-f0[MRPall])*s; lift = np.sin(np.pi*s)*a.open_rad
                f[MRP] = np.clip(f[MRP]-lift, jr[MRP, 0], jr[MRP, 1])
                for f_ in ('middle', 'ring', 'pinky'): f, _, _ = solve(f_, f, Lc, x_ref=f, w_reg=.3)
                for f_ in ('thumb', 'index'): f, _, _ = solve(f_, f, Lc, keep_contact=True, x_ref=f0, w_contact=30.)   # thumb / index stay on the pipette
                w = ones.copy(); w[TI] = 1.5; w[MRPall] = release(s); frames.append((f, Lc, w, zero))
            # 1 thumb + index step down: M / R / L (firmer) + palm hold their new points; thumb + index lift, re-pinch |Dc| lower (never on each other)
            f_t = f_m.copy()
            for f in ('thumb', 'index'): f_t, rc[f], _ = solve(f, f_t, Lc, target=cur[f]+step)
            for f in ('thumb', 'index'): f_t, _, _ = solve(f, f_t, Lc, keep_contact=True, x_ref=f_t)
            for k in range(nfr[1]):
                s = ss((k+1)/nfr[1]); f = f_m.copy(); f[TI] = f_m[TI]+(f_t[TI]-f_m[TI])*s; lift = np.sin(np.pi*s)*a.lift_rad; f[TIflex] = np.clip(f[TIflex]-lift, jr[TIflex, 0], jr[TIflex, 1])
                for f_ in ('thumb', 'index'): f, _, _ = solve(f_, f, Lc, x_ref=f, w_reg=.3)
                w = ones.copy(); w[MRPall] = 1.5; w[TI] = release(s); frames.append((f, Lc, w, zero))
            hold_p = landed(f_t, Lc); got = {f: float((hold_p[f][2]-cur[f][2])*1e3) for f in F5}
            # 2 pull: fingers that got >= half the step keep their new points while the pipette moves |Dc| plunger-ward; the others slide (stay touching)
            holders = [f for f in F5 if got[f] <= .5*Dc*1e3]; fcur = f_t.copy(); L1 = Lat((c+1)/ncy); u0 = c/ncy
            for k in range(nfr[2]):
                s = ss((k+1)/nfr[2]); L = Lat(u0+(1./ncy)*s); e_ = []
                for f in ('middle', 'ring', 'pinky', 'thumb', 'index'):
                    if f in holders: fcur, ef, _ = solve(f, fcur, L, target=hold_p[f], keep_contact=True, x_ref=fcur, w_contact=30.); e_.append(ef)
                    else: fcur, _, _ = solve(f, fcur, L, keep_contact=True, x_ref=f_t, w_contact=30.)
                errs.append(max(e_) if e_ else 0.); frames.append((fcur.copy(), L, ones.copy(), zero))
            Lc = L1; cur = landed(fcur, Lc)
            for f in F5: reach[f] = max(reach.get(f, 0.), rc[f])
            cyc.append(dict(step_mm={f: round(v, 1) for f, v in got.items()}, holders=holders))
        moved = {f: round(float((cur[f][2]-pin[f]['p0'][2])*1e3), 1) for f in F5}
        print('%d cycle(s) of %.1f mm | per cycle (mm each finger got, holders in the pull):' % (ncy, Dc*1e3), cyc, '| total moved along the pipette (mm):', moved, flush=True)
        f_pull = fcur.copy()
        # 3 M / R / L regrasp: thumb + index + palm hold; M / R / L release, lift and close into the goal grip; thumb + index settle into the goal grip
        for k in range(nfr[3]):
            s = ss((k+1)/nfr[3]); f = f_pull+(fg-f_pull)*s; lift = np.sin(np.pi*s)*a.open_rad; f[MRP] = np.clip(f[MRP]-lift, jr[MRP, 0], jr[MRP, 1])
            for _rep in range(2):
                for f_ in ('middle', 'ring', 'pinky'): f, _, _ = solve(f_, f, Lg, x_ref=f, w_reg=.1, sep_mm=0.)
                for f_ in ('thumb', 'index'): f, _, _ = solve(f_, f, Lg, x_ref=f, w_reg=.1, sep_mm=0., keep_contact=True, w_contact=30.)
            ws = ones.copy()*(1-s); wg = ones.copy()*s; ws[MRPall] = max(0., 1-2*s); wg[MRPall] = max(0., 2*s-1); frames.append((f, Lg, ws, wg))
        nfr = [nfr[0], nfr[1], nfr[2]]*ncy+[nfr[3]]   # per-phase frame counts, every cycle
        err_p = round(max(reach.values()), 2)
    if a.gait == 'pinch' and a.pinch_search_deg > 0:   # rotate the thumb's target about the barrel axis (same height / radius) and keep the best reachable one
        base_p = pin['thumb']['p'].copy(); best = None
        for ang in np.arange(-a.pinch_search_deg, a.pinch_search_deg+1e-6, 10.):
            c_, s_ = np.cos(np.radians(ang)), np.sin(np.radians(ang)); v = base_p-BARREL; pin['thumb']['p'] = BARREL+np.array([c_*v[0]-s_*v[1], s_*v[0]+c_*v[1], v[2]])
            x_, e_ = ik('thumb', fs, Ls)
            if best is None or e_ < best[1]: best = (pin['thumb']['p'].copy(), e_, ang)
        pin['thumb']['p'] = best[0]; print('thumb pinch angle %+.0f deg -> IK error %.1f mm' % (best[2], best[1]), flush=True)
    if a.gait == 'pinch':
        f_pinch, err_p = ik('thumb', fs, Ls); f_pinch, err_i = ik('index', f_pinch, Ls); f_pinch[MRP] = f_open[MRP]
        # 1 release + reach
        for k in range(nfr[0]):
            s = ss((k+1)/nfr[0]); f = fs+(f_pinch-fs)*s; lift = np.sin(np.pi*s)*a.lift_rad; f[TIflex] = np.clip(f[TIflex]-lift, jr[TIflex, 0], jr[TIflex, 1])
            wsq = ones.copy(); wsq[MRP] = 1-s; wsq[TI] = 1-np.sin(np.pi*s); frames.append((f, Ls, wsq, zero))
        # 2 drag
        rs = Slerp([0., 1.], Rot.from_matrix(np.stack([Ls[:3, :3], Lg[:3, :3]]))); fcur = f_pinch.copy()
        for k in range(nfr[1]):
            s = ss((k+1)/nfr[1]); L = np.eye(4); L[:3, :3] = rs(s).as_matrix(); L[:3, 3] = (1-s)*Ls[:3, 3]+s*Lg[:3, 3]
            fcur, e1 = ik('thumb', fcur, L); fcur, e2 = ik('index', fcur, L); errs.append(max(e1, e2)); w = zero.copy(); w[TI] = 1.; frames.append((fcur.copy(), L, w, zero))
        f_drag = fcur.copy()
        # 3 regrasp (M / R / L to the goal grip)
        for k in range(nfr[2]):
            s = ss((k+1)/nfr[2]); f = f_drag.copy(); f[MRP] = f_open[MRP]+(fg[MRP]-f_open[MRP])*s; ws = zero.copy(); ws[TI] = 1.; wg = zero.copy(); wg[MRP] = s; frames.append((f, Lg, ws, wg))
        # 4 hand-off (thumb / index to the goal grip, lifting in between)
        for k in range(nfr[3]):
            s = ss((k+1)/nfr[3]); f = f_drag.copy(); f[MRP] = fg[MRP]; f[TI] = f_drag[TI]+(fg[TI]-f_drag[TI])*s; lift = np.sin(np.pi*s)*a.lift_rad
            f[TIflex] = np.clip(f[TIflex]-lift, jr[TIflex, 0], jr[TIflex, 1]); ws = zero.copy(); ws[TI] = 1-np.sin(np.pi*s)-s*0; ws = np.clip(ws, 0, 1); ws[TI] *= (1-s)
            wg = zero.copy(); wg[MRP] = 1.; wg[TI] = s**2; frames.append((f, Lg, ws, wg))
    for k in range(H): frames.append((fg.copy(), Lg, zero, ones))
    K = sum(nfr); n = len(frames); qf = np.array([x[0] for x in frames]); Lk = np.array([x[1] for x in frames])
    cmd = np.tile(cs[act], (n, 1)); fpos = [act.index(i) for i in fin]
    cmd[:, fpos] = np.clip(qf+np.array([x[2] for x in frames])*off_s[None]+np.array([x[3] for x in frames])*off_g[None], lo, hi)
    # per-frame contacts / penetration (kinematic)
    touch, deep = [], []
    for k in range(n):
        hf.set(qf[k], Lk[k]); dd = hf.dists()*1e3; touch.append([(dd[fo == f] < a.touch_mm).any() for f in FINGERS]); deep.append(max(0., -dd.min()))
    touch = np.array(touch); deep = np.array(deep); bnd = np.cumsum([0]+nfr+[H])
    pn = {'triangle': ('0 thumb+index reach up', '1a triangle', '1b M/R/L walk up', '2 pull', '3 hand-off', 'hold'),
          'down': tuple('c%d %s' % (c+1, x) for c in range((len(nfr)-1)//3) for x in ('0 M/R/L step down', '1 thumb+index step down', '2 pull'))+('3 M/R/L regrasp', 'hold')}.get(
              a.gait, ('1 release+reach', '2 drag', '3 regrasp', '4 hand-off', 'hold'))
    summ = {nm: dict(touching={f: round(float(touch[bnd[i]:bnd[i+1], k].mean()), 2) for k, f in enumerate(FINGERS)}, deepest_mm=round(float(deep[bnd[i]:bnd[i+1]].max()), 1))
            for i, nm in enumerate(pn)}
    meta = dict(category='down' if a.gait == 'down' else 'up', source='manual_ref.py', moved_along_pipette_mm=moved, cycles=(cyc if a.gait == 'down' else None), step_mm=a.step_mm, goals=a.prefix, goal_index=gi, start_index=j, slide_mm=D*1e3, phase_s=ph, hold_s=a.hold_s, open_rad=a.open_rad, lift_rad=a.lift_rad,
                gait=a.gait, ik_err_reach_mm=round(float(err_p), 2), pinch_ik_err_mm=[round(float(err_p), 2), round(float(err_i), 2)], drag_ik_err_max_mm=round(float(max(errs)), 2), start_tip_dist_mm=[round(pin['thumb']['d0'], 1), round(pin['index']['d0'], 1)],
                phases=summ, thumb_index_up_mm=({k: round(v, 1) for k, v in ti_up.items()} if a.gait == 'triangle' else None), reach_err_mm=({k: round(v, 1) for k, v in reach.items()} if a.gait in ('triangle', 'down') else None), motion_frames=int(K), frames=int(n), finger_mode='manual gait (scripted)', take='manual', t0=0., t1=round(K*.02, 2), slow=1., demo_fingers=1., demo={})
    np.savez_compressed(a.out+'_ref.npz', act_names=np.array([acts[i] for i in act]), cmd=cmd.astype(np.float32), Lp=Lk[:, :3, 3].astype(np.float32), LR=Lk[:, :3, :3].astype(np.float32),
                        qf=qf.astype(np.float32), motion_frames=K, meta=json.dumps(meta))
    np.savez_compressed(a.out+'_start.npz', qpos=qs[None], cmd=cs[None], take=np.array(['manual']), frame=np.array([0]))
    np.savez_compressed(a.out+'_goal.npz', j=np.array([0]), kind=np.array([0]), value=np.array([D*1e3]), L=Lg[None], q=fg[None], qpos=qg[None], info=json.dumps(dict(finger_names=fn, **meta)))
    print(json.dumps(meta, indent=1))


if __name__ == '__main__':
    main()
