"""TRACKER (11-14): a kinematic-reference task "pick the pipette up from the flat table and hold it" from one retargeted do-as-i-do RGB-D
demo (HF ytung/pipette-tasks, e.g. episodes/pipette_pickup_01_depth, retargeting/right_pipette/<variant>). Layer: TASK EXPORT (no RL).
Right hand only; the in-hand adjustment of the demo (the pipette slides ~5 cm and turns ~40 deg in the hand until the thumb is on the plunger)
is KEPT: the hand follows the retargeting's own grasp frame by frame (not a latched template grasp). The demo's put-down is cut off.

Stages (main(); the numbers it decides are in OUT/build_report.json)
  1 frames     camera -> table (build_demo_task.table_frame: RANSAC table plane, x perpendicular to the far table edge); demo poses (retargeting
               world -> camera -> table): wrist, pipette (the retargeting's object pose, the one its hand was solved against; sim frame = data
               frame . Rz(-90 deg)), the 20 finger joints
  2 clock      reference time t -> demo time tau(t): --pre-s still at the first tracked frame, a min-jerk ease-in (--ease-s of reference time),
               the demo at real speed, an ease-out ending at --t-cut with zero speed, then --hold-s still in the final grip
  3 placement  a planar rigid move of the whole demo on the table (pipette rest centre at (x, y) in the world, extra yaw about the vertical),
               searched for right-arm reachability by CONTINUOUS IK along the wrist path (batched over candidates, 3 start seeds), then the
               smallest yaw change / nearest to the stand's old place; or fixed by --place X Y YAW_DEG
  4 scene      template scene (tasks/task_kin_noprior_press: robot, Wuji hands, pipette + plunger, tube, table, rack, stand) with the stand moved
               out of reach (--stand-xy), the rack / tube left where they are (the left arm stays still), the pipette lying at its rest pose
  5 rest       the pipette settled on the table by physics (robot still, 1 s): its rest pose replaces the demo's static start; the whole demo
               (wrist + pipette) is moved rigidly by settled . demo_rest^-1 (mm / deg), so the hand-pipette relation is unchanged
  6 paths      wrist / pipette / fingers at tau(t) (30 fps -> 100 Hz, Gaussian smoothing --smooth-s); the pipette is exactly at rest until the
               hand starts moving it (1.5 mm / 2 deg off the rest pose), blended in over 0.15 s
  7 arms       right arm: continuous IK at 100 Hz from the best start seed; left arm, waist, left hand: the template's first frame, still
  8 outputs    reference.npz (env format: qpos / qvel / controls at 100 Hz, ctrl_sim at 400 Hz, phase 0 on the table / 1 lifted, gates:
               gate_pipette_held from the first hand contact - 0.3 s, gate_pipette_in_stand = on the table (the env's 'stand' holder =
               the pipette's table placement, see extras.holder.stand_centre), tube gates: in the rack, never held), scene.xml, task.json,
               build_report.json (IK, smoothness, penetrations incl. hand vs table), wrist_targets.npz

  .venv-rl-head/bin/python -I tracker/build_pickup_task.py EPISODE_DIR tasks/task_<name>_noprior [--variant contact_w10_fbp] [--force]
OUT must sit in tasks/ (the scene's asset paths are relative).
"""
import argparse, json, math, sys, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np, mujoco, torch
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as Rot

HERE = Path(__file__).resolve().parent; V = HERE.parent
sys.path.insert(0, str(V/'rl')); sys.path.insert(0, str(V/'common')); sys.path.insert(0, str(HERE))
import build_demo_task as B
from build_demo_task import T_, inv, rotz, minjerk

FPS, SIM_DT = B.FPS, B.SIM_DT
SEARCH = dict(x=(.28, .32, .36, .40, .44, .48), y=(.08, .14, .20, .26, .32), yaw_deg=(-60, -40, -20, 0, 20, 40, 60), every=3, feasible=4.)
REST_MOVE = dict(mm=1.5, deg=2., blend_s=.15)


def ease_clock(a):
    """reference time grid tg (100 Hz from 0) and demo time tau(tg) (see stage 2); the demo runs at 1 / --slow of its speed"""
    t0, t1, L, sl = a.t_v0, a.t_cut, a.ease_s, a.slow
    lin0, lin1 = t0+L/2/sl, t1-L/2/sl                         # demo times where the ease-in ends / the ease-out starts
    if lin1 < lin0: raise SystemExit('--t-cut too close to the first tracked frame for the eases')
    Tl = (lin1-lin0)*sl; T = a.pre_s+L+Tl+L+a.hold_s; tg = np.round(np.arange(0, T+1e-9, 1/FPS), 6); tau = np.empty_like(tg)
    u = np.linspace(0, 1, 2001); s = minjerk(u); I = np.r_[0, np.cumsum((s[1:]+s[:-1])/2*np.diff(u))]   # int_0^u minjerk, I(1) = 0.5
    for i, t in enumerate(tg):
        if t < a.pre_s: tau[i] = t0
        elif t < a.pre_s+L: tau[i] = t0+L/sl*np.interp((t-a.pre_s)/L, u, I)
        elif t < a.pre_s+L+Tl: tau[i] = lin0+(t-a.pre_s-L)/sl
        elif t < a.pre_s+2*L+Tl: uu = (t-a.pre_s-L-Tl)/L; tau[i] = lin1+L/sl*(uu-np.interp(uu, u, I))   # d tau / dt = (1 - minjerk) / slow
        else: tau[i] = t1
    return tg, np.minimum(tau, t1)


def desk_edge(scene, near_dx):
    """tracker/move_table.py's edit inside the build: the table's near (robot-side) edge and near legs moved by near_dx towards the robot"""
    import xml.etree.ElementTree as ET
    f = lambda s: np.array([float(x) for x in s.split()])
    tree = ET.parse(scene); G = {g.get('name'): g for g in tree.getroot().iter('geom') if (g.get('name') or '').startswith('furn_table_')}
    top = G['furn_table_0']; p, s = f(top.get('pos')), f(top.get('size')); near0, far0 = p[0]+s[0], p[0]-s[0]; near1 = near0+near_dx
    p[0], s[0] = (near1+far0)/2, (near1-far0)/2; top.set('pos', ' '.join(f'{x:.9f}' for x in p)); top.set('size', ' '.join(f'{x:.9f}' for x in s))
    for n, g in G.items():
        if n == 'furn_table_0': continue
        q = f(g.get('pos'))
        if q[0] > (near0+far0)/2: q[0] += near_dx; g.set('pos', ' '.join(f'{x:.9f}' for x in q))
    tree.write(scene, encoding='unicode'); return [round(near0, 4), round(near1, 4)]


FINGERS = ('thumb', 'index', 'middle', 'ring', 'pinky')
FLEX = {'thumb': ('r_thumb_cmc_flex', 'r_thumb_mcp', 'r_thumb_ip'), **{f: (f'r_{f}{"_finger" if f != "pinky" else ""}_mcp_flex', f'r_{f}{"_finger" if f != "pinky" else ""}_pip',
                                                                               f'r_{f}{"_finger" if f != "pinky" else ""}_dip') for f in FINGERS[1:]}}
ABD = ('r_index_finger_mcp_abd', 'r_middle_finger_mcp_abd', 'r_ring_finger_mcp_abd', 'r_pinky_mcp_abd')   # radial -> ulnar; + abd moves a tip to the ulnar side


def finger_geoms(m):
    return {f: [g for g in range(m.ngeom) if (m.geom(g).name or '').startswith(f'collision_hand_right_{f}_')] for f in FINGERS}


def fix_table(m, d, Q, clear, rep):
    """(11-14) the retargeting has no table: fingers that wrap under the lying pipette go up to 2 cm into the table. Per frame and finger, the
    largest fraction alpha of its flexion (from the open start posture to the demo's) that keeps it `clear` above the table; alpha is
    min-filtered (0.3 s) and smoothed in time, abduction untouched"""
    G = finger_geoms(m); tb = [m.geom('furn_table_0').id]; jq = {f: [int(m.jnt_qposadr[m.joint(n).id]) for n in FLEX[f]] for f in FINGERS}
    nf = len(Q); al = np.ones((nf, len(FINGERS))); q_open = Q[0].copy(); worst0 = 0.
    for k in range(nf):
        d.qpos[:] = Q[k]; mujoco.mj_kinematics(m, d)
        for i, f in enumerate(FINGERS):
            dist = min_dist(m, d, G[f], tb); worst0 = min(worst0, dist)
            if dist >= clear: continue
            lo_, hi_ = 0., 1.; qd = Q[k, jq[f]].copy(); qo = q_open[jq[f]]
            for _ in range(10):
                mid = (lo_+hi_)/2; d.qpos[jq[f]] = qo+mid*(qd-qo); mujoco.mj_kinematics(m, d)
                if min_dist(m, d, G[f], tb) >= clear: lo_ = mid
                else: hi_ = mid
            al[k, i] = lo_; d.qpos[jq[f]] = qd; mujoco.mj_kinematics(m, d)
    from scipy.ndimage import minimum_filter1d
    als = np.clip(gaussian_filter1d(minimum_filter1d(al, 31, axis=0, mode='nearest'), 6, axis=0, mode='nearest'), 0, 1)
    for i, f in enumerate(FINGERS): Q[:, jq[f]] = q_open[jq[f]]+als[:, i:i+1]*(Q[:, jq[f]]-q_open[jq[f]])
    after = 0.
    for k in range(nf):
        d.qpos[:] = Q[k]; mujoco.mj_kinematics(m, d); after = min(after, min(min_dist(m, d, G[f], tb) for f in FINGERS))
    rep['fix_table'] = {'clear_mm': clear*1e3, 'worst_before_mm': round(worst0*1e3, 1), 'worst_after_mm': round(after*1e3, 1),
                        'alpha_min_per_finger': dict(zip(FINGERS, als.min(0).round(2).tolist())), 'frames_changed': int((als < .999).any(1).sum())}


def fix_abduction(m, d, Q, clear, rep, step=.01, iters=80):
    """(11-14) the retargeted grip crosses the middle finger into the ring finger (15 mm, the final grip): per frame, the abduction joints of
    the four fingers are pushed apart pairwise (radial finger - step, ulnar finger + step) until every finger pair is `clear`; the change is
    smoothed in time and the pass repeated once on what the smoothing left"""
    G = finger_geoms(m); ja = [int(m.jnt_qposadr[m.joint(n).id]) for n in ABD]; lo = np.array([m.jnt_range[m.joint(n).id][0] for n in ABD])
    hi = np.array([m.jnt_range[m.joint(n).id][1] for n in ABD]); fs = FINGERS[1:]; nf = len(Q); out = {}
    pp_ = {int(m.pair_geom1[i]) for i in range(m.npair)} | {int(m.pair_geom2[i]) for i in range(m.npair)}
    pg = [g for g in range(m.ngeom) if m.body(int(m.geom_bodyid[g])).name in ('right_object', 'pipette_plunger') and g in pp_]
    def obj_pen(i): return min_dist(m, d, G[fs[i]], pg, .01)
    def worst_pair():
        best = (clear, None)
        for i in range(4):
            for j in range(i+1, 4):
                dd = min_dist(m, d, G[fs[i]], G[fs[j]], .02)
                if dd < best[0]: best = (dd, (i, j))
        return best
    for rnd in range(2):
        dQ = np.zeros((nf, 4)); cache = {}; w0 = 0.
        for k in range(nf):
            key = Q[k].tobytes()
            if key in cache: dQ[k] = cache[key]; continue
            d.qpos[:] = Q[k]; mujoco.mj_kinematics(m, d); q = Q[k, ja].copy(); dist, pr = worst_pair(); w0 = min(w0, dist)
            for _ in range(iters):
                if pr is None: break
                i, j = pr; moved = False
                for jj, sg in ((i, -1.), (j, 1.)):          # each finger of the pair separately; keep a move only if it does not dig into the pipette
                    p0 = obj_pen(jj); qo = q[jj]; q[jj] = np.clip(q[jj]+sg*step, lo[jj], hi[jj]); d.qpos[ja] = q; mujoco.mj_kinematics(m, d)
                    if obj_pen(jj) < min(-.002, p0)-1e-4: q[jj] = qo; d.qpos[ja] = q; mujoco.mj_kinematics(m, d)
                    else: moved = moved or q[jj] != qo
                if not moved: break
                dist, pr = worst_pair()
            dQ[k] = q-Q[k, ja]; cache[key] = dQ[k]
        if not np.abs(dQ).any(): break
        dQs = gaussian_filter1d(dQ, 4, axis=0, mode='nearest'); dQs = np.where(np.abs(dQs) < np.abs(dQ), dQ, dQs)   # never less than the per-frame fix
        Q[:, ja] = np.clip(Q[:, ja]+dQs, lo, hi); out[f'round{rnd}'] = {'worst_before_mm': round(w0*1e3, 1), 'max_change_deg': np.degrees(np.abs(dQs).max(0)).round(1).tolist(),
                                                                      'frames_changed': int((np.abs(dQs) > 1e-4).any(1).sum())}
    after = 0.
    for k in range(0, nf, 3):
        d.qpos[:] = Q[k]; mujoco.mj_kinematics(m, d); after = min(after, worst_pair()[0])
    out['worst_after_mm'] = round(after*1e3, 1); out['clear_mm'] = clear*1e3; rep['fix_abduction'] = out


def project_fingers(m, Q, rep, k_end=None, blend_s=.3, sub=4, smooth=2.):
    """(11-14) physics projection of the right fingers: the reference with everything but the right-hand fingers kinematic (arms, waist,
    pipette + carrier set to the reference every physics step, velocities 0) and the fingers driven by their own servos towards the demo's
    joint angles. The table, the pipette and the other fingers stop each finger where it really stops (the retargeting had no table: its
    fingers wrap under the lying pipette 2 cm into the table). Returns the projected finger angles (smoothed, `smooth` frames)."""
    d = mujoco.MjData(m); fa = [i for i in range(m.nu) if m.actuator(i).name.startswith('r_')]
    fq = m.jnt_qposadr[m.actuator_trnid[fa, 0]]; fv = m.jnt_dofadr[m.actuator_trnid[fa, 0]]
    kq = np.ones(m.nq, bool); kq[fq] = False; kv = np.ones(m.nv, bool); kv[fv] = False
    a_ = int(m.jnt_qposadr[m.joint('right_object_joint').id]); act_q = m.jnt_qposadr[m.actuator_trnid[:, 0]]
    d.qpos[:] = Q[0]; mujoco.mj_forward(m, d); out = Q[:, fq].copy(); dev = np.zeros(len(Q)); nb = int(blend_s*FPS)
    k_end = len(Q)-1 if k_end is None else min(len(Q)-1, k_end); kl = min(len(Q), k_end+nb+1)
    for k in range(kl):
        k1 = min(k+1, len(Q)-1); d.ctrl[:] = Q[k, act_q]
        for s in range(sub):
            tgt = Q[k]+(s/sub)*(Q[k1]-Q[k]); d.qpos[kq] = tgt[kq]; q4 = d.qpos[a_+3:a_+7]; d.qpos[a_+3:a_+7] = q4/np.linalg.norm(q4); d.qvel[kv] = 0
            mujoco.mj_step(m, d)
        out[k] = d.qpos[fq]; dev[k] = np.abs(out[k]-Q[k, fq]).max()
    out = gaussian_filter1d(out, smooth, axis=0, mode='nearest') if smooth else out
    w = np.clip(1-(np.arange(len(Q))-k_end)/max(nb, 1), 0, 1); w = minjerk(w)[:, None]; out = w*out+(1-w)*Q[:, fq]
    rep['project_fingers'] = {'window_frames': [0, int(k_end)], 'blend_s': blend_s, 'max_change_deg': round(float(np.degrees(dev.max())), 1), 'at_frame': int(np.argmax(dev)),
                              'p90_change_deg': round(float(np.degrees(np.percentile(dev, 90))), 1)}
    return fq, out


def clamp_object_above_table(m, d, P, k_from, rep, clear=.0):
    """the reference pipette never inside the table: per frame (from the first hand-driven frame) its smallest distance to the table top;
    a negative one is lifted out (max-filtered, smoothed)"""
    a = int(m.jnt_qposadr[m.joint('right_object_joint').id]); tb = [m.geom('furn_table_0').id]
    pg = [g for g in range(m.ngeom) if m.body(int(m.geom_bodyid[g])).name == 'right_object' and (m.geom_contype[g] & m.geom_conaffinity[tb[0]] or m.geom_conaffinity[g] & m.geom_contype[tb[0]])]
    need = np.zeros(len(P))
    for k in range(k_from, len(P)):
        d.qpos[a:a+3] = P[k, :3, 3]; d.qpos[a+3:a+7] = Rot.from_matrix(P[k, :3, :3]).as_quat(scalar_first=True); mujoco.mj_kinematics(m, d)
        dd = min_dist(m, d, pg, tb, .02); need[k] = max(0., clear-dd)
    from scipy.ndimage import maximum_filter1d
    lift = gaussian_filter1d(maximum_filter1d(need, 9), 3); P = P.copy(); P[:, 2, 3] += lift
    rep['pipette_table_clamp'] = {'max_lift_mm': round(float(lift.max())*1e3, 2), 'frames': int((need > 0).sum())}
    return P


def interp_T(td, Td, ts):
    """poses Td (on the uniform grid td) at times ts: position linear, rotation slerp"""
    return B.rs_T(np.asarray(ts, float), td, Td)


def load_demo(ep, variant, TF):
    T_tc = T_(TF['R_tc'], -TF['R_tc']@TF['foot']); z = np.load(ep/f'retargeting/right_pipette/{variant}/trajectory.npz')
    v = z['valid'].astype(bool); Tcw = np.linalg.inv(z['T_world_camera']); S = T_(rotz(-math.pi/2))
    W = T_tc@Tcw@np.where(v[:, None, None], z['wrist_pose'], np.eye(4)); O = T_tc@Tcw@z['object_pose']@S
    return dict(t=z['timestamps'].astype(float), v=v, W=W, O=O, q=z['q'].astype(float), names=[str(x) for x in z['joint_names']])


def place_T(rest_xy, x, y, yaw):
    """table frame -> world: the pipette's rest centre (table xy) to world (x, y), table x -> world -x rotated by yaw"""
    return T_(rotz(math.pi+yaw), [x, y, 0.])@T_(p=[-rest_xy[0], -rest_xy[1], 0.])


def search_placement(arms, W_tab, rest_xy, z_table, rep):
    """per (x, y, yaw) the max over the path of the continuous-IK cost (mm + deg) from the best of 3 seeds (template posture, two random)"""
    S = SEARCH; cand = [(x, y, math.radians(yw)) for x in S['x'] for y in S['y'] for yw in S['yaw_deg']]
    Ts = np.array([np.einsum('ij,njk->nik', T_(p=[0, 0, z_table])@place_T(rest_xy, *c), W_tab[::S['every']]) for c in cand])
    ik = arms.ik; dev = arms.dev; C = len(cand); g = torch.Generator(device=dev).manual_seed(3)
    lo, hi = ik.lo['R'], ik.hi['R']; seeds = torch.stack([arms.q_nom['R'], lo+(hi-lo)*torch.rand(7, device=dev, generator=g), lo+(hi-lo)*torch.rand(7, device=dev, generator=g)])
    T0 = torch.as_tensor(Ts[:, 0], dtype=torch.float32, device=dev).repeat_interleave(3, 0); q0 = seeds.repeat(C, 1)
    q0, _, _ = ik.solve('R', T0, q0, q0, iters=200, lam=.03, k_null=0.)
    _, cst = arms.seq('R', np.repeat(Ts, 3, 0), q0, every=1, iters=10, step_max=.08*S['every'])
    mx = cst.max(1).values.view(C, 3).cpu().numpy(); best = mx.min(1)
    ok = best <= S['feasible']; ref = np.array([.285, .178])     # the stand's place in the d02 tasks
    score = np.where(ok, 0., 1000.+best)+np.degrees(np.abs([c[2] for c in cand]))/20.+np.array([np.linalg.norm(np.r_[c[0], c[1]]-ref) for c in cand])*20.
    i = int(np.argmin(score)); x, y, yw = cand[i]
    rep['placement_search'] = {'method': 'continuous-path IK of the right wrist path (every %d frames), max mm + deg over the path, best of 3 seeds' % S['every'],
                               'grid': {k: list(v) for k, v in S.items() if k in ('x', 'y', 'yaw_deg')}, 'feasible_le': S['feasible'],
                               'n_feasible': int(ok.sum()), 'n': C, 'chosen': {'x': x, 'y': y, 'yaw_deg': round(math.degrees(yw)), 'path_cost_max': round(float(best[i]), 2)},
                               'feasible_list': [[c[0], c[1], round(math.degrees(c[2])), round(float(b), 1)] for c, b, o in zip(cand, best, ok) if o][:80]}
    if not ok.any(): raise SystemExit(f'no reachable placement in the grid (best path cost {best.min():.1f}); widen SEARCH')
    return x, y, yw


def settle_pipette(m, T_init, Qstart, secs=1.):
    """the pipette dropped from 3 mm above T_init onto the table with the robot held still at Qstart (actuators at their start pose)"""
    d = mujoco.MjData(m); d.qpos[:] = Qstart; a = int(m.jnt_qposadr[m.joint('right_object_joint').id])
    d.qpos[a:a+3] = T_init[:3, 3]+[0, 0, .003]; d.qpos[a+3:a+7] = Rot.from_matrix(T_init[:3, :3]).as_quat(scalar_first=True)
    jq = lambda n: int(m.jnt_qposadr[m.joint(n).id]); eul = Rot.from_matrix(T_init[:3, :3]).as_euler('XYZ')
    for i, n in enumerate(('pc_x', 'pc_y', 'pc_z')): d.qpos[jq(n)] = d.qpos[a+i]
    for i, n in enumerate(('pc_rx', 'pc_ry', 'pc_rz')): d.qpos[jq(n)] = eul[i]
    d.ctrl[:] = d.qpos[m.jnt_qposadr[m.actuator_trnid[:, 0]]]; mujoco.mj_forward(m, d)
    for _ in range(int(secs/m.opt.timestep)): mujoco.mj_step(m, d)
    T = T_(d.xmat[m.body('right_object').id].reshape(3, 3), d.xpos[m.body('right_object').id])
    return T, float(np.linalg.norm(d.qvel[m.jnt_dofadr[m.joint('right_object_joint').id]:][:6]))


def min_dist(m, d, g1s, g2s, cutoff=.05):
    best = cutoff
    for g1 in g1s:
        for g2 in g2s: best = min(best, mujoco.mj_geomDistance(m, d, g1, g2, cutoff, None))
    return best


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('episode', type=Path); ap.add_argument('out', type=Path)
    ap.add_argument('--variant', default='contact_w10_fbp', help='retargeting/right_pipette/<variant>')
    ap.add_argument('--t-cut', type=float, default=4.8, help='demo time of the final grip (the demo puts the pipette back down after ~5 s)')
    ap.add_argument('--pre-s', type=float, default=.5); ap.add_argument('--ease-s', type=float, default=.6); ap.add_argument('--hold-s', type=float, default=2.)
    ap.add_argument('--smooth-s', type=float, default=.05)
    ap.add_argument('--slow', type=float, default=1.5, help='the demo runs this many times slower (its arm joints reach 2.2 rad/s at 1)')
    ap.add_argument('--near-dx', type=float, default=.133, help='table near edge moved towards the robot (m; 0.133 = the real desk, as tracker/move_table.py)')
    ap.add_argument('--place', type=float, nargs=3, metavar=('X', 'Y', 'YAW_DEG'), help='fixed placement (default: searched)')
    ap.add_argument('--stand-xy', type=float, nargs=2, default=[-.25, .55], help='where the (unused) stand goes, world xy')
    ap.add_argument('--base-x', type=float, default=.890829257623); ap.add_argument('--base-z', type=float, default=0.)
    ap.add_argument('--abd-fix', type=int, default=0, help='1: separate crossed fingers by their abduction joints before the projection')
    ap.add_argument('--table-fix', choices=['none', 'flex', 'physics', 'raise'], default='raise')
    ap.add_argument('--table-clear', type=float, default=.002); ap.add_argument('--raise-blend-s', type=float, default=.6)
    ap.add_argument('--force', action='store_true'); a = ap.parse_args()
    if a.out.exists() and not a.force: raise SystemExit(f'{a.out} exists')
    a.out.mkdir(parents=True, exist_ok=True); rep = {'episode': str(a.episode), 'args': {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()}}
    # 1 frames, demo
    TF = B.table_frame(a.episode); D = load_demo(a.episode, a.variant, TF); tpl = B.load_template(); t30 = D['t']; v = D['v']
    rep['table'] = {k: TF[k] for k in ('cam_height', 'edge_yaw_deg', 'edge_inliers', 'edge_dist_m')}
    kv = np.flatnonzero(v); a.t_v0 = float(t30[kv[0]]); rep['demo'] = {'frames': len(t30), 'tracked_s': [a.t_v0, float(t30[kv[-1]])], 'cut_s': a.t_cut}
    if a.t_cut > t30[kv[-1]]: raise SystemExit('--t-cut after the last tracked hand frame')
    k_rest = np.arange(0, max(10, kv[0]+10)); O_rest_t = B.mean_T(D['O'][k_rest])                       # the pipette lying still (hand far)
    rest_xy = O_rest_t[:2, 3]; rep['demo']['pipette_rest_table'] = {'xy_mm': (rest_xy*1e3).round(1).tolist(), 'z_mm': round(float(O_rest_t[2, 3])*1e3, 1),
                                                                   'axis': O_rest_t[:3, 2].round(3).tolist(), 'jitter_mm': round(float(np.linalg.norm(D['O'][k_rest, :3, 3]-O_rest_t[:3, 3], axis=1).max())*1e3, 1)}
    # demo time grid (100 Hz) with smoothing; the hand only where tracked
    td = np.round(np.arange(t30[kv[0]], t30[kv[-1]]+1e-9, 1/FPS), 6)
    W_d = B.resample_poses(t30, D['W'], v, td, a.smooth_s); O_d = B.resample_poses(t30, D['O'], np.ones_like(v), td, a.smooth_s)
    q_d = gaussian_filter1d(np.stack([np.interp(td, t30[v], D['q'][v, i]) for i in range(D['q'].shape[1])], 1), a.smooth_s*FPS, axis=0, mode='nearest')
    # 2 clock
    tg, tau = ease_clock(a); nf = len(tg); rep['clock'] = {'frames': nf, 'duration_s': round(float(tg[-1]), 2), 'pre_s': a.pre_s, 'ease_s': a.ease_s, 'hold_s': a.hold_s,
                                                           'demo_span_s': [round(a.t_v0, 3), a.t_cut]}
    W_tab = interp_T(td, W_d, tau)                                                                       # wrist in the table frame at the reference frames
    # 3 placement (on the uncorrected demo; the rest correction is mm-level)
    m0 = mujoco.MjModel.from_xml_path(str(B.TEMPLATE/'scene.xml')); d0 = mujoco.MjData(m0)
    dev = 'cuda:0' if torch.cuda.is_available() else 'cpu'; arms = B.Arms(m0, d0, tpl.r, dev)
    if a.place is None: px, py, pyaw = search_placement(arms, W_tab, rest_xy, tpl.z_table, rep)
    else: px, py, pyaw = a.place[0], a.place[1], math.radians(a.place[2]); rep['placement_search'] = {'chosen': 'fixed', 'args': a.place}
    T_wt = T_(p=[0, 0, tpl.z_table])@place_T(rest_xy, px, py, pyaw); Wo = lambda X_: np.einsum('ij,njk->nik', T_wt, X_)
    # 4 scene: stand out of reach, pipette at its (demo) rest pose for now
    st_c = np.mean([tpl.d.geom_xpos[g][:2] for g in B.holder_geoms(tpl.m, 'stand')], 0); S_stand = T_(p=[a.stand_xy[0]-st_c[0], a.stand_xy[1]-st_c[1], 0.])
    P_rest_demo = T_wt@O_rest_t; base_xy = (a.base_x, 0.)
    cnt = B.write_scene(B.TEMPLATE/'scene.xml', a.out/'scene.xml', base_xy, math.pi, {'stand': S_stand}, {'right_object': P_rest_demo}, base_z=a.base_z)
    edge = desk_edge(a.out/'scene.xml', a.near_dx) if a.near_dx else None
    m = mujoco.MjModel.from_xml_path(str(a.out/'scene.xml')); d = mujoco.MjData(m); rep['scene'] = {'moved_geoms': cnt, 'nq': m.nq, 'nu': m.nu, 'stand_xy': a.stand_xy, 'table_near_edge_x': edge}
    jq = lambda n: int(m.jnt_qposadr[m.joint(n).id]); arms = B.Arms(m, d, tpl.r, dev)
    # start posture: template frame 0 (left arm, waist, left hand), right arm by IK at the first wrist pose, right fingers at the demo's first
    Q0 = m.qpos0.copy(); Q0[:] = tpl.r['qpos_ref'][0] if len(tpl.r['qpos_ref'][0]) == m.nq else m.qpos0
    W_w = Wo(W_tab); qs = arms.starts('R', W_w[0]); Q0[arms.ik.qadr['R']] = qs[0].cpu().numpy()
    q_tau = np.stack([np.interp(tau, td, q_d[:, i]) for i in range(q_d.shape[1])], 1)
    for i, n in enumerate(D['names']): Q0[jq(n)] = np.clip(q_tau[0, i], *m.jnt_range[m.joint(n).id])
    # 5 rest: settle the pipette, then move the whole demo by settled . demo_rest^-1
    P_set, vres = settle_pipette(m, P_rest_demo, Q0); Cw = P_set@inv(P_rest_demo)
    rep['rest'] = {'settle_shift_mm': ((P_set[:3, 3]-P_rest_demo[:3, 3])*1e3).round(2).tolist(), 'settle_rot_deg': round(float(np.degrees(Rot.from_matrix(Cw[:3, :3]).magnitude())), 2),
                   'pipette_z_above_table_mm': round(float(P_set[2, 3]-tpl.z_table)*1e3, 1), 'residual_speed': round(vres, 4)}
    T_wt = Cw@T_wt; Wo = lambda X_: np.einsum('ij,njk->nik', T_wt, X_)
    W_w = Wo(W_tab); O_w = Wo(interp_T(td, O_d, tau))
    # 6 the pipette exactly at rest until the hand moves it
    Pr = P_set; dpos = np.linalg.norm(O_w[:, :3, 3]-Pr[:3, 3], axis=1); dang = np.degrees((Rot.from_matrix(O_w[:, :3, :3])*Rot.from_matrix(Pr[:3, :3]).inv()).magnitude())
    mv = np.flatnonzero((dpos > REST_MOVE['mm']*1e-3) | (dang > REST_MOVE['deg'])); k_mv = int(mv[0]) if len(mv) else nf-1
    bl = REST_MOVE['blend_s']*FPS; Pref = O_w.copy()
    for k in range(nf):
        w = minjerk((k-(k_mv-bl))/bl); Pref[k] = B.blend_T(Pr, O_w[k], w)
    rep['pipette_moves_s'] = round(float(tg[k_mv]), 2); rep['pipette_moves_demo_s'] = round(float(tau[k_mv]), 2)
    Pref = clamp_object_above_table(m, d, Pref, k_mv, rep)
    z_rel = Pref[:, 2, 3]-Pr[2, 3]; k_lift = int(np.argmax(z_rel > .01)); rep['lift_s'] = round(float(tg[k_lift]), 2)
    # 7 arms (+ the hand lifted off the table: the retargeting had no table, its fingers reach ~2 cm into it while the pipette lies there)
    def solve_arm(Wp):
        seeds = arms.starts('R', Wp[0]); best = None
        for i in range(len(seeds)):
            q, c = arms.seq('R', Wp[None], seeds[i:i+1], every=1, iters=12); cm = float(c.max())
            if best is None or cm < best[0]: best = (cm, q[0].cpu().numpy(), i)
        Qr = best[1]; Tf = arms.ik.fk('R', torch.as_tensor(Qr, dtype=torch.float32, device=dev)).cpu().numpy()
        rp = np.linalg.norm(Wp[:, :3, 3]-Tf[:, :3, 3], axis=1); rr = (Rot.from_matrix(Wp[:, :3, :3])*Rot.from_matrix(Tf[:, :3, :3]).inv()).magnitude()
        qd = np.abs(np.gradient(gaussian_filter1d(Qr, 2, axis=0), 1/FPS, axis=0)); lo, hi = arms.ik.lo['R'].cpu().numpy(), arms.ik.hi['R'].cpu().numpy()
        return Qr, {'seed': best[2], 'pos_mm_p50_max': [round(float(np.median(rp))*1e3, 2), round(float(rp.max())*1e3, 2)], 'rot_deg_max': round(float(rr.max())*57.3, 2),
                    'frames_over_2mm_or_2deg': int(((rp > .002) | (rr > .035)).sum()), 'max_joint_speed_rad_s': round(float(qd.max()), 2),
                    'margin_to_limit_deg_min': round(float(np.degrees(np.minimum(Qr-lo, hi-Qr).min())), 1)}
    Qr, ik0 = solve_arm(W_w); rep['ik'] = {'right': ik0}
    if a.table_fix == 'raise':
        hg_all = [g for g in range(m.ngeom) if (m.geom(g).name or '').startswith('collision_hand_right_')]; tb_ = [m.geom('furn_table_0').id]
        dt0 = np.zeros(nf); Qt = np.tile(Q0, (nf, 1)); Qt[:, arms.ik.qadr['R']] = Qr
        for i, n in enumerate(D['names']): Qt[:, jq(n)] = np.clip(q_tau[:, i], *m.jnt_range[m.joint(n).id])
        for k in range(nf):
            d.qpos[:] = Qt[k]; mujoco.mj_kinematics(m, d); dt0[k] = min_dist(m, d, hg_all, tb_, .06)
        need = np.clip(a.table_clear-dt0, 0, None)
        from scipy.ndimage import maximum_filter1d
        k_air = int(np.argmax(Pref[:, 2, 3]-Pr[2, 3] > .02)); nb = int(a.raise_blend_s*FPS)
        need[k_air:] = 0.; dz = maximum_filter1d(need, int(.3*FPS)+1); hold = dz[:k_air].max() if k_air else 0.
        kpk = int(np.argmax(need)) if need.any() else k_air; dz[kpk:k_air] = hold                 # keep the full raise from its peak until the pipette is 2 cm up
        dz[k_air:] = hold*(1-minjerk(np.arange(nf-k_air)/max(nb, 1)))                             # then blend it out (the pipette settles 2 cm deeper into the hand)
        dz = gaussian_filter1d(dz, 8, mode='nearest'); W_w = W_w.copy(); W_w[:, 2, 3] += dz
        Qr, ik1 = solve_arm(W_w); rep['ik'] = {'right': ik1, 'right_before_raise': ik0}
        rep['table_raise'] = {'clear_mm': a.table_clear*1e3, 'hand_table_before_mm': round(float(dt0.min())*1e3, 1), 'raise_max_mm': round(float(dz.max())*1e3, 1),
                              'raise_from_to_s': [round(float(tg[int(np.argmax(dz > 1e-4))]), 2), round(float(tg[min(nf-1, k_air+nb)]), 2)], 'air_s': round(float(tg[k_air]), 2)}
    # 8 qpos
    Q = np.tile(Q0, (nf, 1)); Q[:, arms.ik.qadr['R']] = Qr
    for i, n in enumerate(D['names']): Q[:, jq(n)] = np.clip(q_tau[:, i], *m.jnt_range[m.joint(n).id])
    a_ = jq('right_object_joint'); Q[:, a_:a_+3] = Pref[:, :3, 3]; qq = Rot.from_matrix(Pref[:, :3, :3]).as_quat(scalar_first=True)
    for i in range(1, nf):
        if qq[i]@qq[i-1] < 0: qq[i] = -qq[i]
    Q[:, a_+3:a_+7] = qq
    eul = np.unwrap(Rot.from_matrix(Pref[:, :3, :3]).as_euler('XYZ'), axis=0)
    for i, n in enumerate(('pc_x', 'pc_y', 'pc_z')): Q[:, jq(n)] = Pref[:, i, 3]
    for i, n in enumerate(('pc_rx', 'pc_ry', 'pc_rz')): Q[:, jq(n)] = eul[:, i]
    Q[:, jq('pipette_plunger')] = 0.
    if a.table_fix == 'flex': fix_table(m, d, Q, .0015, rep)
    if a.abd_fix: fix_abduction(m, d, Q, .0008, rep)
    if a.table_fix == 'physics':
        k_air = int(np.argmax(Pref[:, 2, 3]-Pr[2, 3] > .015))+int(.1*FPS)
        fq_, qf_ = project_fingers(m, Q, rep, k_end=k_air); Q_demo_f = Q[:, fq_].copy(); Q[:, fq_] = qf_
    rep['smoothness'] = B.smoothness(tg, {'pipette': Pref, 'wrist_right': W_w}, {'R': Qr})
    # contacts in the reference: first hand-pipette contact, penetrations, hand vs table
    hand = {b for b in range(m.nbody) if m.body(b).name.startswith('right_') and m.body(b).name not in ('right_object',)}
    hg = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in hand and (m.geom_contype[g] or m.geom_conaffinity[g])]
    pipb = {m.body(n).id for n in ('right_object', 'pipette_plunger', 'plunger_carrier')}
    pp_ = {int(m.pair_geom1[i]) for i in range(m.npair)} | {int(m.pair_geom2[i]) for i in range(m.npair)}
    pg = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in pipb and g in pp_]
    tbl = [m.geom(f'furn_table_{i}').id for i in range(1)]
    dmin = np.full(nf, .05); dtab = np.full(nf, .05)
    for k in range(0, nf, 2):
        d.qpos[:] = Q[k]; mujoco.mj_kinematics(m, d); dmin[k] = min_dist(m, d, hg, pg); dtab[k] = min_dist(m, d, hg, tbl)
    dmin[1::2] = dmin[::2][:len(dmin[1::2])]; dtab[1::2] = dtab[::2][:len(dtab[1::2])]
    k_touch = int(np.argmax(dmin < .003)); rep['first_hand_pipette_contact_s'] = round(float(tg[k_touch]), 2)
    rep['hand_table'] = {'min_mm': round(float(dtab.min())*1e3, 1), 'frames_below_-2mm': int((dtab < -.002).sum()), 'at_s': round(float(tg[int(np.argmin(dtab))]), 2)}
    rep['hand_pipette'] = {'min_mm': round(float(dmin.min())*1e3, 1), 'frames_below_-3mm': int((dmin < -.003).sum()), 'at_s': round(float(tg[int(np.argmin(dmin))]), 2)}
    rep['reference_penetrations_gt3mm'] = B.penetrations(m, d, Q, tg)
    # outputs
    import build_kin_task as BK
    acts = [m.actuator(i).name for i in range(m.nu)]; controls = Q[:, m.jnt_qposadr[m.actuator_trnid[:, 0]]].copy()
    ns = 4*(nf-1); ts = tg[0]+np.arange(ns)*SIM_DT; ctrl_sim = np.stack([np.interp(ts, tg, controls[:, i]) for i in range(m.nu)], 1)
    held = tg >= tg[k_touch]-.3; on_table = np.arange(nf) <= k_lift
    phase = np.where(on_table, 0, 1).astype(np.int8); z0 = np.zeros(nf, bool)
    gates = {'gate_pipette_held': held, 'gate_tube_held': z0.copy(), 'gate_pipette_in_stand': on_table, 'gate_tube_in_rack': np.ones(nf, bool), 'gate_press': z0.copy(),
             'gate_tip_align': z0.copy(), 'gate_tip_in_tube': z0.copy(), 'gate_pipette_carried': held & ~on_table}
    for g_ in ('gate_grasp_shift_right', 'gate_grasp_shift_left', 'gate_press_follow_latch', 'gate_regrasp', 'gate_pipette_perturb', 'gate_tube_perturb',
               'gate_grasp_gate_right', 'gate_grasp_gate_left'): gates[g_] = z0.copy()
    latch = np.zeros((nf, m.nu), bool)
    for i, n in enumerate(acts):
        if n.startswith('r_'): latch[:, i] = held
    np.savez_compressed(a.out/'reference.npz', timestamps=tg, controls=controls, plunger=np.zeros(nf, np.float32), qpos_ref=Q.astype(np.float32),
                        qvel_ref=BK.qvel_from_qpos(m, Q, 1/FPS), ctrl_sim=ctrl_sim, ctrl_sim_verbatim=np.array(False), sim_times=ts, sim_dt=np.array(SIM_DT),
                        phase=phase, phase_names=np.array(['on_table', 'lifted', 'press', 'post_press']), actuator_names=np.array(acts),
                        qpos_joint_names=np.array([m.joint(j).name for j in range(m.njnt)]), grasp_latch_mask=latch,
                        tip_in_tube_ref=np.zeros((nf, 3), np.float32), pip_axis_in_tube_ref=np.zeros((nf, 3), np.float32), pip_tip_local=B.PIP_TIP.astype(np.float32),
                        demo_time=tau, pipette_rest=P_set, **gates)
    np.savez_compressed(a.out/'wrist_targets.npz', t=tg, right=W_w, pipette=Pref, demo_time=tau, hand_pipette_dist=dmin, hand_table_dist=dtab)
    rep['placement'] = {'x': px, 'y': py, 'yaw_deg': round(math.degrees(pyaw), 1), 'pipette_rest_world': P_set[:3, 3].round(4).tolist(),
                        'pipette_axis_world': P_set[:3, 2].round(3).tolist()}
    tj = {'mode': 'TRACKER kinematic reference: pick the pipette up from the flat table and hold it (do-as-i-do RGB-D demo, the demo\'s in-hand adjustment kept)',
          'created': time.strftime('%Y-%m-%d %H:%M:%S'), 'command': ' '.join(sys.argv), 'episode': str(a.episode), 'variant': a.variant, 'template': str(B.TEMPLATE),
          'sim_dt': SIM_DT, 'frames_100hz': nf, 'ctrl_rows': ns, 'window_demo_s': [float(tau[0]), float(tau[-1])], 'window_ref_s': [float(tg[0]), float(tg[-1])],
          'phases': {'lift': float(tg[k_lift]), 'press_on': None, 'press_off': None}, 'pickup': {'touch_s': float(tg[k_touch]), 'lift_s': float(tg[k_lift]),
          'hold_from_s': float(tg[-1]-a.hold_s), 'pipette_rest': P_set.tolist()}, 'ref_holes': ['r0c3', 'r0c3'], 'base_kind': 'kinematic', 'prior': 'none',
          'plunger_ref_max_mm': 0., 'robot_base': {'xy': list(base_xy), 'z': a.base_z, 'yaw_deg': 180.}, 'build': rep}
    (a.out/'task.json').write_text(json.dumps(tj, indent=1, default=float)+'\n'); (a.out/'build_report.json').write_text(json.dumps(rep, indent=1, default=float)+'\n')
    print(json.dumps({k: rep[k] for k in ('placement', 'rest', 'clock', 'table_raise', 'project_fingers', 'fix_table', 'fix_abduction', 'pipette_table_clamp', 'ik', 'smoothness', 'first_hand_pipette_contact_s', 'lift_s', 'hand_table', 'hand_pipette',
                                          'reference_penetrations_gt3mm') if k in rep}, default=float)[:5000])


if __name__ == '__main__':
    main()
