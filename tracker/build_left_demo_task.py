"""(11-26, user: "pick one of the hand trajectory in one of 10 round of pickup hand trajectory as the reference ... these 10 rounds of pickup
hand trajectory should already be enough as the reference to the final hand pose"; "fix right hand and have all the reward related to right
hand moved to left hand") p01-style kinematic reference task from ONE left-hand pickup take of the 1-10 bundles (layer: TASK EXPORT):
  hand     ~/Downloads/pickup_robot_trajectories_1-10_curl_1p3_thumb_1p5_data/left_pipette_pickup_N/left_trajectory.npz: the ROBOT wrist pose
           (T_world_robot_wrist = the Wuji left_wrist body frame; its palm landmarks match the model's to 0.1 mm) and the 20 robot finger
           targets (curl x1.3, thumb MCP/IP x1.5), taken as ground truth (no retarget, no smoothing; cubic through the 30 fps samples)
  pipette  ~/Downloads/pickup_1-10_pipette_pose_v7dp/left_pipette_pickup_N/object_pose_pipette_v7dp.npz (RGB-D fit, same frames), mesh frame
           -> sim body frame by T_SIM_PLY (ICP of pipette.ply onto the sim pipette, 2-3 mm mean; hook side checked by height profiles), then
           OPTIMIZED to the hand as build_glove_task.py --hand-gt does (rest pose moved in the table plane, carried poses against hand
           penetration / table / kept contacts / palm bound after lift-off, near the video pose)
  frames   the bundle's recording world is gravity / table aligned (z up; the resting pipette's lowest point at z = table, the bundle's
           lowest_height_above_table_mm = 0): table normal (0, 0, 1), height from the rest frames
  offset   the pipette bundle's README warns the glove skeleton sits ~5 cm behind the depth along the view ray; for these ROBOT wrist paths
           no offset fits best (11-26, take 4: hand-pipette 1-5 mm at the grasp 2.8-3.4 s with 0; 18-46 mm with 5 cm toward the camera) ->
           --ray-offset-m default 0
  template tasks/task_kin_noprior_press_lr (tracker/make_lr_template.py): LEFT/RIGHT labels swapped, so the builder's "right" arm / hand /
           wrist are the PHYSICAL LEFT ones and the unchanged builder, rewards, AMP and eval act on the physical left hand; the physical right
           arm stays at its template posture. Deploy by swapping the action names back.
  builder  tracker/build_pickup_task.py with its demo loader replaced (as build_glove_task.py --hand-gt: no table raise / abduction fix /
           settle move of the hand), then (--drop-ejector) tracker/pipette_edit.py's ejector removal + radial table.
   build_left_demo_task.py HAND_TAKE_DIR PIPETTE_TAKE_DIR tasks/task_<name> --t-cut S [-- build_pickup_task args, e.g. --slow 1.0 --stand-xy -0.25 -0.55]
DST/left_demo.json: inputs, object optimization, penetrations."""
import argparse, json, subprocess, sys, shutil
from pathlib import Path
import numpy as np, mujoco, trimesh
from scipy.optimize import least_squares
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation as Rot, RotationSpline

HERE = Path(__file__).resolve().parent; V = HERE.parent; sys.path.insert(0, str(V/'rl')); sys.path.insert(0, str(V/'common')); sys.path.insert(0, str(HERE))
argv = sys.argv[1:]; extra = argv[argv.index('--')+1:] if '--' in argv else []; argv = argv[:argv.index('--')] if '--' in argv else argv
p = argparse.ArgumentParser(); p.add_argument('hand', type=Path); p.add_argument('pipette', type=Path); p.add_argument('out', type=Path)
p.add_argument('--t0', type=float, default=0., help='take time (s) where the reference starts (the pipette must be at rest there)')
p.add_argument('--t-cut', type=float, required=True, help='take time (s) of the final grip; the builder eases out there and holds')
p.add_argument('--template', type=Path, default=V/'tasks/task_kin_noprior_press_lr')
p.add_argument('--ray-offset-m', type=float, default=0., help='hand moved this far TOWARD the camera along the view ray (README: ~5 cm; 0 fits the robot wrists)')
p.add_argument('--clear-mm', type=float, default=.5); p.add_argument('--pen-mm', type=float, default=1.); p.add_argument('--drop-ejector', type=int, default=1)
p.add_argument('--obj-sig-mm', type=float, default=10.); p.add_argument('--obj-sig-deg', type=float, default=10.)
p.add_argument('--obj-temp-mm', type=float, default=2.); p.add_argument('--obj-temp-deg', type=float, default=2.)
p.add_argument('--obj-contact-mm', type=float, default=3.); p.add_argument('--obj-w-contact', type=float, default=.5)
p.add_argument('--obj-smooth-s', type=float, default=0.)
p.add_argument('--palm-max-mm', type=float, default=5.); p.add_argument('--palm-ramp-s', type=float, default=.2); p.add_argument('--lift-mm', type=float, default=3.)
p.add_argument('--obj-w-pen', type=float, default=.5); p.add_argument('--obj-pen-tol-mm', type=float, default=1.); p.add_argument('--obj-w-palm', type=float, default=3.)
p.add_argument('--obj-pen-max-mm', type=float, default=5.)
p.add_argument('--object-as-track', action='store_true', help='(11-26) the recorded pipette path IS the reference (no optimization against the hand); '
               'hand-pipette penetrations are only reported')
p.add_argument('--pipette-fix-before', type=float, help='(11-26, take 9: its REST pose 2.9-5.1 s is wrong, roll flipped + 14 mm high, README / doubtful_intervals) '
               'pipette poses before this take time are replaced by the mean pose over [S, S + --pipette-fix-span] (the pipette still lies there)')
p.add_argument('--pipette-fix-span', type=float, default=.4)
p.add_argument('--obj-sig-axis-deg', type=float, help='(11-26) video prior split: the pipette AXIS direction (depth-constrained, reliable) vs the video at this '
               'sigma, and the ROLL about the axis (the hook is hidden in most held frames: unreliable) at --obj-sig-roll-deg, instead of --obj-sig-deg on the whole rotation')
p.add_argument('--obj-sig-roll-deg', type=float, default=30.)
A = p.parse_args(argv)

import build_demo_task as B
B.TEMPLATE = A.template.resolve()
import build_pickup_task as BP
import inspect
# placement search mirrored to the physical left arm's side (y < 0; the builder's grid and preferred spot are for the right arm, y > 0:
# 11-26 a first build with them put the pipette at y = +0.14, the left arm reaching 14 cm across the midline)
BP.SEARCH = dict(BP.SEARCH, y=tuple(-y for y in BP.SEARCH['y']))
_src = inspect.getsource(BP.search_placement); assert 'np.array([.285, .178])' in _src
exec(_src.replace('np.array([.285, .178])', 'np.array([.285, -.178])'), BP.__dict__)
# sim pipette body frame expressed from the bundle's pipette.ply frame (x_sim = R x_ply + t): ply x -> sim +y, ply y (hook side) -> sim -x
T_SIM_PLY = np.array([[0., -1, 0, 0], [1, 0, 0, 0], [0, 0, 1, .0055], [0, 0, 0, 1]])

# ---- inputs
h = np.load(A.hand/'left_trajectory.npz'); pz = np.load(A.pipette/'object_pose_pipette_v7dp.npz')
assert np.array_equal(h['frame'], pz['frame']), 'hand and pipette files are not the same frames'
assert bool(h['valid'].all()), 'invalid hand frames in the take'
t_all = pz['elapsed_s']; idx = np.flatnonzero((t_all >= A.t0-1e-6) & (t_all <= A.t_cut+.2+1e-6)); nfr = len(idx); td = t_all[idx]-t_all[idx[0]]
t_cut = A.t_cut-t_all[idx[0]]
Wr = h['T_world_robot_wrist'][idx].copy()
if A.ray_offset_m:
    cam = h['T_world_camera'][idx][:, :3, 3]; ray = Wr[:, :3, 3]-cam; Wr[:, :3, 3] -= A.ray_offset_m*ray/np.linalg.norm(ray, axis=1, keepdims=True)
P = pz['T_world_object'][idx]@np.linalg.inv(T_SIM_PLY); phase = pz['phase'][idx].copy()
fix_info = None
if A.pipette_fix_before is not None:
    tk = t_all[idx]; kf = np.flatnonzero((tk >= A.pipette_fix_before) & (tk <= A.pipette_fix_before+A.pipette_fix_span)); assert len(kf)
    U_, _, Vt_ = np.linalg.svd(P[kf, :3, :3].mean(0)); Pm = np.eye(4); Pm[:3, :3] = U_@Vt_; Pm[:3, 3] = P[kf, :3, 3].mean(0)
    kb = np.flatnonzero(tk < A.pipette_fix_before); dfix = [float(np.linalg.norm(P[k, :3, 3]-Pm[:3, 3])*1e3) for k in kb]
    dang = [float(np.degrees(Rot.from_matrix(P[k, :3, :3].T@Pm[:3, :3]).magnitude())) for k in kb]
    P[kb] = Pm; phase[kb] = 0
    fix_info = {'before_take_s': A.pipette_fix_before, 'mean_over_s': [A.pipette_fix_before, A.pipette_fix_before+A.pipette_fix_span], 'frames_replaced': int(len(kb)),
                'replaced_off_mm_max': round(max(dfix), 1), 'replaced_off_deg_max': round(max(dang), 1)}
    print('pipette fix', fix_info, flush=True)
assert phase[0] == 0, 'the reference must start with the pipette at rest'
names = [str(n) for n in h['joint_names']]
Vp = np.asarray(trimesh.load(A.pipette.parent/'pipette.ply').vertices); kr0 = np.flatnonzero(pz['phase'] == 0)
low = np.array([(pz['T_world_object'][k, :3, :3]@Vp.T).T[:, 2].min()+pz['T_world_object'][k, 2, 3] for k in kr0])
th = float(np.median(low-np.nan_to_num(pz['lowest_height_above_table_mm'][kr0])*1e-3)); tn = np.array([0., 0, 1])
rest = P[0].copy()
print(f'take {A.hand.name}: {nfr} frames {td[-1]:.2f} s (t0 {A.t0}, cut {A.t_cut}), table z {th:.4f}, rest frames {int((phase == 0).sum())}', flush=True)

# ---- template model (the builder's), right (= physical left) wrist pose there
tpl = B.load_template(); m = mujoco.MjModel.from_xml_path(str(B.TEMPLATE/'scene.xml')); d = mujoco.MjData(m)
q_base = tpl.r['qpos_ref'][0].copy() if len(tpl.r['qpos_ref'][0]) == m.nq else m.qpos0.copy()
jn = [m.joint(j).name for j in range(m.njnt) if m.joint(j).name.startswith('r_') and 'arm' not in m.joint(j).name]; assert len(jn) == 20, jn
fq = np.array([m.jnt_qposadr[m.joint(j).id] for j in jn]); lo, hi = m.jnt_range[[m.joint(j).id for j in jn]].T
wb = m.body('right_wrist').id
d.qpos[:] = q_base; d.qpos[fq] = 0; mujoco.mj_kinematics(m, d); Ws = B.T_(d.xmat[wb].reshape(3, 3), d.xpos[wb].copy())
src = {n: names.index('l_'+n[2:]) for n in jn}                                  # data l_X -> scene r_X (the relabelled physical left hand)
Qd = np.asarray(h['qpos'], float)[idx][:, [src[n] for n in jn]]; n_lim = int(((Qd < lo-1e-6) | (Qd > hi+1e-6)).sum()); qf = np.clip(Qd, lo, hi)
print(f'fingers: 20 joints from the take, {n_lim} values outside the scene ranges (clipped)', flush=True)

# ---- table frame; the pipette's rest pose made a stable sim rest pose (as build_glove_task.py)
x = np.array([1., 0, 0])-tn[0]*tn; x /= np.linalg.norm(x); R_tw = np.stack([x, np.cross(tn, x), tn])
o_ = rest[:3, 3]-((rest[:3, 3]@tn)-th)*tn; T_tw = B.T_(R_tw, -R_tw@o_)
T_drop = B.T_(p=[0., -.4, tpl.z_table])@T_tw@rest; T_set, _ = BP.settle_pipette(m, T_drop, q_base)
S_body = np.linalg.inv(T_drop)@T_set; P = P@S_body
settle = {'rot_deg': round(float(np.degrees(Rot.from_matrix(S_body[:3, :3]).magnitude())), 2), 'rotvec_body_deg': np.degrees(Rot.from_matrix(S_body[:3, :3]).as_rotvec()).round(2).tolist(),
          'shift_body_mm': (S_body[:3, 3]*1e3).round(2).tolist()}
print('rest settle correction (pipette body frame)', settle, flush=True)

# ---- hand-pipette pairs, scene helpers (the wrist fixed at Ws: a pose here IS a pose relative to the hand)
hand_g = {g for g in range(m.ngeom) if (m.geom(g).name or '').startswith('collision_hand_right')}
pip_b = {m.body(b).id for b in ('right_object', 'plunger_carrier', 'pipette_plunger')}
PAIRS = [(int(m.pair_geom1[j]), int(m.pair_geom2[j])) for j in range(m.npair)
         if (int(m.pair_geom1[j]) in hand_g and m.geom_bodyid[m.pair_geom2[j]] in pip_b) or (int(m.pair_geom2[j]) in hand_g and m.geom_bodyid[m.pair_geom1[j]] in pip_b)]
a_ = m.jnt_qposadr[m.joint('right_object_joint').id]; jq = lambda n: int(m.jnt_qposadr[m.joint(n).id]); _ft = np.zeros(6)
Pk_scene = np.einsum('ij,njk->nik', Ws, np.linalg.inv(Wr)@P)
def place_pip(T):
    d.qpos[a_:a_+3] = T[:3, 3]; d.qpos[a_+3:a_+7] = Rot.from_matrix(T[:3, :3]).as_quat(scalar_first=True); e = Rot.from_matrix(T[:3, :3]).as_euler('XYZ')
    for i, n in enumerate(('pc_x', 'pc_y', 'pc_z')): d.qpos[jq(n)] = T[i, 3]
    for i, n in enumerate(('pc_rx', 'pc_ry', 'pc_rz')): d.qpos[jq(n)] = e[i]
    d.qpos[jq('pipette_plunger')] = 0.
tb = m.geom('furn_table_0').id; tb_sz = float(m.geom_size[tb][2]); HG = sorted(hand_g); m.geom_sameframe[tb] = 0
n_s = np.einsum('ij,njk,k->ni', Ws[:3, :3], np.transpose(Wr[:, :3, :3], (0, 2, 1)), tn)
o_s = np.einsum('ij,njk->nik', Ws, np.linalg.inv(Wr))[:, :3, :]@np.r_[th*tn, 1.]
def place_table(k):
    n_ = n_s[k]; c = Ws[:3, 3]-((Ws[:3, 3]-o_s[k])@n_)*n_; R_ = Rot.align_vectors([n_], [[0, 0, 1.]])[0]
    m.geom_pos[tb] = c-n_*tb_sz; m.geom_quat[tb] = R_.as_quat(scalar_first=True)
def setq(q, k): d.qpos[:] = q_base; place_pip(Pk_scene[k]); place_table(k); d.qpos[fq] = q; mujoco.mj_kinematics(m, d)
def pen(q, k, clear=0.):
    setq(q, k); pp = [max(0., clear-mujoco.mj_geomDistance(m, d, g1, g2, .01, _ft)) for g1, g2 in PAIRS]
    return np.array(pp+[max(0., clear-mujoco.mj_geomDistance(m, d, g, tb, .02, _ft)) for g in HG])
print('%d hand-pipette pairs' % len(PAIRS), flush=True)

# ---- OBJECT: the pipette path adapted to the ground-truth hand (build_glove_task.py --hand-gt, same residuals)
k_mv = int(np.argmax(phase == 1)) if (phase == 1).any() else nfr
pg_tab = [g for g in range(m.ngeom) if m.geom_bodyid[g] == m.body('right_object').id and m.geom_contype[g]]
HP = {}
for i_, (g1, g2) in enumerate(PAIRS): HP.setdefault(g1 if g1 in hand_g else g2, []).append(i_)
HPk = list(HP); palm = m.geom('collision_hand_right_palm_0').id
rig = []; b_ = m.body('right_wrist').id
while not any(m.jnt_bodyid[j] == b_ for j in range(m.njnt)) and b_ > 0:
    b_ = int(m.body_parentid[b_]); rig.append(b_)
FL = [g for g in range(m.ngeom) if m.geom_bodyid[g] in rig and (m.geom_contype[g] or m.geom_conaffinity[g])]
PH = [g for g in range(m.ngeom) if m.geom_bodyid[g] in pip_b and (m.geom_contype[g] or m.geom_conaffinity[g])]
FLP = [(a, b) for a in FL for b in PH]; print('wrist-rigid links checked against the pipette:', sorted({m.body(int(m.geom_bodyid[g])).name for g in FL}), len(FLP), 'pairs', flush=True)
PALM = HP.get(palm) or []; assert PALM, 'no palm-pipette pairs'; PALM_SET = set(PALM)
P_vid = P.copy(); hgt = (P_vid[:, :3, 3]-P_vid[0, :3, 3])@tn
k_lift = next((k for k in range(k_mv, nfr) if hgt[k] > A.lift_mm*1e-3), nfr); d_lift = None
def obj_dists(T, k):
    d.qpos[:] = q_base; place_pip(T); place_table(k); d.qpos[fq] = qf[k]; mujoco.mj_kinematics(m, d)
    dp_ = np.array([mujoco.mj_geomDistance(m, d, g1, g2, .1 if i_ in PALM_SET else .02, _ft) for i_, (g1, g2) in enumerate(PAIRS)]+
                   [mujoco.mj_geomDistance(m, d, g1, g2, .02, _ft) for g1, g2 in FLP]); dt_ = np.array([mujoco.mj_geomDistance(m, d, g, tb, .02, _ft) for g in pg_tab])
    return dp_, dt_
def pose_err(T, T0): return np.r_[(T[:3, 3]-T0[:3, 3])*1e3, np.degrees(Rot.from_matrix(T[:3, :3]@T0[:3, :3].T).as_rotvec())]
def video_rot_res(T, T0):   # (11-26) axis / roll split of the video prior (--obj-sig-axis-deg), else the whole rotation at --obj-sig-deg
    if A.obj_sig_axis_deg is None: return pose_err(T, T0)[3:]/A.obj_sig_deg
    ax = np.degrees(np.arccos(np.clip(T[:3, 2]@T0[:3, 2], -1, 1))); Rr = T0[:3, :3].T@T[:3, :3]
    roll = np.degrees(np.arctan2(Rr[1, 0]-Rr[0, 1], Rr[0, 0]+Rr[1, 1]))
    return np.r_[ax/A.obj_sig_axis_deg, roll/A.obj_sig_roll_deg]
def apply(x, T0): T = np.eye(4); T[:3, :3] = Rot.from_rotvec(x[:3]).as_matrix()@T0[:3, :3]; T[:3, 3] = T0[:3, 3]+x[3:]; return T
cl = A.clear_mm*1e-3; pm = A.pen_mm*1e-3
pen0 = np.array([max(0., -obj_dists(Pk_scene[k], k)[0].min()) for k in range(nfr)])*1e3
REST0 = P[0].copy(); c0 = REST0[:3, 3]
def rest_pose(y):
    R_ = Rot.from_rotvec(tn*y[2]).as_matrix(); T = np.eye(4); T[:3, :3] = R_@REST0[:3, :3]; T[:3, 3] = c0+y[0]*R_tw[0]+y[1]*R_tw[1]; return T
kr = np.arange(0, k_mv, 2)
def res_rest(y):
    Tw = rest_pose(y); r = []
    for k in kr:
        dp_, _ = obj_dists(Ws@np.linalg.inv(Wr[k])@Tw, k); r.append(A.obj_w_pen*np.maximum(0, cl-dp_)/pm)
    return np.r_[np.concatenate(r) if r else np.zeros(0), y[0]*1e3/A.obj_sig_mm, y[1]*1e3/A.obj_sig_mm, np.degrees(y[2])/A.obj_sig_deg]
yr = least_squares(res_rest, np.zeros(3), x_scale=[.005, .005, .05], diff_step=1e-3, max_nfev=60).x if len(kr) and not A.object_as_track else np.zeros(3)
REST1 = rest_pose(yr); Popt = np.zeros_like(P); Tsc = np.zeros_like(P)
for k in range(k_mv): Popt[k] = REST1; Tsc[k] = Ws@np.linalg.inv(Wr[k])@REST1
print('object rest moved in the table plane: %.1f, %.1f mm, yaw %.1f deg' % (yr[0]*1e3, yr[1]*1e3, np.degrees(yr[2])), flush=True)
ncont = []; k_end = min(nfr-1, int(np.searchsorted(td, t_cut))+2)
for k in range(k_mv, nfr):
    if k > k_end: Tsc[k] = Tsc[k_end]; Popt[k] = Wr[k]@np.linalg.inv(Ws)@Tsc[k]; continue
    if A.object_as_track: Tsc[k] = Pk_scene[k]; Popt[k] = P[k]; continue
    T0 = Pk_scene[k]; Tt = Tsc[k-1]@np.linalg.inv(Pk_scene[k-1])@T0
    dp0, _ = obj_dists(T0, k); cont = [h_ for h_ in HPk if dp0[HP[h_]].min() < A.obj_contact_mm*1e-3]; ncont.append(len(cont))
    if k >= k_lift:
        if d_lift is None: d_lift = float(obj_dists(Tt, k)[0][PALM].min())
        pb = max(A.palm_max_mm*1e-3, d_lift-(td[k]-td[k_lift])/A.palm_ramp_s*(d_lift-A.palm_max_mm*1e-3))
    else: pb = None
    def res(x):
        T = apply(x, Tt); dp_, dt_ = obj_dists(T, k); ev, et = pose_err(T, T0), pose_err(T, Tt)
        rc = [max(0., dp_[HP[h_]].min()-1e-3)/(A.obj_contact_mm*1e-3) for h_ in cont]
        rp = [A.obj_w_palm*max(0., dp_[PALM].min()-pb+3e-4)/1e-3] if pb is not None else []
        cap = 10.*np.maximum(0, -dp_-(A.obj_pen_max_mm-.7)*1e-3)/1e-3
        return np.r_[A.obj_w_pen*np.maximum(0, cl-A.obj_pen_tol_mm*1e-3-dp_)/pm, cap, np.maximum(0, 1e-3-dt_)/1e-3, A.obj_w_contact*np.array(rc), rp,
                     ev[:3]/A.obj_sig_mm, video_rot_res(T, T0), et[:3]/A.obj_temp_mm, et[3:]/A.obj_temp_deg]
    xo = least_squares(res, np.zeros(6), x_scale=[.02]*3+[.003]*3, diff_step=1e-3, max_nfev=150).x
    Tsc[k] = apply(xo, Tt); Popt[k] = Wr[k]@np.linalg.inv(Ws)@Tsc[k]
    if (k-k_mv) % 15 == 0 or k == k_end:
        dp_, _ = obj_dists(Tsc[k], k); e_ = pose_err(Tsc[k], T0)
        print('object t %.2f: pen %.1f -> %.1f mm, palm %.1f mm (bound %s), contacts kept %d, moved %.1f mm %.1f deg from the video pose' % (td[k], pen0[k], max(0, -dp_.min())*1e3,
              dp_[PALM].min()*1e3, '%.1f' % (pb*1e3) if pb is not None else '-', len(cont), np.linalg.norm(e_[:3]), np.linalg.norm(e_[3:])), flush=True)
dv = np.array([pose_err(Popt[k], P[k]) for k in range(nfr)]); P_video = P.copy(); P = Popt; Pk_scene = Tsc
D1 = [obj_dists(Pk_scene[k], k)[0] for k in range(nfr)]; pen1 = np.array([max(0., -x_.min()) for x_ in D1])*1e3; palm1 = np.array([x_[PALM].min() for x_ in D1])*1e3
pc_ = lambda v: np.percentile(v, [50, 90, 100]).round(2).tolist() if len(v) else None
kc = slice(0, k_end+1); kl = slice(min(k_lift, k_end), k_end+1)
obj_info = {'rest_shift_mm_yaw_deg': [round(yr[0]*1e3, 1), round(yr[1]*1e3, 1), round(float(np.degrees(yr[2])), 1)], 'carried_from_take_s': round(float(td[min(k_mv, nfr-1)]+A.t0), 2),
            'lift_off_take_s': round(float(td[min(k_lift, nfr-1)]+A.t0), 2),
            'hand_pipette_pen_mm_video_pose_p50_p90_max': pc_(pen0[kc]), 'hand_pipette_pen_mm_optimized_p50_p90_max': pc_(pen1[kc]),
            'hand_pipette_pen_mm_after_lift_p50_p90_max': pc_(pen1[kl]), 'palm_dist_mm_after_lift_p50_p90_max': pc_(palm1[kl]),
            'moved_from_video_mm_p50_p90_max': np.percentile(np.linalg.norm(dv[kc, :3], axis=1), [50, 90, 100]).round(1).tolist(),
            'moved_from_video_deg_p50_p90_max': np.percentile(np.linalg.norm(dv[kc, 3:], axis=1), [50, 90, 100]).round(1).tolist(),
            'contact_links_per_frame_p50': float(np.median(ncont)) if ncont else 0., 'palm_max_mm': A.palm_max_mm, 'w_pen_tol_palm': [A.obj_w_pen, A.obj_pen_tol_mm, A.obj_w_palm],
            'pen_cap_mm': A.obj_pen_max_mm, 'tilt_at_cut_deg': round(float(np.degrees(np.arccos(np.clip(Pk_scene[k_end][:3, 2]@n_s[k_end], -1, 1)))), 2)}
print('object', json.dumps(obj_info), flush=True)
tab_all = np.array([pen(qf[k], k)[len(PAIRS):].max() for k in range(0, k_end+1, 3)])*1e3

# ---- 100 Hz (hand cubic through the samples, pipette-in-hand cubic), demo dict, builder
tq = np.round(np.arange(0, td[-1]+1e-9, .01), 6)
W100 = np.tile(np.eye(4), (len(tq), 1, 1)); W100[:, :3, 3] = PchipInterpolator(td, Wr[:, :3, 3], axis=0)(tq); W100[:, :3, :3] = RotationSpline(td, Rot.from_matrix(Wr[:, :3, :3]))(tq).as_matrix()
Twp = np.linalg.inv(Wr)@P
if A.obj_smooth_s > 0: Twp100 = B.resample_poses(td, Twp, np.ones(nfr, bool), tq, A.obj_smooth_s)
else: Twp100 = np.tile(np.eye(4), (len(tq), 1, 1)); Twp100[:, :3, 3] = PchipInterpolator(td, Twp[:, :3, 3], axis=0)(tq); Twp100[:, :3, :3] = RotationSpline(td, Rot.from_matrix(Twp[:, :3, :3]))(tq).as_matrix()
P100 = W100@Twp100; q100 = np.clip(PchipInterpolator(td, qf, axis=0)(tq), lo, hi)
D = dict(t=tq, v=np.ones(len(tq), bool), W=np.einsum('ij,njk->nik', T_tw, W100), O=np.einsum('ij,njk->nik', T_tw, P100), q=q100, names=jn)
TF = {'R_tc': np.eye(3), 'foot': np.zeros(3), 'cam_height': float('nan'), 'edge_yaw_deg': 0., 'edge_inliers': [0, 0], 'edge_dist_m': 0.}
B.table_frame = lambda ep: TF; BP.load_demo = lambda ep, variant, TF_: D
out_build = A.out if not A.drop_ejector else A.out.parent/(A.out.name+'_pre_edit')
BP.settle_pipette = lambda m_, T_init, Qstart, secs=1.: (T_init.copy(), 0.)
extra = ['--table-fix', 'none', '--abd-fix', '0']+extra
sys.argv = ['build_pickup_task.py', str(A.hand), str(out_build), '--t-cut', str(min(t_cut, float(tq[-1]))), '--force', '--smooth-s', '0.001']+extra
print('builder:', ' '.join(sys.argv[1:]), flush=True); BP.main()
if A.drop_ejector:
    subprocess.run([sys.executable, '-I', str(HERE/'pipette_edit.py'), str(out_build), str(A.out), '--drop-ejector'], check=True); shutil.rmtree(out_build)
np.savez_compressed(A.out/'left_demo.npz', t=td, q=qf, names=np.array(jn), W_robot=Wr, P=P, P_video=P_video, take_t0=A.t0)
info = {'hand': str(A.hand), 'pipette': str(A.pipette), 'object_as_track': A.object_as_track, 'pipette_fix': fix_info, 'video_prior': {'mm': A.obj_sig_mm, 'deg': A.obj_sig_deg, 'axis_deg': A.obj_sig_axis_deg, 'roll_deg': A.obj_sig_roll_deg}, 'take_window_s': [A.t0, A.t_cut], 'table_z_recording_m': th, 'ray_offset_m': A.ray_offset_m, 'T_sim_ply': T_SIM_PLY.tolist(),
        'rest_settle_correction': settle, 'fingers': 'take qpos (curl x1.3 / thumb x1.5), l_X -> scene r_X (relabelled physical left)', 'fingers_clipped': n_lim,
        'finger_table_penetration_mm_max': round(float(tab_all.max()), 2), 'object_optimization': obj_info, 'builder_args': sys.argv[1:], 'template': str(B.TEMPLATE)}
(A.out/'left_demo.json').write_text(json.dumps(info, indent=1)+'\n')
tj = json.loads((A.out/'task.json').read_text()); tj['left_demo'] = info
tj['mode'] = ('(11-26) LEFT-HAND take kinematic reference (tracker/build_left_demo_task.py): hand = the take\'s robot wrist + finger targets (ground truth), pipette '
              'RGB-D pose optimized to the hand; scene LEFT/RIGHT relabelled (right_* / R_arm_* / r_* = PHYSICAL LEFT); '+tj['mode'])
(A.out/'task.json').write_text(json.dumps(tj, indent=1, default=float)+'\n')
print(json.dumps({k: v for k, v in info.items() if k not in ('T_sim_ply',)}, indent=1))
