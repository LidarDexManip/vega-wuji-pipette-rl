"""(11-23, user: "use this data as the ground truth reference motion, and anchor the pipette with the video for this trajectory based on the
ground truth hand motion")
p01-style kinematic reference task (pick the pipette up from the table, hold it) from a glove-fusion take (right_pippite_1 format), the human
hand taken as ground truth, the pipette from tracker/glove_pipette_track.py (TRACK.npz: tracked in the video, anchored to the glove wrist).
  wrist    robot right wrist = glove wrist . T_gr (fixed). Rotation: Kabsch of the robot's palm directions (right_baseline_kp 0 -> 5, 9, 13, 17 and
           5 -> 17, open hand) onto the glove's (mean over the take: the glove SDK frame and the Wuji wrist frame agree to ~5 deg). Translation:
           the two MCP-row centroids coincide (the robot hand is ~20 % smaller than the glove's; matching at the knuckles keeps palm and fingers
           where the human's are, the robot wrist sits ~18 mm distal of the glove's)
  fingers  20 right-finger joints per anchor (every --every-s of demo time): every finger segment of the robot (keypoint sites) points as the
           glove's does in the wrist frame (directions only), signed-distance clearance --clear-mm on every hand-pipette pair with the pipette at
           its tracked pose relative to the wrist and --table-clear-mm to the recording's table plane (the glove skeleton reaches ~2 cm into
           the table at the grasp: its index tip, also the depth says the glove sits 1-2 cm far along the view ray there), weak pull to the
           previous anchor, 2 starts; PCHIP between anchors; projection pass every
           --proj-step frames (smallest finger change restoring the clearance) (tracker/anchor_retarget.py, demo_anchor_retarget.py)
  rest     the tracked rest pose dropped on the template table (1 s physics); the body-frame correction (mostly a spin about the axis, the
           least observed DOF) is applied to the pipette in every frame, so the builder's settle does not rotate the hand path
  smooth   100 Hz, Gaussian --smooth-s on the wrist, on the pipette RELATIVE to the wrist (P = W T_wp) and on the fingers; the builder
           itself then smooths ~nothing (it would smooth wrist and pipette world paths separately, moving the pipette inside the hand)
  task     tracker/build_pickup_task.py with its demo loader replaced: the poses are given in a table frame (z = table normal from the depth,
           x = the recording's forward axis projected on the table, origin = the pipette's rest centre), demo time 0 = the window start of
           TRACK. The builder's own stages follow: clock (--slow, --pre-s, ...), placement search, pipette settle, right-arm IK, hand raised off
           the table where needed, gates, reference.npz / scene.xml / task.json. Then (--drop-ejector) tracker/pipette_edit.py's ejector removal
           and radial table, so the pipette matches the v21 line.
  --hand-gt (11-23, user: "I want the sim ref hand fully use the glove data" + "object trajectory is something that can be optimized and
           adapted"): fingers per glove frame from the directions alone (no clearance, no projection), wrist / fingers interpolated THROUGH
           the samples (cubic, no smoothing), builder without table raise / abduction fix / settle, so the hand is the glove's; the PIPETTE
           is optimized to the hand instead: rest pose moved in the table plane only, carried poses per frame against hand penetration,
           pipette-table penetration, kept contacts, the video pose and the previous frame (see OBJECT in the code); its in-hand path smoothed
           (--obj-smooth-s). The hand still reaches into the table where the glove does (reported). (11-23, user: "when the pipette is lifted
           off the table it should stay very close to the palm, mesh to mesh distance not over 5 mm") from lift-off (video pipette --lift-mm
           above its rest) the palm-pipette distance (collision_hand_right_palm_0 vs the pipette hulls) is bounded by --palm-max-mm, the
           bound ramping down from the lift-off distance over --palm-ramp-s.
DST/glove_demo.json: calibration, per-anchor finger errors, penetrations, object optimization.
   build_glove_task.py BUNDLE TRACK.npz tasks/task_<name> [--t-cut S] [--every-s 0.1] [-- build_pickup_task args, e.g. --slow 1.0 --abd-fix 1]"""
import argparse, json, math, subprocess, sys, shutil
from pathlib import Path
import numpy as np, mujoco
from scipy.optimize import least_squares
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation as Rot

HERE = Path(__file__).resolve().parent; V = HERE.parent; sys.path.insert(0, str(V/'rl')); sys.path.insert(0, str(V/'common')); sys.path.insert(0, str(HERE))
argv = sys.argv[1:]; extra = argv[argv.index('--')+1:] if '--' in argv else []; argv = argv[:argv.index('--')] if '--' in argv else argv
p = argparse.ArgumentParser(); p.add_argument('bundle', type=Path); p.add_argument('track', type=Path); p.add_argument('out', type=Path)
p.add_argument('--t-cut', type=float, help='demo time (s from the window start) of the final grip; default: the last tracked frame')
p.add_argument('--every-s', type=float, default=.1); p.add_argument('--w-pen', type=float, default=1.); p.add_argument('--pen-mm', type=float, default=1.)
p.add_argument('--clear-mm', type=float, default=.5); p.add_argument('--w-prev', type=float, default=.1); p.add_argument('--proj-step', type=int, default=1)
p.add_argument('--table-clear-mm', type=float, default=2., help='hand-table clearance in the finger solve (the table plane of the recording, relative to the wrist)')
p.add_argument('--drop-ejector', type=int, default=1); p.add_argument('--smooth-s', type=float, default=.05, help='Gaussian sigma (s) on wrist, pipette-in-wrist, fingers at 100 Hz')
p.add_argument('--hand-gt', action='store_true', help='(11-23, user: "I want the sim ref hand fully use the glove data", "object trajectory is something '
               'that can be optimized and adapted") hand = glove data (fingers per frame, directions only, no clearance; wrist cubic through the samples; '
               'no table raise / abduction fix / settle move of the hand); the PIPETTE trajectory is optimized instead (see OBJECT in the docstring)')
p.add_argument('--obj-sig-mm', type=float, default=10.); p.add_argument('--obj-sig-deg', type=float, default=10.)
p.add_argument('--obj-temp-mm', type=float, default=2.); p.add_argument('--obj-temp-deg', type=float, default=2.)
p.add_argument('--obj-contact-mm', type=float, default=3.); p.add_argument('--obj-w-contact', type=float, default=.5)
p.add_argument('--obj-smooth-s', type=float, default=0., help='Gaussian sigma (s) on the optimized pipette-in-wrist path at 100 Hz (0: cubic through the 30 fps solutions)')
p.add_argument('--reuse', type=Path, help='glove_fingers.npz of an earlier --hand-gt run: its fingers (and, without --reopt-object, its optimized pipette) are reused')
p.add_argument('--reopt-object', action='store_true', help='with --reuse: fingers reused, the pipette optimized again')
p.add_argument('--object-as-track', action='store_true', help='(11-25, user: "use the pipette trajectory as the reference" from object_pose_v7) with --hand-gt: '
               'the track\'s pipette path is the reference as is (no optimization); its penetrations are only reported')
p.add_argument('--fingers-npz', type=Path, help='(11-24, user: "directly map the glove to Wuji hand joint angles through wuji-sdk") with --hand-gt: the 20 '
               'finger joints per bundle frame from this file (key q, (n_bundle_frames, 20), firmware order = this model\'s r_* order; e.g. '
               'wuji_sdk.RetargetSession on aligned_observations glove_keypoints_right) instead of the direction solve; the pipette is optimized to them')
p.add_argument('--palm-max-mm', type=float, default=5., help='(11-23, user) after lift-off the palm-pipette mesh distance stays <= this')
p.add_argument('--palm-ramp-s', type=float, default=.2, help='the bound tightens linearly from the distance at lift-off to --palm-max-mm over this time')
p.add_argument('--lift-mm', type=float, default=3., help='lift-off = the video pipette origin this far above its rest height')
p.add_argument('--obj-w-pen', type=float, default=1., help='weight of hand-pipette penetration in the pipette optimization (11-23, user: "it is ok with some penetration")')
p.add_argument('--obj-pen-tol-mm', type=float, default=0., help='penetration up to this depth is free in the pipette optimization')
p.add_argument('--obj-w-palm', type=float, default=1., help='weight of the palm bound (per mm over it)')
p.add_argument('--obj-pen-max-mm', type=float, default=5., help='(11-23, user: "should not be over 5 mm penetration") hard cap on hand / wrist-link penetration')
p.add_argument('--straight-deg', type=float, help='(11-23, user: "the pipette should be straight at the end") max tilt from vertical at --straight-at-s')
p.add_argument('--straight-from-s', type=float, default=2.9, help='demo time the tilt bound starts tightening (from the tilt there)')
p.add_argument('--straight-at-s', type=float, help='demo time the pipette must be straight (default: --t-cut)')
A = p.parse_args(argv)
import build_demo_task as B
import build_pickup_task as BP
CH = {'thumb': (1, 2, 3, 4), 'index': (5, 6, 7, 8), 'middle': (9, 10, 11, 12), 'ring': (13, 14, 15, 16), 'pinky': (17, 18, 19, 20)}
SEG = [(c[k], c[k+1]) for c in CH.values() for k in range(3)]
nrm = lambda v: v/np.linalg.norm(v, axis=-1, keepdims=True)

z = np.load(A.bundle/'reference_trajectory.npz'); tr = np.load(A.track, allow_pickle=True)
idx = tr['idx']; td = tr['t']-tr['t'][0]; Wg = tr['W_glove']; P = tr['P']; L = z['joints_local_right'][idx]; nfr = len(idx)
tn, th = tr['table'][:3], float(tr['table'][3])

# ---- template model (the builder's), right wrist pose there
tpl = B.load_template(); m = mujoco.MjModel.from_xml_path(str(B.TEMPLATE/'scene.xml')); d = mujoco.MjData(m)
q_base = tpl.r['qpos_ref'][0].copy() if len(tpl.r['qpos_ref'][0]) == m.nq else m.qpos0.copy()
jn = [m.joint(j).name for j in range(m.njnt) if m.joint(j).name.startswith('r_') and 'arm' not in m.joint(j).name]; assert len(jn) == 20, jn
fq = np.array([m.jnt_qposadr[m.joint(j).id] for j in jn]); lo, hi = m.jnt_range[[m.joint(j).id for j in jn]].T
kp = np.array([m.site(f'right_baseline_kp_{k}').id for k in range(21)]); wb = m.body('right_wrist').id
d.qpos[:] = q_base; d.qpos[fq] = 0; mujoco.mj_kinematics(m, d); Ws = B.T_(d.xmat[wb].reshape(3, 3), d.xpos[wb].copy())
KR = (d.site_xpos[kp]-Ws[:3, 3])@Ws[:3, :3]                                   # robot keypoints, wrist frame, open hand

# ---- glove wrist -> robot wrist
G = L[:, [0, 5, 9, 13, 17]].mean(0); Rb = KR[[0, 5, 9, 13, 17]]
Am = nrm(np.r_[Rb[1:]-Rb[0], [Rb[1]-Rb[4]]]); Bm = nrm(np.r_[G[1:]-G[0], [G[1]-G[4]]])
U, _, Vt = np.linalg.svd(Bm.T@Am); R_gr = U@np.diag([1, 1, np.linalg.det(U@Vt)])@Vt; t_gr = G[1:].mean(0)-R_gr@Rb[1:].mean(0)
T_gr = B.T_(R_gr, t_gr); Wr = Wg@T_gr                                         # robot wrist in the recording world
calib = {'rot_deg': round(float(np.degrees(Rot.from_matrix(R_gr).magnitude())), 2), 'robot_wrist_in_glove_frame_mm': (t_gr*1e3).round(1).tolist(),
         'mcp_span_ratio_glove_over_robot': round(float(np.linalg.norm(G[1]-G[4])/np.linalg.norm(Rb[1]-Rb[4])), 3),
         'wrist_to_mcp9_ratio': round(float(np.linalg.norm(G[2])/np.linalg.norm(Rb[2])), 3)}
print('calibration', calib, flush=True)

# ---- table frame; the pipette's rest pose made a stable sim rest pose
x = np.array([1., 0, 0])-tn[0]*tn; x /= np.linalg.norm(x); R_tw = np.stack([x, np.cross(tn, x), tn])      # rows: table axes in the world
rest = tr['rest']; o_ = rest[:3, 3]-((rest[:3, 3]@tn)-th)*tn; T_tw = B.T_(R_tw, -R_tw@o_)                    # origin: rest centre's foot on the table
# the tracked rest pose (its spin about the axis is the least observed DOF) dropped on the template table (robot away, 1 s): the body-frame
# correction S = REST^-1 SETTLED is applied to the pipette in EVERY frame (P S), so the builder's own settle is ~identity and does not move
# the hand path (it moves the whole demo rigidly by its settle correction)
T_drop = B.T_(p=[0., -.4, tpl.z_table])@T_tw@tr['rest']; T_set, _ = BP.settle_pipette(m, T_drop, q_base)
S_body = np.linalg.inv(T_drop)@T_set; P = P@S_body
settle = {'rot_deg': round(float(np.degrees(Rot.from_matrix(S_body[:3, :3]).magnitude())), 2), 'rotvec_body_deg': np.degrees(Rot.from_matrix(S_body[:3, :3]).as_rotvec()).round(2).tolist(),
          'shift_body_mm': (S_body[:3, 3]*1e3).round(2).tolist()}
print('rest settle correction (pipette body frame)', settle, flush=True)

# ---- finger retarget
hand_g = {g for g in range(m.ngeom) if (m.geom(g).name or '').startswith('collision_hand_right')}
pip_b = {m.body(b).id for b in ('right_object', 'plunger_carrier', 'pipette_plunger')}
PAIRS = [(int(m.pair_geom1[j]), int(m.pair_geom2[j])) for j in range(m.npair)
         if (int(m.pair_geom1[j]) in hand_g and m.geom_bodyid[m.pair_geom2[j]] in pip_b) or (int(m.pair_geom2[j]) in hand_g and m.geom_bodyid[m.pair_geom1[j]] in pip_b)]
a_ = m.jnt_qposadr[m.joint('right_object_joint').id]; jq = lambda n: int(m.jnt_qposadr[m.joint(n).id]); _ft = np.zeros(6)
Pk_scene = np.einsum('ij,njk->nik', Ws@np.linalg.inv(np.eye(4)), np.linalg.inv(Wr)@P)          # pipette relative to the robot wrist, in the template scene
def place_pip(T):
    d.qpos[a_:a_+3] = T[:3, 3]; d.qpos[a_+3:a_+7] = Rot.from_matrix(T[:3, :3]).as_quat(scalar_first=True); e = Rot.from_matrix(T[:3, :3]).as_euler('XYZ')
    for i, n in enumerate(('pc_x', 'pc_y', 'pc_z')): d.qpos[jq(n)] = T[i, 3]
    for i, n in enumerate(('pc_rx', 'pc_ry', 'pc_rz')): d.qpos[jq(n)] = e[i]
    d.qpos[jq('pipette_plunger')] = 0.
# the recording's table plane relative to the robot wrist, in the template scene: the template table top (a world box) is moved there per frame
tb = m.geom('furn_table_0').id; tb_sz = float(m.geom_size[tb][2]); HG = sorted(hand_g)
m.geom_sameframe[tb] = 0                                                                                 # else MuJoCo ignores the edited geom_quat
n_s = np.einsum('ij,njk,k->ni', Ws[:3, :3], np.transpose(Wr[:, :3, :3], (0, 2, 1)), tn)                   # table normal in the scene, per frame
o_s = np.einsum('ij,njk->nik', Ws, np.linalg.inv(Wr))[:, :3, :]@np.r_[th*tn, 1.]                          # a point of the table plane, per frame
def place_table(k):
    n_ = n_s[k]; c = Ws[:3, 3]-((Ws[:3, 3]-o_s[k])@n_)*n_; R_ = Rot.align_vectors([n_], [[0, 0, 1.]])[0]
    m.geom_pos[tb] = c-n_*tb_sz; m.geom_quat[tb] = R_.as_quat(scalar_first=True)
def setq(q, k): d.qpos[:] = q_base; place_pip(Pk_scene[k]); place_table(k); d.qpos[fq] = q; mujoco.mj_kinematics(m, d)
TCL = A.table_clear_mm/A.clear_mm                                                                         # table clearance in units of clear
def pen(q, k, clear=0.):
    setq(q, k); pp = [max(0., clear-mujoco.mj_geomDistance(m, d, g1, g2, .01, _ft)) for g1, g2 in PAIRS]
    return np.array(pp+[max(0., TCL*clear-mujoco.mj_geomDistance(m, d, g, tb, .02, _ft)) for g in HG])
def robot_dirs(q, k): setq(q, k); Pk = d.site_xpos[kp]; return nrm(np.array([Pk[b]-Pk[a] for a, b in SEG])@d.xmat[wb].reshape(3, 3))
def human_dirs(k): Lr = (L[k]-t_gr)@R_gr; return nrm(np.array([Lr[b]-Lr[a] for a, b in SEG]))
flex = np.array(['abd' not in j for j in jn]); anchors = np.arange(0, td[-1]+1e-9, A.every_s) if not A.hand_gt else td.copy()
if anchors[-1] < td[-1]-1e-6: anchors = np.r_[anchors, td[-1]]
Q, rep, prev = [], [], None
print('%d hand-pipette pairs, %d anchors' % (len(PAIRS), len(anchors)), flush=True)
RU = np.load(A.reuse) if A.reuse else None
FN = None
if A.fingers_npz:
    assert A.hand_gt and RU is None, '--fingers-npz needs --hand-gt and no --reuse'
    FN = np.load(A.fingers_npz, allow_pickle=True); assert FN['q'].shape == (len(z['frame']), 20), FN['q'].shape
    if 'frame' in FN.files: assert np.array_equal(FN['frame'], z['frame']), 'fingers file is for another bundle'
    Qf = np.asarray(FN['q'], float)[idx]; n_lim = int(((Qf < lo-1e-6) | (Qf > hi+1e-6)).sum())
    print(f'fingers from {A.fingers_npz}: {len(Qf)} frames, {n_lim} values outside the joint ranges (clipped)', flush=True)
    RU = {'Q_anchor': np.clip(Qf, lo, hi)}
for ta in (anchors if RU is None else []):
    k = int(np.argmin(np.abs(td-ta))); dh = human_dirs(k); q0 = np.zeros(20) if prev is None else prev
    if A.hand_gt:    # the glove's directions only (tiny pull to the previous frame for a unique, continuous solution)
        def res(q): return np.r_[(robot_dirs(q, k)-dh).ravel(), .01*(q-q0)]
    else:
        def res(q): return np.r_[(robot_dirs(q, k)-dh).ravel(), A.w_pen*pen(q, k, A.clear_mm*1e-3)/(A.pen_mm*1e-3), A.w_prev*(q-q0)]
    starts = [q0, q0+.3*flex] if prev is not None else [q0, q0+.3*flex, q0+.8*flex]
    sols = [least_squares(res, np.clip(x, lo+1e-4, hi-1e-4), bounds=(lo, hi), diff_step=1e-3, max_nfev=300) for x in starts]
    q = min(sols, key=lambda s: s.cost).x; prev = q; Q.append(q)
    err = np.degrees(np.arccos(np.clip((robot_dirs(q, k)*dh).sum(1), -1, 1)))
    rep.append({'demo_t': round(float(td[k]), 2), 'seg_err_deg': round(float(err.mean()), 1), 'per_finger_err_deg': {f: round(float(err[3*i:3*i+3].mean()), 1) for i, f in enumerate(CH)},
                'pen_mm': round(float(pen(q, k).max()*1e3), 2)})
    if not A.hand_gt or k % 15 == 0: print(json.dumps(rep[-1]), flush=True)
Q = np.array(Q) if RU is None else RU['Q_anchor']; qf = np.clip(PchipInterpolator(anchors, Q, axis=0)(td), lo, hi)
ks = np.arange(0, nfr, A.proj_step); corr = np.zeros((len(ks), 20)); nproj = 0
for j, k in enumerate(ks):
    if A.hand_gt or pen(qf[k], k).max() < 2e-4: continue
    q_i = qf[k]; nproj += 1
    s = least_squares(lambda q: np.r_[A.w_pen*pen(q, k, A.clear_mm*1e-3)/(A.pen_mm*1e-3), .3*(q-q_i)], np.clip(q_i, lo+1e-4, hi-1e-4), bounds=(lo, hi), diff_step=1e-3, max_nfev=200)
    corr[j] = s.x-q_i
qf = np.clip(qf+PchipInterpolator(ks, corr, axis=0)(np.arange(nfr)), lo, hi)
obj_info = None
if A.hand_gt and A.reuse is not None and not A.reopt_object:
    P_video = RU['P_video']; P = RU['P']; Pk_scene = np.einsum('ij,njk->nik', Ws, np.linalg.inv(Wr)@P)
    obj_info = json.loads((A.reuse.parent/'glove_demo.json').read_text()).get('object_optimization'); obj_info = dict(obj_info or {}, reused_from=str(A.reuse))
elif A.hand_gt:
    # ---- OBJECT: the pipette path adapted to the ground-truth hand (scene coordinates: the wrist is fixed at Ws, so a pose here IS a pose
    # relative to the hand). REST (before the track's carried phase): one world pose, moved only in the table plane (x, y, yaw about the
    # normal through its centre: it stays a stable rest pose) to clear the hand over the rest frames. CARRIED: per frame, 6 DOF, residuals
    #   pen      every hand-pipette pair: max(0, clear - signed distance) / pen_mm
    #   table    pipette collision geoms above the table: max(0, 1 mm - distance) / 1 mm
    #   contact  hand links within --obj-contact-mm of the pipette at its video pose stay on it: max(0, d - 1 mm) / obj_contact_mm, weight w
    #   video    pose vs the video-anchored pose (obj_sig_mm / obj_sig_deg)
    #   temporal pose vs the previous frame's solution moved by the video's own frame-to-frame change (obj_temp_mm / obj_temp_deg)
    k_mv = int(np.argmax(tr['phase'] == 1)) if (tr['phase'] == 1).any() else nfr
    pg_tab = [g for g in range(m.ngeom) if m.geom_bodyid[g] == m.body('right_object').id and m.geom_contype[g]]
    HP = {}; PALM_SET = set()
    for i_, (g1, g2) in enumerate(PAIRS): HP.setdefault(g1 if g1 in hand_g else g2, []).append(i_)
    HPk = list(HP); palm = m.geom('collision_hand_right_palm_0').id
    # arm links rigid with the wrist (no joint between them and right_wrist: R_arm_l8, R_arm_l7) also must not enter the pipette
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
                       [mujoco.mj_geomDistance(m, d, g1, g2, .02, _ft) for g1, g2 in FLP]); dt_ = np.array([mujoco.mj_geomDistance(m, d, g, tb, .02, _ft) for g in pg_tab])   # palm: 10 cm cutoff (a capped distance has no gradient)
        return dp_, dt_
    def pose_err(T, T0): return np.r_[(T[:3, 3]-T0[:3, 3])*1e3, np.degrees(Rot.from_matrix(T[:3, :3]@T0[:3, :3].T).as_rotvec())]
    def apply(x, T0): T = np.eye(4); T[:3, :3] = Rot.from_rotvec(x[:3]).as_matrix()@T0[:3, :3]; T[:3, 3] = T0[:3, 3]+x[3:]; return T
    cl = A.clear_mm*1e-3; pm = A.pen_mm*1e-3
    pen0 = np.array([max(0., -obj_dists(Pk_scene[k], k)[0].min()) for k in range(nfr)])*1e3
    if A.object_as_track:   # (11-25) the track IS the reference pipette path (no optimization); report what the hand does to it
        P_video = P.copy(); D0 = [obj_dists(Pk_scene[k], k) for k in range(nfr)]
        palm0 = np.array([x[0][PALM].min() for x in D0])*1e3; tabp0 = np.array([max(0., -x[1].min()) for x in D0])*1e3
        t_end = A.t_cut if A.t_cut is not None else float(td[-1]); k_end = min(nfr-1, int(np.searchsorted(td, t_end)))
        pc_ = lambda x: np.percentile(x, [50, 90, 100]).round(2).tolist() if len(x) else None
        obj_info = {'object_as_track': True, 'carried_from_demo_s': round(float(td[min(k_mv, nfr-1)]), 2), 'lift_off_demo_s': round(float(td[min(k_lift, nfr-1)]), 2),
                    'hand_pipette_pen_mm_p50_p90_max': pc_(pen0[:k_end+1]), 'hand_pipette_pen_mm_after_lift_p50_p90_max': pc_(pen0[k_lift:k_end+1]),
                    'hand_pipette_pen_mm_rest_p50_p90_max': pc_(pen0[:k_mv]), 'palm_dist_mm_after_lift_p50_p90_max': pc_(palm0[k_lift:k_end+1]),
                    'pipette_table_pen_mm_max': round(float(tabp0[:k_end+1].max()), 2),
                    'tilt_at_cut_deg': round(float(np.degrees(np.arccos(np.clip(Pk_scene[k_end][:3, 2]@n_s[k_end], -1, 1)))), 2)}
        print('object (as track)', json.dumps(obj_info), flush=True)
    else:
        # rest
        REST0 = P[0].copy(); c0 = REST0[:3, 3]
        def rest_pose(y):
            R_ = Rot.from_rotvec(tn*y[2]).as_matrix(); T = np.eye(4); T[:3, :3] = R_@REST0[:3, :3]; T[:3, 3] = c0+y[0]*R_tw[0]+y[1]*R_tw[1]; return T
        kr = np.arange(0, k_mv, 2)
        def res_rest(y):
            Tw = rest_pose(y); r = []
            for k in kr:
                dp_, _ = obj_dists(Ws@np.linalg.inv(Wr[k])@Tw, k); r.append(A.w_pen*np.maximum(0, cl-dp_)/pm)
            return np.r_[np.concatenate(r) if r else np.zeros(0), y[0]*1e3/A.obj_sig_mm, y[1]*1e3/A.obj_sig_mm, np.degrees(y[2])/A.obj_sig_deg]
        yr = least_squares(res_rest, np.zeros(3), x_scale=[.005, .005, .05], diff_step=1e-3, max_nfev=60).x if len(kr) else np.zeros(3)
        REST1 = rest_pose(yr); Popt = np.zeros_like(P); Tsc = np.zeros_like(P)
        for k in range(k_mv): Popt[k] = REST1; Tsc[k] = Ws@np.linalg.inv(Wr[k])@REST1
        print('object rest moved in the table plane: %.1f, %.1f mm, yaw %.1f deg' % (yr[0]*1e3, yr[1]*1e3, np.degrees(yr[2])), flush=True)
        # carried
        ncont = []; t_end = A.t_cut if A.t_cut is not None else float(td[-1]); k_end = min(nfr-1, int(np.searchsorted(td, t_end))+2)
        t_at = A.straight_at_s if A.straight_at_s is not None else t_end; tilt_from = None
        def tilt(T, k): return np.degrees(np.arccos(np.clip(T[:3, 2]@n_s[k], -1, 1)))
        for k in range(k_mv, nfr):
            if k > k_end: Tsc[k] = Tsc[k_end]; Popt[k] = Wr[k]@np.linalg.inv(Ws)@Tsc[k]; continue   # after the cut: unused, held in the hand
            T0 = Pk_scene[k]; Tt = Tsc[k-1]@np.linalg.inv(Pk_scene[k-1])@T0
            dp0, _ = obj_dists(T0, k); cont = [h for h in HPk if dp0[HP[h]].min() < A.obj_contact_mm*1e-3]; ncont.append(len(cont))
            if k >= k_lift:   # palm bound: from the distance at lift-off down to --palm-max-mm over --palm-ramp-s
                if d_lift is None: d_lift = float(obj_dists(Tt, k)[0][PALM].min())
                pb = max(A.palm_max_mm*1e-3, d_lift-(td[k]-td[k_lift])/A.palm_ramp_s*(d_lift-A.palm_max_mm*1e-3))
            else: pb = None
            if A.straight_deg is not None and td[k] >= A.straight_from_s:
                if tilt_from is None: tilt_from = float(tilt(Tt, k))
                tb_ = max(A.straight_deg, tilt_from-(td[k]-A.straight_from_s)/max(t_at-A.straight_from_s, 1e-3)*(tilt_from-A.straight_deg))
            else: tb_ = None
            def res(x):
                T = apply(x, Tt); dp_, dt_ = obj_dists(T, k); ev, et = pose_err(T, T0), pose_err(T, Tt)
                rc = [max(0., dp_[HP[h]].min()-1e-3)/(A.obj_contact_mm*1e-3) for h in cont]
                rp = [A.obj_w_palm*max(0., dp_[PALM].min()-pb+3e-4)/1e-3] if pb is not None else []
                rt = [3.*max(0., tilt(T, k)-tb_+.3)] if tb_ is not None else []
                cap = 10.*np.maximum(0, -dp_-(A.obj_pen_max_mm-.7)*1e-3)/1e-3                                 # hard cap with a 0.7 mm margin
                return np.r_[A.obj_w_pen*np.maximum(0, cl-A.obj_pen_tol_mm*1e-3-dp_)/pm, cap, np.maximum(0, 1e-3-dt_)/1e-3, A.obj_w_contact*np.array(rc), rp, rt,
                             ev[:3]/A.obj_sig_mm, ev[3:]/A.obj_sig_deg, et[:3]/A.obj_temp_mm, et[3:]/A.obj_temp_deg]
            x = least_squares(res, np.zeros(6), x_scale=[.02]*3+[.003]*3, diff_step=1e-3, max_nfev=150).x
            Tsc[k] = apply(x, Tt); Popt[k] = Wr[k]@np.linalg.inv(Ws)@Tsc[k]
            if (k-k_mv) % 15 == 0 or k == k_end:
                dp_, _ = obj_dists(Tsc[k], k); e_ = pose_err(Tsc[k], T0)
                print('object t %.2f: pen %.1f -> %.1f mm, palm %.1f mm (bound %s), tilt %.1f deg (bound %s), contacts kept %d, moved %.1f mm %.1f deg from the video pose' % (td[k], pen0[k], max(0, -dp_.min())*1e3,
                      dp_[PALM].min()*1e3, '%.1f' % (pb*1e3) if pb is not None else '-', tilt(Tsc[k], k), '%.1f' % tb_ if tb_ is not None else '-', len(cont), np.linalg.norm(e_[:3]), np.linalg.norm(e_[3:])), flush=True)
        dv = np.array([pose_err(Popt[k], P[k]) for k in range(nfr)]); P_video = P.copy(); P = Popt; Pk_scene = Tsc
        D1 = [obj_dists(Pk_scene[k], k)[0] for k in range(nfr)]; pen1 = np.array([max(0., -x.min()) for x in D1])*1e3; palm1 = np.array([x[PALM].min() for x in D1])*1e3
        obj_info = {'rest_shift_mm_yaw_deg': [round(yr[0]*1e3, 1), round(yr[1]*1e3, 1), round(float(np.degrees(yr[2])), 1)], 'carried_from_demo_s': round(float(td[min(k_mv, nfr-1)]), 2),
                    'hand_pipette_pen_mm_video_pose_p90_max': [round(float(np.percentile(pen0, 90)), 1), round(float(pen0.max()), 1)],
                    'hand_pipette_pen_mm_optimized_p90_max': [round(float(np.percentile(pen1, 90)), 2), round(float(pen1.max()), 2)],
                    'moved_from_video_mm_p50_p90_max': np.percentile(np.linalg.norm(dv[:, :3], axis=1), [50, 90, 100]).round(1).tolist(),
                    'moved_from_video_deg_p50_p90_max': np.percentile(np.linalg.norm(dv[:, 3:], axis=1), [50, 90, 100]).round(1).tolist(),
                    'contact_links_per_frame_p50': float(np.median(ncont)) if ncont else 0., 'lift_off_demo_s': round(float(td[min(k_lift, nfr-1)]), 2),
                    'palm_max_mm': A.palm_max_mm, 'w_pen_tol_palm': [A.obj_w_pen, A.obj_pen_tol_mm, A.obj_w_palm], 'pen_cap_mm': A.obj_pen_max_mm,
                    'straight': {'deg': A.straight_deg, 'from_s': A.straight_from_s, 'at_s': t_at, 'tilt_at_cut_deg': round(float(tilt(Tsc[min(k_end, nfr-1)], min(k_end, nfr-1))), 2)} if A.straight_deg is not None else None,
                    'hand_pipette_pen_mm_after_lift_p50_p90_max': np.percentile(pen1[k_lift:], [50, 90, 100]).round(2).tolist() if k_lift < nfr else None, 'palm_dist_mm_after_ramp_p50_p90_max': np.percentile(palm1[k_lift:][td[k_lift:] >= td[min(k_lift, nfr-1)]+A.palm_ramp_s], [50, 90, 100]).round(2).tolist() if k_lift < nfr else None}
        print('object', json.dumps(obj_info), flush=True)
pen_all = np.array([pen(qf[k], k)[:len(PAIRS)].max() for k in range(nfr)])*1e3; tab_all = np.array([pen(qf[k], k)[len(PAIRS):].max() for k in range(nfr)])*1e3
err_all = np.array([np.degrees(np.arccos(np.clip((robot_dirs(qf[k], k)*human_dirs(k)).sum(1), -1, 1))).mean() for k in range(nfr)])

# ---- table frame, demo dict, builder
# 100 Hz with Gaussian smoothing (--smooth-s) done HERE, the pipette as its pose relative to the wrist (smoothing the two world paths separately,
# as the builder would, moves the pipette inside the hand by mm during the fast lift); the builder then runs with ~no smoothing of its own
from scipy.ndimage import gaussian_filter1d
tq = np.round(np.arange(0, td[-1]+1e-9, .01), 6); one = np.ones(nfr, bool)
if A.hand_gt:      # the hand THROUGH every glove sample (cubic; no smoothing); only the (optimized) pipette-in-hand path is smoothed
    from scipy.spatial.transform import RotationSpline
    W100 = np.tile(np.eye(4), (len(tq), 1, 1)); W100[:, :3, 3] = PchipInterpolator(td, Wr[:, :3, 3], axis=0)(tq); W100[:, :3, :3] = RotationSpline(td, Rot.from_matrix(Wr[:, :3, :3]))(tq).as_matrix()
    Twp = np.linalg.inv(Wr)@P
    if A.obj_smooth_s > 0: Twp100 = B.resample_poses(td, Twp, one, tq, A.obj_smooth_s)
    else: Twp100 = np.tile(np.eye(4), (len(tq), 1, 1)); Twp100[:, :3, 3] = PchipInterpolator(td, Twp[:, :3, 3], axis=0)(tq); Twp100[:, :3, :3] = RotationSpline(td, Rot.from_matrix(Twp[:, :3, :3]))(tq).as_matrix()
    P100 = W100@Twp100
    q100 = np.clip(PchipInterpolator(td, qf, axis=0)(tq), lo, hi)
else:
    W100 = B.resample_poses(td, Wr, one, tq, A.smooth_s); Twp100 = B.resample_poses(td, np.linalg.inv(Wr)@P, one, tq, A.smooth_s); P100 = W100@Twp100
    q100 = gaussian_filter1d(np.stack([np.interp(tq, td, qf[:, i]) for i in range(20)], 1), A.smooth_s*100, axis=0, mode='nearest')
D = dict(t=tq, v=np.ones(len(tq), bool), W=np.einsum('ij,njk->nik', T_tw, W100), O=np.einsum('ij,njk->nik', T_tw, P100), q=q100, names=jn)
TF = {'R_tc': np.eye(3), 'foot': np.zeros(3), 'cam_height': float('nan'), 'edge_yaw_deg': 0., 'edge_inliers': [0, 0], 'edge_dist_m': 0.}
B.table_frame = lambda ep: TF; BP.load_demo = lambda ep, variant, TF_: D
t_cut = A.t_cut if A.t_cut is not None else float(td[-1])
out_build = A.out if not A.drop_ejector else A.out.parent/(A.out.name+'_pre_edit')
if A.hand_gt:      # the builder must not move the hand: no table raise, no abduction fix, and its settle (which moves the whole demo) disabled
    BP.settle_pipette = lambda m_, T_init, Qstart, secs=1.: (T_init.copy(), 0.)
    extra = ['--table-fix', 'none', '--abd-fix', '0']+extra
sys.argv = ['build_pickup_task.py', str(A.bundle), str(out_build), '--t-cut', str(min(t_cut, float(tq[-1]))), '--force', '--smooth-s', '0.001']+extra
print('builder:', ' '.join(sys.argv[1:]), flush=True); BP.main()
if A.drop_ejector:
    subprocess.run([sys.executable, '-I', str(HERE/'pipette_edit.py'), str(out_build), str(A.out), '--drop-ejector'], check=True); shutil.rmtree(out_build)
np.savez_compressed(A.out/'glove_fingers.npz', t=td, q=qf, names=np.array(jn), anchors=anchors, Q_anchor=Q, W_robot=Wr, P=P, T_gr=T_gr, **({'P_video': P_video} if A.hand_gt else {}))
info = {'bundle': str(A.bundle), 'track': str(A.track), 'rest_settle_correction': settle, 'window_recording_s': [float(tr['t'][0]), float(tr['t'][-1])], 't_cut_demo_s': t_cut, 'calibration_glove_to_robot_wrist': calib,
        'finger_anchors_every_s': A.every_s, 'projected_frames': nproj, 'seg_err_deg_mean_p90': [round(float(err_all.mean()), 1), round(float(np.percentile(err_all, 90)), 1)],
        'penetration_mm_p99_max': [round(float(np.percentile(pen_all, 99)), 2), round(float(pen_all.max()), 2)], 'penetration_max_at_demo_s': round(float(td[int(np.argmax(pen_all))]), 2),
        'finger_table_penetration_mm_max': round(float(tab_all.max()), 2), 'table_clear_mm': A.table_clear_mm,
        'hand_gt': A.hand_gt, 'fingers': (f'wuji_sdk retarget file {A.fingers_npz}' if A.fingers_npz else 'reused '+str(A.reuse) if A.reuse else 'segment-direction solve'), 'object_optimization': obj_info, 'builder_args': sys.argv[1:], 'anchors': rep}
(A.out/'glove_demo.json').write_text(json.dumps(info, indent=1)+'\n')
tj = json.loads((A.out/'task.json').read_text()); tj['glove_demo'] = {k: v for k, v in info.items() if k != 'anchors'}
tj['mode'] = '(11-23) GLOVE demo kinematic reference: hand = glove skeleton + fitted wrist (ground truth), pipette tracked in the stereo video and anchored to the hand (tracker/glove_pipette_track.py, build_glove_task.py); '+tj['mode']
(A.out/'task.json').write_text(json.dumps(tj, indent=1, default=float)+'\n')
print(json.dumps({k: v for k, v in info.items() if k != 'anchors'}, indent=1))
