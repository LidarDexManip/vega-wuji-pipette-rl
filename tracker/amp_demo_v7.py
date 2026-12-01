"""(11-25, user: "use v7 as the AMP demonstration data") AMP demonstration transitions from the glove take right_pippite_1 + object_pose_v7.
Per rep (default reps 2-4 of the take; rep 1, 4.5-9.2 s, is confidence 0 through almost all of its hold, its pipette tilt jumps 37-88 deg
between frames): the window from --pre-s before the pipette leaves its rest (3 mm) to the given end (before the put-down), at the
bundle's 30 Hz frames:
  fingers   the 20 right finger joints from tracker/glove1_data/sdk_fingers.npz (wuji_sdk retarget of the glove skeleton, = the sdkt
            reference's fingers)
  wrist     robot right wrist = glove wrist . T_gr (build_glove_task.py's calibration, recomputed here over the rep-2 window)
  pipette   v7 T_world_object . C (spin 262 deg + 2 mm, tracker/v7_to_track.py), relative to the robot wrist; lift above the rep's rest
            height; cos(tilt) = world z of its axis
State features (tracker/amp.py):
  --pipette rest (default; 11-25, user: "the pipette term = its movement relative to its beginning state rather than relative to the hand; the
     discriminator only looks at the hand joint angles and the pipette's relative motion"), 29: q fingers (20) | pipette displacement since
     rest H^T (p - p0) (3) | pipette rotation since rest, world frame, H^T (R R0^T) H: its z and x columns (6). Rest pose (p0, R0) = the mean
     pose (rotation by SVD projection) of the rep's frames before it leaves rest; H = gravity-aligned frame of the rest pose (z world up, x the
     horizontal heading of the rest pipette axis): invariant to the world yaw (human vs robot scene) and to the pipette's roll on the table
     (rep 3 rests ~30 deg rolled vs reps 2 / 4 and the sim). At rest: 0 and identity. No wrist, no lift / tilt columns (dz = lift).
  --pipette wrist (kin_p01g1e_amp, 31): q fingers (20) | pipette origin in the wrist frame + --pos-offset-mm (3) | pipette z and x axes in the
     wrist frame (6) | lift (m) | cos tilt.
  --finger-vel (11-25, user: "also add the hand joint velocities as discriminator inputs"): + the 20 finger joint velocities right after the
     angles (rad/s in sim time: the derivative of the smoothed angle spline x the time scale), i.e. 49 with --pipette rest.
Smoothed (Gaussian --smooth-s on the 30 Hz series, rotation columns re-orthonormalised), then resampled at the policy's 50 Hz for every time
scale in --speeds (demo seconds per sim second; 1 = real speed): transitions (s_t, s_t+1).
   python tracker/amp_demo_v7.py BUNDLE V7_DIR tracker/glove1_data/amp_demo_v7_rest.npz            (wrist: --pipette wrist -> amp_demo_v7.npz)"""
import argparse, json, sys
from pathlib import Path
import numpy as np, mujoco
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import CubicSpline

HERE = Path(__file__).resolve().parent; V = HERE.parent; sys.path.insert(0, str(V/'rl')); sys.path.insert(0, str(V/'common')); sys.path.insert(0, str(HERE))
import build_demo_task as B

p = argparse.ArgumentParser(); p.add_argument('bundle', type=Path); p.add_argument('v7', type=Path); p.add_argument('out', type=Path)
p.add_argument('--fingers', type=Path, default=HERE/'glove1_data/sdk_fingers.npz')
p.add_argument('--reps', default='11.0:19.96,23.0:27.7,34.0:38.0', help='search-start:end (s) per rep; the window starts --pre-s before the pipette leaves rest')
p.add_argument('--pre-s', type=float, default=.4); p.add_argument('--move-mm', type=float, default=3.)
p.add_argument('--calib-window', default='11.52:19.963', help='frames for the glove -> robot wrist calibration (the sdkt reference window)')
p.add_argument('--spin-deg', type=float, default=262.); p.add_argument('--axial-mm', type=float, default=2.)
p.add_argument('--pos-offset-mm', type=float, nargs=3, default=[-8.6, -19.5, -31.7], help='added to the pipette origin in the wrist frame: the robot reference '
               '(task_p01_pickup_glove1_sdkt, optimized against hand penetration) holds it here relative to the v7 human grasp (held p50 difference, lift > 5 cm, reps 2-4 pooled); '
               'without it the discriminator separates on this offset alone (robot hand geometry; the v7 pose penetrates the robot hand)')
p.add_argument('--finger-vel', action='store_true', help='(11-25) + the 20 finger joint velocities (rad/s, sim time) after the angles')
p.add_argument('--pipette', choices=['rest', 'wrist'], default='rest', help='pipette features: motion relative to its rest pose, or pose in the wrist frame')
p.add_argument('--smooth-s', type=float, default=.05); p.add_argument('--speeds', default='0.8,0.9,1.0,1.1,1.2'); p.add_argument('--dt', type=float, default=.02)
A = p.parse_args()
nrm = lambda v: v/np.linalg.norm(v, axis=-1, keepdims=True)


def heading(R0):   # gravity-aligned frame of a rest pose: columns x = horizontal heading of the pipette axis, y = z x x, z = world up (tracker/amp.py: same)
    h = nrm(np.r_[R0[:2, 2], 0.]); return np.c_[h, np.cross([0., 0., 1.], h), [0., 0., 1.]]
z = np.load(A.bundle/'reference_trajectory.npz'); L7 = lambda n: np.load(A.v7/f'{n}.npy')
assert (L7('frame') == z['frame']).all()
t_all = z['t_capture']-z['t_capture'][0]; Wg = z['T_world_wrist_right']; LJ = z['joints_local_right']
FZ = np.load(A.fingers); assert (FZ['frame'] == z['frame']).all(); QF = FZ['q']; fnames = [str(n) for n in FZ['names']]

# ---- glove wrist -> robot wrist (build_glove_task.py, same code)
tpl = B.load_template(); m = mujoco.MjModel.from_xml_path(str(B.TEMPLATE/'scene.xml')); d = mujoco.MjData(m)
q_base = tpl.r['qpos_ref'][0].copy() if len(tpl.r['qpos_ref'][0]) == m.nq else m.qpos0.copy()
fq = np.array([m.jnt_qposadr[m.joint(j).id] for j in fnames])
kp = np.array([m.site(f'right_baseline_kp_{k}').id for k in range(21)]); wb = m.body('right_wrist').id
d.qpos[:] = q_base; d.qpos[fq] = 0; mujoco.mj_kinematics(m, d); Ws = B.T_(d.xmat[wb].reshape(3, 3), d.xpos[wb].copy())
KR = (d.site_xpos[kp]-Ws[:3, 3])@Ws[:3, :3]
c0, c1 = map(float, A.calib_window.split(':')); ci = np.flatnonzero((t_all >= c0) & (t_all <= c1))
G = LJ[ci][:, [0, 5, 9, 13, 17]].mean(0); Rb = KR[[0, 5, 9, 13, 17]]
Am = nrm(np.r_[Rb[1:]-Rb[0], [Rb[1]-Rb[4]]]); Bm = nrm(np.r_[G[1:]-G[0], [G[1]-G[4]]])
U, _, Vt = np.linalg.svd(Bm.T@Am); R_gr = U@np.diag([1, 1, np.linalg.det(U@Vt)])@Vt; t_gr = G[1:].mean(0)-R_gr@Rb[1:].mean(0)
T_gr = B.T_(R_gr, t_gr); Wr = Wg@T_gr

# ---- pipette (v7 . C), relative to the robot wrist
a = np.radians(A.spin_deg); C = np.eye(4); C[:3, :3] = [[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]; C[2, 3] = A.axial_mm*1e-3
P = L7('T_world_object')@C; conf = L7('confidence').astype(float); Pw = np.linalg.inv(Wr)@P
sig = A.smooth_s*30.
S_all, S2_all, rep_info, per_rep = [], [], [], []
for ri, w_ in enumerate(A.reps.split(',')):
    s0, s1 = map(float, w_.split(':')); sel = np.flatnonzero((t_all >= s0) & (t_all <= s1))
    mv = np.linalg.norm(P[sel, :3, 3]-P[sel[0], :3, 3], axis=1) > A.move_mm*1e-3; k_mv = int(np.argmax(mv))
    t_mv = t_all[sel[k_mv]]; rest_z = float(np.median(P[sel[:max(k_mv, 1)], 2, 3]))
    ix = np.flatnonzero((t_all >= t_mv-A.pre_s) & (t_all <= s1)); t = t_all[ix]-t_all[ix[0]]
    rs = sel[:max(k_mv, 1)]; U_, _, Vt_ = np.linalg.svd(P[rs, :3, :3].mean(0)); T0 = np.eye(4); T0[:3, :3] = U_@Vt_; T0[:3, 3] = P[rs, :3, 3].mean(0)
    if A.pipette == 'rest':
        H = heading(T0[:3, :3]); dR = H.T@P[ix, :3, :3]@T0[:3, :3].T@H
        F = np.c_[QF[ix], (P[ix, :3, 3]-T0[:3, 3])@H, dR[:, :, 2], dR[:, :, 0]]
    else:
        F = np.c_[QF[ix], Pw[ix, :3, 3]+np.array(A.pos_offset_mm)*1e-3, Pw[ix, :3, 2], Pw[ix, :3, 0], P[ix, 2, 3]-rest_z, P[ix, 2, 2]]
    F = gaussian_filter1d(F, sig, axis=0, mode='nearest'); cs = CubicSpline(t, F, axis=0)
    for sp in map(float, A.speeds.split(',')):
        tt = np.arange(0., t[-1]+1e-9, A.dt*sp); X_ = cs(tt)
        zc = nrm(X_[:, 23:26]); xc = nrm(X_[:, 26:29]-(X_[:, 26:29]*zc).sum(1, keepdims=True)*zc); X_[:, 23:26], X_[:, 26:29] = zc, xc
        if A.finger_vel: X_ = np.c_[X_[:, :20], cs(tt, 1)[:, :20]*sp, X_[:, 20:]]   # d q / d t_sim = (d q / d t_demo) x sp
        S_all.append(X_[:-1]); S2_all.append(X_[1:]); per_rep += [ri]*(len(X_)-1)
    rep_info.append({'rep_window_s': [round(float(t_all[ix[0]]), 3), round(float(t_all[ix[-1]]), 3)], 'leaves_rest_s': round(float(t_mv), 3), 'frames_30hz': int(len(ix)),
                     'confidence_1_frac': round(float(conf[ix].mean()), 3), 'lift_max_mm': round(float((P[ix, 2, 3]-rest_z).max()*1e3), 1),
                     'tilt_end_deg': round(float(np.degrees(np.arccos(np.clip(P[ix[-1], 2, 2], -1, 1)))), 1),
                     'pipette_in_wrist_mm_p50': (np.median(Pw[ix, :3, 3], 0)*1e3).round(1).tolist(),
                     'rest_frames': int(len(rs)), 'rest_axis_world': T0[:3, 2].round(3).tolist(), 'world_up_in_rest_frame': T0[2, :3].round(3).tolist()})
S, S2 = np.concatenate(S_all).astype(np.float32), np.concatenate(S2_all).astype(np.float32)
names = fnames+([f+'_vel' for f in fnames] if A.finger_vel else [])+(['pip_dx_h', 'pip_dy_h', 'pip_dz_h', 'pip_drz_x', 'pip_drz_y', 'pip_drz_z', 'pip_drx_x', 'pip_drx_y', 'pip_drx_z'] if A.pipette == 'rest' else
                ['pip_x_w', 'pip_y_w', 'pip_z_w', 'pip_zax_x', 'pip_zax_y', 'pip_zax_z', 'pip_xax_x', 'pip_xax_y', 'pip_xax_z', 'lift', 'cos_tilt'])
rep = {'source': [str(A.bundle), str(A.v7), str(A.fingers)], 'features': names, 'transitions': int(len(S)), 'dt': A.dt, 'speeds': A.speeds, 'smooth_s': A.smooth_s, 'pipette': A.pipette, 'finger_vel': A.finger_vel, 'pos_offset_mm': A.pos_offset_mm if A.pipette == 'wrist' else None,
       'calib_rot_deg': round(float(np.degrees(np.arccos(np.clip((np.trace(R_gr)-1)/2, -1, 1)))), 2), 'calib_t_mm': (t_gr*1e3).round(1).tolist(), 'reps': rep_info}
np.savez_compressed(A.out, s=S, s_next=S2, rep=np.array(per_rep), names=np.array(names), info=json.dumps(rep))
A.out.with_suffix('.json').write_text(json.dumps(rep, indent=1)+'\n'); print(json.dumps(rep, indent=1))
