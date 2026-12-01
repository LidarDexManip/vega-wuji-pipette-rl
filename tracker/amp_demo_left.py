"""(11-26, user: "use ... pickup_1-10_pipette_pose_v7dp (pipette pose) and pickup_robot_trajectories_1-10_curl_1p3_thumb_1p5_data (hand finger
joint pose) as the amp reference (10 episodes in total)"; left hand) AMP demonstration transitions from the ten left-hand pickup takes, in
the same feature layout as tracker/amp_demo_v7.py --pipette rest --finger-vel (amp_demo_v7_restv.npz, tracker/amp.py):
  fingers   the take's 20 robot finger targets (l_X), stored under the RELABELLED scene names r_X (tasks/task_kin_noprior_press_lr: the
            scene's right_* / r_* = the physical LEFT hand, tracker/make_lr_template.py), + their velocities (sim time)
  pipette   v7dp T_world_object in the sim body frame (build_left_demo_task.T_SIM_PLY) relative to its rest pose: H^T (p - p0) and the z / x
            columns of H^T R R0^T H (H = gravity-aligned heading frame of the rest pose; the recording world is z up)
  wrist     (--wrist; 11-27, user: "pipette are all too high in the relative position compared to hand" -> picked: AMP also sees the
            pipette position relative to the hand) the 'wrist' block of tracker/amp.py: pipette origin in the robot wrist frame (T_world_robot_wrist
            = the model's wrist body, the scene's right_wrist) and its z / x axes in that frame, appended after the rest block.
Window per take: --pre-s before the pipette leaves its rest (3 mm) to END below: before the first TRUE plunger press (the bundle README's
per-take press table) or before the put-down, whichever is first. Presses / put-downs are not in the reference either (it is cut before the
press); takes whose presses were not recovered (6) end before the listed (unreal) interval.
Smoothed (Gaussian --smooth-s on the 30 Hz series, rotation columns re-orthonormalised), resampled at the policy's 50 Hz for every time
scale in --speeds: transitions (s_t, s_t+1).
   python tracker/amp_demo_left.py HAND_BUNDLE PIPETTE_BUNDLE tracker/left_data/amp_demo_left_restv.npz"""
import argparse, json
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import CubicSpline

T_SIM_PLY = np.array([[0., -1, 0, 0], [1, 0, 0, 0], [0, 0, 1, .0055], [0, 0, 0, 1]])   # = build_left_demo_task.T_SIM_PLY
# END (take s): first true press (README: "5 两段按压都对上", "4、8 按压段对上 (4: 6.2-6.7 / 15.5-16.0 false)", "7、10 部分恢复", "9 3.5-6.1 是误报",
# "6 没有恢复出来 (9.93-10.27 不是真的按压)", "1、2、3 录像里没有按压") minus 0.1 s, or the put-down (lift back under 60 % of its max) minus 0.3 s
END = {1: None, 2: None, 3: None, 4: 11.7, 5: 9.3, 6: 9.8, 7: 8.6, 8: 10.0, 9: 11.8, 10: 10.5}

p = argparse.ArgumentParser(); p.add_argument('hand', type=Path); p.add_argument('pipette', type=Path); p.add_argument('out', type=Path)
p.add_argument('--takes', default='1,2,3,4,5,6,7,8,9,10'); p.add_argument('--pre-s', type=float, default=.4); p.add_argument('--move-mm', type=float, default=3.)
p.add_argument('--wrist', action='store_true', help='(11-27) append the wrist block (pipette pose in the wrist frame)');
p.add_argument('--smooth-s', type=float, default=.05); p.add_argument('--speeds', default='0.8,0.9,1.0,1.1,1.2'); p.add_argument('--dt', type=float, default=.02)
A = p.parse_args()
nrm = lambda v: v/np.linalg.norm(v, axis=-1, keepdims=True)


def heading(R0):
    h = nrm(np.r_[R0[:2, 2], 0.]); return np.c_[h, np.cross([0., 0., 1.], h), [0., 0., 1.]]


S_all, S2_all, info, per = [], [], [], []; fnames = None
for ti in map(int, A.takes.split(',')):
    h = np.load(A.hand/f'left_pipette_pickup_{ti}/left_trajectory.npz'); pz = np.load(A.pipette/f'left_pipette_pickup_{ti}/object_pose_pipette_v7dp.npz')
    assert np.array_equal(h['frame'], pz['frame'])
    names = [str(n) for n in h['joint_names']]; fn = ['r_'+n[2:] for n in names]; fnames = fnames or fn; assert fn == fnames
    t_all = pz['elapsed_s']; P = pz['T_world_object']@np.linalg.inv(T_SIM_PLY); Q = np.asarray(h['qpos'], float)
    rest = np.flatnonzero(pz['phase'] == 0); r0 = rest[rest < np.argmax(pz['phase'] == 1)] if (pz['phase'] == 1).any() else rest
    if not len(r0): r0 = rest[:1]
    mv = np.linalg.norm(P[:, :3, 3]-P[r0[0], :3, 3], axis=1) > A.move_mm*1e-3; mv[:r0[-1]] = False; k_mv = int(np.argmax(mv)); t_mv = float(t_all[k_mv])
    lift = P[:, 2, 3]-np.median(P[r0, 2, 3]); kpk = int(np.argmax(lift)); after = np.flatnonzero((np.arange(len(t_all)) > kpk) & (lift < .6*lift.max()))
    t_put = float(t_all[after[0]])-.3 if len(after) else None
    t_end = min([x for x in (END[ti], t_put, float(t_all[-1])) if x is not None])
    U_, _, Vt_ = np.linalg.svd(P[r0, :3, :3].mean(0)); T0 = np.eye(4); T0[:3, :3] = U_@Vt_; T0[:3, 3] = P[r0, :3, 3].mean(0)
    ix = np.flatnonzero((t_all >= t_mv-A.pre_s) & (t_all <= t_end)); t = t_all[ix]-t_all[ix[0]]
    H = heading(T0[:3, :3]); dR = H.T@P[ix, :3, :3]@T0[:3, :3].T@H
    F = np.c_[Q[ix], (P[ix, :3, 3]-T0[:3, 3])@H, dR[:, :, 2], dR[:, :, 0]]
    if A.wrist:   # (11-27) pipette in the wrist frame; the hand frames of the window must be valid
        assert bool(np.asarray(h['valid'])[ix].all()), f'take {ti}: invalid hand frames in the AMP window'
        Lw = np.linalg.inv(h['T_world_robot_wrist'][ix])@P[ix]; F = np.c_[F, Lw[:, :3, 3], Lw[:, :3, 2], Lw[:, :3, 0]]
    F = gaussian_filter1d(F, A.smooth_s*30., axis=0, mode='nearest'); cs = CubicSpline(t, F, axis=0)
    for sp in map(float, A.speeds.split(',')):
        tt = np.arange(0., t[-1]+1e-9, A.dt*sp); X_ = cs(tt)
        zc = nrm(X_[:, 23:26]); xc = nrm(X_[:, 26:29]-(X_[:, 26:29]*zc).sum(1, keepdims=True)*zc); X_[:, 23:26], X_[:, 26:29] = zc, xc
        if A.wrist: zc = nrm(X_[:, 32:35]); xc = nrm(X_[:, 35:38]-(X_[:, 35:38]*zc).sum(1, keepdims=True)*zc); X_[:, 32:35], X_[:, 35:38] = zc, xc
        X_ = np.c_[X_[:, :20], cs(tt, 1)[:, :20]*sp, X_[:, 20:]]
        S_all.append(X_[:-1]); S2_all.append(X_[1:]); per += [ti]*(len(X_)-1)
    info.append({'take': ti, 'window_s': [round(float(t_all[ix[0]]), 3), round(float(t_all[ix[-1]]), 3)], 'leaves_rest_s': round(t_mv, 3), 'end_rule': 'press' if t_end == END[ti] else 'put-down' if t_end == t_put else 'take end',
                 'frames_30hz': int(len(ix)), 'confidence_1_frac': round(float(pz['confidence'][ix].mean()), 3), 'lift_max_mm': round(float(lift[ix].max()*1e3), 1),
                 'tilt_end_deg': round(float(np.degrees(np.arccos(np.clip(P[ix[-1], 2, 2], -1, 1)))), 1), 'rest_frames': int(len(r0))})
    print(json.dumps(info[-1]), flush=True)
S, S2 = np.concatenate(S_all).astype(np.float32), np.concatenate(S2_all).astype(np.float32)
names = fnames+[f+'_vel' for f in fnames]+['pip_dx_h', 'pip_dy_h', 'pip_dz_h', 'pip_drz_x', 'pip_drz_y', 'pip_drz_z', 'pip_drx_x', 'pip_drx_y', 'pip_drx_z']
if A.wrist: names += ['pip_x_w', 'pip_y_w', 'pip_z_w', 'pip_zax_x', 'pip_zax_y', 'pip_zax_z', 'pip_xax_x', 'pip_xax_y', 'pip_xax_z']   # = tracker/amp.py BLOCKS['wrist']
rep = {'source': [str(A.hand), str(A.pipette)], 'features': names, 'transitions': int(len(S)), 'dt': A.dt, 'speeds': A.speeds, 'smooth_s': A.smooth_s, 'pipette': 'rest+wrist' if A.wrist else 'rest', 'finger_vel': True,
       'T_sim_ply': T_SIM_PLY.tolist(), 'takes': info}
A.out.parent.mkdir(parents=True, exist_ok=True)
np.savez_compressed(A.out, s=S, s_next=S2, rep=np.array(per), names=np.array(names), info=json.dumps(rep))
A.out.with_suffix('.json').write_text(json.dumps(rep, indent=1)+'\n'); print('transitions', len(S), 'features', len(names), '->', A.out)
