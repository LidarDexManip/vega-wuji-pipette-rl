"""(12-01, user: "I collected more human demonstration data (huggingface LIDAR-GT/wuji-glove-demo) ... train a better AMP with more diverse
style like pickup, rotation, and vertical translation movement", same setup as kin_p01L4agMCEAJsctR) AMP demonstration transitions from the
21 left-hand takes of the HF release (16 pickup, rotate 1/2/4, vertical 1/2), in the SAME feature layout as tracker/amp_demo_left.py --wrist
(amp_demo_left_restvw.npz: 20 fingers | 20 finger velocities | rest block 9 | wrist block 9), so a config only swaps amp.demo.
Bundle layout (one folder, the HF repo without images): <take>/left_trajectory.npz (qpos, T_world_robot_wrist, valid),
pipette_pose_v7dp/<take>/object_pose_pipette_v7dp.npz (T_world_object, phase, ...). Pickups 1-10 are the same data as amp_demo_left.py's.
What the new takes are (pipette_pose_v7dp/README.md + the curves in the 12-01 survey):
  rotate    picked up, then held upright (tilt 10-40 deg) for 15-30 s while the fingers turn the pipette about its own axis (cumulative
            spin 500-900 deg on rotate 1/2; rotate 4 oscillates and its roll is not usable). AMP sees no roll (pip_drx is not in the
            features), so what it learns from them is the finger-gaiting motion and the upright hold.
  vertical  picked up, then the hand walks up / down the barrel (wrist along the pipette axis -110 -> 0 mm, then +-40 mm oscillations) with
            the wrist height nearly fixed = in-hand vertical translation (the same kind of motion as the v15 regrasp up the barrel).
Window per take: --pre-s before the pipette leaves its rest (3 mm) to END: the first true plunger press minus 0.1 s (END table), the
put-down (lift back under 60 % of its max) minus 0.3 s, or the take end. Rotate / vertical have no presses (their press intervals are
false detections) and no put-down: to the end. Spans in CUT (README "not usable") are removed, splitting the window; pieces < --min-seg-s
are dropped. Takes without a REST segment before the grasp use the mean of their first --pseudo-rest-s as the rest pose (rotate 4, pickups
11 / 15 / 16: the pipette lies on the table but the hand already touches it at frame 0, 16-39 mm xy drift in the first second -> their
rest-relative xy is good to ~2-3 cm); pickup 14 is left out (no REST anywhere, its start pose jumps 5 cm in height; roll not validated).
Smoothed (Gaussian --smooth-s on the 30 Hz series, rotation columns re-orthonormalised), resampled at 50 Hz for every time scale in --speeds.
   python tracker/amp_demo_hf.py ~/Downloads/wuji-glove-demo_hf tracker/left_data/amp_demo_hf21_restvw.npz"""
import argparse, json
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import CubicSpline

T_SIM_PLY = np.array([[0., -1, 0, 0], [1, 0, 0, 0], [0, 0, 1, .0055], [0, 0, 0, 1]])   # = build_left_demo_task.T_SIM_PLY
# first true press - 0.1 s (pipette_pose_v7dp/README.md plunger table; 1-10 as in amp_demo_left.py). 11, 12, 15: no press confirmed by eye;
# 13: presses not recovered -> before the listed (unreal) interval, as take 6; 16: partly recovered, first interval 6.1 s.
END = {'pickup_1': None, 'pickup_2': None, 'pickup_3': None, 'pickup_4': 11.7, 'pickup_5': 9.3, 'pickup_6': 9.8, 'pickup_7': 8.6, 'pickup_8': 10.0,
       'pickup_9': 11.8, 'pickup_10': 10.5, 'pickup_11': None, 'pickup_12': None, 'pickup_13': 6.9, 'pickup_15': None, 'pickup_16': 6.0}
CUT = {'pickup_12': [(1.7, 4.5)], 'pickup_13': [(11.0, 14.5)], 'pickup_16': [(9.5, 14.5)]}   # README verdicts: pose not usable there
TAKES = [f'pickup_{i}' for i in range(1, 17) if i != 14]+['rotate_1', 'rotate_2', 'rotate_4', 'vertical_1', 'vertical_2']

p = argparse.ArgumentParser(); p.add_argument('bundle', type=Path); p.add_argument('out', type=Path)
p.add_argument('--takes', default=','.join(TAKES)); p.add_argument('--pre-s', type=float, default=.4); p.add_argument('--move-mm', type=float, default=3.)
p.add_argument('--min-seg-s', type=float, default=1.); p.add_argument('--pseudo-rest-s', type=float, default=.3)
p.add_argument('--smooth-s', type=float, default=.05); p.add_argument('--speeds', default='0.8,0.9,1.0,1.1,1.2'); p.add_argument('--dt', type=float, default=.02)
A = p.parse_args()
nrm = lambda v: v/np.linalg.norm(v, axis=-1, keepdims=True)


def heading(R0):
    h = nrm(np.r_[R0[:2, 2], 0.]); return np.c_[h, np.cross([0., 0., 1.], h), [0., 0., 1.]]


S_all, S2_all, info, per = [], [], [], []; fnames = None
for tk in A.takes.split(','):
    h = np.load(A.bundle/f'left_pipette_{tk}/left_trajectory.npz'); pz = np.load(A.bundle/f'pipette_pose_v7dp/left_pipette_{tk}/object_pose_pipette_v7dp.npz')
    assert np.array_equal(h['frame'], pz['frame']), tk
    names = [str(n) for n in h['joint_names']]; fn = ['r_'+n[2:] for n in names]; fnames = fnames or fn; assert fn == fnames
    t_all = pz['elapsed_s']; P = pz['T_world_object']@np.linalg.inv(T_SIM_PLY); Q = np.asarray(h['qpos'], float); nm = list(pz['phase_names'])
    REST, HELD = nm.index('REST'), nm.index('HELD'); ph = pz['phase']
    rest = np.flatnonzero(ph == REST); r0 = rest[rest < np.argmax(ph == HELD)] if (ph == HELD).any() else rest; rest_src = 'REST'
    if not len(r0): r0 = np.flatnonzero(t_all < t_all[0]+A.pseudo_rest_s); rest_src = f'first {A.pseudo_rest_s} s'   # no REST before the grasp (only the put-down)
    mv = np.linalg.norm(P[:, :3, 3]-P[r0[0], :3, 3], axis=1) > A.move_mm*1e-3; mv[:r0[-1]] = False; k_mv = int(np.argmax(mv)); t_mv = float(t_all[k_mv])
    lift = P[:, 2, 3]-np.median(P[r0, 2, 3]); kpk = int(np.argmax(lift)); after = np.flatnonzero((np.arange(len(t_all)) > kpk) & (lift < .6*lift.max()))
    t_put = float(t_all[after[0]])-.3 if len(after) and tk.startswith('pickup') else None
    t_end = min([x for x in (END.get(tk), t_put, float(t_all[-1])) if x is not None])
    U_, _, Vt_ = np.linalg.svd(P[r0, :3, :3].mean(0)); T0 = np.eye(4); T0[:3, :3] = U_@Vt_; T0[:3, 3] = P[r0, :3, 3].mean(0)
    H = heading(T0[:3, :3]); keep = (t_all >= t_mv-A.pre_s) & (t_all <= t_end)
    for a, b in CUT.get(tk, []): keep &= ~((t_all >= a) & (t_all <= b))
    ix_all = np.flatnonzero(keep); pieces = np.split(ix_all, np.flatnonzero(np.diff(ix_all) > 1)+1); used = []
    for ix in pieces:
        if len(ix) < 2 or t_all[ix[-1]]-t_all[ix[0]] < A.min_seg_s: continue
        assert bool(np.asarray(h['valid'])[ix].all()), f'{tk}: invalid hand frames in the AMP window'
        t = t_all[ix]-t_all[ix[0]]; dR = H.T@P[ix, :3, :3]@T0[:3, :3].T@H
        Lw = np.linalg.inv(h['T_world_robot_wrist'][ix])@P[ix]
        F = np.c_[Q[ix], (P[ix, :3, 3]-T0[:3, 3])@H, dR[:, :, 2], dR[:, :, 0], Lw[:, :3, 3], Lw[:, :3, 2], Lw[:, :3, 0]]
        F = gaussian_filter1d(F, A.smooth_s*30., axis=0, mode='nearest'); cs = CubicSpline(t, F, axis=0)
        for sp in map(float, A.speeds.split(',')):
            tt = np.arange(0., t[-1]+1e-9, A.dt*sp); X_ = cs(tt)
            for c in (23, 32):   # z / x columns of the rest block and of the wrist block
                zc = nrm(X_[:, c:c+3]); xc = nrm(X_[:, c+3:c+6]-(X_[:, c+3:c+6]*zc).sum(1, keepdims=True)*zc); X_[:, c:c+3], X_[:, c+3:c+6] = zc, xc
            X_ = np.c_[X_[:, :20], cs(tt, 1)[:, :20]*sp, X_[:, 20:]]
            S_all.append(X_[:-1]); S2_all.append(X_[1:]); per += [tk]*(len(X_)-1)
        used.append([round(float(t_all[ix[0]]), 2), round(float(t_all[ix[-1]]), 2)])
    ixu = np.concatenate([pc for pc in pieces if len(pc) >= 2 and t_all[pc[-1]]-t_all[pc[0]] >= A.min_seg_s])
    info.append({'take': tk, 'kind': tk.split('_')[0], 'windows_s': used, 'leaves_rest_s': round(t_mv, 3), 'rest': rest_src,
                 'end_rule': 'press' if t_end == END.get(tk) else 'put-down' if t_end == t_put else 'take end', 'frames_30hz': int(len(ixu)),
                 'confidence_1_frac': round(float(pz['confidence'][ixu].mean()), 3), 'lift_max_mm': round(float(lift[ixu].max()*1e3), 1),
                 'tilt_end_deg': round(float(np.degrees(np.arccos(np.clip(P[ixu[-1], 2, 2], -1, 1)))), 1)})
    print(json.dumps(info[-1]), flush=True)
S, S2 = np.concatenate(S_all).astype(np.float32), np.concatenate(S2_all).astype(np.float32)
names = fnames+[f+'_vel' for f in fnames]+['pip_dx_h', 'pip_dy_h', 'pip_dz_h', 'pip_drz_x', 'pip_drz_y', 'pip_drz_z', 'pip_drx_x', 'pip_drx_y', 'pip_drx_z',
                                           'pip_x_w', 'pip_y_w', 'pip_z_w', 'pip_zax_x', 'pip_zax_y', 'pip_zax_z', 'pip_xax_x', 'pip_xax_y', 'pip_xax_z']
per = np.array(per); kinds = {k: int(sum(1 for x in per if x.startswith(k))) for k in ('pickup', 'rotate', 'vertical')}
rep = {'source': str(A.bundle), 'features': names, 'transitions': int(len(S)), 'per_kind': kinds, 'dt': A.dt, 'speeds': A.speeds, 'smooth_s': A.smooth_s,
       'pipette': 'rest+wrist', 'finger_vel': True, 'T_sim_ply': T_SIM_PLY.tolist(), 'takes': info}
A.out.parent.mkdir(parents=True, exist_ok=True)
np.savez_compressed(A.out, s=S, s_next=S2, rep=per, names=np.array(names), info=json.dumps(rep))
A.out.with_suffix('.json').write_text(json.dumps(rep, indent=1)+'\n'); print('transitions', len(S), kinds, 'features', len(names), '->', A.out)
