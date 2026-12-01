"""(11-25, user: "could you use the pipette trajectory as the reference from this folder? ~/Downloads/object_pose_v7/")
object_pose_v7 (per bundle frame: T_world_object in the recording world = the glove bundle's world, x forward / y left / z up; phase REST / HELD /
TRANSITION; confidence) -> a TRACK.npz in tracker/glove_pipette_track.py's format, for tracker/build_glove_task.py.
Object frame: v7's z axis is the pipette axis (tip at z -0.123, plunger end at +0.128 from its tip / plunger end heights) like the sim's
right_object; the sim body frame = v7 frame . C with C = spin --spin-deg about z, then --axial-mm along z. Calibrated (11-25) against the sim
pipette points (right_object + plunger carrier + plunger, right_object at the origin): v7's lowest_height_above_table_mm over 200 confident
frames matched to 1.4 mm rms at spin 262 deg / axial +2 mm (the other minimum, spin 80 deg / 2.2 mm, is the pipette turned over: 170 deg from
the current reference's spin in the hand, 262 is 9 deg from it). Table: horizontal plane z = --table-z (least squares of v7's tip / plunger
end heights, 3.7 mm rms).
phase 0 (rest) until the pipette origin is --move-mm from its window-start pose (the builder's carried phase starts there); rest = the mean
pose of the rest frames (rotation by SVD projection).
   python tracker/v7_to_track.py BUNDLE V7_DIR OUT.npz --t0 11.531 --t1 19.962"""
import argparse, json
from pathlib import Path
import numpy as np

p = argparse.ArgumentParser(); p.add_argument('bundle', type=Path); p.add_argument('v7', type=Path); p.add_argument('out', type=Path)
p.add_argument('--t0', type=float, required=True); p.add_argument('--t1', type=float, required=True)
p.add_argument('--spin-deg', type=float, default=262.); p.add_argument('--axial-mm', type=float, default=2.); p.add_argument('--table-z', type=float, default=-.5588)
p.add_argument('--move-mm', type=float, default=3.)
A = p.parse_args()
z = np.load(A.bundle/'reference_trajectory.npz'); L = lambda n: np.load(A.v7/f'{n}.npy')
assert (L('frame') == z['frame']).all(), 'v7 and the bundle must cover the same frames'
t_all = z['t_capture']-z['t_capture'][0]; idx = np.flatnonzero((t_all >= A.t0) & (t_all <= A.t1)); t = t_all[idx]; fr = z['frame'][idx]
a = np.radians(A.spin_deg); C = np.eye(4); C[:3, :3] = [[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]; C[2, 3] = A.axial_mm*1e-3
P = L('T_world_object')[idx]@C; Wg = z['T_world_wrist_right'][idx]
mv = np.linalg.norm(P[:, :3, 3]-P[0, :3, 3], axis=1) > A.move_mm*1e-3; k_mv = int(np.argmax(mv)) if mv.any() else len(P)
phase = (np.arange(len(P)) >= k_mv).astype(int)
U, _, Vt = np.linalg.svd(P[:max(k_mv, 1), :3, :3].mean(0)); REST = np.eye(4); REST[:3, :3] = U@Vt; REST[:3, 3] = P[:max(k_mv, 1), :3, 3].mean(0)
tn, th = np.array([0., 0., 1.]), A.table_z
conf = L('confidence')[idx].astype(float); Q = np.stack([conf, L('iou')[idx], L('depth_residual_med_mm')[idx]], 1)
tilt = np.degrees(np.arccos(np.clip(P[:, 2, 2], -1, 1)))
rep = {'source': str(A.v7), 'note': str(L('note')), 'window_s': [float(t[0]), float(t[-1])], 'frames': int(len(idx)), 'spin_deg': A.spin_deg, 'axial_mm': A.axial_mm,
       'table_z': th, 'leaves_rest_at_s': float(t[min(k_mv, len(t)-1)]), 'rest_frames': int(k_mv), 'confidence_1_frac': float(conf.mean()),
       'v7_phase_counts': {str(n): int((L('phase')[idx] == i).sum()) for i, n in enumerate(L('phase_names'))},
       'lift_max_mm': float((P[:, 2, 3]-REST[2, 3]).max()*1e3), 'tilt_from_vertical_deg_end': float(tilt[-1])}
np.savez_compressed(A.out, t=t, idx=idx, frame=fr, P_raw=P, P=P, T_wp=np.linalg.inv(Wg)@P, W_glove=Wg, phase=phase, quality=Q, anchors_t=t,
                    table=np.r_[tn, th], rest=REST, scene='object_pose_v7')
A.out.with_suffix('.json').write_text(json.dumps(rep, indent=1)+'\n'); print(json.dumps(rep, indent=1))
