"""(11-24, user: "could we directly map the glove to wuji hand joint angles through wuji-sdk rather than going through human hand angle")
The 20 Wuji Hand 2 joint angles per frame of a glove bundle from Wuji's own retargeter: wuji_sdk.RetargetSession (HandModel.WujiHand2,
builtin tuning config) on the recorded SDK hand skeleton (aligned_observations.npz glove_keypoints_<side>, 21 MediaPipe-order points in the
SDK wrist frame, exactly what the live teleop feeds it: Dexmate/wuji_teleop retarget.py).
RetargetSession keeps a warm start and a low-pass filter (lp_alpha 0.2, tuned for the live glove rate). The bundle has the skeleton at
30 Hz only, where one step per frame lags (mean 3 deg, max 52 deg vs converged on right_pippite_1) and the thumb converges slowly
(its MCP keypoint is skipped in the loss), so every frame is stepped --rep times (warm start carried from the previous frame):
right_pippite_1 rep 300 vs 600: <= 2.9 deg in the p01 window, thumb only.
Output q is in firmware order (finger-major thumb..pinky x joint1..4) = r_thumb_cmc_flex, r_thumb_cmc_abd, r_thumb_mcp, r_thumb_ip,
r_index_finger_mcp_flex, _mcp_abd, _pip, _dip, ... r_pinky_dip (the sim model's order, same joint ranges / axes as hand2_beta1).
Runs in the env that has wuji_sdk (here: ~/miniconda3/envs/wuji):
   ~/miniconda3/envs/wuji/bin/python -I tracker/glove_sdk_retarget.py BUNDLE OUT.npz [--side right] [--rep 600] [--check]
Then: build_glove_task.py BUNDLE TRACK.npz tasks/task_<name> --hand-gt --fingers-npz OUT.npz ..."""
import argparse, time
import numpy as np
import wuji_sdk as S

p = argparse.ArgumentParser(); p.add_argument('bundle'); p.add_argument('out'); p.add_argument('--side', default='right')
p.add_argument('--rep', type=int, default=600); p.add_argument('--check', action='store_true', help='also run 2x rep and one step per frame, report the differences')
a = p.parse_args()
o = np.load(a.bundle+'/aligned_observations.npz'); z = np.load(a.bundle+'/reference_trajectory.npz')
K = o[f'glove_keypoints_{a.side}'].astype(np.float32); N = len(K)
NAMES = [f'{a.side[0]}_{n}' for n in ('thumb_cmc_flex', 'thumb_cmc_abd', 'thumb_mcp', 'thumb_ip')] + \
        [f'{a.side[0]}_{f}_{j}' for f in ('index_finger', 'middle_finger', 'ring_finger', 'pinky') for j in ('mcp_flex', 'mcp_abd', 'pip', 'dip')]


def run(rep):
    s = S.RetargetSession.for_hand(S.HandModel.WujiHand2, S.Handedness.Right if a.side == 'right' else S.Handedness.Left)
    out = np.zeros((N, 20), np.float32); last = np.zeros(N, np.float32)
    for i in range(N):
        for r in range(rep):
            q_ = q if r else None; q = s.step(K[i])
        out[i] = q; last[i] = np.abs(q-q_).max() if rep > 1 else 0.
    return out, last


t0 = time.time(); q, last = run(a.rep)
info = {'rep': a.rep, 'last_step_change_deg_max': round(float(np.degrees(last.max())), 4), 'seconds': round(time.time()-t0, 1)}
if a.check:
    q2, _ = run(2*a.rep); q1, _ = run(1)
    info.update({f'rep_{a.rep}_vs_{2*a.rep}_deg_max': round(float(np.degrees(np.abs(q-q2).max())), 2),
                 'one_step_per_frame_vs_converged_deg_mean_max': [round(float(np.degrees(np.abs(q-q1)).mean()), 2), round(float(np.degrees(np.abs(q-q1)).max()), 1)]})
print(N, 'frames', info)
np.savez_compressed(a.out, q=q, names=np.array(NAMES), frame=z['frame'], t_capture=z['t_capture'], glove_source_time=o[f'glove_source_time_{a.side}'],
                    info=str(info), sdk_version=str(getattr(S, '__version__', '')), source=f'wuji_sdk.RetargetSession WujiHand2 {a.side}, glove_keypoints_{a.side}')
