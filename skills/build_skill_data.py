"""(12-03, user: "learn a latent space to involve all the skills in this dataset, and based on that do spectral steering given a random
initial grip on the pipette and reach the final holding pose of v15") Step 1: per-take 50 Hz motion series from the HF glove release
(LIDAR-GT/wuji-glove-demo, downloaded without images) for the spectral skill model (skills/spectral_skills.py).

Takes (left hand only; the robot uses the physical left hand):
  pipette   left_pipette_{pickup 1-16, rotate 1/2/4, vertical 1/2}: hand + pipette pose (pipette_pose_v7dp, object channels valid where
            confidence == 1; the sim pipette frame = T_world_object . T_SIM_PLY^-1, long axis = +z toward the button)
  rack      left_pipette_rack_pickup_1-5: hand only (no object pose yet; calibration-based wrist, every frame flagged for review)
  twist     cap_twist_1-10: left hand only (another object; bimanual take, the right hand is not used)
Per frame (world = the take's z-up recording world): fingers q (20, robot targets incl. the 1.3 / 1.5 curl), wrist pose (robot wrist
frame), pipette pose + validity. Smoothed (Gaussian, --smooth-s) on the 30 Hz series and resampled at 50 Hz for each --speeds factor.
Rotations are smoothed / interpolated as their first two columns and re-orthonormalised.
   python skills/build_skill_data.py ~/Downloads/wuji-glove-demo_hf skills/data/skill_series.npz"""
import argparse, json
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d, binary_erosion
from scipy.interpolate import CubicSpline

T_SIM_PLY = np.array([[0., -1, 0, 0], [1, 0, 0, 0], [0, 0, 1, .0055], [0, 0, 0, 1]])   # = tracker/amp_demo_hf.py (ply -> sim pipette body)
PIP = [f'pickup_{i}' for i in range(1, 17)]+['rotate_1', 'rotate_2', 'rotate_4', 'vertical_1', 'vertical_2']
RACK = [f'rack_pickup_{i}' for i in range(1, 6)]; TWIST = [f'cap_twist_{i}' for i in range(1, 11)]
# README / pipette_pose_v7dp doubtful spans (s): hand pose not usable (tracker frozen / poor wrist alignment) -> the take is cut there
CUT = {'pickup_12': [(1.7, 4.5)], 'pickup_13': [(11.0, 14.5)], 'pickup_16': [(9.5, 14.5)], 'rotate_4': [(21.3, 22.5)]}


def orth(a, b):
    a = a/np.linalg.norm(a, axis=-1, keepdims=True); b = b-(a*b).sum(-1, keepdims=True)*a; b = b/np.linalg.norm(b, axis=-1, keepdims=True)
    return np.stack([a, b, np.cross(a, b)], -1)   # columns x, y, z


def main():
    p = argparse.ArgumentParser(); p.add_argument('bundle', type=Path); p.add_argument('out', type=Path)
    p.add_argument('--smooth-s', type=float, default=.05); p.add_argument('--speeds', default='0.8,0.9,1.0,1.1,1.2'); p.add_argument('--dt', type=float, default=.02)
    p.add_argument('--min-seg-s', type=float, default=1.5); p.add_argument('--obj-erode', type=int, default=2, help='30 Hz frames dropped at each edge of a valid pipette span')
    A = p.parse_args(); seqs = []; info = []
    for tk in PIP+RACK+TWIST:
        kind = 'pickup' if tk.startswith('pickup') else tk.split('_')[0] if not tk.startswith('cap') else 'twist'
        folder = f'left_pipette_{tk}' if not tk.startswith('cap') else tk
        h = np.load(A.bundle/folder/'left_trajectory.npz'); t = np.asarray(h['relative_time_s'], float); n = len(t)
        Q = np.asarray(h['qpos'], float); W = np.asarray(h['T_world_robot_wrist'], float); hv = np.asarray(h['valid'], bool)
        P = np.full((n, 4, 4), np.nan); ov = np.zeros(n, bool)
        if kind in ('pickup', 'rotate', 'vertical'):
            pz = np.load(A.bundle/f'pipette_pose_v7dp/{folder}/object_pose_pipette_v7dp.npz'); assert np.array_equal(h['frame'], pz['frame']), tk
            P = pz['T_world_object']@np.linalg.inv(T_SIM_PLY); ov = (pz['confidence'] == 1) & np.isfinite(P).all((1, 2))
            if A.obj_erode: ov = binary_erosion(ov, iterations=A.obj_erode, border_value=0)
        keep = hv.copy()
        for a, b in CUT.get(tk, []): keep &= ~((t >= a) & (t <= b))
        ix = np.flatnonzero(keep); pieces = np.split(ix, np.flatnonzero(np.diff(ix) > 1)+1)
        for pc in pieces:
            if len(pc) < 4 or t[pc[-1]]-t[pc[0]] < A.min_seg_s: continue
            tt = t[pc]-t[pc[0]]; o = ov[pc]
            Po = P[pc].copy()
            if o.any():   # fill invalid pipette frames with the nearest valid one (masked anyway) so smoothing / splines stay finite
                vi = np.flatnonzero(o); near = vi[np.abs(np.arange(len(pc))[:, None]-vi[None]).argmin(1)]; Po = Po[near]
            else: Po = np.repeat(np.eye(4)[None], len(pc), 0)
            F = np.c_[Q[pc], W[pc, :3, 3], W[pc, :3, 0], W[pc, :3, 1], Po[:, :3, 3], Po[:, :3, 0], Po[:, :3, 1]]   # 20 | 3 3 3 | 3 3 3
            F = gaussian_filter1d(F, A.smooth_s*30., axis=0, mode='nearest'); cs = CubicSpline(tt, F, axis=0)
            for sp in map(float, A.speeds.split(',')):
                ts = np.arange(0., tt[-1]+1e-9, A.dt*sp); X = cs(ts)
                om = np.interp(ts, tt, o.astype(float)) > .999   # valid only between two valid 30 Hz frames
                seqs.append(dict(take=tk, kind=kind, speed=sp, q=X[:, :20].astype(np.float32),
                                 wp=X[:, 20:23].astype(np.float32), wR=orth(X[:, 23:26], X[:, 26:29]).astype(np.float32),
                                 op=X[:, 29:32].astype(np.float32), oR=orth(X[:, 32:35], X[:, 35:38]).astype(np.float32), om=om))
            info.append({'take': tk, 'kind': kind, 'span_s': [round(float(t[pc[0]]), 2), round(float(t[pc[-1]]), 2)], 'frames_30hz': int(len(pc)),
                         'obj_valid_frac': round(float(o.mean()), 3)})
    names = [str(x) for x in np.load(A.bundle/'left_pipette_pickup_1/left_trajectory.npz')['joint_names']]
    A.out.parent.mkdir(parents=True, exist_ok=True)
    flat = {}
    for k in ('q', 'wp', 'wR', 'op', 'oR', 'om'): flat[k] = np.concatenate([s[k] for s in seqs])
    lens = np.array([len(s['q']) for s in seqs]); flat['starts'] = np.r_[0, np.cumsum(lens)[:-1]]; flat['lens'] = lens
    flat['take'] = np.array([s['take'] for s in seqs]); flat['kind'] = np.array([s['kind'] for s in seqs]); flat['speed'] = np.array([s['speed'] for s in seqs])
    rep = {'source': str(A.bundle), 'dt': A.dt, 'speeds': A.speeds, 'smooth_s': A.smooth_s, 'finger_names': names, 'T_sim_ply': T_SIM_PLY.tolist(), 'pieces': info,
           'frames_50hz_speed1': {k: int(sum(len(s['q']) for s in seqs if s['kind'] == k and s['speed'] == 1.)) for k in ('pickup', 'rotate', 'vertical', 'rack', 'twist')},
           'obj_frames_50hz_speed1': int(sum(s['om'].sum() for s in seqs if s['speed'] == 1.))}
    np.savez_compressed(A.out, info=json.dumps(rep), **flat); A.out.with_suffix('.json').write_text(json.dumps(rep, indent=1)+'\n')
    print(json.dumps({k: v for k, v in rep.items() if k != 'pieces'}, indent=1)); print('sequences', len(seqs), '->', A.out)


if __name__ == '__main__':
    main()
