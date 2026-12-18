"""(12-06, user: "20 episodes of rotate motion, 20 episodes of vertical motion, 10 episodes of grasp motion (which includes both grasp and
ungrasp) and 10 episodes of flip motion ... learn a latent space to distinguish these four skills where the skills of same name sitting
close to each other and different skills are separated") Motion series for skills/skill_latent4.py from the HF glove release
(LIDAR-GT/wuji-glove-demo, trajectories only, no images).

Takes (left hand; the pipette stays in the hand for the whole take, the skill repeats from start to end):
  rotate    left_pipette_rotate_{1, 2, 4-20}      (19; no take 3)   pipette upright, spun about its own axis by the fingers
  vertical  left_pipette_vertical_{1, 2, 6-20}    (17; no 3-5)      the hand walks up / down the barrel
  grasp     left_pipette_grasp_1-10               (10)              in-hand ungrasp (open) and grasp (close) cycles
  flip      left_pipette_flip_1-10                (10)              the pipette is turned end over end in the hand
Per frame (world = the take's z-up recording world): fingers q (20 robot targets incl. the 1.3 / 1.5 curl), robot wrist pose + validity.
The wrist is masked (fingers kept) where the release marks it unusable: no world wrist (flip 2 / 8), valid == False, known alignment
failures (rotate 13 / 18 / 20, vertical 9 / 10, ...), frozen or interpolated tracker positions (rotate 20, flip 4-7).
Manual-review intervals are kept (approximate, "weaker alignment"). No object channels by default (the release's object fits have zero
confidence); --object (12-07, user: "could you check the hf again, it should have the pipette pose now" -> relative-motion AMP / FB-CPR) adds
the pipette relative to the robot wrist, oL (n, 4, 4) = T_world_robot_wrist^-1 T_world_object, and its mask om:
  source   12-06 takes: <take>/reconstruction/object_mesh_fit/object_pose.npz (frames 1:1 with left_trajectory; usable = depth_fit_valid and not
           reacquired); vertical 1-2 / rotate 1, 2, 4: --object-v7dp DIR/pipette_pose_v7dp (usable = confidence > 0 and phase HELD). Mesh
           pipette.ply: local z = long axis (+z = plunger, the sim pipette body's convention), centred.
  clean    the long axis is made consistent: up in the world (vertical / rotate / grasp hold the pipette tip-down), flip takes by continuity
           from the first usable frame; glitch frames dropped (one-frame axis turn > 12 deg, or position > 12 mm off its 9-frame median);
           runs shorter than 10 frames dropped; position Gaussian-smoothed and rotation quaternion-smoothed (--obj-smooth-s) inside each run.
  absolute hand-pipette registration is off by 1-5 cm in this release: use oL only through relative motion (oL_{t-k}^-1 oL_t, which a
  constant hand-side error cancels out of).
Smoothed (Gaussian, --smooth-s) and resampled at --dt (default the native 30 Hz) for each --speeds factor.
   python skills/build_skill4_data.py ~/Downloads/wuji-glove-demo_hf_new skills/data/skill4_series.npz
   python -I skills/build_skill4_data.py ~/Downloads/wuji-glove-demo_hf_new skills/data/skill4obj_series_50hz.npz --dt 0.02 --object --object-v7dp ~/Downloads/wuji-glove-demo_hf/pipette_pose_v7dp"""
import argparse, json
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation as Rot

FLIPZ = np.diag([1., -1., -1., 1.])   # 180 deg about the local x axis: the long axis reversed


def inv_T(T):
    Ti = np.zeros_like(T); Ri = np.swapaxes(T[..., :3, :3], -1, -2); Ti[..., :3, :3] = Ri; Ti[..., :3, 3] = -np.einsum('...ij,...j->...i', Ri, T[..., :3, 3]); Ti[..., 3, 3] = 1.
    return Ti


def object_relation(folder, take, kind, frames, W, wv, v7dp, smooth_s, hz=30.):
    """(12-07) pipette in the robot wrist frame per source frame (n, 4, 4) + usable mask (n,), cleaned (see the module docstring); None if no pose"""
    pn = folder/'reconstruction/object_mesh_fit/object_pose.npz'; pv = (v7dp/folder.name/'object_pose_pipette_v7dp.npz') if v7dp else None
    if pn.exists():
        o = np.load(pn, allow_pickle=False); use = np.asarray(o['depth_fit_valid'], bool) & ~np.asarray(o['reacquired'], bool); src = 'mesh_fit'
    elif pv is not None and pv.exists():
        o = np.load(pv, allow_pickle=False); use = (np.asarray(o['confidence']) > 0) & (np.asarray(o['phase']) == list(o['phase_names']).index('HELD')); src = 'v7dp'
    else: return None, None, None
    assert np.array_equal(np.asarray(o['frame']), frames), f'{take}: object frames != trajectory frames'
    O = np.asarray(o['T_world_object'], float).copy(); n = len(O); m = use & wv & np.isfinite(O).all((1, 2))
    if kind == 'flip':   # continuity: the first usable frame up in the world, then no frame-to-frame reversal of the long axis
        prev = None
        for i in np.flatnonzero(m):
            if prev is None:
                if O[i, 2, 2] < 0: O[i] = O[i]@FLIPZ
            elif O[i, :3, 2]@prev < 0: O[i] = O[i]@FLIPZ
            prev = O[i, :3, 2].copy()
    else:
        up = O[:, 2, 2] < 0; O[up] = O[up]@FLIPZ
    D = inv_T(W)@O; p = D[:, :3, 3].copy(); a = D[:, :3, 2]
    pm = median_filter(np.where(m[:, None], p, np.nan_to_num(p)), size=(9, 1), mode='nearest')
    turn = np.r_[0., np.degrees(np.arccos(np.clip((a[1:]*a[:-1]).sum(-1), -1, 1)))]
    glitch = (np.linalg.norm(p-pm, axis=-1) > .012) | (turn > 12.); m &= ~glitch
    out = np.repeat(np.eye(4)[None], n, 0); ok = np.zeros(n, bool); i = 0
    while i < n:   # runs of usable frames
        if not m[i]: i += 1; continue
        j = i
        while j < n and m[j]: j += 1
        if j-i >= 10:
            sg = smooth_s*hz; pp = gaussian_filter1d(p[i:j], sg, axis=0, mode='nearest')
            q = Rot.from_matrix(D[i:j, :3, :3]).as_quat()
            for k in range(1, len(q)):
                if (q[k]*q[k-1]).sum() < 0: q[k] = -q[k]
            q = gaussian_filter1d(q, sg, axis=0, mode='nearest'); q /= np.linalg.norm(q, axis=-1, keepdims=True)
            out[i:j, :3, :3] = Rot.from_quat(q).as_matrix(); out[i:j, :3, 3] = pp; ok[i:j] = True
        i = j
    return out, ok, dict(src=src, usable=round(float(ok.mean()), 3), glitch=int((glitch & use).sum()))

KINDS = ['rotate', 'vertical', 'grasp', 'flip']
TAKES = {'rotate': [1, 2]+list(range(4, 21)), 'vertical': [1, 2]+list(range(6, 21)), 'grasp': list(range(1, 11)), 'flip': list(range(1, 11))}


def orth(a, b):
    a = a/np.linalg.norm(a, axis=-1, keepdims=True); b = b-(a*b).sum(-1, keepdims=True)*a; b = b/np.linalg.norm(b, axis=-1, keepdims=True)
    return np.stack([a, b, np.cross(a, b)], -1)   # columns x, y, z


def main():
    p = argparse.ArgumentParser(); p.add_argument('bundle', type=Path); p.add_argument('out', type=Path)
    p.add_argument('--smooth-s', type=float, default=.05); p.add_argument('--speeds', default='0.8,0.9,1.0,1.1,1.2'); p.add_argument('--dt', type=float, default=1/30)
    p.add_argument('--object', action='store_true', help='(12-07) add the pipette relative to the robot wrist (oL, om); see the docstring')
    p.add_argument('--object-v7dp', type=Path, help='pipette_pose_v7dp folder of the 12-02 release (vertical 1-2, rotate 1, 2, 4)')
    p.add_argument('--obj-smooth-s', type=float, default=.1)
    A = p.parse_args(); seqs = []; info = []
    for kind in KINDS:
        for i in TAKES[kind]:
            tk = f'{kind}_{i}'; folder = f'left_pipette_{tk}'
            h = np.load(A.bundle/folder/'left_trajectory.npz'); f = np.load(A.bundle/folder/'quality_flags.npz')
            t = np.asarray(h['relative_time_s'], float); n = len(t); Q = np.asarray(h['qpos'], float); W = np.asarray(h['T_world_robot_wrist'], float)
            fv = np.asarray(h['finger_valid'], bool) if 'finger_valid' in h.files else np.asarray(h['valid'], bool)
            assert fv.all() and np.isfinite(Q).all(), tk
            bad = ~np.asarray(h['valid'], bool) | ~np.isfinite(W).all((1, 2))
            for k in ('known_alignment_failure', 'tracker_position_frozen', 'tracker_position_interpolated', 'world_wrist_unavailable'):
                if k in f.files: bad |= f[k].astype(bool)
            wv = ~bad
            if wv.any():   # fill masked wrist frames with the nearest valid one so smoothing / splines stay finite
                vi = np.flatnonzero(wv); near = vi[np.abs(np.arange(n)[:, None]-vi[None]).argmin(1)]; Wf = W[near]
            else: Wf = np.repeat(np.eye(4)[None], n, 0)
            F = np.c_[Q, Wf[:, :3, 3], Wf[:, :3, 0], Wf[:, :3, 1]]   # 20 | 3 3 3
            F = gaussian_filter1d(F, A.smooth_s/(1/30), axis=0, mode='nearest'); tt = t-t[0]; cs = CubicSpline(tt, F, axis=0)
            oL = om = oinf = None
            if A.object: oL, om, oinf = object_relation(A.bundle/folder, tk, kind, np.asarray(h['frame']), W, wv, A.object_v7dp, A.obj_smooth_s)
            for sp in map(float, A.speeds.split(',')):
                ts = np.arange(0., tt[-1]+1e-9, A.dt*sp); X = cs(ts)
                wm = np.interp(ts, tt, wv.astype(float)) > .999   # valid only between two valid source frames
                s_ = dict(take=tk, kind=kind, speed=sp, q=X[:, :20].astype(np.float32), wp=X[:, 20:23].astype(np.float32),
                          wR=orth(X[:, 23:26], X[:, 26:29]).astype(np.float32), wm=wm)
                if A.object:   # linear / slerp between the two source frames, usable only if both are
                    L_ = np.repeat(np.eye(4, dtype=np.float32)[None], len(ts), 0); m_ = np.zeros(len(ts), bool)
                    if oL is not None:
                        u = np.interp(ts, tt, np.arange(n, dtype=float)); i0 = np.clip(np.floor(u).astype(int), 0, n-1); i1 = np.clip(i0+1, 0, n-1); w_ = (u-i0)[:, None]
                        m_ = om[i0] & om[i1]; L_[:, :3, 3] = (1-w_)*oL[i0, :3, 3]+w_*oL[i1, :3, 3]
                        q0, q1 = Rot.from_matrix(oL[i0, :3, :3]).as_quat(), Rot.from_matrix(oL[i1, :3, :3]).as_quat(); q1 = np.where(((q0*q1).sum(-1) < 0)[:, None], -q1, q1)
                        qq = (1-w_)*q0+w_*q1; L_[:, :3, :3] = Rot.from_quat(qq/np.linalg.norm(qq, axis=-1, keepdims=True)).as_matrix()
                    s_['oL'] = L_.astype(np.float32); s_['om'] = m_
                seqs.append(s_)
            info.append({'take': tk, 'kind': kind, 'frames_src': n, 'duration_s': round(float(tt[-1]), 1), 'wrist_valid_frac': round(float(wv.mean()), 3), **({'object': oinf} if A.object else {})})
    names = [str(x) for x in np.load(A.bundle/'left_pipette_grasp_1/left_trajectory.npz')['joint_names']]
    A.out.parent.mkdir(parents=True, exist_ok=True); flat = {}
    for k in ('q', 'wp', 'wR', 'wm')+(('oL', 'om') if A.object else ()): flat[k] = np.concatenate([s[k] for s in seqs])
    lens = np.array([len(s['q']) for s in seqs]); flat['starts'] = np.r_[0, np.cumsum(lens)[:-1]]; flat['lens'] = lens
    flat['take'] = np.array([s['take'] for s in seqs]); flat['kind'] = np.array([s['kind'] for s in seqs]); flat['speed'] = np.array([s['speed'] for s in seqs])
    s1 = [s for s in seqs if s['speed'] == 1.]
    rep = {'source': str(A.bundle), 'dt': A.dt, 'speeds': A.speeds, 'smooth_s': A.smooth_s, 'finger_names': names, 'kinds': KINDS, 'takes': info,
           'frames_speed1': {k: int(sum(len(s['q']) for s in s1 if s['kind'] == k)) for k in KINDS},
           'wrist_valid_frac_speed1': {k: round(float(np.mean(np.concatenate([s['wm'] for s in s1 if s['kind'] == k]))), 3) for k in KINDS}}
    if A.object:
        rep.update(object=True, obj_smooth_s=A.obj_smooth_s, object_v7dp=str(A.object_v7dp),
                   object_usable_frac_speed1={k: round(float(np.mean(np.concatenate([s['om'] for s in s1 if s['kind'] == k]))), 3) for k in KINDS})
    np.savez_compressed(A.out, info=json.dumps(rep), **flat); A.out.with_suffix('.json').write_text(json.dumps(rep, indent=1)+'\n')
    print(json.dumps({k: v for k, v in rep.items() if k != 'takes'}, indent=1)); print('sequences', len(seqs), '->', A.out)


if __name__ == '__main__':
    main()
