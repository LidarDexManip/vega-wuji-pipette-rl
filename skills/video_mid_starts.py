"""(12-19, user: "add 3 starts from the middle of the reference to takes 10-15, so that the policy practises the later part directly")
Append members that START IN THE MIDDLE of their reference to a reference family (skills/video_family.py: PREFIX_{ref,start,goal,vol}.npz).
A new member of clip g at frame k0: start state = the reference's own pose at k0 (arm, fingers, pipette relation) and its command; reference = that
frame held for --hold-s (the same still lead-in every clip has), then the clip's frames k0 .. end and its final hold; goal, class and contact-volume
target = clip g's. The wrist motion Wd is re-expressed relative to the wrist at k0. The original members stay as they are, in the same order.
  .venv-rl-head/bin/python -I skills/video_mid_starts.py skills/data/video_h136b skills/data/video_h136c \\
     --task tasks/task_p01L4vtecG_left_take4_onilab_rl --at "116:69,102,129;117:57,77,104"        (clip index : reference frames at 50 Hz)
(12-20) --repeat "122-135": append exact copies of these members instead (clips are drawn uniformly within their class: a copy doubles the share)"""
import argparse, json
from pathlib import Path
import mujoco, numpy as np
from scipy.spatial.transform import Rotation as Rot


def main():
    p = argparse.ArgumentParser(); p.add_argument('src'); p.add_argument('out'); p.add_argument('--task', type=Path, required=True); p.add_argument('--at', default=''); p.add_argument('--repeat', default='')
    p.add_argument('--hold-s', type=float, default=.5); a = p.parse_args(); H = int(round(a.hold_s*50))
    R, S, G, V = [dict(np.load(f'{a.src}_{k}.npz', allow_pickle=True)) for k in ('ref', 'start', 'goal', 'vol')]
    nG, T = R['cmd'].shape[:2]; assert bool(a.at) != bool(a.repeat), 'give --at or --repeat'
    if a.repeat:
        sel = np.array([g for c in a.repeat.split(',') for g in range(int(c.split('-')[0]), int(c.split('-')[-1])+1)]); M = json.loads(str(R['meta'])); N = len(sel)
        for X in (R, S, G, V):
            for k in X:
                if X[k].shape[:1] == (nG,): X[k] = np.concatenate([X[k], X[k][sel]])
        G['j'][nG:] = nG+np.arange(N); R['labels'] = np.array([str(x) for x in R['labels'][:nG]]+[f"{R['labels'][g]}+" for g in sel]); R['meta'] = json.dumps(M+[{**M[g], 'copy_of': int(g)} for g in sel])
        for k, X in (('ref', R), ('start', S), ('goal', G), ('vol', V)): np.savez_compressed(f'{a.out}_{k}.npz', **X)
        print(json.dumps({'members': nG+N, 'copies': [str(x) for x in R['labels'][nG:]]}, indent=1)); return
    M = json.loads(str(R['meta'])); an = [str(x) for x in R['act_names']]
    m = mujoco.MjModel.from_xml_path(str(a.task/'scene.xml')); d = mujoco.MjData(m); act = {m.actuator(j).name: j for j in range(m.nu)}; ix = np.array([act[x] for x in an])
    assert m.nu == S['cmd'].shape[1] and m.nq == S['qpos'].shape[1] and np.abs(S['cmd'][:, ix]-R['cmd'][:, 0]).max() < 1e-5, 'the task does not match the family'
    qa = np.array([int(m.jnt_qposadr[m.actuator_trnid[j, 0]]) for j in ix]); fi = np.array([k for k, x in enumerate(an) if x.startswith('r_')]); ai = np.array([k for k, x in enumerate(an) if not x.startswith('r_')])
    wb, ob = m.body('right_wrist').id, m.body('right_object').id; oq = int(m.jnt_qposadr[m.body('right_object').jntadr[0]])
    pc = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, 'pc_x'); pcq = int(m.jnt_qposadr[pc]) if pc >= 0 else None   # the plunger carrier follows the pipette

    def pose(g, k):
        q = S['qpos'][g].copy(); q[qa[ai]] = R['cmd'][g, k, ai]; q[qa[fi]] = R['qf'][g, k]; d.qpos[:] = q; mujoco.mj_kinematics(m, d); W = d.xmat[wb].reshape(3, 3)
        O, x = W@R['LR'][g, k], d.xpos[wb]+W@R['Lp'][g, k]; q[oq:oq+3] = x; q[oq+3:oq+7] = Rot.from_matrix(O).as_quat()[[3, 0, 1, 2]]
        if pcq is not None: q[pcq:pcq+3] = x; q[pcq+3:pcq+6] = Rot.from_matrix(O).as_euler('XYZ')
        return q

    items = [(int(c.split(':')[0]), int(k)) for c in a.at.split(';') for k in c.split(':')[1].split(',')]; keys = ('cmd', 'Lp', 'LR', 'qf', 'Wd', 'contact')
    new = {k: [] for k in keys}; mf, fr, qs, cs, lb, mt = [], [], [], [], [], []
    for g, k0 in items:
        n = int(R['motion_frames'][g]); assert H <= k0 < n-10, (g, k0, n); t = np.minimum(np.where(np.arange(T) < H, k0, k0+np.arange(T)-H), n-1)
        for k in keys: new[k].append(R[k][g][t])
        new['Wd'][-1] = np.linalg.inv(R['Wd'][g][k0].astype(float))@R['Wd'][g][t].astype(float); c = S['cmd'][g].copy(); c[ix] = R['cmd'][g, k0]
        mf.append(H+n-k0); fr.append(mf[-1]+int(R['frames'][g])-n); qs.append(pose(g, k0)); cs.append(c); lb.append(f"{R['labels'][g]}@{k0}"); mt.append({**M[g], 'mid_start': {'clip': g, 'frame': k0}})
    sel = np.array([g for g, _ in items]); N = len(sel)
    for k in keys: R[k] = np.concatenate([R[k], np.stack(new[k]).astype(R[k].dtype)])
    R['motion_frames'] = np.r_[R['motion_frames'], mf]; R['frames'] = np.r_[R['frames'], fr]; R['labels'] = np.array([str(x) for x in R['labels']]+lb); R['meta'] = json.dumps(M+mt)
    for X in (G, V):
        for k in X:
            if X[k].shape[:1] == (nG,): X[k] = np.concatenate([X[k], X[k][sel]])
    G['j'][nG:] = nG+np.arange(N); S['qpos'] = np.concatenate([S['qpos'], qs]); S['cmd'] = np.concatenate([S['cmd'], cs])
    for k in ('take', 'frame'): S[k] = np.concatenate([S[k], S[k][sel]])
    for k, X in (('ref', R), ('start', S), ('goal', G), ('vol', V)): np.savez_compressed(f'{a.out}_{k}.npz', **X)
    print(json.dumps({'members': nG+N, 'new': [f'{x} (index {nG+i}, motion {mf[i]} frames)' for i, x in enumerate(lb)]}, indent=1))


if __name__ == '__main__':
    main()
