"""(12-14, user: "I have four different kinds of motion ... I want to use one policy to learn all" + "use the same training setup to train
all reference motions") Stack time-indexed video references (skills/build_video_ref.py / skills/dual_rgbd/build_refs.sh: <p>_ref.npz,
<p>_start.npz, <p>_goal.npz, one motion each) into ONE reference family for skills/inhand_goal.py (ihg.ref with cmd (G, T, n); ihg.spec).

  <out>_ref.npz    act_names, cmd (G, T, 27), Lp (G, T, 3), LR (G, T, 3, 3), qf (G, T, 20), Wd (G, T, 4, 4), contact (G, T, 5): the shorter
                   references hold their last frame up to T (the longest); motion_frames (G,) = each one's first frame of the final hold,
                   frames (G,) = each one's own length (ihg.ref_len_per_goal: the episode ends there + ref_pad_s), labels (G,), meta (json
                   list, one per reference)
  <out>_start.npz  qpos (G, nq), cmd (G, nu), take, frame: start i belongs to reference i. --task: the task the family is trained in; the
                   start qpos is re-laid by joint name from the task each reference was built in (its meta 'task') when the two differ
                   (e.g. the ONiLAB task -> its RL copy with the inert plunger joint: one more qpos, 0)
  <out>_goal.npz   j = i, L, q (each reference's end), kind / value: a SLIDE keeps kind 0 + its axial mm; a ROTATION (label contains 'rot')
                   gets kind 1 + its total roll in deg (+ = counter-clockwise seen from the plunger end), the sum of the frame-to-frame
                   twist of the pipette about its own long axis in the hand. inhand_goal's classes then separate the four motions:
                   ax_pos (slide up) / ax_neg (slide down) with ax_sign_split, ro_s / ro_l by ro_split_deg.
   video_family.py OUT_PREFIX P1 [P2 ...] [--task tasks/...] [--cls PAT=NAME,...]        P = skills/data/video_<name>_<label>
  --cls (12-17): also write cls (G,) = a goal class name per reference, the first PAT contained in its label (every label must match one);
         inhand_goal's goal_classes uses it with ihg.goal_cls (one class per motion category, e.g. regrasps beside slides / rotations)"""
import argparse, json
from pathlib import Path
import numpy as np, mujoco

ROOT = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('refs', nargs='+'); ap.add_argument('--task'); ap.add_argument('--cls'); A = ap.parse_args()
R = [dict(np.load(p+'_ref.npz', allow_pickle=True)) for p in A.refs]; S = [dict(np.load(p+'_start.npz', allow_pickle=True)) for p in A.refs]
G = [dict(np.load(p+'_goal.npz', allow_pickle=True)) for p in A.refs]; M = [json.loads(str(r['meta'])) for r in R]; n = len(R)
labels = [Path(p).name.replace('video_', '') for p in A.refs]
for r, s, g in zip(R, S, G): assert list(r['act_names']) == list(R[0]['act_names']) and len(s['qpos']) == 1 and len(g['j']) == 1 and str(g['info']) and r['cmd'].ndim == 2
fr = np.array([len(r['cmd']) for r in R]); mf = np.array([int(r['motion_frames']) for r in R]); T = int(fr.max())
def st(k):   # (G, T, ...): each reference padded with its last frame
    return np.stack([np.concatenate([r[k], np.repeat(r[k][-1:], T-len(r[k]), 0)]) for r in R])
roll = []
for r in R:   # total roll of the pipette about its own long axis (z) in the hand, deg, + = ccw seen from the plunger end
    dR = np.einsum('kji,kjl->kil', r['LR'][:-1], r['LR'][1:]); roll.append(float(np.degrees(np.arctan2(dR[:, 1, 0]-dR[:, 0, 1], dR[:, 0, 0]+dR[:, 1, 1]).sum())))
rot = np.array(['rot' in l for l in labels]); kind = np.where(rot, 1, 0); value = np.where(rot, np.round(roll, 1), [float(g['value'][0]) for g in G])
for i, m_ in enumerate(M): m_.update(label=labels[i], roll_total_deg=round(roll[i], 1), kind=int(kind[i]), value=float(value[i]))

# ---- starts, in the training task's joint layout
task = A.task or M[0]['task']; md = mujoco.MjModel.from_xml_path(str(ROOT/task/'scene.xml')); Q = []; cache = {}
for s, m_ in zip(S, M):
    q = np.asarray(s['qpos'][0], float)
    if m_['task'] != task:
        ms = cache.setdefault(m_['task'], mujoco.MjModel.from_xml_path(str(ROOT/m_['task']/'scene.xml'))); assert len(q) == ms.nq; qn = md.qpos0.copy(); seen = 0
        for j in range(md.njnt):
            jn = md.joint(j); k = mujoco.mj_name2id(ms, mujoco.mjtObj.mjOBJ_JOINT, jn.name)
            if k < 0: continue   # a joint only the training task has (the inert plunger): its qpos0
            w = {0: 7, 1: 4, 2: 1, 3: 1}[int(jn.type[0])]; a, b = int(jn.qposadr[0]), int(ms.jnt_qposadr[k]); qn[a:a+w] = q[b:b+w]; seen += w
        assert seen == ms.nq, 'the source task has joints the training task lacks'; q = qn
    assert len(q) == md.nq; Q.append(q)
names = [str(x) for x in R[0]['act_names']]; assert all(s['cmd'].shape == (1, md.nu) for s in S)

np.savez_compressed(A.out+'_ref.npz', act_names=R[0]['act_names'], cmd=st('cmd'), Lp=st('Lp'), LR=st('LR'), qf=st('qf'), Wd=st('Wd'), contact=st('contact'),
                    motion_frames=mf, frames=fr, labels=np.array(labels), meta=json.dumps(M))
np.savez_compressed(A.out+'_start.npz', qpos=np.array(Q), cmd=np.concatenate([s['cmd'] for s in S]), take=np.array(labels), frame=np.concatenate([s['frame'] for s in S]))
info = dict(json.loads(str(G[0]['info'])), source='video_family.py', refs=A.refs, labels=labels, task=task); cls = {}
if A.cls:
    pats = [x.split('=') for x in A.cls.split(',')]; cn = [next((nm for pt, nm in pats if pt in l), None) for l in labels]
    assert None not in cn, 'labels without a class: %s' % [l for l, c in zip(labels, cn) if c is None]; cls = dict(cls=np.array(cn)); info['cls'] = A.cls
np.savez_compressed(A.out+'_goal.npz', j=np.arange(n), kind=kind, value=value.astype(float), L=np.concatenate([g['L'] for g in G]), q=np.concatenate([g['q'] for g in G]),
                    dz_world_mm=np.concatenate([g['dz_world_mm'] for g in G]), axis_up=np.concatenate([g['axis_up'] for g in G]), info=json.dumps(info), **cls)
L_end = np.eye(4)[None].repeat(n, 0); L_end[:, :3, :3] = st('LR')[:, -1]; L_end[:, :3, 3] = st('Lp')[:, -1]
assert np.allclose(L_end, np.concatenate([g['L'] for g in G]), atol=1e-4), 'a goal is not its reference\'s end'
print(f'wrote {A.out}_{{ref,start,goal}}.npz: {n} references, T {T} ({T*.02:.1f} s), task {task} (nq {md.nq})')
for i in range(n): print(f'  {i} {labels[i]:24s} frames {fr[i]:4d} ({fr[i]*.02:5.1f} s) motion end {mf[i]:4d} | kind {kind[i]} value {value[i]:+8.1f} | axial {M[i]["axial_mm"]:+7.1f} mm roll {roll[i]:+7.1f} deg' + (f' | {cls["cls"][i]}' if cls else ''))
