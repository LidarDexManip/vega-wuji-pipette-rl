"""(12-10, user: "using the new beginning and final poses, and new reference trajectories, let's do a pure tracking RL version without AMP")
Stack the batch of finger-gaiting references of ONE motion (skills/gait_batch.py -> skills/gait_ref.py outputs) into the multi-goal reference
of skills/inhand_goal.py (ihg.ref, ref_mode 'track'):
  <out>_ref.npz   act_names (27: right arm 7 + fingers 20), per goal i and 50 Hz frame k:
                    cmd (G, T, 27)  arm = the start's command (wrist fixed); fingers = the IK pose + the press offset of the start / goal grip
                                    (command - settled joints, blended by the path parameter s) on the fingers in stance (as the gait_ref physics
                                    replay), clipped to the control range
                    Lp / LR         pipette in the wrist frame (screw path start -> goal)
                    qf (G, T, 20)   the IK finger pose (kernel posture target)
                  motion_frames (G,) = the first frame of the final hold; shorter references hold their last frame up to T (the longest)
  <out>_goal.npz  the OH goals file restricted to the kept pairs (same order), L = the reference's last frame (= the goal grip's relation)
  start file      unchanged (the OH *_full_start.npz; j indexes it)
Quality filter: stance tip error max <= --max-err mm, other links' deepest penetration <= --max-pen mm, finished IK.
   python3 skills/gait_family.py BATCH_DIR MOTION OUT_PREFIX [--max-err 3 --max-pen 1.5]"""
import argparse, json
from pathlib import Path
import numpy as np, mujoco

ROOT = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser(); p.add_argument('batch'); p.add_argument('motion'); p.add_argument('out')
p.add_argument('--max-err', type=float, default=3.); p.add_argument('--max-pen', type=float, default=1.5); A = p.parse_args()
B = Path(A.batch); P = json.load(open(B/'pairs.json')); pre = P['motions'][A.motion]
G = np.load(ROOT/f'skills/data/{pre}_full_goal.npz', allow_pickle=True); S = np.load(ROOT/f'skills/data/{pre}_full_start.npz', allow_pickle=True)
m = mujoco.MjModel.from_xml_path(str(ROOT/P['task']/'scene.xml')); acts = [m.actuator(i).name for i in range(m.nu)]
fin = [i for i, n in enumerate(acts) if n.startswith('r_')]; arm = [i for i, n in enumerate(acts) if n.startswith('R_arm')]; assert len(fin) == 20 and len(arm) == 7
gi = json.loads(str(G['info'])); assert [acts[i] for i in fin] == gi['finger_names'], 'finger order'
lo, hi = m.actuator_ctrlrange[fin, 0], m.actuator_ctrlrange[fin, 1]
fqa = np.array([m.jnt_qposadr[m.actuator_trnid[i, 0]] for i in fin])   # qpos address of the 20 fingers
FING = ['thumb', 'index', 'middle', 'ring', 'pinky']; jf = np.array([next(k for k, f in enumerate(FING) if f in acts[i]) for i in fin])
keep, R, rej = [], [], {'missing': 0, 'err': 0, 'pen': 0}
for g in P['pairs'][A.motion]:
    f = B/A.motion/f'g{g}.npz'
    if not f.exists(): rej['missing'] += 1; continue
    Z = np.load(f, allow_pickle=True); st = Z['stance']; e = Z['err'][st].max() if st.any() else 0.; pen = float(Z['pen'].max()) if 'pen' in Z.files else 0.
    if e > A.max_err: rej['err'] += 1; continue
    if pen > A.max_pen: rej['pen'] += 1; continue
    assert int(Z['goal']) == g and int(Z['start']) == int(G['j'][g])
    s, Q = Z['s'], Z['q']; cS, cG, qS, qG = Z['cS'], Z['cG'], Z['qS'], Z['qG']; qfS, qfG = qS[fqa], qG[fqa]
    off = (1-s)[:, None]*(cS[fin]-qfS)[None]+s[:, None]*(cG[fin]-qfG)[None]; off = off*st[:, jf]
    cmd = np.concatenate([np.repeat(cS[arm][None], len(s), 0), np.clip(Q+off, lo, hi)], 1)
    ph = [str(x) for x in Z['phase']]; mf = ph.index('hold') if 'hold' in ph else len(ph)
    R.append(dict(cmd=cmd, L=Z['L'], q=Q, mf=mf, err=e, pen=pen, n=len(s))); keep.append(g)
T = max(r['n'] for r in R); Gn = len(R)
pad = lambda x: np.concatenate([x, np.repeat(x[-1:], T-len(x), 0)], 0)
cmd = np.stack([pad(r['cmd']) for r in R]).astype(np.float32); L = np.stack([pad(r['L']) for r in R]); qf = np.stack([pad(r['q']) for r in R]).astype(np.float32)
mf = np.array([r['mf'] for r in R]); keep = np.array(keep)
dL = np.abs(L[:, -1]-G['L'][keep]).max(); print('reference end vs the goals file relation: max |diff| %.2e' % dL)
names = np.array([acts[i] for i in arm+fin])
meta = dict(source='gait_family.py', motion=A.motion, set=pre, batch=str(B), gait_args=P['args'], goals=int(Gn), frames=int(T), motion_s=[float(mf.min()/50.), float(mf.max()/50.)],
            max_err_mm=A.max_err, max_pen_mm=A.max_pen, rejected=rej)
np.savez_compressed(A.out+'_ref.npz', act_names=names, cmd=cmd, Lp=L[..., :3, 3].astype(np.float32), LR=L[..., :3, :3].astype(np.float32), qf=qf, motion_frames=mf, goals=keep, meta=json.dumps(meta))
n = len(G['j']); Gs = {k: (v[keep] if v.ndim >= 1 and v.shape[0] == n else v) for k, v in G.items()}; Gs['L'] = L[:, -1].astype(Gs['L'].dtype)
gi['subset'] = dict(of=f'{pre}_full_goal.npz', goals=keep.tolist(), source='gait_family.py (gait references)'); Gs['info'] = np.array(json.dumps(gi))
np.savez_compressed(A.out+'_goal.npz', **Gs)
print('wrote %s_{ref,goal}.npz: %d goals (rejected %s), %d frames = %.2f s (motion %.2f-%.2f s), values %s, stance err p95 %.2f mm, pen max %.2f mm' % (
    A.out, Gn, rej, T, T/50., mf.min()/50., mf.max()/50., {float(v): int((Gs['value'] == v).sum()) for v in np.unique(Gs['value'])},
    np.percentile([r['err'] for r in R], 95), max(r['pen'] for r in R)))
