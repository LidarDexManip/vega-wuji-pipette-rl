"""(12-08, user: "just use one reference to train all +-10/+-15/+-20/+-25/+-30 mm, instead of Dexgo kernal reward, let's use back the original final
goal reward we previously used") Stack the per-goal references that build_demo_ref.py made from the SAME demo window (vertical_2 3.40-4.75 s,
the same --demo-fingers; slides against the demo direction with --reverse, i.e. the window played backwards) and the SAME start into one
multi-goal set for skills/inhand_goal.py (ihg.ref_mode 'ff': the reference is the feed-forward base command only, the reward is the final goal):
  <out>_ref.npz    act_names, cmd (G, T, 27), Lp (G, T, 3), LR (G, T, 3, 3), qf (G, T, 20), motion_frames, meta (json list, one per goal)
  <out>_goal.npz   j (G,) = 0, kind 0, value = the requested slide in mm (signed: + = the demo direction, the fist towards the pipette's +z), L / q =
                   the reference end (= the settled goal relation / fingers), qpos (G, nq) = the settled goal state (targets of the goal reward's
                   contact graph / interaction mesh / touch parts), dz_world_mm, axis_up, info
  <out>_start.npz  the shared start
   python3 skills/ref_family.py OUT PREFIX [PREFIX ...]    (build_demo_ref.py output prefixes; each one's meta 'poses' names its hp_ref_poses.py file)"""
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
out, pres = sys.argv[1], sys.argv[2:]
R = [np.load(p+'_ref.npz', allow_pickle=True) for p in pres]; G = [np.load(p+'_goal.npz', allow_pickle=True) for p in pres]; S = [np.load(p+'_start.npz', allow_pickle=True) for p in pres]
M = [json.loads(str(r['meta'])) for r in R]
for s in S[1:]: assert np.array_equal(s['qpos'], S[0]['qpos']) and np.array_equal(s['cmd'], S[0]['cmd']), 'all references must share the start'
for r in R[1:]: assert int(r['motion_frames']) == int(R[0]['motion_frames']) and len(r['cmd']) == len(R[0]['cmd']) and list(r['act_names']) == list(R[0]['act_names'])
PS = [np.load(ROOT/m['poses'] if not Path(m['poses']).is_absolute() else m['poses'], allow_pickle=True) for m in M]
val = np.array([json.loads(str(p['meta']))['axial_req_mm'] for p in PS], float)
for p, g in zip(PS, G): assert np.abs(p['goal_L']-g['L'][0]).max() < 1e-5, 'reference end != the settled goal relation'
o = np.argsort(val); st = lambda k: np.stack([R[i][k] for i in o])
np.savez_compressed(out+'_ref.npz', act_names=R[0]['act_names'], cmd=st('cmd'), Lp=st('Lp'), LR=st('LR'), qf=st('qf'), motion_frames=R[0]['motion_frames'],
                    meta=json.dumps([dict(M[i], value_mm=float(val[i])) for i in o]))
gi = json.loads(str(G[0]['info'])); gi = dict(finger_names=gi['finger_names'], source='ref_family.py', members=[pres[i] for i in o], values_mm=val[o].tolist())
np.savez_compressed(out+'_goal.npz', j=np.zeros(len(o), int), kind=np.zeros(len(o), int), value=val[o], L=np.concatenate([G[i]['L'] for i in o]), q=np.concatenate([G[i]['q'] for i in o]),
                    qpos=np.stack([PS[i]['goal_q'] for i in o]), dz_world_mm=np.concatenate([G[i]['dz_world_mm'] for i in o]), axis_up=np.concatenate([G[i]['axis_up'] for i in o]), info=json.dumps(gi))
np.savez_compressed(out+'_start.npz', **{k: S[0][k] for k in S[0].files})
print('wrote %s_{ref,goal,start}.npz: %d goals, values %s mm, %d frames (motion %d)' % (out, len(o), val[o].tolist(), len(R[0]['cmd']), int(R[0]['motion_frames'])))
