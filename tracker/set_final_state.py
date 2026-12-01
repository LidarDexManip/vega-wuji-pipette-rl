"""(11-26) Set the reference STATE of a task's last frames to a final grip target (layer: TASK EXPORT helper), in place: from --from-s on,
the right fingers = the target's finger joints and the pipette (+ the plunger carrier, + the plunger) = right wrist(k) @ the target's in-hand pose.
Commands are not touched (tracker/set_final_grip.py sets the finger commands). Used to give tracker/quick_regrasp.py the final grip it
regrasps to (it reads the fingers, the in-hand pose and, with --wrist-final, the wrist at --final-s).
User (11-26): "put the final pose as v15, and final pose target ... both hand pose and pipette relative position to the hand"; the goal-only
run g1i could not discover the regrasp (glove grip -> v15 grip = 76 mm up the barrel + 66 deg about its axis), so the reference gets one.
   set_final_state.py TASK TARGET.npz --from-s 9.0        (TARGET: tracker/glove_final_target.py output: rel, q, names, info.plunger_m)"""
import argparse, json
from pathlib import Path
import numpy as np, mujoco
from scipy.spatial.transform import Rotation as Rot

p = argparse.ArgumentParser(); p.add_argument('task', type=Path); p.add_argument('target', type=Path); p.add_argument('--from-s', type=float, required=True)
a = p.parse_args()
r = dict(np.load(a.task/'reference.npz')); z = np.load(a.target); info = json.loads(str(z['info']))
m = mujoco.MjModel.from_xml_path(str(a.task/'scene.xml')); d = mujoco.MjData(m); Q = r['qpos_ref'].astype(float); nf = len(Q)
k0 = int(round(a.from_s*100)); assert 0 < k0 < nf, (k0, nf)
fa = [int(m.jnt_qposadr[m.joint(str(n)).id]) for n in z['names']]; rel = z['rel']
oa = int(m.jnt_qposadr[m.joint('right_object_joint').id]); wb = m.body('right_wrist').id
pcp = [int(m.jnt_qposadr[m.joint(n).id]) for n in ('pc_x', 'pc_y', 'pc_z')]; pcr = [int(m.jnt_qposadr[m.joint(n).id]) for n in ('pc_rx', 'pc_ry', 'pc_rz')]
plq = int(m.jnt_qposadr[m.joint('pipette_plunger').id])
for k in range(k0, nf):
    d.qpos[:] = Q[k]; mujoco.mj_kinematics(m, d); W = np.eye(4); W[:3, :3] = d.xmat[wb].reshape(3, 3); W[:3, 3] = d.xpos[wb]; O = W@rel
    Q[k, fa] = z['q']; Q[k, oa:oa+3] = O[:3, 3]; qx = Rot.from_matrix(O[:3, :3]).as_quat()[[3, 0, 1, 2]]
    if qx@Q[k-1, oa+3:oa+7] < 0: qx = -qx
    Q[k, oa+3:oa+7] = qx; Q[k, pcp] = O[:3, 3]; e_ = Rot.from_matrix(O[:3, :3]).as_euler('XYZ'); pv_ = Q[k-1, pcr]; Q[k, pcr] = pv_+(e_-pv_+np.pi) % (2*np.pi)-np.pi
    if 'plunger_m' in info: Q[k, plq] = info['plunger_m']
r['qpos_ref'] = Q.astype(r['qpos_ref'].dtype); r['qvel_ref'][k0:] = 0.
np.savez_compressed(a.task/'reference.npz', **r)
tj = json.loads((a.task/'task.json').read_text())
tj['final_state'] = {'target': str(a.target), 'from_s': a.from_s, 'note': '(11-26) right fingers + pipette in the hand set to the target from from_s (tracker/set_final_state.py); the input of tracker/quick_regrasp.py'}
(a.task/'task.json').write_text(json.dumps(tj, indent=1, default=float)+'\n')
print(f'{a.task}: frames {k0}..{nf-1} set to {a.target.name}')
