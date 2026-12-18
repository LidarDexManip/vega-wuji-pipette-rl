"""ref_diag.py PREFIX : wrist path of a reference in the robot world, arm joints vs limits, IK error per frame."""
import sys, json, numpy as np, mujoco
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT/'skills'))
import make_skill_starts as MS
from scipy.spatial.transform import Rotation as Rot
pre = sys.argv[1]; R = np.load(pre+'_ref.npz', allow_pickle=True); S = np.load(pre+'_start.npz', allow_pickle=True); meta = json.loads(str(R['meta']))
MS._init(str(ROOT/meta['task'])); M = MS.G_M; m, d = M['m'], M['d']; arm = M['arm']; qa = M['qa'][arm]; wb = M['wb']
q0 = S['qpos'][0]; d.qpos[:] = q0; mujoco.mj_kinematics(m, d); Ws = np.eye(4); Ws[:3, :3] = d.xmat[wb].reshape(3, 3); Ws[:3, 3] = d.xpos[wb]
Wd, QA = R['Wd'], R['qarm']; T = len(Wd); E = np.zeros((T, 2)); P = np.zeros((T, 3))
for k in range(T):
    d.qpos[:] = q0; d.qpos[qa] = QA[k]; mujoco.mj_kinematics(m, d); Tg = Ws@Wd[k]; P[k] = Tg[:3, 3]
    E[k] = np.linalg.norm(d.xpos[wb]-Tg[:3, 3])*1e3, np.degrees(np.linalg.norm(MS.log_rot(Tg[:3, :3].T@d.xmat[wb].reshape(3, 3))))
jr = m.jnt_range[m.actuator_trnid[arm, 0]]; names = [M['acts'][i] for i in arm]
print('start wrist pos', Ws[:3, 3].round(3), '| target path range x %.3f..%.3f y %.3f..%.3f z %.3f..%.3f' % (P[:, 0].min(), P[:, 0].max(), P[:, 1].min(), P[:, 1].max(), P[:, 2].min(), P[:, 2].max()))
print('IK err mm: p50 %.1f p90 %.1f max %.1f | frames > 2 mm: %d of %d' % (np.median(E[:, 0]), np.percentile(E[:, 0], 90), E[:, 0].max(), (E[:, 0] > 2).sum(), T))
bad = np.flatnonzero(E[:, 0] > 2)
if len(bad): print('bad steps %d..%d; at worst (%d): target - start = %s mm' % (bad[0], bad[-1], E[:, 0].argmax(), ((P[E[:, 0].argmax()]-Ws[:3, 3])*1e3).round(0)))
for j, nm in enumerate(names):
    lo, hi = jr[j]; q = QA[:, j]; print('  %-28s range [%6.2f %6.2f]  path [%6.2f %6.2f]  margin lo %.2f hi %.2f' % (nm, lo, hi, q.min(), q.max(), q.min()-lo, hi-q.max()))
