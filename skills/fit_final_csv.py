"""(12-11, user: "the final holding position should be close to the csv file I uploaded" = right_hand_adjusted_grip_20261117 = the v15 real-robot grip)
Fit the v15 grip on the GLOVE hand + caliper-size pipette (task_p01L4vtecG_left_take4_rp): fingers near the CSV real_reached angles (prior),
pipette pose in the wrist frame from v15m's relation (bare L4 scene) corrected; contacts as in v15m: index middle under the hook, index /
middle / ring / pinky distal on the body, thumb free; no hand link deeper than 0.2 mm. Then a physics settle (wrist fixed, fingers commanded to
the CSV command + the fit's offsets) checks that it holds.
   python fit_final_csv.py TASK CSV V15M.npz START.npz OUT.npz"""
import sys, csv, json, numpy as np, mujoco
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot
task, csvp, v15p, startp, outp = sys.argv[1:6]
m = mujoco.MjModel.from_xml_path(f'{task}/scene.xml'); d = mujoco.MjData(m)
fin = [i for i in range(m.nu) if m.actuator(i).name.startswith('r_')]; fnames = [m.actuator(i).name for i in fin]; fq = np.array([m.jnt_qposadr[m.actuator_trnid[i, 0]] for i in fin])
rows = {r['joint']: r for r in csv.DictReader(open(csvp))}; q_real = np.array([float(rows[n]['real_reached_rad']) for n in fnames]); q_cmd = np.array([float(rows[n]['command_rad']) for n in fnames])
V = np.load(v15p, allow_pickle=True); rel0 = np.asarray(V['rel'], float); q0 = np.load(startp)['qpos'][0].astype(float)
wb, ob = m.body('right_wrist').id, m.body('right_object').id; oq = m.jnt_qposadr[m.body_jntadr[ob]]; pc = m.jnt_qposadr[m.joint('pc_x').id]
def part(g):
    n = m.geom(g).name
    if 'plunger' in n: return 'plunger'
    if n.startswith('right_object_'): return 'hook' if 26 <= int(n.split('_')[-1]) <= 35 else 'body'
    return None
P = []
for i in range(m.npair):
    g1, g2 = int(m.pair_geom1[i]), int(m.pair_geom2[i]); pa, pb = part(g1), part(g2)
    if (pa is None) == (pb is None): continue
    hg, pg, pp = (g2, g1, pa) if pa else (g1, g2, pb); P.append((hg, pg, pp, m.body(m.geom_bodyid[hg]).name))
TOUCH = [('right_index_finger_middle', 'hook'), ('right_index_finger_distal', 'body'), ('right_middle_finger_distal', 'body'), ('right_ring_finger_distal', 'body'), ('right_pinky_distal', 'body')]
def T(R, t): M = np.eye(4); M[:3, :3] = R; M[:3, 3] = t; return M
def place(x):
    d.qpos[:] = q0; d.qpos[fq] = q_real+x[6:]; mujoco.mj_kinematics(m, d); W = T(d.xmat[wb].reshape(3, 3), d.xpos[wb])
    rel = rel0@T(Rot.from_rotvec(x[:3]).as_matrix(), x[3:6]); O = W@rel
    d.qpos[oq:oq+3] = O[:3, 3]; q4 = np.zeros(4); mujoco.mju_mat2Quat(q4, O[:3, :3].reshape(-1)); d.qpos[oq+3:oq+7] = q4; d.qpos[pc:pc+3] = O[:3, 3]; d.qpos[pc+3:pc+6] = Rot.from_matrix(O[:3, :3]).as_euler('XYZ')
    mujoco.mj_kinematics(m, d); return rel
def dists():
    D = {}
    for hg, pg, pp, link in P:
        v = mujoco.mj_geomDistance(m, d, hg, pg, .03, None); k = (link, pp); D[k] = min(D.get(k, 1e9), v)
    return D
SIG = np.array([.1 if 'abd' in n else .15 for n in fnames])
def res(x):
    place(x); D = dists(); r = []
    for link, pp in TOUCH: r.append((D.get((link, pp), .03)+.0003)/.001)
    pen = np.array([v for v in D.values()]); r += list(10*np.maximum(0, -pen-.0002)/.001)
    r += list(.5*x[6:]/SIG); r += list(.3*np.r_[x[:3]/np.radians(15), x[3:6]/.015])
    return np.array(r)
best = None
for tr in ([0, 0, 0], [0, .008, 0], [0, -.008, 0], [.008, 0, 0], [-.008, 0, 0], [0, 0, .01], [0, 0, -.01]):
    x0 = np.r_[0, 0, 0, tr, np.zeros(20)]; r = least_squares(res, x0, diff_step=1e-3, max_nfev=3000, x_scale=np.r_[[.1]*3, [.01]*3, [.1]*20])
    c = float((r.fun**2).sum()); print('start', tr, 'cost %.2f' % c, flush=True)
    if best is None or c < best[1]: best = (r.x, c)
x = best[0]; rel = place(x); D = dists(); qf = q_real+x[6:]
print('fit: relation change %.1f deg %.1f mm | finger dev from CSV real: mean %.3f max %.3f rad' % (np.degrees(np.linalg.norm(x[:3])), 1e3*np.linalg.norm(x[3:6]), np.abs(x[6:]).mean(), np.abs(x[6:]).max()))
for link, pp in TOUCH: print('  touch %-30s %-5s %5.1f mm' % (link, pp, 1e3*D[(link, pp)]))
print('  deepest %.1f mm (%s)' % (1e3*min(D.values()), min(D, key=D.get)))
th = min(v for (l, p), v in D.items() if l == 'right_thumb_distal'); print('  thumb distal nearest %.1f mm' % (1e3*th))
# physics settle: wrist fixed (arm commanded at the start), fingers commanded to the CSV command + the fit's offsets
cmd_f = q_cmd+x[6:]; mujoco.mj_resetData(m, d); place(x); d.qvel[:] = 0
arm = [i for i in range(m.nu) if m.actuator(i).name.startswith('R_arm')]; d.ctrl[:] = 0; d.ctrl[arm] = [q0[m.jnt_qposadr[m.actuator_trnid[i, 0]]] for i in arm]
lo, hi = m.actuator_ctrlrange[fin, 0], m.actuator_ctrlrange[fin, 1]; d.ctrl[fin] = np.clip(cmd_f, lo, hi)
St = np.load(startp); c0 = St['cmd'][0]; others = [i for i in range(m.nu) if i not in fin and i not in arm]; d.ctrl[others] = c0[others]
mujoco.mj_forward(m, d); W0 = T(d.xmat[wb].reshape(3, 3), d.xpos[wb]); L0 = np.linalg.inv(W0)@T(d.xmat[ob].reshape(3, 3), d.xpos[ob])
for t in range(int(1.5/m.opt.timestep)): mujoco.mj_step(m, d)
W1 = T(d.xmat[wb].reshape(3, 3), d.xpos[wb]); L1 = np.linalg.inv(W1)@T(d.xmat[ob].reshape(3, 3), d.xpos[ob])
dr = (1e3*np.linalg.norm(L1[:3, 3]-L0[:3, 3]), np.degrees(np.linalg.norm(Rot.from_matrix(L0[:3, :3].T@L1[:3, :3]).as_rotvec())))
qs = d.qpos[fq].copy(); cont = sorted({m.body(m.geom_bodyid[c.geom1 if m.geom_bodyid[c.geom1] not in (ob,) else c.geom2]).name for c in d.contact[:d.ncon]})
print('settle 1.5 s (wrist fixed, CSV command): drift %.1f mm %.1f deg | settled fingers vs CSV real: mean %.3f max %.3f rad' % (*dr, np.abs(qs-q_real).mean(), np.abs(qs-q_real).max()))
np.savez_compressed(outp, rel=rel, rel_settled=L1, q_fit=qf, q_settled=qs, cmd=cmd_f, q_real=q_real, q_cmd=q_cmd, names=np.array(fnames), x=x,
                    info=json.dumps(dict(drift_mm=dr[0], drift_deg=dr[1], deepest_mm=1e3*min(D.values()), touch_mm={f'{l}:{p}': 1e3*D[(l, p)] for l, p in TOUCH}, csv=csvp, v15m=v15p)))
print('wrote', outp)
