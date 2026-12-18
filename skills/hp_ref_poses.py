"""(12-07, user: "refine start and final pose, the hand is not following what CSV file provides, and the fingertips are not contact with the
pipette at all") Start + goal of the single axial-slide motion in the user's basic holding pose (CSV), palm + 5 distal links touching.
  wrist   = the demo start's (vertical_2 3.40 s) arm pose, fixed
  start   = HandFit of the basic pose at the demo start's part / roll (normal, not flipped), settled in physics (pin 0.3 s, free --free-s,
            close-until-contact), kept only with palm + 5 distal MuJoCo contacts
  goal    = the settled start relation slid --axial-mm along the pipette axis (the demo's direction: the fist moves towards +z), refit with the
            basic pose (cross shift / tilt <= 5 mm / 5 deg), then settled the same way with the wrist command of the start (no palm push)
            (12-07, user: "generate a rotational start pose, motion and final pose reference") --kind roll: the pipette turned --roll-deg about
            its barrel axis instead (hand_pose_grip.HandFit.turn; + = the demo twist sign), same refit / settle; --start-from POSES.npz reuses
            that file's settled start (no new start search)
   .venv-rl-head/bin/python -I skills/hp_ref_poses.py skills/data/hp_ref_a24 [--axial-mm 24] [--parts 0,6,-6 (mm vs the demo start part)] [--rolls 0,-15,15]
-> skills/data/hp_ref_a24_poses.npz (12-07: picked part -6 mm, roll 0; start and goal 6/6 palm + distal contacts, drift 0.3 mm)"""
import argparse, json, sys
from pathlib import Path
import numpy as np, mujoco
ROOT = Path('/home/jren313/Projects/vega-wuji-pipette-rl'); sys.path.insert(0, str(ROOT/'skills'))
from hand_pose_grip import HandFit, load_pose
from scipy.spatial.transform import Rotation as Rot

p = argparse.ArgumentParser(); p.add_argument('out'); p.add_argument('--axial-mm', type=float, default=24.); p.add_argument('--parts', default='0,6,-6')
p.add_argument('--rolls', default='0,-15,15'); p.add_argument('--free-s', type=float, default=1.5); p.add_argument('--squeeze', type=float, default=.15)
p.add_argument('--kind', default='axial', choices=['axial', 'roll']); p.add_argument('--roll-deg', type=float, default=45.); p.add_argument('--start-from'); a = p.parse_args()
task = ROOT/'tasks/task_p01L4vtec_left_take4'; m = mujoco.MjModel.from_xml_path(str(task/'scene.xml')); d = mujoco.MjData(m)
acts = [m.actuator(i).name for i in range(m.nu)]; fin = [i for i, n in enumerate(acts) if n.startswith('r_')]; fn = [acts[i] for i in fin]
fq = np.array([m.jnt_qposadr[m.actuator_trnid[i, 0]] for i in fin]); arm = [acts.index(f'R_arm_j{j}') for j in range(1, 8)]
va = np.array([m.jnt_dofadr[m.actuator_trnid[i, 0]] for i in arm])
base = load_pose(ROOT/'skills/data/wuji_left_hand_pose_20261204_164600.csv', fn); hf = HandFit(m, mujoco.MjData(m), fq, fn, base, squeeze=a.squeeze)
H = np.load(ROOT/'skills/data/skill_starts_hp.npz', allow_pickle=True); Lb = H['hp_L_base']
wb, ob = m.body('right_wrist').id, m.body('right_object').id; oq = int(m.jnt_qposadr[m.body('right_object').jntadr[0]]); ov = int(m.jnt_dofadr[m.body('right_object').jntadr[0]])
pc = int(m.jnt_qposadr[m.joint('pc_x').id]); must_g = [hf.hand[i] for i in hf.must]; MN = ['palm', 'thumb', 'index', 'middle', 'ring', 'pinky']
def T(dd, b): X = np.eye(4); X[:3, :3] = dd.xmat[b].reshape(3, 3); X[:3, 3] = dd.xpos[b]; return X
Sd = np.load(ROOT/'skills/data/demo_ref_v2_start.npz'); qd, cd = Sd['qpos'][0].astype(float), Sd['cmd'][0].astype(float)
d.qpos[:] = qd; mujoco.mj_kinematics(m, d); Wd = T(d, wb); Ld = np.linalg.inv(Wd)@T(d, ob); hf.use_arm(qd); zd, _ = hf.part(Ld); rd = hf.roll(Ld)


def state(qarm, qf, L):   # full qpos: arm of qarm, fingers qf, pipette (+ plunger carrier) at relation L
    q = qarm.copy(); q[fq] = qf; d.qpos[:] = q; mujoco.mj_kinematics(m, d); O = T(d, wb)@L
    q[oq:oq+3] = O[:3, 3]; qt = np.zeros(4); mujoco.mju_mat2Quat(qt, O[:3, :3].reshape(-1)); q[oq+3:oq+7] = qt; q[pc:pc+3] = O[:3, 3]; q[pc+3:pc+6] = Rot.from_matrix(O[:3, :3]).as_euler('XYZ'); return q


def touching():
    got = np.zeros(6, bool)
    for i in range(d.ncon):
        c = d.contact[i]; g1, g2 = int(c.geom1), int(c.geom2)
        for k, gk in enumerate(must_g):   # (12-09) by LINK (body): the glove hand has several geoms per link
            bk = m.geom_bodyid[gk]
            if (m.geom_bodyid[g1] == bk and m.geom_bodyid[g2] in hf.pip_bodies) or (m.geom_bodyid[g2] == bk and m.geom_bodyid[g1] in hf.pip_bodies): got[k] = True
    return got


def settle(q, ctrl, palm_push, pin_s=.3, close=.35):   # make_skill_starts.job's settle: pin, then free; close-until-contact every 10 ms
    mujoco.mj_resetData(m, d); d.qpos[:] = q; d.ctrl[:] = ctrl; mujoco.mj_forward(m, d); p0 = q[oq:oq+7].copy(); add = np.zeros(5); push = 0.
    jp = np.zeros((3, m.nv)); jr = np.zeros((3, m.nv)); mujoco.mj_jacBody(m, d, jp, jr, wb); Ja = np.r_[jp, jr][:, va]
    dn = T(d, wb)[:3, :3]@hf.palm_dir(np.linalg.inv(T(d, wb))@T(d, ob))*1e-3; mujoco.mj_forward(m, d)
    dqa = Ja.T@np.linalg.solve(Ja@Ja.T+1e-6*np.eye(6), np.r_[dn, 0, 0, 0])
    def close_step(t):
        nonlocal push
        if t % 4: return
        got = touching()
        for f in range(5):
            if not got[1+f] and add[f] < close: add[f] += .015; d.ctrl[fin] = np.clip(d.ctrl[fin]+.015*hf.press_dir_at(d.qpos, f), hf.lo, hf.hi)
        if palm_push and not got[0] and push < 5.: push += 1.; d.ctrl[arm] += dqa
    for t in range(int(round(pin_s/m.opt.timestep))): mujoco.mj_step(m, d); d.qpos[oq:oq+7] = p0; d.qvel[ov:ov+6] = 0.; close_step(t)
    mujoco.mj_forward(m, d); L_pin = np.linalg.inv(T(d, wb))@T(d, ob); W_pin = T(d, wb)
    for t in range(int(round(a.free_s/m.opt.timestep))): mujoco.mj_step(m, d); close_step(t)
    mujoco.mj_forward(m, d); L1 = np.linalg.inv(T(d, wb))@T(d, ob); got = touching(); hf.d.qpos[:] = d.qpos; mujoco.mj_kinematics(m, hf.d); D1, P1 = hf.dists(points=True)
    drift = (np.linalg.norm(L1[:3, 3]-L_pin[:3, 3])*1e3, np.degrees(np.linalg.norm(Rot.from_matrix(L_pin[:3, :3].T@L1[:3, :3]).as_rotvec())))
    return dict(q=d.qpos.copy(), ctrl=d.ctrl.copy(), L=L1, got=got, D=D1[hf.must]*1e3, gap=hf.cage_gap(L1, D1, P1), drift=drift, add=add.copy(), push=push,
                wrist_mm=float(np.linalg.norm(T(d, wb)[:3, 3]-W_pin[:3, 3])*1e3))


def rep(nm, f, s, qf):
    print('%-5s fit ok %d touch %d deep %.2f mm gap %.0f | settled: contacts %s (%d/6) | dist mm %s | drift %.1f mm %.1f deg | cage gap %.0f | extra press deg %s palm push %.0f mm | fingers vs CSV rms %.1f max %.1f deg' % (
        nm, f['ok'], f['touch'], f['deep']*1e3, f['gap'], ''.join('1' if g else '0' for g in s['got']), s['got'].sum(), s['D'].round(1), *s['drift'], s['gap'],
        np.degrees(s['add']).round(0), s['push'], np.degrees(np.sqrt(((qf-base)**2).mean())), np.degrees(np.abs(qf-base).max())))


best = None
if a.start_from:   # (12-07) reuse a settled start (its fit too)
    PS = np.load(a.start_from, allow_pickle=True); f0 = dict(qf=PS['start_fit_q'], L=PS['start_fit_L'], ok=True, touch=True, deep=0., gap=0.)
    s0 = dict(q=PS['start_q'].astype(float), ctrl=PS['start_ctrl'].astype(float), L=PS['start_L'].astype(float), D=PS['start_D'], got=np.array(json.loads(str(PS['meta']))['start_contacts']),
              drift=json.loads(str(PS['meta']))['start_drift']); best = ((6, 0.), float(json.loads(str(PS['meta']))['start_part_off_mm']*1e-3), float(json.loads(str(PS['meta']))['start_roll_off_deg']), f0, s0)
for dz in ([] if a.start_from else [float(x)*1e-3 for x in a.parts.split(',')]):
    for dr in [float(x) for x in a.rolls.split(',')]:
        L0 = hf.place(Lb, zd+dz, rd+dr, False); f0 = hf.fit(L0); cmd = cd.copy(); cmd[fin] = hf.command(f0['qf'], f0['L'])
        s0 = settle(state(qd, f0['qf'], f0['L']), cmd, True); sc = (int(s0['got'].sum()), -s0['drift'][0]-s0['drift'][1]/3)
        print('start part %+.0f roll %+.0f:' % ((zd+dz)*1e3, dr), end=' '); rep('', f0, s0, s0['q'][fq])
        if best is None or sc > best[0]: best = (sc, dz, dr, f0, s0)
_, dz, dr, f0, s0 = best; print('== picked start part %+.0f mm roll %+.0f' % ((zd+dz)*1e3, dr))
hf.use_arm(s0['q']); z0, _ = hf.part(s0['L']); Lreq = hf.slide(s0['L'], -a.axial_mm*1e-3) if a.kind == 'axial' else hf.turn(s0['L'], np.radians(a.roll_deg))
hf.shift_max, hf.tilt_max = 5e-3, np.radians(5.); fg = hf.fit(Lreq); cmd = s0['ctrl'].copy(); cmd[fin] = hf.command(fg['qf'], fg['L'])
sg = settle(state(s0['q'], fg['qf'], fg['L']), cmd, False); rep('goal', fg, sg, sg['q'][fq])
zg_fit, zg_set = hf.part(fg['L'])[0], hf.part(sg['L'])[0]
def zf(L): return -(L[:3, 2]@L[:3, 3])
tilt = lambda A, B: float(np.degrees(np.arccos(np.clip(A[:3, 2]@B[:3, 2], -1, 1))))
d.qpos[:] = s0['q']; mujoco.mj_kinematics(m, d); P0 = T(d, ob); d.qpos[:] = sg['q']; mujoco.mj_kinematics(m, d); Pg = T(d, ob)
def twist(A, B): R_ = A[:3, :3].T@B[:3, :3]; return float(np.degrees(np.arctan2(R_[1, 0]-R_[0, 1], R_[0, 0]+R_[1, 1])))
meta = dict(kind=a.kind, roll_req_deg=a.roll_deg if a.kind == 'roll' else None, roll_fit_deg=round(twist(s0['L'], fg['L']), 1), roll_settled_deg=round(twist(s0['L'], sg['L']), 1), start_from=a.start_from,
            axial_req_mm=a.axial_mm if a.kind == 'axial' else 0., part_start_mm=round(z0*1e3, 1), slide_fit_mm=round((zg_fit-z0)*1e3, 1), slide_settled_mm=round((zg_set-z0)*1e3, 1),
            slide_wrist_settled_mm=round((zf(sg['L'])-zf(s0['L']))*1e3, 1), tilt_vs_start_settled_deg=round(tilt(s0['L'], sg['L']), 1), dz_world_mm=round(float((Pg[2, 3]-P0[2, 3])*1e3), 1),
            axis_up=round(float(P0[2, 2]), 2), start_contacts=s0['got'].tolist(), goal_contacts=sg['got'].tolist(), start_part_off_mm=dz*1e3, start_roll_off_deg=dr,
            start_fingers_vs_csv_rms_deg=round(float(np.degrees(np.sqrt(((s0['q'][fq]-base)**2).mean()))), 1), goal_fingers_vs_csv_rms_deg=round(float(np.degrees(np.sqrt(((sg['q'][fq]-base)**2).mean()))), 1),
            goal_drift=[round(float(x), 1) for x in sg['drift']], start_drift=[round(float(x), 1) for x in s0['drift']], wrist_goal_settle_mm=round(sg['wrist_mm'], 1))
print(json.dumps(meta, indent=1))
np.savez_compressed(a.out+'_poses.npz', start_q=s0['q'], start_ctrl=s0['ctrl'], start_L=s0['L'], start_fit_q=f0['qf'], start_fit_L=f0['L'],
                    goal_q=sg['q'], goal_ctrl=sg['ctrl'], goal_L=sg['L'], goal_fit_q=fg['qf'], goal_fit_L=fg['L'], goal_req_L=Lreq, base=base, finger_names=np.array(fn),
                    start_D=s0['D'], goal_D=sg['D'], meta=json.dumps(meta))
print('wrote', a.out+'_poses.npz')
