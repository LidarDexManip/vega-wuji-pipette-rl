"""(11-26) Final holding target for the glove p01 line: the v15 final grip (the real-robot csv grip and the pipette pose in the hand that this
grip physically holds, sim-verified 11-17) placed in the glove task's scene (layer: TASK EXPORT helper; read by rl/vega_extras.py extras.goal.target).

User (11-26): "put the final pose as v15, and final pose target in AMP to be both hand pose and pipette relative position to the hand".
  rel    pipette in the right-wrist frame = the v15 task's LAST frame (inv(W) @ O)
  q      the 20 right finger joints of the v15 last frame (within 1.8 deg of the csv's real_reached_rad)
  W      right-wrist pose in the world: position = the glove reference's last wrist position (+ --lift-mm up if the pipette would hit the
         table), orientation = the one that keeps the pipette as upright as the glove end (spin psi about the world vertical) and is closest
         to the glove end wrist orientation, among those the right arm reaches (IK <= 1 mm + 1 deg, joint margin >= --margin-deg)
  qpos   the full scene pose (glove last frame + IK arm + v15 fingers + the pipette at W @ rel), for checks and as a later reference end

  .venv-rl-head/bin/python -I tracker/glove_final_target.py tasks/task_p01_pickup_glove1_sdkt tasks/task_p01_pickup_v15 tracker/grips/p01_glove_final_v15.npz
"""
import argparse, json, math, sys
from pathlib import Path
import numpy as np, mujoco, torch
from scipy.spatial.transform import Rotation as Rot
HERE = Path(__file__).resolve().parent; V = HERE.parent; sys.path[:0] = [str(HERE), str(V/'rl'), str(V/'common')]
import vega_extras as X

p = argparse.ArgumentParser(); p.add_argument('glove', type=Path); p.add_argument('v15', type=Path); p.add_argument('out', type=Path)
p.add_argument('--margin-deg', type=float, default=10.); p.add_argument('--clear-mm', type=float, default=15., help='pipette lowest point above the table top')
p.add_argument('--psi-step', type=float, default=2.)
p.add_argument('--mirror', action='store_true', help='(11-26, left-hand line, user: "the final pose for both hand and pipette should be mirrored to left hand '
               'version") the V15 grip mirrored to the other hand: rel -> S rel S (S = diag(1, -1, 1); the left wrist frame = S R_right S), the finger joints '
               'the same values (the hands mirror with equal joint values); GLOVE is then a relabelled left task (tracker/make_lr_template.py: its '
               'right_* = the physical left hand)')
p.add_argument('--upright', action='store_true', help='(11-26) the target pipette orientation = the GLOVE end one turned to vertical (minimal rotation), '
               'then spun about the vertical (v15 itself ends upright; a tilted reference end would otherwise tilt the target)')
a = p.parse_args()


def last(task):
    m = mujoco.MjModel.from_xml_path(str(task/'scene.xml')); d = mujoco.MjData(m); r = np.load(task/'reference.npz')
    d.qpos[:] = r['qpos_ref'][-1]; mujoco.mj_kinematics(m, d)
    P = lambda b: np.r_[np.c_[d.xmat[m.body(b).id].reshape(3, 3), d.xpos[m.body(b).id]], [[0, 0, 0, 1]]]
    return m, d, r, P('right_wrist'), P('right_object')


mg, dg, rg, Wg, Og = last(a.glove); m5, d5, r5, W5, O5 = last(a.v15)
rel = np.linalg.inv(W5)@O5
if a.mirror: S4 = np.diag([1., -1, 1, 1]); rel = S4@rel@S4
Og_up = Og.copy()
if a.upright: Og_up[:3, :3] = Rot.align_vectors([[0., 0, 1]], [Og[:3, 2]])[0].as_matrix()@Og[:3, :3]
fn =[m5.joint(j).name for j in range(m5.njnt) if m5.joint(j).name.startswith(('r_thumb', 'r_index', 'r_middle', 'r_ring', 'r_pinky'))]
q5 = np.array([d5.qpos[m5.jnt_qposadr[m5.joint(n).id]] for n in fn])
geo = lambda R1, R2: math.degrees(math.acos(np.clip((np.trace(R1.T@R2)-1)/2, -1, 1)))

# table top and the pipette's lowest point (geom AABB corners in the body frame)
ob = mg.body('right_object').id; tg = [g for g in range(mg.ngeom) if mg.geom(g).name.startswith('furn_table')]
mujoco.mj_forward(mg, dg); z_table = max(dg.geom_xpos[g][2]+mg.geom_size[g][2] for g in tg if mg.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX) if tg else None
def lowest(O):
    zs = []
    for g in range(mg.ngeom):
        if mg.geom_bodyid[g] != ob: continue
        c = mg.geom_aabb[g][:3]; h = mg.geom_aabb[g][3:]; Rl = np.eye(3); pl = np.zeros(3)
        # geom pose in the body frame
        Rl = Rot.from_quat(mg.geom_quat[g][[1, 2, 3, 0]]).as_matrix(); pl = mg.geom_pos[g]
        for sx in (-1, 1):
            for sy in (-1, 1):
                for sz in (-1, 1): zs.append((O[:3, :3]@(pl+Rl@(c+h*np.array([sx, sy, sz])))+O[:3, 3])[2])
    return min(zs)

ik = X._IK(mg, 'cpu'); qa = ik.qadr['R']; q_end = torch.as_tensor(dg.qpos[qa], dtype=torch.float32)[None]
lo, hi = ik.lo['R'], ik.hi['R']
cands = []
for psi in np.arange(0., 360., a.psi_step):
    Rz = Rot.from_euler('z', psi, degrees=True).as_matrix(); RO = Rz@Og_up[:3, :3]; RW = RO@rel[:3, :3].T
    W = np.eye(4); W[:3, :3] = RW; W[:3, 3] = Wg[:3, 3]
    cands.append((geo(RW, Wg[:3, :3]), psi, W))
cands.sort(key=lambda c: c[0])
best = None
for dw, psi, W in cands[:60]:
    for lift in np.arange(0., .201, .01):
        Wl = W.copy(); Wl[:3, 3] += [0, 0, lift]; O = Wl@rel
        if z_table is not None and lowest(O)-z_table < a.clear_mm*1e-3: continue
        T_ = torch.as_tensor(Wl, dtype=torch.float32)[None]
        seeds = torch.cat([q_end, lo+(hi-lo)*torch.rand(31, 7, generator=torch.Generator().manual_seed(0))])
        qs, rp, rr = ik.solve('R', T_.expand(len(seeds), 4, 4), seeds, seeds, iters=200, lam=.03, k_null=0.)
        c = (rp*1e3+rr*57.3); mgn = torch.rad2deg(torch.minimum(qs-lo, hi-qs).min(1).values)
        ok = (c <= 1.) & (mgn >= a.margin_deg)
        if not ok.any(): continue
        j = int(torch.where(ok, (qs-q_end).abs().sum(1), torch.full_like(c, 1e9)).argmin())
        best = dict(psi=float(psi), dw_deg=dw, lift_m=float(lift), W=Wl, O=O, q_arm=qs[j].numpy(), ik_cost=float(c[j]), margin_deg=float(mgn[j]),
                    arm_change_deg=float(torch.rad2deg((qs[j]-q_end[0]).abs()).max()))
        break
    if best: break
if best is None: raise SystemExit('no reachable placement of the v15 grip at the glove end')

# full pose and contact check
d = mujoco.MjData(mg); d.qpos[:] = dg.qpos; d.qpos[qa] = best['q_arm']
for n, v in zip(fn, q5): d.qpos[mg.jnt_qposadr[mg.joint(n).id]] = v
pl_ = float(d5.qpos[m5.jnt_qposadr[m5.joint('pipette_plunger').id]]); d.qpos[mg.jnt_qposadr[mg.joint('pipette_plunger').id]] = pl_   # the v15 plunger state (thumb on the cap)
oa = int(mg.jnt_qposadr[mg.joint('right_object_joint').id]); O = best['O']
d.qpos[oa:oa+3] = O[:3, 3]; d.qpos[oa+3:oa+7] = Rot.from_matrix(O[:3, :3]).as_quat()[[3, 0, 1, 2]]; mujoco.mj_forward(mg, d)
Wc = np.r_[np.c_[d.xmat[mg.body('right_wrist').id].reshape(3, 3), d.xpos[mg.body('right_wrist').id]], [[0, 0, 0, 1]]]
pen = {}
for cn in d.contact[:d.ncon]:
    if cn.dist < -.001:
        k_ = '|'.join(sorted(mg.body(int(mg.geom_bodyid[g])).name for g in cn.geom)); pen[k_] = min(pen.get(k_, 0.), float(cn.dist)*1e3)
info = {k: best[k] for k in ('psi', 'dw_deg', 'lift_m', 'ik_cost', 'margin_deg', 'arm_change_deg')}
info.update(plunger_m=pl_, wrist_fk_err_mm=float(np.linalg.norm(Wc[:3, 3]-best['W'][:3, 3])*1e3), wrist_fk_err_deg=geo(Wc[:3, :3], best['W'][:3, :3]),
            tilt_deg=math.degrees(math.acos(np.clip(O[2, 2], -1, 1))), glove_end_tilt_deg=math.degrees(math.acos(np.clip(Og[2, 2], -1, 1))),
            pipette_low_above_table_mm=(lowest(O)-z_table)*1e3 if z_table is not None else None,
            pipette_shift_from_glove_end_mm=float(np.linalg.norm(O[:3, 3]-Og[:3, 3])*1e3), wrist_shift_mm=float(np.linalg.norm(best['W'][:3, 3]-Wg[:3, 3])*1e3),
            fingers_vs_glove_end_deg=float(np.degrees(np.abs(q5-np.array([dg.qpos[mg.jnt_qposadr[mg.joint(n).id]] for n in fn]))).mean()),
            penetrations_mm={k: round(v, 1) for k, v in sorted(pen.items(), key=lambda kv: kv[1])[:12]}, sources=[str(a.glove), str(a.v15)], mirror=a.mirror, upright=a.upright)
a.out.parent.mkdir(parents=True, exist_ok=True)
np.savez(a.out, W=best['W'], rel=rel, O=O, q=q5, names=np.array(fn), qpos=d.qpos.copy(), info=json.dumps(info))
print(json.dumps(info, indent=1)); print('wrote', a.out)
