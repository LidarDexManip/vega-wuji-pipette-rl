"""(12-17, user: "could you use the new wuji hand 2.1 glove version: https://github.com/wuji-technology/wuji-description" for future training)
Final holding target (extras.goal.target) of the pickup line moved onto the glove-cover hand (tracker/glove_hand.py scene, Wuji Hand 2.1 glove,
repo v2026.12.7). The bare-hand target (tracker/glove_final_target.py, e.g. p01_left4v_final_v15m.npz) puts the pipette 12 mm into the glove's
palm covers (thenar / adductor + thumb palm cover), so its grip is refitted in the glove scene and its wrist re-turned to keep the pipette upright:

  grip   skills/hand_pose_grip.py HandFit on the glove scene: base = the target's 20 finger joints, L0 = its pipette-in-wrist pose; free = 2
         cross-axis shifts + 2 tilts of the pipette + 20 finger offsets (axial position and roll about the pipette axis kept); residuals = palm +
         5 distal links touch (-> -0.3 mm), no other link / self pair deeper than 0.2 mm, offsets small (flex sigma 0.2 rad, spread 0.1, weight 0.3).
  W      the target wrist turned by the smallest rotation that makes the refitted pipette vertical again (pivot = the wrist), raised in 1 cm
         steps if the pipette's lowest point is < --clear-mm above the table; right arm by IK (<= 1 mm + 1 deg, joint margin >= --margin-deg).
  qpos   the target's full pose with the IK arm, the refitted fingers and the pipette at W @ rel.

   .venv-rl-head/bin/python -I tracker/glove_cover_goal.py tasks/task_p01L4vtecG_left_take4_pick tracker/grips/p01_left4v_final_v15m.npz \
       tracker/grips/p01_left4vG_final_v15m.npz
"""
import argparse, json, math, sys
from pathlib import Path
import numpy as np, mujoco, torch
from scipy.spatial.transform import Rotation as Rot
HERE = Path(__file__).resolve().parent; V = HERE.parent; sys.path[:0] = [str(HERE), str(V/'rl'), str(V/'common'), str(V/'skills')]
import vega_extras as X
from hand_pose_grip import HandFit

p = argparse.ArgumentParser(); p.add_argument('task', type=Path, help='glove scene (tracker/glove_hand.py output)')
p.add_argument('target', type=Path, help='bare-hand goal target npz (W, rel, O, q, names, qpos)'); p.add_argument('out', type=Path)
p.add_argument('--margin-deg', type=float, default=10.); p.add_argument('--clear-mm', type=float, default=15.)
a = p.parse_args()

g = np.load(a.target); names = [str(n) for n in g['names']]; info0 = json.loads(str(g['info']))
m = mujoco.MjModel.from_xml_path(str(a.task/'scene.xml')); d = mujoco.MjData(m)
fa = [int(m.jnt_qposadr[m.joint(n).id]) for n in names]
geo = lambda R1, R2: math.degrees(math.acos(np.clip((np.trace(R1.T@R2)-1)/2, -1, 1)))

# ---- grip refit (pipette in the wrist frame + fingers)
H = HandFit(m, d, fa, names, g['q'], sig_flex=.2, sig_abd=.1, w_reg=.3); H.use_arm(g['qpos'])
H.set(g['q'], g['rel']); D0 = H.dists()*1e3
f = H.fit(g['rel'].copy())
if not f['ok']: raise SystemExit(f'grip refit failed: touch {f["touch"]}, deep {f["deep"]*1e3:.2f} mm, gap {f["gap"]:.0f} deg')
rel, q = f['L'], f['qf']

# ---- wrist: smallest turn that makes the pipette vertical again, then the table clearance + IK
W0 = g['W']; O1 = W0@rel; Rfix = Rot.align_vectors([[0., 0, 1]], [O1[:3, 2]])[0].as_matrix()
W = W0.copy(); W[:3, :3] = Rfix@W0[:3, :3]
ob = m.body('right_object').id; tg = [k for k in range(m.ngeom) if m.geom(k).name.startswith('furn_table') and m.geom_type[k] == mujoco.mjtGeom.mjGEOM_BOX]
d.qpos[:] = g['qpos']; mujoco.mj_forward(m, d); z_table = max(d.geom_xpos[k][2]+m.geom_size[k][2] for k in tg) if tg else None


def lowest(O):
    zs = []
    for k in range(m.ngeom):
        if m.geom_bodyid[k] != ob: continue
        c, h = m.geom_aabb[k][:3], m.geom_aabb[k][3:]; Rl = Rot.from_quat(m.geom_quat[k][[1, 2, 3, 0]]).as_matrix(); pl = m.geom_pos[k]
        for s in np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).T.reshape(-1, 3): zs.append((O[:3, :3]@(pl+Rl@(c+h*s))+O[:3, 3])[2])
    return min(zs)


ik = X._IK(m, 'cpu'); qa = ik.qadr['R']; q_prev = torch.as_tensor(g['qpos'][qa], dtype=torch.float32)[None]; lo, hi = ik.lo['R'], ik.hi['R']
best = None
for lift in np.arange(0., .101, .01):
    Wl = W.copy(); Wl[:3, 3] += [0, 0, lift]; O = Wl@rel
    if z_table is not None and lowest(O)-z_table < a.clear_mm*1e-3: continue
    seeds = torch.cat([q_prev, lo+(hi-lo)*torch.rand(31, 7, generator=torch.Generator().manual_seed(0))])
    qs, rp, rr = ik.solve('R', torch.as_tensor(Wl, dtype=torch.float32)[None].expand(len(seeds), 4, 4), seeds, seeds, iters=200, lam=.03, k_null=0.)
    c = rp*1e3+rr*57.3; mgn = torch.rad2deg(torch.minimum(qs-lo, hi-qs).min(1).values); ok = (c <= 1.) & (mgn >= a.margin_deg)
    if not ok.any(): continue
    j = int(torch.where(ok, (qs-q_prev).abs().sum(1), torch.full_like(c, 1e9)).argmin())
    best = dict(lift_m=float(lift), W=Wl, O=O, q_arm=qs[j].numpy(), ik_cost=float(c[j]), margin_deg=float(mgn[j]),
                arm_change_deg=float(torch.rad2deg((qs[j]-q_prev[0]).abs()).max())); break
if best is None: raise SystemExit('no reachable upright placement of the refitted grip')

# ---- full pose + checks
d.qpos[:] = g['qpos']; d.qpos[qa] = best['q_arm']; d.qpos[fa] = q
oa = int(m.jnt_qposadr[m.joint('right_object_joint').id]); O = best['O']
d.qpos[oa:oa+3] = O[:3, 3]; d.qpos[oa+3:oa+7] = Rot.from_matrix(O[:3, :3]).as_quat()[[3, 0, 1, 2]]; mujoco.mj_forward(m, d)
Wc = np.r_[np.c_[d.xmat[m.body('right_wrist').id].reshape(3, 3), d.xpos[m.body('right_wrist').id]], [[0, 0, 0, 1]]]
pen = {}
for cn in d.contact[:d.ncon]:
    if cn.dist < -.001:
        k_ = '|'.join(sorted(m.body(int(m.geom_bodyid[k])).name for k in cn.geom)); pen[k_] = min(pen.get(k_, 0.), float(cn.dist)*1e3)
info = dict(source=str(a.target), task=str(a.task), source_info=info0,
            before_mm=dict(deepest=round(float(-D0.min()), 2), deepest_link=H.link[int(np.argmin(D0))]),
            grip_fit=dict(touch=f['touch'], deep_mm=round(f['deep']*1e3, 2), cage_gap_deg=round(float(f['gap']), 1), contact_volume_cm3=round(f['vol'], 1),
                          pipette_move_in_wrist_mm=np.round((rel[:3, 3]-g['rel'][:3, 3])*1e3, 2).tolist(), pipette_turn_in_wrist_deg=round(geo(g['rel'][:3, :3], rel[:3, :3]), 2),
                          finger_change_deg_mean_max=[round(float(np.degrees(np.abs(q-g['q'])).mean()), 2), round(float(np.degrees(np.abs(q-g['q'])).max()), 2)]),
            wrist_turn_deg=round(geo(W0[:3, :3], best['W'][:3, :3]), 2), wrist_shift_mm=round(float(np.linalg.norm(best['W'][:3, 3]-W0[:3, 3])*1e3), 2),
            **{k: best[k] for k in ('lift_m', 'ik_cost', 'margin_deg', 'arm_change_deg')},
            wrist_fk_err_mm=float(np.linalg.norm(Wc[:3, 3]-best['W'][:3, 3])*1e3), wrist_fk_err_deg=geo(Wc[:3, :3], best['W'][:3, :3]),
            tilt_deg=math.degrees(math.acos(np.clip(O[2, 2], -1, 1))), pipette_low_above_table_mm=(lowest(O)-z_table)*1e3 if z_table is not None else None,
            penetrations_mm={k: round(v, 1) for k, v in sorted(pen.items(), key=lambda kv: kv[1])[:12]})
a.out.parent.mkdir(parents=True, exist_ok=True)
np.savez(a.out, W=best['W'], rel=rel, O=O, q=q, names=np.array(names), qpos=d.qpos.copy(), info=json.dumps(info))
print(json.dumps(info, indent=1)); print('wrote', a.out)
