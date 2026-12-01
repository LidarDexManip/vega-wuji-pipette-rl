"""(11-19) Spread the middle and ring fingers for the table grasp of the p01 pickup (user: "the initial touching should have the middle and ring
finger spread out a bit"; = the first grasp on the table, kept through the lift until the regrasp). KINEMATIC reference edit of SRC:
  r_middle_finger_mcp_abd += --spread[0], r_ring_finger_mcp_abd += --spread[1] (signs: -middle / +ring opens the gap between them), ramped in
  (smoothstep) over --ramp-s during the approach (before the first touch), held until --until-s, ramped out over --out-s (the regrasp built on
  top of this, tracker/quick_regrasp.py, starts at --until-s and takes over the fingers there).
  Contact-limited: where a spread finger would go into the pipette, the table or its neighbour finger (signed distance < -tol), its flexion
  (mcp_flex, pip, dip) is backed off along (q -> q*(1-b)) until clear.
Commands: the new qpos + SRC's command offset; ctrl_sim columns of the changed joints re-sampled.
   spread_fingers.py SRC DST [--spread -.15 .15 --ramp-s 3 4.5 --until-s 12 --out-s .5 --tol-mm .5]"""
import argparse, json, shutil
from pathlib import Path
import numpy as np, mujoco

p = argparse.ArgumentParser(); p.add_argument('src', type=Path); p.add_argument('dst', type=Path)
p.add_argument('--spread', type=float, nargs=2, default=[-.15, .15]); p.add_argument('--ramp-s', type=float, nargs=2, default=[3., 4.5])
p.add_argument('--until-s', type=float, default=12.); p.add_argument('--out-s', type=float, default=.5); p.add_argument('--tol-mm', type=float, default=.5)
A = p.parse_args()
r = dict(np.load(A.src/'reference.npz')); tj = json.loads((A.src/'task.json').read_text()); FPS = 100; dt = 1/FPS
m = mujoco.MjModel.from_xml_path(str(A.src/'scene.xml')); d = mujoco.MjData(m); Q0 = r['qpos_ref'].astype(float); nf = len(Q0); tn = np.arange(nf)*dt
adr = lambda j: int(m.jnt_qposadr[m.joint(j).id])
coll = lambda g: bool(m.geom_contype[g] or m.geom_conaffinity[g])
pipb = {m.body(n).id for n in ('right_object', 'pipette_plunger', 'plunger_carrier')}; PG = [g for g in range(m.ngeom) if m.geom_bodyid[g] in pipb and coll(g)]
ENV = [g for g in range(m.ngeom) if coll(g) and m.geom_bodyid[g] == 0]   # world geoms: the table
FG = {f: [g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name.startswith('right_'+f) and coll(g)] for f in ('index_finger', 'middle_finger', 'ring_finger', 'pinky')}
NB = {'middle_finger': 'index_finger', 'ring_finger': 'pinky'}; ft = np.zeros(6)


def clear(f):
    best = .01
    for g1 in FG[f]:
        for g2 in PG+ENV+FG[NB[f]]:
            if np.linalg.norm(d.geom_xpos[g1]-d.geom_xpos[g2])-m.geom_rbound[g1]-m.geom_rbound[g2] > best: continue
            best = min(best, mujoco.mj_geomDistance(m, d, g1, g2, best, ft))
    return best


sm = lambda x: (lambda u: u*u*(3-2*u))(np.clip(x, 0, 1))
w = sm((tn-A.ramp_s[0])/(A.ramp_s[1]-A.ramp_s[0]))*(1-sm((tn-A.until_s)/A.out_s))
Qn = Q0.copy(); back = {f: np.zeros(nf) for f in NB}; TOL = -A.tol_mm/1000
for f, s in zip(NB, A.spread): Qn[:, adr(f'r_{f}_mcp_abd')] += w*s
fl = {f: [adr(f'r_{f}_{j}') for j in ('mcp_flex', 'pip', 'dip')] for f in NB}
for k in np.flatnonzero(w > 0):
    d.qpos[:] = Qn[k]; mujoco.mj_kinematics(m, d)
    for f in NB:
        base = Qn[k, fl[f]].copy(); b = 0.
        d0 = clear(f)
        d.qpos[:] = Q0[k]; mujoco.mj_kinematics(m, d); d_src = clear(f); d.qpos[:] = Qn[k]; mujoco.mj_kinematics(m, d)
        lim = min(TOL, d_src-.0005)   # never demand more clearance than SRC itself had
        while d0 < lim and b < .6:
            b += .02; d.qpos[fl[f]] = base*(1-b); mujoco.mj_kinematics(m, d); d0 = clear(f)
        Qn[k, fl[f]] = base*(1-b); back[f][k] = b
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
for f in NB:   # smooth the back-off in time (no frame-to-frame jumps); the flexion before back-off is SRC's (only abduction was changed)
    bs = gaussian_filter1d(maximum_filter1d(back[f], 15), 4); Qn[:, fl[f]] = Q0[:, fl[f]]*(1-bs[:, None]); back[f] = bs
out = dict(r); out['qpos_ref'] = Qn.astype(r['qpos_ref'].dtype)
import sys; sys.path[:0] = [str(Path(__file__).resolve().parent)]; import build_kin_task as BK
out['qvel_ref'] = BK.qvel_from_qpos(m, Qn, dt)
an = [str(x) for x in r['actuator_names']]; C0 = r['controls'].astype(float); C = C0.copy()
ts = r['sim_times'] if 'sim_times' in r else np.arange(len(r['ctrl_sim']))*float(r['sim_dt']); cs = r['ctrl_sim'].astype(float).copy()
ch = [j for f in NB for j in [f'r_{f}_mcp_abd']+[f'r_{f}_{x}' for x in ('mcp_flex', 'pip', 'dip')]]
for jn in ch:
    i = an.index(jn); C[:, i] = Qn[:, adr(jn)]+(C0[:, i]-Q0[:, adr(jn)]); cs[:, i] += np.interp(ts, tn, C[:, i]-C0[:, i])
out['controls'] = C.astype(r['controls'].dtype); out['ctrl_sim'] = cs.astype(r['ctrl_sim'].dtype)
if A.dst.exists(): shutil.rmtree(A.dst)
shutil.copytree(A.src, A.dst, ignore=shutil.ignore_patterns('valid_starts*', 'audit*', 'regrasp_report.json'))
np.savez_compressed(A.dst/'reference.npz', **out)
# report: clearance (mm) of middle / ring to pipette+table+neighbour, gap between their tips, flexion back-off
mb, rb = m.body('right_middle_finger_distal').id, m.body('right_ring_finger_distal').id; rep = {}
for t in (4.5, 5.75, 6.5, 8., 10., 11.9):
    k = int(round(t*FPS)); row = {}
    for lab, Q in (('src', Q0), ('new', Qn)):
        d.qpos[:] = Q[k]; mujoco.mj_kinematics(m, d)
        row[lab] = {'gap_mm': round(1000*float(np.linalg.norm(d.xpos[mb]-d.xpos[rb])), 1), 'middle_mm': round(1000*clear('middle_finger'), 1), 'ring_mm': round(1000*clear('ring_finger'), 1)}
    row['backoff'] = [round(float(back[f][k]), 2) for f in NB]; rep[str(t)] = row
tj['spread_fingers'] = {'from': str(A.src), 'spread_rad': A.spread, 'ramp_s': A.ramp_s, 'until_s': A.until_s, 'out_s': A.out_s, 'report': rep}
tj['mode'] = tj.get('mode', '')+'; (11-19) middle / ring spread %+.2f / %+.2f rad for the table grasp (tracker/spread_fingers.py)' % tuple(A.spread)
(A.dst/'task.json').write_text(json.dumps(tj, indent=1, default=float)+'\n')
print(A.dst, json.dumps(rep))
