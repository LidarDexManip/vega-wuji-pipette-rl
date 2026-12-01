"""(11-20, user: "in the hold phase let the middle, ring and little fingers also stay on the pipette: after the pickup close them around the barrel")
KINEMATIC reference edit of SRC: between the pickup and the regrasp the chosen fingers (default middle / ring / pinky) close onto the pipette
and stay on it; everything else (the arms, the pipette's path, thumb / index, the regrasp and after) is SRC's.
  closure     per finger and frame, q(c) = q_src + c (q_curl - q_src) with q_curl = the flexion joints (mcp_flex, pip, dip) at their upper limits
              and the abduction at SRC's final-grip value; c* = the first contact when marching c up from 0: the largest c before the signed distance to the pipette is >= --gap-mm
              (bisection; also >= 0 to the other hand links), eroded (running minimum over --erode-s) and smoothed in time
  envelope    0 -> 1 over [--from-s, --from-s + --close-s] (min-jerk), 1 to --until-s, 1 -> 0 over --release-s (back to SRC's own regrasp, which
              starts by opening these fingers)
  commands    controls / ctrl_sim of those joints get the qpos change added (additive delta, so SRC's command structure is kept) plus --squeeze
              rad on the flexion joints times the envelope (finger PD kp 4 Nm/rad: 0.08 rad ~ 0.3 Nm per joint of grip)
qvel_ref is recomputed; contact_ref.npz / valid_starts are NOT rebuilt here (tracker/build_kin_contact_ref.py, rl/audit_starts.py next).
   wrap_hold.py SRC DST [--fingers middle_finger ring_finger pinky --from-s 6.5 --close-s 0.4 --until-s 14.2 --release-s 0.15 --gap-mm -0.3]"""
import argparse, json, shutil, sys
from pathlib import Path
import numpy as np, mujoco
from scipy.ndimage import gaussian_filter1d, minimum_filter1d
HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE.parent/'rl')]
import build_kin_task as BK

p = argparse.ArgumentParser(); p.add_argument('src', type=Path); p.add_argument('dst', type=Path)
p.add_argument('--fingers', nargs='+', default=['middle_finger', 'ring_finger', 'pinky']); p.add_argument('--from-s', type=float, default=6.5)
p.add_argument('--close-s', type=float, default=.4); p.add_argument('--until-s', type=float, default=14.2); p.add_argument('--release-s', type=float, default=.15)
p.add_argument('--gap-mm', type=float, default=-.3); p.add_argument('--squeeze', type=float, default=.08); p.add_argument('--erode-s', type=float, default=.1)
p.add_argument('--smooth-s', type=float, default=.03); p.add_argument('--final-s', type=float, default=16.); A = p.parse_args()
r = dict(np.load(A.src/'reference.npz')); m = mujoco.MjModel.from_xml_path(str(A.src/'scene.xml')); d = mujoco.MjData(m)
Q0 = r['qpos_ref'].astype(float); nf = len(Q0); FPS = 100; dt = 1/FPS; tn = np.arange(nf)*dt; ft = np.zeros(6)
coll = lambda g: bool(m.geom_contype[g] or m.geom_conaffinity[g])
pipb = {m.body(n).id for n in ('right_object', 'pipette_plunger', 'plunger_carrier')}; PG = [g for g in range(m.ngeom) if m.geom_bodyid[g] in pipb and coll(g)]
hand = set(); wb = m.body('right_wrist').id
for b in range(m.nbody):
    x = b
    while x > 0:
        if x == wb: hand.add(b); break
        x = int(m.body_parentid[x])
FG = {f: [g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name.startswith(f'right_{f}_') and coll(g)] for f in A.fingers}
OTHER = {f: [g for g in range(m.ngeom) if m.geom_bodyid[g] in hand and coll(g) and g not in FG[f]] for f in A.fingers}
J = {f: [int(m.jnt_qposadr[m.joint(f'r_{f}_{j}').id]) for j in ('mcp_flex', 'mcp_abd', 'pip', 'dip')] for f in A.fingers}
kf = int(round(A.final_s*FPS)); CURL = {}
for f in A.fingers:
    c_ = Q0[kf, J[f]].copy()
    for i, j in enumerate(('mcp_flex', 'mcp_abd', 'pip', 'dip')):
        if j != 'mcp_abd': c_[i] = m.jnt_range[m.joint(f'r_{f}_{j}').id][1]
    CURL[f] = c_


def clear(q, A_, B_, best=.02):
    d.qpos[:] = q; mujoco.mj_kinematics(m, d)
    for g1 in A_:
        for g2 in B_:
            if np.linalg.norm(d.geom_xpos[g1]-d.geom_xpos[g2])-m.geom_rbound[g1]-m.geom_rbound[g2] > best: continue
            best = min(best, mujoco.mj_geomDistance(m, d, g1, g2, best, ft))
    return best


k0, k1, k2 = (int(round(x*FPS)) for x in (A.from_s, A.until_s, A.until_s+A.release_s)); ks = np.arange(k0, k2+1); tg = A.gap_mm*1e-3
CS = {f: np.zeros(len(ks)) for f in A.fingers}
for f in A.fingers:
    for ii, k in enumerate(ks[::2]):
        o0 = min(0., clear(Q0[k], FG[f], OTHER[f]))   # the thick fingers already touch their neighbours at rest: do not make that worse by > 0.5 mm
        def ok(c):
            q = Q0[k].copy(); q[J[f]] = Q0[k, J[f]]+c*(CURL[f]-Q0[k, J[f]]); return clear(q, FG[f], PG) >= tg and clear(q, FG[f], OTHER[f]) >= o0-5e-4
        # march from c = 0 (the closure is NOT monotone: fully curled, a finger can end up past / inside the barrel), stop at the first
        # violation, then bisect between the last good and the first bad step
        if not ok(0.): CS[f][2*ii] = 0.; continue
        lo, hi = 0., None
        for c_ in np.arange(.025, 1.0001, .025):
            if ok(c_): lo = c_
            else: hi = c_; break
        if hi is not None:
            for _ in range(8):
                mid = .5*(lo+hi); lo, hi = (mid, hi) if ok(mid) else (lo, mid)
        CS[f][2*ii] = lo
    CS[f][1::2] = np.interp(ks[1::2], ks[::2], CS[f][::2])
    e = max(1, int(round(A.erode_s*FPS))); CS[f] = gaussian_filter1d(minimum_filter1d(CS[f], e, mode='nearest'), max(.5, A.smooth_s*FPS), mode='nearest')
mj = lambda x: (lambda v: v*v*v*(10-15*v+6*v*v))(np.clip(x, 0, 1))
env = np.where(tn[ks] <= A.until_s, mj((tn[ks]-A.from_s)/A.close_s), 1-mj((tn[ks]-A.until_s)/max(A.release_s, 1e-3)))
Qn = Q0.copy()
for f in A.fingers:
    c = CS[f]*env; Qn[ks[:, None], J[f]] = Q0[ks][:, J[f]]+c[:, None]*(CURL[f]-Q0[ks][:, J[f]])
an = [str(x) for x in r['actuator_names']]; C0 = r['controls'].astype(float); C = C0.copy()
for f in A.fingers:
    for jn, a in zip(('mcp_flex', 'mcp_abd', 'pip', 'dip'), J[f]):
        i = an.index(f'r_{f}_{jn}'); C[ks, i] += Qn[ks, a]-Q0[ks, a]+(A.squeeze*env if jn != 'mcp_abd' else 0.)
ts = r['sim_times'] if 'sim_times' in r else np.arange(len(r['ctrl_sim']))*float(r['sim_dt']); cs = r['ctrl_sim'].astype(float).copy()
for f in A.fingers:
    for jn in ('mcp_flex', 'mcp_abd', 'pip', 'dip'):
        i = an.index(f'r_{f}_{jn}'); cs[:, i] += np.interp(ts, tn, C[:, i]-C0[:, i])
out = dict(r); out['qpos_ref'] = Qn.astype(r['qpos_ref'].dtype); out['qvel_ref'] = BK.qvel_from_qpos(m, Qn, dt).astype(r['qvel_ref'].dtype)
out['controls'] = C.astype(r['controls'].dtype); out['ctrl_sim'] = cs.astype(r['ctrl_sim'].dtype)
if A.dst.exists(): shutil.rmtree(A.dst)
shutil.copytree(A.src, A.dst, ignore=shutil.ignore_patterns('valid_starts*', 'audit*', 'contact_ref*')); np.savez_compressed(A.dst/'reference.npz', **out)
# report: per finger gap to the pipette before / after, sampled
rep = {}
for f in A.fingers:
    g0 = [clear(Q0[k], FG[f], PG, .05)*1e3 for k in ks[::20]]; g1 = [clear(Qn[k], FG[f], PG, .05)*1e3 for k in ks[::20]]
    hold = tn[ks[::20]] <= A.until_s
    rep[f] = {'gap_mm_src_p50': round(float(np.median(np.array(g0)[hold])), 1), 'gap_mm_new_p50': round(float(np.median(np.array(g1)[hold])), 1),
              'gap_mm_new_min': round(float(min(g1)), 2), 'closure_c_p50': round(float(np.median(CS[f][tn[ks] <= A.until_s])), 2),
              'peak_joint_speed_rad_s': round(float(np.abs(np.diff(Qn[k0-5:k2+5][:, J[f]], axis=0)).max()/dt), 2)}
tj = json.loads((A.dst/'task.json').read_text())
tj['wrap_hold'] = {'from': str(A.src), **{k: v for k, v in vars(A).items() if k not in ('src', 'dst')}, 'report': rep, 'note': '(11-20) kinematic; rebuild contact_ref + valid starts'}
(A.dst/'task.json').write_text(json.dumps(tj, indent=1, default=str)+'\n'); print(json.dumps(rep, indent=1))
