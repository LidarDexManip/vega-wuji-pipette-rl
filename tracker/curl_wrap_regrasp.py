"""(11-19) Finger choreography for the p01 regrasp (user, on the v16 reference: "at around the 12-second mark, curl the index finger and thumb
inward while extending the other fingers to wrap around and secure the pipette"). KINEMATIC reference edit: the arms, the pipette and every
non-finger joint stay exactly as in SRC (v16: the arm swing turns the pipette ~76 deg in the hand over ~13.3-15 s); only the right-hand fingers
change in [t0, join end]:
  thumb + index     curl inward from SRC's own finger motion (the base) toward a curled pose (flexion joints near their limits, the base's
                    abduction / thumb CMC kept) until they touch the pipette (contact-seeking closure, each frame: the largest curl that keeps the
                    finger clear, signed distance >= -tol, the thumb also clear of the index), from --t0 over --curl-s; they keep the pipette pinched
                    while it turns and while the others are open, and release back to SRC (thumb onto the cap, index in the hook) over --join-s
  middle/ring/pinky extend to an open pose over --open-s, stay open while the pipette turns, then close toward the final grip over --close-s,
                    contact-limited the same way (they stop where they touch the pipette)
  all fingers       blend into SRC over --join-s (SRC from there on)
Finger commands = the new finger qpos + SRC's command offset (squeeze), faded to 0 while a finger is open; ctrl_sim finger columns re-sampled
in the window. contact_ref.npz / valid_starts are NOT rebuilt here: tracker/build_kin_contact_ref.py and rl/audit_starts.py next.
   curl_wrap_regrasp.py SRC DST [--t0 12 --curl-s 12 12.6 --open-s 12 12.7 --close-s 15 15.9 --join-s 15.9 16.4 --tol-mm 0.5]"""
import argparse, json, shutil, sys
from pathlib import Path
import numpy as np, mujoco
HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE.parent/'rl')]
import build_kin_task as BK

p = argparse.ArgumentParser(); p.add_argument('src', type=Path); p.add_argument('dst', type=Path)
p.add_argument('--t0', type=float, default=12.); p.add_argument('--curl-s', type=float, nargs=2, default=[12., 12.6])
p.add_argument('--open-s', type=float, nargs=2, default=[12., 12.7]); p.add_argument('--close-s', type=float, nargs=2, default=[15., 15.9])
p.add_argument('--join-s', type=float, nargs=2, default=[15.9, 16.4]); p.add_argument('--tol-mm', type=float, default=.5)
p.add_argument('--open-pose', type=float, nargs=3, default=[0., .1, .05])   # mcp_flex, pip, dip of the extended fingers (abduction kept)
A = p.parse_args()
r = dict(np.load(A.src/'reference.npz')); tj = json.loads((A.src/'task.json').read_text()); FPS = 100; dt = 1/FPS
m = mujoco.MjModel.from_xml_path(str(A.src/'scene.xml')); d = mujoco.MjData(m); Q0 = r['qpos_ref'].astype(float); nf = len(Q0); tn = np.arange(nf)*dt
FING = {'thumb': ('r_thumb_cmc_flex', 'r_thumb_cmc_abd', 'r_thumb_mcp', 'r_thumb_ip')}
for f in ('index_finger', 'middle_finger', 'ring_finger', 'pinky'): FING[f] = tuple(f'r_{f}_{j}' for j in ('mcp_flex', 'mcp_abd', 'pip', 'dip'))
QA = {f: [int(m.jnt_qposadr[m.joint(j).id]) for j in js] for f, js in FING.items()}
body = lambda f: {m.body(f'right_{f}_{s}').id for s in ('proximal', 'proximal_abd', 'middle', 'distal')}
coll = lambda g: bool(m.geom_contype[g] or m.geom_conaffinity[g])
FG = {f: [g for g in range(m.ngeom) if m.geom_bodyid[g] in body(f) and coll(g)] for f in FING}
pipb = {m.body(n).id for n in ('right_object', 'pipette_plunger', 'plunger_carrier')}; PG = [g for g in range(m.ngeom) if m.geom_bodyid[g] in pipb and coll(g)]
ft = np.zeros(6)


def dist(f, others):   # min signed distance (m) of finger f's links to the pipette (+ other fingers' links), broad phase on bounding spheres
    best = .05
    for g1 in FG[f]:
        for g2 in others:
            if np.linalg.norm(d.geom_xpos[g1]-d.geom_xpos[g2])-m.geom_rbound[g1]-m.geom_rbound[g2] > best: continue
            best = min(best, mujoco.mj_geomDistance(m, d, g1, g2, best, ft))
    return best


k0, kj0, kj1 = (int(round(x*FPS)) for x in (A.t0, A.join_s[0], A.join_s[1]))
H = {f: Q0[k0, QA[f]] for f in FING}; Fp = {f: Q0[kj1, QA[f]] for f in FING}
O = {f: np.array([A.open_pose[0], H[f][1], A.open_pose[1], A.open_pose[2]]) for f in FING}
sm = lambda x: (lambda u: u*u*(3-2*u))(np.clip(x, 0, 1))
TOL = -A.tol_mm/1000; Qn = Q0.copy()
lead, rest = ('index_finger', 'thumb'), ('middle_finger', 'ring_finger', 'pinky')
CURL = {'index_finger': ([0, 2, 3], [1.5, 1.9, 1.3]), 'thumb': ([2, 3], [1.45, 1.3])}   # curled flexion (joint index in the finger, value)
al = {f: 0. for f in FING}; log = {f: [] for f in FING}


def advance(f, k, path, a_prev, a_cmd, others):
    """largest progress in [a_prev, a_cmd] reachable from a_prev in steps <= .02 with the finger clear (>= TOL); retreats if a_prev itself is
    no longer clear (the pipette moved into the finger)"""
    def ok(a):
        d.qpos[QA[f]] = path(a); mujoco.mj_kinematics(m, d); return dist(f, others) >= TOL
    a = a_prev
    if a > a_cmd: a = a_cmd
    if not ok(a):
        while a > 0 and not ok(a): a = max(0., a-.02)
        return a
    while a < a_cmd-1e-9:
        b = min(a_cmd, a+.02)
        if not ok(b): break
        a = b
    return a


for k in range(k0, kj1+1):
    t = tn[k]; d.qpos[:] = Qn[k]
    acmd = float(sm((t-A.curl_s[0])/(A.curl_s[1]-A.curl_s[0])))*(1-float(sm((t-A.join_s[0])/(A.join_s[1]-A.join_s[0]))))
    for f in lead:   # the index first, then the thumb (kept clear of the index too)
        oth = PG+(FG['index_finger'] if f == 'thumb' else []); B = Q0[k, QA[f]]; Cu = B.copy(); Cu[CURL[f][0]] = CURL[f][1]
        al[f] = advance(f, k, lambda a, B=B, Cu=Cu: B+a*(Cu-B), al[f], acmd, oth)
        Qn[k, QA[f]] = B+al[f]*(Cu-B); d.qpos[QA[f]] = Qn[k, QA[f]]
    for f in rest:
        if t < A.close_s[0]:   # opening: moves away from the pipette
            q = H[f]+sm((t-A.open_s[0])/(A.open_s[1]-A.open_s[0]))*(O[f]-H[f])
        else:
            al[f] = advance(f, k, lambda a, f=f: O[f]+a*(Fp[f]-O[f]), al[f], float(sm((t-A.close_s[0])/(A.close_s[1]-A.close_s[0]))), PG)
            q = O[f]+al[f]*(Fp[f]-O[f])
        Qn[k, QA[f]] = q; d.qpos[QA[f]] = q
    if k >= kj0:   # join SRC
        w = float(sm((k-kj0)/max(1, kj1-kj0)))
        for f in FING: Qn[k, QA[f]] = (1-w)*Qn[k, QA[f]]+w*Q0[k, QA[f]]
    mujoco.mj_kinematics(m, d)
    d.qpos[:] = Qn[k]; mujoco.mj_kinematics(m, d)
    for f in FING: log[f].append((round(t, 2), round(1000*dist(f, PG), 1), round(al.get(f, 0.), 3)))
out = dict(r); out['qpos_ref'] = Qn.astype(r['qpos_ref'].dtype); out['qvel_ref'] = BK.qvel_from_qpos(m, Qn, dt)
# commands: new qpos + SRC's offset (fading to 0 while a finger is open)
an = [str(x) for x in r['actuator_names']]; C0 = r['controls'].astype(float); C = C0.copy()
win = np.arange(k0, kj1+1)
for f in FING:
    for jn, qa in zip(FING[f], QA[f]):
        i = an.index(jn); off = C0[:, i]-Q0[:, qa]
        if f in lead: o = np.interp(tn[win], [tn[k0], tn[kj1]], [off[k0], off[kj1]])
        else: o = np.interp(tn[win], [A.open_s[0], A.open_s[1], A.close_s[0], tn[kj1]], [off[k0], 0., 0., off[kj1]])
        C[win, i] = Qn[win, qa]+o
out['controls'] = C.astype(r['controls'].dtype)
ts = r['sim_times'] if 'sim_times' in r else np.arange(len(r['ctrl_sim']))*float(r['sim_dt']); cs = r['ctrl_sim'].astype(float).copy()
sw = (ts >= tn[k0]) & (ts <= tn[kj1]); fi = [an.index(j) for js in FING.values() for j in js]
gap = max(float(np.abs(np.interp(ts[sw], tn, C0[:, i])-cs[sw, i]).max()) for i in fi)   # SRC's own ctrl_sim vs its 100 Hz commands
for i in fi: cs[sw, i] = np.interp(ts[sw], tn, C[:, i])
out['ctrl_sim'] = cs.astype(r['ctrl_sim'].dtype)
if A.dst.exists(): shutil.rmtree(A.dst)
shutil.copytree(A.src, A.dst, ignore=shutil.ignore_patterns('valid_starts*', 'audit*', 'regrasp_report.json'))
np.savez_compressed(A.dst/'reference.npz', **out)
summ = {}
for f in FING:
    L = np.array([x[1] for x in log[f]]); ts_ = np.array([x[0] for x in log[f]])
    summ[f] = {'min_dist_mm': float(L.min()), 'touching_s(<=1mm)': round(float((L <= 1.).sum())*dt, 2),
               'progress_at': {str(x): float(log[f][int(round((x-A.t0)*FPS))][2]) for x in (12.5, 13., 13.5, 14., 14.5, 15., 15.5) if x <= tn[kj1]}}
tj['curl_wrap_regrasp'] = {'from': str(A.src), 't0_s': A.t0, 'curl_s': A.curl_s, 'open_s': A.open_s, 'close_s': A.close_s, 'join_s': A.join_s,
    'tol_mm': A.tol_mm, 'open_pose': A.open_pose, 'src_ctrl_sim_vs_controls_gap': round(gap, 4), 'fingers': summ,
    'note': '(11-19) kinematic finger re-choreography; arms / pipette unchanged; rebuild contact_ref (tracker/build_kin_contact_ref.py) and valid starts (rl/audit_starts.py) before training'}
tj['mode'] = tj.get('mode', '')+'; (11-19) regrasp fingers: thumb+index curl in from %.1f s, middle/ring/pinky open then re-wrap (tracker/curl_wrap_regrasp.py)' % A.t0
(A.dst/'task.json').write_text(json.dumps(tj, indent=1, default=float)+'\n')
print(A.dst, 'src ctrl_sim vs controls gap', round(gap, 4)); print(json.dumps(summ, indent=0))
