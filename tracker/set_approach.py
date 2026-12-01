"""(11-18) A new APPROACH for a pickup task (user, after the 18 Nov hardware test: "the ready position should be hand fairly flat and a bit
higher above the table, it should be a slower approach to pipette motion and use the wrist camera to do the finer adjustment to the initial
grasp"). The source frames [0, join) (start pose, approach, hover, descent) are replaced by
  ready     hold0_s     the READY pose: the four fingers straight (thumb per --thumb), wrist ready_z_mm above the table, ready_back_mm back from
                        the hover point (against the fingers' horizontal direction), palm as at the hover (--flat turns it towards horizontal).
                        Why not palm-horizontal: the wrist camera (student mount) then looks 17 deg up and never sees the pipette; with the hover
                        orientation and 150 mm back / 200 mm up the pipette centre is in the lower image half (y ~ 0.55) at ~28 cm
  approach  approach_s  min-jerk to the source's hover pose (wrist straight line, rotation slerp); the fingers go to the pre-shape over the last
                        (1 - preshape_from) of it
  hover     hover_s     still above the pipette (the wrist cameras see it from ~10-15 cm: time for the fine correction of the start estimate)
  descend   descend_s   straight min-jerk descent onto the grasp pose (the source's pose at join, where the close starts)
and the source from join on follows, shifted in time. Arm: continuous IK along the new wrist path, solved BACKWARDS from the source's arm at join
(the joint is exact); arm commands = IK + the source's command offset at join; ctrl_sim arm columns get the task's baked arm-lag compensation
(task.json arm_lag_comp, the vega_extras.arm_comp_init filter) like the rest of the task. Per-frame arrays of the new frames (gates, phase,
contact_ref ...) are taken from the matching source frames. Only commands / kinematic targets: regenerate qpos_ref with rl/ref_from_rollout.py
(zero knots), then tracker/build_kin_contact_ref.py and rl/audit_starts.py. Config times (term_relax, inhand_fine, ...) shift by task.json
approach.shift_s.
   set_approach.py SRC_TASK DST_TASK [--ready-z-mm 200] [--hold0-s .3] [--approach-s 2] [--hover-s .5] [--descend-s 1] [--hover-k 125] [--join-k 190]"""
import argparse, json, math, shutil, sys
from pathlib import Path
import numpy as np, mujoco, torch
from scipy.signal import lfilter
from scipy.spatial.transform import Rotation as Rot, Slerp
HERE = Path(__file__).resolve().parent; V = HERE.parent; sys.path[:0] = [str(HERE), str(V/'rl'), str(V/'common')]
import build_demo_task as B
from build_demo_task import minjerk

p = argparse.ArgumentParser(); p.add_argument('src', type=Path); p.add_argument('dst', type=Path)
p.add_argument('--ready-z-mm', type=float, default=200., help='wrist height above the table top at the ready pose')
p.add_argument('--ready-back-mm', type=float, default=150., help='ready pose this far back from the hover point, against the fingers\' horizontal direction (the pipette then lies ahead of the fingers, in the wrist camera\'s view)')
p.add_argument('--flat', type=float, default=0., help='fraction of the palm rotation from the hover orientation to flat (1 = palm normal vertical: the wrist camera then looks 17 deg UP and cannot see the table)')
p.add_argument('--thumb', choices=['flat', 'preshape'], default='flat', help='thumb at the ready pose: straight beside the index, or as in the pre-shape')
p.add_argument('--spread', type=float, default=0., help='finger abduction at the ready pose (rad, index +, pinky -)')
p.add_argument('--hold0-s', type=float, default=.3); p.add_argument('--approach-s', type=float, default=2.); p.add_argument('--hover-s', type=float, default=.5)
p.add_argument('--descend-s', type=float, default=1.); p.add_argument('--preshape-from', type=float, default=.5)
p.add_argument('--hover-k', type=int, default=125, help='source frame of the hover pose (arm still, fingers pre-shaped)')
p.add_argument('--join-k', type=int, default=190, help='source frame where the descent has ended (the close starts)')
a = p.parse_args()

r = dict(np.load(a.src/'reference.npz')); tj = json.loads((a.src/'task.json').read_text()); nf = len(r['timestamps']); per = len(r['ctrl_sim'])//(nf-1)
assert len(r['ctrl_sim']) == (nf-1)*per
m = mujoco.MjModel.from_xml_path(str(a.src/'scene.xml')); d = mujoco.MjData(m); FPS = 100; sdt = float(r['sim_dt'])
an = [str(x) for x in r['actuator_names']]; ra = [an.index(f'R_arm_j{i}') for i in range(1, 8)]; rf = [i for i, n in enumerate(an) if n.startswith('r_')]
qa = np.array([int(m.jnt_qposadr[m.actuator_trnid[i, 0]]) for i in ra]); qf = np.array([int(m.jnt_qposadr[m.actuator_trnid[i, 0]]) for i in rf])
Q = r['qpos_ref'].astype(float); kh, kj = a.hover_k, a.join_k; wb = m.body('right_wrist').id
ztab = float(m.geom_pos[m.geom('furn_table_0').id, 2]+m.geom_size[m.geom('furn_table_0').id, 2])


def fk(q, fq=None):
    d.qpos[:] = q
    if fq is not None: d.qpos[qf] = fq
    mujoco.mj_kinematics(m, d); T = np.eye(4); T[:3, :3] = d.xmat[wb].reshape(3, 3); T[:3, 3] = d.xpos[wb]; return T


def tips(q, fq):
    d.qpos[:] = q; d.qpos[qf] = fq; mujoco.mj_kinematics(m, d)
    return np.array([d.site_xpos[m.site(f'right_{f}_tip').id] for f in ('index', 'middle', 'ring', 'pinky')])


# flat finger commands: flexion 0 (clipped to the joint range), abduction = spread pattern; thumb straight or as in the pre-shape
c_pre = r['controls'][kh, rf].astype(float).copy(); c_flat = c_pre.copy()
for j, i in enumerate(rf):
    n = an[i]; lo, hi = m.jnt_range[m.actuator_trnid[i, 0]]
    if n.startswith('r_thumb'):
        if a.thumb == 'flat': c_flat[j] = float(np.clip(0., lo, hi))
        continue
    if n.endswith('_abd'): c_flat[j] = {'index': a.spread, 'middle': a.spread/3, 'ring': -a.spread/3, 'pinky': -a.spread}[n.split('_')[1]]
    else: c_flat[j] = float(np.clip(0., lo, hi))
# palm normal (world) at the hover: the direction the four fingertips move when the MCPs flex (hand flat)
mcp = [j for j, i in enumerate(rf) if an[i].endswith('mcp_flex') and 'thumb' not in an[i]]; f2 = c_flat.copy(); f2[mcp] += .3
Wh = fk(Q[kh]); nW = (tips(Q[kh], f2)-tips(Q[kh], c_flat)).mean(0); nW /= np.linalg.norm(nW)
ax = np.cross(nW, [0, 0, -1.]); ang = math.asin(min(1., np.linalg.norm(ax))); ang = ang if nW[2] < 0 else math.pi-ang
R_al = Rot.from_rotvec(ax/max(1e-9, np.linalg.norm(ax))*ang*a.flat) if np.linalg.norm(ax) > 1e-9 else Rot.identity()
Wr = np.eye(4); Wr[:3, :3] = (R_al*Rot.from_matrix(Wh[:3, :3])).as_matrix(); fh = d.xpos[m.body('right_middle_finger_proximal').id]-d.xpos[wb]; fk(Q[kh]); fh = d.xpos[m.body('right_middle_finger_proximal').id]-d.xpos[wb]; fh[2] = 0; fh /= np.linalg.norm(fh)
Wr[:3, 3] = Wh[:3, 3]-a.ready_back_mm*1e-3*fh; Wr[2, 3] = ztab+a.ready_z_mm*1e-3
Wj = fk(Q[kj])
# new timeline
n0, n1, n2, n3 = (int(round(x*FPS)) for x in (a.hold0_s, a.approach_s, a.hover_s, a.descend_s)); ns = n0+n1+n2+n3; nn = ns+nf-kj; shift = (ns-kj)/FPS
W = np.zeros((ns, 4, 4)); FC = np.zeros((ns, len(rf))); src = np.zeros(ns, int)


def seg(T0, T1, u):
    T = np.eye(4); T[:3, 3] = (1-u)*T0[:3, 3]+u*T1[:3, 3]
    T[:3, :3] = Slerp([0, 1], Rot.from_matrix([T0[:3, :3], T1[:3, :3]]))(u).as_matrix(); return T


for i in range(ns):
    if i < n0: W[i] = Wr; FC[i] = c_flat; src[i] = 0
    elif i < n0+n1:
        x = (i-n0)/max(1, n1-1); W[i] = seg(Wr, Wh, float(minjerk(x))); wf = float(minjerk(np.clip((x-a.preshape_from)/max(1e-6, 1-a.preshape_from), 0, 1)))
        FC[i] = (1-wf)*c_flat+wf*c_pre; src[i] = int(round(x*kh))
    elif i < n0+n1+n2: W[i] = Wh; FC[i] = c_pre; src[i] = kh
    else:
        x = (i-n0-n1-n2+1)/n3; W[i] = seg(Wh, Wj, float(minjerk(x))); FC[i] = c_pre; src[i] = kh+int(round(x*(kj-kh)))
# arm IK backwards from the source's arm at join (continuous: no branch switch, exact joint)
tpl = B.load_template(); dev = 'cuda:0' if torch.cuda.is_available() else 'cpu'; arms = B.Arms(m, d, tpl.r, dev)
Wrev = np.concatenate([Wj[None], W[::-1]], 0)
qs, cost = arms.seq('R', Wrev[None], torch.as_tensor(Q[kj, qa], dtype=torch.float32, device=dev)[None], every=1, iters=20)
QA = qs[0].cpu().numpy()[1:][::-1].astype(float); cost = cost[0].cpu().numpy()[1:][::-1]
lo_, hi_ = arms.ik.lo['R'].cpu().numpy(), arms.ik.hi['R'].cpu().numpy(); marg = np.degrees(np.minimum(QA-lo_, hi_-QA).min())
qd = np.abs(np.gradient(QA, 1/FPS, axis=0)).max()
print(f'IK: max error {cost.max():.2f} mm+deg (ready pose {cost[0]:.2f}); joint-limit margin min {marg:.1f} deg; max joint speed {qd:.2f} rad/s')
assert cost.max() < 3., 'ready pose / path not reachable'
# per-frame arrays
out = {}
for k, v in r.items():
    if not isinstance(v, np.ndarray) or v.ndim == 0: out[k] = v; continue
    if v.shape[0] == nf: out[k] = np.concatenate([v[src], v[kj:]], 0)
    elif v.shape[0] == len(r['ctrl_sim']): out[k] = v   # below
    else: out[k] = v
out['timestamps'] = np.round(np.arange(nn)/FPS, 6); out['demo_time'] = np.r_[r['demo_time'][src], r['demo_time'][kj:]]
Qn = out['qpos_ref'].astype(float).copy()
for i in range(ns): Qn[i] = Q[src[i]]; Qn[i, qa] = QA[i]; Qn[i, qf] = FC[i]
ao = int(m.jnt_qposadr[m.joint('right_object_joint').id])
for i in range(ns): Qn[i, ao:ao+7] = Q[0, ao:ao+7]   # the pipette lies at rest
import build_kin_task as BK
out['qpos_ref'] = Qn.astype(np.float32); out['qvel_ref'] = BK.qvel_from_qpos(m, Qn, 1/FPS)
# commands: 100 Hz controls (observation) and sim-rate ctrl_sim (executed; arm columns compensated)
C = r['controls'].astype(float); Cn = np.concatenate([C[src], C[kj:]], 0)
Cn[:ns, ra] = QA+(C[kj, ra]-Q[kj, qa])[None]; Cn[:ns, rf] = FC; out['controls'] = Cn
ts_new = np.arange(ns*per)*sdt; tn = np.arange(ns)/FPS
cs_seg = np.stack([np.interp(ts_new, tn, Cn[:ns, i]) for i in range(len(an))], 1)
for i in range(len(an)):
    if i not in ra and i not in rf: cs_seg[:, i] = r['ctrl_sim'][kj*per, i]
comp = tj.get('arm_lag_comp')
if comp:   # vega_extras.arm_comp_init on [the new segment + the source's uncompensated commands after join]
    pad = int(.3/sdt); tail = np.stack([np.interp(kj/FPS+np.arange(1, pad+1)*sdt, r['timestamps'], C[:, i]) for i in ra], 1)
    nd = int(round(float(comp['delay_s'])/sdt))
    for jj, i in enumerate(ra):
        n = an[i]; bb = ('_arm_j3' in n or '_arm_j4' in n); tau = float(comp['tau_j34' if bb else 'tau_other']); al = float(comp['ff_j34' if bb else 'ff_other'])
        c = np.r_[cs_seg[:, i], tail[:, jj]]; w = c+tau*np.gradient(c, sdt); kk = 1.-math.exp(-sdt/(al*tau))
        u, _ = lfilter([kk], [1., -(1.-kk)], w, zi=[(1.-kk)*c[0]]); u = np.r_[u[nd:], np.repeat(u[-1], nd)]; cs_seg[:, i] = u[:ns*per]
# match the source's executed command at join exactly (its residual / compensation offsets), faded in over the descent
e = r['ctrl_sim'][kj*per, ra+rf]-cs_seg[-1, ra+rf]; fade = np.clip((ts_new-(n0+n1)/FPS)/max(sdt, (n2+n3)/FPS), 0, 1)
cs_seg[:, ra+rf] += fade[:, None]*e[None]
out['ctrl_sim'] = np.concatenate([cs_seg, r['ctrl_sim'][kj*per:]], 0).astype(r['ctrl_sim'].dtype); out['sim_times'] = np.arange(len(out['ctrl_sim']))*sdt
assert len(out['ctrl_sim']) == (nn-1)*per
print(f'join: executed command step {np.abs(out["ctrl_sim"][ns*per]-out["ctrl_sim"][ns*per-1])[ra+rf].max():.4f} rad; offset faded in {np.abs(e).max():.4f} rad')
if a.dst.exists(): shutil.rmtree(a.dst)
shutil.copytree(a.src, a.dst, ignore=shutil.ignore_patterns('valid_starts*', 'audit*'))
np.savez_compressed(a.dst/'reference.npz', **out)
wt = dict(np.load(a.src/'wrist_targets.npz'))
for k, v in list(wt.items()):
    if isinstance(v, np.ndarray) and v.ndim and v.shape[0] == nf: wt[k] = np.concatenate([v[src], v[kj:]], 0)
wt['t'] = out['timestamps']; wt['right'][:ns] = W; wt['pipette'][:ns] = wt['pipette'][0]; np.savez_compressed(a.dst/'wrist_targets.npz', **wt)
if (a.src/'contact_ref.npz').exists():
    c = dict(np.load(a.src/'contact_ref.npz', allow_pickle=True))
    for k, v in list(c.items()):
        if isinstance(v, np.ndarray) and v.ndim and v.shape[0] == nf: c[k] = np.concatenate([v[src], v[kj:]], 0)
    np.savez_compressed(a.dst/'contact_ref.npz', **c)
sh = lambda t: float(t)+shift if float(t) >= kj/FPS-1e-9 else float(t)
tj['pickup'].update({k: sh(tj['pickup'][k]) for k in ('touch_s', 'lift_s', 'hold_from_s') if k in tj['pickup']})
tj['pickup']['touch_s'] = (n0+n1+n2)/FPS   # (the source's touch_s = its descent start, before the join: the new descent start)
if isinstance(tj.get('phases'), dict): tj['phases'] = {k: (sh(v) if isinstance(v, (int, float)) else v) for k, v in tj['phases'].items()}
if 'final_grip' in tj: tj['final_grip']['blend_s'] = [sh(x) for x in tj['final_grip']['blend_s']]
if 'physical_reference' in tj and 'regrasp_frames' in tj['physical_reference']: tj['physical_reference']['regrasp_frames'] = [int(x)+int(round(shift*FPS)) for x in tj['physical_reference']['regrasp_frames']]
tj['frames_100hz'] = nn; tj['ctrl_rows'] = len(out['ctrl_sim']); tj['window_ref_s'] = [0., round((nn-1)/FPS, 2)]
dW = Wr[:3, 3]-Wh[:3, 3]
tj['approach'] = {'from': str(a.src), 'args': {k: str(v) for k, v in vars(a).items()}, 'shift_s': round(shift, 2), 'join_new_s': round(ns/FPS, 2), 'join_src_s': kj/FPS,
                  'ready_wrist_above_table_mm': round((Wr[2, 3]-ztab)*1e3, 1), 'hover_wrist_above_table_mm': round((Wh[2, 3]-ztab)*1e3, 1),
                  'palm_turned_deg': round(math.degrees(ang*a.flat), 1), 'ready_minus_hover_mm': (dW*1e3).round(1).tolist(),
                  'timeline_s': {'ready': [0, a.hold0_s], 'approach': [a.hold0_s, round((n0+n1)/FPS, 2)], 'hover': [round((n0+n1)/FPS, 2), round((n0+n1+n2)/FPS, 2)],
                                 'descend': [round((n0+n1+n2)/FPS, 2), round(ns/FPS, 2)]},
                  'ik_max_err_mm_deg': round(float(cost.max()), 2), 'joint_margin_deg': round(float(marg), 1),
                  'note': '(11-18) qpos_ref of the new frames is kinematic: regenerate with rl/ref_from_rollout.py (zero knots)'}
(a.dst/'task.json').write_text(json.dumps(tj, indent=1, default=float)+'\n')
print(json.dumps(tj['approach'], default=float))
print(f'{a.dst}: {nf} -> {nn} frames (shift {shift:+.2f} s after the join)')
