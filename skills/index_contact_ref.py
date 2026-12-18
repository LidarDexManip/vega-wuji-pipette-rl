"""(12-13, user: "around 3s the index finger is in contact with the pipette") Close the index finger onto the pipette in the frames of a video
reference where the retarget left it hovering (the phone video shows the index wrapped on the body under the hook while the other three fingers
re-place; the retargeted index sits 1-5.5 mm off the surface at 2.9-3.3 s). Only the four index joints change (qf and cmd, same offsets), in
the frames of [--t0, --t1] where the index DISTAL link is further than --gap-mm from the surface (default -1.0 mm = the light contact the
finger has just before / after): per frame the smallest joint offset (least squares, warm-started from the previous frame) that puts the
distal link at --gap-mm without pushing the middle link deeper than --mid-pen-mm. Offsets are smoothed in time. Everything else (thumb,
other fingers, pipette relation, wrist) is untouched. Writes a NEW file.
   .venv-rl-head/bin/python -I skills/index_contact_ref.py skills/data/video_regrasp_cwf_ref.npz skills/data/video_regrasp_cwfi_ref.npz"""
import argparse, json, numpy as np, mujoco
from scipy.spatial.transform import Rotation as Rot
from scipy.ndimage import gaussian_filter1d
p = argparse.ArgumentParser(); p.add_argument('src'); p.add_argument('out'); p.add_argument('--t0', type=float, default=2.6); p.add_argument('--t1', type=float, default=3.5)
p.add_argument('--gap-mm', type=float, default=-1.0); p.add_argument('--joints', default='mcp_flex,pip,dip'); p.add_argument('--smooth', type=float, default=2., help='Gaussian sigma (frames) on the offset')
p.add_argument('--max-deg', type=float, default=25.); p.add_argument('--mid-pen-mm', type=float, default=1.5); p.add_argument('--reg', type=float, default=.03, help='mm per degree of offset'); p.add_argument('--treg', type=float, default=.15, help='mm per degree of change from the previous frame'); p.add_argument('--probe', type=int, default=-1, help='print gap vs offset at this frame and exit')
a = p.parse_args(); R = dict(np.load(a.src, allow_pickle=True)); meta = json.loads(str(R['meta'])); an = list(R['act_names']); K = len(R['qf'])
m = mujoco.MjModel.from_xml_path(meta['task']+'/scene.xml'); d = mujoco.MjData(m); wb, ob = m.body('right_wrist').id, m.body('right_object').id
qadr = {m.actuator(i).name: m.jnt_qposadr[m.actuator_trnid[i, 0]] for i in range(m.nu)}; fn = [n for n in an if n.startswith('r_')]; fq = np.array([qadr[n] for n in fn]); aq = np.array([qadr[n] for n in an if not n.startswith('r_')])
oq = m.jnt_qposadr[m.body_jntadr[ob]]; JN = ['r_index_finger_'+j for j in a.joints.split(',')]; ji = [fn.index(n) for n in JN]; ci = [an.index(n) for n in JN]
rng = np.array([m.jnt_range[m.actuator_trnid[m.actuator(n).id, 0]] for n in JN])
PIP = {ob} | {m.body(n).id for n in ('plunger_carrier', 'pipette_plunger')}; og = [g for g in range(m.ngeom) if m.geom_bodyid[g] in PIP and m.geom_contype[g] == 2 and m.geom_conaffinity[g] == 0]
LB = {l: m.body(f'right_index_finger_{l}').id for l in ('proximal', 'middle', 'distal')}; hg = {l: [g for g in range(m.ngeom) if m.geom_bodyid[g] == b and m.geom_contype[g]+m.geom_conaffinity[g] > 0] for l, b in LB.items()}
def gaps(k, qf):
    q = m.qpos0.copy(); q[aq] = R['qarm'][k]; q[fq] = qf; d.qpos[:] = q; mujoco.mj_kinematics(m, d)
    W = np.eye(4); W[:3, :3] = d.xmat[wb].reshape(3, 3); W[:3, 3] = d.xpos[wb]; L = np.eye(4); L[:3, :3] = R['LR'][k]; L[:3, 3] = R['Lp'][k]; O = W@L
    q[oq:oq+3] = O[:3, 3]; q[oq+3:oq+7] = Rot.from_matrix(O[:3, :3]).as_quat()[[3, 0, 1, 2]]; d.qpos[:] = q; mujoco.mj_forward(m, d); ft = np.zeros(6)
    return {l: min(mujoco.mj_geomDistance(m, d, g, o, .05, ft) for g in hg[l] for o in og)*1e3 for l in hg}
def with_off(k, off): qf = R['qf'][k].astype(float).copy(); qf[ji] = np.clip(qf[ji]+off, rng[:, 0], rng[:, 1]); return qf
if a.probe >= 0:
    for dg in (0, 2, 4, 6, 8, 10, 15, 20): g = gaps(a.probe, with_off(a.probe, np.radians(dg))); print('offset %4.1f deg -> gap mm proximal %+.1f middle %+.1f distal %+.1f' % (dg, g['proximal'], g['middle'], g['distal']))
    raise SystemExit
from scipy.optimize import least_squares
JA = ['r_index_finger_mcp_flex', 'r_index_finger_mcp_abd', 'r_index_finger_pip', 'r_index_finger_dip']; ja = [fn.index(n) for n in JA]; ca = [an.index(n) for n in JA]; rg = np.array([m.jnt_range[m.actuator_trnid[m.actuator(n).id, 0]] for n in JA])
def with2(k, o): qf = R['qf'][k].astype(float).copy(); qf[ja] = np.clip(qf[ja]+o, rg[:, 0], rg[:, 1]); return qf
k0, k1 = int(round(a.t0/.02)), int(round(a.t1/.02)); off = np.zeros((K, 4)); g0 = np.full((K, 2), np.nan); prev = np.zeros(4); mx = np.radians(a.max_deg)
for k in range(k0, k1+1):
    g = gaps(k, R['qf'][k]); g0[k] = (g['middle'], g['distal'])
    if g['distal'] <= a.gap_mm: prev = np.zeros(4); continue
    def res(o, k=k, prev=prev):
        gg = gaps(k, with2(k, o)); return np.r_[gg['distal']-a.gap_mm, max(0., -a.mid_pen_mm-gg['middle'])*2., a.reg*np.degrees(o), a.treg*np.degrees(o-prev)]
    sol = least_squares(res, np.clip(prev, -mx+1e-6, mx-1e-6), bounds=(-mx, mx), diff_step=2e-3, xtol=1e-6, ftol=1e-8, max_nfev=120); off[k] = sol.x; prev = sol.x
offs = np.stack([gaussian_filter1d(off[:, i], a.smooth) for i in range(4)], 1) if a.smooth > 0 else off
qf = R['qf'].astype(float).copy(); cmd = R['cmd'].astype(float).copy(); ch = np.abs(offs).max(1) > 1e-5
qf[:, ja] = np.clip(qf[:, ja]+offs, rg[:, 0], rg[:, 1]); cmd[:, ca] = np.clip(cmd[:, ca]+offs, rg[:, 0], rg[:, 1]); ji = ja; JN = JA
print('frames changed %d (%.2f-%.2f s), max |offset| deg: mcp_flex %.1f, mcp_abd %.1f, pip %.1f, dip %.1f' % (ch.sum(), np.nonzero(ch)[0].min()*.02, np.nonzero(ch)[0].max()*.02, *np.degrees(np.abs(offs).max(0))))
print('  t s | offsets deg mcp_flex / mcp_abd / pip / dip | middle gap before -> after | distal gap before -> after | proximal after')
con = R['contact'].copy()
for k in range(k0, k1+1):
    g = gaps(k, qf[k]); 
    if g['distal'] < 1.: con[k, 1] = 1
    if (k-k0) % 3 == 0: print('%5.2f | %+5.1f / %+5.1f / %+5.1f / %+5.1f | %+5.1f -> %+5.1f | %+5.1f -> %+5.1f | %+5.1f' % (k*.02, *np.degrees(offs[k]), g0[k, 0], g['middle'], g0[k, 1], g['distal'], g['proximal']))
dq = np.abs(np.diff(qf[:, ji], axis=0)).max()/.02; dq0 = np.abs(np.diff(R['qf'][:, ji].astype(float), axis=0)).max()/.02; print('index joint speed max: before %.2f rad/s, after %.2f rad/s' % (dq0, dq))
meta['index_contact'] = dict(src=a.src, t0=a.t0, t1=a.t1, gap_mm=a.gap_mm, joints=JN, max_offset_deg=[round(float(x), 2) for x in np.degrees(np.abs(offs).max(0))], frames=int(ch.sum()))
R['qf'] = qf.astype(R['qf'].dtype); R['cmd'] = cmd.astype(R['cmd'].dtype); R['contact'] = con; R['meta'] = json.dumps(meta); np.savez(a.out, **R); print('wrote', a.out)
