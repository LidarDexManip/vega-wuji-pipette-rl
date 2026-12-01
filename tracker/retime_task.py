"""(11-18) Slow a pickup task down where its arm moves fast (user, after the hardware test: "slow down and limit arm joint motion, they moved too
fast in both reference and on the real robot"). A monotone time warp stretches the reference wherever any right/left arm joint of the base
command (controls, 100 Hz) is faster than --cap rad/s (stretch factor max(1, speed / cap), max-filtered over --win-s and smoothed), everything
else (fingers, objects, gates) follows the same warp. Output is a NON-verbatim task (ctrl_sim = the warped controls at the sim rate, no lead /
compensation): run rl/bake_arm_comp.py on it (servo lead + inverse dynamics + the arm-lag compensation, as for _v14e), then rl/ref_from_rollout.py
(zero knots) for the physical reference, tracker/build_kin_contact_ref.py and rl/audit_starts.py. task.json gets 'retime' with the warp table
(old -> new time) for mapping config times (term_relax, inhand_fine, rel_term ...).
   retime_task.py SRC_TASK DST_TASK --cap 0.4 [--win-s 0.3]"""
import argparse, json, shutil, sys
from pathlib import Path
import numpy as np, mujoco
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE.parent/'rl')]
import build_kin_task as BK

p = argparse.ArgumentParser(); p.add_argument('src', type=Path); p.add_argument('dst', type=Path); p.add_argument('--cap', type=float, required=True)
p.add_argument('--win-s', type=float, default=.3); a = p.parse_args()
r = dict(np.load(a.src/'reference.npz')); tj = json.loads((a.src/'task.json').read_text()); nf = len(r['timestamps']); FPS = 100; dt = 1/FPS
m = mujoco.MjModel.from_xml_path(str(a.src/'scene.xml')); sdt = float(r['sim_dt']); per = len(r['ctrl_sim'])//(nf-1)
an = [str(x) for x in r['actuator_names']]; arm = [i for i, n in enumerate(an) if n.startswith(('R_arm', 'L_arm'))]
C = r['controls'].astype(float); v = np.abs(np.gradient(gaussian_filter1d(C[:, arm], 2, axis=0), dt, axis=0)).max(1)
f = np.maximum(1., v/a.cap); f = gaussian_filter1d(maximum_filter1d(f, int(round(a.win_s*FPS)) | 1), 4); f = np.maximum(1., f)
tau = np.r_[0., np.cumsum(.5*(f[1:]+f[:-1])*dt)]; t_old = np.arange(nf)*dt     # new time of each old frame
nn = int(np.floor(tau[-1]*FPS+1e-6))+1; tn = np.arange(nn)*dt; tk = np.interp(tn, tau, t_old)   # old time of each new frame
warp = lambda t: float(np.interp(t, t_old, tau))
out = {}
for k, x in r.items():
    if not isinstance(x, np.ndarray) or x.ndim == 0 or x.shape[0] != nf: out[k] = x; continue
    if x.dtype.kind in 'fc': out[k] = np.stack([np.interp(tk, t_old, c) for c in x.reshape(nf, -1).T], 1).reshape((nn,)+x.shape[1:]).astype(x.dtype)
    else: out[k] = x[np.clip(np.round(tk*FPS).astype(int), 0, nf-1)]
out['timestamps'] = tn
Qn = out['qpos_ref'].astype(float)
for j in range(m.njnt):
    if m.jnt_type[j] in (mujoco.mjtJoint.mjJNT_FREE, mujoco.mjtJoint.mjJNT_BALL):
        o = int(m.jnt_qposadr[j])+(3 if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE else 0); Qn[:, o:o+4] /= np.linalg.norm(Qn[:, o:o+4], axis=1, keepdims=True)
out['qpos_ref'] = Qn.astype(r['qpos_ref'].dtype); out['qvel_ref'] = BK.qvel_from_qpos(m, Qn, dt)
ts = np.arange((nn-1)*per)*sdt; out['sim_times'] = ts
out['ctrl_sim'] = np.stack([np.interp(ts, tn, out['controls'][:, i]) for i in range(len(an))], 1).astype(r['ctrl_sim'].dtype)
for k in ('ctrl_sim_verbatim', 'arm_lag_comp'): out.pop(k, None)
if a.dst.exists(): shutil.rmtree(a.dst)
shutil.copytree(a.src, a.dst, ignore=shutil.ignore_patterns('valid_starts*', 'audit*'))
np.savez_compressed(a.dst/'reference.npz', **out)
idx = np.clip(np.round(tk*FPS).astype(int), 0, nf-1)
for fn in ('wrist_targets.npz', 'contact_ref.npz'):
    if not (a.src/fn).exists(): continue
    z = dict(np.load(a.src/fn, allow_pickle=True))
    for k, x in list(z.items()):
        if isinstance(x, np.ndarray) and x.ndim and x.shape[0] == nf: z[k] = x[idx]
    if 't' in z: z['t'] = tn
    np.savez_compressed(a.dst/fn, **z)
tj.pop('arm_lag_comp', None)
for k in ('touch_s', 'lift_s', 'hold_from_s'):
    if k in tj.get('pickup', {}): tj['pickup'][k] = round(warp(tj['pickup'][k]), 3)
if isinstance(tj.get('phases'), dict): tj['phases'] = {k: (round(warp(x), 3) if isinstance(x, (int, float)) else x) for k, x in tj['phases'].items()}
if 'final_grip' in tj: tj['final_grip']['blend_s'] = [round(warp(x), 3) for x in tj['final_grip']['blend_s']]
if 'approach' in tj:
    tj['approach']['timeline_s'] = {k: [round(warp(x), 2) for x in v_] for k, v_ in tj['approach']['timeline_s'].items()}; tj['approach']['join_new_s'] = round(warp(tj['approach']['join_new_s']), 2)
if 'physical_reference' in tj and 'regrasp_frames' in tj['physical_reference']: tj['physical_reference']['regrasp_frames'] = [int(round(warp(x*dt)*FPS)) for x in tj['physical_reference']['regrasp_frames']]
tj['frames_100hz'] = nn; tj['ctrl_rows'] = len(ts); tj['window_ref_s'] = [0., round(tn[-1], 2)]
g = np.arange(0, t_old[-1]+1e-9, .05)
segs = []; slow = f > 1.001; i = 0
while i < nf:
    if slow[i]:
        j = i
        while j < nf and slow[j]: j += 1
        segs.append([round(t_old[i], 2), round(t_old[j-1], 2), round(float(f[i:j].max()), 2)]); i = j
    else: i += 1
vn = np.abs(np.gradient(gaussian_filter1d(out['controls'][:, arm], 2, axis=0), dt, axis=0)).max(0)
tj['retime'] = {'from': str(a.src), 'cap_rad_s': a.cap, 'win_s': a.win_s, 'old_s': round(t_old[-1], 2), 'new_s': round(tn[-1], 2),
                'stretched_old_s_maxfactor': segs, 'warp_old_s': g.round(2).tolist(), 'warp_new_s': [round(warp(x), 3) for x in g],
                'arm_speed_max_before': round(float(v.max()), 3), 'arm_speed_max_after': round(float(vn.max()), 3),
                'note': '(11-18) non-verbatim: bake_arm_comp.py next, then ref_from_rollout.py; map config times with warp_old_s -> warp_new_s'}
tj['mode'] = tj.get('mode', '')+'; (11-18) retimed: arm <= %.2f rad/s (tracker/retime_task.py)' % a.cap
(a.dst/'task.json').write_text(json.dumps(tj, indent=1, default=float)+'\n')
print(f'{a.dst}: {t_old[-1]:.2f} s -> {tn[-1]:.2f} s ({nf} -> {nn} frames); base-command arm speed max {v.max():.2f} -> {vn.max():.2f} rad/s; stretched (old s, max factor): {segs}')
