"""(12-13) release window for a time-indexed reference (skills/build_video_ref.py _ref.npz): during [t0, t1] every finger's flexion joints are opened
by --deg, in BOTH the base command (cmd) and the tracking target (qf), smooth in / out. Why: the retargeted fingers of video_regrasp_cwf hold the
pipette with the thumb 6-10 mm (palm 3-5 mm) inside it during the demo's release-and-catch slide (2.8-3.5 s, 49 mm in 0.7 s, contact flags = thumb
only); position-controlled fingers tracking that pin the pipette, it never slides (kin_p01L4ihgVRF / VRG). Opening by 15 deg in 2.7-3.5 s lets it
slide on the VRF policy (axial error 15-26 -> 4-7 mm). The pipette relation (Lp / LR), wrist motion, start / goal files are unchanged.

  .venv-rl-head/bin/python -I skills/release_window_ref.py skills/data/video_regrasp_cwf_ref.npz skills/data/video_regrasp_cwfr_ref.npz --deg 15 --t0 2.7 --t1 3.5"""
import argparse, json, numpy as np, mujoco
p = argparse.ArgumentParser(); p.add_argument('src'); p.add_argument('out'); p.add_argument('--deg', type=float, default=15.); p.add_argument('--t0', type=float, default=2.7); p.add_argument('--t1', type=float, default=3.5)
p.add_argument('--ramp-in', type=float, default=.15); p.add_argument('--ramp-out', type=float, default=.3); p.add_argument('--fingers', default='', help='comma list of name parts (default: all)'); a = p.parse_args()
R = dict(np.load(a.src, allow_pickle=True)); meta = json.loads(str(R['meta'])); an = [str(x) for x in R['act_names']]; fi = [i for i, n in enumerate(an) if n.startswith('r_')]; fn = [an[i] for i in fi]
m = mujoco.MjModel.from_xml_path('%s/scene.xml' % meta['task']) if isinstance(meta.get('task'), str) else None
sel = [j for j, n in enumerate(fn) if not n.endswith('abd') and any(f in n for f in a.fingers.split(','))]; K = len(R['qf']); t = np.arange(K)*.02
sm = lambda x: np.clip(x, 0., 1.)**2*(3.-2.*np.clip(x, 0., 1.)); w = sm((t-a.t0)/a.ramp_in)*sm((a.t1-t)/a.ramp_out); off = np.radians(a.deg)*w
cmd = R['cmd'].astype(np.float64).copy(); qf = R['qf'].astype(np.float64).copy(); cmd[:, [fi[j] for j in sel]] -= off[:, None]; qf[:, sel] -= off[:, None]
if m is not None:
    aid = [m.actuator(n).id for n in fn]; lo, hi = m.actuator_ctrlrange[aid, 0], m.actuator_ctrlrange[aid, 1]; jr = m.jnt_range[m.actuator_trnid[aid, 0]]
    cmd[:, fi] = np.clip(cmd[:, fi], lo, hi); qf = np.clip(qf, jr[:, 0], jr[:, 1])
meta['release'] = dict(src=a.src, deg=a.deg, t0=a.t0, t1=a.t1, ramp_in=a.ramp_in, ramp_out=a.ramp_out, joints=[fn[j] for j in sel])
R['cmd'] = cmd.astype(np.float32); R['qf'] = qf.astype(np.float32); R['meta'] = np.array(json.dumps(meta)); np.savez_compressed(a.out, **R)
print('wrote', a.out, '| %d joints opened by %.1f deg, weight > 0 in %.2f-%.2f s, full in %.2f-%.2f s' % (len(sel), a.deg, t[w > 0].min(), t[w > 0].max(), t[w > .999].min(), t[w > .999].max()),
      '| max change cmd %.1f deg qf %.1f deg | clipped: %s' % (np.rad2deg(np.abs(R['cmd']-np.load(a.src)['cmd']).max()), np.rad2deg(np.abs(R['qf']-np.load(a.src)['qf']).max()), 'ranges from the task model' if m is not None else 'no'))
