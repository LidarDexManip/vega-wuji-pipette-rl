"""Arm tracking of the real Vega-U (deploy/hw/arm_track.py log) vs the training simulation's arm servos fed the same commands.

Per arm / joint / segment: step (0.1 rad ramp): delay to the first 5 mrad of motion, time to 90 %, overshoot, error at rest;
sines: lag (cross-correlation of the measured vs the commanded position, 1 ms resolution after interpolation), amplitude ratio, RMS error.
Simulation: the task scene's position servos (kp 250-500, kv 12-35 N m s/rad, gravity compensated) driven by the logged 100 Hz commands
(held per tick), the velocity feed-forward folded into the position target as in training (q* + kv/kp qd*); nominal gains and the soft
end of the training randomisation (kp x 0.5, kv x 0.5 x 0.95).

  MUJOCO_GL=egl .venv-rl-head/bin/python -I deploy/arm_track_analyse.py LOG.npz
"""
import json, math, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def seg_metrics(t, c, q, label):
    c0 = c[0]; d = c-c0; amp = np.ptp(c)
    if amp < 1e-4: return None
    sgn = np.sign(d[np.argmax(np.abs(d))]); e = c-q
    out = {'rms_err_mrad': float(np.sqrt(np.mean(e**2))*1e3)}
    if label.startswith('step'):
        q0 = q[0]; tr = sgn*(q-q0); tgt = abs(c[-1]-c[0]) if label == 'step_up' else abs(c[0]-c[-1])
        i5 = np.nonzero(tr > .005)[0]; i90 = np.nonzero(tr > .9*tgt)[0]
        out.update(delay_ms=float((t[i5[0]]-t[0])*1e3) if len(i5) else None, t90_ms=float((t[i90[0]]-t[0])*1e3) if len(i90) else None,
                   overshoot_pct=float(max(0., tr.max()-tgt)/tgt*100), err_at_rest_mrad=float(abs(np.median(c[-20:]-q[-20:]))*1e3))
    else:
        tt = np.arange(t[0], t[-1], .001); ci = np.interp(tt, t, c); qi = np.interp(tt, t, q)
        half = int(500/(2. if '2hz' in label else 1.))                        # lags within half a period (no cycle aliasing), leads allowed
        def mse(k): return np.mean((ci[:len(ci)-k]-qi[k:])**2) if k >= 0 else np.mean((ci[-k:]-qi[:len(qi)+k])**2)
        best = min(range(-100, half), key=mse)
        out.update(lag_ms=float(best), amp_ratio=float(np.ptp(q)/amp))
    return out


def sim_track(segs_cmd, side, j, q0_both, kp_f=1., kv_f=1.):
    import mujoco
    from deploy import scene
    m = scene.load_model(ROOT/'tasks/task_d02_straight_v3_desk'); m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
    acts = [m.actuator(i).name for i in range(m.nu)]; jq = m.jnt_qposadr[m.actuator_trnid[:, 0]]; jv = m.jnt_dofadr[m.actuator_trnid[:, 0]]
    ia = acts.index(f'{"L" if side == "left" else "R"}_arm_j{j+1}')
    for i in range(m.nu):
        if not acts[i].startswith(('l_', 'r_')): m.actuator_gainprm[i, 0] *= kp_f; m.actuator_biasprm[i, 1] *= kp_f; m.actuator_biasprm[i, 2] *= kv_f
    kp, kv = m.actuator_gainprm[ia, 0], -m.actuator_biasprm[ia, 2]
    d = mujoco.MjData(m); r = np.load(ROOT/'tasks/task_d02_straight_v3_desk/reference.npz'); d.qpos[:] = r['qpos_ref'][0]
    for s, Lq in q0_both.items():
        for k in range(7): d.qpos[m.jnt_qposadr[m.joint(f'{"L" if s == "left" else "R"}_arm_j{k+1}').id]] = Lq[k]
    for a in ('right_object_joint', 'left_object_joint'): ad = m.jnt_qposadr[m.joint(a).id]; d.qpos[ad:ad+3] = [5, 5, -5]
    d.ctrl[:] = d.qpos[jq]
    for _ in range(400): mujoco.mj_step(m, d)
    out = []
    for t, c, cd in segs_cmd:
        T, Q = [], []
        for k in range(len(t)):
            d.ctrl[ia] = c[k]+kv/kp*cd[k]
            for _ in range(4): mujoco.mj_step(m, d)
            T.append(t[k]); Q.append(d.qpos[jq[ia]])
        out.append(np.array(Q))
    return out


def main():
    z = np.load(sys.argv[1]); marks = json.loads(str(z['marks'])); meta = json.loads(str(z['meta'])); t = z['t']
    rows = []
    for i, mk in enumerate(marks):
        if mk['arm'] is None or mk['mark'] == 'rest': continue
        t1 = marks[i+1]['t'] if i+1 < len(marks) else t[-1]; w = (t >= mk['t']) & (t < t1); s, j = mk['arm'], mk['joint']
        if w.sum() < 20: continue
        c = z[f'{s}_cmd_q'][w, j]; cd = z[f'{s}_cmd_qd'][w, j]; q = z[f'{s}_q'][w, j]
        mm = seg_metrics(t[w], c, q, mk['mark'])
        if mm: rows.append({'src': 'real', 'arm': s, 'joint': j+1, 'seg': mk['mark'], **mm, '_t': t[w], '_c': c, '_cd': cd})
    sim_rows = []
    for label, kpf, kvf in (('sim nominal', 1., 1.), ('sim soft (kp x0.5)', .5, .5*.95)):
        for s in ('left', 'right'):
            for j in range(7):
                R = [r for r in rows if r['arm'] == s and r['joint'] == j+1]
                if not R: continue
                Qs = sim_track([(r['_t'], r['_c'], r['_cd']) for r in R], s, j, meta['q0'], kpf, kvf)
                for r, Q in zip(R, Qs):
                    mm = seg_metrics(r['_t'], r['_c'], Q, r['seg'])
                    if mm: sim_rows.append({'src': label, 'arm': s, 'joint': j+1, 'seg': r['seg'], **mm})
    allr = [{k: v for k, v in r.items() if not k.startswith('_')} for r in rows]+sim_rows
    out = Path(sys.argv[1]).with_suffix(''); out.mkdir(exist_ok=True); (out/'rows.json').write_text(json.dumps(allr, indent=0, default=float))
    keys = [('step_up', 'delay_ms'), ('step_up', 't90_ms'), ('step_up', 'overshoot_pct'), ('step_up', 'err_at_rest_mrad'), ('sine_p_1hz', 'lag_ms'), ('sine_p_1hz', 'amp_ratio'),
            ('sine_v_1hz', 'lag_ms'), ('sine_v_1hz', 'amp_ratio'), ('sine_v_2hz', 'lag_ms'), ('sine_v_2hz', 'amp_ratio'), ('sine_v_2hz', 'rms_err_mrad')]
    hdr = ['step delay', 'step t90', 'step OS%', 'rest err', 'p1Hz lag', 'p1Hz amp', 'v1Hz lag', 'v1Hz amp', 'v2Hz lag', 'v2Hz amp', 'v2Hz rms']
    print(f'{"source":20s} {"arm":5s} {"j":>2s} ' + ' '.join(f'{h:>9s}' for h in hdr))
    for src in ('real', 'sim nominal', 'sim soft (kp x0.5)'):
        for s in ('left', 'right'):
            for j in range(1, 8):
                vals = []
                for seg, k in keys:
                    v = [r[k] for r in allr if r['src'] == src and r['arm'] == s and r['joint'] == j and r['seg'] == seg and r.get(k) is not None]
                    vals.append(f'{v[0]:9.2f}' if v and k == 'amp_ratio' else f'{v[0]:9.1f}' if v else f'{"-":>9s}')
                print(f'{src:20s} {s:5s} {j:2d} ' + ' '.join(vals))
    print('wrote', out/'rows.json')


if __name__ == '__main__':
    main()
