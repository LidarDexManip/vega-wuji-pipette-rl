"""Finger servo response of the Wuji hands from deploy/hw/hand_sysid.py logs: latency, damping, maximum speed per joint, against the
simulation the student was trained in (same steps on the task scene's finger actuators).

Per joint, gain setting and step (from the 1 kHz joint feedback, host receive time; the command time is the host send time):
  latency     command -> first motion beyond the noise (|q - q0| > max(5 sigma, 3 mrad)); includes the network, the firmware and the
              feedback path, i.e. what a policy at the PC sees
  damping     a delay + second-order model fitted to the TINY 0.05 rad step (linear regime): damping ratio zeta, natural frequency
              wn; also rise time 10-90 %, overshoot, the remaining error at rest
  max speed   peak |dq/dt| (position differences, 5 ms smoothing) in the LARGE step, both directions (current-limited at 1.0 A)
Simulation: the scene's finger actuators (position servo kp 2.0, kv 0.06, force ranges per joint) under the training randomisation
(kp x 0.7-1.4, kv x 2.1-4.2: centre kp 2.0 kv 0.19, and the two corners), contacts off, same steps.

  .venv-rl-head/bin/python -I deploy/hand_sysid_analyse.py LOG.npz [--out DIR]
"""
from __future__ import annotations

import argparse, json, math, sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
GROUP = lambda n: 'thumb' if n.startswith('thumb') else n.split('_', 1)[1]


def step2(t, zeta, wn):
    t = np.maximum(t, 0.)
    if zeta < .999:
        wd = wn*math.sqrt(1-zeta**2); return 1-np.exp(-zeta*wn*t)*(np.cos(wd*t)+zeta/math.sqrt(1-zeta**2)*np.sin(wd*t))
    if zeta < 1.001: return 1-np.exp(-wn*t)*(1+wn*t)
    r = math.sqrt(zeta**2-1); s1, s2 = -wn*(zeta-r), -wn*(zeta+r); return 1-(s2*np.exp(s1*t)-s1*np.exp(s2*t))/(s2-s1)


def metrics(t, q, t0, q_from, q_to, kind):
    """one step: t, q (feedback), t0 (command), commanded from / to"""
    pre = (t >= t0-.06) & (t < t0); post = t >= t0
    if pre.sum() < 10 or post.sum() < 50: return None
    q0 = float(np.median(q[pre])); sig = float(np.std(q[pre])); tt = t[post]-t0; qq = q[post]
    qf = float(np.median(qq[tt > tt[-1]-.1])); travel = qf-q0; sgn = np.sign(q_to-q_from) or 1.
    out = {'q0': q0, 'q_end': qf, 'commanded': q_to-q_from, 'travel': travel, 'error_at_rest': q_to-qf, 'noise_mrad': sig*1e3}
    thr = max(5*sig, .003); mv = np.nonzero(sgn*(qq-q0) > thr)[0]
    out['latency_ms'] = float(tt[mv[0]]*1e3) if len(mv) else None
    if abs(travel) > .01:
        f = (qq-q0)/travel
        i10, i90 = np.nonzero(f >= .1)[0], np.nonzero(f >= .9)[0]
        out['t10_ms'] = float(tt[i10[0]]*1e3) if len(i10) else None
        out['rise_10_90_ms'] = float((tt[i90[0]]-tt[i10[0]])*1e3) if len(i10) and len(i90) else None
        out['overshoot_pct'] = float(max(0., f.max()-1)*100)
        out_s = np.nonzero(np.abs(f-1) > .05)[0]; out['settle_5pct_ms'] = float(tt[out_s[-1]]*1e3) if len(out_s) else 0.
        i63 = np.nonzero(f >= .632)[0]; out['tau63_ms'] = float(tt[i63[0]]*1e3) if len(i63) else None
        out['reached_pct'] = float(travel/(q_to-q_from)*100) if q_to != q_from else None
        # speed: 10 ms moving-average of the 1 kHz position derivative, 95th percentile in the step's direction (single-sample glitches out)
        dt_ = np.median(np.diff(tt)); k = max(1, int(round(.01/dt_))); dq = np.convolve(np.gradient(qq, tt), np.ones(k)/k, 'same')
        out['peak_speed'] = float(np.percentile(sgn*dq, 95)) if len(dq) > 20 else float(np.max(sgn*dq))
        if kind == 'tiny':
            win = tt < .4
            def res(p): return step2(tt[win]-p[2], p[0], p[1])-f[win]
            best = None
            for z0 in (.3, .7, 1.5, 3.):
                r = least_squares(res, [z0, 60., .01], bounds=([.02, 3., 0.], [10., 600., .15]))
                if best is None or r.cost < best.cost: best = r
            z, wn, tau = best.x; out.update(zeta=float(z), wn_rad_s=float(wn), fit_delay_ms=float(tau*1e3), fit_rms=float(np.sqrt(np.mean(best.fun**2))))
    return out


def analyse_real(z):
    ev = json.loads(str(z['events'])); meta = json.loads(str(z['meta'])); names = meta['names']; rows = []
    for side in meta['hands']:
        for e in ev:
            g = e['gains']; key = f'{side}_{g[0]}_{g[1]}'
            if f'{key}_fb_t' not in z.files or e['stalled'].get(side): continue
            t = z[f'{key}_fb_t']; q = z[f'{key}_fb_q'][:, e['joint']]
            w = (t >= e['t_cmd']-.06) & (t <= e['t_cmd']+e['hold_s'])
            m = metrics(t[w], q[w], e['t_cmd'], e['from'], e['to'], e['kind'])
            if m: rows.append({'src': f'{side} kp{g[0]}/kd{g[1]}', 'side': side, 'gains': g, 'joint': e['joint'], 'name': e['name'], 'kind': e['kind'], 'dir': e['dir'], **m})
    return rows, meta


def analyse_sim(meta, settings):
    import mujoco
    from deploy import scene
    m = scene.load_model(ROOT/'tasks/task_d02_straight_v3_desk'); m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
    r = np.load(ROOT/'tasks/task_d02_straight_v3_desk/reference.npz'); acts = [m.actuator(i).name for i in range(m.nu)]
    fing = [i for i, n in enumerate(acts) if n.startswith('r_')]; kp0 = m.actuator_gainprm[:, 0].copy(); kv0 = -m.actuator_biasprm[:, 2].copy()
    neutral = np.array(meta['neutral']); jq = m.jnt_qposadr[m.actuator_trnid[:, 0]]; jv = m.jnt_dofadr[m.actuator_trnid[:, 0]]
    from deploy.hw.hand_sysid import TINY, SMALL, LARGE, NAMES
    rows = []
    for label, fkp, fkv in settings:
        for i in fing:
            m.actuator_gainprm[i, 0] = kp0[i]*fkp; m.actuator_biasprm[i, 1] = -kp0[i]*fkp; m.actuator_biasprm[i, 2] = -kv0[i]*fkv
        for j in range(20):
            for kind, amp in (('tiny', TINY[j]), ('small', SMALL[j]), ('large', LARGE[j])):
                for direction in ('up', 'down'):
                    d = mujoco.MjData(m); d.qpos[:] = r['qpos_ref'][0]; d.qpos[jq[fing]] = neutral; d.ctrl[:] = d.qpos[jq]
                    a_from = neutral[j] if direction == 'up' else neutral[j]+amp; a_to = neutral[j]+amp if direction == 'up' else neutral[j]
                    d.qpos[jq[fing[j]]] = a_from; d.ctrl[fing[j]] = a_from
                    for _ in range(80): mujoco.mj_step(m, d)                     # settle 0.2 s
                    T = []; Q = []
                    for _ in range(30): T.append(d.time); Q.append(d.qpos[jq[fing[j]]]); mujoco.mj_step(m, d)   # 75 ms settled pre-window
                    t0 = d.time; d.ctrl[fing[j]] = a_to
                    while d.time-t0 < .8: T.append(d.time); Q.append(d.qpos[jq[fing[j]]]); mujoco.mj_step(m, d)
                    mm = metrics(np.asarray(T), np.asarray(Q), t0, a_from, a_to, kind)
                    if mm: rows.append({'src': f'sim {label}', 'side': 'sim', 'gains': [float(kp0[fing[j]]*fkp), float(kv0[fing[j]]*fkv)], 'joint': j, 'name': NAMES[j],
                                        'kind': kind, 'dir': direction, **mm})
        for i in fing: m.actuator_gainprm[i, 0] = kp0[i]; m.actuator_biasprm[i, 1] = -kp0[i]; m.actuator_biasprm[i, 2] = -kv0[i]
    return rows


def summarise(rows):
    """per source and joint group: medians of the key numbers"""
    out = {}
    srcs = sorted({r['src'] for r in rows}, key=lambda s: (s.startswith('sim'), s))
    for s in srcs:
        for g in ('thumb', 'mcp_flex', 'mcp_abd', 'pip', 'dip'):
            R = [r for r in rows if r['src'] == s and GROUP(r['name']) == g]
            med = lambda k, kind: (lambda v: float(np.median(v)) if v else None)([r[k] for r in R if r['kind'] == kind and r.get(k) is not None])
            allk = lambda k: (lambda v: float(np.max(v)) if v else None)([r[k] for r in R if r.get(k) is not None])
            out.setdefault(s, {})[g] = {'latency_ms_tiny': med('latency_ms', 'tiny'), 'latency_ms_large': med('latency_ms', 'large'),
                                         'overshoot_pct_max_any_step': allk('overshoot_pct'),
                                         'tau63_ms_small': med('tau63_ms', 'small'), 'tau63_ms_large': med('tau63_ms', 'large'),
                                         'tiny_step_reached_pct': med('reached_pct', 'tiny'),
                                         'zeta_fit_tiny': med('zeta', 'tiny'),
                                         'speed_large_median_rad_s': med('peak_speed', 'large'),
                                         'speed_large_max_rad_s': (lambda v: float(np.max(v)) if v else None)([r['peak_speed'] for r in R if r['kind'] == 'large' and r.get('peak_speed') is not None])}
    return out


def plot(z, meta, rows_sim, path, joints=(4, 6, 0, 5)):
    from PIL import Image, ImageDraw
    ev = json.loads(str(z['events'])); W, H = 520, 260; tiles = []
    cols = {('left', 4.0): (230, 80, 80), ('right', 4.0): (80, 140, 240), ('left', 1.5): (240, 170, 170), ('right', 1.5): (170, 200, 250)}
    for j in joints:
        for kind in ('tiny', 'large'):
            im = Image.new('RGB', (W, H), (255, 255, 255)); dr = ImageDraw.Draw(im); T = .5 if kind == 'tiny' else .8
            curves = []
            for side in meta['hands']:
                for e in ev:
                    if e['joint'] != j or e['kind'] != kind or e['dir'] != 'up': continue
                    key = f'{side}_{e["gains"][0]}_{e["gains"][1]}'; t = z[f'{key}_fb_t']; q = z[f'{key}_fb_q'][:, j]
                    w = (t >= e['t_cmd']-.03) & (t <= e['t_cmd']+T); curves.append((cols[(side, e['gains'][0])], t[w]-e['t_cmd'], (q[w]-e['from'])/(e['to']-e['from'])))
            dr.line([(40, H-30-(H-50)*1/1.4), (W-10, H-30-(H-50)*1/1.4)], fill=(150, 150, 150))
            dr.line([(40+(W-50)*.03/(T+.03), 20), (40+(W-50)*.03/(T+.03), H-30)], fill=(150, 150, 150))
            for col, tt, ff in curves:
                pts = [(40+(W-50)*(a+.03)/(T+.03), H-30-(H-50)*np.clip(b, -.2, 1.4)/1.4) for a, b in zip(tt, ff)]
                dr.line(pts, fill=col, width=2)
            dr.text((44, 4), f'{meta["names"][j]}  {kind} step (normalised; 1 = commanded)   0..{T:.1f} s', fill=(0, 0, 0))
            dr.text((44, H-22), 'red left / blue right hand; dark kp 4.0 kd 0.085, light kp 1.5 kd 0.1', fill=(80, 80, 80))
            tiles.append(np.asarray(im))
    rowsimg = [np.concatenate(tiles[i:i+2], 1) for i in range(0, len(tiles), 2)]
    Image.fromarray(np.concatenate(rowsimg, 0)).save(path)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); p.add_argument('log'); p.add_argument('--out', default=None)
    a = p.parse_args(); z = np.load(a.log); out = Path(a.out or str(Path(a.log).with_suffix(''))); out.mkdir(parents=True, exist_ok=True)
    rows, meta = analyse_real(z)
    rows_sim = analyse_sim(meta, [('train centre kp2.0 kv0.19', 1., 3.15), ('train soft kp1.4 kv0.13', .7, 2.1), ('train stiff kp2.8 kv0.25', 1.4, 4.2), ('xml nominal kp2.0 kv0.06', 1., 1.)])
    S = summarise(rows+rows_sim)
    (out/'per_step.json').write_text(json.dumps(rows+rows_sim, indent=0, default=float)); (out/'summary.json').write_text(json.dumps(S, indent=1))
    plot(z, meta, rows_sim, out/'step_responses.png')
    keys = [('latency_ms_tiny', 'lat tiny', 0), ('latency_ms_large', 'lat large', 0), ('overshoot_pct_max_any_step', 'OS% max', 1), ('tau63_ms_small', 'tau63 sm', 0),
            ('tau63_ms_large', 'tau63 lg', 0), ('tiny_step_reached_pct', 'tiny reach%', 0), ('zeta_fit_tiny', 'zeta fit', 2),
            ('speed_large_median_rad_s', 'v med', 1), ('speed_large_max_rad_s', 'v max', 1)]
    print(f'{"source":32s} {"group":9s} ' + ' '.join(f'{h:>10s}' for _, h, _ in keys))
    for s, G in S.items():
        for g, v in G.items():
            print(f'{s:32s} {g:9s} ' + ' '.join(f'{v[k]:10.{d}f}' if v[k] is not None else f'{"-":>10s}' for k, _, d in keys))
    print('wrote', out)


if __name__ == '__main__':
    main()
