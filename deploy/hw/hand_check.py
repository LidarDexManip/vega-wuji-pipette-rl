"""Quick health check of ONE Wuji hand (MOVES ITS FINGERS, nothing else): every joint in turn, from a relaxed half-open pose, a step of
+amp and -amp (0.25 rad; abduction 0.15) and back, all other joints held. Per joint and direction: how much of the step it reached
(the hold's last 0.2 s), its peak current, whether it came back; plus the firmware diagnostics (temperature, current, error code) the
whole time, any joint the hand left disabled at enable, and the thumb's base flexion driven slowly toward its upper limit (where it stops).

Gains / current limit as the deployment (kp 4.0 / kd 0.085, 1 A); at the end a slow ramp back to the starting pose, the hand's own gains
and current limit restored, the hand disabled (fingers limp).

  deploy/hw/run_hand_check.sh [--side right] [--out LOG.npz]
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hand_sysid as HS   # noqa: E402  (Rig, joint names / ranges, the hands' own settings)

RATE = 500.


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--side', default='right', choices=('left', 'right')); p.add_argument('--gains', default='4.0,0.085'); p.add_argument('--current-limit', type=float, default=1.0)
    p.add_argument('--amp', type=float, default=.25); p.add_argument('--amp-abd', type=float, default=.15); p.add_argument('--thumb-top', type=float, default=1.25)
    p.add_argument('--out', default=None); p.add_argument('--dexmate', default=str(Path.home()/'Desktop/Dexmate'))
    a = p.parse_args(); sys.path.insert(0, a.dexmate)
    from wuji_teleop import hardware_teleop as HT
    import wuji_sdk
    wuji_sdk.set_log_level('warn')
    gains = tuple(map(float, a.gains.split(','))); side = a.side
    out = Path(a.out or Path.home()/'Pictures/vega-hand-sysid'/time.strftime(f'hand-check-{side}-%Y%m%d-%H%M%S.npz')); out.parent.mkdir(parents=True, exist_ok=True)
    diag = {'latest': {}, 'codes': {}, 'tmax': np.zeros(20)}

    def describe(code):
        try:
            i = wuji_sdk.describe_error(int(code))
            return f'{code} ' + (' / '.join(str(getattr(i, k)) for k in ('name', 'severity', 'cause') if getattr(i, k, None)) if i else '(unknown)')
        except Exception as e: return f'{code} (describe failed: {e})'

    def on_diag(f):
        for e in f.joints:
            k = wuji_sdk.WujiHand2.nid_to_joint_index(e.nid)
            if 0 <= k < 20:
                t, c, code = float(e.mcu_temp_c_fb), float(e.current), int(e.error_code_current)
                diag['latest'][k] = (t, c, code); diag['tmax'][k] = max(diag['tmax'][k], t)
                if code and k not in diag['codes']: diag['codes'][k] = code; print(f'  ERROR CODE on {HS.NAMES[k]}: {describe(code)}', flush=True)

    r = HS.Rig(side, HT, wuji_sdk, gains, a.current_limit); dsub = None; rows = []; thumb = None
    try:
        try: dsub = r.hand.joint_diagnostics().subscribe_with_callback(on_diag)
        except Exception as e: print('no diagnostics stream:', e, flush=True)
        r.enable(); print(f'{side} hand {r.sn} fw {r.fw} enabled (kp {gains[0]} kd {gains[1]}, {a.current_limit} A); joints left disabled at enable: {r.faults or "none"}', flush=True)
        start = r.q.copy(); cur = start.copy()

        def q_now():
            with r.lock: return r.q.copy(), r.eff.copy()

        def go(target, T):
            """smooth (cosine) move from the current command to target over T s"""
            nonlocal cur
            c0 = cur.copy(); t0 = time.monotonic(); n = 0
            while True:
                s = min(1., (time.monotonic()-t0)/T) if T > 0 else 1.; w = .5-.5*np.cos(np.pi*s); cur = c0+(target-c0)*w; r.send(cur)
                if s >= 1.: break
                n += 1; time.sleep(max(0., t0+n/RATE-time.monotonic()))

        def hold(T, j=None):
            """hold the command for T s; (mean position of joint j over the last 0.2 s, peak |current| of j)"""
            t0 = time.monotonic(); n = 0; qs = []; pk = 0.
            while time.monotonic()-t0 < T:
                r.send(cur); q, e = q_now()
                if j is not None:
                    pk = max(pk, abs(float(e[j])) if np.isfinite(e[j]) else 0.)
                    if time.monotonic()-t0 > T-.2: qs.append(q[j])
                n += 1; time.sleep(max(0., t0+n/RATE-time.monotonic()))
            return (float(np.mean(qs)) if qs else np.nan), pk

        base = np.clip(HS.NEUTRAL, HS.LO+.02, HS.HI-.02)
        go(base, max(.5, np.abs(base-cur).max()/.5)); hold(.6)
        print(f'{"joint":17s} {"+step reached":>14s} {"-step reached":>14s} {"back":>6s} {"peak A":>7s}', flush=True)
        for j in range(20):
            if j in r.faults: rows.append({'joint': HS.NAMES[j], 'disabled': True}); print(f'{HS.NAMES[j]:17s} DISABLED by the hand at enable', flush=True); continue
            amp = a.amp_abd if 'abd' in HS.NAMES[j] else a.amp; res = {'joint': HS.NAMES[j]}; pk_all = 0.
            q0, _ = hold(.3, j)
            for sgn, key in ((1, 'plus'), (-1, 'minus')):
                tgt = base.copy(); tgt[j] = np.clip(base[j]+sgn*amp, HS.LO[j]+.02, HS.HI[j]-.02); step = tgt[j]-base[j]
                go(tgt, .25); qr, pk = hold(.6, j); go(base, .25); qb, _ = hold(.4, j)
                res[key] = {'step_rad': float(step), 'reached_rad': float(qr-q0), 'reached_frac': float((qr-q0)/step) if abs(step) > 1e-3 else None,
                            'back_err_rad': float(qb-q0), 'peak_current_A': pk}
                pk_all = max(pk_all, pk)
            res['peak_current_A'] = pk_all; rows.append(res)
            f = lambda d: f"{d['reached_rad']:+.3f}/{d['step_rad']:+.2f} ({d['reached_frac']*100:3.0f}%)" if d['reached_frac'] is not None else 'n/a'
            print(f"{HS.NAMES[j]:17s} {f(res['plus']):>14s} {f(res['minus']):>14s} {max(abs(res['plus']['back_err_rad']), abs(res['minus']['back_err_rad'])):6.3f} {pk_all:7.2f}", flush=True)
        # thumb base flexion toward its upper limit, slowly (the deployment's start pose asks for 1.291; the hand stopped at 1.08-1.15)
        tgt = base.copy(); tgt[0] = a.thumb_top; go(tgt, abs(a.thumb_top-base[0])/.3); qr, pk = hold(.8, 0)
        thumb = {'target': a.thumb_top, 'reached': qr, 'peak_current_A': pk}; print(f'thumb_cmc_flex toward {a.thumb_top:.3f}: reached {qr:.3f} rad, peak {pk:.2f} A', flush=True)
        go(base, abs(a.thumb_top-base[0])/.3); hold(.3)
        go(start, max(.5, np.abs(start-cur).max()/.5)); hold(.2)
    except KeyboardInterrupt: print('Ctrl-C: stopping', flush=True)
    finally:
        if dsub is not None:
            try: dsub.close()
            except Exception: pass
        r.close(HS.ORIG_GAINS.get(side, (1.5, .1)), HS.ORIG_LIMIT.get(side))
        print(f'{side} hand: own gains / current limit restored, disabled', flush=True)
    # verdict
    bad = []
    for x in rows:
        if x.get('disabled'): bad.append(f"{x['joint']}: disabled by the hand"); continue
        for key in ('plus', 'minus'):
            d = x.get(key)
            if d and d['reached_frac'] is not None and not (.7 <= d['reached_frac'] <= 1.2): bad.append(f"{x['joint']} {key} step reached {d['reached_frac']*100:.0f}%")
            if d and abs(d['back_err_rad']) > .05: bad.append(f"{x['joint']} did not come back ({d['back_err_rad']:+.3f} rad)")
    for k, code in diag['codes'].items(): bad.append(f'{HS.NAMES[k]}: error code {describe(code)}')
    temps = {HS.NAMES[k]: v[0] for k, v in diag['latest'].items()}
    print(f"temperatures (MCU, deg C): max {max(temps.values()) if temps else float('nan'):.0f}, hottest {max(temps, key=temps.get) if temps else '-'}", flush=True)
    print('RESULT:', 'all joints OK' if not bad else 'CHECK: ' + '; '.join(bad), flush=True)
    np.savez(out, fb_t=np.array([x[0] for x in r.fb]), fb_q=np.array([x[2] for x in r.fb]), fb_eff=np.array([x[4] for x in r.fb]),
             cmd_t=np.array([x[0] for x in r.cmd]), cmd_q=np.array([x[1] for x in r.cmd]),
             meta=np.array(json.dumps({'side': side, 'sn': r.sn, 'fw': r.fw, 'gains': gains, 'limit': a.current_limit, 'rows': rows, 'thumb_top': thumb,
                                       'faults': {str(k): v for k, v in r.faults.items()}, 'error_codes': {HS.NAMES[k]: v for k, v in diag['codes'].items()},
                                       'temps': temps, 'issues': bad}, default=str)))
    print('log', out, flush=True)


if __name__ == '__main__':
    main()
