"""Real-robot runtime (layer: FINGER FRICTION). MOVES THE FINGERS of both Wuji hands slowly: per joint a triangle around the half-open
pose at --speed rad/s (all other joints held), at each given MIT gain setting. The lag of the measured joint behind the command while it
moves up vs down gives the friction deadband (Coulomb: the same friction torque -> deadband ~ 1/kp), the motor current up vs down the
friction torque (A). Connection, current limit, ramps, restoring the hands' own settings and the exit: as deploy/hw/hand_sysid.py.

  deploy/hw/run_hand_sysid.sh is the step test; this one: <Dexmate venv> hand_friction.py [--gains 4.0,0.085 1.5,0.1] [--speed 0.15]
"""
import argparse, json, os, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hand_sysid as HS   # noqa: E402

AMP = np.array([.15, .1, .15, .15] + [.15, .1, .15, .15]*4)


def main():
    p = argparse.ArgumentParser(); p.add_argument('--gains', nargs='+', default=['4.0,0.085', '1.5,0.1']); p.add_argument('--speed', type=float, default=.15)
    p.add_argument('--current-limit', type=float, default=1.0); p.add_argument('--out', default=None); p.add_argument('--dexmate', default=str(Path.home()/'Desktop/Dexmate'))
    a = p.parse_args(); sys.path.insert(0, a.dexmate)
    from wuji_teleop import hardware_teleop as HT
    import wuji_sdk
    wuji_sdk.set_log_level('warn')
    out = Path(a.out or Path.home()/'Pictures/vega-hand-sysid'/time.strftime('hand-friction-%Y%m%d-%H%M%S.npz')); out.parent.mkdir(parents=True, exist_ok=True)
    events, logs, save = [], {}, {}
    for gs in a.gains:
        kp, kd = map(float, gs.split(',')); gains = (kp, kd); print(f'== gains kp {kp} kd {kd}', flush=True); rigs = []
        try:
            for side in ('left', 'right'): rigs.append(HS.Rig(side, HT, wuji_sdk, gains, a.current_limit))
            for r in rigs: r.enable()
            start = {r.side: r.q.copy() for r in rigs}
            def stream(fn, T):
                t0 = time.monotonic(); n = 0
                while time.monotonic()-t0 < T:
                    t = time.monotonic()-t0
                    for r in rigs: r.send(fn(r, t))
                    n += 1; time.sleep(max(0., t0+n/HS.RATE-time.monotonic()))
            try:
                cur = {r.side: r.q.copy() for r in rigs}; T = max(.5, max(np.abs(HS.NEUTRAL-cur[s]).max() for s in cur)/.5)
                stream(lambda r, t: cur[r.side]+(HS.NEUTRAL-cur[r.side])*min(1., t/T), T); stream(lambda r, t: HS.NEUTRAL, .5)
                for j in range(20):
                    A = AMP[j]; P = 4*A/a.speed                                     # neutral -> +A -> -A -> neutral
                    def tri(t): x = (t/P) % 1.; return A*(4*x if x < .25 else 2-4*x if x < .75 else 4*x-4)
                    t_cmd = time.monotonic()
                    stream(lambda r, t: np.where(np.arange(20) == j, HS.NEUTRAL+tri(t), HS.NEUTRAL), P)
                    stream(lambda r, t: HS.NEUTRAL, .3)
                    events.append({'gains': gains, 'joint': j, 'name': HS.NAMES[j], 't_cmd': t_cmd, 'period_s': P, 'amp': float(A), 'speed': a.speed})
                    print(f'  joint {j:2d} {HS.NAMES[j]} done', flush=True)
            except KeyboardInterrupt: print('Ctrl-C', flush=True)
            finally:
                for r in rigs:
                    with r.lock: r.cur = r.q.copy()
                T = max(.5, max(np.abs(start[r.side]-r.cur).max() for r in rigs)/.5); t0 = time.monotonic(); n = 0
                while time.monotonic()-t0 < T:
                    for r in rigs: r.send(r.cur+(start[r.side]-r.cur)*min(1., (time.monotonic()-t0)/T))
                    n += 1; time.sleep(max(0., t0+n/HS.RATE-time.monotonic()))
        finally:
            for r in rigs:
                k = f'{r.side}_{kp}_{kd}'
                fb = list(r.fb); save[f'{k}_fb_t'] = np.array([x[0] for x in fb]); save[f'{k}_fb_q'] = np.array([x[2] for x in fb]); save[f'{k}_fb_eff'] = np.array([x[4] for x in fb])   # one snapshot: the callback keeps appending
                save[f'{k}_cmd_t'] = np.array([x[0] for x in r.cmd]); save[f'{k}_cmd_q'] = np.array([x[1] for x in r.cmd])
                r.close(HS.ORIG_GAINS[r.side], HS.ORIG_LIMIT[r.side])
    np.savez_compressed(out, **save, events=np.array(json.dumps(events)), meta=np.array(json.dumps({'names': HS.NAMES, 'neutral': HS.NEUTRAL.tolist()})))
    print('wrote', out, flush=True); os._exit(0)


if __name__ == '__main__':
    main()
