"""Real-robot runtime (layer: HAND SERVO IDENTIFICATION). MOVES THE FINGERS of both Wuji hands: per joint, step responses at given MIT
gains, logged at the hands' 1 kHz feedback. deploy/hand_sysid_analyse.py turns the log into latency, damping and speed per joint.

Per gain setting and hand (both hands run in parallel): connect (the teleop's WujiHands: ambiguous-route refusal, gains written before
enable, enable holding the measured pose, latched faults left out), current limit --current-limit, a slow ramp (0.5 rad/s) to a relaxed
half-open pose, then for each joint in turn (all others held): hold, a SMALL step (latency / damping), back, a LARGE step (maximum speed),
back (plus a TINY 0.05 rad step first: the linear regime, latency / damping). A joint that sits at the current limit for 0.3 s
continuously during a step (touching something) is returned and skipped. At the end a slow ramp
back to the starting pose, the hand's own gains and current limit restored, the hand disabled (as the teleop's exit). Ctrl-C: the same.

  deploy/hw/run_hand_sysid.sh [--gains 4.0,0.085 1.5,0.1] [--out LOG.npz] [--sides left right]
"""
import argparse, json, os, sys, threading, time
from pathlib import Path

import numpy as np

NAMES = ['thumb_cmc_flex', 'thumb_cmc_abd', 'thumb_mcp', 'thumb_ip'] + [f'{f}_{j}' for f in ('index', 'middle', 'ring', 'pinky') for j in ('mcp_flex', 'mcp_abd', 'pip', 'dip')]
LO = np.array([-1.187, -1.484, -1.047, -1.047] + [-1.047, -.698, -1.047, -1.047]*4)
HI = np.array([1.291, .698, 1.57, 1.57] + [1.57, .698, 2.094, 1.57]*4)
NEUTRAL = np.array([.2, 0., .2, .2] + [.3, 0., .3, .2]*4)
TINY = np.full(20, .05)                                  # linear regime: ~0.4 A at written kp 4 (x1.9 in the firmware)
SMALL = np.array([.25, .15, .25, .25] + [.25, .15, .25, .25]*4)
LARGE = np.array([.6, .3, .6, .6] + [.9, .2, .9, .8]*4)
RATE = 500.


class Rig:
    def __init__(self, side, HT, sdk, gains, limit):
        self.side = side; self.h = HT.WujiHands(mit_gains=gains, current_limit=limit); self.sdk = sdk
        self.lock = threading.Lock(); self.fb = []; self.cmd = []; self.q = None; self.eff = None; self.pub = None; self.faults = {}
        self.h.discover(); hand_sn = self.h.serials[side]
        self.h.connect(side)                                             # writes OUR gains and current limit (both restored on close)
        self.hand = self.h._hands[side]
        self.h._subscriptions[side].close()                              # replace the teleop's feedback callback with a logger
        self.sub = self.hand.joint_states().subscribe_with_callback(self._on)
        t0 = time.time()
        while self.q is None and time.time()-t0 < 3: time.sleep(.01)
        if self.q is None: raise RuntimeError(f'{side}: no joint feedback')
        self.sn = hand_sn; self.fw = self.h.firmware[side]

    def _on(self, f):
        now = time.monotonic(); q = np.full(20, np.nan); v = np.full(20, np.nan); e = np.full(20, np.nan)
        for j in f.joints:
            k = self.sdk.WujiHand2.nid_to_joint_index(j.nid)
            if 0 <= k < 20: q[k], v[k], e[k] = j.position, j.velocity, j.effort
        with self.lock:
            self.q, self.eff = q, e; self.fb.append((now, f.header.timestamp_us, q, v, e))

    def enable(self):
        self.h.enable(self.side, self.q.copy()); self.pub = self.h._publishers[self.side]; self.faults = dict(self.h.faults[self.side])

    def send(self, target):
        target = np.clip(target, LO, HI)
        with self.lock: q = self.q.copy()
        for j in self.faults: target[j] = q[j]
        self.pub.send([self.sdk.JointCommand(position=float(p), velocity=0.0, effort=0.0) for p in target])
        self.cmd.append((time.monotonic(), target.copy()))

    def close(self, gains_before, limit_before):
        try: self.sub.close()
        except Exception: pass
        try:
            self.hand.mit_params().set(gains_before)
        except Exception as e: print(self.side, 'could not restore gains:', e, flush=True)
        self.h._limits_before[self.side] = limit_before
        self.h.close()


def run(rigs, a, gains, log):
    stop = {'why': None}
    def stream(targets_fn, T):
        t0 = time.monotonic(); n = 0
        while True:
            t = time.monotonic()-t0
            if t > T: break
            for r in rigs: r.send(targets_fn(r, t))
            n += 1; dt = t0+n/RATE-time.monotonic()
            if dt > 0: time.sleep(dt)
    def ramp(r_targets, speed=.5):
        start = {r.side: r.cur.copy() for r in rigs}; T = max(.5, max(np.abs(r_targets[r.side]-start[r.side]).max() for r in rigs)/speed)
        stream(lambda r, t: start[r.side]+(r_targets[r.side]-start[r.side])*min(1., t/T), T)
        for r in rigs: r.cur = r_targets[r.side].copy()
    for r in rigs:
        with r.lock: r.cur = r.q.copy()
    ramp({r.side: NEUTRAL.copy() for r in rigs})
    stream(lambda r, t: r.cur, .5)
    events = []
    for j in range(20):
        for kind, amp, hold in (('tiny', TINY[j], .5), ('small', SMALL[j], .6), ('large', LARGE[j], .8)):
            tgt = NEUTRAL.copy(); tgt[j] = np.clip(NEUTRAL[j]+amp, LO[j], HI[j])
            for direction, target in (('up', tgt), ('down', NEUTRAL.copy())):
                t_cmd = time.monotonic()
                stall = {r.side: 0 for r in rigs}; gave_up = {r.side: False for r in rigs}
                def fn(r, t, target=target):   # continuous current saturation for 0.3 s = pushing on something: give the joint back
                    if r.eff is not None and np.isfinite(r.eff[j]) and abs(r.eff[j]) > .95*a.current_limit: stall[r.side] += 1
                    else: stall[r.side] = 0
                    if stall[r.side] > .3*RATE: gave_up[r.side] = True
                    return NEUTRAL if gave_up[r.side] else target
                stream(fn, hold)
                events.append({'gains': gains, 'joint': j, 'name': NAMES[j], 'kind': kind, 'dir': direction, 't_cmd': t_cmd,
                               'from': float((NEUTRAL if direction == 'up' else tgt)[j]), 'to': float(target[j]), 'hold_s': hold,
                               'stalled': dict(gave_up)})
        print(f'  gains {gains}: joint {j:2d} {NAMES[j]:16s} done' + ''.join(f'  ({s} stalled on {e_["kind"]} {e_["dir"]})' for e_ in events[-6:] for s, v in e_['stalled'].items() if v), flush=True)
    for r in rigs: r.cur = NEUTRAL.copy()
    return events


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--gains', nargs='+', default=['4.0,0.085', '1.5,0.1']); p.add_argument('--current-limit', type=float, default=1.0)
    p.add_argument('--sides', nargs='+', default=['left', 'right']); p.add_argument('--out', default=None)
    p.add_argument('--dexmate', default=str(Path.home()/'Desktop/Dexmate'))
    a = p.parse_args(); sys.path.insert(0, a.dexmate)
    from wuji_teleop import hardware_teleop as HT
    import wuji_sdk
    wuji_sdk.set_log_level('warn')
    out = Path(a.out or Path.home()/'Pictures/vega-hand-sysid'/time.strftime('hand-sysid-%Y%m%d-%H%M%S.npz')); out.parent.mkdir(parents=True, exist_ok=True)
    allev, logs, meta = [], {}, {}
    for gs in a.gains:
        kp, kd = map(float, gs.split(',')); gains = (kp, kd); print(f'== gains kp {kp} kd {kd}, current limit {a.current_limit} A', flush=True)
        rigs = []
        try:
            for side in a.sides: rigs.append(Rig(side, HT, wuji_sdk, gains, a.current_limit))
            for r in rigs: r.enable(); print(f'{r.side} {r.sn} fw {r.fw} enabled holding its pose; joints left disabled: {r.faults}', flush=True)
            start = {r.side: r.q.copy() for r in rigs}
            try: allev += run(rigs, a, gains, logs)
            except KeyboardInterrupt: print('Ctrl-C: returning to the start pose', flush=True)
            finally:
                # slow ramp back to the pose each hand started from
                for r in rigs:
                    with r.lock: r.cur = r.q.copy()
                T = max(.5, max(np.abs(start[r.side]-r.cur).max() for r in rigs)/.5); t0 = time.monotonic(); n = 0
                while time.monotonic()-t0 < T:
                    for r in rigs: r.send(r.cur+(start[r.side]-r.cur)*min(1., (time.monotonic()-t0)/T))
                    n += 1; time.sleep(max(0., t0+n/RATE-time.monotonic()))
        finally:
            for r in rigs:
                logs[f'{r.side}_{kp}_{kd}'] = r; meta[r.side] = {'sn': r.sn, 'fw': r.fw, 'faults': {str(k): v for k, v in r.faults.items()} if hasattr(r, 'faults') else {}}
                r.close(ORIG_GAINS.get(r.side, (1.5, .1)), ORIG_LIMIT.get(r.side))
    save = {}
    for k, r in logs.items():
        fb = r.fb; save[f'{k}_fb_t'] = np.array([x[0] for x in fb]); save[f'{k}_fb_dev_us'] = np.array([x[1] for x in fb], float)
        save[f'{k}_fb_q'] = np.array([x[2] for x in fb]); save[f'{k}_fb_v'] = np.array([x[3] for x in fb]); save[f'{k}_fb_eff'] = np.array([x[4] for x in fb])
        save[f'{k}_cmd_t'] = np.array([x[0] for x in r.cmd]); save[f'{k}_cmd_q'] = np.array([x[1] for x in r.cmd])
    np.savez_compressed(out, **save, events=np.array(json.dumps(allev)), meta=np.array(json.dumps({'hands': meta, 'current_limit': a.current_limit, 'names': NAMES,
                        'neutral': NEUTRAL.tolist(), 'rate_hz': RATE, 'restored': {s: [ORIG_GAINS.get(s), ORIG_LIMIT.get(s)] for s in a.sides}})))
    print('wrote', out, flush=True); os._exit(0)


# the hands' own settings read on 11-16 before this test (probe, read-only): restored at the end
ORIG_GAINS = {'left': (12., .3), 'right': (5., .1)}
ORIG_LIMIT = {'left': [1.5]*20, 'right': [1.0]*20}

if __name__ == '__main__':
    main()
