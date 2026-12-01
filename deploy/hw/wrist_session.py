"""Real-robot runtime (layer: WRIST CAMERA SESSION). MOVES THE FINGERS (never the arms, never the head): holds the Wuji hands at
commanded poses and records the wrist D405 stream (deploy/hw/d405_stream.py on the Jetson) together with the finger joint feedback
(1 kHz), the arm joint angles (read-only) and every frame's timestamps, for the real-vs-sim wrist-camera checks:
  mount     each hand open, a few seconds of depth                    -> deploy/wrist_mount_fit.py (camera pose on the wrist)
  gloves    the right hand gripping the pipette, with / without gloves -> pixels lost to the glove
  latency   a finger wave while recording                              -> deploy/wrist_latency.py (joint angle vs image)

Driven by commands appended to DIR/cmd (one per line), so the hands keep holding between the steps a person does by hand:
  pose SIDE NAME|q1..q20 [SPEED]   ramp a hand (left / right / both) to a named pose (see POSES) or 20 angles, SPEED rad/s (0.6)
  record LABEL SECONDS             save DIR/LABEL.npz: depth frames (+ colour), finger feedback, commands, arm angles, clock offset
  wave SIDE SECONDS [FREQ] [AMP]   flexion wave A (1 - cos 2 pi f t) / 2 (FREQ Hz, AMP rad: 1, 0.6) on the four fingers' MCP + PIP
                                   from the current pose (records at most ~20 s: the stream buffer keeps 25 s), recorded
                                   as DIR/wave_SIDE_FREQ.npz
  diag                             print each joint's temperature, current and active error code (decoded); new codes print as they appear
  quit                             slow ramp back to the start pose, the hands' own gains / current limit restored, hands disabled
Hands: the teleop's WujiHands (deploy/hw/hand_sysid.py Rig), MIT gains --gains, current limit --current-limit (gripping an object
pushes into it up to that current). Ctrl-C = quit.

  deploy/hw/run_wrist_session.sh --out DIR [--sides left right] [--gains 4.0,0.085] [--current-limit 1.0]
"""
import argparse, json, os, signal, socket, struct, sys, threading, time, zlib
from collections import deque
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hand_sysid as HS   # noqa: E402

OPEN = np.zeros(20)
GRIP_R = np.array([-.25, -.33, .71, .91, 1.03, -.03, 1.87, -.06, 1.06, .04, 1.75, -.03, .6, .01, 1.98, -.35, .08, .21, 1.53, 1.06])   # reference carry 6-12 s
PREGRIP_R = np.array([.15, -1.06, .22, .47, .3, -.03, .6, -.1, .3, .04, .6, -.1, .2, 0., .6, -.2, 0., .21, .5, .4])                # thumb out, fingers half open
POSES = {'open': OPEN, 'neutral': HS.NEUTRAL, 'grip': GRIP_R, 'pregrip': PREGRIP_R}
WAVE_J = [4, 6, 8, 10, 12, 14, 16, 18]          # MCP flex + PIP of index, middle, ring, pinky


class Stream:
    """TCP client of d405_stream.py: keeps the last --keep seconds of raw frames with the PC receive time"""
    def __init__(self, host, port, keep=25.):
        self.host, self.port = host, port
        self.s = socket.create_connection((host, port), timeout=10); self.s.settimeout(None); self.f = self.s.makefile('rb')
        self.meta = json.loads(self.f.readline())['cameras']; self.buf = deque(); self.keep = keep; self.lock = threading.Lock(); self.err = None
        threading.Thread(target=self.loop, daemon=True).start()

    def _read(self):
        n = struct.unpack('<I', self.f.read(4))[0]; return self.f.read(n)

    def loop(self):
        try:
            while True:
                hd = self._read(); zb = self._read(); cb = self._read(); t = time.monotonic(); tw = time.time()
                with self.lock:
                    self.buf.append((t, tw, hd, zb, cb))
                    while self.buf and self.buf[0][0] < t-self.keep: self.buf.popleft()
        except Exception as e: self.err = repr(e)

    def window(self, t0, t1):
        with self.lock: return [x for x in self.buf if t0 <= x[0] <= t1]

    def clock_offset(self, n=40):
        """Jetson time.time() - PC time.time() from the lowest-RTT UDP echo"""
        u = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); u.settimeout(.2); best = None
        for i in range(n):
            t0 = time.time()
            try: u.sendto(struct.pack('<dd', t0, 0.), (self.host, self.port+1)); m, _ = u.recvfrom(64)
            except socket.timeout: continue
            t1 = time.time(); tj = struct.unpack('<d', m[16:24])[0]; rtt = t1-t0
            if best is None or rtt < best[0]: best = (rtt, tj-(t0+t1)/2)
            time.sleep(.005)
        return {'rtt_s': best[0], 'offset_s': best[1]} if best else None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', required=True); p.add_argument('--sides', nargs='+', default=['left', 'right'])
    p.add_argument('--gains', default='4.0,0.085'); p.add_argument('--current-limit', type=float, default=1.0)
    p.add_argument('--host', default='192.168.50.20'); p.add_argument('--port', type=int, default=47620); p.add_argument('--no-arms', action='store_true')
    p.add_argument('--dexmate', default=str(Path.home()/'Desktop/Dexmate'))
    a = p.parse_args(); sys.path.insert(0, a.dexmate); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cmdf = out/'cmd'; cmdf.touch(); pos = cmdf.stat().st_size                                  # only commands appended from now on
    st = Stream(a.host, a.port); print('stream:', [(c['serial'], c['size']) for c in st.meta], flush=True)
    arms = {}
    if not a.no_arms:
        from dexbot_utils import RobotInfo
        from dexcontrol.core.arm import Arm
        info = RobotInfo(); arms = {s: Arm(f'{s}_arm', info) for s in ('left', 'right')}   # read-only: never commanded here
    def arm_q():
        o = {}
        for s, arm in arms.items():
            try: o[s] = np.asarray(arm.get_joint_pos(), float).tolist()
            except Exception: o[s] = None
        return o
    from wuji_teleop import hardware_teleop as HT
    import wuji_sdk
    wuji_sdk.set_log_level('warn')
    gains = tuple(map(float, a.gains.split(','))); rigs = {}
    stop = {'v': False}; signal.signal(signal.SIGINT, lambda *_: stop.update(v=True))
    try:
        for s in a.sides: rigs[s] = HS.Rig(s, HT, wuji_sdk, gains, a.current_limit)
        diag = {}; seen = {}
        def describe(code):
            try:
                i = wuji_sdk.describe_error(int(code))
                return f'{code} ' + (' / '.join(str(getattr(i, k)) for k in ('name', 'severity', 'cause', 'resolution') if getattr(i, k, None)) if i else '(unknown)')
            except Exception as e: return f'{code} (describe failed: {e})'
        def make_diag_cb(side):
            def cb(f):
                now = time.monotonic(); row = {}
                for e in f.joints:
                    k = wuji_sdk.WujiHand2.nid_to_joint_index(e.nid)
                    if 0 <= k < 20: row[k] = (float(e.mcu_temp_c_fb), float(e.current), int(e.error_code_current))
                diag[side] = (now, row)
                for k, (_, _, code) in row.items():
                    if code and seen.get((side, k)) != code:
                        seen[(side, k)] = code; print(f'  DIAG {side} {HS.NAMES[k]}: error {describe(code)}', flush=True)
                    elif not code and (side, k) in seen: seen.pop((side, k)); print(f'  DIAG {side} {HS.NAMES[k]}: error cleared', flush=True)
            return cb
        diag_subs = []
        for s_, r in rigs.items():
            try: diag_subs.append(r.hand.joint_diagnostics().subscribe_with_callback(make_diag_cb(s_)))
            except Exception as e: print(f'{s_}: no diagnostics stream: {e!r}', flush=True)
        def print_diag():
            for s_, (t_, row) in diag.items():
                print(f'  {s_} diagnostics ({(time.monotonic()-t_)*1e3:.0f} ms old): ' + ', '.join(f'{HS.NAMES[k]} {row[k][0]:.0f}C {row[k][1]:+.2f}A' + (f' ERR {row[k][2]}' if row[k][2] else '') for k in sorted(row)), flush=True)
                errs = {HS.NAMES[k]: describe(row[k][2]) for k in row if row[k][2]}
                print(f'  {s_} active errors: {errs or "none"}; hottest {max(row.values())[0]:.0f} C', flush=True)
        for r in rigs.values():
            r.enable(); print(f'{r.side} hand {r.sn} fw {r.fw} enabled holding its pose (gains {gains}, {a.current_limit} A); faults {r.faults}', flush=True)
        start = {s: r.q.copy() for s, r in rigs.items()}; tgt = {s: r.q.copy() for s, r in rigs.items()}; lock = threading.Lock()
        moves = {}                                                                            # side -> (t0, from, to, T) or callable
        def hold_loop():                                                                     # 200 Hz: stream every hand's target
            n = 0; t0 = time.monotonic()
            while not stop.get('done'):
                now = time.monotonic()
                with lock:
                    for s, r in rigs.items():
                        mv = moves.get(s)
                        if callable(mv): tgt[s] = mv(now)
                        elif mv:
                            tm, q0, q1, T = mv; x = min(1., (now-tm)/T); x = x*x*(3-2*x); tgt[s] = q0+(q1-q0)*x
                            if now-tm >= T: moves[s] = None
                        r.send(tgt[s].copy())
                        with r.lock:
                            if len(r.fb) > 120000: del r.fb[:-60000]
                            if len(r.cmd) > 24000: del r.cmd[:-12000]
                n += 1; time.sleep(max(0., t0+n/200.-time.monotonic()))
        th = threading.Thread(target=hold_loop, daemon=True); th.start()

        def ramp(side, q1, speed):
            with lock:
                q0 = tgt[side].copy(); T = max(.3, np.abs(np.clip(q1, HS.LO, HS.HI)-q0).max()/speed); moves[side] = (time.monotonic(), q0, np.clip(q1, HS.LO, HS.HI), T)
            return T

        def save(label, t0, t1, extra=None):
            fr = st.window(t0, t1); off = st.clock_offset(); d = {}
            per = {}
            for (t, tw, hd, zb, cb) in fr:
                h = json.loads(hd); per.setdefault(h['serial'], []).append((t, tw, h, zb, cb))
            for sn, L in per.items():
                h0 = L[0][2]
                d[f'depth_{sn}'] = np.stack([np.frombuffer(zlib.decompress(x[3]), np.uint16).reshape(x[2]['h'], x[2]['w']) for x in L])
                d[f'recv_mono_{sn}'] = np.array([x[0] for x in L]); d[f'recv_wall_{sn}'] = np.array([x[1] for x in L])
                d[f'hdr_{sn}'] = np.array(json.dumps([x[2] for x in L]))
                cols = [x[4] for x in L if x[4]]
                if cols: d[f'colorjpg_{sn}'] = np.frombuffer(cols[len(cols)//2], np.uint8)          # JPEG bytes (no PIL in the Dexmate venv)
            for s, r in rigs.items():
                with r.lock: fb = [x for x in r.fb if t0-.5 <= x[0] <= t1+.5]; cm = [x for x in r.cmd if t0-.5 <= x[0] <= t1+.5]
                d[f'{s}_fb_t'] = np.array([x[0] for x in fb]); d[f'{s}_fb_dev_us'] = np.array([x[1] for x in fb], float)
                d[f'{s}_fb_q'] = np.array([x[2] for x in fb]); d[f'{s}_fb_eff'] = np.array([x[4] for x in fb])
                d[f'{s}_cmd_t'] = np.array([x[0] for x in cm]); d[f'{s}_cmd_q'] = np.array([x[1] for x in cm])
            meta = {'label': label, 't0_mono': t0, 't1_mono': t1, 'wall_minus_mono': time.time()-time.monotonic(), 'clock': off, 'arms': arm_q(),
                    'cameras': st.meta, 'gains': gains, 'current_limit': a.current_limit, 'names': HS.NAMES, 'captured': time.strftime('%Y-%m-%d %H:%M:%S'), 'diag': {s_: {HS.NAMES[k]: v for k, v in row.items()} for s_, (_, row) in diag.items()}, **(extra or {})}
            f = out/f'{label}.npz'; k = 2
            while f.exists(): f = out/f'{label}_{k}.npz'; k += 1                     # never overwrite an earlier recording
            np.savez_compressed(f, **d, meta=np.array(json.dumps(meta)))
            nf = {sn: len(L) for sn, L in per.items()}
            vf = {sn: f'{np.mean(d[f"depth_{sn}"] > 0):.0%}' for sn in per}
            print(f'wrote {f}: frames {nf}, valid {vf}, clock offset {off and round(off["offset_s"]*1e3, 1)} ms (rtt {off and round(off["rtt_s"]*1e3, 1)} ms)', flush=True)

        print(f'ready: append commands to {cmdf}', flush=True)
        while not stop['v']:
            if st.err:                                                                   # stream restarted (e.g. new resolution): reconnect, hands keep holding
                print('stream lost:', st.err, '- reconnecting', flush=True); t_lost = time.monotonic(); st2 = None
                while st2 is None and time.monotonic()-t_lost < 60 and not stop['v']:
                    try: st2 = Stream(a.host, a.port)
                    except Exception: time.sleep(1.)
                if st2 is None: print('stream gone for 60 s: quitting', flush=True); break
                st = st2; print('stream back:', [(c['serial'], c['size']) for c in st.meta], flush=True); continue
            sz = cmdf.stat().st_size
            if sz <= pos: time.sleep(.1); continue
            with open(cmdf) as fh: fh.seek(pos); txt = fh.read(); pos = fh.tell()
            for line in txt.splitlines():
                w = line.split()
                if not w: continue
                print('>', line, flush=True)
                try:
                    if w[0] == 'quit': stop['v'] = True; break
                    elif w[0] == 'diag': print_diag()
                    elif w[0] == 'pose':
                        sides = list(rigs) if w[1] == 'both' else [w[1]]
                        if w[2] in POSES: q1 = POSES[w[2]]; speed = float(w[3]) if len(w) > 3 else .6
                        else: q1 = np.array([float(x) for x in w[2:22]]); speed = float(w[22]) if len(w) > 22 else .6
                        T = max(ramp(s, q1, speed) for s in sides); time.sleep(T+.8)
                        for s in sides:
                            r = rigs[s]
                            with r.lock: q = r.q.copy(); e = r.eff.copy()
                            print(f'  {s} at {w[2]}: max |q - target| {np.abs(q-np.clip(q1, HS.LO, HS.HI)).max():.3f} rad, max |current| {np.nanmax(np.abs(e)):.2f} A', flush=True)
                    elif w[0] == 'record':
                        T = min(20., float(w[2])); t0 = time.monotonic(); time.sleep(T); save(w[1], t0, time.monotonic())
                    elif w[0] == 'wave':
                        s = w[1]; T = min(18., float(w[2])); fq = float(w[3]) if len(w) > 3 else 1.; A = float(w[4]) if len(w) > 4 else .6
                        with lock: base = tgt[s].copy()
                        mask = np.zeros(20); mask[WAVE_J] = 1.; t0 = time.monotonic() + .5
                        def fn(now, base=base, t0=t0):
                            t = max(0., now-t0); env = min(1., t/.5, max(0., T-t)/.5)
                            return base + mask*A*env*(1-np.cos(2*np.pi*fq*t))/2
                        with lock: moves[s] = fn
                        time.sleep(T+1.);
                        with lock: moves[s] = None; tgt[s] = base.copy()
                        save(f'wave_{s}_{fq:g}hz', t0-.5, time.monotonic(), {'wave': {'side': s, 'freq': fq, 'amp': A, 'joints': WAVE_J, 't0': t0, 'T': T}})
                    else: print('  unknown command', flush=True)
                except Exception as e: print('  error:', repr(e), flush=True)
    except Exception:
        import traceback; traceback.print_exc(); sys.stdout.flush()
    finally:
        print('quit: ramping back to the start pose, restoring the hands', flush=True)
        try:
            T = max([ramp(s, start[s], .5) for s in rigs] or [0.]); time.sleep(T+.5)
        except Exception as e: print('  ramp failed:', e, flush=True)
        stop['done'] = True; time.sleep(.1)
        for r in rigs.values(): r.close(HS.ORIG_GAINS[r.side], HS.ORIG_LIMIT[r.side])
        print('hands restored and disabled', flush=True); os._exit(0)


if __name__ == '__main__':
    main()
