"""Replay a golden trace (rl/dump_trace.py: one simulated episode of a residual-go student with full DR) through deploy/student_core.py.

The core gets what the robot would give it: the measured joints of every step (q_meas / qdot_meas, with the simulated encoder offsets and
noise), the robot's own holder / object estimate (x_meas, hold_*_dm / thm / dzm) and the network output the simulator executed (so the
GPU-vs-CPU difference and the previous-output noise do not compound). Checked per step:
  obs     every block of the 1027-d observation vs the simulator's (prev_action: the simulator added N(0, 0.05) there; reported apart)
  net     the core's network on the SIMULATOR's observation + depth vs the recorded output (CPU vs GPU)
  frame   the reference clock (incl. the descent-gate hold) vs the trace
  cmd     the 100 Hz actuator targets vs cmd_100hz (fingers: minus the per-episode encoder offset, estimated from the trace)

  .venv-rl-head/bin/python -I deploy/test_golden_trace.py TRACE.npz --ckpt CKPT --config CONFIG --task TASK
"""
import argparse, json, sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'rl')]
from deploy import scene as S          # noqa: E402
S.patch_training_loaders()
from deploy.student_core import StudentCore, Measurement   # noqa: E402


def main():
    p = argparse.ArgumentParser(); p.add_argument('trace'); p.add_argument('--ckpt', required=True); p.add_argument('--config', required=True)
    p.add_argument('--task', required=True); a = p.parse_args()
    z = np.load(a.trace); T = len(z['frame'])
    core = StudentCore(a.ckpt, a.config, a.task, device='cpu', img_latency='sim')
    assert [str(x) for x in z['action_names']] == core.action_names
    lay = json.loads(str(z['actor_layout'])); xm = z['x_meas']
    for nm in ('stand', 'rack'):
        c_tr = z[f'hold_{nm}_c']; c_co = core.holder_c[nm]
        print(f'holder {nm}: rotation centre trace {np.round(c_tr, 4)} core {np.round(c_co, 4)}; true offset {np.round(z[f"hold_{nm}_d"]*1e3, 1)} mm '
              f'{np.degrees(float(z[f"hold_{nm}_th"])):+.2f} deg, estimate {np.round(z[f"hold_{nm}_dm"]*1e3, 1)} mm {np.degrees(float(z[f"hold_{nm}_thm"])):+.2f} deg')
    meas = Measurement(stand=tuple(xm[8:11]), rack=tuple(xm[11:14]), obj_right=tuple(xm[0:4]), obj_left=tuple(xm[4:8]),
                       table_dz=float(z['hold_stand_dzm']) if 'hold_stand_dzm' in z.files else 0.)
    assert np.allclose(xm[8:10], z['hold_stand_dm']) and np.isclose(xm[10], z['hold_stand_thm'])
    print(f'table dz {meas.table_dz*1e3:+.1f} mm; trace: {T} steps, gate hold {int(z["gate_hold"].sum())} steps')
    obs, img = core.reset(z['q_meas'][0], z['qdot_meas'][0], meas)
    err = {}; where = {}; cmd_d = []; fr_err = 0; net_err = [0., 0.]; ia, fi = core.arm_idx, core.finger_idx

    def upd(k, v, t):
        if v > err.get(k, -1.): err[k] = v; where[k] = t
    for t in range(T):
        if core.frame != int(z['frame'][t]): fr_err += 1
        o = obs.numpy(); O = z['obs'][t]
        for l in lay:
            s, n = l['start'], l['size']; nm = l['name'].split('[')[0] if l['name'].startswith(('q_', 'qdot', 'prev', 'base', 'plunger')) else l['name'].split(' ')[0]
            upd(nm, float(np.abs(o[s:s+n]-O[s:s+n]).max()), t)
        with torch.no_grad():
            y = core.net(torch.as_tensor(O)[None], torch.as_tensor(z['depth'][t])[None])[0].numpy()
        net_err[0] = max(net_err[0], float(np.abs(y[:54]-z['out'][t, :54]).max())); net_err[1] = max(net_err[1], float(abs(y[54]-z['out'][t, 54])))
        ticks, _ = core.command(torch.as_tensor(z['out'][t]))
        cmd_d.append(np.stack([tk['ctrl_sim'] for tk in ticks])-z['cmd_100hz'][t])
        if t+1 < T: obs, img = core.observe(z['q_meas'][t+1], z['qdot_meas'][t+1], None)
    D = np.array(cmd_d)                                            # (T, 2, 54) core - trace
    print('observation blocks, max |core - simulator| (worst step):')
    for k in err: print(f'   {k:36s} {err[k]:.2e}  (t {where[k]})')
    print(f'network on the simulator observation: actions {net_err[0]:.2e}, go logit {net_err[1]:.2e}')
    print(f'reference clock: {fr_err} of {T} steps on a different frame')
    # fingers: the simulator streams clamp(cmd - offset) (per-episode encoder offset, ramped in over the first 0.5 s), the core clamp(cmd):
    # core - trace = offset wherever neither is at the actuator range (the thumb base sits at its 1.291 limit for long stretches)
    lo, hi = core.sh.lo.numpy(), core.sh.hi.numpy(); Cc = D+z['cmd_100hz']; Ct = z['cmd_100hz']; t0 = 50
    inside = lambda X_, j: (X_[t0:, :, j] > lo[j]+1e-6) & (X_[t0:, :, j] < hi[j]-1e-6)
    rf = 0.; offs = []
    for j in fi:
        msk = inside(Cc, j) & inside(Ct, j); d = D[t0:, :, j][msk]
        if len(d): o = float(np.median(d)); offs.append(abs(o)); rf = max(rf, float(np.abs(d-o).max()))
    print(f'fingers: core - trace = per-joint constant offset (|offset| <= {max(offs):.3f} rad) + {rf:.2e} (samples off the range limits, from step {t0})')
    oa = np.median(D[t0:, :, ia].reshape(-1, len(ia)), 0); ra = np.abs(D[t0:, :, ia]-oa)
    print(f'arms (the trace includes the simulated arm lag, 3-5 ticks: not on the robot; exact check = test_parity.py): core - trace = constant '
          f'(|.| <= {np.abs(oa).max():.3f} rad) + p50 {np.median(ra):.2e} / p99 {np.percentile(ra, 99):.2e} / max {ra.max():.2e} rad')
    obs_ok = all(v < 1e-3 for k, v in err.items() if k != 'prev_action')
    ok = obs_ok and fr_err == 0 and net_err[0] < 1e-3 and net_err[1] < 2e-2 and rf < 1e-4
    print('GOLDEN TRACE', 'OK' if ok else 'FAILED'); return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
