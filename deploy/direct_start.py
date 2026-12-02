"""Start command of a direct student for the MEASURED pipette place (layer: RUNNER helper; GPU, the training env itself).

Training starts every episode at reference frame 0, but rl/vega_extras.holder_reset re-anchors that start: while the pipette rests at its
table place (holder weight w[0], 1 when it is engaged there) the arm command is moved by IK toward the robot's ESTIMATE of the place
(holder_T meas=True: the stand offset dm / thm and the measured table height dzm), and the arm itself starts there (toward the true place).
So the trained start pose is the checkpoint's start_cmd (reference frame 0) only for the nominal place; for a measured place it is this
re-anchored command. This tool computes it with the training code (the same calls as holder_reset) for one measurement and writes it for
deploy/run_student.py --start.

  .venv-rl-head/bin/python -I deploy/direct_start.py --task tasks/task_p01L4vtec_left_take4 --config rl/configs/student_p01L4Ad2cDt.json \
      --ckpt results/student_p01L4Ad2cDt_it240/student_p01L4Ad2cDt_it240_deploy.pt --meas CAPTURE_p01/measurement.json [--out start.json]
"""
import argparse, copy, json, sys, time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'rl'), str(ROOT/'deps_from_g1ps'/'tools'/'rl')]
from deploy import scene as S          # noqa: E402
S.patch_training_loaders()
import vega_res_env as E               # noqa: E402
import vega_extras as X                # noqa: E402


def make_env(task, C, N, device='cuda:0', seed=7):
    """the training env for the bookkeeping only: no physics / noise DR (the table-height keys kept), no pushes"""
    C = copy.deepcopy(C); ex = C['extras']; ex.pop('perturb', None)
    dr = {k: C['dr'][k] for k in ('base_z_mm', 'base_z_ramp') if k in (C.get('dr') or {})}
    kw = dict(dr=dr, extras=ex, reward_scale=C.get('reward_scale', .01), obs_mode='deployable')
    for k in ('arm_scale', 'finger_scale', 'group_scale', 'thumb_press_scale', 'plunger_weight'):
        if C.get(k) is not None: kw[k] = C[k]
    return E.BimanualGpuEnv(Path(task), N, device=device, seed=seed, nconmax=C.get('nconmax'), njmax=C.get('njmax'),
                            naconmax_per_world=C.get('naconmax_per_world'), terminate=False, auto_reset=False, **kw)


def start_command(env, ids, frames):
    """= the command part of vega_extras.holder_reset: the reference command at the start frame, arms re-anchored by IK with the robot's
    estimate (holder_T meas=True), clamped like the reset"""
    Hm = {nm: X.holder_T(env, nm, frames, ids, meas=True) for nm in env.x_hold}
    row = (frames*env.per_frame).clamp(max=len(env.cmd_sim)-1); c = env.cmd_sim[row]; dqc = X._arm_delta(env, c, Hm)
    ca = (c+dqc)[:, env.x_arm].clamp(env.x_alo, env.x_ahi); cc = c+dqc; cc[:, env.x_arm] = ca
    return torch.clamp(cc, env.lo, env.hi)


def set_measurement(env, w, dx, dy, dyaw, table_dz):
    """world w's estimate := the measurement (stand = the pipette place; the rack does not move in p01)"""
    h = env.x_hold['stand']; dev = env.device
    for k in ('dm', 'dm0', 'dmr'):
        if k in h: h[k][w] = torch.tensor([dx, dy], dtype=torch.float32, device=dev)
    for k in ('thm', 'thm0', 'thmr'):
        if k in h: h[k][w] = float(dyaw)
    if h.get('dzm') is not None: h['dzm'][w] = float(table_dz)
    elif table_dz: print(f'NOTE: the config has no measured table height (holder.table_meas_mm): the {table_dz*100:+.1f} cm table offset is not used')
    if 'rack' in env.x_hold: env.x_hold['rack']['dm'][w] = 0.; env.x_hold['rack']['thm'][w] = 0.


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--task', required=True); p.add_argument('--config', required=True); p.add_argument('--ckpt', required=True)
    p.add_argument('--meas', required=True, help="deploy/p01_start.py measurement.json, or 'nominal'"); p.add_argument('--out', default=None); p.add_argument('--device', default='cuda:0')
    a = p.parse_args(); C = json.loads(Path(a.config).read_text())
    if a.meas == 'nominal': dx = dy = dyaw = dz = 0.; mj = {'nominal': True}
    else:
        mj = json.loads(Path(a.meas).read_text()); assert mj.get('kind') == 'p01_pickup', 'not a deploy/p01_start.py measurement'
        if Path(mj['task']).resolve() != Path(a.task).resolve(): sys.exit(f"the measurement was made for {mj['task']}, not {a.task}")
        dx, dy, dyaw = (float(x) for x in mj['stand']); dz = float(mj['table_dz'])
    t0 = time.time(); env = make_env(a.task, C, 1, a.device); dev = env.device
    one = torch.ones(1, dtype=torch.bool, device=dev); f0 = torch.zeros(1, dtype=torch.long, device=dev); ids = torch.zeros(1, dtype=torch.long, device=dev)
    env.reset_envs(one, frames=f0); set_measurement(env, 0, dx, dy, dyaw, dz)
    c = start_command(env, ids, f0)[0].cpu().numpy().astype(np.float64)
    ck = torch.load(a.ckpt, map_location='cpu', weights_only=True); s0 = ck['start_cmd'].numpy().astype(np.float64)
    names = list(ck['action_names']); assert names == list(env.action_names), 'checkpoint action order != task'
    w0 = float(env.x_hold['stand']['w'][0]); d = c-s0; arm = [i for i, n in enumerate(names) if '_arm_' in n]; i_ = arm[int(np.abs(d[arm]).argmax())]
    print(f'env {time.time()-t0:.0f} s; measurement dx {dx*100:+.1f} dy {dy*100:+.1f} cm, dyaw {np.degrees(dyaw):+.1f} deg, table {dz*100:+.1f} cm; '
          f'holder weight at frame 0: {w0:.2f}')
    print(f'start command vs the checkpoint start_cmd (reference frame 0): max |d| {np.abs(d).max():.4f} rad ({names[i_]} {d[i_]:+.4f}); '
          f'arm {np.round(d[arm[:7]], 4).tolist()}')
    out = Path(a.out or (Path(a.meas).with_name('direct_start.json') if a.meas != 'nominal' else ROOT/'deploy/logs/direct_start_nominal.json'))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({'kind': 'direct_start', 'task': str(a.task), 'config': str(a.config), 'ckpt': str(a.ckpt), 'meas': str(a.meas),
                               'measurement': {'dx': dx, 'dy': dy, 'dyaw': dyaw, 'table_dz': dz}, 'holder_w0': w0,
                               'start_cmd': c.tolist(), 'action_names': names, 'diff_vs_ckpt_start_max_rad': float(np.abs(d).max())}, indent=1))
    print('wrote', out)


if __name__ == '__main__':
    sys.exit(main())
