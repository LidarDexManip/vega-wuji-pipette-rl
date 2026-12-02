"""Parity of deploy/direct_core.py with the training env's DIRECT-student path (rl/vega_res_env.py step / _observe_deployable,
rl/vega_extras.py student_init / measure / direct_init / arm_command, as rl/eval_pickup.py runs a direct checkpoint), step by step.

The env runs N worlds from frame 0 (pipette placements drawn by extras.holder, measured with its error model), every world executing the
student's absolute command; one DirectCore follows each world: the env's joint state and wrist renders as its sensors, the env's pipette
estimate (stand dm / thm, table dzm) as its head-camera measurement, the env's network output (GPU) as its output. Checked every step:
  obs        the 491 inputs
  img        the depth image the network sees
  act        the core's network on CPU vs the env-side network on GPU (the 54 commands; the unused gate logit apart)
  ctrl       all 8 physics-substep actuator targets (arm, fingers)
  ticks      the robot ticks = the substep targets at the tick instants
  frame      the episode clock
and once: the checkpoint's cmd_mu / cmd_sd / start command / nominal pipette vs the env built from the task.
Physics fidelity does not matter (assets/ may be missing: meshes become 1 mm spheres); DR, noise, pushes and dropped frames are off, the
image latency is 1 render (the bookkeeping the core uses with img_latency 'sim').

  real:      .venv-rl-head/bin/python -I deploy/test_direct_parity.py --task tasks/task_p01L4vtec_left_take4 \
                 --config rl/configs/student_p01L4Ad2cDt.json --ckpt results/student_p01L4Ad2cDt_it240/student_p01L4Ad2cDt_it240_deploy.pt
  code test: .venv-rl-head/bin/python -I deploy/test_direct_parity.py --task tasks/task_p01_pickup_v21t \
                 --synthetic rl/configs/student_p01v21c7rref25s.json      (a direct config derived from a local task's config, random network)
"""
import argparse, copy, json, sys, tempfile, time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'rl'), str(ROOT/'deps_from_g1ps'/'tools'/'rl')]
from deploy import scene as S          # noqa: E402
S.patch_training_loaders()
from deploy.direct_core import DirectCore, DirectMeasurement   # noqa: E402
from deploy.direct_start import make_env, start_command        # noqa: E402
import vega_extras as X                # noqa: E402


def derive_direct(C):
    """a direct no_ref student config from a residual one (code test only)"""
    C = copy.deepcopy(C); ex = C['extras']
    for k in ('event_gate', 'arm_freeze'): ex.pop(k, None)
    st = ex.setdefault('student', {}); st.pop('residual_go', None)
    st.update(direct=True, obs='no_ref', pip_yaw=True, progress=True); st.setdefault('depth', {})['net_cams'] = [0]
    ex['direct_ema_alpha'] = .25; ex.setdefault('holder', {})['stand_centre'] = 'object'
    return C


def synth_ckpt(env, C, path, seed):
    """a randomly initialised direct student with the env's interface, saved like distill's checkpoints"""
    from distill import StudentCNN
    dc = X.depth_cfg(C['extras']); W, H = dc['res']; cams = tuple(dc.get('net_cams', (0, 1))); xc = env.xcfg; hid = C.get('hidden', [512, 256, 128])
    torch.manual_seed(seed); net = StudentCNN(env.actor_dim, env.nu+1, hid, (H, W), aux=0, cams=cams)
    ck = {'student': net.state_dict(), 'nin': int(env.actor_dim), 'nout': int(env.nu+1), 'hidden': list(hid), 'it': 0, 'depth': json.loads(json.dumps(dc)), 'aux': 0,
          'actor_layout': json.loads(json.dumps(env.actor_layout)), 'action_names': list(env.action_names), 'direct': True,
          'cmd_mu': env.x_dmu.cpu(), 'cmd_sd': env.x_dsd.cpu(), 'go_output': int(env.nu), 'prev_out': True, 'pipette_xyz_nominal': [float(x) for x in env.x_pxyz_nominal],
          'ema_alpha': float(xc.get('direct_ema_alpha', xc.get('ema_alpha'))), 'speed_cap': float(xc['speed_cap']), 'event_gate': None, 'start_cmd': env.cmd_sim[0].cpu()}
    torch.save(ck, path); return path


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--task', required=True); p.add_argument('--config', default=None); p.add_argument('--ckpt', default=None)
    p.add_argument('--synthetic', default=None, help='base (residual) config: derive a direct one, random network (code test without a direct task)')
    p.add_argument('--worlds', type=int, default=4); p.add_argument('--steps', type=int, default=0); p.add_argument('--device', default='cuda:0'); p.add_argument('--seed', type=int, default=7)
    a = p.parse_args(); N = a.worlds; dev = a.device; task = Path(a.task)
    assert bool(a.synthetic) != bool(a.config and a.ckpt), 'either --config and --ckpt, or --synthetic'
    C = derive_direct(json.loads(Path(a.synthetic).read_text())) if a.synthetic else json.loads(Path(a.config).read_text())
    C = copy.deepcopy(C); C['extras'].pop('perturb', None); C['extras']['student']['depth']['drop_p'] = 0.   # no pushes, no lost frames
    t0 = time.time(); env = make_env(task, C, N, dev, a.seed)                     # no physics / noise DR (the table-height keys kept)
    print(f'env {time.time()-t0:.0f} s', flush=True)
    assert getattr(env, 'x_direct', False), 'the config does not make a direct-student env'
    tmp = None
    if a.synthetic: tmp = tempfile.mkdtemp(prefix='direct_parity_'); ckpt = synth_ckpt(env, C, Path(tmp)/'synthetic_direct.pt', a.seed); print('synthetic direct student', ckpt)
    else: ckpt = a.ckpt
    ck = torch.load(ckpt, map_location='cpu', weights_only=True); nu = env.nu
    worst = {}; where = {}

    def upd(k, v, info=None):
        if v > worst.get(k, -1.): worst[k] = v; where[k] = info
    # ---- the checkpoint vs the env built from the task
    upd('cmd_mu_vs_env', float((ck['cmd_mu']-env.x_dmu.cpu()).abs().max())); upd('cmd_sd_vs_env', float((ck['cmd_sd']-env.x_dsd.cpu()).abs().max()))
    upd('pipette_nominal_vs_env', float(np.abs(np.subtract(ck['pipette_xyz_nominal'], env.x_pxyz_nominal)).max()))
    mu, sd = ck['cmd_mu'].to(dev), ck['cmd_sd'].to(dev)
    env.x_prevnoise = 0.; env.x_dmask = torch.ones(N, dtype=torch.bool, device=dev)
    env.reset_envs(torch.ones(N, dtype=torch.bool, device=dev), frames=torch.zeros(N, dtype=torch.long, device=dev))
    env._launch(env.g_kin); env.obs = env._observe(); env._observe_deployable()
    DX = env.x_depth; aq, av = env.aq, env.av; DX['lat'][:] = 1; every = int(DX['cfg']['every'])
    # deploy/direct_start.py's start command (from the estimate alone) = the env's reset command
    sc_ = start_command(env, torch.arange(N, device=dev), torch.zeros(N, dtype=torch.long, device=dev)).cpu()
    upd('direct_start_vs_env_reset', float((sc_-env.ctrl.cpu()).abs().max()))
    print('holder weight at frame 0:', float(env.x_hold['stand']['w'][0]), '; reset command vs the checkpoint start_cmd per world (rad):',
          [round(float((ck['start_cmd']-env.ctrl[w].cpu()).abs().max()), 4) for w in range(N)])
    cores = [DirectCore(ckpt, C, task, device='cpu', hold_idle=False, img_latency='sim') for _ in range(N)]
    for n_ in cores[0].notes: print('core note:', n_)
    net_gpu = DirectCore(ckpt, C, task, device=dev, hold_idle=False).net
    h = env.x_hold['stand']; dm, thm = (h['dm0'], h['thm0']) if (h.get('ref') is not None or h.get('cv') is not None) else (h['dm'], h['thm']); dzm = h.get('dzm')
    dm, thm = dm.cpu().numpy(), thm.cpu().numpy(); dzm = dzm.cpu().numpy() if dzm is not None else None
    obs, imgs = [], []
    for w, c in enumerate(cores):
        upd('start_cmd_vs_env_reset (info: placement-dependent start)', float((ck['start_cmd']-env.ctrl[w].cpu()).abs().max()), w)
        meas = DirectMeasurement(float(dm[w, 0]), float(dm[w, 1]), float(thm[w]), float(dzm[w]) if dzm is not None else 0.)
        o, _ = c.reset(env.qpos[w, aq].cpu().numpy(), env.qvel[w, av].cpu().numpy(), meas, start_cmd=env.ctrl[w].cpu().numpy())
        c.img = DX['obs'][w].cpu().clone(); c.img_pend = DX['ring'][0][w].cpu().clone(); c.n_img_calls = DX['tick']   # same render phase
        obs.append(o); imgs.append(c.img.clone())
        upd('obs', float((o-env.obs_actor[w].cpu()).abs().max()), (0, w))
    print('placements (dx, dy mm, dyaw deg, table mm):', [(round(float(dm[w, 0])*1e3, 1), round(float(dm[w, 1])*1e3, 1), round(float(np.degrees(thm[w])), 1),
                                                          round(float(dzm[w])*1e3, 1) if dzm is not None else 0.) for w in range(N)])
    rec = []; env.substep_hook = lambda s: rec.append(env.ctrl.clone())
    cv_on = cores[0].cv_input; n_cv = [0]
    if cv_on: print('live CV input: the env\'s CV (holder.cv mode %s) drives the cores\' fusion' % env.x_cv['cfg'].get('mode', 'ideal'))
    layout = cores[0].ckpt_layout; hold = cores[0].hold
    steps = a.steps or (env.nframes-1)//env.frame_step
    for t in range(steps):
        if bool((env.frame >= env.nframes-1).all()): break
        with torch.no_grad(): y = net_gpu(env.obs_actor, DX['obs'])
        for w, c in enumerate(cores):
            yc = c.act(obs[w], imgs[w]).cpu(); upd('act_cpu_vs_gpu', float((yc[:nu]-y[w, :nu].cpu()).abs().max()), (t, w)); upd('gate_logit_cpu_vs_gpu (unused)', float(abs(yc[nu]-y[w, nu].cpu())), (t, w))
        k_start = [c.frame for c in cores]
        outs = [c.command(y[w].cpu()) for w, c in enumerate(cores)]
        env.x_dcmd = mu+sd*y[:, :nu]; env.x_go = y[:, nu] > 0                             # = rl/eval_pickup.py (direct)
        if cv_on: cvb = (h['dm'].cpu().double().numpy().copy(), h['thm'].cpu().double().numpy().copy(), env.x_cv['nupd'].cpu().numpy().copy())
        rec.clear(); env.step(torch.zeros(N, nu, device=dev))
        if cv_on:   # the env's CV measurement of this step (recovered from its blend) -> the core's fusion (window, gain) -> the same estimate
            dma, tha, nua = h['dm'].cpu().double().numpy(), h['thm'].cpu().double().numpy(), env.x_cv['nupd'].cpu().numpy(); g = cores[0].cv_cfg['gain']
            for w, c in enumerate(cores):
                if nua[w] > cvb[2][w]:
                    took = c.cv_update(cvb[0][w]+(dma[w]-cvb[0][w])/g, cvb[1][w]+(tha[w]-cvb[1][w])/g, frame=k_start[w])
                    upd('cv_update_refused_by_core', float(not took), (t, w))
                else: upd('cv_window_open_without_env_update (info)', 0., (t, w))
                upd('cv_estimate_vs_env_m_rad', float(max(np.abs(c.cv_dm-dma[w]).max(), abs(c.cv_th-tha[w]))), (t, w)); upd('cv_nupd', float(abs(c.cv_nupd-nua[w])), (t, w))
            n_cv[0] += int((nua > cvb[2]).sum())
        R = torch.stack(rec).cpu()                                                        # (8 substeps, N, 54)
        rendered = DX['tick'] % every == 0
        for w, c in enumerate(cores):
            ticks, ctrl_sub = outs[w]; d = np.abs(ctrl_sub-R[:, w].numpy())
            upd('ctrl_arm', float(d[:, c.arm_idx].max()), (t, w)); upd('ctrl_finger', float(d[:, c.finger_idx].max()), (t, w))
            for k, tk in enumerate(ticks):
                upd('tick_arm', float(np.abs(tk['arm_q']-R[k*hold, w].numpy()[c.arm_idx]).max()), (t, w))
                upd('tick_finger', float(np.abs(tk['finger_q']-R[(k+1)*hold-1, w].numpy()[c.finger_idx]).max()), (t, w))
            upd('frame', float(abs(c.frame-int(env.frame[w]))), (t, w))
            o, im = c.observe(env.qpos[w, aq].cpu().numpy(), env.qvel[w, av].cpu().numpy(), DX['ring'][0][w].cpu() if rendered else None)
            obs[w], imgs[w] = o, im
            dv = (o-env.obs_actor[w].cpu()).abs(); v = float(dv.max())
            if v > worst.get('obs', -1.):
                i = int(dv.argmax()); upd('obs', v, (t, w, next(l['name'] for l in layout if l['start'] <= i < l['start']+l['size'])))
            upd('img', float((im.int()-DX['obs'][w].cpu().int()).abs().max()), (t, w))
        if t % 100 == 0: print(t, {k: f'{v:.2e}' for k, v in worst.items()}, flush=True)
    print('steps', t+1, 'worlds', N, 'frames', env.frame.tolist()+([f'CV updates {n_cv[0]}'] if cv_on else []))
    for k, v in worst.items(): print(f'  max |diff| {k:32s} {v:.3e}  at {where.get(k)}')
    lim = {'cmd_mu_vs_env': 1e-4, 'cmd_sd_vs_env': 1e-4, 'pipette_nominal_vs_env': 1e-4, 'direct_start_vs_env_reset': 1e-5, 'obs': 1e-4, 'img': 0., 'act_cpu_vs_gpu': 5e-3,   # normalised output: CPU vs GPU float rounding (<= 5e-3 x cmd_sd rad)
          
           'ctrl_arm': 1e-5, 'ctrl_finger': 1e-5, 'tick_arm': 1e-5, 'tick_finger': 1e-5, 'frame': 0., 'cv_update_refused_by_core': 0., 'cv_estimate_vs_env_m_rad': 1e-5,
           'cv_nupd': 0.}
    bad = [k for k, v in lim.items() if worst.get(k, 0.) > v]
    print('DIRECT PARITY', 'OK' if not bad else f'FAILED: {bad}'); return 0 if not bad else 1


if __name__ == '__main__':
    sys.exit(main())
