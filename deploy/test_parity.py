"""Parity of deploy/student_core.py with the training env (rl/vega_res_env.py + rl/vega_extras.py), step by step.

The training env runs N worlds from frame 0 with the student config (holders moved per episode, measured by the head-camera error model,
hole pairs); the core follows each world: same measurement at the start, the env's joint state and the env's wrist depth renders as its
sensors, the env's action as its action. Checked every step: the 1027-d observation, the depth image the student sees, the network output
(core on CPU vs the env-side network on the GPU), and the actuator command of all 8 physics substeps (arm ticks at 100 Hz, fingers).
Physics fidelity does not matter here (assets/ is missing, so the robot / hand meshes are 1 mm spheres): only the bookkeeping is compared.

  .venv-rl-head/bin/python -I deploy/test_parity.py [--worlds 4] [--steps 0 (= whole episode)] [--device cuda:0]
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'rl'), str(ROOT/'deps_from_g1ps'/'tools'/'rl')]
from deploy import scene as S          # noqa: E402
S.patch_training_loaders()
from deploy.student_core import StudentCore, Measurement   # noqa: E402
import vega_res_env as E               # noqa: E402

CKPT = ROOT/'results/student_d02v3_ego_ftmount_g3/final.pt'
CONFIG = ROOT/'rl/configs/student_d02v3_ego_ft_mount.json'
TASK = ROOT/'tasks/task_d02_straight_v3_desk'


def main():
    p = argparse.ArgumentParser(); p.add_argument('--worlds', type=int, default=4); p.add_argument('--steps', type=int, default=0)
    p.add_argument('--device', default='cuda:0'); p.add_argument('--ckpt', default=str(CKPT)); p.add_argument('--config', default=str(CONFIG))
    p.add_argument('--task', default=str(TASK)); p.add_argument('--seed', type=int, default=7); a = p.parse_args()
    C = json.loads(Path(a.config).read_text()); N = a.worlds; dev = a.device
    # dr: only what changes the command bookkeeping (p01: the table height re-anchoring, applied from the reset); no physics / noise DR
    dr = {k: C['dr'][k] for k in ('base_z_mm', 'base_z_ramp') if k in (C.get('dr') or {})}
    kw = dict(dr=dr, extras=C['extras'], reward_scale=C.get('reward_scale', .01), obs_mode='deployable')
    for k in ('arm_scale', 'finger_scale', 'group_scale', 'thumb_press_scale', 'plunger_weight'):
        if C.get(k) is not None: kw[k] = C[k]
    t0 = time.time()
    env = E.BimanualGpuEnv(Path(a.task), N, device=dev, seed=a.seed, nconmax=C.get('nconmax'), njmax=C.get('njmax'),
                           naconmax_per_world=C.get('naconmax_per_world'), terminate=False, auto_reset=False, **kw)
    print(f'env {time.time()-t0:.0f} s', flush=True)
    cores = [StudentCore(a.ckpt, C, a.task, device='cpu') for _ in range(N)]
    RGO = cores[0].residual_go; nu = env.nu
    env.x_prevnoise = 0.   # (11-18 f) training-only noise on the previous-output inputs (the core has none)
    if RGO: env.x_smask = torch.ones(N, dtype=torch.bool, device=dev)   # (11-20) = record_pickup: every world student-driven, its own go
    net_gpu = StudentCore(a.ckpt, C, a.task, device=dev).net
    # episodes from frame 0 (holders / hole pair / estimate drawn by the env)
    env.reset_envs(torch.ones(N, dtype=torch.bool, device=dev), frames=torch.zeros(N, dtype=torch.long, device=dev))
    env._launch(env.g_kin); env.obs = env._observe(); env._observe_deployable()
    DX = env.x_depth; aq, av = env.aq, env.av; pairs = env.x_holes['pairs'] if env.x_holes is not None else None
    if 'lat' in DX: DX['lat'][:] = 1   # (11-17) per-episode latency: the core's bookkeeping is the 1-render one
    obs, imgs = [], []
    for w, c in enumerate(cores):
        h = env.x_hold; xm = env.x_meas[w].cpu().numpy(); pk, pl = pairs[int(env.x_holes['idx'][w])] if pairs else ('', '')
        dzm = h['stand'].get('dzm')
        meas = Measurement(stand=(*h['stand']['dm'][w].tolist(), float(h['stand']['thm'][w])), rack=(*h['rack']['dm'][w].tolist(), float(h['rack']['thm'][w])),
                           obj_right=tuple(xm[0:4]), obj_left=tuple(xm[4:8]), pick_hole=pk, place_hole=pl, table_dz=float(dzm[w]) if dzm is not None else 0.)
        o, _ = c.reset(env.qpos[w, aq].cpu().numpy(), env.qvel[w, av].cpu().numpy(), meas)
        pend = DX['pend'] if 'pend' in DX else DX['ring'][0]
        c.img = DX['obs'][w].cpu().clone(); c.img_pend = pend[w].cpu().clone(); c.n_img_calls = DX['tick']   # same render phase
        obs.append(o); imgs.append(c.img.clone())
    worst = {k: 0. for k in ('obs', 'img', 'act_cpu_vs_gpu', 'ctrl_arm', 'ctrl_finger', 'tick_arm_q_recon', 'frame')}
    where = {}

    def upd(k, v, info):
        if v > worst[k]: worst[k] = v; where[k] = info
    for w in range(N): upd('obs', float((obs[w]-env.obs_actor[w].cpu()).abs().max()), (0, w))
    rec = []; env.substep_hook = lambda s: rec.append(env.ctrl.clone())
    G_ = C['extras'].get('event_gate') or {}
    steps = a.steps or (env.nframes-1)//env.frame_step+int(round(float(G_.get('cap_s', 0.))/.02))*len(G_.get('events', []))   # + gate holds
    layout = cores[0].sh.actor_layout
    for t in range(steps):
        if bool((env.frame >= env.nframes-1).all()): break
        with torch.no_grad(): act = net_gpu(env.obs_actor, DX['obs']).clamp(-1, 1)
        rec.clear(); tick_before = DX['tick']
        for w, c in enumerate(cores):
            a_cpu = c.act(obs[w], imgs[w]); upd('act_cpu_vs_gpu', float((a_cpu-act[w].cpu()).abs().max()), (t, w))
        outs = [c.command(act[w].cpu()) for w, c in enumerate(cores)]
        if RGO: env.x_go = act[:, nu] > 0; act = act[:, :nu]
        env.step(act)
        for w, c in enumerate(cores): upd('frame', float(abs(c.frame-int(env.frame[w]))), (t, w))   # the gate holds the same steps
        R = torch.stack(rec).cpu()                                   # (8 substeps, N, 54)
        rendered = DX['tick'] % int(DX['cfg']['every']) == 0
        for w, c in enumerate(cores):
            ticks, ctrl_sub = outs[w]
            d = np.abs(ctrl_sub-R[:, w].numpy()); upd('ctrl_arm', float(d[:, c.arm_idx].max()), (t, w)); upd('ctrl_finger', float(d[:, c.finger_idx].max()), (t, w))
            for tk in (ticks if not c.verbatim else []):   # the split (q*, qd*, tau*) recombines into the simulated position target
                kp, kv = c.kp[c.arm_idx], c.kv[c.arm_idx]
                upd('tick_arm_q_recon', float(np.abs(tk['arm_q']+kv/kp*tk['arm_qd']+tk['arm_tau_ff']/kp-tk['ctrl_sim'][c.arm_idx]).max()), (t, w))
            o, im = c.observe(env.qpos[w, aq].cpu().numpy(), env.qvel[w, av].cpu().numpy(), (DX['pend'] if 'pend' in DX else DX['ring'][0])[w].cpu() if rendered else None)
            obs[w], imgs[w] = o, im
            dv = (o-env.obs_actor[w].cpu()).abs(); v = float(dv.max())
            if v > worst['obs']:
                i = int(dv.argmax()); nm = next(l['name'] for l in layout if l['start'] <= i < l['start']+l['size']); upd('obs', v, (t, w, nm))
            upd('img', float((im.int()-DX['obs'][w].cpu().int()).abs().max()), (t, w))
        if t % 100 == 0: print(t, {k: f'{v:.2e}' for k, v in worst.items()}, flush=True)
    print('steps', t+1, 'worlds', N, 'frames', env.frame.tolist())
    for k, v in worst.items(): print(f'  max |diff| {k:18s} {v:.3e}  at {where.get(k)}')
    ok = worst['obs'] < 1e-3 and worst['img'] == 0 and worst['ctrl_arm'] < 1e-4 and worst['ctrl_finger'] < 1e-5 and worst['act_cpu_vs_gpu'] < 1e-3 and worst['tick_arm_q_recon'] < 1e-5 and worst['frame'] == 0
    print('PARITY', 'OK' if ok else 'FAILED'); return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
