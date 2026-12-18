"""(12-17) world-model line (skills/wmd): build the training env + in-hand-goal hooks + PPO runner from a train_tracker config, for the dev /
check / collect scripts (the trainer itself is tracker/train_tracker.py with the config key "wm"). Mirrors train_tracker.py's construction."""
import json, sys
from pathlib import Path
from types import SimpleNamespace
import torch
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT/'tracker'), str(ROOT/'deps_from_g1ps/tools/rl'), str(ROOT/'skills')]
import tracker_env as E, gpu_train as GT, inhand_goal as IH

DEF = dict(num_envs=1024, device='cuda:0', seed=0, steps_per_env=24, lr=3e-4, init_std=.1, entropy_coef=.001, arm_scale=None, finger_scale=None, group_scale=None,
           reward_scale=.01, no_value_clip=True, deployable=False, dr=None, extras={}, nconmax=200, njmax=1600, naconmax_per_world=400, starts=None, num_mini_batches=4)


def build(cfg_path, num_envs=None, seed=None, ckpt=None, voc=None, device='cuda:0'):
    cfg_path = Path(cfg_path); C = {**DEF, **json.loads(cfg_path.read_text())}; rel = lambda x: (Path(x) if Path(x).is_absolute() else (cfg_path.parent/x)).resolve()
    if num_envs: C['num_envs'] = num_envs
    if seed is not None: C['seed'] = seed
    TR = C.get('tracker', {}); kw = dict(dr=C['dr'], extras=C['extras'], reward_scale=C['reward_scale'])
    for k in ('arm_scale', 'finger_scale'):
        if C[k] is not None: kw[k] = C[k]
    if C['group_scale']: kw['group_scale'] = C['group_scale']
    if C['deployable']: kw['obs_mode'] = 'deployable'
    kw.update(voc_scale=float(TR.get('voc_start', 0.) if voc is None else voc), voc_kp=TR.get('voc_kp', 400.), voc_kd=TR.get('voc_kd', 40.), voc_free_frac=TR.get('voc_free_frac', 0.),
              warp=tuple(TR.get('warp', (1., 1.))), idle_finger_mask=bool(TR.get('idle_finger_mask', False)), press_progress_w=float(TR.get('press_progress_w', 0.)), timefree=TR.get('timefree'))
    for _k in ('plunger_weight', 'thumb_press_scale'):
        if C.get(_k) is not None: kw[_k] = C[_k]
    env = E.BimanualGpuEnv(rel(C['task']), C['num_envs'], device=device, seed=C['seed']+1, nconmax=C['nconmax'], njmax=C['njmax'], naconmax_per_world=C['naconmax_per_world'], starts=C['starts'], **kw)
    B = IH.InHandGoal(env, C['ihg'], ws=1)
    a = SimpleNamespace(**{k: C[k] for k in ('steps_per_env', 'lr', 'init_std', 'entropy_coef', 'no_value_clip', 'deployable', 'num_mini_batches')})
    venv, runner = GT.make_runner(env, a, None)
    if ckpt: runner.load(str(ckpt), map_location=env.device)
    RS = float(env.reward_scale); orig = env._reward_and_termination; last = {}
    def wrapped(res_):   # as train_tracker.py: the ihg reward is added on top of the env's
        out_ = orig(res_); info_ = out_[3]; add_, gate_, bx_ = B.step_reward(info_); info_['extras'] = {**(info_.get('extras') or {}), **bx_}; last['bx'] = bx_
        return (out_[0]+add_*RS, *out_[1:])
    env._reward_and_termination = wrapped
    return SimpleNamespace(C=C, env=env, B=B, venv=venv, runner=runner, last=last, E=E)
