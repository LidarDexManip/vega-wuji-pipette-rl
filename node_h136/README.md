# node_h136: run and evaluation scripts of the H136 in-hand line

These are the scripts that launched, forked and evaluated the H136 runs on the training node
(teachers `kin_p01L4ihgH136WM*_left_g3`, configs in `tracker/configs/`). They are copies of what
actually ran, so they carry that node's absolute paths: the repo root (`RR=/data/.../vega-wuji-pipette-rl`),
the script folder (`/data/.../tmp`, with `evalg/` below it) and the environment file (`env_rl.sh`).
Change those three before using them elsewhere. Run names are the short part after `H136WM`
(`n2`, `fs2q`, ...) unless a script says "full folder name".

## Launching and forking

| Script | What it does |
| --- | --- |
| `launch_scratch.sh NAME GPU [FROM STRIDE]` | Start a run from step 0 with an evaluator attached. Refuses if the run folder already holds a state. |
| `launch_resume.sh NAME GPU FROM STRIDE` | Resume a stopped run in place from its kept state. |
| `launch_fork.sh NEW SRC GPU STOP_PID` + `fork_live.py` | Fork a new run from a running one at its last consistent 5-minute save. |
| `launch_cont.sh NEW SRC GPU SRC_PID` + `fork_final.py` | Continue a finished run under a new name ("fork by resume": `latest.pt`, `ihg_latest.pt`, `wm_latest.pt`, `b2_latest.json`, `state.json` are copied, so step count, sampler state and world model carry over). |
| `stop_after_save.py RUN TRAIN_PID EVAL_PID` | Stop a training cleanly right after a save. |
| `switch_fsnq.sh` | The stage switch used once for H136WMfsn -> H136WMfsnq (kept as the record of that switch; process ids are hard-coded). |

## Config generators (`mkcfg/`)

Each writes `tracker/configs/kin_p01L4ihgH136WM<name>_left_g3.json` from a parent config and records
the change in the config's `_note`, so every config names its parent and what differs.

| Script | Runs |
| --- | --- |
| `mkcfg.py`, `mkcfg56.py` | g1-g4, g5-g6 (forks of H136WMf) |
| `mkcfg_h.py`, `mkcfg_i.py` | rounds h and i |
| `mkcfg_fs.py` | fs1, fs2 (from scratch, stage 1) and fs1q, fs2q (stage 2, quiet action noise) |
| `mkcfg_fsn.py` | fsn, fsne, fsnq (from scratch with noisy reference channels) |

## Evaluation (`evalg/`)

The standard evaluation of this line is `eval_quick.sh`: the 136 clips of `skills/data/video_h136b_*`,
12 worlds per clip, deterministic policy, no assist force (`--voc 0`), seed 7, once with the scene's
nominal physics and once with domain randomisation (`--dr`). Success = pipette within 6 mm / 10 deg of
the goal relation and wrist within 15 mm / 15 deg at the time-out, without a drop.

| Script | What it does |
| --- | --- |
| `mk_eval_cfg.py RUN OUTDIR` | Writes the evaluation config: the H136WMb config (136 clips, original randomisation ranges) with the run's own reference gate and observation-noise settings. |
| `eval_quick.sh RUN STEPS GPU` | The standard evaluation; `tab136.py` prints the per-category table. |
| `eval_big.sh RUN STEPS GPU SEED N` | The same with another seed and N worlds per clip (used with seed 11, N = 36). |
| `eval_obsn.sh`, `run_obsn_base.sh` | The standard evaluation with `ihg.spec.obs_noise` keys replaced (noisy or noise-free reference channels). |
| `eval_noise.sh`, `eval_var.sh`, `eval_wrcap.sh`, `eval_run.sh`, `run_var_fs1q.sh` (one level up) | Test conditions: with the training action noise, custom randomisation, wrist offset scale, the takes 10-15 member family. |
| `auto_eval.sh`, `auto_eval2.sh`, `after_run.sh` | Evaluators attached to a training process (every checkpoint, every STRIDE steps, or the last checkpoint). |
| `tab136.py`, `tabfe.py`, `pertake.py`, `sel_b.py` | Tables from evaluation records: per category, per start group of takes 10-15, per grasp-to-pinch take, clip selection for videos. |
| `fs_hist.py`, `fs_stat.py`, `status.py`, `members.py` | Status of runs: evaluation history, speed and training success, per-member success of the takes 10-15 starts. |

`obs_noise_check.py` (top level) checks that the `obs_noise` switch is bit-for-bit neutral when off.
