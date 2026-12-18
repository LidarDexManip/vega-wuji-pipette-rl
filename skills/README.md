# skills: motion connection for the left-hand pipette line

Goal (12-03): learn one skill latent over the HF glove release (LIDAR-GT/wuji-glove-demo, 36 takes) and connect motions with it. Starting from a random initial grip on the pipette, reach the final v15m hold by steering the latent ("spectral steering", after Wu et al., arXiv 2609.37677).

## Steps

| Step | Script | Output |
| --- | --- | --- |
| 1. Motion series | `build_skill_data.py` | `data/skill_series.npz` (50 Hz, speeds 0.8-1.2; fingers, wrist, pipette; pipette masked where not confident) |
| 1b. Segmentation | `segment_motions.py`, `plot_segments.py` | `data/segments.json` / `.csv`: 768 primitives over 36 takes (reach, grasp, lift, gait_step, regrasp, reorient, press, place, ...) |
| 2. Skill latent | `spectral_skills.py` (`train` / `analyse` / `steer`), `plot_analysis.py` | `runs/ss_v3`: encoder z = E(0.3 s window) plus a diffusion predictor of the next 0.3 s, with z entering affinely. Spectral directions = eigenvectors of mean J^T J |
| 3a. In-hand starts | `make_skill_starts.py` | `data/skill_starts.npz`: 177 settled in-hand states (demo grip and fingers, pipette in the air) |
| 3b. Skill LLC | `skill_llc.py` plus `tracker/train_tracker.py` config `"skill"` | z-conditioned low-level controller. Rewards: conditional AMP D(f, f', z), latent consistency, pipette world / grip tracking against the demo clip. Configs `tracker/configs/kin_p01L4skllc{1,2}_left_g3.json` |
| 2b. Four-skill latent (12-06) | `build_skill4_data.py`, `skill_latent4.py` (`train` / `analyse`, `SkillEncoder`), `plot_latent4.py` | `data/skill4_series.npz` (56 new takes: rotate 19, vertical 17, grasp 10, flip 10; 30 Hz) -> `runs/sl4_final`: z (64) = E(16-frame window), decoder predicts the next 16 frames from the past 8 frames + z (spectral form). Each skill is a Gaussian N(r e_c, 0.15^2 I) in z. 5-fold take-level CV: 94.9 % of windows assigned to the right skill (fingers only 94.1 %), silhouette 0.45-0.58 |
| 2c. In-hand goal teacher (12-06) | `make_inhand_goals.py`, `inhand_goal.py` (config `ihg` in `tracker/train_tracker.py`), `eval_ihg.py`, `render_ihg.py` | Basic-pose grips (`data/skill_starts_hp.npz`) -> goals `data/inhand_goals.npz` (axial 3-30 mm, roll 5-45 deg, flip; wrist fixed). One policy: DexGO kernel + conditional AMP + skill-latent likelihood per goal type (axial -> vertical, roll -> rotate, flip -> flip). The robot's finger motion is 4-6x smaller than the glove demos', so the style terms use amplitude-augmented demos: `skill_latent4.py train --finger-rel --amp-aug 0.15` -> `runs/sl4_rel_amp_final`, `ihg.amp_aug 0.15` |
| 4. Steering to v15m | (to do) | closed-loop high-level policy over spectral-direction amplitudes, or grip checkpoints connected by the LLC |

## Commands

```
python skills/build_skill_data.py ~/Downloads/wuji-glove-demo_hf skills/data/skill_series.npz
python skills/segment_motions.py ~/Downloads/wuji-glove-demo_hf skills/data/segments.json
cd skills; python spectral_skills.py train data/skill_series.npz runs/ss_v3 --resid --m-hid '[512, 512]' --r 16 --wd 0.01
python spectral_skills.py analyse runs/ss_v3; python spectral_skills.py steer runs/ss_v3
python -I build_skill4_data.py ~/Downloads/wuji-glove-demo_hf_new data/skill4_series.npz
python -I skill_latent4.py train data/skill4_series.npz runs/sl4_final --within-sd .15 --steps 6000 --hold ''   # (default --hold = 10 evaluation takes)
cd ..; python -I skills/make_skill_starts.py tasks/task_p01L4vtec_left_take4 skills/data/skill_starts.npz
cd tracker; python -I train_tracker.py configs/kin_p01L4skllc2_left_g3.json
```

Large files are not committed: `data/*.npz` and `runs/`. Rebuild them with the commands above.
