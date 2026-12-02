# Real-robot runtime: the d02 student on the Vega-U

This runs the deployable student (`results/student_d02v3_ego_ftmount_g3/final.pt`) on the real robot, with the head ZED calibrated against the task scene. Nothing in it needs `assets/`: the meshes are not used. The scene loads with its file meshes replaced by 1 mm spheres, and kinematics, inertias, gains and holder geometry are unchanged (`deploy/scene.py`).

**Status (2026-11-12):**

- The only motion commanded so far is the head, moved to the calibrated neck pose (with your OK). The arms and hands have not been commanded.
- The bridge and the head capture have run read-only against the real robot.
- The first calibration capture (arms folded) is analysed in "Measured on the robot".

## Pieces

| File | Venv | What it does |
|---|---|---|
| `deploy/student_core.py` | `.venv-rl-head` | The student for one robot. It calls the training code (`rl/vega_res_env.py`, `rl/vega_extras.py`) on a one-world stand-in: observation, action, holder re-anchoring and the 100 Hz arm command path. |
| `deploy/test_parity.py` | `.venv-rl-head` | Steps the core and the training env in lockstep, whole episodes. |
| `deploy/zed_calib.py` | `.venv-rl-head` | Head-camera calibration and the start estimate: table plane, robot-vs-table height, near table edge, depth noise, and the holder/tube estimate → `measurement.json`. `selftest` renders a capture with known errors. |
| `deploy/env_check.py` | `.venv-rl-head` | Real table setup vs the task scene: the scene projected on the real image, rendered from the same camera (real − scene depth), top-down height maps. |
| `deploy/wristcam.py` | `.venv-rl-head` | Turns D405 z-depth into the student's 96×72 images. `python deploy/wristcam.py` prints the trained mount axes. |
| `deploy/run_student.py` | `.venv-rl-head` | The runner: start pose, run, log. |
| `deploy/direct_core.py` | `.venv-rl-head` | Direct (absolute-command) students, e.g. `student_p01L4Ad2cDt`: see "Direct students" below. The runner picks it from the checkpoint. |
| `deploy/direct_start.py` | `.venv-rl-head` (GPU) | A direct student's start command for a measured pipette place, computed with the training env. |
| `deploy/test_direct_parity.py` | `.venv-rl-head` (GPU) | Steps the direct core and the training env in lockstep. |
| `deploy/p01_start.py` | `.venv-rl-head` | p01 tasks: the pipette's place and the table height from one head capture → `measurement.json`. |
| `deploy/hw/bridge.py` (`run_bridge.sh`) | Dexmate `.venv` | Owns the arms and hands, streams 100 Hz, enforces the limits. `--fake` runs it with no robot. |
| `deploy/hw/head_capture.py` (`run_head_capture.sh`) | Dexmate `.venv` | Read-only: head depth, image, IMU, neck and arm joints → `.npz`. |
| `deploy/hw/head_pose.py` (`run_head_pose.sh`) | Dexmate `.venv` | **Moves the head** slowly to the calibrated pose (0.878, 0.017, 0.386). |
| `deploy/hw/d405_stream.py` (`run_d405_stream.sh`) | Jetson `~/pipette_rs/env` | Read-only: streams both wrist D405s (depth, optional colour) over TCP :47620. |
| `deploy/hw/d405_capture.py` | Jetson `~/pipette_rs/env` | Read-only: a burst from every D405 → `.npz` (serials, intrinsics, depth scale). |
| `deploy/d405_view.py` | `.venv-rl-head` | Live view: colour, depth, and the student's 96×72 input per wrist camera. `s` saves. |
| `deploy/calib/head_zed_SN55808760.json` | - | The head camera's factory intrinsics at 960×600. |

```
 .venv-rl-head                                   Dexmate .venv
 run_student.py ── 50 Hz ──┐  UDP 127.0.0.1   ┌── bridge.py ── 100 Hz ── dexcontrol Arm (L, R)   [never dexcontrol.Robot()]
   StudentCore             ├─ ticks ─────────>│     limits, rate caps, watchdogs,          └── WujiHands (teleop class, by node id)
   wrist D405 ×2           └<─ state ─────────┤     E-stop -> hold
 zed_calib.py <── capture.npz ── head_capture.py (read-only; camera route / state route in separate processes)
```

## What was verified

- **Parity with training** (`deploy/test_parity.py --worlds 8`, whole episodes, 979 steps): the core matches the env every step. Holders were moved, estimated with the head-camera error model, and hole pairs drawn.
  - Observation: max |diff| 1.7e-6.
  - Wrist-image timing: exact.
  - Finger commands: exact.
  - Arm commands, all 8 substeps: 1.7e-6.
  - The CPU network vs the GPU one: 2e-4.
- **Calibration selftest** (`zed_calib.py selftest`, rendered with the head 3 cm higher and pitched 0.4°, holders moved, stereo noise):

  | | True | Recovered |
  |---|---|---|
  | Height | 3.04 cm | 2.89 cm |
  | Pitch | −0.40° | −0.36° |
  | Near edge | 0.517 m | 0.517 m |
  | Stand | | 2.0 mm, 1.1° |
  | Rack | | 1.6 mm, 0.1° |
  | Pick hole | | correct |

- **End-to-end against `run_bridge.sh --fake`:** the whole 19.6 s reference ran.
  - 979 steps with 0 late; step period 20.00 ms median, 20.3 ms max.
  - Compute 5.7 ms mean, 11.7 ms max, with 1 torch thread. With the default 20 threads a step took about 95 ms.
- **Real robot, read-only:**
  - The bridge reported the arms at 100 Hz for 15 s in hold with no fault, and decoded the E-stop as released.
  - The head capture returned 20 depth frames, the image, the IMU and the joints.

## Measured on the robot (11-12)

- **Head camera:** ZED X Mini SN55808760, factory fx 367.8, cx 472.7, cy 301.0 at 960×600. The scene's camera assumes f 357.5 with a centred principal point.
- **Arm state:** 90 Hz, p99 gap 13 ms, with a rare ~200 ms gap. The bridge faults at 250 ms.
- **`state/estop`:** irregular, gaps up to 2.9 s. The bridge acts on the latest value and treats nothing for 5 s as pressed.
- **Head pose:** moved from home (−0.08, 0, 0) to (0.887, 0.022, 0.389), within 0.009 rad of the calibrated (0.878, 0.017, 0.386).
  - Neck friction stops it about 0.03 rad short. One overshoot command, then the exact target, fixed it (`run_head_pose.sh --target` with the overshoot, then the default).
- **Camera vs gravity:** the ZED IMU says 28.38° down and −1.64° roll; the kinematics at the measured neck say 28.52° and −1.11°. The head kinematics hold (pitch within 0.14°).
- **Table:**
  - It is tilted 0.9° relative to gravity: down by 0.93° going away from the robot, 0.04° sideways. That is the table, or the neural depth bending with distance; a spirit level settles it.
  - The calibration now takes the camera's pitch and roll from the IMU (`--orient imu`, the default with IMU data), not from a level-table assumption.
  - Under the holders the real table is 2.3 cm lower than the scene's, in the robot frame: z 0.697 vs 0.720 m. The shoulder axis is therefore 52.2 cm above the table, not 49.9 cm → `--base-z +0.023`, or lower the Lift 2.3 cm.
  - The near edge is at x ≈ 0.51 m vs 0.517 in the scene. Only part of it is visible past the arms.
  - Depth noise on the table: 2.2 mm plane residual (0.08 px disparity), 1.7 mm temporal, at 0.84 m.
- **Holders** (`env_check.py`, `env_on_image.png`, `env_depth_compare.png`):
  - The rack and stand are where the scene has them, to within a few cm by eye. But their shapes differ:
    - the real rack is a smaller blue grid in a foam box;
    - the real stand is a bulkier black block, its base reaching further toward the robot.
  - The real pipette stands about 1 cm to the robot's left of the scene pipette.
  - No tube is in r1c1, the reference's pick hole: the camera sees into the hole.
  - With the arms folded, the hands hover over both holders: only 4 % (rack) and 11 % (stand) of the scene holders is visible. Offsets need a capture with the arms out of view.
- **Estimator:** the holder estimator (`ego_holders`, template matching against the scene's holder shapes) finds neither real holder (negative scores). So the calibration writes no `measurement.json`. The student needs either holders that match the scene models, the real holders' models in the estimator, or the real holders placed at the scene poses within a few mm (then `--meas nominal` describes them).

## Procedure

### 1. Head camera calibration

The head moves, about 1 rad at 0.15 rad/s. Clear the space around the head.

```bash
deploy/hw/run_head_pose.sh --dry-run          # prints the move
deploy/hw/run_head_pose.sh                    # moves the head to (0.878, 0.017, 0.386)
deploy/hw/run_head_capture.sh calib.npz       # read-only
.venv-rl-head/bin/python -I deploy/zed_calib.py analyse calib.npz   # -> calib_calib/{report.json, overlay.png, measurement.json}
MUJOCO_GL=egl .venv-rl-head/bin/python -I deploy/env_check.py calib.npz   # -> calib_calib/{env_check.json, env_on_image.png, env_depth_compare.png, env_topdown.png}
```

Read `report.json`:

- **`camera_vs_gravity`:** the IMU against the kinematics (head kinematics check), and the table's tilt against gravity.
- **`robot_vs_table.recommended_base_z_m`:** how much higher the real shoulders sit above the table, under the holders, than in the scene. Fix one of these if it exceeds ~1 cm:
  - rebuild the task: `tracker/build_demo_task.py ... -- ... --base-z dh` (README, Open items 1);
  - or set the Lift. dexcontrol does not expose the Lift on vega_1u.
- **`camera_vs_table.d_depression_deg` / `d_roll_deg`:** head kinematics/mount vs the URDF, or a table that is not level. Above ~0.5° this needs checking. The estimate corrects pitch and roll from the table plane, assuming a level table.
- **`near_edge`:** the table edge in the robot frame vs the scene (`tracker/move_table.py --near-dx`).
- **`depth_noise`:** the disparity std against the stereo model the student was trained with.
- **`overlay.png`:** the estimated holders (green) vs nominal (red), and the edge (yellow).
- **`fatal` / `warnings`:** with any fatal entry no `measurement.json` is written.

### 2. Bring-up (each stage only after the previous one looked right)

Start the bridge in one terminal, the runner in another. Ctrl-C in the runner sends hold; Ctrl-C in the bridge holds for 0.3 s, then disables the hands (the fingers go limp).

| Stage | Bridge | Runner | Objects |
|---|---|---|---|
| a. Rehearsal on the real state | `--arms --hands` (read-only) | `--meas M --wristcam ...` | any |
| b. Arms, reference playback | `--arms --execute` | `--residual-scale 0` | **none on the table** |
| c. Arms + hands, playback | `--arms --hands --execute` | `--residual-scale 0` | none |
| d. The student | `--arms --hands --execute` | `--residual-scale 1` | holders, tube, pipette |

- **Stage a:** nothing moves. It checks the timing, the wrist cameras and the start-pose plan.
- **Stage b:** shows how the real arm controller tracks the reference, against the bridge's tracking watchdog and the logs.
- **After a run:** check the logs (`deploy/logs/run-*.npz`): `arm_q` vs `arm_q_cmd`, `compute_ms`, the wrist `images`.

```bash
deploy/hw/run_bridge.sh --arms --hands --execute [--set-position-mode]
.venv-rl-head/bin/python -I deploy/run_student.py --meas calib_calib/measurement.json --wristcam d405 --d405 SN_RIGHT SN_LEFT [--residual-scale 0]
```

## Safety layers

1. **Runner:**
   - it refuses without wrist depth cameras (unless `--allow-no-wristcam`) and without a usable measurement;
   - the start move is checked to stay ≥ 3 cm above the table (wrists and fingertips), and the operator confirms both the move and the run;
   - the policy's own command path is the trained one: joint margin 0.1 rad, 2.5 rad/s cap.
2. **Bridge** (independent of the runner):
   - joint range minus 0.1 rad on every target;
   - per-tick caps: run 3.0 rad/s arm, 6 rad/s finger; slow moves at most 0.3 and 1.0 rad/s;
   - hold when the runner is silent for 60 ms;
   - fault (hold the measured pose) on arm tracking error > 0.3 rad for 0.3 s, stale arm or hand state > 250 ms, non-finite commands, or a loop error;
   - E-stop (pressed or unknown) → hold the measured pose until restart;
   - without `--execute` it sends nothing.
3. **Robot:** the hardware E-stop. The hands' current limit is 1.0 A per joint while the bridge runs.

## Open items before stage d

1. **Wrist depth cameras.** The student needs two D405-like depth cameras on the trained bracket (`python deploy/wristcam.py`: position, optical axis and image axes in each wrist frame; ±5 mm / ±3° was trained). The robot has none: its only wrist camera is the monocular right ZED X One S. Install `pyrealsense2` in `.venv-rl-head` when they are mounted.
2. **Holders.** The real rack (blue, in a foam box) and the U-frame stand differ from the scene models the student learned to insert into. The calibration's overlay and scores show how the estimator copes. The insertions themselves are trained on the scene geometry.
3. **Gains.**
   - Hands: the default is kp 4.0 / kd 0.085 written (sim kp 2.0 ×2, kv 0.06 ×√2, as the Wuji reorient deploy). The firmware applies about 1.9× (fw 2.13.1; the new right hand runs 2.10.0).
   - Arms: the real controller's gains are unknown; training randomised kp 0.5–2× around 250–500 N·m/rad. Stage b measures the tracking.
   - The arm command splits the simulated position target into position + velocity (`--arm-cmd split`). The torque feed-forward is folded into the position (there is no torque channel).
4. **Rectified intrinsics.** dexsensor does not publish the ZED's rectified intrinsics; the factory values are used (difference well under 1 %).
5. **Head mapping.** The joints `head_j1..3` are assumed to map to the scene's neck angles as in `perception/ego_holders.py`. The calibration's tilt and roll differences will show if not.

## Wrist D405s (11-16)

- **Connection:** two D405 on the Jetson's USB through one USB 2.1 hub: serial 335122271104 on port 1-2.3.3, serial 335122270560 on port 1-2.3.4. Firmware 5.12.14.100.
  - Which is the left and which the right wrist is not confirmed yet.
  - USB 2 is shared by both: depth 640×480 @30 fits, but depth plus colour only at 15 fps. Move them to USB 3 ports if possible.
- **Software:** the Jetson's system Python cannot make venvs (no `python3-venv`, sudo needs a password). `~/pipette_rs/env` is a Python 3.10 conda env from `~/miniconda3` with `pyrealsense2==2.59.2`, numpy and pillow; the cp312 wheels need glibc 2.38, the Jetson has 2.35. The cameras open through the video devices; no udev rule was needed.
- **Intrinsics:** fx ≈ 390 px at 640×480, as the student's camera model assumes.
- **Mount:** camera 335122270560 (right wrist) is rolled about 180° (see "real vs simulated view" below; it first looked like 90° by eye). At the mirrored arm pose of 11-16 the trained mount gives both an upright view within 3°, so that camera's mount needs rotating; training covered ±3°.
- **Streaming:** `deploy/wristcam.D405Pair` assumes cameras on the local USB. On this robot the runner needs the Jetson stream as its wrist image source (to do).

```bash
deploy/hw/run_d405_stream.sh            # on the Jetson, via ssh; Ctrl-C stops
.venv-rl-head/bin/python -I deploy/d405_view.py
```

## Finger servo response (11-16)

How it was measured: `deploy/hw/run_hand_sysid.sh` moves the fingers, `deploy/hand_sysid_analyse.py` analyses the log. Log and results are in `~/Pictures/vega-hand-sysid/hand-sysid-20261116-150454*`.

- Both hands, all 20 joints, one at a time from a half-open pose, with a 1.0 A current limit.
- Steps: 0.05 rad (linear regime), 0.15–0.25 rad, and 0.2–0.9 rad (current-limited).
- Gains written: kp 4.0 / kd 0.085 (the bridge default) and kp 1.5 / kd 0.1 (the teleop default).
- Compared with the same steps on the training simulation's finger actuators: kp 2.0, kv 0.06 × the training randomisation (kp ×0.7–1.4, kv ×2.1–4.2).
- Each hand's own gains and limit were restored afterwards: left kp 12 / kd 0.3 / 1.5 A; right kp 5 / kd 0.1 / 1.0 A.

Medians per joint group (thumb / mcp_flex / mcp_abd / pip / dip):

| | Real kp 4.0 / kd 0.085 | Real kp 1.5 / kd 0.1 | Sim, training range |
|---|---|---|---|
| Latency: command → first 3 mrad, large step | 4–6 ms | 4–7 ms | 3–5 ms (no transport delay) |
| Overshoot | none (≤ 0.8 % typical) | none (≤ 2.5 % typical) | 0 (fit ζ ≈ 2.3–3.6) |
| Time to 63 % (small step) | 22–29 ms | 55–77 ms | 98–105 ms |
| Tiny step (0.05 rad) reached | left 58–87 %, right 89–98 % | left 36–103 %, right 70–92 % | 100 % |
| Peak speed, large step (rad/s) | thumb 4–5, mcp_flex 10–11.6, pip 7–8.4, dip 6.5–8 | 4–7 | thumb 4, mcp_flex 6, pip 5.7, dip 5.1 |

- **Over-damped, low latency:** no ringing on any joint. Transport and firmware delay is about 1–3 ms over the simulation, far below one 20 ms policy step.
- **Speed vs training:** at the bridge default the fingers are 3–4× faster (time to 63 %) and up to 2× quicker at peak than anything the student saw in training. kp 1.5 / kd 0.1 is closer, but still faster.
- **Friction:** a small command stops short, more on the left hand (fw 2.13.1) than the right (fw 2.10.0). The simulation has no such deadband.
- **Peak speeds** are those of these step sizes at 1.0 A, not the motors' limit. The mcp_abd steps (0.2–0.3 rad) are too small to show a top speed.
- **Hand gains: open.** Pick the written gains that reproduce the training simulation's time to 63 % (~100 ms) and peak speed, accepting more friction error at lower kp. A short gain sweep with this test settles it.

## Wrist cameras: real vs simulated view of the hands (11-16)

How it was measured: `deploy/wristcam_compare.py`. Pictures are in `~/Pictures/vega-wrist-cameras/compare-20261116/compare.png`.

- Both D405s were captured with the arms raised and mirrored and the hands limp.
- The student's simulated wrist cameras (trained bracket) were rendered at the same arm and finger angles. The hand meshes are now in `assets/wuji`, and `deploy/scene.py` strips only the meshes that are missing.
- Matching uses the near depth (< 35 cm).

Findings:

- **Which wrist:** SN 335122271104 is the LEFT wrist camera and SN 335122270560 the RIGHT; the views match the sim render of that side.
- **Right camera is upside down:** fit −184° roll, −3° pitch, +1° yaw against the trained orientation. Its own hand appears at the image top (pixel u 29, v 16 of 96×72) where the sim has it at the bottom (70, 57): mirrored through the centre.
  - A 180° turn loses no field of view, so rotating the image 180° in software is an exact fix for the angle (a 90° turn would not be). Turning the camera on its bracket fixes it too.
- **Left camera orientation is close:** roll +1°, pitch −1.5°, yaw −2.4°, inside the trained ±3°. The other hand appears where the sim puts it.
- **The own hand looks smaller:**
  - It covers 5–6 % of the student image within 25 cm, against 14.5 % in the simulation.
  - The left hand sits at 8.5 cm vs 9.5 cm in the simulation; the right at 15 cm vs 9.5 cm.
  - The fit puts the left camera about 18 mm further out from the palm and 10 mm further back than the trained bracket (training: ±5 mm). The fit is weak (near-pixel IoU 0.47): the limp, gloved fingers do not show the palm and the D405 sees little under 7 cm. Re-measure with the hands holding an open pose.
- **Gloves:** the real hands wear black knit gloves; the simulated hand is bare. Their depth comes through well above 7 cm.

## Finger friction (11-16)

How it was measured: `deploy/hw/hand_friction.py`. Each finger joint follows a slow triangle at 0.15 rad/s, both hands, at 1.0 A. Results: `~/Pictures/vega-hand-sysid/hand-friction-20261116-155541*`. The hands' own settings were restored afterwards.

| | Left (fw 2.13.1) | Right (fw 2.10.0) | Training sim |
|---|---|---|---|
| Friction (half the current difference up vs down) | 0.06–0.11 A | 0.06–0.11 A | 0: `dof_frictionloss` 0, no friction randomisation |
| Deadband at kp 4.0 / kd 0.085 | 7.5–14 mrad (0.4–0.8°) | 1.7–3.8 mrad | 0 |
| Deadband at kp 1.5 / kd 0.1 | 21–30 mrad, up to 48 | 3–9 mrad | 0 |

- **Left hand:** behaves as Coulomb friction. Friction ÷ deadband ≈ 2 × the written kp, as your notes give for firmware 2.13.1.
- **Right hand:** the same friction gives a 3–4× smaller deadband. Friction ÷ deadband would suggest 5–12× the written kp, but that indirect estimate is wrong. Measured directly, as the current jump at the onset of a 0.05 rad step before the joint moves (a lower bound), the effective gain is: left 1.3–1.5× written at kp 4 and 1.5–1.7× at kp 1.5; right 2.0–2.5× and 2.8–3.7×. So the right hand is about 1.6–2.3× stiffer for the same written gains. Its small deadband must also come from something else in firmware 2.10.0, probably integral action or friction compensation.

## Holders vs the scene (11-16)

- **Scene rack:** 2×5 bores of 29 mm, pitch 36.4 / 38.9 mm, for a 28.8 mm diameter tube (rim 12.9 cm above the table). The rack is 25.8 × 14.4 cm, 6.0 cm tall.
- **Scene stand:** 6.2 × 5.9 cm, 11.6 cm tall; the pipette top is 27.8 cm above the table.
- **Real rack, 11-12** (blue, in a foam box, partly hidden by the left hand):
  - top 5.7 cm (scene 6.0) and roughly at the scene's place;
  - **its holes repeat every ~16 mm along the long side** (from the image). That is a rack for small tubes (1.5–2 mL class); the scene's 28.8 mm tube does not fit.
  - The foam box makes the footprint larger.
- **Real stand, 11-12:** a black block, bulkier than the scene's, its base reaching toward the robot. The pipette stood about 1 cm to the robot's left of the scene's.
- **Table on 11-16:** no stand, no pipette, no centrifuge. A different blue rack (21 × 6.6 cm, 3.8 cm tall, ~16 mm pitch) lies at x 0.37, y +0.40, far to the robot's right; the table is cluttered (tools, parts box, drill).
- **Table height:** this capture gives 1.7 cm lower than the scene under the holders (2.3 cm on 11-12) and a 0.8° slope.

## Arm tracking (11-16)

How it was measured: `deploy/hw/arm_track.py` (moves the arms) and `deploy/arm_track_analyse.py`. Data: `~/Pictures/vega-arm-track/arm-track-20261116-160843*`.

- One joint at a time, 0.1 rad away from the nearer limit, around the raised pose, streamed at 100 Hz with `set_joint_pos_vel`.
- Compared with the training simulation's servos fed the same commands (velocity feed-forward folded in as in training).

| | Real j3, j4 | Real j1, j2, j5, j6, j7 | Training sim (nominal / kp × 0.5) |
|---|---|---|---|
| Dead time (command → 5 mrad) | 50 ms | 40–60 ms | 10 ms |
| 0.1 rad step, time to 90 % | 110–120 ms | 470–590 ms | 70–80 ms |
| 1 Hz sine, position only: lag / amplitude | 233–245 ms / 0.67 | 242–271 ms / 0.64–0.66 | 40–62 ms / 0.97 |
| 1 Hz sine, with velocity feed-forward | 27–37 ms / 0.99–1.00 | 49–75 ms / 0.75–0.79 | ~0 ms / 1.01–1.05 |
| 2 Hz sine, with velocity feed-forward | 38–39 ms / 0.90–0.92 | 43–57 ms / 0.67–0.72 | ~0 ms / 1.03–1.13 |

- **Position-only commands:** the real arm lags about 250 ms and reaches only two thirds of a 1 Hz motion. This matches the teleop's 0.41 s note.
- **With velocity feed-forward** (the runner's default `--arm-cmd split`): it is much better, but still 30–75 ms late and 20–30 % short on the shoulder and wrist joints. On top comes a 40–60 ms dead time.
- **Training:** the simulation tracks with ~0 lag and full amplitude, and the student never saw an action delay (no `action_delay` randomisation).
- **Size of the error:** at the reference's peak joint speeds (up to 1.7 rad/s), 50–75 ms of lag means about 0.1 rad of tracking error, centimetres at the hand.

## Real vs simulated depth figures (11-16)

Made with `deploy/depth_figures.py`. Output: `~/Pictures/vega-depth-figures/{head,wrist}_real_vs_sim_depth.png`.

## Direct students: `student_p01L4Ad2cDt`, physical left hand (12-01)

The direct student is one network that runs the whole episode: 10.74 s, 537 steps. It outputs the absolute joint command, so no reference playback and no IK re-anchoring run on the robot. The trainer's reference for it is the Direct Student Deployment Guide. When the checkpoint has `direct`, `run_student.py` uses `deploy/direct_core.py` instead of the residual core. The task scene is relabelled: `R_arm_*` / `r_*` are the physical left arm and hand. Joint values, signs and order are the same as the robot's (`tracker/make_lr_template.py` renames the joints; it does not mirror them). So the bridge's [left, right] arrays line up without changes.

The core reproduces the training env's direct path, checked by `test_direct_parity.py`:

- **Inputs:** 491 floats.
  - Joint history: (q, qdot, previous output) for the last 3 steps. Finger qdot is the 50 Hz first difference.
  - Episode progress.
  - The head camera's pipette estimate, measured once: the body origin in `base_link`, and the yaw offset from the nominal place.
- **Image:** the physical left wrist D405 as the network's camera 0, fed unrotated like the old left camera. The network does not mirror camera 0. Camera 1 is zeros.
- **Command path:** cmd = `cmd_mu` + `cmd_sd`·y, then:
  - EMA 0.25.
  - Fingers: a linear ramp over the step.
  - Arm: two 100 Hz ticks (midpoint, then end), each clamped to the joint limits − 0.1 rad, then rate-limited to 2.5 rad/s.
- **Robot side:** the arm is streamed as (q, qd = the slope of the streamed target) through `set_joint_pos_vel`. The inactive side is held at its start values (`--hold-idle 1`). At the end the bridge holds the last targets.

Where the training code differs from the guide:

- **Clamp before rate limit:** the code clamps first, then rate-limits. The guide states the reverse. The core follows the code.
- **Start pose:** training resets at reference frame 0, then re-anchors the start command by IK toward the *measured* pipette place. The weight is the holder weight at frame 0, which is 1 when the pipette rests at its place. So the trained start equals the checkpoint's `start_cmd` only for the nominal place. On `task_p01_pickup_v21t` it moved up to 0.45 rad for a 6 cm offset. `direct_start.py` computes the start for the measurement and prints the frame-0 weight and the difference.
- **Progress clock:** progress is the reference's `clip_progress` if the task has one, else frame / 1074.

### Run order

1. Head capture and `zed_calib.py analyse`, as in the procedure above.
2. `p01_start.py CAPTURE.npz --task tasks/task_p01L4vtec_left_take4 --config rl/configs/student_p01L4Ad2cDt.json`. Output: `measurement.json` with the pipette's place against nominal and the table height. It warns outside the trained ranges: ±60 mm and ±20° for the pipette, ±4 mm for the table, since the table height was never randomised in training.
3. `direct_start.py --task ... --config ... --ckpt ... --meas CAPTURE_p01/measurement.json`. Output: `CAPTURE_p01/direct_start.json`.
4. Bridge and D405 stream, as before.
5. `run_student.py --ckpt results/student_p01L4Ad2cDt_it240/student_p01L4Ad2cDt_it240_deploy.pt --config rl/configs/student_p01L4Ad2cDt.json --task tasks/task_p01L4vtec_left_take4 --meas CAPTURE_p01/measurement.json --start CAPTURE_p01/direct_start.json --wristcam jetson --d405 335122270560 335122271104`. Use `--goto-only` first. `--steps N` stops early (guide stages: 150 steps = 3.0 s, 175 = 3.5 s).

### Verified (12-01)

- **Parity, real task and checkpoint:** `test_direct_parity.py --task tasks/task_p01L4vtec_left_take4 --config rl/configs/student_p01L4Ad2cDt.json --ckpt results/student_p01L4Ad2cDt_it240/student_p01L4Ad2cDt_it240_deploy.pt --worlds 8`. It ran all 537 steps × 8 worlds with random pipette placements (offsets up to 71 mm and 11°).
  - Checkpoint `cmd_mu`, `cmd_sd` and nominal pipette = the env built from the task, exactly.
  - Observation: max diff 9.5e-7.
  - Arm targets and ticks: 2.4e-7. Finger targets: exact.
  - Images and episode clock: identical.
  - Network CPU vs GPU: 6.8e-4.
  - `direct_start.py`'s start command = the env's reset command, exactly.
  - This test steps the env with its rewards, and the goal reward needs real hand–pipette contacts. So it needs `assets/` next to `tasks/`; the `assets/` folder of `p01_c7rref25s_it275_bundle.tar.gz` covers all 152 mesh files of this scene. With the 1 mm sphere stand-ins it stops in `goal_graph_init`.
- **The start depends on the placement:** the holder weight at frame 0 is 1.0 for this task. In the parity worlds the trained start command was 0.16–0.23 rad from the checkpoint's frame-0 command. `direct_start.py`: the nominal place gives exactly frame 0; 2 cm and 5° move the arm start up to 0.08 rad (`R_arm_j4`). So use `--start` from `direct_start.py` for every measurement.
- **Parity on the local p01 task:** a derived direct config with a random network, 919 steps × 4 worlds. Same agreement as above.
- **Fake-bridge rehearsals** with the real checkpoint, two runs:
  - Nominal place, no task: 537 steps, compute 1.1 ms mean / 1.6 ms max, no late steps. Left-arm targets up to 2.19 rad/s; right side held exactly; the sent qd = the target slope.
  - Task, an example measurement and its start file: the measurement's task checked, the clearance check ran (lowest point 13.8 cm), 537 steps at 1.1 ms mean.

### Open before the first robot run

- **Wrist camera:** compare the physical left camera against a render of scene camera 0 at the same pose: orientation, and which row is up.
- **Joint check:** a static-pose test of joint order and signs on the physical left arm and hand.
- **Table height:** the student only saw the scene's table height (2 mm measurement noise). On 11-20 the real table measured about 2 cm below the old p01 scene's.
- **Finger speed cap:** finger targets in the rehearsal peaked at 6.7 rad/s, against the bridge's `--run-hand-speed` of 6. Consider 8 for direct runs.
