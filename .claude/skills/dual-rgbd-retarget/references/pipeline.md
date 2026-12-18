# The dual RGB-D retarget pipeline: how each stage works, repairs, history

Contents: 1 Frames and conventions · 2 Stages · 3 Repairs · 4 What broke while this was built · 5 Known limits · 6 Files · 7 Speed · 8 Other objects (the 50 mL tube) and left-hand takes · 9 Physically feasible references by MPPI · 10 The fast path (grid distance, retarget2.py, palm contact, settle fade)

Code: `skills/dual_rgbd/`. Every script takes its data from the work folder (`DUAL_WORK`, default = current directory) and the recording
from `DUAL_REC` (default = `WORK/rec.txt`, written by `prep.py`). Run them with `<repo>/.venv-rl-head/bin/python` from inside the work
folder. `old/` holds superseded scripts of the first run (kept for reference only).

## 1 Frames and conventions

- **World** = the ChArUco board, z up out of the table, metres. `extr.npz`: `T_rs_w`, `T_zed_w` (camera <- world), `Krs`, `Kz`,
  `depth_fix_{rs,zed}` (true = s*obs + b).
- **Frame index** = RealSense frame. The ZED is matched by capture time (`dual.zed_for_rs`, `zed_interp`); the cameras are not
  hardware-synchronised, offsets are up to half a frame.
- **Pipette pose** `x` = rotvec + t (6,), pipette (the task's `right_object` frame: z along the body toward the plunger, +x = the hook
  side) -> world. Files carry `x` (smoothed, sigma 1 frame) and `x_raw`.
- **Retarget** `touch` / `press` (n, 26) = Wuji wrist rotvec + position **in the pipette frame** + 20 finger joints (actuator order).
  `touch` = fingers on the surface (the posture reference), `press` = 2.5 mm inside (the position command with grip force).
- **Mirror**: the human hand is right, the scene's `right_*` hand is physically a left hand. The retarget mirrors y -> -y in the pipette
  frame (the pipette is symmetric in y). Everything downstream is the robot's left-hand frame, so turning directions are opposite to
  the video.

## 2 Stages

**prep** (`prep.py`) - Board pose by PnP in every 5th frame of both videos, mean rotation / median translation, z flipped so both cameras
are above the plane. Prints the board spread (should be ~0.05 deg / 0.2 mm: the cameras did not move) and the difference to the
calibration stored at record time (12-11: 0.3 deg / 0.4 mm). Depth correction: the true depth of every board pixel from the plane vs the
depth map, a line through per-depth-bin medians. The ZED neural depth read 6 mm short at 0.34 m to 13 mm short at 0.48 m
(true = 1.045*obs - 9 mm); the RealSense was within 1-3 mm and is left alone (applied only above 4 mm median error).

**wilor** (`run_wilor.py`, conda env `wilor`, checkout in `~/Projects/WiLoR`) - Per frame the right-hand detection that continues the
previous box; MANO joints / vertices, WiLoR's camera translation and 2D keypoints. One hand per frame; a second right hand in view will
confuse the box continuation.

**fuse** (`fuse_hand.py` chunks + `merge_hand.py`) - Per RealSense frame one hand in the world. Shape = the two WiLoR hands
(world-oriented, Procrustes-averaged); unknowns = a rotation correction, a translation and zero-mean per-joint offsets (prior 6 mm);
residuals = 2D reprojection in both views (soft-L1 5 px) + visible mesh vertices against each depth map (soft-L1 6 mm, gated; depth more
than 1 cm in front of the mesh is an occluder - the pipette - and carries no information). `info` columns: 2D error per view, depth
residual per view, visible vertices, WiLoR RS-vs-ZED rotation disagreement, ZED time offset.

**track** (`track_pip2.py` chunks + `merge_pip2.py`) - Pipette 6D pose from both RGB-D views. Observed points = depth pixels near the
palm that are not the fused hand; model = convex collision pieces (signed distance) + surface samples + blue samples (hook top,
ejector). Terms: observed points on the surface; a projective depth term (two-sided outside the hand mask, free-space only inside it;
model points outside an image get no residual); blue pixels to the model's blue samples; hinge priors (above the table, axis near the
palm, body centre within `--palm-max` 20 cm of the palm, axis within 60 deg of vertical); temporal prior. Each chunk is tracked forward
from a RANSAC-line + roll-grid init and backward from its end; hypotheses are compared with a gate-free truncated score; every 10 frames
a +90 / 180 / 270 deg roll check. The merge is a Viterbi over all candidates per frame (unary = score, transition = rotation / 3 deg and
position / 4 mm). ~9-18 s per frame per process for both directions - the slowest stage.

**flip** (`flipfix.py`) - The hook top and the ejector are both blue, so the tracker cannot always tell a pose from its 180 deg roll.
A per-model-point median Lab colour over all frames (per camera) is the texture; per frame the colour score of the pose and of its 180
deg roll; a Viterbi picks, changed frames are refit; repeated until nothing changes. 12-11: 25 frames (664-688) flipped.

**roll** (`roll_hmm.py` evidence + `roll_vit.py`) - The tracker's roll lags through fast ~90 deg finger flicks and is biased 15-30 deg by
the blue terms. For every 6 deg roll offset of the tracked pose, the top region (hook arm, ejector block, button - above the hand) is
scored against both depth maps (model -> image and image -> model). That evidence is ~180 deg periodic, so an unrestricted Viterbi flips;
`roll_vit.py` restricts it to +-60 deg around the flip-free `pip_flip` track (`--win 60 --w 5 --sigma 2.5 --huber 6`). Output keys
`roll_offset`, `world_roll`.

**roll with colour bands** (`roll_bands.sh` = `roll_colour.py` + `roll_vit.py`, `DUAL_BANDS=1`) - For takes with the printed bands on the
body. The depth evidence above is ~180 deg ambiguous on its own (12-11 evening take: the per-frame depth optimum was more than 90 deg from
the final roll on 26 % of the frames) and the +-60 deg window only helps where `pip_flip` is right. `roll_colour.py` learns a colour per
model point (median Lab over the frames where the point is visible and not covered by the hand, per camera) from the current poses, then
scores every 6 deg offset per frame by the truncated colour distance of the visible points; that is added to the depth evidence and the
Viterbi runs with an open window (`--win 180`); the texture is relearned from the result, 3 rounds (round 3 changed 1 frame by more than
15 deg). Result on that take: 111 frames (6.2 %) differ from the standard roll by more than 30 deg, in two stretches (198-220, 569-639)
where the standard roll put the hook on the wrong side and counted a full turn that did not happen (net roll 561 vs 197 deg); colour alone
(no depth) was wrong on 1215-1261, so keep the merge. The RealSense carries it (per-frame colour optimum within 15 deg of the final roll on
95 % of frames; ZED 70 %, it mostly sees the back of the hand). Tools: `tex_view.py` (texture painted at given poses next to the raw
crop), `tex_unwrap.py` (the learned texture unrolled), `roll_bands_report.py`. Not done: a colour term inside the tracker itself.

**ret1 / ret2 / ret3** (`retarget.py` chunks + `merge_ret.py`, priors from `make_wrist_prior.py`, `make_finger_prior.py`) - Per frame a
least-squares solve of the Wuji wrist pose in the pipette frame + 20 joints: bone directions vs the human's; contact fingers (human tip
within 10 mm of the surface, with hysteresis) touch with the distal link near the human contact point; free fingers follow the human
tip; no penetration (convex-piece SDF); palm centre; WiLoR 2D keypoints in both views; joint limits; smoothness. A per-frame hand shift
removes MANO-mesh penetration first (cheap along the camera-camera line, the least certain direction).
Pass 1 alone lets the wrist hop between local minima (10-30 mm in one frame) and the fingers jitter between equivalent configurations:
pass 2 holds the wrist to the human palm with a slowly varying offset (rolling median 41 frames + Gaussian 8 of the pass-1 relation);
pass 3 adds the smoothed pass-2 fingers as a prior and ties the press pass to the touch solution. `diag` columns: 0 deepest penetration
(mm, negative = inside), 1-5 distal gap per finger, 6-7 2D joint error RS / ZED, 8-9 tips, 10 Wuji-vs-human tip distance.

**check** (`check.py`, `segment.py`, `ret_stats.py`) - Report + overlays + segment proposal. `segment.py`: twist = the pipette's turn
about its +z relative to the wrist (unwrapped; + = ccw seen from the plunger end, robot frame); slide = human palm centre along the axis.

**references** (`build_refs.sh` -> `skills/build_video_ref.py --wrist video --pip-cam pip_world.npz --pip-world`) - Per window: relation
pipette-in-wrist + fingers smoothed (`smooth_rot()` goes through quaternions when the relation turns through pi - rotation vectors jump
there and a filter makes a false spin), the wrist path in the world from the pipette track (mirrored), start at the recorded tilt with
the heading and place searched for arm reachability, a settled start state. The open-loop physics replay (`REPLAY=1`) is an optional
diagnostic only - the user wants a good kinematic reference, not a physically replayable one. `ref_diag.py PREFIX` prints the wrist path, arm
joints against their limits and the IK error.

## 3 Repairs

Deleting an output makes `run.sh` redo that stage; delete everything after it too (`pip_world.npz` changed -> delete `ret1* ret2* ret3*
ret_dual.npz wrist_prior*.npz finger_prior.npz check/`).

**Pipette pose wrong over a stretch** (overlay off the body, or tilted away):
1. Find a frame in or next to the stretch whose pose is right. Either the existing track at a good frame, or
   `retrack_seg.py init OUT.npz pip_flip.npz:x_raw f1 f2 ...` (independent inits; check each with `bigov.py OUT.npz:x out.jpg INDEX`).
2. `retrack_seg.py track t/rt.npz pip_flip.npz:x_raw START.npz:x:FRAME a b` - tracks from FRAME down to a and up to b, prints the new
   score against the existing one every 5 frames.
3. Splice into a copy of `pip_flip.npz` (`x_raw`) where the re-track is better; where neither is right (a few frames of a re-grip), slerp
   between the good frames on both sides. Save as the new `pip_flip.npz` (keep the old one), delete `roll_ev.npz roll_free.npz
   pip_world.npz` and what follows, `run.sh --from roll`.
4. Say in the report which frames were re-tracked and which interpolated.

**Roll wrong over a stretch** (hook on the wrong side in the overlay; the report's "roll at the window edge" flag is a hint):
- A stretch off by ~180: `flipfix.py` missed it. Roll those frames of `pip_flip` by 180 (`track_pip2.rolled`) and redo `roll`.
- Off by 60-120: rerun `roll_vit.py` with `--shift a:b:deg` (re-centres the window on those frames) or `--win 90`.
- By-eye ground truth helps: on the 12-11 take the hook direction relative to the RealSense was noted by eye for 17 stretches and
  compared with the track (`old/beta.py`).

**Hand wrong** (fused hand 2D error high over a run): look at the WiLoR boxes and keypoints in both views (`wilor_*.npz` `box`, `kp2d`).
- A box that jumps for a frame or two = the detection hopped to another arm in view (12-11 evening take, ZED frame 1154: the true hand
  was missed and the only "right hand" left was the forearm resting on the table; the fused hand went 6 cm off for 5 frames, retarget
  cost 430). `fix_wilor.py WORK` replaces such frames (and frames without a detection) from their neighbours and keeps the original as
  `wilor_*_raw.npz`; `run.sh` now runs it in the wilor stage. For a run made before: `fix_wilor.py .`, re-run the fuse chunk that holds
  the frames (`fuse_hand.py fuse/fuse_S.npz --frames S:E --warm 15`, then `merge_hand.py 'fuse/fuse_*.npz' hand_world.npz`), then
  `reret.sh A:B` around them.
- If one view lost the hand for longer, the fusion follows the other with depth; if both did, those frames cannot be retargeted - leave
  them out of the segments.

**Retarget bad on some frames** (cost > 8, penetration), or the hand / pipette input was repaired on a window: `cd WORK && reret.sh A:B`
(B exclusive; start a few frames before the trouble, end where it is clearly over). It runs `retarget.py` on the window for each pass
with `run.sh`'s options, `splice_ret.py` puts the rows into the chunk files (originals in `retN/bak/`), the priors are rebuilt from the
merged passes, and `check/report.txt` + `segments.json` are rewritten. 12-11 evening take: 1146:1170 after the hand repair (cost max 434
-> 7.4) and 84:100 after a 3-frame tracker glitch (frames 90-92: tilt 27 instead of 14 deg; re-tracked from frame 85, frames 89-93
spliced into `pip_flip` / `pip_world` with the roll offset interpolated - `t/splice_rt85.py` in that work folder is the example). If the
wrist hops remain, check `priors.log` (frames dropped from the wrist prior).

**Arm cannot reach** (IK error in `build_refs.sh` stays > 2 mm after its search): add places / headings to the search list in
`build_refs.sh`, or shorten the segment; `ref_diag.py` shows which arm joints sit at their limits.

## 4 What broke while this was built (12-11 take), and what fixed it

- Fused hand: per-joint offsets absorbed a ~5 cm common shift, so the mesh sat on the pipette and depth never constrained the joints ->
  zero-mean offsets, one-sided depth term.
- Tracker v1 lost the pipette below the table (every gate empty = cost 0) and flipped roll at chunk overlaps -> gate-free score,
  table / palm hinges, two-sided projective term, Viterbi merge.
- Frames ~233-320: the hand slid to the lower end of the body and the top left the RealSense image. Model points outside the image were
  clamped to the border pixel, whose far depth pushed the model back into view; the 10 cm palm hinge dragged it down the axis. Fixed in
  the tracker since (no residual outside the image, hinge 20 cm). In the 12-11 result the stretch was re-tracked from frame 275 and
  frames 287-304 interpolated.
- Roll: an unrestricted HMM on the top-region evidence flipped by 180; a 12-hypothesis colour Viterbi was slow and no better -> the
  windowed Viterbi around the flip-free track. Accuracy against 657 by-eye frames: median 19 deg, none above 60.
- Retarget pass 1: wrist hops and finger jitter -> passes 2 and 3. A finger-prior splice made one bad point (11 mm penetration) ->
  morphological cleaning of the pass-1 / pass-2 switch.
- Reference: rotation-vector smoothing across the pi wrap made false spins in multi-turn segments -> `smooth_rot()`. The slide's default
  start left wrist joints j6 / j7 at their limits (26 mm IK error) -> start place search.
- Depth correction: the first fit (plain least squares) gave a constant +12 mm for the ZED; the per-bin fit shows 6-13 mm growing with
  depth. The 12-11 result was made with the constant.

## 5 Known limits

- Roll about the pipette axis without bands: ~15-20 deg, and whole stretches can be 180 deg off or gain a spurious turn. With the colour
  bands (`DUAL_BANDS=1`) the 180 deg ambiguity goes; the accuracy inside the right branch was not measured (no ground truth), the evidence
  is scored in 6 deg steps. Tilt and position are much better (the overlays agree to a few pixels).
- Printed green reads as teal in the RealSense and sits next to the hook's hue; a future band should use orange instead of green.
- With the old `_rp` model the sim nozzle rod is 15-20 mm longer than the real one (not with the ONiLAB model).
- ZED neural depth has flying pixels at silhouette edges and is poor on the thin hook arm.
- Stretches where the pipette top or bottom leaves an image have less evidence; the report flags them.
- The references are kinematic, and that is what is wanted. (Open-loop position replay does not carry the pipette through finger gaiting:
  on 12-11 the rotations dropped it after ~2 s. Not a defect of the reference.)

## 6 Files in the work folder

`rec.txt extr.npz frames/ prep.log` · `wilor_{rs,zed}.npz` · `fuse/ hand_world.npz` · `track/ pip_track.npz (+ _signals.npz, _motion.png)`
· `pip_flip.npz (+ _colour_itN.npz)` · `roll_ev.npz roll_free.npz pip_world.npz` · `ret1/ ret1.npz wrist_prior.npz ret2/ ret2.npz
finger_prior.npz wrist_prior3.npz ret3/ ret_dual.npz` · `check/report.txt check/*.jpg segments.json` · `run.log timing.txt`.
Band takes add `pip_world_std.npz col_evK.npz ev_mK.npz texK.npz pip_colK.npz tex_final.npz roll_bands.txt check/roll_cmp.jpg`; repairs add
`wilor_*_raw.npz`, `retN/bak/`, `reret/`, `t/` (re-tracks).
Since 12-12 every run also has `take.json` (task, hand, bands) and `bad_frames.json`; a round object with bands has `roll_ring.log` and
`roll_kymo.jpg` instead of the roll files above. The tube take: `runs/dual_rgbd/20261211_231025_dual` -> `skills/data/video_tube3_*`.
The 12-11 evening take with bands: `runs/dual_rgbd/20261211_225742_dual` -> `skills/data/video_dual2_*`.
The 12-11 results: `skills/data/video_dual_*`, sources in `skills/data/video_dual_src/` (made before `run.sh` existed, from a scratch
folder; `ret_dual.npz` and `pip_world.npz` there are the final files).

## 7 Speed: where the time goes, what was changed, what was tried and dropped (12-12)

All numbers from the 12-11 band take (1788 frames), `runs/dual_rgbd/20261211_225742_dual` (old settings) against
`runs/dual_rgbd/20261211_225742_dual_fast` (same inputs, new settings, track to check re-run, no manual repairs).

**What `run.sh` now passes** (`DUAL_TRACK_OPTS`, `DUAL_RET_OPTS` override them):

- `track_pip2.py --tol 1e-4`: ftol = xtol of every `least_squares` fit, scipy's default is 1e-8. On 39 frames spread over the take a fit
  needs 65 residual evaluations instead of 170; the pose moves by p50 0.00 deg / 0.01 mm, at most 1.0 deg / 1.0 mm.
- `track_pip2.py --reinit 2.0`: a degraded frame (score > 1.35 x the recent median) tries a refit and three roll alternatives, and ran
  the full initial pose search (72 short fits, ~80 s of one core) when all of those stayed above 1.35 x. That happened 44 times in the
  take; the search won 23 times, each time by less than 5 % of the score. Now it runs only above 2 x (never, in this take).
- `retarget.py --tol 1e-4`: 7-12 solver iterations per solve instead of 16-22; on 3 x 60 frames the wrist moves by at most 0.09 mm /
  0.12 deg, the largest finger joint difference is 0.075 rad (p90 0.005), penetration / gap / fingertip numbers are unchanged.

**Result**: track 3065 -> 1152 s, ret1 1115 -> 542, ret2 946 -> 516, ret3 586 -> 354; flip, roll, check unchanged. Final pipette track
against the verified one: tilt difference p50 0.28 / p99 2.2 deg, body centre p50 0.57 / p99 4.1 mm, roll p50 0.7 / p99 7 deg, none
above 30. Short glitches (a frame more than 5 deg or 8 mm off its 9-frame median): 7 frames, the old run had 8, both include 90-92
(the glitch that was repaired by hand in the delivered track); the new run is visibly tilted on 617-621, where the old one was right,
and better on 630. Check report: cost p50 2.86 (2.80), contact gap p95 <= 1.2 mm (1.3), penetration worst -2.0 mm (-2.6), fingertips
p50 6.2 mm (6.3), wrist step p50 0.78 / max 11.1 mm (0.77 / 9.9).

**Where the tracker's time went before** (estimate from single-process timings x event counts): ordinary per-frame fits ~49 %, the
roll check every 10 frames ~24 % (three fits from rolled starts, 13-16 s on one core), re-inits ~15 %, the chunks' first pose search
~7 %, degraded-frame candidates ~5 %. A chunk's first pose search takes 25-85 s alone and 1-7 min when all 20 start together, so the
first ~4 min of the stage produce no frames.

**Tried and dropped**

- Colour bands inside the tracker (`--tex`, texture learned from other frames of the same take). Forward pass: roll wrong by > 30 deg
  on 1-3 of 96 frames in the three hardest chunks instead of 29-86. But a colour weight of 1 in the fit pulls tilt and position off
  (tilt p50 2 deg instead of 0.3), and with any weight, even colour in the score only, the pose goes wrong on frames 617-635 (thumb
  over the top; 10 deg, 20 mm) and stays wrong through the backward pass. The same failure also appeared without colour in two runs
  whose roll happened to be right there; in the overlay the model hook sits on the thumb. So the depth fit, not the
  colour, is what needs work there (candidates: drop hook samples near the fused hand, or fit 5 DOF and take the roll from the bands).
- `--flip-every 0` (no roll check while tracking): saves the 24 %, but in one of three test chunks the forward pass then lost the pose
  on 617-630.
- A larger finite-difference step in the tracker (`diff_step=1e-4`): roll moves by p50 6 deg. No.
- `--tol 1e-3` in the retarget: 41 % of the time instead of 57 %, wrist within 0.28 mm / 0.58 deg; not taken, the gain is small.

**Parallelism**: residual evaluations per minute against one process: 8 processes 6.5 x, 12: 8.2 x, 16: 9.0 x, 20: 9.8 x, 28: 9.8 x,
and 20 held 9 x over six minutes. Each process then runs at about half its solo speed (the i9-13900K has 8 fast and 16 slow cores, and
the package is at 95-98 C; it idles near 70 C with the recorder window open). PROCS=20 stays.

## 8 Other objects (the 50 mL tube) and left-hand takes (12-12)

Sections 1-7 describe the pipette and a right hand. Since 12-12 both are parameters; this section is what a run with another object or
the other hand needs, and what went wrong while the tube was added.

### How the object enters

- `WORK/take.json` = `{"task", "hand", "bands"}`, written by `run.sh` on the first run from `DUAL_TASK` / `DUAL_HAND` / `DUAL_BANDS`.
  `pip_model.py` reads the task, `dual.py` the hand; `build_refs.sh` and `viewer/export_view.py` read both.
- `pip_model.py` is the only place that knows the object. It is the body `right_object` of the task's `scene.xml`. Without
  `TASK/object.json` it is the pipette (mesh samples, a distance function from its convex pieces). With it, `kind: revolve` gives a body
  of revolution: `profile` = (z, r) pairs along the axis, origin at the tip, an analytic distance function, `SYM = True` (no roll in the
  shape). The other scripts use `pm.sample`, `pm.make_sdf`, `pm.CTR / TOP / BOT`, `pm.PRI` (tracker priors), `pm.SYM`, `pm.HAS_NOZZLE`,
  `pm.pose_noroll`.
- `object.json` fields besides the profile: `colour` = the one coloured part the tracker may use (`part`, its `z` range and radius,
  `hsv` rule per camera, `drop_static`, `in_hand`), `z_ctr_min` / `up_min` (how low and how tilted the object may be), `blue_zmin`,
  `blue_rad`, `label` (the name used in viewer texts).

### The ONiLAB pipette model (12-14)

`tasks/task_p01L4vtecG_left_take4_onilab` is the default pipette since 12-14 (`skills/make_onilab_task.py SRC_TASK DST_TASK` builds it from
the `_rp` scene and the user's `ONiLAB.xml`: 21 display meshes `onilab_*`, 102 convex collision pieces `right_object_onilab_*`, one body,
no plunger joint, 90 g). It is placed so the `_rp` pipette frame is kept (model moved by (-7.75, 0, -13.7) mm, no rotation; hook toward
+x), so tracks and references of the two models are comparable. Its `object.json` has `kind: mesh` and gives `pip_model.py` what the old
model had hard-coded: `z_nb / z_bt / z_bb / z_end / c_x` and the display parts that count as blue (`blue_parts`) and as nozzle
(`nozzle_parts`). Hook pieces are the collision geoms whose name contains `hook` (not `right_object_26..35`).

Checked on the 12-11 band take against the verified `_rp` run: axis tilt between the two tracks p50 1.1 / max 7.6 deg, roll p50 7.6 /
max 27.6 deg, and a constant ~7 mm shift along the axis (the body sits differently on the two models; the new outline fits the nozzle
tip, the old one overshot it). Cost: the distance function is 2.5x slower (102 pieces), the whole pipeline ~2x (see SKILL.md, "How long
it takes"). Old work folders keep `_rp` through their `take.json`; `render_dual2.py` uses the `_rpv` overlay scene only for `_rp` takes.

Retarget with this model: pass 1 is weaker (309 frames with cost > 8 on the band take, 85 with `_rp`). A pass-2 / pass-3 chunk whose
first frame lies in such a stretch starts from the bad pass-1 fingers (`wrist_prior.npz` `q`) and can stay in a wrong minimum for the
whole chunk (frames 1710-1787: cost ~51, penetration -7 mm, pass 1 and the neighbouring chunk fine). `reret.sh` on the window does not
help (its window starts in the same stretch; it made 1690-1705 worse). What worked: put the chunk files back from `retN/bak/`, rebuild
the priors, and re-run passes 2 and 3 only on the chunk with `--warm 100`, so the solve arrives by continuity from frames where pass 1
was good (`reret/fix_end.sh` in `runs/dual_rgbd/20261211_225742_dual_onilab` is the worked example; ~12 min). After it: cost p99 7.7,
penetration p1 -1.4 mm, 14 flagged frames left in the first 3 s (fast finger motion; frame 90, a chunk's first frame, -9 mm).

The same thing happened at the start of the take and passed every check: from frame 0 to ~95 the index finger sat in a wrong
configuration (MCP flexed 1.3 rad, PIP straight or bent back to its -1.05 limit) at a cost of only 4.4. The user found it in the 3D
viewer. Fix: passes 2 and 3 on 0:110 with the start fingers of a known-good solution (here the `_rp` result of the same take) written
into a copy of the wrist prior's `q` (`reret/fix_idx.sh`). Cost 2.9 afterwards, and the flagged frames 42-90 went away with it. So a
moderate cost does not prove the finger configuration: look at each chunk's first frames in 3D, and scan for a finger whose MCP is
strongly flexed while its PIP is near zero or negative.

### Adding an object

1. A MuJoCo model of it with measured dimensions (`skills/make_tube50.py` -> `assets/tube50` is the example; its report lists every
   dimension and what was assumed).
2. A task folder: `skills/make_tube_task.py SRC NEW` is written for the tube - copy and adapt it. It must give `scene.xml` (object body
   `right_object` with a free joint, visual geoms in group 1, collision geoms with explicit pairs against the hand's collision geoms),
   `home_grip.npz` (`qpos` of this scene, `O` = object pose at the hold place), `reference.npz` (`ctrl_sim`, `pipette_rest`),
   `object.json`. A scene without the plunger chain is fine: `make_skill_starts._init`, `build_video_ref.py` and `render_video_ref.py`
   skip it when the joint `pc_x` does not exist.
3. If the object is not a body of revolution, `pip_model.py` needs a new `kind` (samples + distance function); the pipette branch shows
   what a mesh object takes.
4. Tune the colour rule on real frames first (a mask picture per camera), then run four 40-frame stretches of the tracker forward and
   backward and compare the two: frames where they differ by more than 8 deg / 8 mm are where the evidence is too weak.

### The hand side

The scene's `right_*` hand is a physical LEFT Wuji glove hand. A right-hand take is mirrored onto it (`dual.M3 = diag(1, -1, 1)` in the
object frame; `build_video_ref.py` mirrors the world x -> -x); a left-hand take is used as recorded (`M3 = I`). `build_refs.sh` therefore
hands `build_video_ref.py` the object poses mirrored once more (`pip_world_premirror.npz`), so that its built-in mirror restores them -
the builder itself is not changed. `run_wilor.py --hand` picks the detector class and un-flips the crop; when no box of the wanted class
continues the track but one of the other class does, it takes that one (the detector's left / right label is unreliable on a hand that
holds something).

### The tube tracker: what broke

- A blue tube rack of the cap's colour stood 10 cm behind the hand in the RealSense view and pulled the cap toward it (25 deg in six
  frames). Fixed by a tighter hue rule for that camera, a smaller radius for accepting blue (`blue_rad`), and `drop_static`: blue that
  is there in more than half of 40 sampled frames at the same depth is background, unless something is 3 cm in front of it.
- Fingers on the cap: blue pixels inside the hand silhouette were thrown away with the hand, the cap lost its evidence and the model
  slid 15-20 mm along its axis. `in_hand` keeps them (skin is never blue).
- Corrupted ZED frames (below) pulled the pose off for three frames each.
- Round object: the fit returns `pose_noroll(x)`; the first pose search tries 10 placements along the axis instead of 24 rolls; the roll
  checks are skipped; a point counts as visible from a lower depth-agreement share (0.3 instead of 0.7 - the clear wall).
- Still true: about a fifth of the visible model points have the ZED seeing more than 20 mm past them. That is the limb of a cylinder
  22 px in radius, not a pose error.

### Roll of a round object (`roll_ring.py`)

Method: (1) per frame and camera, sample the image on rings every 2 mm along the axis and every 2 deg around it, with the roll-free
pose; drop samples that face away, that have depth more than 8 mm in front, or that lie inside the dilated hand silhouette. A roll by o
degrees is then a shift of this unrolled picture by o - no re-projection per hypothesis, so everything after the 7 s of sampling is fast.
(2) Use only rings whose colour changes around the axis within single frames (the two bands; not the cap, not the clear wall).
(3) Sequential pass: a template (colour per ring, object angle and camera) grows frame by frame; each frame is shifted within +-16 deg
of the frame before to match it, then added. (4) Three global rounds: median template, evidence for all 180 rolls, Viterbi.

What failed before it:

- The pipette's per-point texture method (`roll_colour.py` + `roll_vit.py`, texture from the first 40 frames, then all frames): it
  turned the tube by 85 deg every time the fist closed. Its depth test lets fingers lying on the surface through, the texture learned
  skin at some angles, and in the fist the skin decided the roll. The result converged and had a clean periodic shape - only reading
  the stripes in an unrolled picture showed it was wrong.
- The same with the hand masked out and a 60 deg window around the roll-free pose: the roll sat on the window edge for 150 frames.
  The real roll leaves the window (the tube is turned by about half a turn over the take), so no window around roll-free is right.
- In the sequential pass, scoring only the overlap with the template lets a frame drift to where the overlap is small; samples that
  fall on a template part not seen yet now cost a fixed 12 Lab units each.

How it was checked: the kymograph (`roll_kymo.jpg`); nine frames unrolled with the final roll, where the stripe edges of the lower band
agree within 10 deg on eight and 20 deg on one (frame 1020); the stripe order read off raw frames. A direct match of random distant
frame pairs was tried as an automatic check and is not usable: the band sheet's stripes repeat colours, and a fifth of the "clear"
matches locked onto the wrong stripe.

Limits: no depth evidence backs the colour up. Frames with no band in either view carry the roll over (94 of 1477 in the first take),
and in the fist only a strip of the upper band is seen by one camera. A lateral error of the tracked axis shows as an apparent roll of
opposite sign in the two cameras (3 mm ~ 12 deg), which is part of the 10-20 deg scatter.

### Corrupted ZED frames (`bad_frames.py`)

Now and then a ZED frame arrives shifted sideways with a seam and almost no depth (the tube take: frames 410, 470, 748; the band pipette
take: 1154 - the frame first explained as "the detection hopped to the other arm"). `bad_frames.py REC WORK` (part of prep) lists
frames whose valid-depth share is under 0.6 of the take's median; `dual.zed_for_rs` / `zed_interp` then use the neighbouring frames.
RealSense frames have not shown this; they are only reported.

### After changing shared code: the regression checks

The pipette path must give the same numbers. These took minutes and all passed on 12-12:

- tracker: `track_pip2.py` on 12 frames of the band take against the copy from before the change - `x_fwd`, `x_bwd`, scores identical;
- retarget: `retarget.py` on 6 frames - `touch`, `press`, costs identical;
- `run.sh --from check --to check` on a folder of links to a finished pipette work folder - report identical apart from the new lines;
- `build_refs.sh` for one stored segment under a scratch name - every array of `_ref`, `_start`, `_goal` identical;
- `render_video_ref.py` - first frame pixel-identical to the stored one.

Files outside `skills/dual_rgbd/` that the tube needed: `skills/make_skill_starts.py` (`_init`: seed state from the task's
`home_grip.npz` when it exists, plunger optional), `skills/build_video_ref.py` (one guard for the missing plunger carrier),
`skills/render_video_ref.py` (plunger / hook optional, the tube's cap as accent colour), `skills/make_tube50.py` (inertia fix: the
shell's centre of mass was not divided by the mass).

## 9 Physically feasible references by MPPI (12-12)

The references of Step 4 are kinematic. Their commands played open loop in MuJoCo do not carry the object (tube, cap pinch -> fist 1:
the tube leaves the hand at 2.2 s; fist -> cap pinch 1: it stays in the hand and ends 94 mm / 84 deg off). On 12-12 the user asked for
physically feasible motions of the tube take from a sampling MPC. This section is how that is set up, what it gives, and what failed
on the way. Only run it when asked (SKILL.md Step 8): the kinematic reference stays the deliverable of the retarget.

### Files

- `mppi_ref.py TASK PREFIX OUT` - one MPPI pass over one reference; `--open-loop` = the baseline, `--verify` = replay check.
- `mppi_chain.sh TASK PREFIX OUT` - the assist curriculum: passes with `--assist 100, 20, 4, 0` N/m, each `--init` from the one before.
- `mppi_refs.sh WORK NAME label[:order] ...` - a take: per label the open-loop baseline, the chain in one or two variants, the choice,
  the perturbed replays; results in `WORK/mppi/` and `skills/data/video_<NAME>_<label>_mppi_{ref,start,goal}.npz`.
- `mppi_robust.py`, `mppi_table.py WORK` - perturbed open-loop replays of a result; one line per segment.

### The setup

- **Scene**: the take's task scene as it is, CPU MuJoCo, 2.5 ms steps, started from the reference's settled `_start.npz`. Everything is
  deterministic: the same seed gives the same result, and the stored commands replayed from the start reproduce the stored motion
  (`--verify`, max |dqpos| 1e-7 = float32 storage).
- **Control**: 50 Hz (8 sim steps). Command = the reference's command (7 arm + 20 finger position targets) + a residual on the 20
  finger targets. The arm plays the reference (`--sig-a 0`); the object's pose is judged in the wrist frame, so the arm has nothing to fix.
- **Plan**: the residual over a horizon of 0.4 s (20 steps), noise at 4 knots, linear in between. Noise 0.06 rad per joint plus one
  "curl" component per finger (same sign on its three flexion joints); every sample's noise is scaled by 2^U(-1.5, 1). Sample 0 is the
  current plan. 256 samples per update, one update per control step, rollouts by `mujoco.rollout` on 32 threads: 0.45 s per control step.
- **Weights**: exp(-(J - Jmin) / lam) with lam found by bisection so that the effective sample size is 5 % of the samples.
- **Cost** per horizon step (last step x 3), sensors read at the end of each control step:
  object centre in the wrist frame against the reference (per (5 mm)^2), axis direction (per (5 deg)^2), roll about the axis (weight
  0.3, scale 30 deg: the tube is round), 1000 when the centre is more than 60 mm off ("lost"); the hold cost (below); residual size 0.1
  per (0.1 rad)^2 mean, 0.5 per (0.1 rad)^2 beyond 0.35 rad on any joint, rate 0.1 per (0.05 rad per step)^2 including the step from
  the residual just executed; residual clipped at 0.6 rad.
- **Hold cost**: a MuJoCo contact sensor counts the contacts between the hand subtree and the object; fewer than two costs 5 per
  missing contact squared.
- **Assist curriculum**: two zero-length spring tendons pull two points of the object axis (15 and 100 mm from the tip) to a mocap body
  that is moved along the reference (the wrist path of the previous pass x the reference relation; the mocap pose goes through the
  rollout's control vector). Stiffness per pass 100, 20, 4, 0 N/m each (the tube weighs 0.13 N); a pass starts from the residual of the
  one before. The 0 pass runs in the plain scene: real physics, nothing helping.
- **Two variants, `late` and `early`** (`mppi_refs.sh`): whether the hold cost counts only in the passes with assist <= 5 N/m (`late`,
  `--hold-below 5`, the default) or in every pass (`early`, `--hold-below 1000`). Neither is right for every motion, see below; the
  driver tries them in the order given per label and keeps the first that is accepted (never lost, end <= 8 mm and <= 8 deg, fewer
  than two links on <= 3 % of the steps), else the one with the better score.

### What failed, in the order it was found (all on cap pinch -> fist 1 unless said)

| step | result |
|---|---|
| open loop | tube lost at 2.2 s |
| MPPI, temperature = 0.3 x std(J) | effective sample size ~ all samples: the few plans that drop the tube (cost +1000 per step) blow up the std and everything else gets equal weight. No optimisation. Fixed by the effective-sample-size target. |
| MPPI alone, 512 samples x 0.6 s | held, but centre 9.7 mm median and 9.6 mm at the end, axis 7.5 deg. The regrasp is one fast move (the hand travels 120 mm along the tube in 1 s, up to 240 mm/s, pivoting in a thumb-index pinch); the tube ends 10 mm off and a fist cannot put it back. More samples or a longer horizon did not change this. |
| + assist curriculum 100, 20, 4, 0 | end 0.6 mm / 0.2 deg, median 1.8 mm. This is the step that matters. |
| + tight residual limits (size weight 0.3, soft limit 0.25 rad, clip 0.5) | end 15 mm. Without limits single fingers were parked 0.6 rad from the reference; the present middle setting keeps the hand shape and the tracking. |
| + cost on the assist force | wrong sign at stiff springs: an imperfect hold stretches them and costs more than letting go. Off. |
| + fingertip contact cost (tips that touch in the reference must touch, or stay within 3 mm) | contacts look like the reference, end 6 to 14 mm off. The pivots and slides need a loose grip, and the contact flags of a kinematic retarget are not a feasible gait. Off (`--w-con`). |
| a 1 N/m pass before 0, or a second 0 pass | no gain |
| fist -> cap pinch 1 without a hold cost | good numbers (end 3.9 mm) but the tube is juggled: fewer than two links on 47 steps, none on 15, accelerations above g. Hence the hold cost. |
| hold cost in every pass (`early`) | fist -> cap 1: end 3.2 mm / 2.2 deg, fewer than two links on 3 steps. Cap -> fist 1: end 13.6 mm - with stiff springs the firm hold fights them (19 tube weights of spring force) and the later passes inherit that grip. |
| hold cost only at assist <= 5 N/m (`late`) | cap -> fist 1: end 0.5 mm / 0.6 deg. Fist -> cap 1: end 34 mm - the final pinch that carries the hanging tube is found too late. |

So the order per label is by what the motion needs: a loose grip early (`late` first) or a grip that carries the object (`early` first).

### Result on the tube take (12-13)

`runs/dual_rgbd/20261211_231025_dual/mppi/` (`production.log`, `table.json`), kept results in `skills/data/video_tube3_<label>_mppi_*`.
All eight segments hold the tube with at least one hand link on it at every step; every result passes `--verify`.
In the table "lost" = the tube's centre more than 60 mm from its place in the hand: open loop it falls out in the cap pinch -> fist
clips and stays lying in the hand, far off, in the fist -> cap pinch clips.

| segment | open loop | kept variant | centre mm p50 / p95 / end | axis deg p50 / p95 / end | roll end deg | steps with < 2 links | perturbed replays held | the other variant |
|---|---|---|---|---|---|---|---|---|
| to_fist1 | lost at 2.1 s | late | 2.1 / 11.5 / 0.5 | 1.9 / 13.9 / 0.6 | 14 | 2 of 374 | 3 of 9 | `early`: end 13.6 mm |
| to_cap1 | lost at 3.6 s | early | 1.9 / 5.0 / 3.2 | 1.4 / 4.3 / 2.2 | 30 | 3 of 366 | 0 of 9 | `late`: end 33.7 mm |
| to_fist2 | lost at 1.6 s | early | 2.5 / 7.3 / 7.2 | 2.0 / 6.5 / 6.5 | -13 | 0 of 416 | 1 of 9 | `late`: end 8.9 mm |
| to_cap2 | lost at 3.3 s | early | 1.6 / 3.4 / 0.9 | 1.4 / 3.2 / 1.7 | -39 | 2 of 341 | 0 of 9 | not run |
| to_fist3 | lost at 1.8 s | early | 2.7 / 8.0 / 5.9 | 2.3 / 5.4 / 3.0 | -72 | 6 of 424 | 0 of 9 | `late`: tube lost at 4.6 s in the last pass |
| to_cap3 | lost at 3.2 s | early | 2.0 / 4.8 / 2.8 | 2.3 / 6.0 / 3.0 | -35 | 4 of 399 | 2 of 9 | not run |
| to_fist4 | lost at 1.5 s | late | 1.9 / 7.8 / 0.7 | 1.5 / 6.0 / 0.2 | 14 | 2 of 341 | 4 of 9 | not run |
| to_cap4 | lost at 4.2 s | early | 1.9 / 4.8 / 1.0 | 1.5 / 5.1 / 1.2 | 4 | 4 of 383 | 0 of 9 | not run |

- `early` was kept on six of the eight segments, `late` on two. For fist -> cap pinch `early` passed first time on all four. For
  cap pinch -> fist neither is safe: `late` gives the best ends (0.5 and 0.7 mm) on cycles 1 and 4, ends 8.9 mm off on cycle 2 and
  drops the tube in the last pass on cycle 3 (the settled start there has four fingertips on the cap); `early` then gives 7.2 and 5.9 mm.
- The quality is lost between the 20 and the 4 N/m pass in the cases that end badly (centre p50 1.9 -> 6.1 mm on cycle 2 `late`). A
  finer schedule there (`MPPI_ASSIST="100 20 10 4 2 0"`) is the first thing to try; not tested.
- The tube's acceleration exceeds g on 1 to 6 steps per segment (peaks 11 to 20 m/s2): short slips or pushes, not free flight.
- Wall time: ten chains, 7633 s summed (2 h 7 min; the first chain shared the CPU with a test and took twice its time, so about 1 h 55 min
  alone), plus about 1 min per segment for the open-loop baseline and the perturbed replays.

### How to read a result

- The chain prints one line per pass. In the assisted passes "links < 2 on N steps" is large with `late` (the springs carry the tube);
  what counts is the last line: `held`, centre / axis p50, p95 and end, the steps with fewer than two links, then the `verify` line.
- Look at the three-column video (reference | open loop | MPPI): numbers do not show juggling or a finger parked in the air.
- The roll about the axis is only weakly held and ends tens of degrees from the reference; for a round object that changes nothing
  in the grasp, but say it.
- **It is a nominal result.** `mppi_robust.py` replays the stored commands open loop with friction x 0.8 / 1.2, object mass x 0.7 / 1.5,
  finger gain x 0.9 / 1.1 and 0.01 rad command noise: the tube is kept in 0 to 4 of the 9 runs per segment (10 of 72 over the tube take). A light object held loosely through
  pivots and slides is sensitive; a policy that tracks the reference has to supply the feedback. Do not present it as robust.

### Time

0.45 s per control step, so about 2.7 min per pass and 11 min per variant for a 7.5 s segment (4 passes); a 1 min take as one clip
would be about 90 min per variant. Rendering one three-column video: about 1 min.

### Limits and next steps

- Written and tested on the tube only. For the pipette the centre point defaults to 60 mm up the object z axis and the roll weight
  should go up (the hook makes the roll matter); its scene steps at about the same speed (5.0k steps/s single thread, 73k on 32).
- Robustness would need each sampled plan rolled out under several physics variants (rollout takes a list of models) and the costs
  averaged: about 3 x the time. Not done.
- The contact pattern is what MPPI found, not the human's: typically 2 to 4 links on the tube where the reference has five fingertips.
- The whole take as one clip (`full`) was not run.

## 10 The fast path: grid distance, retarget2.py, palm contact, settle fade (12-15)

Asked for on 12-15: the palm in touch with the pipette all the time, and a reference from a recording in 20 minutes instead of 2 hours.
Both came from the same change - how the distance to the object is computed - so they are one section.

### What changed

- **Distance from a grid** (`pip_model.make_sdf_grid`). The old distance is the minimum over the object's convex pieces (102 for the
  ONiLAB model). It was 87 % of the tracker's time (cProfile, 30 frames: 157 s) and ~80 % of the retarget's. The grid stores the signed
  distance of the object as ONE solid every 0.5 mm, computed once (~1.5 min, 38.5 MB, `runs/dual_rgbd/_cache/`, key = a hash of the
  model); a query is a trilinear lookup and its gradient comes with it. Two grids: the whole object (retarget) and `skip_nozzle=True`
  (tracker, flip, roll - they ignore the nozzle rod). `DUAL_SDF_GRID=1` selects it in `track_pip2.py` and the scripts that reuse its
  first part (`flipfix.py`, `roll_hmm.py`, `retrack_seg.py`).
- The grid is also **more correct** than the piece distance: where two pieces meet inside the body the piece distance has a false zero
  surface. With the palm term pulling the hand ~10 mm closer, fingers went through the real surface and rested on the false one
  (band take, old path + palm term: cost > 8 on 35-53 % of the rotation frames). This is why the palm term only works on the fast path.
- **`retarget2.py`**: same unknowns (wrist rotvec + position in the object frame, 20 finger joints), same terms and files as
  `retarget.py`, with an analytic Jacobian (MuJoCo body Jacobians, SO(3) right Jacobian, grid gradient, camera projection) instead of
  26 finite-difference evaluations per iteration. `--check-jac` compares it with finite differences - run it after changing a term.
- **Palm plate on the surface in every frame**: `--w-ptouch 600 --palm-part plate --palm-always`, in all three passes (`RET_PALM` in
  `run.sh` / `retarget_fast.sh`). Switching the term by the human palm's distance was tried first and flickered (34 switches in 26 s of
  rotation, a 7 mm wrist jump at each). Only in pass 3 it made the wrist jitter; it has to be in from pass 1.
- **Penetration piece against piece** (`--w-mpen`, default 400 per m beyond 0.5 mm): the object is placed in the MuJoCo scene from the
  wrist pose, `mj_kinematics` + `mj_collision` (0.2 ms), and every hand-object contact adds a residual with its Jacobian. The point
  term samples the links every ~3 mm and cannot see a thin object part between two samples: the thumb's middle link sat 4-6 mm through
  the ejector pad at a segment start, and the start settle of the reference build threw the pipette 11 mm. Costs +3 s per 150 frames.
  Off when the scene has `pc_x` (the tube) or the object joint is not free.
- **Settle fade** in `skills/build_video_ref.py` (`--settle-fade S`, default 0 = old behaviour; `build_refs.sh` passes 0.5). The 0.7 s
  free settle at step 0 shifts the pipette in the hand; that shift used to stay in every step, which took the palm off the surface for
  the whole clip. Now `Lk[j] = Ls @ T(a_j * d) @ inv(Ls) @ Lk[j]` with `d` the log of `inv(Ls) @ inv(W0p)` (the retargeted start
  relation) and a smoothstep `a` over S seconds. The target must be the retargeted relation, not the pinned pipette pose: closing the
  hand on a pinned pipette pushes the wrist, and that version stayed ~1 mm (once 7.6 mm) off the retarget. After it: reference vs
  retarget wrist p50 0.3-0.5 mm. It is not written to the reference's meta.

- **`ref_check.py`** (`cd WORK && python -I ref_check.py skills/data/video_<NAME>_<label> ...`): the built reference against the
  retarget at the same time (relation, fingers) and the palm plate's gap for both - the check that found the carried settle shift.
- **Not moved to the fast path:** `reret.sh` (window re-run + splice) still calls `retarget.py` with the old options. On a fast-path
  run redo the whole take instead (~80 s: `retarget_fast.sh` in a second folder, or `run.sh --from ret1` after moving the old outputs
  away). `palm_rerun.sh` was the first palm experiment on the old solver and is superseded.

### What it gives (ONiLAB model, 12-15)

Retarget, frames 60..n-20: band take cost > 8 on 0.3 % (1.2 % before the MuJoCo term), palm plate < 1 mm on 97 %, < 2 mm on 100 %,
flagged fingertips < 1 mm on 96-100 %, MuJoCo penetration deeper than 2 mm on 0.3 % (5 % before); take 1: 0.1 % / 94 % / 92-100 % /
0.1 %. References: palm plate < 2 mm on 96-100 % of the steps of all 11 clips. Tracker: the grid track equals the piece track to axis
p50 0.2 deg, centre 0.4 mm over take 1 (20 chunks: 25 min 27 s -> 1 min 35 s); where the piece tracker fails (take 1, frames ~238-380)
the grid tracker fails the same way - the repair there is still needed.

A run from the recording with nothing done by hand (band take, `DUAL_BANDS=1 DUAL_BLUE_RS=96,104,100,95 PROCS=24`): 9 min 33 s to
`ret_dual.npz`; against the hand-checked track axis p50 0.40 / p95 2.4 deg, roll p50 1.0 / p95 7.9 deg (none above 20), origin p50
0.5 / p95 3.9 mm; retarget cost > 8 only on frames 0-33, no finger step above 25 deg, MuJoCo penetration never deeper than 1.2 mm.
Without the band settings the same run has the roll wrong by > 90 deg on 34 % of the frames - the settings are not optional for a
band take.

### Still open

- **Finger-branch hops at chunk boundaries.** Each pass runs in parallel chunks with a warm-up; a chunk can settle in another finger
  pose than its neighbour and keep it (band take, pass 2, chunk 0: thumb base 37 -> 3 deg at frame 75). Starting every frame of pass 2
  from the pass-1 fingers (`--q0-prior`, scratch only) removed that seam and made the rest worse (cost > 8 1.4 % vs 0.3 %, index
  fingertip contact 90 % vs 98 %, more jumps) - rejected. The seam was patched by splicing frames 0-99 from that variant (the two agree
  from frame 80 on: <= 1.7 deg, 0.14 mm). The proper fix is the tracker's scheme - forward and backward sweeps per chunk and a Viterbi
  merge - not built. A later run of the same take had no hop: it is a matter of which branch a chunk start lands in.
- ~0.3 s near the end of each clockwise rotation where a fingertip goes 5-7 mm into the pipette (take 1 frame ~1588, band take
  1585-1589): the solver does not find a solution there (cost > 8). The fully automatic run did not have it on the band take.
- `retarget2.py` and the MuJoCo penetration term were not run on the tube or on a left-hand take; `run.sh` keeps the old path there.
- The references stay kinematic: MuJoCo is used for collision detection and the 0.7 s start settle, nothing is simulated in between.


## 11 A batch of banded takes with the cameras close together (12-17)

18 takes recorded in one sitting (`perception/recordings/20261217_*_dual`, right hand, banded pipette, ONiLAB model): long in-hand
rotations, six short pinch <-> fist regrasps, one small fist twist, two takes where the pipette is turned end over end. The cameras stood
only ~49 deg apart (not facing each other), the RealSense was mounted upside down, and on most takes the RealSense image cut off the
pipette's top. What had to change, in the order it was found:

**Upside-down camera.** `upright_rec.py REC OUT` makes an upright copy (turns colour, depth and intrinsics of the cameras whose image
"down" points up in the world, links the rest); `WORK/rec.txt` points at the copy (`runs/dual_rgbd/_upright/<take>`). WiLoR and the
colour rules expect upright images.

**One band texture for the batch (`band_texture.py`, `track_tex.sh`).** With the cameras 49 deg apart both see the same side of the
body, so depth cannot tell two rolls 180 deg apart; the texture learned from a take's own poses then confirms whatever roll the
tracker chose (two of seven short takes had the pipette turned by 180 deg for part of the take). `band_texture.py` builds a full-circle
texture from the printed design (`make_roll_strips.py`) fitted to the learned colours of takes whose roll is right (per band: height,
seam, first-stripe width; one colour per ink and camera; the grey body between the bands one median colour). `track_tex.sh WORK TEX`
then replaces the track / flip / roll stages: tracker with the band colour in the fit, roll, a refit of every frame from the corrected
pose (`refine_pose.py`) with a Viterbi merge over all candidates, roll again. The batch used `runs/dual_rgbd/_cache/tex_1217_full3.npz`.
Afterwards `run.sh REC WORK --from ret1`. Its chunk-count check fails when extra candidate files sit in `track/` (see the repair below).

**Back-face colour.** Model points facing away from a camera took the colour of the front: the roll stages scored the hidden side
(152417: roll ~180 deg wrong in the second half). `pip_model.normals()` (grid sdf gradient) + `facing()` now keep only points facing
the camera in the tracker's colour term, `flipfix.py` and `roll_colour.py`.

**Hand in front of the pipette, ZED.** The fused hand sits 1-2 cm behind the real one in the ZED depth on some takes; the tracker's
rule "a pixel inside the hand silhouette but more than 18 mm in front of the fused hand is pipette" then fed 31-39 % of the ZED hand
pixels to the pipette fit (other takes 8-26 %) and tilted the pose by 20-30 deg (152131, 152203). `DUAL_HAND_FRONT=zed:1` (metres;
per camera) switches that rule off for the ZED. Check: the share of hand-silhouette pixels taken as pipette, per camera, and the axis tilt
per chunk (`p50` ~8-10 deg on these takes; a chunk at 30-40 deg is wrong).

**A chunk that starts wrong in both directions.** 152203 frames 117-234: forward and backward runs both started from a bad pose. Repair:
track a longer piece that starts where the pose is right (`track_pip2.py ... --frames 0:240` -> `track/track_7000.npz`), merge all chunk
files by hand with `merge_pip2.py`, then `track_tex.sh` (it skips the tracker when `pip_track.npz` exists). A 4-frame tilt blip that
survives (16-20 deg, 8 mm) can be interpolated in `pip_world.npz` (slerp + linear position) before the retarget; note it in `note`.

**Masked colour reroll - a diagnostic, not a fix.** `reroll.sh WORK TEX` redoes the final roll with the colour taken only outside the
WiLoR hand silhouette and weighted 10x (skin of fingers lying on the body had been scored as band colour). It fixed a fast spin the
depth got wrong (152233 frame 170) but put the hook on the wrong side elsewhere (152131 frame 15, 152317 frames 1090 and 1255,
152537 frames 150 and 480 - checked by the hook in the ZED image: the final roll was right at 5 of the 6 frames checked where the two
differ), so the final roll stays `track_tex.sh`'s. Use the frames where the two differ by > 30 deg as "roll
uncertain": choose reference windows outside them where possible and report the rest. Per-frame colour agreement cannot decide between
the two: the colour itself votes for the flipped roll in those frames.

**Roll artefacts that look like a reversal.** A short segment of the other direction between two long rotations (152317 768:804
"+294 deg in 1.2 s", 152537 261:327 and 1330:1380) was each time made of twist jumps of 80-120 deg within 2-3 frames where the roll
correction switches by ~180 deg. Print the twist and `roll_offset` every 2-3 frames over such a segment before believing it; leave
it out of the references.

**Retarget.** `RET_PALM="--w-ptouch 600 --palm-part plate --palm-ramp 7,11"`: the palm plate follows the human palm (on the surface
while the human palm is within 7 mm, free from 11 mm, smoothed), so pinch grips do not drag the palm onto the body. `retarget2.py`
retries the first frame of a chunk from half-closed hands when every pass-1 start ends with cost > 8 (152417: a chunk had started
closed around the wrong side; afterwards cost p50 1.65).

**Turned-over pipette (`DUAL_ANY_TILT=1`).** Drops the upright prior and also tries the turned-over pose at re-inits. Not enough:
on 153031 the tracker kept the axis upside down on stretches (tip up in the image, tip down in the model; frames 105, 500, 1200 seen),
retarget cost > 8 on 18 % of the frames. Tried: `endswap.sh WORK TEX` refits every frame also from the pose with its ends swapped
(turned 180 deg about the body's x axis through the centre) and lets the Viterbi merge choose -> `pip_world_sw.npz`. It chose "nozzle
down" on 433 more frames, and the eye says the tip was up there (frames 60, 105, 500, 1200 checked: the old track had 60 right, both
had the other three wrong). The tracker's own fit cannot tell the ends apart on this take: the thin nozzle hardly shows in the depth,
and the light grey top with the hook does not pass the "blue part" colour rule in these images. What is missing is an end detector
(the dark nozzle rod, or the top's shape in the colour image). References were not made from these takes.

**Start place search (`build_refs.sh`).** The search used headings 45..165 deg only; these takes need -150..-90 and got "no start place
found". It now searches the whole circle at 7.5 deg (`SEARCH_YAWS` restricts it) and passes them as `--yaws=...` (a list starting with
"-" is read as an option otherwise).

**Memory.** Each tracker / retarget process holds ~2 GB. Three batches started side by side (24 + 24 + 8 processes) used up the 62 GB
on 12-17 16:21 and the OOM killer closed the user's browser, editor and chat. Run every heavy job as a systemd unit with
`-p MemoryMax=...`, keep the sum of the caps under ~52 GB, check `free -g` before starting another, and put small jobs (rerolls,
reference builds) into one serial queue (`runs/dual_rgbd/lightq.sh`).
