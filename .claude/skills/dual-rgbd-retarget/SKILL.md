---
name: dual-rgbd-retarget
description: Turn a two-camera RGB-D recording (RealSense D435i + ZED Mini facing each other, perception/recordings/*_dual) of a human hand (left or right) manipulating the pipette or the capped 50 mL tube into a retargeted Wuji glove-hand + object motion and RL reference files (skills/data/video_*_{ref,start,goal}.npz). Use this whenever the user says they recorded a new take / episode with the two desk cameras and wants the retargeted motion, a reference for RL, or "the same processing as last time"; also when they ask to re-run, repair or explain a stage of that pipeline (hand fusion, object tracking, roll, retarget passes, reference build, viewer), how long it takes, how to add another object, for the contact-type time table / 3D page of the reference clips, or for a physically feasible version of the references (MPPI in MuJoCo on top of the kinematic reference). A 1-minute pipette take is about a quarter of an hour of compute. Not for phone videos without depth (that is the older single-view pipeline behind skills/build_video_ref.py).
---

# Dual RGB-D take -> Wuji retarget on the pipette or the 50 mL tube

One recording goes in; out come (a) the Wuji glove hand's wrist pose + 20 finger joints per frame in the pipette frame, (b) the pipette's 6D
pose per frame in the world, (c) RL references per motion segment, (d) a viewer page. All code is in `skills/dual_rgbd/`; this file is the
procedure and the judgment around it. `references/pipeline.md` explains how each stage works and what broke while it was built - read it
when a check fails or a stage has to be changed.

The pipeline is automatic up to the retarget, but it is a chain of estimators with known failure modes, and a wrong pipette roll or a hand
that floats 2 cm off the surface produces a reference that looks plausible in numbers and is useless for RL. So the work is: run, **look at
the overlays**, repair what is wrong, then build references. Budget the looking; do not skip it because the numbers are fine.

## The pipeline at a glance (as of 12-15)

| | step | how | time, 60 s pipette take |
|---|---|---|---|
| 1 | cameras, depth correction, frames (`prep`) | ChArUco board in the recording | 7 s |
| 2 | human hand (`wilor`, `fuse`) | WiLoR per view; one hand in the world from both views' 2D joints + both depth maps | 3 min |
| 3 | object 6D pose (`track`, `flip`, `roll`) | mesh against both depth maps + the blue parts, forward + backward per chunk, Viterbi merge; 180 deg flips by a learned texture; roll from the colour bands (or the hook region). Distance to the object read from a cached 0.5 mm grid | 4.5 min |
| 4 | retarget (`ret1`-`ret3`, `retarget2.py`) | per frame a bounded least-squares fit of 26 unknowns (wrist pose in the object frame + 20 finger joints), three passes (free -> wrist prior -> finger prior). Terms: fingertips on the surface where the human's are, **palm plate on the surface in every frame**, no penetration (grid distance for sample points + MuJoCo collision piece against piece), keypoints on both images' 2D detections, bone directions, smoothness. Analytic derivatives | 80 s |
| 5 | report, overlays, proposed segments (`check`) | `check.py`, `segment.py` | 17 s |
| 6 | look, repair, choose the segments | Steps 2-3 below | 15-20 min of attention |
| 7 | references per segment (`build_refs.sh`) | 50 Hz, arm IK, a 0.7 s settled start, the settle shift blended out during the 0.5 s pre-hold | ~20 s each |
| 8 | page | contact-type time table + 3D replay + overlay video (Step 5) | ~2 min |

Steps 1-5 are one command (`run.sh`, 9 min 33 s measured). The references are **kinematic**: MuJoCo is used for collision detection in
the retarget and for the settled start, nothing is simulated in between - say so when someone asks whether the motion is "verified by
physics". The physics version is Step 8 (MPPI), on request only. `references/pipeline.md` section 10 has the fast path's details.

**Object and hand are parameters of a run (12-12).** `DUAL_TASK` names the task folder (scene + object), `DUAL_HAND` the recorded hand;
`run.sh` stores both in `WORK/take.json` on the first run and every later script reads them from there. The objects: the pipette
(`tasks/task_p01L4vtecG_left_take4_onilab`, the default since 12-14: the ONiLAB 0.5-10 uL model the user supplied, built by
`skills/make_onilab_task.py`), the older pipette model `tasks/task_p01L4vtecG_left_take4_rp` (the 12-11 takes were made with it and name it
in their `take.json`), and the capped 50 mL tube (`tasks/task_p01L4vtecG_left_take4_tube50`). This file
was written around the pipette and says "pipette" where it means "the object"; everything that differs for the tube or for a left hand is
collected in the section "The 50 mL tube and left-hand takes" near the end - read it before running such a take.

## What the recording must look like

The scripts assume the setup of the 12-11 take. Check these before starting, and tell the user plainly if one fails - most cannot be
fixed afterwards:

- Made with `perception/dual_cam_rec.py` (folder with `rs_color.mp4`, `zed_left_color.mp4`, `rs_depth/`, `zed_left_depth/`, the two
  `*_frames.csv`, `meta.json`).
- The A4 ChArUco board lies flat on the table, visible to both cameras for most of the take. It defines the world (z up, table = 0) and
  the depth correction. Without it `prep.py` falls back to the calibration stored at record time, which is only right if nothing moved.
- One hand holding **this pipette** (teal hook top / ejector; the tracker's colour thresholds and the mesh are this pipette's) or the
  capped 50 mL tube, roughly upright (pipette prior: axis within 60 deg of vertical, body centre more than 8 cm above the table), one
  hand on the object. Which hand it is must be decided by looking at the frames, not assumed (see the tube section): the pipeline
  mirrors a right hand onto the robot's left hand and uses a left hand as it is, so a wrong side gives a hand turned inside out.
- The cameras face each other. That geometry is what makes it work: 2D joints pin the two directions across the camera line, the two
  depth maps pin the third.

The object lying on the table, two hands on it, or an object other than these two is a new development task, not a run of this skill
(for a new object, `references/pipeline.md` section 8 says what has to be made).

### If the user is about to record

Open the recorder for them (it needs their display; run it as a background job):
`DISPLAY=:1 .venv-rl-head/bin/python -u perception/dual_cam_view.py --target charuco > <log> 2>&1` - one window, both cameras, colour +
depth, `Record` button or `r` to start / stop -> `perception/recordings/<time>_dual/`. `Name` (`n`) sets the folder name of the next take (or of
the running one), `Rename last` (`m`) renames the one just saved; a take may therefore be called anything, not only `*_dual`. The cameras are
looked up only when the window opens, and a RealSense that was replugged shows 0 fps until the window is restarted. Before they record, look at
a screenshot of the window: both cameras upright (table at the bottom), board whole and large enough in both views (12-11: about 480 px wide in
the ZED image, 20 of 31 markers read; 12-17 at about 290 px only 2-9 were read). First check `lsusb`: the RealSense is
`8086:0b3a`; the ZED Mini must show its camera part `2b03:f682`, not only the HID part `2b03:f681` (if only that: flip the USB-C plug and
replug). Do not run the pipeline's heavy stages while they record - 20 busy processes can make the recorder drop frames.
If a camera view freezes, it left the USB bus and came back (compare the device numbers in `lsusb` with earlier; `perception/zed_pub.log` fills
with `grab` failures). The ZED process now reopens the camera itself after 2 s and the window says `NO NEW FRAMES`; a take recorded
across such a gap has a hole in the ZED stream, so re-record it. Both cameras on one USB hub dropped out twice on 12-11 - separate
USB 3 ports on the computer are safer.

Advice worth giving before they press Record, because none of it can be repaired afterwards:

- board flat on the table and inside both views the whole time, nothing lying on it;
- keep the pipette's top (hook, button) inside the RealSense image - where it left the image on 12-11 the pose had to be repaired;
- pause about a second in a stable grip at the start, at the end and between different motions, so the segments have clean boundaries;
- about 0.7 GB per minute; processing time grows linearly with length.
- colour bands on the pipette body fix the weakest part, the roll about the pipette axis: `perception/calib_boards/pipette_roll_bands_A4_12.5mm.pdf`
  (made by `perception/make_roll_strips.py`; 8 stripes along the pipette, green / magenta / yellow / black, every neighbour pair unique;
  one band above the nozzle, one below the hook, tab on the hook face, arrow to the plunger). A take recorded with them is processed with
  `DUAL_BANDS=1` (Step 1). On the first such take (12-11 evening, 1788 frames) the standard roll was wrong by more than 30 deg on 111
  frames - it invented a full turn where the pipette did not turn - and the band roll was right in every stretch checked by eye.
  The bands do not make the processing faster: the colour is used after the tracker. Putting it into the tracker was tried on 12-12
  (`track_pip2.py --tex`, left switched off): it gets the roll right but breaks tilt and position where the hand covers the pipette.

## Step 1 - run the pipeline

```bash
cd <repo root>
REC=perception/recordings/<take>; NAME=<take>            # WORK defaults to runs/dual_rgbd/<take> (kept; not the scratchpad)
ls runs/dual_rgbd/$NAME 2>/dev/null && echo "WORK exists: pick another folder (2nd argument of run.sh)"
systemd-run --user --unit=dualrt-$NAME --collect -p Nice=5 -E PROCS=24 \
  -p StandardOutput=file:$PWD/runs/dual_rgbd/$NAME.out -p StandardError=file:$PWD/runs/dual_rgbd/$NAME.out \
  $PWD/skills/dual_rgbd/run.sh $PWD/$REC
```

The `ls` line matters: `run.sh` on an existing folder skips every stage whose output is there and then rewrites `check/` - on 12-15
that overwrote the check report of an older run.

If the pipette carries the colour bands add `-E DUAL_BANDS=1 -E DUAL_BLUE_RS=96,104,100,95` before the `run.sh` path: the first makes the
roll stage use the bands (`roll_bands.sh`), the second narrows the RealSense "blue part" rule, because the printed green reads as teal
there (hue 88-95) and would otherwise count as hook (96-103).

`run.sh` passes the fast solver settings to the tracker and the retarget by default (looser stopping rule, fewer tracker re-inits;
`references/pipeline.md` section 7 has what was measured). `-E DUAL_TRACK_OPTS="--tol 1e-8 --reinit 1.35" -E DUAL_RET_OPTS="--tol 1e-8"`
brings back the slow settings the first two takes were made with - only worth it to rule the settings out when a result looks odd.

**The fast path is the default for the pipette (12-15)**: the object distance is read from a cached 0.5 mm grid instead of computed over
the convex pieces (tracker, flip, roll), and the three retarget passes run `retarget2.py` (grid distance, analytic derivatives,
penetration also piece against piece as MuJoCo collides them, **the palm plate on the pipette in every frame** - the user's observation
on 12-15: with a human hand the palm touches almost always). The first run on a new object model builds two grids (~1.5 min each, then
cached in `runs/dual_rgbd/_cache/`). `-E DUAL_FAST=0` runs the old path (old distance, `retarget.py`, no palm term); `-E RET_PALM=" "`
keeps the fast path without the palm term. A round object (the tube) defaults to the old path: `retarget2.py` was never run on it.
`PROCS=24` is what the fast path was measured with (the script's own default is 20).

A tube take, or a left hand: `-E DUAL_TASK=tasks/task_p01L4vtecG_left_take4_tube50 -E DUAL_HAND=left` (each only as it applies; add
`-E DUAL_BANDS=1` when the tube carries the colour bands, and no `DUAL_BLUE_RS`: the tube's colour rule comes from its `object.json`).
The values go into `WORK/take.json`; a later `run.sh` on the same folder with different ones stops with a message instead of mixing them.

`mkdir -p runs/dual_rgbd` first. Use a systemd unit, not a background shell job: a VS Code restart kills everything in its cgroup, and
the old path runs for hours. Do not edit `run.sh` while a run is in progress (bash reads the file as it goes). Wait with `until ! systemctl --user is-active -q dualrt-$NAME; do sleep 30; done` in a background Bash call;
progress is in `WORK/run.log`, stage times in `WORK/timing.txt`.

Stages (`run.sh --from X --to Y` runs a part; a stage whose output exists is skipped, so to redo one move its output **and the outputs
after it** out of the way first - `mkdir old_<why> && mv <files> old_<why>/` keeps the previous result for comparison):

| stage | output | what it does |
|---|---|---|
| prep | `extr.npz`, `frames/` | cameras from the board, depth correction (true = s*obs + b), colour frames |
| wilor | `wilor_{rs,zed}.npz` | WiLoR hand per frame and view (conda env `wilor`, GPU) |
| fuse | `hand_world.npz` | one hand in the world from both views' 2D joints + both depth maps |
| track | `pip_track.npz` | pipette pose: mesh vs both depth maps + blue parts (distance from the grid on the fast path), forward + backward per chunk, Viterbi merge |
| flip | `pip_flip.npz` | 180 deg roll errors (the body is near-symmetric) fixed with a learned colour texture |
| roll | `pip_world.npz` | roll re-estimated from the hook / button region, kept within 60 deg of `pip_flip` = **final pipette track**. With `DUAL_BANDS=1`: depth + learned band colour, open window (`roll_bands.sh`; also writes `pip_world_std.npz`, `roll_bands.txt`, `check/roll_cmp.jpg`) |
| ret1-3 | `ret_dual.npz` | object-aware retarget: free pass, wrist-prior pass, finger-prior pass = **final retarget** (fast path: `retarget2.py`, palm plate on the surface in every frame) |
| check | `check/` | `report.txt`, overlays, `segments.json` |

A round object (the tube) has no roll in its shape: `flip` only copies the track, and `roll` reads the roll from the colour bands with
`roll_ring.py` (`DUAL_BANDS=1`; writes `roll_kymo.jpg`) or, without bands, keeps the roll-free track. `prep` also writes
`bad_frames.json`: ZED frames that arrived corrupted (image shifted sideways, almost no depth - one to three per take in two of four
recordings) are skipped by every later stage; the check report lists them.

Time: see "How long it takes" below - with the fast path about 10 min for a 60 s pipette take (WiLoR is then the longest stage); the old path takes about 2 min of machine time per second of video.

**Many takes at once, banded pipette, cameras close together (12-17, 18 takes; `references/pipeline.md` section 11).** What that
batch needed: an upright copy when a camera is mounted upside down (`upright_rec.py`); `RET_PALM="--w-ptouch 600 --palm-part plate
--palm-ramp 7,11"` (the palm plate follows the human palm, so pinch grips are not pulled onto the body); one shared band texture
(`band_texture.py`) and `track_tex.sh WORK TEX` in place of the track / flip / roll stages, then `run.sh REC WORK --from ret1`;
`DUAL_HAND_FRONT=zed:1` where the ZED hand sits behind the real one (axis tilted 20-30 deg); `DUAL_ANY_TILT=1` when the pipette turns
over - still not enough, end-over-end takes need an end-swap repair that does not exist yet. `reroll.sh` (masked colour roll) is a
diagnostic: frames where it differs from the final roll by > 30 deg are "roll uncertain". **Memory**: each tracker / retarget
process holds ~2 GB; three batches side by side ran the 62 GB machine out of memory and the OOM killer closed the user's browser,
editor and this chat. Give every heavy unit `-p MemoryMax=...`, keep the caps' sum under ~52 GB, `free -g` before starting another,
and run small jobs one at a time (`runs/dual_rgbd/lightq.sh`).

## Step 2 - check, by numbers and by eye

Read `WORK/check/report.txt`, then open `check/align.jpg` and the `check/pip_NNNN.jpg` it lists (Read tool; they are images). The report
flags frames; a flag is a reason to look, not a verdict.

What a good run looks like (the 12-11 takes; where the fast path changed a number, the 12-15 run of the band take with the ONiLAB model):

| quantity | good | look closer |
|---|---|---|
| board found (prep) | every sampled frame, rms < 0.5 px | found in < 80 % or rms > 1 px |
| fused hand 2D error p50 | 5-10 px per view | > 20 px runs: WiLoR lost the hand |
| pipette frame-to-frame | axis p50 < 1 deg, position p50 < 1.5 mm | axis jumps > 8 deg / 8 mm outside real fast motion |
| retarget cost | p50 ~2.8, none > 8 once the hand holds the pipette (the band take: frames 0-33 only) | runs of cost > 8 inside a segment: the solver found no pose there, expect a finger in the object |
| contact-finger gap p95 | <= ~0.7 mm | several mm: the hand is off the surface |
| deepest penetration (sample points) | about -1 mm worst (old path: -3) | < -4 mm (the report flags it) |
| wrist step in the world | p50 < 1 mm, max ~11 mm | many steps > 8 mm outside the first frames: the solver is hopping |
| Wuji vs human fingertips p50 | ~6 mm | > 12 mm |
| palm plate to surface (fast path; `diag[:, 11]` of `ret_dual.npz`, mm) | < 1 mm on ~95 %, < 2 mm on ~100 % of the frames | a stretch above 3 mm: the hand is held off, look at the overlay |
| deepest hand-object contact as MuJoCo sees it (`diag[:, 12]`, mm) | p5 about -1, deeper than -2 on < 0.5 % of the frames | runs deeper than -4 mm (a thin part - ejector pad, hook - cutting into a link) |
| finger joint step between frames | none above ~25 deg | a step of 25-40 deg in one frame, mostly at a chunk boundary (see below) |

By eye, on the overlays:

- **Pipette outline** (`pip_NNNN.jpg`, yellow, RS | ZED): the outline sits on the body in both views, and the **hook is on the right
  side**. The hook is the only thing that tells the roll; if it is on the wrong side in a stretch, the roll is wrong there whatever the
  numbers say. With the old `_rp` model the simulated nozzle rod is 15-20 mm longer than the real one - that overshoot at the tip is expected.
- **Wuji hand** (`align.jpg`, raw | overlay per view): fingers on the pipette where the human's are, thumb on the correct side, no finger
  through the body.
  For `_rp` takes these overlays are drawn with `tasks/task_p01L4vtecG_left_take4_rpv` (the `_rp` scene with the nozzle shortened to the
  recorded pipette's; it must exist, or the check stage reports `render_dual2.py failed` and writes no `align.jpg`). ONiLAB and tube takes
  are drawn with their own task.
- **Band takes**: read `roll_bands.txt` and open `check/roll_cmp.jpg` (raw | band texture painted at the standard pose | at the band
  pose, for the stretches where the two rolls differ by more than 30 deg). The painted hook must sit where the real hook is. The numbers
  in that file cannot decide it - the texture is learned from the poses it scores - the picture can. If the standard roll is the right
  one somewhere, splice those frames from `pip_world_std.npz` into `pip_world.npz` before the retarget.
- Then make more overlays where the report flags runs, and wherever the motion is fast:
  `cd WORK && $PY $C/bigov.py pip_world.npz:x check/x.jpg FRAME` and `$PY $C/render_dual2.py ret_dual.npz pip_world.npz check/y.jpg 100,200,300 --raw`
  (`PY=<repo>/.venv-rl-head/bin/python`, `C=<repo>/skills/dual_rgbd`; both need `cd WORK` or `DUAL_WORK=WORK`).

If something is wrong, fix it before building references - see `references/pipeline.md`, section "Repairs". The common ones:

- A finger jumps to another pose in one frame at a chunk boundary and stays there (seen once: thumb base 37 -> 3 deg at frame 75 of the
  band take; the reference then swept the thumb through the ejector pad). The passes run in parallel chunks and a chunk can settle in
  another finger branch than its neighbour. Scan `touch[:, 6:]` of `ret_dual.npz` for one-frame steps above 25 deg. Repair: run the
  three passes again in a second folder with another `PROCS` (the chunk boundaries move; see the next item) and copy the frames around
  the hop from it, cutting where the two runs agree (the 12-15 patch: frames 0-99, the runs agreed to 1.7 deg / 0.14 mm from frame 80).
  `references/pipeline.md` section 10 has the details and what did not work.
- Retarget to be redone on the fast path (its inputs were repaired, or a window is wrong): redo the whole take, it is ~80 s. Either
  move `ret1/ ret2/ ret3/ ret1.npz ret2.npz ret_dual.npz wrist_prior*.npz finger_prior.npz` into `old_<why>/` and `run.sh REC WORK --from ret1`,
  or make a second folder holding `extr.npz rec.txt take.json wilor_*.npz hand_world.npz pip_world.npz` and run
  `skills/dual_rgbd/retarget_fast.sh FOLDER 24` there. `reret.sh` (below) still calls the old `retarget.py` without the palm term:
  **do not use it on a fast-path run**, its frames would not match their neighbours.

- Pipette pose wrong over a stretch (part of it leaves an image, the hand covers most of it, or the tracker picked a wrong candidate for
  a few frames - the overlay tilts away from the body): `retrack_seg.py` from a frame whose pose is right, splice, then redo the roll and
  the retarget on those frames. A scan of `pip_flip.npz` for frames far from their 9-frame median finds the short ones.
- Roll off by a constant 60-180 deg over a stretch: `roll_vit.py --shift a:b:deg`, or widen `--win`; with bands, `DUAL_BANDS=1`.
- Hand wrong for a few frames (report: "hand 2D error high", a cost spike, a wrist step of centimetres): a detection hopped to the other
  arm. `fix_wilor.py` (part of the wilor stage) repairs single hops; for an old run, run it, redo the `fuse` chunk, then the retarget.
- Old path only (`DUAL_FAST=0`, the tube): retarget wrong on a window, or its inputs were repaired there: `cd WORK && reret.sh A:B`
  re-runs the three passes on those frames (~17 s per frame) and splices them into the chunk files; it rewrites the check report.

## Step 3 - choose the segments

`check/report.txt` ends with the segments `segment.py` proposes (`segments.json`): in-hand rotations (ccw / cw) and axial slides, with the
twist and slide per segment. Confirm the boundaries on the frames (a raw strip: `rawstrip.py`, or the overlays) - a segment should start
and end in a stable grip, a few frames clear of a finger flick. A take that is neither (a regrasp, a tilt) gets windows chosen by eye.

Naming and direction - this trips everyone up once:

- The robot hand in the scene is a **left** hand; the retarget is the mirror image of the right-hand video. Everything after the retarget
  (twist sign, references, viewer) is in the robot's frame, so **the video shows the opposite turning direction**.
- Rotation cw / ccw = the pipette turning relative to the hand, seen from the plunger end (+ twist about the pipette's +z = ccw).
- Slide up ("vertical up") = the **hand** moves up the pipette, toward the plunger; the pipette slides tip-ward through the fist. Slide
  down = the hand moves toward the tip. `segment.py`'s slide signal and the references' `axial_mm` are + for up. (Until 12-12 this
  line and `segment.py` said the opposite; the user's 12-09 definition is the one above.)
- A **left-hand** take is not mirrored (`take.json` hand = left): robot frame and video then show the same turning direction.
- Labels become file names: `slide`, `rot_ccw`, `rot_cw`, `full` (the whole take as one reference is usually wanted too).

## Step 4 - build the RL references

```bash
skills/dual_rgbd/build_refs.sh runs/dual_rgbd/<take> <NAME> slide:0:470 rot_ccw:500:965 rot_cw:965:1625 full:0:1650
```

-> `skills/data/video_<NAME>_<label>_{ref,start,goal}.npz`, with inputs and logs in `skills/data/video_<NAME>_src/`.
`<NAME>` is short and unique (taken: `dual`, `dualp`, `dualpp`, `dualop`, `dual2`, `dual2o`, `dual2os`, `dual2op`, `regrasp`, `tube3`; the
current palm-contact ONiLAB sets are `dualop` = take 1 and `dual2op` = the band take). Task and hand come from `WORK/take.json`; the first line it prints
names them. It calls `skills/build_video_ref.py` - a file other sessions also edit: read it before changing it and make only minimal edits.

Check in what it prints per segment:

- The script reports only files written by this run: `BUILD FAILED` means no reference was produced for that label, even if an older
  file with the same name exists (until 12-12 it reported the old file as the new result).
- **arm IK error max** under ~1 mm. The script searches the start place itself when the default start leaves the wrist joints at their
  limits (the 12-11 slide: 26 mm from the default start, 0.2 mm after the search).
- **settled start**: drift under ~1 mm / 1 deg with the fast-path retarget (a few mm with the old one), and which links touch. A drift
  of several mm means the window starts where the hand is not in a stable grip (mid re-grip) or a link is inside the pipette there:
  move the start a few frames (the band take's slide_down1: 15.9 mm at frame 192, 0.5 mm at 204) before touching anything else.
  `build_refs.sh` blends the settle shift out during the 0.5 s pre-hold (`SETTLE_FADE`, seconds; `--settle-fade` of
  `build_video_ref.py`, off by default there): step 0 is the settled state, from the first motion step on the hand-pipette relation is
  the retargeted one. Without it the shift stays in the whole clip and the palm contact of the retarget is lost (`SETTLE_FADE=0`).
  Fewer than 4-5 fingertip contacts at the start is worth telling the
  user (the fingertip rule: every fingertip touches the body or plunger; the hook does not count alone).
- **start check** (12-18, on by default in `build_refs.sh`; `build_video_ref.py --table-clear 1 --start-check 4,5,6,3`). The `drift`
  above counts only the motion after the pin phase. It reads 5-9 mm on starts where the hand had moved 17-78 mm on the pipette and a
  finger had swung 25-70 deg to the wrong side during the pin phase: the forearm started inside the table and was pushed out while the
  pipette was pinned. Since 12-18 the start search scores the arm (start and wrist path) against the table and racks, and the settled
  start is compared with the retarget: relation within 4 mm / 5 deg, every finger within 6 deg, the reference's frame 0 at most 3 mm into
  the pipette. When a candidate fails, the next one is settled. Read the log line `start check: ... PASS / FAILED` and the
  `robot in the scene` number on the `wrist` line; both are also in the meta (`start.check`, `wrist.scene_depth_worst_mm`).
  PASS also needs the arm within `TABLE_CLEAR` (1 mm) of the table and racks, at the search and along the reference arm path; until the
  evening of 12-18 the table did not count there, and a start 4.1 mm in the table read PASS (the RL session's `h136op2_rotation_clockwise_1_c1`).
  A FAILED check from the default start now runs `build_refs.sh`'s start place search, like a high arm IK error (that clip: a place 5 cm
  further out, heading 75 deg, 0.0 mm, PASS, 29 s).
  - **FAILED** in the final log = no place / heading passed at this start frame. Search later start frames and raised start places with
    `runs/dual_rgbd/hf_1218/fix/fix_search.py`. On 12-18 all 49 faulty 12-17 clips passed this way, 48 at the original start frame,
    mostly with the place 4 cm higher.
  - Diagnosing a start: `fix/diag_start.py TID LABEL --trace` replays the settle step by step.
  - Checking built references: `fix/check_refs.py`.
- **the reference against the retarget**: `cd WORK && $PY -I $C/ref_check.py skills/data/video_<NAME>_<label> ...` (absolute or
  `../../../` paths) prints, per reference, how far its hand-object relation and fingers are from `ret_dual.npz` at the same time and
  the palm plate's gap to the surface. Good: wrist p50 0.3-0.5 mm, p95 <= 2 mm; plate gap < 2 mm on 96-100 % of the steps. A reference
  whose plate gap is clearly worse than its retarget's has kept a settle shift (is `SETTLE_FADE` 0? did the start drift by several mm?).
- **twist**: `twist_end_deg` in the meta is wrapped to +-180 (a 1.9-turn segment reads about -35), so it cannot show a lost turn. Unwrap
  the twist from the reference's `LR` instead (`R = LR[0].T @ LR[k]`, `atan2(R[1,0]-R[0,1], R[0,0]+R[1,1])`, `np.unwrap`): the net must
  equal the segment's twist from `segments.json` to within ~10 deg and the largest step stays far below 180 (seen: up to 9 deg per 20 ms
  step). A false spin in the smoothing would show as a net that is off by a multiple of 360.

The deliverable is the **kinematic** reference. The user said so on 12-11 ("a good reference without physics engine is enough") after the
first take's report made much of the open-loop physics replay (it does not carry the pipette through finger gaiting - expected, the
fingertips slide). So judge and report the reference by its kinematic quality - contact, no penetration, smoothness, agreement with the
video - and do not run, tune for, or lead with the replay. `REPLAY=1 build_refs.sh ...` still produces it if someone asks.

## Step 5 - videos and the page

The user wants videos on a white background and motions as an HTML page with a timeline whose view the mouse can rotate. Two page
kinds exist; **the contact-type page is the one the user has looked at since 12-14** (several takes on one page, a time table of what
every hand link does on the object, 3D replay, the camera overlay under it). The single-take viewer further down is the older form.

### The contact-type page (`skills/dual_rgbd/contact_view/`)

Per clip and 20 ms reference step every hand link gets a contact type from the reference's kinematics alone (gap < 1 mm = in contact;
slip speed at the contact point < 5 mm/s = stick, 5-20 = slow slip, >= 20 = slide). No forces - say "kinematic" on the page.

```bash
PY=$PWD/.venv-rl-head/bin/python; C=$PWD/skills/dual_rgbd; R=$PWD/runs/dual_rgbd; CT=$R/contact_types; TAG=<short tag>
(cd $R/<take> && $PY $C/render_dual2.py ret_dual.npz pip_world.npz unused.jpg "" --mp4 align.mp4 --raw)     # per take: RS raw | overlay | ZED raw | overlay
$PY -I $C/contact_view/stage_clips.py $CT/<base clips>.json $CT/refs_$TAG $CT/clips_$TAG.json take1=$R/<take 1> take2=$R/<take 2>
MUJOCO_GL=egl $PY -I $C/contact_view/make_site.py $CT/clips_$TAG.json / $CT/site_$TAG $CT/page_$TAG.json
cp $C/contact_view/index.html $CT/site_$TAG/; cp $R/<take 1>/align.mp4 $CT/site_$TAG/overlay_take1.mp4   # the name each clip's "video" field gives
```

- `<base clips>.json` is a list with one entry per clip: `clip` (id), `category`, `recorded_right_hand_video_shows`, `take` (the key
  used in `take1=...`), `recording`, `frame_start`, `frame_end` (the window the reference was built with), `reference_label`
  (`video_<NAME>_<label>`), `video` (the overlay file of its take). Copy `clips_onilab_pb.json` (the 12-15 page, 11 clips) and edit it.
  `CLIP:frame_start=N` after the takes changes one window on the command line.
- `stage_clips.py` copies the references, refreshes their numbers from the meta and marks the video frames where the retarget did not
  fit (cost > 8): the page shows them as a red bar over the timeline. Report their count - they are where a finger is inside the object.
- `page_$TAG.json`: `title`, `intro` (HTML), `video_fps`, `video_note`, `left` / `right` (note cards). Write it for this set, in the
  language of the page, with this set's numbers. `index.html` is the English template (12-16, the user asked for the ONiLAB page in English), with `page_onilab_en.json` as
  the example; `index_zh.html` + `page_onilab_pb.json` are the Chinese ones. A change to the page's script goes into both templates.
- The 3D view also draws the **contact polyhedron** (user 12-15): the convex hull of one mean contact point per touching link, the
  definition of `skills/contact_volume.py` (the training reward's contact volume), with its volume in cm^3 over time under the timeline.
  Volume 0 = fewer than 4 links touch, or all points lie in one plane. Two checkboxes switch it and the see-through hand.
- `make_site.py` prints, per clip, steps, slide, twist, the polyhedron volume and the contact shares per link group - read the palm columns against Step 4's
  `ref_check.py` numbers before publishing.
- Publish the folder (`index.html`, `episodes.json`, `scene3d.json`, `tl_*.json`, `poly_*.json`, `pose_*.json`, the overlay mp4s) as an artifact. The
  12-15 page: https://claude.ai/artifact/JVV1CVKsgxahjwbAA3iE8X - republish to it only if the user wants that page replaced.

### The single-take viewer (`skills/dual_rgbd/viewer/`)

```bash
PY=$PWD/.venv-rl-head/bin/python; C=$PWD/skills/dual_rgbd; W=$PWD/runs/dual_rgbd/<take>; D=$PWD/skills/data; V=$W/viewer; mkdir -p $V
cp $C/viewer/index.html $V/ ; cp $W/segments.json $V/                       # then edit it to the confirmed windows: [{a, b, label}], b inclusive, no gaps (label the pauses "hold")
(cd $W && $PY $C/render_dual2.py ret_dual.npz pip_world.npz $V/unused.jpg "" --mp4 $V/align.mp4 --raw)      # RS raw | overlay | ZED raw | overlay
for l in slide rot_ccw; do $PY -I skills/render_video_ref.py tasks/task_p01L4vtecG_left_take4_onilab $D/video_<NAME>_$l $V/$l.mp4 --recolor --size 360 --stride 2; done   # the take's task folder
$PY -I $C/viewer/export_view.py $W/ret_dual.npz $W/pip_world.npz $V/data.json \
  "slide|Reference: slide (frames 0 to 470)|$D/video_<NAME>_slide||slide.mp4|2|One sentence on what the clip shows." ...     # 4th field = a replay file, empty = reference only
```

Then add the 3D view (user 12-14: the viewer must let the mouse rotate the view, like a 3D visualizer): `$PY -I $C/viewer/export_3d.py
<task folder> $V/data.json slide=$D/video_<NAME>_slide rot_ccw=$D/video_<NAME>_rot_ccw ...` (same stride as `export_view.py`, default 2;
run it after every `export_view.py`, which rewrites `data.json`). It writes `scene3d.json` (hand + object meshes) and `<clip>.pose.json`
and marks those clips; the page then opens them as a 3D scene (drag rotates, right drag moves, wheel zooms; the `Video` button switches
back to the rendered video, the timeline drives both). Publish these JSON files with the page - the artifact host serves no `.bin`
files, which is why the arrays are base64 inside JSON. The recorded-take clip has no 3D view (it is the camera overlay).

`export_view.py` reads `notes_take.json` next to `data.json` for the notes cards (what was recorded, how the views were used, quality,
known limits) - write it for this take with this take's numbers; `skills/dual_rgbd/viewer/notes_take.json` is the 12-11 example, not a
template to copy unchanged. The exporter takes object and hand from `WORK/take.json` and words its captions accordingly; the page's
title lines (`<title>`, the search description under it, `<h1>`) say "pipette" - change them in the copy for another object.
Publish the folder (index.html, data.json, the mp4s) as an artifact and give the user the link.

## Step 6 - report

Reply in the user's language (see memory). Lead with what exists and where; then the kinematic quality numbers that matter (palm-plate
and fingertip contact, penetration, fingertip agreement, wrist smoothness, arm IK), the segments with their direction in the robot
frame, and the stretches to trust less and why - name the frames the solver did not fit and how deep a finger goes there. Say that the
references are kinematic, not checked in a physics engine (the user asked on 12-15 whether the page shows "physics engine verified
motion"). Say what was changed in shared files, and tell the session that trains on these references (it asked to be told before any
rebuild) which files changed and what differs in kind. Do not launch training - the user decides that.

## Step 7 - category clips and the HuggingFace dataset (when asked)

The user keeps the retargeted takes on HuggingFace cut into categories (12-12: "slide up, slide down, rotation clockwise, rotation
anticlockwise"; 12-17 added the regrasps, renamed 12-18 to `pinch_to_grasp` / `grasp_to_pinch`): dataset `jren313/wuji-pipette-dual-rgbd-retarget`, one folder per
category, one sub-folder per clip (`motion.npz`, `ref.npz` / `start.npz` / `goal.npz`, `preview.mp4`, `overlay.mp4`), `takes/` with the
whole-take files, `pipeline/` with this skill, the code and the scenes (repo-relative; third-party robot meshes are in there). The repo was
created private; on 12-17 it was found **public** (not changed by me): check `HfApi().dataset_info(...).private` before an upload, tell the
user, and never change the visibility yourself. The overlay videos show the RealSense view of the person (torso, sometimes the chin): the
user chose on 12-17 to upload them anyway. Its `README.md` is the format description - read it before adding to it; it is generated by
`runs/dual_rgbd/hf_1218/make_readme_1218.py` from `clips.csv` (edit the text there and rerun). On the hub since 12-17: 82 clips, the
12-11 takes (`take1`, `take2`, old retarget, `_rp` scene, the references made before the palm-contact retarget) and 16 of the 12-17 takes
(`d1217t*`, ONiLAB scene); `runs/dual_rgbd/hf_dataset` is the local mirror of that. On 12-18 the set was re-cut (take 18 by contact state,
slides and regrasps <= 5 s, rotations as three finger-gait cycles per clip, regrasp categories renamed; the user removed take 5's two
rotations and take 3's `rot_cw1` as wrong) into 136 clips, staged in `runs/dual_rgbd/hf_export_1218` with the scripts in
`runs/dual_rgbd/hf_1218/` (`split_long.py`, `cut_search.py` / `cut_map.py` = piece cuts with settle drift <= 10 mm / 10 deg,
`final_build.py` = build with the place / heading the cut search found, `video_one.sh`, `stage_1218.py`, `make_readme_1218.py`; the
rotation cycles in `cycles/`). That set was uploaded on 12-18 (commit 29d2cab, with `--delete "*"` so the old folders left the hub):
`runs/dual_rgbd/hf_export_1218` is now the local mirror of the hub, `hf_dataset` is the 12-17 state (its overlay cuts of the 12-11 takes
are still the source for their rotation videos). The `dualop` / `dual2op` sets are not uploaded.
Later on 12-18 (via the RL teacher session, for the user: "fix faulty references ..., mainly wrong initial poses"), 49 of the 119
12-17 clips were rebuilt with the start check (Step 4):
- In 45 of them the forearm was in the table, by up to 23.5 mm.
- In 16 of them the settled start was off: the hand moved up to 78 mm on the pipette, or a finger ended up to 70 deg off, on the wrong
  side.

How it was done: `fix/fix_search.py` (search) -> `fix/final_build_fix.py` (build) -> `fix/stage_fix_1218.py` (into
`runs/dual_rgbd/hf_export_1219`, which is the 29d2cab mirror plus these 49 clips) -> `fix/video_one_1219.sh` -> `make_readme_1219.py`.
Clip names are unchanged; only `d1217t06_rotation_anticlockwise_2_c4` starts 2 frames later.

**`hf_export_1219` was uploaded on 12-19 (commit a454b1d, only the 217 changed / new files; it is now the hub mirror).** The 49
clips are marked "rebuilt" on the 12-17 contact-type page (`fix/mark_page_changed.py`). The 11 December clips were not rebuilt: their frame-0 penetration of
4-12 mm comes from the old retarget.
The settled-start drift of a piece depends chaotically on its start frame and on the arm's start place / heading: a cut that was tested
with a short build only reproduces when the final build uses the same `--place ... --place-search 0 0 0 --yaws=h`.
To add a take:

1. **Strokes.** A slide segment holds several strokes; each becomes its own clip. `$PY $C/strokes.py WORK/ret_dual.npz --win a:b` (the slide
   segment's frames) proposes them from the turning points of the palm signal and moves each end to a frame where all five fingers touch.
   Look at the contact strips it prints: a start in mid finger gait gives a start grip that does not hold in the settle (take 2: frame 791
   drifted 25 mm / 43 deg, frame 810 4 mm / 5 deg), and a re-grip just before a stroke is better left out (take 2 starts its first stroke
   at 66, not at the proposed 43).
   **Rotations: three finger-gait cycles per clip** (user 12-18: a cycle = thumb and index move first, then middle / ring / little release
   and close again; a clip may run a little over 5 s). The pipette turns in discrete steps: twist flat while thumb and index re-place,
   a twist-rate peak while the other three open and close. `runs/dual_rgbd/hf_1218/cycles/cycles.py RET a:b [--plot X.png]` finds the
   steps (direction-signed twist rate >= 100 deg/s) and puts each cycle boundary where a step's turn has stopped (from the 90 % point of
   the step, the first frame with the rate below max(25 deg/s, 20 % of the step's peak), at most 6 frames later - the first version cut at
   the 90 % point and lost the last 2-6 frames of the closing). Steps far from the window's median (twist or rate) are flagged, no clip
   contains one, consecutive good cycles are grouped by three (labels `<window>_c<k>`), left-over cycles are dropped.
   `make_cycle_clips.py` writes the clips into the config, `cyc_search.py jobs2` / `pick` search start frames 0..+8 after the boundary x
   arm start place / heading for clips whose settled start drifts. Take 3's rotations (one or two steps per window) and take 2's ccw
   (irregular steps) give no clip. Look at a few clips' camera frames (`cycles/sheet.py`) - the twist signal is the retarget's, not the video's.
   **Regrasps** are cut by contact state (user 12-18): pinch = all five fingertips on the object with the palm hollow, grasp = the palm on
   it. `$PY $C/grip_states.py WORK a:b --cuts` prints the state runs and one window per change, cut in the middle of each stable pinch / grasp
   (labels `p2g<k>` / `g2p<k>`). Do not cut by the closure of the human hand: on 12-17 that put 9 of take 18's 28 windows between the states.
   **No slide or regrasp clip longer than 5 s** (user 12-18): a longer stroke is split into consecutive pieces `<label>_p1`, `_p2`, ... of at most
   4.97 s, cut where most hand links touch and the object moves slowest relative to the hand (`runs/dual_rgbd/hf_1218/split_long.py`;
   `hf_export.py` names them `<take>_<category>_<n>_p<k>`). The whole-take references in `takes/` stay whole.
2. **References.** `build_refs.sh WORK NAME slide_up1:a:b slide_down1:a:b ...` (labels as `strokes.py` prints them). Read the settled-start
   line of every stroke as in Step 4; when the drift is above ~10 mm / 10 deg, try other start frames a few frames later.
3. **Export.** Add the take to `skills/data/hf_dual_clips.json`, then `$PY $C/hf_export.py skills/data/hf_dual_clips.json runs/dual_rgbd/hf_dataset`.
   It refuses a clip whose measured slide / twist / closure contradicts its category (closure = mean distance of the human index..little
   tips from the palm centre; it shrinks into a grasp), and a regrasp clip whose first / last frame is not in the pinch / grasp state its
   category names (Wuji hand: five distal links within 1.5 mm and palm plate > 15 mm off = pinch, palm plate within 1 mm = grasp), and writes
   `clips.csv` - check the signs there. Export into a NEW folder and copy
   back the unchanged clips from the mirror: `motion.npz` is rewritten with new zip timestamps, so a re-export re-uploads every old clip. Category names
   are in the robot's frame (Step 3): `rotation_anticlockwise` = `rot_ccw`, which the recorded right-hand video shows as clockwise; the
   column `recorded_right_hand_video_shows` says so per clip.
4. **Videos.** Per clip `render_video_ref.py TASK skills/data/video_<NAME>_<label> <clip>/preview.mp4 --recolor --size 360 --stride 2` and the
   overlay cut `ffmpeg -i align.mp4 -vf "trim=start_frame=A:end_frame=B,setpts=PTS-STARTPTS" -an -c:v libx264 -pix_fmt yuv420p <clip>/overlay.mp4`
   (`align.mp4` from Step 5). Look at the first and last preview frame of every clip: up = the hand ends nearer the plunger.
5. **Upload.** `hf upload jren313/wuji-pipette-dual-rgbd-retarget runs/dual_rgbd/hf_dataset . --repo-type dataset` (the login is the machine's
   stored HuggingFace token). Update the README's clip table and the `takes/` folder for the new take; re-copy `pipeline/` only when the code
   or this skill changed. Uploading is outward-facing: do it when the user asks, and never change the repo's visibility yourself.

## Step 8 - physically feasible references by MPPI (when asked)

Only when the user asks for a motion that holds in physics. The kinematic reference stays the deliverable of the retarget; its
commands played open loop do not carry the object (the tube leaves the hand within 2 to 4 s). This step plans a residual on the
finger commands by sampling MPC in the task scene, helped by a virtual spring on the object that is weakened to zero over four passes.
`references/pipeline.md` section 9 has the setup and everything that failed - read it before changing a cost.

```bash
systemd-run --user --unit=mppi-<NAME> --collect -p Nice=5 -p StandardOutput=file:$PWD/runs/dual_rgbd/<take>/mppi/production.log \
  -p StandardError=file:$PWD/runs/dual_rgbd/<take>/mppi/production.log \
  $PWD/skills/dual_rgbd/mppi_refs.sh $PWD/runs/dual_rgbd/<take> <NAME> to_fist1:late,early to_cap1:early,late ...
```

-> `skills/data/video_<NAME>_<label>_mppi_{ref,start,goal}.npz` (same format: `cmd` = the executed commands, relation / fingers /
contacts = what physics did), working files in `WORK/mppi/`. It uses all 32 threads; about 11 min per variant for a 7 s segment.

- **Order per label.** `late` first when the motion needs a loose grip early (a pivot in a pinch, a slide), `early` first when a grip
  has to be found that carries the object. The driver keeps the first variant that passes its acceptance test, else the better one.
  On the tube take `early` was kept on six of eight segments (all four fist -> cap pinch at the first try); for cap pinch -> fist
  `late` gave the two best results and the two failures, so leave both in the list.
- **Check** `mppi_table.py WORK`: held, end error a few mm / deg, fewer than two hand links on the object on a handful of steps at most.
  Then look at the video - juggling and stray fingers do not show in the tracking numbers:
  `render_video_ref.py TASK PREFIX OUT.mp4 --replay "WORK/mppi/<label>_open_rec.npz::OPEN LOOP" "WORK/mppi/<label>_rec.npz::MPPI" --cols --recolor --size 360 --stride 2 --title "..."`
  (`runs/dual_rgbd/20261211_231025_dual/render_mppi.sh` is the tube take's script; the viewer exporter takes both recordings in its 4th field, comma separated).
- **Report it as nominal.** The result is one command sequence for the nominal scene. Replayed open loop with friction, mass or
  finger gain changed by 10 to 50 % it loses the object in most runs (`<label>_robust.txt`). Say that with the numbers, and say that
  the roll about the axis of a round object is not held.

## The 50 mL tube and left-hand takes

First done on 12-12 with `perception/recordings/20261211_231025_dual` (49 s, a left hand regrasping the banded tube between a cap pinch
and a fist, four cycles) -> `skills/data/video_tube3_*`. These takes run on the **old path** (`DUAL_FAST` defaults to 0 for a round
object: `retarget.py`, no palm-plate term, no MuJoCo penetration term; the tube's distance is a formula, so it was never slow). Moving
them to `retarget2.py` is untested work, not a switch to flip. What is different from a pipette take:

**Which hand.** Decide it from the frames of both views before the run (thumb side against the palm / back of the hand; a second arm
resting at the image edge does not count) and pass `DUAL_HAND`. WiLoR's detector calls a clear left hand "right" on some frames (78 of
1094 ZED frames in that take); the wilor stage therefore follows the box that continues the track whatever its label, so the label
counts in `wilor_*.log` are no evidence for the side.

**The scene.** `skills/make_tube_task.py SRC_TASK NEW_TASK` made the tube task from the pipette task: same robot, the object body
`right_object` swapped for the tube of `assets/tube50` (frame: origin at the tip, +z toward the cap; cap fused on, empty, 13.3 g), the
plunger chain removed, `home_grip.npz` as seed state, `object.json` with the profile and the colour rule. `--fill-ml` adds liquid mass.

**Tracking.** The tube is found from both depth maps plus the blue of its cap. Two options in `object.json` matter when the scene
changes: `drop_static` ignores blue that does not move (the blue tube rack behind the hand pulled the cap 25 deg over in the first
test), `in_hand` keeps cap-coloured pixels inside the hand silhouette (the fingers hold the cap; without it the model slid 15-20 mm
along its axis). The stage takes ~2 min for 1500 frames (the SDF is analytic). Expect a noisier track than the pipette's: the wall is
clear, the RealSense depth on it has holes (axis p50 1.1 deg, position 2 mm per frame; up to ~5 mm off along the axis).

**Roll.** `roll_ring.py` unrolls the tube's surface per frame and matches it to a picture of the bands that it builds up over the take
(`references/pipeline.md` section 8 has the method and the two approaches that failed first). Judge it with `WORK/roll_kymo.jpg`: one
row per frame, the two band rings, roll-free | final. **In the "final" columns every stripe must be a straight vertical line** from top
to bottom of the picture; a stripe that bends or steps sideways is a roll error at those frames. The log's own numbers (contrast,
convergence) cannot show a wrong roll - a wrong but self-consistent result converges just as well. Also check two or three far-apart
frames by reading the stripe order off the raw image. The stripes of the band sheet repeat colours, so a direct match of two distant
frames can lock onto the wrong stripe; continuity through the take is what resolves it, and frames where no band is visible in either
view (listed in `roll_ring.log`) only carry the roll over.

**Checks.** Same report and overlays; there is no hook, so the outline only tells axis and position (cap outline on the blue cap, tip
on the tip). Numbers of the first tube take: cost p50 3.2, contact gap p95 <= 1.2 mm, penetration worst -1.4 mm, fingertips p50 6.7 mm,
wrist step p50 1.6 mm / max 9.1 mm.

**Segments.** `segment.py` still prints slide / rotation proposals, which mean little for a regrasp. Print the palm height on the tube
(`human_j[:, [0, 5, 9, 13, 17], 2].mean(1)` of `ret_dual.npz`, mm from the tip), the wrist speed in the object frame and the contact
count every ~12 frames, and cut where the grip is stable (speed under ~20 mm/s): cap pinch = palm ~160 mm with the fingertips at
105-110 mm, fist = palm ~45 mm. Labels used: `to_fist1..4`, `to_cap1..4`, `full`.

**References and videos.** `build_refs.sh` and the viewer steps are the same commands; pass the tube task to `render_video_ref.py`
(tube blue, cap orange). In a fist the thumb and index tips often lie on the other fingers, so a start with the thumb's middle link or
the palm (`right_wrist`) in the contact list instead of five fingertips is what the demonstration shows, not a retarget error - say so
when reporting it against the fingertip rule.

## How long it takes

**Fast path (default for the pipette since 12-15)**, measured from the recording on this workstation (i9-13900K, 32 threads, RTX 4080),
PROCS=24, the 12-11 band take (60 s, 1788 frames), ONiLAB model, `DUAL_BANDS=1`:

| stage | time |
|---|---|
| prep | 7 s |
| WiLoR (2 views) | 2 min 43 s |
| fuse | 30 s |
| track | 1 min 51 s |
| flip | 42 s |
| roll (band roll; 29 s without bands) | 2 min 2 s |
| retarget, 3 passes | 30 + 29 + 22 s |
| check | 17 s |
| **recording -> `ret_dual.npz`** | **9 min 33 s** |
| references (7 segments) | ~2.5 min |
| overlay video + page (Step 5) | ~2 min |

So about 14 min of compute from the recording to references and a page, with the grids already cached (+3 min on a new object model).
Its result matched the hand-checked one of the same take: pipette axis p50 0.4 deg, roll p50 1.0 / p95 7.9 deg, origin p50 0.5 mm;
retarget cost > 8 only on frames 0-33 (the start of the take, before the first segment; the same in the hand-checked run). Add the looking (15-20 min) - tell the user "about half an hour for a
1-minute take if nothing new breaks". A repair loop is cheap now: the three retarget passes on the whole take are ~80 s
(`retarget_fast.sh WORK`), a full re-track ~2 min.

**Old path** (`DUAL_FAST=0`, and what the tables below describe). Same workstation, PROCS=20, same take, 12-12, with the
fast solver settings `run.sh` uses; in brackets the same take with the old settings:

| stage | time |
|---|---|
| prep + WiLoR (2 views) + fuse | 4 min |
| track | 19 min (51) |
| flip + roll (band roll) | 7.5 min (8) |
| retarget, 3 passes | 23.5 min (44) |
| check | < 1 min |
| references (4 segments) + videos + viewer | ~15 min |

So ~55 min of unattended compute for the pipeline (was ~1 h 50 min), ~1 h 10 min to references and viewer, scaling about linearly
with the take's length (the chunks are spread over PROCS processes; ~1.8 GB RAM each; the first ~4 min of the track stage are the
chunks' initial pose searches). Add the looking: 15-20 min if everything passes, and one repair loop costs 10-30 min (a re-track of ~100
frames is ~10 min, `reret.sh` on a 20-frame window took ~6 min with the old settings). The figure to give the user on this path was
"about an hour and a half for a 1-minute take if nothing new breaks".

**With the ONiLAB pipette model (the default since 12-14) the same take takes about twice as long**, because its distance function has
102 convex pieces instead of 43 and the solvers spend ~80 % of their time in it: track 56 min, flip + roll 20 min, retarget 30.5 min -
about 1 h 55 min for the pipeline (measured 12-14, same take, `--from track`; "about two and a half hours for a 1-minute take"). The
table above is the old `_rp` model. The distance grid of the fast path is what removed this cost.

The tube take (49 s, 1477 frames): prep + WiLoR + fuse 2.7 min, track 1.9 min, roll 0.5 min, retarget 4.3 min, check 10 s, nine
references 2 min, their videos + the overlay video ~4 min - about a quarter of an hour of compute, because the tube's distance function
is a formula instead of 55 convex pieces.

MPPI references (Step 8): 0.45 s per 20 ms control step with 256 samples x 0.4 s, 4 passes: about 11 min per variant for a 7.5 s
segment, one or two variants per segment; the tube take's eight segments took about 2 h (ten chains: two segments needed the second variant).

More processes do not help much: 20 single-thread processes already run at about half their solo speed each (8 fast + 16 slow cores,
and the CPU sits at 95-98 C under this load), and 28 gave the same total throughput as 20 in a test on the old path. The fast path was
only measured with 24.
