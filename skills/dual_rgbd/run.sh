#!/bin/bash
# One dual RealSense + ZED recording -> Wuji glove hand + object retarget (the automatic part of the pipeline). The object is the pipette unless
# DUAL_TASK names another object's task scene (the 50 mL tube: tasks/task_p01L4vtecG_left_take4_tube50, made by skills/make_tube_task.py).
#   skills/dual_rgbd/run.sh REC [WORK] [--from STAGE] [--to STAGE]
# REC  = a perception/dual_cam_rec.py recording folder; WORK (default runs/dual_rgbd/<REC name>) gets every intermediate and output.
# Stages, in order; a stage is skipped when its output exists (delete the output to redo it and everything after it):
#   prep   extr.npz, frames/        cameras from the ChArUco board in the recording, depth correction, colour frames, corrupted frames (bad_frames.json)
#   wilor  wilor_{rs,zed}.npz       WiLoR hand per frame and view (conda env wilor, GPU)
#   fuse   hand_world.npz           one hand in the world from both views' 2D joints + both depth maps
#   track  pip_track.npz            pipette 6D pose from both depth maps + colour (chunks, forward + backward, Viterbi merge)
#   flip   pip_flip.npz             180 deg roll errors fixed with a learned appearance model (pipette; a round object: copied)
#   roll   pip_world.npz            roll re-estimated from the top region, windowed +-60 deg around pip_flip   = FINAL object track
#                                   (round object: the roll is not visible in the shape: left roll-free, or from the colour bands with DUAL_BANDS=1)
#   ret1   ret1.npz                 object-aware Wuji retarget, pass 1
#   ret2   ret2.npz                 pass 2: wrist follows the human palm (wrist_prior.npz)
#   ret3   ret_dual.npz             pass 3: smoothed-finger prior, press pass tied to touch                    = FINAL retarget
#   check  check/                   numbers (check/report.txt), overlays, proposed segments (segments.json)
# Environment: PROCS (parallel chunks, default 20), MINCH (shortest chunk in frames, default 80), PY, WILOR_PY.
#              DUAL_TASK (the task scene whose right_object is the recorded object; default the pipette task) and DUAL_HAND (the recorded human hand,
#              right (default) or left; the robot hand is a left hand: a right-hand take is mirrored onto it, a left-hand take is not). Both are
#              written to WORK/take.json on the first run and read from there by every later script, so set them once.
#              DUAL_BANDS=1 (the pipette carries the printed colour bands: band roll), DUAL_BLUE_RS / DUAL_BLUE_ZED ("lo,hi,sat,val" hue rule of the blue parts).
#              DUAL_ANY_TILT=1 (the pipette turns over during the take, tip up: no upright prior in the tracker; also kept in take.json).
#              DUAL_TRACK_OPTS / DUAL_RET_OPTS (extra track_pip2.py / retarget.py options; defaults below = the fast solver settings).
#              DUAL_FAST (1 = grid distance + retarget2.py, default for the pipette; 0 = the old tracker distance and retarget.py), RET_PALM (palm options of the fast retarget).
# Long: start it as its own systemd user unit (a VS Code restart kills everything in its cgroup):
#   systemd-run --user --unit=dualrt-NAME --collect -p StandardOutput=file:/abs/run.out -p StandardError=file:/abs/run.out skills/dual_rgbd/run.sh REC
set -u
C="$(cd "$(dirname "$0")" && pwd)"; ROOT="$(cd "$C/../.." && pwd)"
[ $# -ge 1 ] || { sed -n 2,20p "$0"; exit 2; }
REC="$(realpath "$1")"; shift; WORK=""; FROM=prep; TO=check
while [ $# -gt 0 ]; do case "$1" in --from) FROM="$2"; shift 2;; --to) TO="$2"; shift 2;; *) WORK="$1"; shift;; esac; done
[ -n "$WORK" ] || WORK="$ROOT/runs/dual_rgbd/$(basename "$REC")"
mkdir -p "$WORK"; WORK="$(realpath "$WORK")"; cd "$WORK" || exit 1
PY="${PY:-$ROOT/.venv-rl-head/bin/python}"; WILOR_PY="${WILOR_PY:-$HOME/miniconda3/envs/wilor/bin/python}"; PROCS="${PROCS:-20}"
export DUAL_REC="$REC" DUAL_WORK="$WORK" MUJOCO_GL=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
STAGES="prep wilor fuse track flip roll ret1 ret2 ret3 check"
case " $STAGES " in *" $FROM "*) ;; *) echo "unknown stage $FROM"; exit 2;; esac; case " $STAGES " in *" $TO "*) ;; *) echo "unknown stage $TO"; exit 2;; esac
log() { echo "[$(date +%T)] $*" | tee -a run.log; }
die() { log "FAILED: $*"; exit 1; }
N=$(($(wc -l < "$REC/rs_frames.csv")-1)); MINCH="${MINCH:-80}"; 
# Solver settings (12-12): looser stopping rule (ftol = xtol 1e-4 instead of scipy's 1e-8) in the tracker and the retarget, and a full tracker
# re-init only when every other candidate is above 2x the recent score. On the 12-11 band take: track 51 -> 19 min with the same glitch frames,
# retarget solves 57 % of the time with the same result (wrist within 0.09 mm). The old behaviour: DUAL_TRACK_OPTS="--tol 1e-8 --reinit 1.35" DUAL_RET_OPTS="--tol 1e-8".
TRACK_OPTS="${DUAL_TRACK_OPTS:---tol 1e-4 --reinit 2.0}"; RET_OPTS="${DUAL_RET_OPTS:---tol 1e-4}"
# take.json: the take's object scene, recorded hand, colour bands. Written once; a later run with a different DUAL_TASK / DUAL_HAND stops, because
# the outputs already in WORK were made with the first values.
if [ ! -f take.json ]; then printf '{"task": "%s", "hand": "%s", "bands": %s, "any_tilt": %s}\n' "${DUAL_TASK:-tasks/task_p01L4vtecG_left_take4_onilab}" "${DUAL_HAND:-right}" "${DUAL_BANDS:-0}" "${DUAL_ANY_TILT:-0}" > take.json; fi
tk() { "$PY" -c "import json,sys; print(json.load(open('take.json'))[sys.argv[1]])" "$1"; }
[ -z "${DUAL_TASK:-}" ] || [ "$DUAL_TASK" = "$(tk task)" ] || { echo "take.json says task $(tk task), DUAL_TASK says $DUAL_TASK: use a new WORK folder or delete take.json and every output"; exit 2; }
[ -z "${DUAL_HAND:-}" ] || [ "$DUAL_HAND" = "$(tk hand)" ] || { echo "take.json says hand $(tk hand), DUAL_HAND says $DUAL_HAND: use a new WORK folder or delete take.json and every output"; exit 2; }
HAND="$(tk hand)"; BANDS="${DUAL_BANDS:-$(tk bands)}"; export DUAL_TASK="$(tk task)" DUAL_HAND="$HAND"
SYM=$("$PY" -c "import sys; sys.path.insert(0, '$C'); import pip_model as pm; print(int(pm.SYM), pm.NAME)") || { echo "cannot load the object model of $DUAL_TASK"; exit 2; }
OBJ="${SYM#* }"; SYM="${SYM%% *}"
# (12-15) Fast path, the default for the pipette models (DUAL_FAST=0 = the old one; a round object such as the tube defaults to the old one, retarget2.py
# was not run on it): the object distance comes from a cached 0.5 mm grid instead of the minimum over the convex pieces (tracker, flip, roll:
# DUAL_SDF_GRID=1), and the three retarget passes run retarget2.py (grid distance, analytic Jacobian, piece-against-piece penetration, palm plate on
# the surface in every frame = RET_PALM; RET_PALM=" " switches the palm term off). Take 1 (1650 frames, 20 chunks): track 25 min 27 s -> 1 min 35 s
# with the same track (axis 0.2 deg / body centre 0.4 mm apart at the median), three retarget passes 43 min -> 72 s.
FAST="${DUAL_FAST:-$((1-SYM))}"; RET_PY="$C/retarget.py"
if [ "$FAST" = 1 ]; then export DUAL_SDF_GRID=1; RET_PY="$C/retarget2.py"; RET_OPTS="${DUAL_RET_OPTS:-} ${RET_PALM---w-ptouch 600 --palm-part plate --palm-always}"; fi
grid() { [ "$FAST" = 1 ] || return 0   # both grids are built once per object model (~1.5 min each), then read from runs/dual_rgbd/_cache by every process
  "$PY" -c "import sys; sys.path.insert(0, '$C'); import pip_model as pm; pm.make_sdf_grid(skip_nozzle=True); pm.make_sdf_grid()" > grid.log 2>&1 || die "distance grid (grid.log)"; }
# chunks of >= MINCH frames: every tracker chunk starts from its own single-frame init, and with short chunks (14 frames in a test) a bad init is
# never corrected - the merged track then has 10-15 deg tilt errors. The 12-11 take ran with 83-frame chunks.
NCH=$((N/MINCH)); [ $NCH -lt 1 ] && NCH=1; [ $NCH -gt $PROCS ] && NCH=$PROCS; CH=$(((N+NCH-1)/NCH)); NCH=$(((N+CH-1)/CH))
log "recording $REC | work $WORK | $N frames, $NCH chunks of $CH | stages $FROM..$TO | object $OBJ ($DUAL_TASK), $HAND hand, bands $BANDS"

# chunks NAME OVERLAP CMD...   runs CMD OUT.npz --frames s:e for every chunk in parallel -> NAME/NAME_s.npz (skips finished chunks)
chunks() {
  local name=$1 ov=$2; shift 2; mkdir -p "$name"
  for s in $(seq 0 $CH $((N-1))); do e=$((s+CH+ov)); [ $e -gt $N ] && e=$N
    [ -f "$name/${name}_$s.npz" ] || "$@" "$name/${name}_$s.npz" --frames $s:$e > "$name/${name}_$s.log" 2>&1 &
  done; wait
  local n=$(ls "$name"/${name}_*.npz 2>/dev/null | wc -l)
  [ "$n" -eq "$NCH" ] || { grep -l Traceback "$name"/*.log 2>/dev/null | head -n 3; die "$name: $n/$NCH chunks (see $WORK/$name/*.log)"; }
}
retpass() {   # retpass DIR OUT.npz WARM [extra retarget.py arguments]
  local dir=$1 out=$2 warm=$3; shift 3; mkdir -p "$dir"
  for s in $(seq 0 $CH $((N-1))); do e=$((s+CH)); [ $e -gt $N ] && e=$N
    [ -f "$dir/ret_$s.npz" ] || "$PY" "$RET_PY" hand_world.npz pip_world.npz "$dir/ret_$s.npz" --frames $s:$e --warm $warm "$@" $RET_OPTS > "$dir/ret_$s.log" 2>&1 &
  done; wait
  local n=$(ls "$dir"/ret_*.npz 2>/dev/null | wc -l)
  [ "$n" -eq "$NCH" ] || { grep -l Traceback "$dir"/*.log 2>/dev/null | head -n 3; die "$dir: $n/$NCH chunks (see $WORK/$dir/*.log)"; }
  "$PY" "$C/merge_ret.py" "$dir/ret_*.npz" "$out" > "${out%.npz}_merge.log" 2>&1 || die "merge $out"
}

stage_prep()  { [ -f extr.npz ] && [ -d frames/zed ] || "$PY" "$C/prep.py" "$REC" "$WORK" 2>&1 | grep -v "QFont\|Qt no" > prep.log; [ -f extr.npz ] || die "prep (prep.log)"
  [ -f bad_frames.json ] || "$PY" "$C/bad_frames.py" "$REC" "$WORK" 2>&1 | tee -a prep.log | sed 's/^/  /' | tee -a run.log; [ -f bad_frames.json ] || die "bad_frames"; }   # corrupted ZED frames are skipped from here on (dual.py)
stage_wilor() {
  [ -x "$WILOR_PY" ] || die "WiLoR python not found: $WILOR_PY (conda env wilor; WiLoR checkout in ~/Projects/WiLoR)"
  for c in rs zed; do [ -f wilor_$c.npz ] || "$WILOR_PY" "$C/run_wilor.py" "$WORK/frames/$c" "$WORK/wilor_$c.npz" --hand "$HAND" > wilor_$c.log 2>&1; [ -f wilor_$c.npz ] || die "wilor $c (wilor_$c.log)"; tail -n 1 wilor_$c.log | sed 's/.*ok frames/  '$c': hand found in/' | tee -a run.log; done
  "$PY" "$C/fix_wilor.py" "$WORK" | tee -a run.log; }   # detections that hop to another arm for a few frames -> neighbours
stage_fuse()  { [ -f hand_world.npz ] && return; chunks fuse 0 "$PY" "$C/fuse_hand.py" --warm 15; "$PY" "$C/merge_hand.py" 'fuse/fuse_*.npz' hand_world.npz > fuse_merge.log 2>&1 || die "merge_hand (fuse_merge.log)"; }
stage_track() { [ -f pip_track.npz ] && return; grid; chunks track 6 "$PY" "$C/track_pip2.py" hand_world.npz $TRACK_OPTS; "$PY" "$C/merge_pip2.py" 'track/track_*.npz' pip_track.npz > track_merge.log 2>&1 || die "merge_pip2 (track_merge.log)"; }
stage_flip()  { [ -f pip_flip.npz ] && return; if [ "$SYM" = 1 ]; then cp pip_track.npz pip_flip.npz; return; fi   # a round object has no 180 deg twin
  grid; "$PY" "$C/flipfix.py" pip_track.npz pip_flip.npz --procs $PROCS > flip.log 2>&1 || die "flipfix (flip.log)"; }
stage_roll()  { [ -f pip_world.npz ] && return; grid
  if [ "$SYM" = 1 ]; then   # round object: no roll in the shape. Bands / print on it: roll from the surface colours (roll_ring.py); none: the roll-free track
    if [ "$BANDS" = 1 ]; then "$PY" "$C/roll_ring.py" pip_flip.npz:x_raw pip_world.npz --kymo roll_kymo.jpg --procs $PROCS > roll_ring.log 2>&1 || die "roll_ring (roll_ring.log)"; grep -v "^wrote" roll_ring.log | tee -a run.log
    else cp pip_flip.npz pip_world.npz; fi; return; fi
  if [ "$BANDS" = 1 ]; then   # colour bands on the pipette: depth + learned band colour, open window (roll_bands.sh)
    PY="$PY" PROCS=$PROCS "$C/roll_bands.sh" 3 > roll_bands.log 2>&1 || die "roll_bands (roll_bands.log, roll.log, col*.log)"; tee -a run.log < roll_bands.txt; return; fi
  "$PY" "$C/roll_hmm.py" pip_flip.npz roll_free.npz --key x_raw --evidence roll_ev.npz --procs $PROCS > roll.log 2>&1 || die "roll_hmm (roll.log)"
  "$PY" "$C/roll_vit.py" roll_ev.npz pip_flip.npz:x_raw pip_world.npz --win 60 --w 5 --sigma 2.5 --huber 6 >> roll.log 2>&1 || die "roll_vit (roll.log)"; }
stage_ret1()  { [ -f ret1.npz ] && return; grid; retpass ret1 ret1.npz 10; }
stage_ret2()  { [ -f ret2.npz ] && return; "$PY" "$C/make_wrist_prior.py" ret1.npz wrist_prior.npz > priors.log 2>&1 || die "make_wrist_prior (priors.log)"; retpass ret2 ret2.npz 5 --wrist-prior wrist_prior.npz --w-wr 1.0; }
stage_ret3()  { [ -f ret_dual.npz ] && return
  "$PY" "$C/make_finger_prior.py" ret1.npz ret2.npz wrist_prior.npz finger_prior.npz >> priors.log 2>&1 || die "make_finger_prior (priors.log)"
  "$PY" -c "import numpy as np; W = dict(np.load('wrist_prior.npz')); W['q'] = np.load('finger_prior.npz')['q']; np.savez_compressed('wrist_prior3.npz', **W)" || die "wrist_prior3"   # the wrist prior file also carries the init fingers
  retpass ret3 ret_dual.npz 3 --wrist-prior wrist_prior3.npz --w-wr 1.0 --finger-prior finger_prior.npz --w-q 5; }
stage_check() { mkdir -p check; "$PY" "$C/check.py" "$WORK" > check/report.txt 2>&1 || die "check (check/report.txt)"; "$PY" "$C/segment.py" ret_dual.npz pip_world.npz segments.json >> check/report.txt 2>&1 || die "segment"; cat check/report.txt; }

go=0
for st in $STAGES; do
  [ "$st" = "$FROM" ] && go=1
  if [ $go -eq 1 ]; then t0=$(date +%s); log "stage $st"; stage_$st; dt=$(($(date +%s)-t0)); log "stage $st done in $((dt/60)) min $((dt%60)) s"; echo "$st $dt" >> timing.txt; fi
  [ "$st" = "$TO" ] && break
done
log "ALL DONE ($FROM..$TO)"
