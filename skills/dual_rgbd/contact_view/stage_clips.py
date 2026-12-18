"""stage_clips.py BASE_CLIPS.json OUT_DIR OUT_CLIPS.json take1=WORK [take2=WORK ...] [CLIP:frame_start=N ...]
Stages the current references of a clip list for make_site.py: copies skills/data/<reference_label>_{ref,start,goal}.npz to OUT_DIR/<clip>/, refreshes
the reference numbers from the ref's meta, and marks as 'bad' the video frames of the clip's window where the retarget (WORK/ret_dual.npz of the
clip's take) did not fit (touch cost > 8). CLIP:frame_start=N / frame_end=N changes a window (the reference must have been built with it)."""
import sys, json, shutil, numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]; base = json.load(open(sys.argv[1])); OUT = Path(sys.argv[2]); works = {}; edits = {}
for a in sys.argv[4:]:
    if ':' in a.split('=')[0]: c, kv = a.split(':', 1); k, v = kv.split('='); edits.setdefault(c, {})[k] = int(v)
    else: k, v = a.split('='); works[k] = Path(v)
RET = {t: np.load(w/'ret_dual.npz', allow_pickle=True) for t, w in works.items()}; out = []
for c in base:
    c = {k: c[k] for k in ('clip', 'category', 'recorded_right_hand_video_shows', 'take', 'recording', 'frame_start', 'frame_end', 'reference_label', 'tag', 'video') if k in c}; c.update(edits.get(c['clip'], {}))
    d = OUT/c['clip']; d.mkdir(parents=True, exist_ok=True)
    for s in ('ref', 'start', 'goal'): shutil.copyfile(ROOT/'skills/data'/f"{c['reference_label']}_{s}.npz", d/f'{s}.npz')
    m = json.loads(str(np.load(d/'ref.npz', allow_pickle=True)['meta'])); a, b = (int(x) for x in m['window'].split(':')) if isinstance(m['window'], str) else m['window'][:2]
    assert (a, b) == (c['frame_start'], c['frame_end']), (c['clip'], 'reference window', (a, b), 'clip list', (c['frame_start'], c['frame_end']))
    Z = RET[c['take']]; F = Z['frames']; k = (F >= a) & (F < b); bad = F[k][Z['touch_cost'][k] > 8.]; runs = []
    for f in bad.tolist():
        if runs and f == runs[-1][1]: runs[-1][1] = f+1
        else: runs.append([f, f+1])
    dg = Z['diag'][k]
    c.update(seconds=round((b-a)/30., 2), folder=str(d), bad=runs, ref_steps_50hz=int(m['frames']), ref_axial_mm=m['axial_mm'], ref_twist_deg=m['twist_end_deg'], ref_arm_ik_max_mm=m['wrist']['ik_max_mm'],
             ref_start_drift_mm=m['start']['drift_mm'], ref_start_drift_deg=m['start']['drift_deg'], ref_start_links_touching=' '.join(x.replace('right_', '').replace('_finger', '') for x in m['start']['contacts']),
             ret_cost_gt8_share=round(float((Z['touch_cost'][k] > 8).mean()), 3), ret_plate_lt1mm_share=round(float((dg[:, 11] < 1).mean()), 3), ret_plate_gap_p50_mm=round(float(np.median(dg[:, 11])), 2),
             **(dict(ret_mujoco_pen_p5_mm=round(float(np.percentile(dg[:, 12], 5)), 2), ret_mujoco_pen_min_mm=round(float(dg[:, 12].min()), 2)) if dg.shape[1] > 12 else {}))
    out.append(c); print('%-32s %4d:%-4d drift %4.1f mm %4.1f deg | retarget: cost > 8 %4.1f %%, plate < 1 mm %3.0f %%, piece penetration p5 %5.2f min %5.2f mm | bad %s' % (
        c['clip'], a, b, c['ref_start_drift_mm'], c['ref_start_drift_deg'], 100*c['ret_cost_gt8_share'], 100*c['ret_plate_lt1mm_share'], c.get('ret_mujoco_pen_p5_mm', 0), c.get('ret_mujoco_pen_min_mm', 0), runs))
json.dump(out, open(sys.argv[3], 'w'), indent=1)
