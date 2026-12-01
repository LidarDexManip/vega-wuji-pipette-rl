"""(12-01, user: "I think the reference should be cut to 10.74s not over 14s") Copy of a task with its reference cut at END_S (reference time).
In the take-4 reference, 10.6-10.8 s the thumb moves fast toward the plunger, 11-12.4 s the index finger re-seats and the pipette is lowered
~1.7 cm (press preparation), and 12.6-14.6 s is a static hold added by the builder: none of it belongs to the pick-up + regrasp-to-v15m task.

Cut: every per-frame array (first dim = the frame count) of reference.npz and wrist_targets.npz keeps frames with t <= END_S; the 400 Hz
ctrl_sim / sim_times keep sim_times <= END_S; scene, meshes and the rest are copied unchanged. task.json records the cut (window_ref_s,
pickup.hold_from_s clipped to the end). contact_ref and the valid starts are NOT copied: rebuild them next
(tracker/build_kin_contact_ref.py TASK, rl/audit_starts.py TASK).
   cut_task.py SRC_TASK DST_TASK END_S"""
import json, shutil, sys
from pathlib import Path
import numpy as np

src, dst, end_s = Path(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3])
if dst.exists(): sys.exit(f'{dst} exists')
shutil.copytree(src, dst, ignore=shutil.ignore_patterns('valid_starts*', 'audit*', 'contact_ref*'))
r = dict(np.load(src/'reference.npz', allow_pickle=True)); t = r['timestamps']; F = len(t); keep = t <= end_s+1e-9; nk = int(keep.sum())
assert keep[:nk].all(), 'timestamps not increasing'
out, cut = {}, []
for k, v in r.items():
    if v.ndim >= 1 and v.shape[0] == F: out[k] = v[:nk]; cut.append(k)
    else: out[k] = v
if 'sim_times' in r and r['sim_times'].ndim == 1:
    ks = r['sim_times'] <= end_s+1e-9; ns = int(ks.sum())
    for k in ('ctrl_sim', 'sim_times'): out[k] = r[k][:ns]
    cut += ['ctrl_sim (sim_times)']
np.savez(dst/'reference.npz', **out)
w = dict(np.load(src/'wrist_targets.npz', allow_pickle=True)) if (src/'wrist_targets.npz').exists() else None
if w is not None: np.savez(dst/'wrist_targets.npz', **{k: (v[:nk] if v.ndim >= 1 and v.shape[0] == F else v) for k, v in w.items()})
tj = json.loads((dst/'task.json').read_text())
tj['cut'] = {'from': str(src), 'end_s': end_s, 'frames': [F, nk], 'arrays_cut': cut,
             'note': 'reference cut at end_s (cut_task.py); contact_ref + valid starts rebuilt after the cut'}
tj['window_ref_s'] = [float(t[0]), float(t[nk-1])]
pk = tj.get('pickup')
if isinstance(pk, dict) and pk.get('hold_from_s') is not None and pk['hold_from_s'] > end_s: pk['hold_from_s'] = float(t[nk-1])
tj['mode'] = tj.get('mode', '')+f'; (12-01) reference cut at {end_s} s (tracker/cut_task.py)'
(dst/'task.json').write_text(json.dumps(tj, indent=1)+'\n')
print(f'{dst}: frames {F} -> {nk} (t {t[0]:.2f}..{t[nk-1]:.2f} s), sim rows {len(r["sim_times"])} -> {len(out["sim_times"])}, {len(cut)} arrays cut')
