"""Put a re-run frame window into the retarget chunk files of one pass.   splice_ret.py DIR NEW.npz
NEW.npz = retarget.py output for frames a:b; every DIR/ret_*.npz that holds some of those frames gets the new rows (the first original of
each chunk file is kept in DIR/bak/). Used by reret.sh."""
import sys, glob, shutil, numpy as np
from pathlib import Path
d = Path(sys.argv[1]); new = dict(np.load(sys.argv[2])); nf = new['frames']; keys = ('touch', 'press', 'touch_cost', 'press_cost', 'contact', 'human_j', 'human_v', 'tip_gap_mm', 'hand_shift', 'diag'); done = 0
for f in sorted(glob.glob(str(d/'ret_*.npz')), key=lambda f: int(f.split('_')[-1][:-4])):
    Z = dict(np.load(f)); m = np.isin(Z['frames'], nf)
    if not m.any(): continue
    (d/'bak').mkdir(exist_ok=True); b = d/'bak'/Path(f).name
    if not b.exists(): shutil.copy(f, b)
    src = np.searchsorted(nf, Z['frames'][m])
    for k in keys: Z[k][m] = new[k][src]
    np.savez_compressed(f, **Z); done += int(m.sum()); print(f'{f}: frames {int(Z["frames"][m][0])}..{int(Z["frames"][m][-1])} replaced')
assert done == len(nf), f'{len(nf)-done} of the new frames are in no chunk file'
