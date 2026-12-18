"""(12-03) figure for a spectral_skills.py analysis: held-out z (PCA) by skill kind, eigenvalue spectrum (all rows / grip rows), and what the top
spectral directions do to the last predicted frame. Needs matplotlib (system python3).
   python3 skills/plot_analysis.py skills/runs/ss_v1 out.png"""
import json, sys
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt

run, out = Path(sys.argv[1]), sys.argv[2]
z = np.load(run/'analysis.npz', allow_pickle=True); rep = json.loads((run/'analysis.json').read_text())
KINDS = ['pickup', 'rotate', 'vertical', 'rack', 'twist']; COL = ['#2a6fdb', '#e8590c', '#2f9e44', '#ae3ec9', '#868e96']
fig, ax = plt.subplots(1, 3, figsize=(17, 5.2))
pcs, kd = z['pcs'], z['kind']
for i, k in enumerate(KINDS):
    s = kd == i; ax[0].scatter(pcs[s, 0], pcs[s, 1], s=3, alpha=.35, color=COL[i], label=f'{k} ({s.sum()})')
acc = rep['knn5_kind_acc']
ax[0].set_title('held-out skills z (PCA 1-2)\n5-NN kind accuracy %.0f %%' % (100*acc['all'])); ax[0].legend(markerscale=4, fontsize=8)
e = z['eig']; g = z['grip_eig']; n = np.arange(1, len(e)+1)
ax[1].plot(n, np.cumsum(e)/e.sum(), 'o-', label='all predicted rows'); ax[1].plot(n, np.cumsum(g)/g.sum(), 's-', label='grip rows (wrist in pipette frame)')
ax[1].set_xlabel('number of spectral directions'); ax[1].set_ylabel('cumulative response energy'); ax[1].set_ylim(0, 1.02); ax[1].grid(alpha=.3); ax[1].legend()
ax[1].set_title('response spectrum  C = mean J^T J')
D = rep['directions']; ks = sorted(D, key=int); cols = ['fingers_deg_rms', 'wrist_mm', 'grip_axial_mm', 'grip_radial_mm', 'pip_mm']
M = np.array([[D[k][c] for c in cols] for k in ks], float); Mn = M/np.maximum(M.max(0, keepdims=True), 1e-9)
ax[2].imshow(Mn, cmap='Blues', aspect='auto', vmin=0, vmax=1)
for i in range(M.shape[0]):
    for j in range(M.shape[1]): ax[2].text(j, i, '%.1f' % M[i, j], ha='center', va='center', fontsize=8)
ax[2].set_xticks(range(len(cols))); ax[2].set_xticklabels(['fingers\n(deg rms)', 'wrist\n(mm)', 'grip axial\n(mm)', 'grip radial\n(mm)', 'pipette\n(mm)'], fontsize=8)
ax[2].set_yticks(range(len(ks))); ax[2].set_yticklabels(['v%d  %s' % (int(k)+1, ','.join(x.replace('l_', '').replace('_finger', '')[:10] for x in D[k]['top_fingers'][:2])) for k in ks], fontsize=8)
ax[2].set_title('top directions: effect of a unit step\n(last predicted frame, RMS over contexts)')
fig.suptitle('spectral skills %s  (d=%d, H=%d, L=%d at 50 Hz)' % (run.name, rep['args']['d'], rep['args']['H'], rep['args']['L']))
fig.tight_layout(); fig.savefig(out, dpi=110); print('wrote', out)
