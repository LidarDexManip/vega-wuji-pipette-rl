"""(12-06) Figures for skills/skill_latent4.py runs (system python3: matplotlib + sklearn).
   python3 skills/plot_latent4.py out.png skills/runs/sl4_sup skills/runs/sl4_unsup
Row per run: the held-out takes' z projected LINEARLY (LDA fitted on the training takes' z, 2 of its 3 axes), one panel per skill with that
skill highlighted (faceted: four categorical hues cannot all be told apart under colour-vision deficiency); last column = confusion
matrix of the held-out windows (% of the true skill's windows). Second figure (<out>_timeline.png): for the first run, the probability of
the true skill along each held-out take."""
import sys, json
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA

INK, INK2, GRID, HI, LO = '#0b0b0b', '#52514e', '#e4e3df', '#2a78d6', '#c9c8c3'
out = Path(sys.argv[1]); runs = [Path(r) for r in sys.argv[2:]]
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': GRID, 'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2, 'figure.facecolor': '#fcfcfb',
                     'axes.facecolor': '#fcfcfb', 'text.color': INK})
fig, axs = plt.subplots(len(runs), 5, figsize=(19, 3.9*len(runs)), squeeze=False)
for r, run in enumerate(runs):
    A = np.load(run/'analysis.npz', allow_pickle=True); J = json.loads((run/'analysis.json').read_text()); kinds = list(A['kinds'])
    lda = LDA(n_components=3).fit(A['z_tr'], A['k_tr']); P = lda.transform(A['z_te']); k = A['k_te']
    cl = J['classification_heldout_takes']['with_wrist']; acc = cl.get('centre_acc', cl['knn5_acc']); how = 'nearest centre' if 'centre_acc' in cl else 'kNN-5'
    C = np.array(cl['centre_confusion(rows=true: %s)' % ','.join(kinds)] if 'centre_acc' in cl else cl['knn5_confusion'], float)
    rng = np.random.default_rng(0); o = rng.permutation(len(P))
    lim = np.percentile(P[:, :2], [.5, 99.5], axis=0); pad = .08*(lim[1]-lim[0]); lim = (lim[0]-pad, lim[1]+pad)
    for c, kd in enumerate(kinds):
        ax = axs[r, c]; me = k[o] == c
        ax.scatter(P[o][~me, 0], P[o][~me, 1], s=2, c=LO, lw=0, alpha=.35, rasterized=True)
        ax.scatter(P[o][me, 0], P[o][me, 1], s=2.5, c=HI, lw=0, alpha=.55, rasterized=True)
        ax.set_xlim(lim[0][0], lim[1][0]); ax.set_ylim(lim[0][1], lim[1][1]); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title('%s  (%d%% of its held-out windows correct)' % (kd, round(100*C[c, c]/C[c].sum())), fontsize=9, color=INK)
        if c == 0: ax.set_ylabel('%s\nLDA axis 2' % run.name, color=INK);
        ax.set_xlabel('LDA axis 1')
    ax = axs[r, 4]; Cp = 100*C/C.sum(1, keepdims=True)
    ax.imshow(Cp, cmap='Blues', vmin=0, vmax=100)
    for i in range(4):
        for j in range(4): ax.text(j, i, '%d' % round(Cp[i, j]), ha='center', va='center', color='white' if Cp[i, j] > 55 else INK, fontsize=9)
    ax.set_xticks(range(4)); ax.set_xticklabels(kinds); ax.set_yticks(range(4)); ax.set_yticklabels(kinds); ax.set_xlabel('assigned (%s)' % how); ax.set_ylabel('true skill')
    ax.set_title('held-out takes: %.1f%% correct' % (100*acc), fontsize=9)
fig.suptitle('Skill latent z (64-d) of 16-frame windows from held-out takes; blue = the panel\'s skill, grey = the other three', fontsize=10)
fig.tight_layout(); fig.savefig(out, dpi=110); print(out)

# timeline: probability of the true skill along each held-out take (first run, sup mode only)
run = runs[0]; A = np.load(run/'analysis.npz', allow_pickle=True)
if 'protos' in A.files and np.abs(A['protos']).sum() > 0:
    z, k, tk, t, Pm = A['z_te'], A['k_te'], A['take_te'], A['t_te'], A['protos']; kinds = list(A['kinds'])
    sw = json.loads((run/'analysis.json').read_text())['args'].get('within_sd', 1.)
    lg = -.5*((z[:, None]-Pm[None])**2).sum(-1)/sw**2; pr = np.exp(lg-lg.max(1, keepdims=True)); pr /= pr.sum(1, keepdims=True)
    takes = sorted(set(tk), key=lambda s: (kinds.index(s.rsplit('_', 1)[0]), int(s.rsplit('_', 1)[1])))
    fig, axs = plt.subplots(len(takes), 1, figsize=(13, .95*len(takes)), sharex=True)
    for ax, s in zip(axs, takes):
        m = tk == s; c = kinds.index(s.rsplit('_', 1)[0]); tt = t[m]; o = np.argsort(tt)
        ax.plot(tt[o], pr[m, c][o], color=HI, lw=1.); ax.set_ylim(-.05, 1.05); ax.set_yticks([0, 1]); ax.grid(axis='y', color=GRID, lw=.6)
        wrong = pr[m].argmax(1)[o] != c
        ax.set_ylabel(s, rotation=0, ha='right', va='center', fontsize=8)
        ax.text(1.005, .5, '%d%%' % round(100*(1-wrong.mean())), transform=ax.transAxes, va='center', fontsize=8, color=INK2)
        for sp in ('top', 'right'): ax.spines[sp].set_visible(False)
    axs[-1].set_xlabel('time in the take (s)'); axs[0].set_title('%s: probability of the true skill along each held-out take (right: share of windows assigned correctly)' % run.name, fontsize=9)
    fig.tight_layout(); p2 = out.with_name(out.stem+'_timeline.png'); fig.savefig(p2, dpi=100); print(p2)
