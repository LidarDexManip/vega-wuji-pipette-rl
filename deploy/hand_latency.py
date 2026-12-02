"""Finger command -> joint latency from a bridge RUN recording (deploy/hw/bridge.py --record DIR -> DIR/bridge-run-*.npz).

The recording has every finger target the bridge sent (100 Hz, PC clock, right after the send) and every hand feedback frame (~1 kHz per
hand, PC receive time + the hand's own timestamp). Per joint of one hand:
  delay       pure dead time: the shift d that best fits the measured angle with a first-order response to the command delayed by d
              (q' = (c(t - d) - q) / T, grid search over d and T; first-order lag T reported too); also the cross-correlation lag of the
              velocities (command vs measured), which folds dead time and lag into one number
  window      'free': from the RUN start to --free-until s (before the fingers touch anything); 'all': the whole run
Plus the chain before the hand: runner send -> bridge receive (UDP) -> the tick going out (the bridge plays the two 100 Hz ticks of a step
on its next loops), and the feedback frame interval and age.

  .venv-rl-head/bin/python -I deploy/hand_latency.py deploy/logs/bridge-run-*.npz [--side right] [--free-until 6.5] [--plot out.png]
"""
import argparse, sys
from pathlib import Path

import numpy as np

NAMES = ['thumb_cmc_flex', 'thumb_cmc_abd', 'thumb_mcp', 'thumb_ip']+[f'{f}_{j}' for f in ('index', 'middle', 'ring', 'pinky') for j in ('mcp_flex', 'mcp_abd', 'pip', 'dip')]
GRID = 1e-3   # s


def first_order(c, T, dt=GRID):
    """y' = (c - y) / T, y(0) = c(0), exact discretisation of a zero-order-hold input"""
    a = np.exp(-dt/T); y = np.empty_like(c); y[0] = c[0]
    for i in range(1, len(c)): y[i] = a*y[i-1]+(1-a)*c[i-1]
    return y


def fit_delay_lag(t, c, q, dmax=.12, Ts=(.002, .005, .01, .015, .02, .03, .04, .06, .08, .1, .15, .2)):
    """(d, T, rms) minimising |q - first_order(c(t - d), T)| (q also allowed a constant offset: encoder / friction bias)"""
    best = (np.nan, np.nan, np.inf); n = int(round(dmax/GRID))
    for T in Ts:
        y0 = first_order(c, T)
        for k in range(0, n+1):
            y = np.r_[np.repeat(y0[0], k), y0[:len(y0)-k]] if k else y0
            e = q-y; e = e-np.median(e); r = float(np.sqrt(np.mean(e**2)))
            if r < best[2]: best = (k*GRID, T, r)
    return best


def xcorr_lag(c, q, dmax=.2):
    """lag (s) maximising the correlation of the velocities (measured after command)"""
    dc, dq = np.diff(c), np.diff(q); n = int(round(dmax/GRID)); best = (0., -np.inf)
    for k in range(0, n+1):
        a, b = dc[:len(dc)-k] if k else dc, dq[k:]
        den = np.linalg.norm(a)*np.linalg.norm(b)
        if den > 0:
            r = float(a@b/den)
            if r > best[1]: best = (k*GRID, r)
    return best


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('rec'); p.add_argument('--side', default='right', choices=('left', 'right')); p.add_argument('--free-until', type=float, default=6.5)
    p.add_argument('--min-travel', type=float, default=.1, help='rad of command travel in a window for a joint to be fitted there')
    p.add_argument('--plot', default=None); a = p.parse_args()
    z = np.load(a.rec); si = 0 if a.side == 'left' else 1; t0 = float(z['t_run'])
    ct = z['cmd_t']-t0; C = z['cmd_hand'][:, 20*si:20*si+20]
    m = z['fb_side'] == si; ft = z['fb_t'][m]-t0; Q = z['fb_q'][m]; hus = z['fb_hand_us'][m]
    print(f'{a.rec}: RUN {ct[-1]:.2f} s; {len(ct)} commands ({len(ct)/ct[-1]:.0f} Hz); {a.side} hand {len(ft)} feedback frames ({len(ft)/(ft[-1]-ft[0]):.0f} Hz)')
    # ---- the chain before the hand
    if len(z['tick_recv_t']):
        udp = (z['tick_recv_t']-z['tick_sent_t'])*1e3
        new = z['cmd_new'].astype(bool); tn = z['cmd_t'][new]; tr = z['tick_recv_t']
        first = np.array([tn[np.searchsorted(tn, x)]-x for x in tr if np.searchsorted(tn, x) < len(tn)])*1e3
        print(f'runner send -> bridge receive (UDP): p50 {np.median(udp):.2f} ms, p99 {np.percentile(udp, 99):.2f}, max {udp.max():.2f}')
        print(f'bridge receive -> first tick of the step sent: p50 {np.median(first):.1f} ms, p99 {np.percentile(first, 99):.1f} (the second tick goes 10 ms later)')
    dft = np.diff(ft)*1e3; dh = np.diff(hus)/1e3 if (hus > 0).all() else None
    print(f'feedback frames: interval p50 {np.median(dft):.2f} ms, p99 {np.percentile(dft, 99):.2f}, max {dft.max():.1f}'
          + (f'; hand clock interval p50 {np.median(dh):.2f} ms, PC-receive jitter vs hand clock (p99 - p1) '
             f'{np.percentile((ft-hus/1e6)-np.median(ft-hus/1e6), 99)*1e3-np.percentile((ft-hus/1e6)-np.median(ft-hus/1e6), 1)*1e3:.2f} ms' if dh is not None else ''))
    # ---- per joint: command (zero-order hold of what the bridge sent) vs measured, on a 1 ms grid
    tg = np.arange(max(ct[0], ft[0]), min(ct[-1], ft[-1]), GRID)
    Cg = C[np.clip(np.searchsorted(ct, tg, side='right')-1, 0, len(ct)-1)]
    Qg = np.stack([np.interp(tg, ft, Q[:, j]) for j in range(20)], 1)
    rows = []
    for wname, sel in (('free', tg < a.free_until), ('all', np.ones_like(tg, bool))):
        print(f'\n[{wname}: {tg[sel][0]:.1f}-{tg[sel][-1]:.1f} s]  joint            travel   delay   lag T   fit rms   xcorr lag (r)   |cmd - q| p50 / p95')
        for j in range(20):
            c, q = Cg[sel, j], Qg[sel, j]; tr = float(np.ptp(c))
            if tr < a.min_travel: continue
            d, T, r = fit_delay_lag(tg[sel], c, q); xl, xr = xcorr_lag(c, q); e = np.abs(c-q)
            rows.append((wname, NAMES[j], tr, d, T, r, xl, xr))
            print(f'   {NAMES[j]:18s} {tr:6.2f}  {d*1e3:5.0f} ms {T*1e3:5.0f} ms  {r:.3f} rad   {xl*1e3:5.0f} ms ({xr:.2f})   {np.median(e):.3f} / {np.percentile(e, 95):.3f}')
    for wname in ('free', 'all'):
        R = [x for x in rows if x[0] == wname]
        if R: print(f'{wname}: median over {len(R)} joints: delay {np.median([x[3] for x in R])*1e3:.0f} ms, lag T {np.median([x[4] for x in R])*1e3:.0f} ms, '
                    f'velocity xcorr lag {np.median([x[6] for x in R])*1e3:.0f} ms')
    if a.plot: plot(a, tg, Cg, Qg, rows)


def plot(a, tg, Cg, Qg, rows):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    BLUE, ORANGE, INK, INK2, GRIDC, SURF = '#2a78d6', '#eb6834', '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'
    moved = [n for (w, n, *_r) in rows if w == 'all']
    pick = [n for n in ('thumb_cmc_flex', 'thumb_mcp', 'index_mcp_flex', 'middle_mcp_flex', 'ring_mcp_flex', 'index_pip') if n in moved][:6]
    fit = {n: (d, T) for (w, n, tr, d, T, *_r) in rows if w == 'free'}
    fig, axs = plt.subplots(len(pick), 2, figsize=(13, 2.0*len(pick)+.8), gridspec_kw={'width_ratios': [3, 1]}, facecolor=SURF)
    axs = np.atleast_2d(axs)
    # zoom: the 1 s with the fastest command change before contact
    free = tg < a.free_until
    for i, n in enumerate(pick):
        j = NAMES.index(n)
        for k, ax in enumerate(axs[i]):
            ax.set_facecolor(SURF)
            if k == 1:
                v = np.abs(np.gradient(Cg[:, j]))*free; c0 = tg[int(np.argmax(v))]; s = (tg > c0-.25) & (tg < c0+.45)
            else: s = np.ones_like(tg, bool)
            ax.plot(tg[s], Cg[s, j], color=BLUE, lw=2 if k else 1.5, label='command (sent by the bridge)', drawstyle='steps-post')
            ax.plot(tg[s], Qg[s, j], color=ORANGE, lw=2 if k else 1.5, label='measured joint angle')
            ax.grid(True, color=GRIDC, lw=.8); ax.tick_params(colors=INK2, labelsize=8)
            for sp in ax.spines.values(): sp.set_color(GRIDC)
            if k == 0:
                ax.set_ylabel(f'{a.side} {n}\n(rad)', color=INK, fontsize=9)
                if a.free_until: ax.axvline(a.free_until, color=INK2, lw=.8, ls=':')
            else:
                d, T = fit.get(n, (np.nan, np.nan)); ax.set_title(f'zoom: delay {d*1e3:.0f} ms, lag {T*1e3:.0f} ms', color=INK2, fontsize=8, loc='left')
    axs[-1, 0].set_xlabel('time since RUN start (s)', color=INK2, fontsize=9); axs[-1, 1].set_xlabel('s', color=INK2, fontsize=9)
    axs[0, 0].legend(loc='upper left', fontsize=8, frameon=False, ncol=2, labelcolor=INK)
    axs[0, 0].set_title(f'{a.side} hand: finger command vs measured angle ({Path(a.rec).name}); dotted line = end of the free-motion window',
                        color=INK, fontsize=10, loc='left')
    fig.tight_layout(); fig.savefig(a.plot, dpi=110, facecolor=SURF); print('plot', a.plot)


if __name__ == '__main__':
    sys.exit(main())
