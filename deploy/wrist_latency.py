"""Wrist camera latency from a deploy/hw/wrist_session.py `wave` recording: the fingers of one hand flex in a sine while its wrist D405
watches them; the measured finger angles (1 kHz feedback, PC receive time) against what the depth images show (PC receive time).

Image signal: the near-pixel share (0 < z < --near m) in an 8 x 8 grid of cells per frame, reduced to its first principal component
(the finger motion; sign free). Joint signal: the mean measured angle of the waved joints. End-to-end latency = the delay of the image
signal behind the joint signal that maximises |correlation| (1 ms steps, joint signal interpolated at frame time - delay), i.e. from
the fingers being somewhere to the PC holding the frame that shows it (what a policy on the PC would see, minus the hand feedback's
own few ms). Breakdown from the frame headers (Jetson clock mapped to the PC's with the measured offset): device timestamp (librealsense
global time) -> Jetson arrival -> sent -> PC receive.

  python3 -I deploy/wrist_latency.py SESSION/wave_right_1hz.npz [...]      (numpy + matplotlib)
"""
import argparse, json
from pathlib import Path

import numpy as np

CAM = {'right': '335122270560', 'left': '335122271104'}


def analyse(path, near=.30, plot=None):
    z = np.load(path); meta = json.loads(str(z['meta'])); w = meta['wave']; side = w['side']; sn = CAM[side]
    cam = [c for c in meta['cameras'] if c['serial'] == sn][0]
    D = z[f'depth_{sn}'].astype(np.float32)*cam['scale']; tr = z[f'recv_mono_{sn}']; trw = z[f'recv_wall_{sn}']; hd = json.loads(str(z[f'hdr_{sn}']))
    tf = z[f'{side}_fb_t']; qf = z[f'{side}_fb_q'][:, w['joints']].mean(1)
    sel = (tr > w['t0']+.2) & (tr < w['t0']+w['T']-.2)                             # steady part of the wave
    g = 8; H, W = (D.shape[1]//g)*g, (D.shape[2]//g)*g; D = D[:, :H, :W]                  # any resolution (270 rows: crop to 264)
    nr = ((D > 0) & (D < near)).reshape(len(D), g, H//g, g, W//g).mean((2, 4)).reshape(len(D), -1)
    X = nr[sel]-nr[sel].mean(0); U, S, Vt = np.linalg.svd(X, full_matrices=False); img = X@Vt[0]
    t = tr[sel]; best = None; curve = []
    for L in range(-100, 401):
        j = np.interp(t-L*1e-3, tf, qf); c = np.corrcoef(j, img)[0, 1]; curve.append((L, c))
        if best is None or abs(c) > abs(best[1]): best = (L, c)
    curve = np.array(curve)
    # sub-ms: parabola through the peak of |corr|
    k = int(np.argmax(np.abs(curve[:, 1])))
    if 0 < k < len(curve)-1:
        y0, y1, y2 = np.abs(curve[k-1:k+2, 1]); dl = .5*(y0-y2)/(y0-2*y1+y2) if (y0-2*y1+y2) else 0.
    else: dl = 0.
    off = meta['clock']['offset_s']                                                # Jetson - PC
    tdev = np.array([h['t_dev_ms'] for h in hd])*1e-3-off; thost = np.array([h['t_host'] for h in hd])-off; tsend = np.array([h['t_send'] for h in hd])-off
    br = {'device_ts_to_jetson_arrival_ms': float(np.median(thost-tdev)*1e3), 'jetson_arrival_to_send_ms': float(np.median(tsend-thost)*1e3),
          'send_to_pc_receive_ms': float(np.median(trw-tsend)*1e3), 'device_ts_to_pc_receive_ms': float(np.median(trw-tdev)*1e3),
          'device_ts_to_pc_receive_p10_p90_ms': (np.percentile(trw-tdev, [10, 90])*1e3).round(1).tolist()}
    fps = float(1/np.median(np.diff(tr)))
    r = {'file': str(path), 'side': side, 'serial': sn, 'freq_hz': w['freq'], 'amp_rad': w['amp'], 'frames': int(sel.sum()), 'fps': fps,
         'end_to_end_latency_ms': float(best[0]+dl), 'corr': float(best[1]), 'pc1_share': float(S[0]**2/np.sum(S**2)), 'breakdown': br}
    if plot:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(13, 3.6))
        jn = (qf-qf.mean())/qf.std(); im = img*np.sign(best[1]); im = (im-im.mean())/im.std()
        m = (tf > t[0]) & (tf < t[-1])
        ax[0].plot(tf[m]-t[0], jn[m], lw=1, label='finger angle (measured)'); ax[0].plot(t-t[0], im, '.-', ms=3, lw=.8, label='wrist depth image (PC receive time)')
        ax[0].plot(t-t[0]-r['end_to_end_latency_ms']*1e-3, im, lw=.8, alpha=.6, label=f'image shifted back {r["end_to_end_latency_ms"]:.0f} ms')
        ax[0].set_xlabel('s'); ax[0].legend(fontsize=7, loc='upper right'); ax[0].set_title(f'{side} wrist D405, {w["freq"]:g} Hz finger wave, {fps:.0f} fps', fontsize=9)
        ax[1].plot(curve[:, 0], np.abs(curve[:, 1])); ax[1].axvline(r['end_to_end_latency_ms'], color='k', lw=.8); ax[1].set_xlabel('assumed latency (ms)'); ax[1].set_ylabel('|correlation|')
        fig.tight_layout(); fig.savefig(plot, dpi=110); plt.close(fig)
    return r


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); p.add_argument('recs', nargs='+'); p.add_argument('--near', type=float, default=.30)
    a = p.parse_args(); out = []
    for f in a.recs:
        r = analyse(f, a.near, plot=str(Path(f).with_suffix(''))+'_latency.png'); out.append(r); b = r['breakdown']
        print(f'{Path(f).name}: {r["side"]} {r["fps"]:.0f} fps, end-to-end {r["end_to_end_latency_ms"]:.0f} ms (corr {r["corr"]:+.2f}, PC1 {r["pc1_share"]:.0%}, {r["frames"]} frames); '
              f'device ts -> Jetson {b["device_ts_to_jetson_arrival_ms"]:.0f} ms -> sent +{b["jetson_arrival_to_send_ms"]:.0f} -> PC +{b["send_to_pc_receive_ms"]:.0f} '
              f'(device ts -> PC {b["device_ts_to_pc_receive_ms"]:.0f} ms, p10-p90 {b["device_ts_to_pc_receive_p10_p90_ms"]})', flush=True)
    Path(a.recs[0]).with_name('latency.json').write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
