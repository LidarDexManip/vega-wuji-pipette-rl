"""D405 stream resolution vs what the student sees of its own hand: open-hand recordings (deploy/hw/wrist_session.py `record`) at
different D405 modes, back to back, against the simulated student camera at the same finger angles.

Per camera and recording: the nearest valid depth (the sensor's minimum range), the student image (96 x 72, deploy/wristcam.resample
+ the student's 4.4 cm / 2 m clip): the share of it outside the real field of view, the share showing the own hand (depth < --hand m)
with depth, per frame; glove pixels without depth (black fabric segmented in the pixel-aligned D405 colour image).
Simulation: the student's wrist camera at the trained mount (and at the fitted one, --fit), rendered at 96 x 72 with the same clip.

  MUJOCO_GL=egl .venv-rl-head/bin/python -I deploy/wrist_res_compare.py REC_A.npz REC_B.npz [--fit FIT.json] [--out DIR]
"""
import argparse, io, json, sys
from pathlib import Path

import numpy as np
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'rl')]
from deploy import wristcam as WC                     # noqa: E402

SIDE = {'335122271104': 'left', '335122270560': 'right'}
RESET = {'left': [1.8209, 0, 0, -1.8208, 0, 0, 0], 'right': [-1.8209, 0, 0, -1.8208, 0, 0, 0]}


def glove_mask(col, med, scale):
    g = (col.max(-1) < 75) & ~(med > .30); g = ndimage.binary_opening(g, iterations=max(1, round(2*scale)))
    lab, n = ndimage.label(g); sz = ndimage.sum(g, lab, range(1, n+1)); return np.isin(lab, 1+np.nonzero(sz > 3000*scale**2)[0])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('recs', nargs='+'); p.add_argument('--fit', default=None); p.add_argument('--hand', type=float, default=.20); p.add_argument('--out', default=None)
    a = p.parse_args(); rows = []; pics = {}
    fit = json.loads(Path(a.fit).read_text())['cameras'] if a.fit else {}
    sim = None
    for f in a.recs:
        z = np.load(f); meta = json.loads(str(z['meta']))
        hands = {s: np.nanmedian(z[f'{s}_fb_q'], 0) for s in ('left', 'right')}
        if sim is None:
            from deploy.wristcam_compare import Sim
            arms = {s: (meta['arms'].get(s) or RESET[s]) for s in ('left', 'right')}
            sim = Sim(arms, hands); simz = {}
            for side in ('left', 'right'):
                zz = sim.render(side, W=96, H=72); simz[('trained', side)] = zz
                sn = [k for k, v in SIDE.items() if v == side][0]
                if sn in fit:
                    ft = fit[sn]; simz[('fitted', side)] = sim.render(side, (ft['roll_deg'], ft['pitch_deg'], ft['yaw_deg']), np.array(ft['offset_wrist_mm'])*1e-3, W=96, H=72)
            print(f'sim wrist camera fovy {sim.fovy:.1f} deg (student K: {np.degrees(2*np.arctan(36/WC.student_K()[1, 1])):.1f})', flush=True)
        for c in meta['cameras']:
            sn = c['serial']; side = SIDE[sn]; K = np.array(c['K']); w, h = c['size']
            D = z[f'depth_{sn}'].astype(np.float32)*c['scale']
            near = D[(D > 0) & (D < a.hand)]
            cover = WC.resample(np.ones((h, w), np.float32), K) > 0                          # student pixels inside the real image
            st = np.stack([WC.to_mm(WC.resample(x, K)) for x in D[::3]]).astype(np.float32)/1000.
            own = (st > 0) & (st < a.hand)
            r = {'rec': Path(f).stem, 'serial': sn, 'side': side, 'res': f'{w}x{h}', 'fx_px': float(K[0, 0]),
                 'min_depth_cm_p0.1_p1': (np.percentile(near, [.1, 1])*100).round(2).tolist() if near.size else None,
                 'student_outside_fov': float(1-cover.mean()), 'student_own_hand_with_depth': float(own.mean()),
                 'student_own_hand_rows_lost_top_bottom': int((~cover).all(1).sum())}
            if f'colorjpg_{sn}' in z:
                from PIL import Image
                col = np.asarray(Image.open(io.BytesIO(z[f'colorjpg_{sn}'].tobytes())).convert('RGB')).astype(int)
                med = np.nan_to_num(np.median(np.where(D > 0, D, np.nan), 0)); gm = glove_mask(col, med, w/640)
                gs = WC.resample(gm.astype(np.float32), K) > 0
                r['glove_share_student'] = float(gs.mean()); r['glove_no_depth_fullres'] = float(np.mean(D[:, gm] <= 0))
                r['glove_no_depth_student'] = float(np.mean(st[:, gs] == 0))
            rows.append(r); pics[(r['rec'], side)] = (np.median(np.where(st > 0, st, np.nan), 0), cover)
            print(json.dumps(r), flush=True)
    for (kind, side), zz in simz.items():
        zc = np.where((zz < WC.ZMIN) | (zz > WC.ZMAX), 0., zz); own = (zc > 0) & (zc < a.hand); raw = (zz > 0) & (zz < a.hand)
        r = {'rec': f'sim_{kind}', 'side': side, 'student_own_hand_with_depth': float(own.mean()), 'sim_own_hand_any_depth': float(raw.mean()),
             'sim_own_hand_nearer_than_5.7cm': float(np.mean(zz[raw] < .057)), 'sim_own_hand_nearer_than_3.5cm': float(np.mean(zz[raw] < .035)),
             'sim_own_hand_nearer_than_4.4cm_clip': float(np.mean(zz[raw] < WC.ZMIN))}
        rows.append(r); pics[(r['rec'], side)] = (np.where(zc > 0, zc, np.nan), np.ones_like(zc, bool)); print(json.dumps(r), flush=True)
    out = Path(a.out or Path(a.recs[0]).parent/'res_compare'); out.mkdir(parents=True, exist_ok=True); (out/'res_compare.json').write_text(json.dumps(rows, indent=1))
    np.savez(out/'student_images.npz', **{f'{k[0]}__{k[1]}': v[0] for k, v in pics.items()}, **{f'cover__{k[0]}__{k[1]}': v[1] for k, v in pics.items()})
    print('wrote', out)


if __name__ == '__main__':
    main()
