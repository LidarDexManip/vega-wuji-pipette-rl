"""Wrist camera mount from a deploy/hw/wrist_session.py recording with the hands held still (task: each hand open, a few seconds).

Same render-and-compare as deploy/wristcam_compare.py (robot-only scene, Wuji hand meshes, the student's trained wrist cameras), but at
the RECORDED finger angles (median 1 kHz feedback over the recording) and arm angles: per camera, the rotation (roll about the viewing
axis, pitch, yaw, about the trained camera's axes) and the offset in the wrist frame of the installed camera that best explains the
real near depth (< --near m), the simulated depth blanked below the D405's minimum range (--zmin) like the real one. Also: the share of the image the own hand covers (real vs simulated, trained and fitted mount), and the
share of the simulated hand's pixels the real camera returns no depth for (holes: gloves / dark fabric / too close).

  MUJOCO_GL=egl .venv-rl-head/bin/python -I deploy/wrist_mount_fit.py SESSION/mount_open.npz [--near 0.35] [--out DIR]
"""
import argparse, io, json, sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from deploy.wristcam_compare import Sim, cost, iou, resize_depth   # noqa: E402
from deploy import wristcam as WC                                  # noqa: E402

KNOWN = {'335122271104': 'left', '335122270560': 'right'}          # 11-16 assignment (re-checked below)


def load(path):
    z = np.load(path); meta = json.loads(str(z['meta'])); real = {}
    for c in meta['cameras']:
        sn = c['serial']; D = z[f'depth_{sn}'].astype(np.float32)*c['scale']
        Dm = np.nan_to_num(np.where((D > 0).sum(0) >= D.shape[0]//2, np.median(np.where(D > 0, D, np.nan), 0), 0.))
        col = None
        if f'colorjpg_{sn}' in z:
            from PIL import Image
            col = np.asarray(Image.open(io.BytesIO(z[f'colorjpg_{sn}'].tobytes())).convert('RGB'))
        real[sn] = {'full': Dm, 'frames': D, 'K': np.array(c['K']), 'color': col}
    hands = {s: np.nanmedian(z[f'{s}_fb_q'], 0) for s in ('left', 'right') if f'{s}_fb_q' in z and len(z[f'{s}_fb_q'])}
    return z, meta, real, hands


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('rec'); p.add_argument('--near', type=float, default=.35); p.add_argument('--out', default=None)
    p.add_argument('--zmin', type=float, default=.058, help='the D405 returns nothing nearer (measured 11-17: 5.7-5.9 cm): sim pixels nearer are blanked too')
    a = p.parse_args(); out = Path(a.out or str(Path(a.rec).with_suffix(''))+'_fit'); out.mkdir(parents=True, exist_ok=True)
    z, meta, real, hands = load(a.rec)
    print('arms', {s: np.round(q, 3).tolist() for s, q in meta['arms'].items()}, '\nfingers', {s: np.round(q, 2).tolist() for s, q in hands.items()}, flush=True)
    sim = Sim(meta['arms'], hands); _render = sim.render
    def blanked(*args, **kw):
        zz = _render(*args, **kw); zz[zz < a.zmin] = 0.; return zz
    sim.render = blanked
    K160 = WC.student_K(sim.W, sim.H)                                    # the sim camera at the fit resolution (same fovy as the student's)
    for R in real.values():                                             # through each mode's intrinsics: any D405 resolution / aspect
        R['small'] = WC.resample(R['full'], R['K'], w=sim.W, h=sim.H, K_dst=K160, min_valid=.3)
        R['cover'] = WC.resample(np.ones_like(R['full']), R['K'], w=sim.W, h=sim.H, K_dst=K160) > 0   # outside the real field of view: no evidence
    res = {}
    for sn, R in real.items():
        sim.render = (lambda cov: (lambda *aa, **kw: (lambda zz: np.where(cov, zz, 0.) if zz.shape == cov.shape else zz)(blanked(*aa, **kw))))(R['cover'])
        # which wrist / coarse roll (any roll), then pitch / yaw, then 6-DoF Nelder-Mead
        best = None
        for side in ('right', 'left'):
            for rl in range(-180, 180, 15):
                c = cost(R['small'], sim.render(side, (rl, 0, 0)), a.near)
                if best is None or c < best[0]: best = (c, side, rl)
        c0, side, rl = best
        if side != KNOWN.get(sn, side): print(f'  NOTE {sn}: best match {side}, 11-16 said {KNOWN[sn]}', flush=True)
        best = (c0, (rl, 0., 0.))
        for pt in range(-20, 21, 5):
            for yw in range(-20, 21, 5):
                for dr in (-10, -5, 0, 5, 10):
                    c = cost(R['small'], sim.render(side, (best[1][0]*0+rl+dr, pt, yw)), a.near)
                    if c < best[0]: best = (c, (rl+dr, float(pt), float(yw)))
        x0 = np.r_[best[1], 0., 0., 0.]
        f = lambda x: cost(R['small'], sim.render(side, x[:3], x[3:]*1e-3), a.near)
        rr = minimize(f, x0, method='Nelder-Mead', options=dict(initial_simplex=np.r_[[x0], x0+np.diag([4, 4, 4, 8, 8, 8])], maxiter=600, xatol=.2, fatol=1e-4))
        x = rr.x
        # sensitivity: cost increase for +-2 deg / +-5 mm about the optimum (how well each parameter is pinned)
        sens = {}
        for i, (nm, st) in enumerate(zip(('roll', 'pitch', 'yaw', 'x', 'y', 'z'), (2, 2, 2, 5, 5, 5))):
            e = np.zeros(6); e[i] = st; sens[nm] = float((f(x+e)+f(x-e))/2-rr.fun)
        zt = sim.render(side, W=640, H=480); zf = sim.render(side, x[:3], x[3:]*1e-3, W=640, H=480)
        nr = (R['full'] > 0) & (R['full'] < a.near); nt = (zt > 0) & (zt < a.near); nf = (zf > 0) & (zf < a.near)
        hole = float(np.mean(np.mean(R['frames'] <= 0, 0)[nf])) if nf.any() and nf.shape == R['frames'].shape[1:] else None    # per frame: sim-hand pixels the real camera leaves empty (640 x 480 only)
        res[sn] = {'wrist': side, 'roll_deg': float(x[0]), 'pitch_deg': float(x[1]), 'yaw_deg': float(x[2]), 'offset_wrist_mm': [float(v) for v in x[3:]],
                   'cost_trained': cost(R['small'], sim.render(side), a.near), 'cost_fitted': float(rr.fun),
                   'near_iou_trained': iou(R['small'], sim.render(side), a.near), 'near_iou_fitted': iou(R['small'], sim.render(side, x[:3], x[3:]*1e-3), a.near),
                   'cost_increase_for_2deg_5mm': sens,
                   'near_share_real': float(nr.mean()), 'near_share_sim_trained': float(nt.mean()), 'near_share_sim_fitted': float(nf.mean()),
                   'real_empty_on_sim_hand_pixels': hole}
        r_ = res[sn]
        print(f'{sn} {side} wrist: roll {x[0]:+.1f} pitch {x[1]:+.1f} yaw {x[2]:+.1f} deg, offset {np.round(x[3:], 1)} mm; near IoU trained {r_["near_iou_trained"]:.2f}'
              f' -> fitted {r_["near_iou_fitted"]:.2f}; near (<{a.near} m) share real {nr.mean():.1%}, sim trained {nt.mean():.1%}, sim fitted {nf.mean():.1%};'
              f' real empty on the sim hand {hole and round(100*hole)} %; sensitivity {({k: round(v, 3) for k, v in sens.items()})}', flush=True)
        R['zt'], R['zf'] = zt, zf
    (out/'fit.json').write_text(json.dumps({'rec': str(a.rec), 'arms': meta['arms'], 'fingers': {s: q.tolist() for s, q in hands.items()}, 'cameras': res}, indent=1))
    from PIL import Image, ImageDraw
    def turbo(x):
        x = np.clip(x, 0, 1); return (255*np.stack([np.clip(1.5-np.abs(4*x-3), 0, 1), np.clip(1.5-np.abs(4*x-2), 0, 1), np.clip(1.5-np.abs(4*x-1), 0, 1)], -1)).astype(np.uint8)
    def col(zz):
        im = turbo((zz-.05)/.55); far = (zz <= 0) | (zz > a.near); im[far] = (im[far]*.25).astype(np.uint8); im[zz <= 0] = 0; return im
    rows = []
    for sn in sorted(res, key=lambda s: res[s]['wrist']):
        R = real[sn]; r_ = res[sn]
        tiles = [R['color'] if R['color'] is not None else np.zeros((480, 640, 3), np.uint8), col(R['full']), col(R['zt']), col(R['zf'])]
        labels = [f'{sn} ({r_["wrist"]} wrist) real colour (raw)', f'real depth (bright < {a.near:.2f} m)', 'sim, TRAINED mount',
                  f'sim, fitted: roll {r_["roll_deg"]:+.0f} pitch {r_["pitch_deg"]:+.0f} yaw {r_["yaw_deg"]:+.0f} deg, {np.round(r_["offset_wrist_mm"]).astype(int).tolist()} mm']
        row = Image.fromarray(np.concatenate([np.asarray(Image.fromarray(np.asarray(t, np.uint8)).resize((640, 480))) for t in tiles], 1)); dr = ImageDraw.Draw(row)
        for i, t in enumerate(labels): dr.rectangle([i*640, 0, i*640+640, 15], fill=(0, 0, 0)); dr.text((i*640+4, 2), t, fill=(255, 255, 255))
        rows.append(np.asarray(row))
    Image.fromarray(np.concatenate(rows, 0)).save(out/'fit.png'); print('wrote', out, flush=True)


if __name__ == '__main__':
    main()
