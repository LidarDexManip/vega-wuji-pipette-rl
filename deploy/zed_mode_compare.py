"""Head ZED depth modes on the same scene (a pipette lying on the table): how well each mode's depth measures the pipette, against
the outline + table-plane estimate (deploy/pipette_on_table.py), with one camera pose for all captures (the reference zed_calib report;
the neck must stay within --max-neck-dev of it) and each capture's own intrinsics (SVGA or HD1200 factory calibration, by image size).

Per capture: valid depth on the pipette (all / shaft = the thin end, more than 4 cm from the centre toward the tip), median height of the
shaft's depth points above the table (a lying 6 mm shaft: ~0.5 cm), the depth-only centre's gap to the outline centre and its length,
the body's depth-vs-outline centroid gap, the table plane residual. Plus a side-view figure: depth height along the pipette per mode.

  MUJOCO_GL=egl .venv-rl-head/bin/python -I deploy/zed_mode_compare.py --ref REF_calib/report.json CAP.npz [...] --out DIR
"""
import argparse, json, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'perception')]
from deploy.pipette_on_table import points, plane_fit, find_pipette, pca2   # noqa: E402

CALIB = {(960, 600): ROOT/'deploy/calib/head_zed_SN55808760.json', (1920, 1200): ROOT/'deploy/calib/head_zed_SN55808760_HD1200.json'}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--ref', required=True); p.add_argument('caps', nargs='+'); p.add_argument('--out', required=True)
    p.add_argument('--max-neck-dev', type=float, default=.006); p.add_argument('--near-xy', type=float, nargs=2, default=None, help='pick the pipette blob nearest this (x, y)'); p.add_argument('--radius', type=float, default=.012)
    a = p.parse_args(); rep = json.loads(Path(a.ref).read_text()); T = np.array(rep['T_wc_corrected'])
    hq0 = np.load(str(Path(a.ref).parent).replace('_calib', '.npz'))['head_q']
    import mujoco
    from deploy import scene
    m = scene.load_model(ROOT/'tasks/task_d02_straight_v3_desk'); d = mujoco.MjData(m); mujoco.mj_forward(m, d); g = m.geom('furn_table_0').id
    tc, ts = d.geom_xpos[g], m.geom_size[g]; xl, yl = (tc[0]-ts[0]+.01, tc[0]+ts[0]-.01), (tc[1]-ts[1]+.01, tc[1]+ts[1]-.01)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); rows = []; prof = {}
    for f in a.caps:
        cap = np.load(f); name = Path(f).stem.replace('zedcfg-', ''); dq = float(np.abs(cap['head_q']-hq0).max())
        if dq > a.max_neck_dev: print(f'{name}: neck {dq*1e3:.1f} mrad from the reference: skipped'); continue
        H, W = cap['depth'].shape[1:]; K = np.array(json.loads(CALIB[(W, H)].read_text())['K_opencv'])
        P, ok, zm = points(cap, K, T); rgb = cap['rgb'][0] if cap['rgb'].ndim == 4 else cap['rgb']; rgb = rgb[..., :3]
        if rgb.shape[:2] != (H, W):
            from PIL import Image
            rgb = np.asarray(Image.fromarray(rgb).resize((W, H)))
        pl, n = plane_fit(P[ok], float(tc[2]+ts[2]))
        sc = W/960.; r, h = find_pipette(P, ok, rgb, pl, xl, yl, K, T, a.radius, scale=sc, prefer_xy=a.near_xy)
        if not r: print(f'{name}: no pipette found'); continue
        mask = r['mask']; vv, uu = np.mgrid[0:H, 0:W]; R_, o = T[:3, :3], T[:3, 3]
        dr = np.stack([(uu-K[0, 2])/K[0, 0], (vv-K[1, 2])/K[1, 1], np.ones_like(uu, float)], -1)@R_.T
        aa, bb, cc = pl; c2 = cc+a.radius*np.sqrt(1+aa*aa+bb*bb); t = -(aa*o[0]+bb*o[1]-o[2]+c2)/(aa*dr[..., 0]+bb*dr[..., 1]-dr[..., 2]); X = o+t[..., None]*dr
        ry = r['ray']; ax = np.array([np.cos(np.radians(ry['yaw_deg'])), np.sin(np.radians(ry['yaw_deg']))])
        s = (X[..., :2]-np.array(ry['centre_xy']))@ax
        # orient s so the thin shaft is negative: the shaft is the end with the narrower outline
        wneg = np.sum(mask & (s < -.06)); wpos = np.sum(mask & (s > .06))
        if wneg > wpos: s = -s
        shaft = mask & (s < -.04); body = mask & (s > -.04)
        tbl = ok & (np.abs(P[..., 2]-(P[..., 0]*aa+P[..., 1]*bb+cc)) < .01)
        res_mm = float(np.std((P[..., 2]-(P[..., 0]*aa+P[..., 1]*bb+cc))[tbl])*1e3)
        dp = r['depth']; db = body & ok
        row = {'mode': name, 'res': f'{W}x{H}', 'neck_dev_mrad': dq*1e3, 'pipette_px': int(mask.sum()),
               'valid_on_pipette': float(ok[mask].mean()), 'valid_on_shaft': float(ok[shaft].mean()) if shaft.any() else None,
               'shaft_height_cm_median': float(np.nanmedian(h[shaft & ok])*100) if (shaft & ok).any() else None,
               'shaft_height_cm_p90': float(np.nanpercentile(h[shaft & ok], 90)*100) if (shaft & ok).any() else None,
               'body_height_cm_median': float(np.nanmedian(h[db])*100),
               'outline_centre': ry['centre_xy'], 'outline_yaw_deg': ry['yaw_deg'], 'outline_length_cm': ry['length_m']*100,
               'depth_centre_gap_cm': float(np.linalg.norm(np.subtract(dp['centre_xy'], ry['centre_xy']))*100) if dp else None,
               'depth_length_cm': dp['length_m']*100 if dp else None,
               'body_depth_vs_outline_cm': float(np.linalg.norm(P[db][:, :2].mean(0)-X[db][:, :2].mean(0))*100),
               'table_residual_mm': res_mm}
        rows.append(row); prof[name] = (s[mask & ok], h[mask & ok])
        print(f'{name:28s} {row["res"]:9s} valid pipette {row["valid_on_pipette"]:.0%} shaft {row["valid_on_shaft"]:.0%}; shaft height median {row["shaft_height_cm_median"]:.1f} cm '
              f'(p90 {row["shaft_height_cm_p90"]:.1f}), body {row["body_height_cm_median"]:.1f} cm; depth-only centre gap {row["depth_centre_gap_cm"]:.1f} cm, length {row["depth_length_cm"]:.1f} '
              f'vs outline {row["outline_length_cm"]:.1f} cm; body gap {row["body_depth_vs_outline_cm"]:.1f} cm; outline centre ({ry["centre_xy"][0]:.3f}, {ry["centre_xy"][1]:.3f}) yaw {ry["yaw_deg"]:.1f}; table residual {res_mm:.1f} mm', flush=True)
    (out/'zed_mode_compare.json').write_text(json.dumps(rows, indent=1))
    np.savez(out/'profiles.npz', **{f'{k}__s': v[0] for k, v in prof.items()}, **{f'{k}__h': v[1] for k, v in prof.items()})
    print('wrote', out)


if __name__ == '__main__':
    main()
