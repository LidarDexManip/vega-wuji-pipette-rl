"""Pipette lying on the table, from head-ZED captures (deploy/hw/head_capture.py), in the robot / scene world frame.

Camera pose: the zed_calib analysis of a reference capture (report.json: K_opencv, T_wc_estimate); captures whose neck angles differ by
more than 3 mrad from the reference are refused (the pose would be stale). Per capture: median depth over the frames -> world points,
the table plane (RANSAC around the scene's table height, perception/ego_holders.table_plane), heights above it; the pipette = the
largest elongated blob of white / light-grey pixels (the ZED depth is registered to its left image) 0.3-6 cm above the plane, inside
the table. Reported: centre (x, y), axis yaw (deg, world), length (0.5-99.5 % extent along the axis, the white blob grown over the thin shaft at table height), height of its top and of its centre
above the plane, the table plane height at the robot's shoulders and its slope, plus the near table edge from the reference report, and
the pipette's distance / angle to that edge (what a ruler on the real table measures).

  .venv-rl-head/bin/python -I deploy/pipette_on_table.py --ref REF_calib/report.json CAPTURE.npz [...] [--out DIR]
"""
import argparse, json, sys
from pathlib import Path

import numpy as np
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'perception')]


def points(cap, K, T):
    D = cap['depth'].astype(np.float32); D = D/1000. if np.nanmax(D) > 20 else D
    D = np.where(np.isfinite(D), D, 0.); zm = np.nan_to_num(np.where((D > 0).sum(0) >= D.shape[0]//2, np.median(np.where(D > 0, D, np.nan), 0), 0.))
    H, W = zm.shape; v, u = np.mgrid[0:H, 0:W]; ok = zm > 0
    X = np.stack([(u-K[0, 2])*zm/K[0, 0], (v-K[1, 2])*zm/K[1, 1], zm], -1)
    P = X@T[:3, :3].T+T[:3, 3]; return P, ok, zm


def plane_fit(P, z0, iters=400, tol=.003, rng=np.random.default_rng(0)):
    S = P[np.abs(P[:, 2]-z0) < .04]; best = None
    for _ in range(iters):
        A = S[rng.choice(len(S), 3, replace=False)]; M = np.c_[A[:, :2], np.ones(3)]
        try: c = np.linalg.solve(M, A[:, 2])
        except np.linalg.LinAlgError: continue
        n = np.sum(np.abs(S[:, 0]*c[0]+S[:, 1]*c[1]+c[2]-S[:, 2]) < tol)
        if best is None or n > best[0]: best = (n, c)
    c = best[1]; inl = S[np.abs(S[:, 0]*c[0]+S[:, 1]*c[1]+c[2]-S[:, 2]) < tol]
    c = np.linalg.lstsq(np.c_[inl[:, :2], np.ones(len(inl))], inl[:, 2], rcond=None)[0]; return c, len(inl)


def pca2(Q):
    cxy = Q.mean(0); U, S, Vt = np.linalg.svd(Q-cxy, full_matrices=False); ax = Vt[0]
    s = (Q-cxy)@ax; t = (Q-cxy)@np.r_[-ax[1], ax[0]]; lo, hi = np.percentile(s, [.5, 99.5])
    return {'centre_xy': (cxy+(lo+hi)/2*ax).tolist(), 'yaw_deg': float(np.degrees(np.arctan2(ax[1], ax[0])) % 180), 'length_m': float(hi-lo),
            'width_m': float(np.percentile(t, 95)-np.percentile(t, 5)), 'ends_xy': [(cxy+lo*ax).tolist(), (cxy+hi*ax).tolist()]}


def find_pipette(P, ok, rgb, pl, xlim, ylim, K, T, radius=.012, scale=1., prefer_xy=None, strict_depth=False):
    """mask: white / light-grey pixels whose camera ray meets the table inside its outline, not tall (< 12 cm where depth exists), the
    largest elongated connected blob. Two estimates of the same blob:
      ray   - the mask's camera rays intersected with the table plane raised by the pipette radius (needs only the outline + plane)
      depth - the mask's ZED depth points (the thin shaft reads too high: stereo fattening)"""
    H, W = ok.shape; v, u = np.mgrid[0:H, 0:W]
    R, o = T[:3, :3], T[:3, 3]; dr = np.stack([(u-K[0, 2])/K[0, 0], (v-K[1, 2])/K[1, 1], np.ones_like(u, float)], -1)@R.T
    a, b, c = pl; c2 = c+radius*np.sqrt(1+a*a+b*b)
    t = -(a*o[0]+b*o[1]-o[2]+c2)/(a*dr[..., 0]+b*dr[..., 1]-dr[..., 2]); X = o+t[..., None]*dr
    h = np.where(ok, P[..., 2]-(P[..., 0]*a+P[..., 1]*b+c), np.nan)
    col = rgb.astype(int); white = (col.min(-1) > 110) & (np.ptp(col, -1) < 45)
    if strict_depth: white = (col.min(-1) > 85) & (np.ptp(col, -1) < 70)   # (12-01) the height test separates it from the table: a looser colour test
    inside = (t > 0) & (X[..., 0] > xlim[0]) & (X[..., 0] < xlim[1]) & (X[..., 1] > ylim[0]) & (X[..., 1] < ylim[1])
    m = white & inside & ~(h > .12)
    if strict_depth: m = m & ok & (h > .005) & (h < .06)   # (12-01) only pixels WITH depth, 0.5-6 cm above the table: a raised hand / camera block with no depth
                                              # next to the pipette (image overlap) and glare on the table no longer merge into its blob
    it = max(1, round(scale)); lab, n = ndimage.label(ndimage.binary_closing(ndimage.binary_opening(m, iterations=it), iterations=2*it) & inside & ~(h > .12) & ((ok & (h < .06)) if strict_depth else True))   # scale = image width / 960
    best = None
    for k in range(1, n+1):
        sel = (lab == k) & m
        if sel.sum() < 150*scale**2: continue
        dsel = sel & ok
        if dsel.sum() < .5*sel.sum() or np.nanmedian(h[dsel]) > .05: continue            # lies on the table (not the robot's arm covers)
        r = pca2(X[sel][:, :2])
        if not (.10 < r['length_m'] < .40 and r['width_m'] < .06): continue
        better = (best is None or sel.sum() > best['n']) if prefer_xy is None else \
                 (best is None or np.linalg.norm(np.subtract(r['centre_xy'], prefer_xy)) < np.linalg.norm(np.subtract(best['ray']['centre_xy'], prefer_xy)))   # the blob nearest a known position
        if better:
            dsel = sel & ok
            best = {'n': int(sel.sum()), 'ray': r, 'depth': pca2(P[dsel][:, :2]) if dsel.sum() > 50*scale**2 else None,
                    'depth_h_m': {'p50': float(np.nanmedian(h[dsel])), 'p95': float(np.nanpercentile(h[dsel], 95))} if dsel.sum() > 50*scale**2 else None, 'mask': sel}
    return best, h


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--ref', required=True); p.add_argument('--frame', default='corrected', choices=['corrected', 'estimate', 'fk']); p.add_argument('--radius', type=float, default=.012); p.add_argument('caps', nargs='+'); p.add_argument('--out', default=None)
    a = p.parse_args(); rep = json.loads(Path(a.ref).read_text()); K = np.array(rep['K_opencv']); T = np.array(rep[f'T_wc_{a.frame}'])
    ref_cap = np.load(str(Path(a.ref).parent).replace('_calib', '.npz')); hq0 = ref_cap['head_q']
    import mujoco
    from deploy import scene
    m = scene.load_model(ROOT/'tasks/task_d02_straight_v3_desk'); d = mujoco.MjData(m); mujoco.mj_forward(m, d); g = m.geom('furn_table_0').id
    tc, ts = d.geom_xpos[g], m.geom_size[g]; z_table = float(tc[2]+ts[2]); xlim = (tc[0]-ts[0]+.01, tc[0]+ts[0]-.01); ylim = (tc[1]-ts[1]+.01, tc[1]+ts[1]-.01)
    edge = rep.get('near_edge') or {}
    out = Path(a.out or Path(a.caps[0]).parent/'pipette_on_table'); out.mkdir(parents=True, exist_ok=True); rows = []; pics = []
    for f in a.caps:
        cap = np.load(f); dq = np.abs(cap['head_q']-hq0).max()
        if dq > .003: print(f'{Path(f).name}: neck moved {dq*1e3:.1f} mrad from the reference: skipped'); continue
        P, ok, zm = points(cap, K, T); rgb = cap['rgb'][0] if cap['rgb'].ndim == 4 else cap['rgb']; rgb = rgb[..., :3]
        pl, ninl = plane_fit(P[ok], z_table); r, h = find_pipette(P, ok, rgb, pl, xlim, ylim, K, T, a.radius)
        sh = 0.; row = {'capture': Path(f).name, 'table_z_at_x0.6_y0': float(.6*pl[0]+pl[2]), 'table_slope_deg': {'x': float(np.degrees(np.arctan(pl[0]))), 'y': float(np.degrees(np.arctan(pl[1])))}}
        if r:
            mask = r.pop('mask'); row.update(r)
            ov = rgb.copy(); ov[mask] = (255, 0, 255)
        else: ov = rgb.copy(); print(f'{Path(f).name}: no pipette-like blob found')
        rows.append(row); pics.append(ov)
        if r:
            ry, dp = r['ray'], r['depth']; e = rep['near_edge']
            # distance of each end from the near table edge (a line at x = real_x, yawed real_yaw_deg) and the angle to the edge
            ey = np.radians(e['real_yaw_deg']); en = np.array([np.cos(ey), np.sin(ey)])   # edge normal (the edge runs along y)
            dist = [float(abs((np.array(q)-np.array([e['real_x_m'], 0.]))@en)) for q in ry['ends_xy']]
            row['ray']['ends_dist_to_near_edge_m'] = dist; row['ray']['angle_to_edge_deg'] = float((ry['yaw_deg']-90-np.degrees(ey)) % 180)
            print(f'{Path(f).name}: RAY  centre ({ry["centre_xy"][0]:.3f}, {ry["centre_xy"][1]:.3f}) m, yaw {ry["yaw_deg"]:.1f} deg, length {ry["length_m"]*100:.1f} cm; '
                  f'ends {dist[0]*100:.1f} / {dist[1]*100:.1f} cm from the near table edge, {row["ray"]["angle_to_edge_deg"]:.1f} deg to it', flush=True)
            if dp: print(f'    DEPTH centre ({dp["centre_xy"][0]:.3f}, {dp["centre_xy"][1]:.3f}) m, yaw {dp["yaw_deg"]:.1f} deg, length {dp["length_m"]*100:.1f} cm; '
                         f'height above the table median {r["depth_h_m"]["p50"]*100:.1f} cm, p95 {r["depth_h_m"]["p95"]*100:.1f} cm; '
                         f'ray-depth centre gap {np.linalg.norm(np.subtract(ry["centre_xy"], dp["centre_xy"]))*100:.1f} cm', flush=True)
        print(f'    table: z {row["table_z_at_x0.6_y0"]:.4f} m at (0.6, 0) (scene {z_table:.3f}), slope x {row["table_slope_deg"]["x"]:+.2f} y {row["table_slope_deg"]["y"]:+.2f} deg, {ninl} inliers', flush=True)
    (out/'pipette_on_table.json').write_text(json.dumps(rows, indent=1))
    from PIL import Image
    Image.fromarray(np.concatenate([np.asarray(Image.fromarray(x).resize((480, 300))) for x in pics], 0)).save(out/'pipette_on_table.png'); print('wrote', out)


if __name__ == '__main__':
    main()
