"""p01 pickup (pipette lying on the table -> lifted -> regrasped; the right hand, or the physical LEFT hand in the relabelled L4 tasks): the start measurement the student needs, from ONE
head-camera capture (deploy/hw/head_capture.py) and its camera pose (deploy/zed_calib.py analyse -> CAPTURE_calib/report.json,
T_wc_corrected: the kinematics' position, the ZED IMU's pitch / roll).

What training measured (rl/vega_extras.measure / holder_reset, config extras.holder: stand_centre 'object', table_meas_mm):
  obj_right = (dx, dy, dz, dyaw) of the pipette body vs the reference at frame 0 (world = the table frame: dz ~ 0)
  stand     = (dx, dy, dyaw): the pipette's table place, rotated about the pipette's own start point (= the same dx dy dyaw)
  rack, obj_left = 0 (the rack does not move in p01; the tube is not touched)
  dzm       = the table height vs the robot (robot frame): real table z at the pipette - the scene's table z; < 0 = the table is lower
              (trained: base_z_mm [-5, 28] -> dzm [-0.028, +0.005] m; it re-anchors the arm command vertically)
Trained ranges: pipette within +-30 mm per axis and +-15 deg of the reference (the negative side oversampled), measurement noise 5 mm / 2 deg.

The pipette pose: the white / light-grey outline (pipette_on_table.find_pipette), its camera rays intersected with the table plane raised by
the pipette radius; tip direction = the narrow end. The real pipette's shaft is ~3 cm shorter than the scene model's, its white body
(shaft shoulder -> finger hook) the same length (real 14 cm, model 13 cm): the body's centre is the anchor. In the model it lies 3.5 cm
behind the body origin (toward the button) and 7.7 mm to the right of it (seen with the tip pointing away).

  MUJOCO_GL=egl .venv-rl-head/bin/python -I deploy/p01_start.py CAPTURE.npz [--report CAPTURE_calib/report.json] [--out DIR]
"""
import argparse, json, math, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'perception')]
from deploy.pipette_on_table import points, plane_fit, find_pipette   # noqa: E402

TASK = ROOT/'tasks/task_p01_pickup_v14'
CALIB = {(960, 600): ROOT/'deploy/calib/head_zed_SN55808760.json', (1920, 1200): ROOT/'deploy/calib/head_zed_SN55808760_HD1200.json'}
BODY_S = (-.100, .030)        # model white body along the tip direction from the body origin: finger hook .. shaft shoulder (m)
BODY_LAT = -.0077             # model body centreline, along rot90(tip direction), from the body origin (m)
TIP_S, HOOK_S = .1267, -.105
TRAINED = {'dxy_m': .030, 'dyaw_deg': 15., 'dz_table_m': (-.028, .005)}


def reference(task):
    import mujoco
    from deploy import scene
    m = scene.load_model(task); d = mujoco.MjData(m); r = np.load(task/'reference.npz'); d.qpos[:] = r['qpos_ref'][0]; mujoco.mj_forward(m, d)
    b = m.body('right_object').id; R = d.xmat[b].reshape(3, 3); ax = -R[:2, 2]/np.linalg.norm(R[:2, 2])    # tip = the body's -z (pip_tip_local)
    g = m.geom('furn_table_0').id; tc, ts = d.geom_xpos[g], m.geom_size[g]
    return {'xy': d.xpos[b, :2].copy(), 'z': float(d.xpos[b, 2]), 'yaw': float(math.atan2(ax[1], ax[0])), 'z_table': float(tc[2]+ts[2]),
            'xlim': (tc[0]-ts[0]+.01, tc[0]+ts[0]-.01), 'ylim': (tc[1]-ts[1]+.01, tc[1]+ts[1]-.01)}


def wrap(a): return (a+math.pi) % (2*math.pi)-math.pi


def white_balance(rgb):
    """gray-world: each channel scaled to the image's mean grey (11-17: the ZED's auto white balance drifted green, the white pipette read
    (157, 207, 144) and failed the white test)"""
    m = rgb.reshape(-1, 3).astype(np.float64).mean(0); return np.clip(rgb*(m.mean()/m), 0, 255).astype(np.uint8)


def pixel_to_table(uv_one, K, T, pl, radius=.012, uv=None):
    """pixel(s) -> (x, y) where the camera ray meets the table plane raised by radius; uv_one (u, v) or uv = (u array, v array)"""
    R_, o = T[:3, :3], T[:3, 3]; u, v = (np.atleast_1d(np.asarray(x, float)) for x in (uv if uv is not None else uv_one))
    d = np.stack([(u-K[0, 2])/K[0, 0], (v-K[1, 2])/K[1, 1], np.ones_like(u)], -1)@R_.T
    a, b, c = pl; c2 = c+radius*math.sqrt(1+a*a+b*b); t = -(a*o[0]+b*o[1]-o[2]+c2)/(a*d[:, 0]+b*d[:, 1]-d[:, 2]); X = (o+t[:, None]*d)[:, :2]
    return X if uv is not None else X[0]


def measure(cap, rep, ref, near_xy=None, radius=.012, near_px=None, strict_depth=False, tip_from_ref=False):
    T = np.array(rep['T_wc_corrected']); H, W = cap['depth'].shape[1:]; K = np.array(json.loads(CALIB[(W, H)].read_text())['K_opencv'])
    rgb = cap['rgb'][0] if cap['rgb'].ndim == 4 else cap['rgb']; rgb = rgb[..., :3]
    if rgb.shape[:2] != (H, W):
        from PIL import Image
        rgb = np.asarray(Image.fromarray(rgb).resize((W, H)))
    rgb = white_balance(rgb)
    P, ok, zm = points(cap, K, T); pl, ninl = plane_fit(P[ok], ref['z_table'])
    if near_px is not None: near_xy = pixel_to_table(np.asarray(near_px, float)*W/960., K, T, pl, radius)
    r, h = find_pipette(P, ok, rgb, pl, ref['xlim'], ref['ylim'], K, T, radius, scale=W/960., prefer_xy=list(near_xy if near_xy is not None else ref['xy']), strict_depth=strict_depth)
    if not r: return None, dict(rgb=rgb, K=K, T=T, pl=pl)
    mask = r['mask']; vv, uu = np.nonzero(mask); R_, o = T[:3, :3], T[:3, 3]
    dr = np.stack([(uu-K[0, 2])/K[0, 0], (vv-K[1, 2])/K[1, 1], np.ones(len(uu))], -1)@R_.T
    a, b, c = pl; c2 = c+radius*math.sqrt(1+a*a+b*b); t = -(a*o[0]+b*o[1]-o[2]+c2)/(a*dr[:, 0]+b*dr[:, 1]-dr[:, 2]); X = (o+t[:, None]*dr)[:, :2]
    cen = X.mean(0); U, S, Vt = np.linalg.svd(X-cen, full_matrices=False); ax = Vt[0]
    s = (X-cen)@ax; lt = np.r_[-ax[1], ax[0]]
    # which end is the tip: past each end of the white outline, how far the pipette continues (pixels unlike the table, along the axis):
    # the shaft (white or grey) vs the finger hook / button (2-3 cm). The narrow-end rule only works when the shaft is in the white outline.
    tab = ok & (np.abs(h) < .004) & ~mask
    vt, ut = np.nonzero(tab); Xt = pixel_to_table(None, K, T, pl, radius, uv=(ut, vt)); near_t = np.linalg.norm(Xt-cen, axis=1)
    sel_t = (near_t > .12) & (near_t < .30); table_rgb = np.median(rgb[vt[sel_t], ut[sel_t]].astype(float), 0) if sel_t.sum() > 50 else None
    def run(sgn):
        if table_rgb is None: return None
        e = cen+(np.percentile(s, 99.5) if sgn > 0 else np.percentile(s, .5))*ax; d_ = sgn*ax; last = 0.; gap = 0.
        for i in range(1, 80):
            xy = e+i*.002*d_; z = pl[0]*xy[0]+pl[1]*xy[1]+pl[2]+.004; pc = T[:3, :3].T@(np.r_[xy, z]-T[:3, 3])
            u, v = K[0, 0]*pc[0]/pc[2]+K[0, 2], K[1, 1]*pc[1]/pc[2]+K[1, 2]
            if not (0 <= u < W-1 and 0 <= v < H-1): break
            uu_, vv_ = int(round(u)), int(round(v)); blk = rgb[max(0, vv_-1):vv_+2, max(0, uu_-1):uu_+2].reshape(-1, 3).astype(float)
            if np.median(np.linalg.norm(blk-table_rgb, axis=1)) > 40: last = i*.002; gap = 0.
            else:
                gap += .002
                if gap > .015: break
        return last
    run_pos, run_neg = run(+1), run(-1)
    narrow_pos = np.sum(s > .06) < np.sum(s < -.06)
    if run_pos is not None and abs(run_pos-run_neg) > .02: tip_pos = run_pos > run_neg; how = 'continuation past the outline'
    else: tip_pos = narrow_pos; how = 'narrow end of the outline'
    if tip_from_ref:   # (12-01) the end within 90 deg of the reference tip direction (the trained yaw range is +-20 deg: a flipped pipette was never
        # trained); for when a raised hand / shadow beyond the button end fools the continuation test
        tip_pos = bool(ax@np.r_[math.cos(ref['yaw']), math.sin(ref['yaw'])] > 0); how = 'the end toward the reference tip direction (--tip-from-reference)'
    if not tip_pos: ax = -ax; s = -s; lt = -lt; run_pos, run_neg = run_neg, run_pos
    l = (X-cen)@lt
    s_tip, s_end = np.percentile(s, 99.5), np.percentile(s, .5)
    # width profile from the tip in 5 mm bins; the body = bins wider than halfway between the shaft's and the body's width
    edges = np.arange(s_tip, s_end-.005, -.005); prof = []
    for e in edges:
        q = (s <= e) & (s > e-.005)
        prof.append((e-.0025, (np.percentile(l[q], 97)-np.percentile(l[q], 3)) if q.sum() >= 5 else np.nan))
    prof = np.array(prof); w = prof[:, 1]; fin = np.isfinite(w)
    w_shaft = float(np.nanmedian(w[(prof[:, 0] > s_tip-.03) & fin])); w_body = float(np.nanpercentile(w[fin], 75))
    if w_shaft < .7*w_body:   # the (white) shaft is in the outline: the shoulder is where it widens
        thr = .5*(w_shaft+w_body); wide = np.nan_to_num(w, nan=0.) > thr; k = next((i for i in range(len(wide)-1) if wide[i] and wide[i+1]), None)
        if k is None: return None, dict(rgb=rgb, K=K, T=T, pl=pl, why='no shaft shoulder in the outline')
        s_sh = float(prof[k, 0]+.0025); shaft_cm = float((s_tip-s_sh)*100)    # the shoulder: the tip-side edge of the first wide bin
    else:                     # only the white body is in the outline (a grey shaft): the shoulder is its tip-side end
        s_sh = float(s_tip); shaft_cm = float(run_pos*100) if run_pos is not None else None
    body = (s <= s_sh) & (s >= s_end); l_bc = float(np.median(l[body])); s_bc = .5*(s_sh+s_end)
    p_bc = cen+s_bc*ax+l_bc*lt
    s_bc_model = .5*(BODY_S[0]+BODY_S[1])
    origin = p_bc-s_bc_model*ax-BODY_LAT*lt
    origin_sh = cen+s_sh*ax+l_bc*lt-BODY_S[1]*ax-BODY_LAT*lt                       # the shoulder alone (a consistency check)
    yaw = math.atan2(ax[1], ax[0])
    z_tab = float(a*origin[0]+b*origin[1]+c)
    out = {'origin_xy': origin.tolist(), 'tip_yaw_deg': math.degrees(yaw), 'dx': float(origin[0]-ref['xy'][0]), 'dy': float(origin[1]-ref['xy'][1]),
           'dyaw_deg': math.degrees(wrap(yaw-ref['yaw'])), 'shoulder_anchor_vs_body_anchor_mm': float(np.linalg.norm(origin_sh-origin)*1e3),
           'tip_side_from': how, 'continuation_past_ends_cm': {'tip': None if run_pos is None else run_pos*100, 'button': None if run_neg is None else run_neg*100},
           'lengths_cm': {'outline': float((s_tip-s_end)*100), 'shaft': shaft_cm, 'body': float((s_sh-s_end)*100),
                          'model_shaft': (TIP_S-BODY_S[1])*100, 'model_body': (BODY_S[1]-BODY_S[0])*100},
           'widths_cm': {'shaft_outline': w_shaft*100, 'body_outline': w_body*100},
           'table': {'z_at_pipette_m': z_tab, 'scene_z_m': ref['z_table'], 'dz_m': z_tab-ref['z_table'], 'inliers': int(ninl),
                     'slope_deg': {'x': math.degrees(math.atan(a)), 'y': math.degrees(math.atan(b))}},
           'depth_vs_outline_cm': float(np.linalg.norm(np.subtract(r['depth']['centre_xy'], r['ray']['centre_xy']))*100) if r['depth'] else None,
           'depth_height_above_table_cm': {k_: v*100 for k_, v in (r['depth_h_m'] or {}).items()}, 'mask_px': int(mask.sum())}
    return out, dict(rgb=rgb, K=K, T=T, pl=pl, mask=mask, ax=ax, lt=lt, origin=origin)


def draw(info, ref, est, path):
    """the scene pipette (axis hook -> tip, body thick) at the measured pose (green) and at the reference pose (red), on the image"""
    from PIL import Image, ImageDraw
    rgb = info['rgb'].copy()
    if 'mask' in info: rgb[info['mask']] = (.5*rgb[info['mask']]+.5*np.array([255, 0, 255])).astype(np.uint8)
    im = Image.fromarray(rgb); dr = ImageDraw.Draw(im); K, T = info['K'], info['T']; pl = info['pl']
    def px(xy):
        z = pl[0]*xy[0]+pl[1]*xy[1]+pl[2]+.012; p = T[:3, :3].T@(np.r_[xy, z]-T[:3, 3]); return (K[0, 0]*p[0]/p[2]+K[0, 2], K[1, 1]*p[1]/p[2]+K[1, 2])
    sc = rgb.shape[1]/960.
    for (o, yaw, col) in ((ref['xy'], ref['yaw'], (255, 40, 40)), ((np.array(est['origin_xy']), math.radians(est['tip_yaw_deg']), (40, 255, 40)) if est else (None, None, None))):
        if o is None: continue
        ax = np.r_[math.cos(yaw), math.sin(yaw)]; lt = np.r_[-ax[1], ax[0]]; p0 = o+BODY_LAT*lt
        dr.line([px(p0+HOOK_S*ax), px(p0+TIP_S*ax)], fill=col, width=max(1, round(2*sc)))
        dr.line([px(p0+BODY_S[0]*ax), px(p0+BODY_S[1]*ax)], fill=col, width=max(2, round(6*sc)))
        q = px(p0+TIP_S*ax); rr = 4*sc; dr.ellipse([q[0]-rr, q[1]-rr, q[0]+rr, q[1]+rr], outline=col, width=2)
    im.save(path)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('capture'); p.add_argument('--report', default=None); p.add_argument('--task', default=str(TASK)); p.add_argument('--out', default=None)
    p.add_argument('--near-xy', type=float, nargs=2, default=None, help='pick the white blob nearest this (x, y) (default: the reference pipette)')
    p.add_argument('--near-px', type=float, nargs=2, default=None, help='... or nearest this image pixel (u, v) at 960 x 600')
    p.add_argument('--config', default=None, help='student config: the trained ranges from its extras.holder / dr.base_z_mm (default: the v14 ones)')
    p.add_argument('--strict-depth', action='store_true', help='pipette mask: only pixels with depth 0.5-6 cm above the table (a raised hand next to it in the image, glare)')
    p.add_argument('--tip-from-reference', action='store_true', help='tip = the end pointing within 90 deg of the reference tip (no flipped placement is trained)')
    a = p.parse_args(); cap = np.load(a.capture); capp = Path(a.capture)
    if a.config:   # (11-20) e.g. v21: stand_xy_mm 60, stand_yaw_deg 20; the table: real - scene = -base_z
        C_ = json.loads(Path(a.config).read_text()); h_ = C_['extras']['holder']; bz_ = (C_.get('dr') or {}).get('base_z_mm')
        if bz_: dzr_ = (-float(bz_[1])*1e-3, -float(bz_[0])*1e-3)
        else:   # (12-01) e.g. the L4 direct students: the table height was never randomised, only measured (table_meas_mm noise): +-2 sigma
            tm_ = float(h_.get('table_meas_mm') or 0.)*1e-3; dzr_ = (-2*tm_, 2*tm_)
        TRAINED.update(dxy_m=float(h_['stand_xy_mm'])*1e-3, dyaw_deg=float(h_['stand_yaw_deg']), dz_table_m=dzr_)
        print(f"trained ranges ({Path(a.config).name}): pipette +-{TRAINED['dxy_m']*100:.0f} cm, +-{TRAINED['dyaw_deg']:.0f} deg; table {TRAINED['dz_table_m'][0]*100:+.1f} .. {TRAINED['dz_table_m'][1]*100:+.1f} cm")
    rep_p = Path(a.report) if a.report else capp.with_name(capp.stem+'_calib')/'report.json'; rep = json.loads(rep_p.read_text())
    dq = float(np.abs(np.subtract(rep['capture']['head_q'], cap['head_q'])).max())
    if dq > .003: sys.exit(f'{rep_p}: its capture had the neck {dq*1e3:.1f} mrad from this one (> 3 mrad): calibrate this capture (deploy/zed_calib.py analyse)')
    ref = reference(Path(a.task)); est, info = measure(cap, rep, ref, a.near_xy, near_px=a.near_px, strict_depth=a.strict_depth, tip_from_ref=a.tip_from_reference)
    out = Path(a.out or capp.with_name(capp.stem+'_p01')); out.mkdir(parents=True, exist_ok=True)
    draw(info, ref, est, out/'pipette.png')
    if est is None: sys.exit(f'no pipette found ({info.get("why", "no white elongated blob on the table")}); see {out/"pipette.png"}')
    warn = []
    if max(abs(est['dx']), abs(est['dy'])) > TRAINED['dxy_m']: warn.append(f"pipette {est['dx']*100:+.1f} / {est['dy']*100:+.1f} cm from the reference: trained +-{TRAINED['dxy_m']*100:.0f} cm per axis")
    if abs(est['dyaw_deg']) > TRAINED['dyaw_deg']: warn.append(f"pipette yaw {est['dyaw_deg']:+.1f} deg from the reference: trained +-{TRAINED['dyaw_deg']:.0f}")
    dz = est['table']['dz_m']
    if not TRAINED['dz_table_m'][0] <= dz <= TRAINED['dz_table_m'][1]: warn.append(f'table {dz*100:+.1f} cm vs the scene: trained {TRAINED["dz_table_m"][0]*100:+.1f} .. {TRAINED["dz_table_m"][1]*100:+.1f} cm')
    if abs(est['lengths_cm']['body']-est['lengths_cm']['model_body']) > 3: warn.append(f"white body {est['lengths_cm']['body']:.1f} cm long (model {est['lengths_cm']['model_body']:.1f}): the outline is suspect")
    if est['shoulder_anchor_vs_body_anchor_mm'] > 15: warn.append(f"shoulder and body-centre anchors differ by {est['shoulder_anchor_vs_body_anchor_mm']:.0f} mm")
    dyaw = math.radians(est['dyaw_deg'])
    meas = {'kind': 'p01_pickup', 'capture': str(capp), 'report': str(rep_p), 'task': str(a.task), 'head_q': cap['head_q'].tolist(),
            'obj_right': [est['dx'], est['dy'], 0., dyaw], 'obj_left': [0., 0., 0., 0.], 'stand': [est['dx'], est['dy'], dyaw], 'rack': [0., 0., 0.],
            'table_dz': dz, 'pipette': est, 'reference': {'origin_xy': ref['xy'].tolist(), 'tip_yaw_deg': math.degrees(ref['yaw']), 'z_table': ref['z_table']},
            'warnings': warn}
    (out/'measurement.json').write_text(json.dumps(meas, indent=1))
    print(f"pipette body origin ({est['origin_xy'][0]:.3f}, {est['origin_xy'][1]:.3f}) m, tip yaw {est['tip_yaw_deg']:.1f} deg; vs the reference "
          f"dx {est['dx']*100:+.1f} dy {est['dy']*100:+.1f} cm, dyaw {est['dyaw_deg']:+.1f} deg")
    sh_ = est['lengths_cm']['shaft']; cp_ = est['continuation_past_ends_cm']
    print(f"  tip side from the {est['tip_side_from']} (pipette continues {cp_['tip']} cm past the tip-side end, {cp_['button']} cm past the other)")
    print(f"  outline {est['lengths_cm']['outline']:.1f} cm: shaft {'?' if sh_ is None else f'{sh_:.1f}'} (model {est['lengths_cm']['model_shaft']:.1f}), body {est['lengths_cm']['body']:.1f} "
          f"(model {est['lengths_cm']['model_body']:.1f}); widths shaft {est['widths_cm']['shaft_outline']:.1f} body {est['widths_cm']['body_outline']:.1f} cm; "
          f"shoulder vs body-centre anchor {est['shoulder_anchor_vs_body_anchor_mm']:.0f} mm")
    print(f"  table z {est['table']['z_at_pipette_m']:.4f} m at the pipette (scene {ref['z_table']:.3f}): dz {dz*100:+.2f} cm, slope x {est['table']['slope_deg']['x']:+.2f} "
          f"y {est['table']['slope_deg']['y']:+.2f} deg; depth-only centre {est['depth_vs_outline_cm']} cm from the outline's")
    for w_ in warn: print('  WARNING:', w_)
    print('wrote', out)


if __name__ == '__main__':
    main()
