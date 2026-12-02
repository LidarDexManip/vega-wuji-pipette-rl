"""Real-robot runtime (layer: ENVIRONMENT CHECK). The real table setup, seen by the head ZED, against the task scene, in the robot frame.

Uses a head capture (deploy/hw/run_head_capture.sh) and its calibration (deploy/zed_calib.py analyse -> report.json: the camera pose with
the IMU's pitch / roll, the table under the holders moved to the scene's table height).
  real : the median depth back-projected to the robot frame; height above the fitted table plane; the robot's own arms / hands removed by
         forward kinematics of the captured joints (bodies of both arm chains, 8 cm around each, and 5 cm around each link segment)
  scene: the task scene's furniture and objects at the reference's first frame, ray cast from above (no robot)
Pictures: top-down height maps on a 3 mm grid with the occupancy overlay (real magenta, scene green, both white); the scene's holders /
table edge / objects projected onto the real left image with the real rack (blue) / stand (black) found by colour; the scene rendered from
the same camera and the real-minus-scene depth. Numbers: per scene object the visible fraction and the depth agreement in place; per
holder the real blob near it (top-down; biased when the hands hover over the holders); real blobs with no scene counterpart (extra
objects, collision risk). Object OFFSETS need the holders unobstructed: capture with the arms out of the head camera's view.

  .venv-rl-head/bin/python -I deploy/env_check.py CAPTURE.npz [--calib CAPTURE_calib] [--task tasks/task_d02_straight_v3_desk]
"""
from __future__ import annotations

import argparse, json, math, sys
from pathlib import Path

import numpy as np
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'perception'), str(ROOT/'deploy')]
from deploy import scene as S          # noqa: E402
S.patch_training_loaders()
import ego_holders as EH               # noqa: E402
import zed_calib as ZC                 # noqa: E402

TASK = ROOT/'tasks/task_d02_straight_v3_desk'
RES = .003
X0, X1, Y0, Y1 = .05, .62, -.48, .48
OBJ = {'tube': ('left_object',), 'pipette': ('right_object', 'pipette_plunger', 'plunger_carrier')}


def grid():
    nx, ny = int(round((X1-X0)/RES)), int(round((Y1-Y0)/RES)); return nx, ny


def to_cells(P):
    nx, ny = grid(); i = np.floor((P[:, 0]-X0)/RES).astype(int); j = np.floor((P[:, 1]-Y0)/RES).astype(int)
    ok = (i >= 0) & (i < nx) & (j >= 0) & (j < ny); return i, j, ok


def arm_mask_points(m, q_arm, P, r_body=.08, r_seg=.05):
    """True for points near the robot's arms / hands (forward kinematics of the captured joints)"""
    import mujoco
    d = mujoco.MjData(m); r = np.load(TASK/'reference.npz'); d.qpos[:] = r['qpos_ref'][0]
    jid = m.actuator_trnid[:, 0]; qa = m.jnt_qposadr[jid]; arm = [i for i in range(m.nu) if not m.actuator(i).name.startswith(('l_', 'r_'))]
    d.qpos[qa[arm]] = q_arm; mujoco.mj_kinematics(m, d)
    roots = {m.body('L_arm_l1').id, m.body('R_arm_l1').id}; bodies = []
    for b in range(m.nbody):
        x = b
        while x > 0 and x not in roots: x = int(m.body_parentid[x])
        if x in roots: bodies.append(b)
    mask = np.zeros(len(P), bool)
    for b in bodies:
        c = d.xpos[b]; mask |= np.linalg.norm(P-c, axis=1) < r_body
        pb = int(m.body_parentid[b])
        if pb in bodies or b in roots:
            a, c2 = d.xpos[pb], d.xpos[b]; ab = c2-a; L = float(ab@ab)
            if L > 1e-8:
                t = np.clip((P-a)@ab/L, 0, 1); mask |= np.linalg.norm(P-(a+t[:, None]*ab), axis=1) < r_seg
    return mask, {m.body(b).name: d.xpos[b].copy() for b in bodies}


def scene_heights(m, z_table):
    """top-down height above the table of the scene's furniture + objects at frame 0 (ray cast; robot bodies excluded)"""
    import mujoco
    d = mujoco.MjData(m); r = np.load(TASK/'reference.npz'); d.qpos[:] = r['qpos_ref'][0]; mujoco.mj_forward(m, d)
    keep_bodies = {0} | {m.body(n).id for ns in OBJ.values() for n in ns}
    grp = m.geom_group.copy()
    sel = np.array([int(m.geom_bodyid[g]) in keep_bodies and not (m.geom(g).name or '').startswith('furn_table') for g in range(m.ngeom)])
    m.geom_group[:] = 0; m.geom_group[sel] = 5; gg = np.array([0, 0, 0, 0, 0, 1], np.uint8); gid = np.zeros(1, np.int32)
    nx, ny = grid(); H = np.zeros((nx, ny)); G = np.full((nx, ny), -1, int); top = z_table+.6
    try:
        for i in range(nx):
            for j in range(ny):
                p = np.array([X0+(i+.5)*RES, Y0+(j+.5)*RES, top]); dist = mujoco.mj_ray(m, d, p, np.array([0, 0, -1.]), gg, 1, -1, gid)
                if dist >= 0: H[i, j] = top-dist-z_table; G[i, j] = gid[0]
    finally: m.geom_group[:] = grp
    lab = np.zeros((nx, ny), '<U8')
    names = np.array([m.geom(g).name or '' for g in range(m.ngeom)]); bodies = m.geom_bodyid
    for g in np.unique(G[G >= 0]):
        n = names[g]; b = int(bodies[g]); key = 'other'
        if n.startswith(EH.HOLDERS['stand']): key = 'stand'
        elif n.startswith(EH.HOLDERS['rack']): key = 'rack'
        else:
            for k, ns in OBJ.items():
                if m.body(b).name in ns: key = k
        lab[G == g] = key
    return np.where(H > .002, H, 0.), lab, d


def colorize(H, hmax=.25):
    x = np.clip(H/hmax, 0, 1); im = (255*np.stack([np.clip(1.5-np.abs(4*x-3), 0, 1), np.clip(1.5-np.abs(4*x-2), 0, 1), np.clip(1.5-np.abs(4*x-1), 0, 1)], -1)).astype(np.uint8)
    im[H <= 0] = 40; return im


def render_view(task, T, K, W=960, H=600):
    """the task scene (no robot) from camera pose T (OpenCV axes, robot frame) with intrinsics K: depth (m) and a label image"""
    import mujoco
    sp = S.load_spec(Path(task)/'scene.xml'); R = T[:3, :3]@np.diag([1., -1., -1.]); q = np.zeros(4); mujoco.mju_mat2Quat(q, R.ravel())
    sp.worldbody.add_camera(name='check', pos=T[:3, 3].tolist(), quat=q.tolist(), fovy=math.degrees(2*math.atan(H/2/K[1, 1])))
    m = sp.compile(); m.vis.global_.offwidth = max(m.vis.global_.offwidth, W); m.vis.global_.offheight = max(m.vis.global_.offheight, H); m.vis.map.znear = .01/m.stat.extent
    for g in range(m.ngeom):
        if m.geom_group[g] == 3 and int(m.geom_bodyid[g]) != 0: m.geom_group[g] = 4
    d = mujoco.MjData(m); r = np.load(Path(task)/'reference.npz'); d.qpos[:] = r['qpos_ref'][0]; mujoco.mj_forward(m, d)
    rd = mujoco.Renderer(m, H, W); o = mujoco.MjvOption(); o.geomgroup[:] = [1, 1, 1, 1, 0, 0]
    rd.update_scene(d, camera='check', scene_option=o); rd.enable_depth_rendering(); z = rd.render().copy(); rd.disable_depth_rendering()
    rd.enable_segmentation_rendering(); seg = rd.render()[..., 0].copy(); rd.disable_segmentation_rendering(); rd.close()
    # MuJoCo renders a centred principal point (W/2 - 0.5, H/2 - 0.5): move the image to the real one
    du, dv = K[0, 2]-(W/2-.5), K[1, 2]-(H/2-.5)
    z = ndimage.shift(z, (dv, du), order=0, cval=0.); seg = ndimage.shift(seg, (dv, du), order=0, cval=-1)
    names = [m.geom(g).name or '' for g in range(m.ngeom)]; body = [m.body(int(m.geom_bodyid[g])).name for g in range(m.ngeom)]
    lab = np.full(seg.shape, '', '<U8')
    for g in np.unique(seg[seg >= 0]):
        n, b = names[g], body[g]
        key = ('rack' if n.startswith('furn_rackv') else 'stand' if n.startswith('furn_stand') else 'table' if n.startswith('furn_table')
               else 'tube' if b in OBJ['tube'] else 'pipette' if b in OBJ['pipette'] else '')
        if key: lab[seg == g] = key
    z[z > 5] = 0.
    return z, lab


def rgb_holders(rgb, zmed, K, T, pl, armm_fn, lab, simH, z_tab):
    """The real rack (saturated blue) and stand (near black) from the left image, near where the scene puts them; their pixels
    back-projected with the depth (robot frame): centroid, long-axis yaw, extent, top height, vs the scene holder's footprint."""
    im = np.asarray(rgb, int); R, G, B = im[..., 0], im[..., 1], im[..., 2]; H_, W_ = zmed.shape
    Ti = np.linalg.inv(T); out = {}; masks = {}
    colour = {'rack': (B-R > 40) & (B-G > 20) & (B > 70), 'stand': (R+G+B < 90)}
    hwin = {'rack': (.015, .10), 'stand': (.01, .15)}
    for key in ('rack', 'stand'):
        fs = lab == key
        if not fs.any(): continue
        ci, cj = np.nonzero(fs); cs = np.array([X0+(ci.mean()+.5)*RES, Y0+(cj.mean()+.5)*RES, z_tab+.03])
        Xc = Ti[:3, :3]@cs+Ti[:3, 3]; u0, v0 = K[0, 0]*Xc[0]/Xc[2]+K[0, 2], K[1, 1]*Xc[1]/Xc[2]+K[1, 2]
        rad = K[0, 0]*.12/Xc[2]                                                 # 12 cm around the scene holder
        vv, uu = np.mgrid[0:H_, 0:W_]; win = (uu-u0)**2+(vv-v0)**2 < rad**2
        mk = colour[key] & win & (zmed > 0); v, u = np.nonzero(mk); zz = zmed[v, u]
        P = np.stack([(u-K[0, 2])/K[0, 0]*zz, (v-K[1, 2])/K[1, 1]*zz, zz], 1)@T[:3, :3].T+T[:3, 3]
        h = P[:, 2]-np.c_[P[:, :2], np.ones(len(P))]@pl; keep = (h > hwin[key][0]) & (h < hwin[key][1]) & ~armm_fn(P)
        P, h = P[keep], h[keep]; mm = np.zeros_like(mk); mm[v[keep], u[keep]] = True; masks[key] = mm
        e = {'scene_centroid_xy_m': cs[:2].round(4).tolist(), 'pixels': int(keep.sum())}
        if keep.sum() < 50: out[key] = e; continue
        c = np.median(P[:, :2], 0); X = P[:, :2]-c; ev, evec = np.linalg.eigh(np.cov(X.T)); ax = evec[:, 1]
        yaw = math.degrees(math.atan2(ax[1], ax[0])); yaw = (yaw+90) % 180-90
        Xs = np.stack([X0+(ci+.5)*RES, Y0+(cj+.5)*RES], 1); Xs0 = Xs-Xs.mean(0); evs, vecs = np.linalg.eigh(np.cov(Xs0.T)); axs = vecs[:, 1]
        yaw_s = math.degrees(math.atan2(axs[1], axs[0])); yaw_s = (yaw_s+90) % 180-90
        lo, hi = np.percentile(X@evec, [2, 98], axis=0)
        e.update({'real_centroid_xy_m': c.round(4).tolist(), 'offset_xy_m (real - scene)': (c-cs[:2]).round(4).tolist(),
                  'real_long_axis_yaw_deg': round(yaw, 1), 'scene_long_axis_yaw_deg': round(yaw_s, 1),
                  'real_extent_m (short, long)': (hi-lo).round(3).tolist(), 'real_top_above_table_m': round(float(np.percentile(h, 98)), 3),
                  'scene_top_above_table_m': round(float(simH[fs].max()), 3), 'scene_extent_m (x, y)': [round(float(np.ptp(Xs[:, 0])), 3), round(float(np.ptp(Xs[:, 1])), 3)]})
        out[key] = e
    return out, masks


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('capture'); p.add_argument('--calib', default=None); p.add_argument('--task', default=str(TASK)); p.add_argument('--out', default=None)
    a = p.parse_args()
    cap = dict(np.load(a.capture, allow_pickle=True)); calib = Path(a.calib or str(Path(a.capture).with_suffix(''))+'_calib')
    rep = json.loads((calib/'report.json').read_text()); out = Path(a.out or calib)
    K = np.array(rep['K_opencv']); T = np.array(rep['T_wc_estimate']); Z = cap['depth']
    zmed = np.nan_to_num(np.where((Z > 0).sum(0) >= Z.shape[0]//2, np.median(np.where(Z > 0, Z, np.nan), 0), 0.))
    m = S.load_model(a.task); sc = ZC.Scene(a.task, cap['head_q']); z_tab = sc.z_table
    # ---- real points in the robot frame, height above the table plane (fitted again in this frame), arms removed
    Pc, vu = ZC.cam_points(zmed, K, stride=1); Pw = Pc@T[:3, :3].T+T[:3, 3]
    near_tab = np.abs(Pw[:, 2]-z_tab) < .02; A_ = np.c_[Pw[near_tab, :2], np.ones(near_tab.sum())]
    pl = np.linalg.lstsq(A_, Pw[near_tab, 2], rcond=None)[0]
    for _ in range(3):
        r_ = Pw[near_tab, 2]-A_@pl; ok_ = np.abs(r_) < .004; pl = np.linalg.lstsq(A_[ok_], Pw[near_tab, 2][ok_], rcond=None)[0]
    h = Pw[:, 2]-np.c_[Pw[:, :2], np.ones(len(Pw))]@pl
    armm, arm_bodies = arm_mask_points(m, cap['arm_q'], Pw)
    i, j, ok = to_cells(Pw); nx, ny = grid()
    real = np.full((nx, ny), -1.); seen = np.zeros((nx, ny), bool); armc = np.zeros((nx, ny), bool)
    sel = ok & ~armm & (h > -.02) & (h < .45); np.maximum.at(real, (i[sel], j[sel]), h[sel]); seen[i[sel], j[sel]] = True
    armc[i[ok & armm], j[ok & armm]] = True
    real = np.where(seen, np.clip(real, 0, None), 0.); real[real < .008] = 0.
    real = ndimage.grey_closing(real, size=3)                                # fill 1-cell gaps of the back-projection
    seen = ndimage.binary_closing(seen, iterations=2)
    # table extent seen (cells at the table height)
    simH, lab, d = scene_heights(m, z_tab)
    # ---- objects: scene footprints vs real blobs
    occ_r = (real > .012) & ~armc; occ_s = simH > .012
    blobs, nb = ndimage.label(occ_r); res = {}; used = set()
    for key in ('rack', 'stand', 'tube', 'pipette'):
        fs = lab == key
        if not fs.any(): continue
        ci, cj = np.nonzero(fs); cs = np.array([X0+(ci.mean()+.5)*RES, Y0+(cj.mean()+.5)*RES])
        reg = ndimage.binary_dilation(fs, iterations=int(.10/RES))
        ids = [b for b in np.unique(blobs[reg & occ_r]) if b > 0]
        ent = {'scene_centroid_xy_m': cs.round(4).tolist(), 'scene_top_above_table_m': round(float(simH[fs].max()), 4),
               'scene_extent_m': [round(float((ci.max()-ci.min()+1)*RES), 3), round(float((cj.max()-cj.min()+1)*RES), 3)]}
        if key in ('tube', 'pipette'):   # the tallest real point within 5 cm of the scene object
            win = ndimage.binary_dilation(fs, iterations=int(.05/RES)) & occ_r
            if win.any():
                k = np.argmax(np.where(win, real, -1)); ii, jj = np.unravel_index(k, real.shape)
                ent['real_top_xy_m'] = [round(X0+(ii+.5)*RES, 4), round(Y0+(jj+.5)*RES, 4)]; ent['real_top_above_table_m'] = round(float(real[ii, jj]), 4)
                si, sj = np.unravel_index(np.argmax(np.where(fs, simH, -1)), simH.shape)
                ent['scene_top_xy_m'] = [round(X0+(si+.5)*RES, 4), round(Y0+(sj+.5)*RES, 4)]
                ent['top_offset_xy_m (real - scene)'] = (np.array(ent['real_top_xy_m'])-ent['scene_top_xy_m']).round(4).tolist()
            res[key] = ent; continue
        if ids:
            used |= set(ids)
            # the holder itself: real cells within 6 cm of the scene footprint, not taller than the scene holder + 3 cm (no hand / pipette)
            win = ndimage.binary_dilation(fs, iterations=int(.06/RES)); top_s = float(simH[fs].max())
            rb = win & occ_r & (real < top_s+.03)
            if not rb.any(): res[key] = ent; continue
            ri, rj = np.nonzero(rb); cr = np.array([X0+(ri.mean()+.5)*RES, Y0+(rj.mean()+.5)*RES])
            ent['scene_footprint_covered_by_real'] = round(float((fs & occ_r).sum()/max(1, fs.sum())), 3)
            ent['real_cells_outside_scene_footprint'] = round(float((rb & ~fs).sum()/max(1, rb.sum())), 3)
            ent.update({'real_centroid_xy_m': cr.round(4).tolist(), 'centroid_offset_xy_m (real - scene)': (cr-cs).round(4).tolist(),
                        'real_extent_m': [round(float((ri.max()-ri.min()+1)*RES), 3), round(float((rj.max()-rj.min()+1)*RES), 3)],
                        'real_top_above_table_m': round(float(real[rb].max()), 4), 'real_area_cm2': round(float(rb.sum()*RES*RES*1e4), 1),
                        'scene_area_cm2': round(float(fs.sum()*RES*RES*1e4), 1), 'touches_arm_mask': bool((ndimage.binary_dilation(rb, iterations=3) & armc).any())})
        res[key] = ent
    if 'rgb' in cap and np.asarray(cap['rgb']).shape[:2] == zmed.shape:
        armfn = lambda P_: arm_mask_points(m, cap['arm_q'], P_)[0]
        _, rgb_masks = rgb_holders(cap['rgb'], zmed, K, T, pl, armfn, lab, simH, z_tab)   # masks for the picture only: the centroid of the
    else: rgb_masks = {}                                                                     # visible faces is biased toward the camera
    # ---- like-for-like: the scene rendered from the same camera; per object the image shift that makes the real depth agree with it
    zs_img, labs_img = render_view(a.task, T, K, *zmed.shape[::-1])
    P_all_img = np.zeros(zmed.shape+(3,)); vv_, uu_ = np.nonzero(zmed > 0); zz_ = zmed[vv_, uu_]
    P_all_img[vv_, uu_] = np.stack([(uu_-K[0, 2])/K[0, 0]*zz_, (vv_-K[1, 2])/K[1, 1]*zz_, zz_], 1)@T[:3, :3].T+T[:3, 3]
    arm_px = np.zeros(zmed.shape, bool); arm_px[vv_, uu_] = arm_mask_points(m, cap['arm_q'], P_all_img[vv_, uu_])[0]
    occl = ndimage.binary_dilation(arm_px | ((zmed > 0) & (zs_img > 0) & (zmed < zs_img-.04)), iterations=4)   # the robot, or anything in front
    # per scene object: how much of it is visible (not hidden by the robot) and how much of that agrees with the real depth in place
    agree = {}
    for k_ in ('rack', 'stand', 'pipette', 'tube'):
        mk = labs_img == k_; vis = mk & ~occl
        agree[k_] = {'scene_pixels': int(mk.sum()), 'visible_fraction': round(float(vis.sum()/max(1, mk.sum())), 3),
                     'agree_within_1.5cm': round(float(((zmed > 0) & (np.abs(zmed-zs_img) < .015) & vis).sum()/max(1, vis.sum())), 3),
                     'real_farther_by_2cm': round(float(((zmed > 0) & (zmed > zs_img+.02) & vis).sum()/max(1, vis.sum())), 3)}
    tab = labs_img == 'table'; tv = tab & ~occl & (zmed > 0)
    agree['table'] = {'agree_within_1.5cm': round(float((np.abs(zmed-zs_img) < .015)[tv].mean()), 3), 'median_real_minus_scene_mm': round(float(np.median((zmed-zs_img)[tv])*1e3), 1)}
    extra = []
    for b in range(1, nb+1):
        if b in used: continue
        bb = blobs == b; area = bb.sum()*RES*RES*1e4
        if area < 15: continue
        bi, bj = np.nonzero(bb)
        extra.append({'centroid_xy_m': [round(X0+(bi.mean()+.5)*RES, 3), round(Y0+(bj.mean()+.5)*RES, 3)], 'area_cm2': round(float(area), 1),
                      'top_above_table_m': round(float(real[bb].max()), 3), 'extent_m': [round(float((bi.max()-bi.min()+1)*RES), 3), round(float((bj.max()-bj.min()+1)*RES), 3)]})
    extra.sort(key=lambda e: -e['area_cm2'])
    summary = {'capture': str(a.capture), 'head_q': np.round(cap['head_q'], 4).tolist(), 'arm_q': np.round(cap['arm_q'], 3).tolist(),
               'table': {'scene_z_m': z_tab, 'real_under_holders_m': rep['robot_vs_table']['table_z_at_holders_real_m'], 'slope': rep['robot_vs_table']['table_slope'],
                         'recommended_base_z_m': rep['robot_vs_table']['recommended_base_z_m'], 'near_edge': rep['near_edge']},
               'scene_vs_real_depth_in_image': agree, 'objects_from_depth': res, 'extra_objects_on_table': extra,
               'limits': 'with the hands over the holders (the folded arm pose) the holders are largely hidden: object offsets are not measured from '
                         'this capture; move the arms out of the head camera view and capture again',
               'frame': 'robot frame = task scene world: x toward the robot (the robot looks along -x), y to the robot\'s right, z up'}
    (out/'env_check.json').write_text(json.dumps(summary, indent=1, default=float))
    # ---- pictures
    from PIL import Image, ImageDraw
    R1 = colorize(real); R1[armc] = (R1[armc]*.4+np.array([90, 90, 90])*.6).astype(np.uint8); R1[~seen & ~armc] = 15
    S1 = colorize(simH)
    O = np.zeros((nx, ny, 3), np.uint8)+30; O[seen] = 55; O[occ_r] = (230, 60, 230); O[occ_s] = (60, 220, 60); O[occ_r & occ_s] = (250, 250, 250); O[armc] = (90, 90, 90)
    tiles = []
    for A_, title in ((R1, 'real: height above the table (arms grey)'), (S1, 'scene: height above the table'), (O, 'real magenta / scene green / both white')):
        # rows = x (the robot, at large x, at the bottom), columns = y (the robot's left, -y, on the left): as seen from behind the robot
        img = Image.fromarray(np.ascontiguousarray(A_)).resize((ny*2, nx*2), Image.NEAREST)
        dr = ImageDraw.Draw(img); dr.rectangle([0, 0, ny*2, 14], fill=(0, 0, 0)); dr.text((3, 1), title, fill=(255, 255, 255))
        for k, e in res.items():
            for key, col in (('scene_centroid_xy_m', (60, 220, 60)), ('real_centroid_xy_m', (230, 60, 230)), ('scene_top_xy_m', (60, 220, 60)), ('real_top_xy_m', (230, 60, 230))):
                if key in e:
                    x_, y_ = e[key]; u_ = (y_-Y0)/RES*2; v_ = (x_-X0)/RES*2; dr.ellipse([u_-4, v_-4, u_+4, v_+4], outline=col, width=2)
            if 'scene_centroid_xy_m' in e: x_, y_ = e['scene_centroid_xy_m']; dr.text(((y_-Y0)/RES*2+6, (x_-X0)/RES*2-6), k, fill=(255, 255, 255))
        for xv in np.arange(.1, .61, .1): dr.line([(0, (xv-X0)/RES*2), (8, (xv-X0)/RES*2)], fill=(200, 200, 200)); dr.text((10, (xv-X0)/RES*2-6), f'x {xv:.1f}', fill=(200, 200, 200))
        tiles.append(np.asarray(img))
    Image.fromarray(np.concatenate(tiles, 1)).save(out/'env_topdown.png')
    # scene outlines on the real image
    if 'rgb' in cap and np.asarray(cap['rgb']).shape[:2] == zmed.shape:
        img = Image.fromarray(np.asarray(cap['rgb'], np.uint8).copy()); dr = ImageDraw.Draw(img); Ti = np.linalg.inv(T)
        def proj(X):
            Xc = X@Ti[:3, :3].T+Ti[:3, 3]; okk = Xc[:, 2] > .05; return np.stack([K[0, 0]*Xc[okk, 0]/Xc[okk, 2]+K[0, 2], K[1, 1]*Xc[okk, 1]/Xc[okk, 2]+K[1, 2]], 1)
        edge = ndimage.binary_dilation(occ_s) & ~occ_s
        for key, col in (('rack', (60, 255, 60)), ('stand', (60, 200, 255)), ('tube', (255, 255, 60)), ('pipette', (255, 140, 40))):
            cells = np.nonzero(ndimage.binary_dilation(lab == key) & ~(lab == key))
            if not len(cells[0]): continue
            # outline at the object's local height (top), and at the table
            hh = ndimage.maximum_filter(simH, size=3)[cells]
            for zoff in (0., None):
                X = np.c_[X0+(cells[0]+.5)*RES, Y0+(cells[1]+.5)*RES, z_tab+(hh if zoff is None else np.zeros_like(hh))]
                for u_, v_ in proj(X): dr.point((u_, v_), fill=col)
        # scene table near edge
        ys = np.linspace(sc.table_y[0], sc.table_y[1], 80); X = np.c_[np.full(80, sc.table_x[1]), ys, np.full(80, z_tab)]
        P2 = proj(X); dr.line([tuple(q) for q in P2], fill=(255, 60, 60), width=2)
        dr.rectangle([0, 0, 960, 14], fill=(0, 0, 0))
        dr.text((3, 1), 'scene projected: rack green, stand blue, tube yellow, pipette orange (base and top outlines), table near edge red', fill=(255, 255, 255))
        arr = np.asarray(img).copy()
        for key, col in (('rack', (255, 0, 255)), ('stand', (255, 0, 0))):
            if key in rgb_masks: mk = ndimage.binary_dilation(rgb_masks[key]) & ~ndimage.binary_erosion(rgb_masks[key], iterations=1); arr[mk] = col
        img = Image.fromarray(arr); ImageDraw.Draw(img).text((3, 16), 'real holders by colour: rack magenta, stand red', fill=(255, 255, 255))
        img.save(out/'env_on_image.png')
        zc = np.clip((zs_img-.4)/.8, 0, 1); A1 = (255*np.stack([zc, 1-np.abs(zc-.5)*2, 1-zc], -1)).astype(np.uint8); A1[zs_img <= 0] = 0
        dz = np.where((zmed > 0) & (zs_img > 0), zmed-zs_img, np.nan); A2 = np.zeros(zmed.shape+(3,), np.uint8)
        A2[np.abs(dz) < .015] = (60, 200, 60); A2[dz >= .015] = (60, 60, 230); A2[dz <= -.015] = (230, 60, 60); A2[occl] = (90, 90, 90)
        for k_, col in (('rack', (255, 0, 255)), ('stand', (255, 255, 0)), ('pipette', (255, 140, 0)), ('tube', (0, 255, 255))):
            mk = labs_img == k_; ed = ndimage.binary_dilation(mk) & ~mk; A2[ed] = col; A1[ed] = col
        im1 = Image.fromarray(A1); ImageDraw.Draw(im1).text((3, 2), 'scene rendered from the calibrated camera (no robot)', fill=(255, 255, 255))
        im2 = Image.fromarray(A2); ImageDraw.Draw(im2).text((3, 2), 'real - scene depth: green within 1.5 cm, blue real farther, red real nearer, grey robot / occluded', fill=(255, 255, 255))
        Image.fromarray(np.concatenate([np.asarray(im1), np.asarray(im2)], 1)).save(out/'env_depth_compare.png')
    for k_, e_ in agree.items(): print('in image', k_, json.dumps(e_))
    print('extra objects:', json.dumps(extra[:8]))
    print('wrote', out/'env_check.json', out/'env_topdown.png', out/'env_on_image.png', out/'env_depth_compare.png')


if __name__ == '__main__':
    main()
