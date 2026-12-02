"""Real-robot runtime (layer: WRIST CV). The live pipette estimate that cv_input students (e.g. student_p01L4Ad2cDtCV) take as an input.

Training (rl/vega_extras.py holder.cv, mode 'ideal') gave the student a wrist-camera pipette detector with a real CV's accuracy (per-episode
bias 2 mm / 0.7 deg, per-frame noise 1.5 mm / 0.7 deg), measuring whenever the pipette was visible in its camera-0 image (>= 40 pipette
pixels of 96 x 72); each measurement moves the live estimate 0.3 of the way (deploy/direct_core.py cv_update). On the robot this module is
that detector, on the FULL-resolution physical left-wrist D405 depth, with the camera pose = scene camera 0 ('wristcam_right' on the
physical left wrist, the trained mount) on the arm FK at the frame's capture time. The image orientation is the network's: the left
camera unrotated (deploy/wristcam.py; 12-01 check: real = render of camera 0 as is).

method 'depth' (default): render-and-compare of the pipette's surface. ~1500 surface points of the task's pipette visual meshes (group 1,
  start pose, the parts > 5 mm above the table) are moved by a candidate stand offset (dx, dy, dyaw: the head camera's parametrisation,
  rotation about the pipette's start point) and projected into the depth image: a point whose measured depth agrees within 4 mm SUPPORTS it,
  a point in front of which the camera sees FURTHER than 8 mm behind it (table where the pipette should be) VIOLATES it, a point behind a
  nearer surface (the hand, the pipette's own front) is ignored. Score = supports - violations - a weak pull to the current estimate
  (so a direction the view does not constrain, e.g. along the pipette with both ends out of view, stays where it was). Coarse-to-fine grid
  search: +-30 mm / 6 mm x +-8 deg / 2 deg (a third of the points), then 2 mm / 1 deg, then 0.5 mm / 0.25 deg. ~35-75 ms on one thread:
  the runner calls it in a background thread on the frames the student takes (deploy/run_student.py).
method 'icp': training's own image CV (vega_extras.cv_measure, mode 'icp'): footprint ICP. 12-02 sim check at 480 x 270: with part of the
  pipette in view it slides along it (27 mm / 17 deg off when started at the truth) -> not used.

A measurement is accepted when the pipette is VISIBLE THE WAY TRAINING COUNTED IT -- >= min_px (40) pipette pixels in the student's 96 x 72
view (the real image's central part at f 58.5 px / 96 px, minus the blank rows; the supported surface points of the fit, counted per
student pixel) -- (without this the wider real view would 'see' the pipette long before the student ever did in training: sim ~2.3 s),
with >= 60 % of the fit's visible points supported, and within max_mm (40) / max_deg (10) of the head-camera estimate.

  cv = WristCV(task_dir, config_extras); r = cv.measure(depth_m, K, q54, dm, thm, dm0, thm0)   -> dict(ok, dxy, dyaw, vis_px, ...)
  check on the robot (bridge running, arm still): python -I deploy/wrist_cv.py --task T --config C --meas MEAS.json [--frames 30]
  start measurement without the head camera:     python -I deploy/wrist_cv.py --task T --config C --start-meas OUT_DIR --move
     (left arm + hand to the reference frame-150 pose, where sim shows the whole pipette: wide search from the nominal place, 1-3 mm in sim)
"""
from __future__ import annotations

import math, sys, time, types
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'rl'), str(ROOT/'common'), str(ROOT)]
import vega_extras as X                       # noqa: E402  (training code: load_model, depth_cfg, cv_init, cv_measure)

ICP = {'mode': 'icp', 'n_pts': 256}          # method 'icp': training's cv_measure defaults otherwise
PIPETTE_ROOTS = ('right_object', 'plunger_carrier', 'pipette_plunger')


class WristCV:
    def __init__(self, task, extras, cam='wristcam_right', method='depth', npts=1500, seed=0):
        import mujoco
        task = Path(task); hc = extras.get('holder') or {}; cvc = dict(hc.get('cv') or {})
        assert hc.get('stand_centre') == 'object', 'holder.stand_centre "object" expected'
        self.method = method
        self.m = m = X.load_model(task/'scene.xml', extras); self.d = mujoco.MjData(m); r = np.load(task/'reference.npz')
        self.q0 = r['qpos_ref'][0].copy(); self.qadr = m.jnt_qposadr[m.actuator_trnid[:, 0]]; self.cam = m.camera(cam).id
        a_ = int(m.jnt_qposadr[m.joint('right_object_joint').id]); self.c = self.q0[a_:a_+2].astype(np.float64)
        tg = m.geom('furn_table_0').id; self.ztab = float(m.geom_pos[tg, 2]+m.geom_size[tg, 2])
        self.max_m = float(cvc.get('max_mm', 40.))*1e-3; self.max_rad = math.radians(float(cvc.get('max_deg', 10.))); self.min_px = float(cvc.get('min_px', 40))
        dc = X.depth_cfg(extras); W_, H_ = dc['res']; self.stu = {'W': W_, 'H': H_, 'f': float(dc['f256'])*W_/256., 'blank': int(dc.get('blank_rows', 0) or 0)}
        # surface samples of the pipette's visual meshes at the start pose (world), as vega_extras.cv_init
        d = mujoco.MjData(m); d.qpos[:] = self.q0; mujoco.mj_kinematics(m, d); pipb = set()
        for root in PIPETTE_ROOTS:
            rid = m.body(root).id
            for b in range(m.nbody):
                p = b
                while p > 0:
                    if p == rid: pipb.add(b); break
                    p = int(m.body_parentid[p])
        rng = np.random.default_rng(seed); P = []
        for g in range(m.ngeom):
            if int(m.geom_bodyid[g]) not in pipb or m.geom_group[g] != 1 or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH: continue
            mid = m.geom_dataid[g]; v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid]+m.mesh_vertnum[mid]]
            f = m.mesh_face[m.mesh_faceadr[mid]:m.mesh_faceadr[mid]+m.mesh_facenum[mid]]; A, B, Cc = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
            ar = .5*np.linalg.norm(np.cross(B-A, Cc-A), axis=1); ns = max(200, int(ar.sum()/(1e-3)**2*4))
            i = rng.choice(len(f), ns, p=ar/ar.sum()); u, w = rng.random((2, ns)); s = np.sqrt(u)
            pts = (1-s)[:, None]*A[i]+(s*(1-w))[:, None]*B[i]+(s*w)[:, None]*Cc[i]
            P.append((d.geom_xmat[g].reshape(3, 3)@pts.T).T+d.geom_xpos[g])
        P = np.concatenate(P); P = P[P[:, 2] > self.ztab+.005]                                # the parts above the table (the contact edge is everywhere)
        self.P_dense = torch.as_tensor(P, dtype=torch.float32)
        self.P = torch.as_tensor(P[rng.choice(len(P), min(npts, len(P)), replace=False)], dtype=torch.float32); self.P_coarse = self.P[:max(1, npts//3)]
        self.cT = torch.as_tensor(self.c, dtype=torch.float32)
        if method == 'icp':
            cfg = dict(cvc); cfg.update(ICP)
            self.env = types.SimpleNamespace(xcfg={'holder': {'cv': cfg}}, x_depth={}, x_hold={'stand': {'c': torch.tensor(np.r_[self.c, 0.], dtype=torch.float32), 'ztab': self.ztab}},
                                             mjm=m, device='cpu', task=task, num_envs=1, gen=torch.Generator().manual_seed(seed))
            X.cv_init(self.env); self.K = None; self.size = None

    # ------------------------------------------------------------------------------------------------------------------------ geometry
    def camera_pose(self, q54):
        """scene camera 0 (MuJoCo frame: x right, y up, looking along -z) in the world, for the measured joints"""
        import mujoco
        d = self.d; d.qpos[:] = self.q0; d.qpos[self.qadr] = np.asarray(q54, float); mujoco.mj_kinematics(self.m, d); mujoco.mj_camlight(self.m, d)
        return d.cam_xpos[self.cam].copy(), d.cam_xmat[self.cam].reshape(3, 3).copy()

    def _project(self, P, hyp, cp, cR, K):
        """surface points P (Np, 3) under the hypotheses hyp (Nh, 3: dx, dy, dyaw) -> pixel coords u, v and depth zp (Nh, Np)"""
        dx, dy, th = hyp[:, 0, None], hyp[:, 1, None], hyp[:, 2, None]; ca, sa = torch.cos(th), torch.sin(th)
        qx, qy = P[None, :, 0]-self.cT[0], P[None, :, 1]-self.cT[1]
        X_ = ca*qx-sa*qy+self.cT[0]+dx-cp[0]; Y_ = sa*qx+ca*qy+self.cT[1]+dy-cp[1]; Z_ = P[None, :, 2].expand_as(X_)-cp[2]
        xc = cR[0, 0]*X_+cR[1, 0]*Y_+cR[2, 0]*Z_; yc = cR[0, 1]*X_+cR[1, 1]*Y_+cR[2, 1]*Z_; zc = cR[0, 2]*X_+cR[1, 2]*Y_+cR[2, 2]*Z_
        zp = -zc; u = K[0, 2]+K[0, 0]*xc/zp; v = K[1, 2]-K[1, 1]*yc/zp
        return u, v, zp

    def _score(self, hyp, z, cp, cR, K, prior, w_prior, P=None):
        H, W = z.shape; u, v, zp = self._project(self.P if P is None else P, hyp, cp, cR, K)
        ui, vi = torch.round(u).long(), torch.round(v).long(); inb = (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H) & (zp > .03)
        zm = z[vi.clamp(0, H-1), ui.clamp(0, W-1)]; val = inb & (zm > 0)
        sup = val & ((zm-zp).abs() < .004); vio = val & (zm > zp+.008)
        ns, nv = sup.sum(1).float(), vio.sum(1).float()
        dd = ((hyp[:, :2]-prior[None, :2])**2).sum(1)/(.01**2)+((hyp[:, 2]-prior[2])/math.radians(3.))**2
        return ns-nv-w_prior*dd, ns, nv

    def measure(self, depth_m, K, q54, dm, thm, dm0, thm0, zmax=.45, wide=False):
        """one frame: depth (H, W) metres (0 = invalid), its intrinsics, the arm joints at its capture time (54, actuator order), the current
        estimate (dm (2,), thm) the search starts from and the head camera's (dm0, thm0) for the gates -> dict.
        wide: the START measurement without the head camera (deploy/wrist_cv.py --start-meas): +-70 mm / +-24 deg around (dm, thm) first, no
        pull to it, no distance gate"""
        t0 = time.perf_counter(); z = np.asarray(depth_m, np.float32); z = np.where((z > .044) & (z < zmax), z, 0.).astype(np.float32)
        cp, cR = self.camera_pose(q54); K = np.asarray(K, float)
        if self.method == 'icp': return self._measure_icp(z, K, q54, cp, cR, dm, thm, dm0, thm0, t0)
        zt = torch.as_tensor(z); cpt = torch.as_tensor(cp, dtype=torch.float32); cRt = torch.as_tensor(cR, dtype=torch.float32); Kt = torch.as_tensor(K, dtype=torch.float32)
        prior = torch.tensor([float(dm[0]), float(dm[1]), float(thm)])
        # the weak pull: ~2 % of the visible points per (10 mm)^2 -- negligible where the view constrains the pose
        _, ns0, _ = self._score(prior[None], zt, cpt, cRt, Kt, prior, 0.); w_prior = 0. if wide else .02*max(float(ns0[0]), 20.)
        best = prior.clone(); nc = len(self.P_coarse)/len(self.P)
        stages = ((.030, .006, math.radians(8.), math.radians(2.), self.P_coarse), (.006, .002, math.radians(2.), math.radians(1.), None),
                  (.0015, .0005, math.radians(.5), math.radians(.25), None))
        if wide: stages = ((.072, .008, math.radians(24.), math.radians(3.), self.P_coarse),)+stages
        for half, step, yh, ys, Pk in stages:
            g = torch.arange(-half, half+1e-9, step); a = torch.arange(-yh, yh+1e-9, ys)
            gx, gy, ga = torch.meshgrid(g, g, a, indexing='ij'); hyp = best[None]+torch.stack([gx.reshape(-1), gy.reshape(-1), ga.reshape(-1)], 1)
            sc, ns, nv = self._score(hyp, zt, cpt, cRt, Kt, prior, w_prior*(nc if Pk is not None else 1.), Pk); i = int(sc.argmax()); best = hyp[i].clone()
        sc, ns, nv = self._score(best[None], zt, cpt, cRt, Kt, prior, w_prior); ns, nv = float(ns[0]), float(nv[0])
        d1 = best[:2].double().numpy(); t1 = float(best[2])
        vis = self.visible_px(zt, cpt, cRt, Kt, best)
        frac = ns/max(1., ns+nv)
        dist = float(np.linalg.norm(d1-np.asarray(dm0, float))); dang = abs(t1-float(thm0))
        ok = vis >= self.min_px and frac >= .6 and (wide or (dist < self.max_m and dang < self.max_rad))
        why = '' if ok else (f'not visible ({vis:.0f} px)' if vis < self.min_px else f'poor fit ({frac:.2f} supported)' if frac < .6 else
                             f'{dist*1e3:.0f} mm / {math.degrees(dang):.1f} deg from the head camera')
        return {'ok': bool(ok), 'dxy': d1, 'dyaw': t1, 'vis_px': vis, 'support': ns, 'violate': nv, 'frac': frac, 'why': why, 'cam_pos': cp,
                'ms': (time.perf_counter()-t0)*1e3}

    def visible_px(self, zt, cp, cR, K, hyp):
        """training's visibility (min_px): student pixels (96 x 72 view inside the real image, minus the blank rows) that show a supported
        pipette surface point of the fit (dense samples)"""
        st = self.stu; H, W = zt.shape; u, v, zp = self._project(self.P_dense, hyp[None], cp, cR, K); u, v, zp = u[0], v[0], zp[0]
        ui, vi = torch.round(u).long(), torch.round(v).long(); inb = (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H) & (zp > .03)
        zm = zt[vi.clamp(0, H-1), ui.clamp(0, W-1)]; sup = inb & (zm > 0) & ((zm-zp).abs() < .004)
        xs = (u-K[0, 2])/K[0, 0]*st['f']+st['W']/2; ys = (v-K[1, 2])/K[1, 1]*st['f']+st['H']/2
        ins = sup & (xs >= 0) & (xs < st['W']) & (ys >= st['blank']) & (ys < st['H']-st['blank'])
        if not bool(ins.any()): return 0.
        return float(torch.unique(xs[ins].long()*1000+ys[ins].long()).numel())

    # ------------------------------------------------------------------------------------------------------------------------ 'icp'
    def _measure_icp(self, z, K, q54, cp, cR, dm, thm, dm0, thm0, t0):
        env = self.env; Hs, Ws = z.shape
        if self.K is None or self.size != (Hs, Ws) or not np.allclose(self.K, K):
            v, u = np.meshgrid(np.arange(Hs), np.arange(Ws), indexing='ij')
            env.x_cv['uv'] = torch.as_tensor(np.stack([(u-K[0, 2])/K[0, 0], -(v-K[1, 2])/K[1, 1]], -1).reshape(-1, 2), dtype=torch.float32); self.K = K.copy(); self.size = (Hs, Ws)
        env.x_depth.update(obs=torch.as_tensor(np.round(z*1000.), dtype=torch.float32)[None, None], obs_pose=torch.as_tensor(np.r_[cp, cR.ravel()], dtype=torch.float32)[None, None],
                           H=Hs, W=Ws, f=float(K[0][0]))
        d1, t1, nin = X.cv_measure(env, torch.tensor([list(map(float, dm))], dtype=torch.float32), torch.tensor([float(thm)], dtype=torch.float32))
        d1 = d1[0].double().numpy(); t1 = float(t1[0]); nin = float(nin[0])
        vis = self.visible_px(torch.as_tensor(z), torch.as_tensor(cp, dtype=torch.float32), torch.as_tensor(cR, dtype=torch.float32), torch.as_tensor(K, dtype=torch.float32),
                              torch.tensor([d1[0], d1[1], t1], dtype=torch.float32))
        dist = float(np.linalg.norm(d1-np.asarray(dm0, float))); dang = abs(t1-float(thm0))
        ok = vis >= self.min_px and nin >= float(env.x_cv['cfg'].get('n_min', 25)) and dist < self.max_m and dang < self.max_rad
        return {'ok': bool(ok), 'dxy': d1, 'dyaw': t1, 'vis_px': vis, 'support': nin, 'violate': 0., 'frac': 1., 'why': '' if ok else 'icp gates', 'cam_pos': cp,
                'ms': (time.perf_counter()-t0)*1e3}


def overlay_png(path, z, K, cv, q54, dxy, dyaw):
    """the depth image (grey) with the fit's supported (green) / violated (red) / hidden (blue) surface points"""
    from PIL import Image
    zt = torch.as_tensor(np.asarray(z, np.float32)); cp, cR = cv.camera_pose(q54); hyp = torch.tensor([[dxy[0], dxy[1], dyaw]], dtype=torch.float32)
    u, v, zp = cv._project(cv.P_dense, hyp, torch.as_tensor(cp, dtype=torch.float32), torch.as_tensor(cR, dtype=torch.float32), torch.as_tensor(K, dtype=torch.float32))
    H, W = zt.shape; ui, vi = torch.round(u[0]).long(), torch.round(v[0]).long(); inb = (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
    g = np.asarray(z, np.float32); ok = g > 0; lo, hi = (np.percentile(g[ok], [2, 98]) if ok.any() else (0, 1))
    im = np.where(ok, 40+180*(1-np.clip((g-lo)/max(1e-6, hi-lo), 0, 1)), 0).astype(np.uint8); rgb = np.stack([im]*3, -1)
    zm = zt[vi.clamp(0, H-1), ui.clamp(0, W-1)]; zpp = zp[0]
    for msk, col in (((zm > 0) & (zm < zpp-.004), (60, 90, 255)), ((zm > zpp+.008), (255, 40, 40)), (((zm-zpp).abs() < .004), (40, 230, 40))):
        mm = (inb & msk).numpy(); rgb[vi.numpy()[mm], ui.numpy()[mm]] = col
    Image.fromarray(rgb).resize((W*2, H*2), Image.NEAREST).save(path)


def main():
    import argparse, json
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--task', required=True); p.add_argument('--config', required=True)
    p.add_argument('--meas', default=None, help='check mode: a deploy/p01_start.py measurement (the head camera estimate to compare with)')
    p.add_argument('--start-meas', default=None, metavar='OUT_DIR', help='START measurement without the head camera: the pipette place from the wrist camera '
                   '(wide search from the nominal place, the arm at --survey-frame) -> OUT_DIR/measurement.json in deploy/p01_start.py format + fit.png')
    p.add_argument('--survey-frame', type=int, default=150, help='reference frame whose arm / hand pose is the survey pose (1.5 s: the whole pipette in view in sim)')
    p.add_argument('--move', action='store_true', help='move the active (physical left) arm and hand to the survey pose first (bridge GOTO, slow); the other side holds')
    p.add_argument('--speed', type=float, default=.2); p.add_argument('--yes', action='store_true')
    p.add_argument('--serial', default='315122272794', help='the physical left wrist D405'); p.add_argument('--jetson', default='192.168.50.20:47620')
    p.add_argument('--frames', type=int, default=20); p.add_argument('--method', default='depth'); p.add_argument('--out', default=None)
    a = p.parse_args()
    sys.path.insert(0, str(ROOT/'deploy'/'hw'))
    from deploy import wristcam as WC
    from deploy.direct_core import DirectMeasurement
    from deploy.run_student import Link, mode_name
    import protocol as PR
    torch.set_num_threads(1)
    C = json.loads(Path(a.config).read_text()); cv = WristCV(a.task, C['extras'], method=a.method)
    link = Link(); s = link.state(wait=2.)
    if s is None: sys.exit('no state from the bridge')
    q = np.zeros(54)
    def fill(s):   # [left arm 7, left hand 20, right arm 7, right hand 20] = the relabelled L4 scene's actuator order
        q[:7] = s['arm_q'][:7]; q[7:27] = s['hand_q'][:20]; q[27:34] = s['arm_q'][7:]; q[34:] = s['hand_q'][20:]
    fill(s)
    if a.move:
        # the reference's JOINT pose at that frame (qpos_ref; its ctrl_sim carries the sim's gravity feed-forward, which the real arm would track
        # exactly: 12-02, the camera then looked over the pipette)
        r = np.load(Path(a.task)/'reference.npz'); tgt = np.asarray(r['qpos_ref'][a.survey_frame][cv.qadr], float).copy()
        tgt[27:] = q[27:]                                                                  # the physical right arm / hand hold where they are
        arm = np.r_[tgt[:7], tgt[27:34]]; hand = np.r_[tgt[7:27], tgt[34:]]
        import mujoco
        d = mujoco.MjData(cv.m); d.qpos[:] = cv.q0; d.qpos[cv.qadr] = tgt; mujoco.mj_kinematics(cv.m, d); w = d.xpos[cv.m.body('right_wrist').id]
        tip = min(float(d.site_xpos[cv.m.site(n).id][2]) for n in ('right_thumb_tip', 'right_index_tip')) - cv.ztab
        trav = np.abs(np.r_[s['arm_q']]-arm).max()
        print(f'survey pose = reference frame {a.survey_frame} ({a.survey_frame/100:.2f} s): left wrist (scene right_wrist) {np.round(w, 3).tolist()}, thumb / index tips '
              f'{tip*100:.1f} cm above the table at the nominal place; arm travel {trav:.3f} rad, ~{trav/a.speed:.1f} s')
        if mode_name(s) != 'hold': sys.exit(f'bridge in {mode_name(s)}, need hold')
        if not a.yes and input('move the left arm and hand to the survey pose? [y/N] ').strip().lower() != 'y': sys.exit('not moving')
        link.send(PR.CMD_GOTO, arm_q=np.stack([arm]*2), hand_q=np.stack([hand]*2), arm_speed=a.speed, hand_speed=.5)
        t0 = time.monotonic(); seen = False
        while True:
            s = link.state(wait=.05); m_ = mode_name(s); seen |= m_ == 'goto'
            if m_ in ('fault', 'estop'): sys.exit(f'bridge {m_}: {s["fault"].decode()}')
            if seen and m_ == 'hold' and s['goto_done']: break
            if time.monotonic()-t0 > trav/a.speed*2+10: sys.exit('move timed out')
        time.sleep(.8); s = link.state(wait=.05); fill(s); print(f'at the survey pose: arm error {np.abs(s["arm_q"]-arm).max():.3f} rad')
    if a.start_meas: dm0, th0, meas = np.zeros(2), 0., None; print('start measurement: wide search from the NOMINAL place')
    else:
        if not a.meas: sys.exit('--meas (check mode) or --start-meas OUT_DIR')
        meas = DirectMeasurement.from_p01_start(json.loads(Path(a.meas).read_text())); dm0 = np.array([meas.dx, meas.dy]); th0 = meas.dyaw
        print(f'head camera: dx {meas.dx*1e3:+.1f} dy {meas.dy*1e3:+.1f} mm, dyaw {math.degrees(th0):+.2f} deg')
    host, port = a.jetson.rsplit(':', 1); cams = WC.JetsonWristCams(None, a.serial, host=host, port=int(port)); cams.start()
    rows = []; last = None; zs = []
    while len(rows) < a.frames:
        cams.latest(); fr = cams.full(a.serial)
        if fr is None or fr['n'] == last: time.sleep(.01); continue
        last = fr['n']; fill(link.state(wait=0.))
        r = cv.measure(fr['z'], fr['K'], q, dm0, th0, dm0, th0, wide=bool(a.start_meas)); zs.append(fr['z'])
        rows.append([r['dxy'][0], r['dxy'][1], r['dyaw'], r['vis_px'], r['ok'], r['ms'], r['frac'], r['support']])
        print(f"frame {fr['n']:6d}: dx {r['dxy'][0]*1e3:+6.1f} dy {r['dxy'][1]*1e3:+6.1f} mm dyaw {math.degrees(r['dyaw']):+6.2f} deg  visible {r['vis_px']:4.0f} px "
              f"supported {r['frac']:.2f} ({r['support']:.0f} pts)  {'ok' if r['ok'] else 'REJECTED: '+r['why']}  {r['ms']:.0f} ms", flush=True)
    cams.stop(); R = np.array(rows, float); Kf = np.asarray(fr['K'])
    good = R[(R[:, 6] >= .8) & (R[:, 7] >= 300)] if a.start_meas else R[R[:, 4] > 0]
    if not len(good): sys.exit(f'no usable frame ({len(R)}): supported fraction {R[:, 6].round(2).tolist()}, points {R[:, 7].round().tolist()}')
    med = np.median(good[:, :3], 0); sd = good[:, :3].std(0)
    print(f'{len(good)}/{len(R)} frames used: median dx {med[0]*1e3:+.1f} dy {med[1]*1e3:+.1f} mm dyaw {math.degrees(med[2]):+.2f} deg; sd {sd[0]*1e3:.1f} / {sd[1]*1e3:.1f} mm / '
          f'{math.degrees(sd[2]):.2f} deg' + (f'; CV - head camera {(med[0]-meas.dx)*1e3:+.1f} / {(med[1]-meas.dy)*1e3:+.1f} mm / {math.degrees(med[2]-th0):+.2f} deg' if meas else ''))
    if a.start_meas:
        out = Path(a.start_meas); out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out/'wrist_frames.npz', rows=R, q=q, depth=np.round(np.asarray(zs)*1000).astype(np.uint16), K=Kf)
        overlay_png(out/'fit.png', zs[-1], Kf, cv, q, med[:2], med[2])
        warn = []
        if np.hypot(med[0], med[1]) > .06 or abs(math.degrees(med[2])) > 20: warn.append('pipette outside the trained range (+-60 mm, +-20 deg)')
        if sd[0] > .003 or sd[1] > .003 or math.degrees(sd[2]) > 1.5: warn.append(f'wrist CV frames disagree (sd {sd[0]*1e3:.1f} / {sd[1]*1e3:.1f} mm, {math.degrees(sd[2]):.1f} deg)')
        mj = {'kind': 'p01_pickup', 'capture': str(out/'wrist_frames.npz'), 'source': 'wrist D405 (deploy/wrist_cv.py --start-meas; the head camera was down)',
              'task': str(a.task), 'stand': [float(med[0]), float(med[1]), float(med[2])], 'rack': [0., 0., 0.], 'obj_right': [float(med[0]), float(med[1]), 0., float(med[2])],
              'obj_left': [0., 0., 0., 0.], 'table_dz': 0., 'warnings': warn, 'survey_frame': a.survey_frame, 'frames_used': int(len(good)),
              'sd_m_rad': sd.tolist(), 'q54': q.tolist()}
        (out/'measurement.json').write_text(json.dumps(mj, indent=1)); print('wrote', out/'measurement.json', 'and', out/'fit.png', '| warnings:', warn or 'none')
    if a.out: np.savez_compressed(a.out, rows=R, q=q, depth=np.asarray(zs[-3:]), K=Kf)


if __name__ == '__main__':
    main()
