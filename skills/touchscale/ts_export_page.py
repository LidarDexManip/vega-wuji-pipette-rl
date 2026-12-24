"""(12-18) Data for the TouchScale pinch -> grasp page (skills/touchscale/page/index.html): the hand + pipette meshes, per retarget variant
the pose of every shown body per frame in a table frame (z up; the head camera motion from ego.npz is taken out), the glove forces and
per-link contact status per frame, and the summary numbers.
   cd WORK && MUJOCO_GL=egl .venv-rl-head/bin/python -I ts_export_page.py SITE_DIR 116:197 NAME=RET.npz [NAME=RET.npz ...]
-> SITE_DIR/scene3d.json (base64 float32 vertices in the body frame + uint32 triangles), SITE_DIR/pose_<k>.json (base64 float32
   [frames, bodies, 7] = position + quaternion wxyz), SITE_DIR/clip.json (everything else)."""
import argparse, base64, json, sys
from pathlib import Path
import numpy as np, mujoco
from scipy.spatial.transform import Rotation as Rot
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'dual_rgbd'))
import ts as T, pip_model as pm

p = argparse.ArgumentParser(); p.add_argument('site'); p.add_argument('frames'); p.add_argument('rets', nargs='+'); p.add_argument('--touch-mm', type=float, default=1.); p.add_argument('--apart-mm', type=float, default=3.)
p.add_argument('--on', type=float, default=.3); p.add_argument('--on-palm', type=float, default=.15); p.add_argument('--off', type=float, default=.1); a = p.parse_args()
SITE = Path(a.site).resolve(); SITE.mkdir(parents=True, exist_ok=True); f0, f1 = [int(q) for q in a.frames.split(':')]; FR = list(range(f0, f1))
m = mujoco.MjModel.from_xml_path(str(pm.TASK/'scene.xml')); d = mujoco.MjData(m); wb, ob = m.body('right_wrist').id, m.body('right_object').id
hand = set()
for b in range(m.nbody):
    x = b
    while x not in (0, wb): x = m.body_parentid[x]
    if x == wb: hand.add(b)
PADS = [0, 1, 2, 3, 4, 5, 7, 8, 9, 11, 12, 13, 15, 16, 18]
NAMES = {0: 'thumb tip', 1: 'thumb middle', 2: 'thenar', 3: 'index tip', 4: 'index middle', 5: 'index base', 7: 'middle tip', 8: 'middle middle', 9: 'middle base', 11: 'ring tip', 12: 'ring middle', 13: 'ring base', 15: 'little tip', 16: 'little middle', 18: 'hypothenar'}
PADB = {0: 'right_thumb_distal', 1: 'right_thumb_middle', 3: 'right_index_finger_distal', 4: 'right_index_finger_middle', 5: 'right_index_finger_proximal', 7: 'right_middle_finger_distal', 8: 'right_middle_finger_middle',
        9: 'right_middle_finger_proximal', 11: 'right_ring_finger_distal', 12: 'right_ring_finger_middle', 13: 'right_ring_finger_proximal', 15: 'right_pinky_distal', 16: 'right_pinky_middle', 2: 'right_wrist', 18: 'right_wrist'}
ORANGE = ('hook', 'eject_button', 'plunger_cap'); bodies, parts, verts, faces, nv, nf = [], [], [], [], 0, 0
for g in range(m.ngeom):
    b = int(m.geom_bodyid[g])
    if b not in hand | {ob} or m.geom_group[g] != 1 or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH: continue
    me = m.geom_dataid[g]; v = m.mesh_vert[m.mesh_vertadr[me]:m.mesh_vertadr[me]+m.mesh_vertnum[me]].astype(np.float64); f = m.mesh_face[m.mesh_faceadr[me]:m.mesh_faceadr[me]+m.mesh_facenum[me]]
    Rg = np.zeros(9); mujoco.mju_quat2Mat(Rg, m.geom_quat[g]); v = v@Rg.reshape(3, 3).T+m.geom_pos[g]
    if b not in bodies: bodies.append(b)
    nm = m.geom(g).name; bn = m.body(b).name; pads = [k for k in PADS if PADB[k] == bn]
    col = (.86, .76, .64) if b in hand else (.2, .45, .85) if any(s in nm for s in ORANGE) else (.9, .91, .93)
    if b == ob and any(s in nm for s in ('shaft', 'base', 'flare', 'flange', 'nose')): col = (.3, .52, .75)
    parts.append(dict(body=bodies.index(b), color=[round(c, 3) for c in col], v0=nv, nv=len(v), f0=nf, nf=len(f), kind='hand' if b in hand else 'object', pads=pads))
    verts.append(v.astype(np.float32)); faces.append(f.astype(np.uint32)); nv += len(v); nf += len(f)
b64 = lambda x: base64.b64encode(np.ascontiguousarray(x).tobytes()).decode()
(SITE/'scene3d.json').write_text(json.dumps(dict(data=b64(np.concatenate(verts))+b64(np.concatenate(faces)), nvert=nv, nface=nf)))
fj = [int(m.actuator(i).trnid[0]) for i in range(7, 27)]; fadr = np.array([m.jnt_qposadr[j] for j in fj]); oq = m.jnt_qposadr[m.body_jntadr[ob]]
EG = np.load(T.S/'ego.npz'); EF = [int(v) for v in EG['frames']]; PW = np.load(T.S/'pip_cam.npz'); PF = [int(v) for v in PW['frames']]
OW = []
for i in FR:   # pipette in the table frame
    Pc = np.eye(4); x = PW['x'][PF.index(i)]; Pc[:3, :3] = Rot.from_rotvec(x[:3]).as_matrix(); Pc[:3, 3] = x[3:]; OW.append(EG['T_w_c'][EF.index(i)]@Pc)
OW = np.array(OW); ctr = (OW[:, :3, :3]@pm.CTR+OW[:, :3, 3]).mean(0); ctr[2] = 0.; OW[:, :3, 3] -= ctr   # origin under the pipette's mean position, on the table
TZ = np.load(T.S/'tactile.npz'); tfr = [int(v) for v in TZ['frames']]; F = np.array([[float(TZ[f'force_{k}'][tfr.index(i)]) for k in PADS] for i in FR])
thr = np.array([a.on_palm if k in (2, 18) else a.on for k in PADS]); ON = F > thr; OFF = F < a.off
TC = np.array([EG['T_w_c'][EF.index(i)] for i in FR])   # head camera in the same frame: the page opens from its mean view
camv = dict(pos=np.round(TC[:, :3, 3].mean(0)-ctr, 4).tolist(), fwd=np.round(TC[:, :3, 2].mean(0), 4).tolist(), up=np.round(-TC[:, :3, 1].mean(0), 4).tolist())
out = dict(frames=FR, fps=30, head_cam=camv, pads=[dict(id=k, name=NAMES[k], body=bodies.index(m.body(PADB[k]).id)) for k in PADS], force=np.round(F, 3).tolist(), on=ON.astype(int).tolist(), off=OFF.astype(int).tolist(),
           nbody=len(bodies), parts=parts, wrist=bodies.index(wb), object=bodies.index(ob), variants=[], thresholds=dict(touch_mm=a.touch_mm, apart_mm=a.apart_mm, on=a.on, on_palm=a.on_palm, off=a.off))
for k, s in enumerate(a.rets):
    nm, fn = s.split('=', 1); z = np.load(fn, allow_pickle=True); vf = [int(v) for v in z['video_frames']]; X = z['touch']; G = z['pad_link_gap_mm']; P = np.zeros((len(FR), len(bodies), 7), np.float32)
    for j, i in enumerate(FR):
        x = X[vf.index(i)]; d.qpos[:] = m.qpos0; d.qpos[fadr] = x[6:]; mujoco.mj_kinematics(m, d); Ww = np.eye(4); Ww[:3, :3] = d.xmat[wb].reshape(3, 3); Ww[:3, 3] = d.xpos[wb]
        Wp = np.eye(4); Wp[:3, :3] = Rot.from_rotvec(x[:3]).as_matrix(); Wp[:3, 3] = x[3:6]; Om = Ww@np.linalg.inv(Wp)   # the object in the MuJoCo frame of this hand pose
        d.qpos[oq:oq+3] = Om[:3, 3]; qq = np.zeros(4); mujoco.mju_mat2Quat(qq, Om[:3, :3].reshape(-1)); d.qpos[oq+3:oq+7] = qq; mujoco.mj_kinematics(m, d)
        Gt = OW[j]@np.linalg.inv(Om)   # MuJoCo frame -> table frame
        for bi, b in enumerate(bodies):
            Mb = np.eye(4); Mb[:3, :3] = d.xmat[b].reshape(3, 3); Mb[:3, 3] = d.xpos[b]; Mb = Gt@Mb; P[j, bi, :3] = Mb[:3, 3]; q = Rot.from_matrix(Mb[:3, :3]).as_quat(); P[j, bi, 3:] = [q[3], q[0], q[1], q[2]]
    gap = np.array([G[vf.index(i)] for i in FR]); tc = gap < a.touch_mm; ap = gap > a.apart_mm
    status = np.where(ON & tc, 1, np.where(ON & ap, 2, np.where(ON, 3, np.where(OFF & tc, 4, np.where(tc, 5, 0)))))   # 1 both, 2 glove on / link apart, 3 glove on / link near, 4 glove off / link touching, 5 touching, glove unsure
    rec = (ON & tc).sum()/ON.sum(); miss = (ON & ap).sum()/ON.sum(); fc = (OFF & tc).sum()/OFF.sum(); dg = z['diag']; sel = [vf.index(i) for i in FR]; cost = z['touch_cost'][sel]
    (SITE/f'pose_{k}.json').write_text(json.dumps(dict(data=b64(P))))
    out['variants'].append(dict(name=nm, pose=f'pose_{k}.json', gap=np.round(gap, 1).tolist(), status=status.tolist(), recall=round(100*rec, 1), missed=round(100*miss, 1), false_contact=round(100*fc, 1),
                                kp2d_px=round(float(np.median(dg[sel, 6])), 1), tip_mm=round(float(np.median(dg[sel, 10])), 1), pen_mm=round(float(dg[sel, 0].min()), 1), mj_pen_mm=round(float(dg[sel, 12].min()), 1), cost8=int((cost > 8).sum())))
    print(nm, 'recall %.1f %% missed %.1f %% false contact %.1f %% | 2D %.1f px | cost>8 %d' % (100*rec, 100*miss, 100*fc, np.median(dg[sel, 6]), (cost > 8).sum()))
(SITE/'clip.json').write_text(json.dumps(out, separators=(',', ':'))); print('site', SITE, '| bodies', len(bodies), 'vertices', nv, 'triangles', nf, '| frames', len(FR))
