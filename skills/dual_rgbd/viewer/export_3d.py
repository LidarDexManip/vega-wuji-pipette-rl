"""3D data for the viewer page: the hand + object meshes and their pose per frame, so the page can show a reference clip as a scene the
mouse can orbit (user 12-14: "I can use mouse to rotate the view").
   python -I export_3d.py TASK_DIR VIEWER/data.json CLIP_ID=REF_PREFIX [CLIP_ID=REF_PREFIX ...] [--stride 2]
-> VIEWER/scene3d.json (float32 vertices in the body frame, then uint32 triangles), VIEWER/<clip>.pose.json (float32 [frames, bodies, 7] =
position + quaternion wxyz in the world, z up; each file = {"data": base64}, vertex and triangle blocks encoded separately and joined) and a `view3d` entry on those clips in data.json. The stride must be the one export_view.py
used for the clip (frame k of the page = reference step k*stride). The state per step is set as skills/render_video_ref.py does (set_ref);
colours as its --recolor: hand tan, object blue, hook pad / button / cap orange. Shown: the wrist subtree and the object body, group-1 meshes."""
import sys, json, base64, numpy as np, mujoco
from pathlib import Path
args = [a for a in sys.argv[1:] if not a.startswith('--')]; stride = int(sys.argv[sys.argv.index('--stride')+1]) if '--stride' in sys.argv else 2
if '--stride' in sys.argv: args.remove(str(stride)) if str(stride) in args else None
task, out = Path(args[0]), Path(args[1]); V = out.parent; clips = json.loads(out.read_text())
m = mujoco.MjModel.from_xml_path(str(task/'scene.xml')); d = mujoco.MjData(m); wb, ob = m.body('right_wrist').id, m.body('right_object').id
_id = lambda t, n: mujoco.mj_name2id(m, t, n)
keep = {ob} | ({_id(mujoco.mjtObj.mjOBJ_BODY, n) for n in ('plunger_carrier', 'pipette_plunger')}-{-1}); hand = set()
for b in range(m.nbody):
    x = b
    while x not in (0, wb): x = m.body_parentid[x]
    if x == wb: hand.add(b)
ORANGE = ('hook', 'eject_button', 'plunger_cap', 'visual_4_body', 'visual_4_cap', 'tube50_cap')
bodies, parts, verts, faces, nv, nf = [], [], [], [], 0, 0
for g in range(m.ngeom):
    b = int(m.geom_bodyid[g])
    if b not in keep | hand or m.geom_group[g] != 1 or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH: continue
    me = m.geom_dataid[g]; v = m.mesh_vert[m.mesh_vertadr[me]:m.mesh_vertadr[me]+m.mesh_vertnum[me]].astype(np.float64); f = m.mesh_face[m.mesh_faceadr[me]:m.mesh_faceadr[me]+m.mesh_facenum[me]]
    Rg = np.zeros(9); mujoco.mju_quat2Mat(Rg, m.geom_quat[g]); v = v@Rg.reshape(3, 3).T+m.geom_pos[g]   # into the body frame
    if b not in bodies: bodies.append(b)
    nm = m.geom(g).name; col = (.88, .74, .6) if b in hand else (1., .55, .1) if any(s in nm for s in ORANGE) else (.25, .55, .95)
    parts.append(dict(body=bodies.index(b), color=[round(c, 3) for c in col], v0=nv, nv=len(v), f0=nf, nf=len(f), kind='hand' if b in hand else 'object'))
    verts.append(v.astype(np.float32)); faces.append(f.astype(np.uint32)); nv += len(v); nf += len(f)
b64 = lambda a: base64.b64encode(a.tobytes()).decode()   # the artifact host serves no .bin files: binary arrays go as base64 inside JSON
(V/'scene3d.json').write_text(json.dumps(dict(data=b64(np.concatenate(verts))+b64(np.concatenate(faces)))))
fin = [i for i in range(m.nu) if m.actuator(i).name.startswith('r_')]; fq = np.array([m.jnt_qposadr[m.actuator_trnid[i, 0]] for i in fin]); oq = m.jnt_qposadr[m.body_jntadr[ob]]
aq = np.array([m.jnt_qposadr[m.actuator_trnid[i, 0]] for i in range(m.nu) if m.actuator(i).name.startswith('R_arm')]); pc = _id(mujoco.mjtObj.mjOBJ_JOINT, 'pc_x'); pc = m.jnt_qposadr[pc] if pc >= 0 else None
from scipy.spatial.transform import Rotation as Rot
for a in args[2:]:
    cid, pre = a.split('=', 1); R = np.load(pre+'_ref.npz', allow_pickle=True); St = np.load(pre+'_start.npz', allow_pickle=True); Lp, LR, qf = R['Lp'], R['LR'], R['qf']; QA = R['qarm'] if 'qarm' in R.files else None
    q0 = St['qpos'][0].astype(float); d.qpos[:] = q0; mujoco.mj_kinematics(m, d); W0 = np.eye(4); W0[:3, :3] = d.xmat[wb].reshape(3, 3); W0[:3, 3] = d.xpos[wb]
    ks = np.arange(0, len(qf), stride); P = np.zeros((len(ks), len(bodies), 7), np.float32)
    for i, k in enumerate(ks):
        d.qpos[:] = q0; d.qpos[fq] = qf[k]; L = np.eye(4); L[:3, :3] = LR[k]; L[:3, 3] = Lp[k]; Wk = W0
        if QA is not None: d.qpos[aq] = QA[k]; mujoco.mj_kinematics(m, d); Wk = np.eye(4); Wk[:3, :3] = d.xmat[wb].reshape(3, 3); Wk[:3, 3] = d.xpos[wb]
        O = Wk@L; d.qpos[oq:oq+3] = O[:3, 3]; qq = np.zeros(4); mujoco.mju_mat2Quat(qq, O[:3, :3].reshape(-1)); d.qpos[oq+3:oq+7] = qq
        if pc is not None: d.qpos[pc:pc+3] = O[:3, 3]; d.qpos[pc+3:pc+6] = Rot.from_matrix(O[:3, :3]).as_euler('XYZ')
        mujoco.mj_kinematics(m, d); P[i, :, :3] = d.xpos[bodies]; P[i, :, 3:] = d.xquat[bodies]
    c = next(c for c in clips if c['id'] == cid); assert c['frames'] == len(ks), (cid, c['frames'], len(ks), 'stride differs from export_view.py')
    (V/f'{cid}.pose.json').write_text(json.dumps(dict(data=b64(P)))); ctr = P[:, :, :3].reshape(-1, 3)
    c['view3d'] = dict(mesh='scene3d.json', pose=f'{cid}.pose.json', nbody=len(bodies), nvert=nv, nface=nf, parts=parts, centre=np.round(.5*(ctr.min(0)+ctr.max(0)), 4).tolist(),
                       wrist=bodies.index(wb), object=bodies.index(ob), palm=np.round(W0[:3, :3]@np.array([0., -1., 0.]), 3).tolist())
    print(cid, 'frames', len(ks), 'bodies', len(bodies), 'pose %.0f KB' % (P.nbytes/1e3))
out.write_text(json.dumps(clips, separators=(',', ':'))); print('scene3d.json %.1f MB (before base64): %d parts, %d vertices, %d triangles' % ((nv*12+nf*12)/1e6, len(parts), nv, nf))
