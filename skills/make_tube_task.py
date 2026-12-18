"""(12-12, user: "retarget on clip 3, extend the current pipeline to more different object (tubes)") Copy a pipette task and put the capped
50 mL tube (assets/tube50, skills/make_tube50.py) where the pipette was, so that everything that asks the scene for "the object" - the dual
RGB-D retarget (skills/dual_rgbd), skills/build_video_ref.py, the renderers - works on the tube:
  right_object   keeps its name, free joint (right_object_joint), rest place and its two sites; its frame becomes the tube's:
                 origin at the TIP, +z toward the cap (site right_object_tip = the tip, right_object_cap = the top of the cap)
  shape          visual: the tube50 body + cap meshes (group 1). Collision (group 3): cone = one convex mesh, body = cylinder, cap = cylinder,
                 solid and smooth (the hollow 49 + 25 piece model in assets/tube50 is for the cap coming off; here the cap is closed and fused)
  mass           tube + cap of assets/tube50 as one rigid body (empty tube; --fill-ml adds water as a point-symmetric column)
  plunger        the pipette's plunger chain (pc_x .. plunger_carrier, pipette_plunger) and its weld are removed -> nq 75 -> 68
  contacts       every explicit pair (other geom, pipette geom) becomes (other geom, each of the 3 tube geoms) with that geom's pair settings
  home_grip.npz  the v15m home state on the new joint list (skills/make_skill_starts._init reads it instead of tracker/grips/..._v15m.npz)
  reference.npz  only what _init needs: ctrl_sim (home command) and pipette_rest (the object's rest pose)
  object.json    what the retarget pipeline needs to know about the object (skills/dual_rgbd/pip_model.py): profile, colour part, priors
The other hand's tube (left_object) stays as it is.
   .venv-rl-head/bin/python -I skills/make_tube_task.py tasks/task_p01L4vtecG_left_take4_rp tasks/task_p01L4vtecG_left_take4_tube50"""
import argparse, json, shutil
from pathlib import Path
import numpy as np, mujoco

ROOT = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser(); p.add_argument('src'); p.add_argument('dst'); p.add_argument('--tube', default='assets/tube50')
p.add_argument('--fill-ml', type=float, default=0., help='water in the tube (mass only)'); p.add_argument('--force', action='store_true'); a = p.parse_args()
src, dst, tube = (ROOT/a.src).resolve(), (ROOT/a.dst).resolve(), (ROOT/a.tube).resolve()
assert src.parent == dst.parent, 'keep the same folder depth (the scene uses ../../assets paths)'
if dst.exists():
    assert a.force, f'{dst} exists (--force to overwrite)'
    shutil.rmtree(dst)
dst.mkdir(parents=True)
rep = json.loads((tube/'tube50_report.json').read_text()); mm = 1e-3; M_, D_, A_ = rep['measured_mm'], rep['derived_mm'], rep['assumed']
R, RC, HK, ZC, HC, RT = M_['body_od']/2*mm, M_['cap_od']/2*mm, D_['cone_h']*mm, M_['tip_to_cap_underside']*mm, M_['cap_h']*mm, A_['tip_r_mm']*mm; ZT = ZC+HC

# ---- mass of the closed tube as one body, from the tube50 model's own bodies
mt = mujoco.MjModel.from_xml_path(str(tube/'scene_tube50.xml')); dt = mujoco.MjData(mt); mujoco.mj_forward(mt, dt)
t0 = dt.xpos[mt.body('tube50').id].copy(); parts = []
for b in ('tube50', 'tube50_thread', 'tube50_cap'):
    i = mt.body(b).id; Rb = dt.ximat[i].reshape(3, 3); parts.append((float(mt.body_mass[i]), dt.xipos[i]-t0, Rb@np.diag(mt.body_inertia[i])@Rb.T))
if a.fill_ml > 0:   # water column inside the straight part, from the cone top up
    h = a.fill_ml*1e-6/(np.pi*(R-A_['wall_mm']*mm)**2); mw = a.fill_ml*1e-3; rw = R-A_['wall_mm']*mm
    parts.append((mw, np.array([0, 0, HK+h/2]), np.diag([mw*(rw**2/4+h**2/12)]*2+[mw*rw**2/2])))
mass = sum(q[0] for q in parts); com = sum(q[0]*q[1] for q in parts)/mass
I = sum(Ib+q*((c-com)@(c-com)*np.eye(3)-np.outer(c-com, c-com)) for q, c, Ib in parts); assert np.allclose(I, np.diag(np.diag(I)), atol=1e-9)

# ---- the scene
sp = mujoco.MjSpec.from_file(str(src/'scene.xml')); m = sp.compile(); ob = sp.body('right_object')
root = m.body('plunger_carrier').id
while m.body_parentid[root] != 0: root = m.body_parentid[root]
gone_b = {m.body(i).name for i in range(m.nbody) if i == root or root in [m.body_parentid[i]]}; b = m.body('plunger_carrier').id
while b != 0: gone_b.add(m.body(b).name); b = m.body_parentid[b]
gone_b.add('pipette_plunger'); old = {m.geom(g).name for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name in gone_b | {'right_object'}}
old_mesh = {m.mesh(m.geom_dataid[g]).name for g in range(m.ngeom) if m.geom(g).name in old and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH}
partner = {}   # other geom -> the settings of its first pair with the pipette
for pr in list(sp.pairs):
    g1, g2 = pr.geomname1, pr.geomname2
    if g1 in old or g2 in old:
        o = g2 if g1 in old else g1
        if o not in old: partner.setdefault(o, dict(condim=pr.condim, friction=np.array(pr.friction), solref=np.array(pr.solref), solimp=np.array(pr.solimp), margin=pr.margin, gap=pr.gap, solreffriction=np.array(pr.solreffriction)))
        sp.delete(pr)
for e in list(sp.equalities):
    if e.name == 'plunger_carrier_weld': sp.delete(e)
for e in list(sp.excludes):
    if e.bodyname1 in gone_b or e.bodyname2 in gone_b: sp.delete(e)
sp.delete(sp.body(m.body(root).name))
for g in list(ob.geoms): sp.delete(g)
used = {g.meshname for g in sp.geoms if g.meshname}
for ms in list(sp.meshes):
    if ms.name in old_mesh and ms.name not in used: sp.delete(ms)
(dst/'meshes_tube50').mkdir()
for f in ('tube50_body.obj', 'tube50_cap.obj'): shutil.copy(tube/f, dst/'meshes_tube50'/f)
for nm, rgba in (('tube50_clear', [.86, .92, .96, .38]), ('tube50_blue', [.08, .20, .78, 1.])):
    mat = sp.add_material(); mat.name = nm; mat.rgba = rgba; mat.specular = .25; mat.shininess = .6
for nm in ('tube50_body', 'tube50_cap'): ms = sp.add_mesh(); ms.name = nm; ms.file = f'meshes_tube50/{nm}.obj'; ms.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
NS = 48; ang = np.linspace(0, 2*np.pi, NS, endpoint=False); cone = np.array([[r*np.cos(t), r*np.sin(t), z] for z, r in ((0., RT), (HK, R)) for t in ang])
ms = sp.add_mesh(); ms.name = 'tube50_cone_col'; ms.uservert = cone.ravel().tolist()


def geom(name, **kw):
    g = ob.add_geom(); g.name = name
    for k, v in kw.items(): setattr(g, k, v)
    return g


VIS = dict(type=mujoco.mjtGeom.mjGEOM_MESH, contype=0, conaffinity=0, group=1, mass=0.)
geom('tube50_visual', meshname='tube50_body', material='tube50_clear', **VIS); geom('tube50_cap_visual', meshname='tube50_cap', material='tube50_blue', pos=[0, 0, ZC], **VIS)
COL = dict(contype=2, conaffinity=1, group=3, mass=0., rgba=[.5, .5, .5, 1.])
geom('right_object_tube_cone', type=mujoco.mjtGeom.mjGEOM_MESH, meshname='tube50_cone_col', **COL)
geom('right_object_tube_body', type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[R, (ZC-HK)/2, 0], pos=[0, 0, (ZC+HK)/2], **COL)
geom('right_object_tube_cap', type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[RC, HC/2, 0], pos=[0, 0, ZC+HC/2], **COL)
NEW = ['right_object_tube_cone', 'right_object_tube_body', 'right_object_tube_cap']
for o, s_ in partner.items():
    for g in NEW:
        pr = sp.add_pair(); pr.geomname1, pr.geomname2 = o, g
        for k, v in s_.items(): setattr(pr, k, v)
ob.mass = mass; ob.ipos = com; ob.inertia = np.diag(I); ob.iquat = [1, 0, 0, 0]; ob.explicitinertial = True
sp.site('right_object_tip').pos = [0, 0, 0]; sp.site('right_object_cap').pos = [0, 0, ZT]
for f in sorted({ms.file for ms in sp.meshes if ms.file} | {tx.file for tx in sp.textures if tx.file}):   # task-local files the scene still uses (hand / furniture meshes of the source task)
    if not f.startswith('..') and not Path(f).is_absolute() and not (dst/f).exists(): (dst/f).parent.mkdir(parents=True, exist_ok=True); shutil.copy(src/f, dst/f)
sp.modelfiledir = str(dst); xml = sp.to_xml(); (dst/'scene.xml').write_text(xml)
m2 = mujoco.MjModel.from_xml_path(str(dst/'scene.xml')); d2 = mujoco.MjData(m2)

# ---- home state on the new joint list, rest pose, home command
g15 = np.load(ROOT/'tracker/grips/p01_left4v_final_v15m.npz', allow_pickle=True); q = m2.qpos0.copy(); qs = np.asarray(g15['qpos'], float)
for j in range(m2.njnt):
    js = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, m2.joint(j).name); assert js >= 0, m2.joint(j).name
    n_ = {0: 7, 1: 4, 2: 1, 3: 1}[int(m2.jnt_type[j])]; q[m2.jnt_qposadr[j]:m2.jnt_qposadr[j]+n_] = qs[m.jnt_qposadr[js]:m.jnt_qposadr[js]+n_]
O = np.asarray(g15['O'], float).copy(); O[:3, :3] = np.eye(3)   # the tube upright (cap up) at the pipette's hold place; its tip there
oq = m2.jnt_qposadr[m2.body('right_object').jntadr[0]]; q[oq:oq+3] = O[:3, 3]; q[oq+3:oq+7] = [1, 0, 0, 0]
np.savez_compressed(dst/'home_grip.npz', qpos=q, O=O, info=json.dumps(dict(source='skills/make_tube_task.py', note='v15m home state (arm, both hands, the other objects) on this scene; the tube upright with its tip at the v15m hold place. The fingers are the PIPETTE grip: a seed posture, not a tube grip')))
r = np.load(src/'reference.npz', allow_pickle=True)
rest = np.eye(4); rest[:3, 3] = np.asarray(r['pipette_rest'])[:3, 3]; rest[:3, :3] = np.array([[0, 0, 1.], [0, 1, 0], [-1, 0, 0]]).T   # lying on the table, axis along world x
ztab = float(np.asarray(r['pipette_rest'])[2, 3])-.0123; rest[2, 3] = ztab+RC   # the pipette rests with its axis ~12.3 mm above the table (half its thickness)
np.savez_compressed(dst/'reference.npz', ctrl_sim=np.asarray(r['ctrl_sim'])[:1], pipette_rest=rest, actuator_names=r['actuator_names'])
obj = dict(name='tube50', label='50 mL tube', kind='revolve', note='closed 50 mL screw-cap tube; frame: origin at the tip, +z toward the cap (m)',
           profile=[[0., RT], [HK, R], [ZC, R], [ZC, RC], [ZT, RC]],       # outer radius along z: (z, r) corners; the cap is the last step
           z_top=ZT, centre=[0., 0., ZT/2], symmetric=True,
           # the coloured part = the blue cap. hsv: OpenCV hue lo / hi, saturation min, value min per camera, read off the 12-11 tube takes (the RealSense image
           # is bluish: the board's black squares pass a laxer rule; the blue tube rack on the desk has the cap's colour: drop_static)
           colour=dict(part='cap', z=[ZC, ZT], r=RC, hsv=dict(rs=[94, 112, 180, 100], zed=[100, 122, 120, 60]), drop_static=True, in_hand=True),   # drop_static: ignore blue that stays put all take (the rack); in_hand: blue pixels inside the hand outline are the cap, not the hand
           # tracker hinges: centre this far above the table, axis z component (0 = the cap never below the tip), blue pixels this far above the table and this near the palm
           z_ctr_min=.025, up_min=0., blue_zmin=.03, blue_rad=.13, mass_g=round(mass*1e3, 2), com_z_mm=round(float(com[2])*1e3, 2))
(dst/'object.json').write_text(json.dumps(obj, indent=1))
t = json.loads((src/'task.json').read_text())
t = dict(mode=t.get('mode'), created='skills/make_tube_task.py', from_task=str(src.relative_to(ROOT)), object='tube50', robot_base=t.get('robot_base'), sim_dt=t.get('sim_dt'),
         tube50=dict(args=vars(a), mass_g=round(mass*1e3, 2), com_z_mm=round(float(com[2])*1e3, 2), diaginertia=[float('%.4g' % v) for v in np.diag(I)], dims_mm=dict(body_od=2*R/mm, cap_od=2*RC/mm, cone_h=HK/mm, cap_underside=ZC/mm, top=ZT/mm),
                     collision=NEW, pairs_with=len(partner), removed_bodies=sorted(gone_b), note='geometry and mass from assets/tube50 (skills/make_tube50.py); cap closed and fused'))
(dst/'task.json').write_text(json.dumps(t, indent=1))
mujoco.mj_resetData(m2, d2); d2.qpos[:] = q; mujoco.mj_forward(m2, d2)
print('wrote', dst, '| nq %d -> %d, bodies %d -> %d, geoms %d -> %d, meshes %d -> %d, pairs %d -> %d (%d other geoms x 3)' % (m.nq, m2.nq, m.nbody, m2.nbody, m.ngeom, m2.ngeom, m.nmesh, m2.nmesh, m.npair, m2.npair, len(partner)))
print('tube: mass %.1f g, centre of mass %.1f mm from the tip, inertia %s | removed %s' % (mass*1e3, com[2]*1e3, np.diag(I).round(8).tolist(), sorted(gone_b)))
print('home: tube tip at', d2.xpos[m2.body('right_object').id].round(3), 'wrist at', d2.xpos[m2.body('right_wrist').id].round(3), '| contacts at home', d2.ncon)
