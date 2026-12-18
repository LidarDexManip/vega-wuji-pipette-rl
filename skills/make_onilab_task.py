"""(12-14, user: "could you use this new pipette model for future runs? ~/Downloads/ONiLAB-model/") Copy the pipette task and put the
ONiLAB 0.5-10 uL model (ONiLAB.xml of that folder: 21 display meshes, 102 convex collision pieces, one rigid body, 90 g) where the
pipette was, for the dual RGB-D retarget (skills/dual_rgbd), skills/build_video_ref.py, the renderers and the MPPI step.
  frame          right_object keeps the pipette frame of the _rp task: barrel (nozzle) axis at x = -7.75 mm, +x = the hook side, +z toward the
                 plunger, nozzle end at z = -127 mm. The ONiLAB file has its origin on the nozzle axis at the white lower shoulder (body
                 bottom), so every ONiLAB part is moved by OFF = (-7.75, 0, -13.7) mm (no rotation: hook +x and shaft on z in both).
                 Every constant of skills/dual_rgbd/pip_model.py, hand_pose_grip.BARREL and the 12-11 take results keep their meaning.
  shape          display meshes -> geoms onilab_<part> (group 1, the file's colours); collision pieces -> right_object_onilab_<piece> (group 3),
                 with the contact settings of the _rp pipette's collision geoms (the file's solref 2.2 ms is for a 0.35 ms step)
  mass           90 g, centre of mass 47 mm above the shoulder, inertia diag (2.53e-4, 2.53e-4, 1e-5) kg m^2 (the file's estimates)
  plunger        one rigid body as in the file: the _rp plunger chain (pc_x .. plunger_carrier, pipette_plunger) and its weld are removed
  contacts       every explicit pair (other geom, old pipette geom) becomes (other geom, each new collision piece) with that pair's settings
  home_grip.npz  the v15m home state on the new joint list (pipette pose unchanged: same frame); reference.npz: ctrl_sim, pipette_rest
  object.json    kind mesh + the z marks of this pipette (pip_model reads them) + the display parts that are blue / nozzle
   .venv-rl-head/bin/python -I skills/make_onilab_task.py tasks/task_p01L4vtecG_left_take4_rp tasks/task_p01L4vtecG_left_take4_onilab"""
import argparse, json, shutil
from pathlib import Path
import numpy as np, mujoco

ROOT = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser(); p.add_argument('src'); p.add_argument('dst')
p.add_argument('--model', default=str(Path.home()/'Downloads/ONiLAB-model/ONiLAB.xml')); p.add_argument('--force', action='store_true'); a = p.parse_args()
src, dst, mfile = (ROOT/a.src).resolve(), (ROOT/a.dst).resolve(), Path(a.model).resolve()
assert src.parent == dst.parent, 'keep the same folder depth (the scene uses ../../assets paths)'
if dst.exists():
    assert a.force, f'{dst} exists (--force to overwrite)'
    shutil.rmtree(dst)
dst.mkdir(parents=True)
OFF = np.array([-.00775, 0., -.0137])

# ---- the new pipette
so = mujoco.MjSpec.from_file(str(mfile)); mo = so.compile(); pb = so.body('pipette')
assert np.allclose(mo.body_quat[mo.body('pipette').id], [1, 0, 0, 0])
gin = [g for g in so.geoms]; DISP = [g for g in gin if g.name.startswith('display_')]; COLS = [g for g in gin if not g.name.startswith('display_')]
assert len(DISP) == 21 and len(COLS) == 102, (len(DISP), len(COLS))

# ---- the scene: drop the old pipette (same as skills/make_tube_task.py)
sp = mujoco.MjSpec.from_file(str(src/'scene.xml')); m = sp.compile(); ob = sp.body('right_object')
gref = m.geom('right_object_20').id; CS = dict(condim=int(m.geom_condim[gref]), friction=m.geom_friction[gref].copy(), solref=m.geom_solref[gref].copy(),
                                               solimp=m.geom_solimp[gref].copy(), margin=float(m.geom_margin[gref]), contype=int(m.geom_contype[gref]), conaffinity=1)
root = m.body('plunger_carrier').id
while m.body_parentid[root] != 0: root = m.body_parentid[root]
gone_b = {m.body(i).name for i in range(m.nbody) if i == root or root in [m.body_parentid[i]]}; b = m.body('plunger_carrier').id
while b != 0: gone_b.add(m.body(b).name); b = m.body_parentid[b]
gone_b.add('pipette_plunger'); old = {m.geom(g).name for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name in gone_b | {'right_object'}}
old_mesh = {m.mesh(m.geom_dataid[g]).name for g in range(m.ngeom) if m.geom(g).name in old and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH}
partner = {}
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

# ---- put the ONiLAB parts in
src_mesh = {ms.name: ms for ms in so.meshes}


def add_mesh(nm):
    s_ = src_mesh[nm]; ms = sp.add_mesh(); ms.name = 'onilab_'+nm; ms.uservert = list(s_.uservert); ms.userface = list(s_.userface)
    if len(s_.usernormal): ms.usernormal = list(s_.usernormal)
    if len(s_.userfacenormal): ms.userfacenormal = list(s_.userfacenormal)
    ms.scale = s_.scale; return ms.name


NEW = []
for g in DISP:
    n = ob.add_geom(); n.name = 'onilab_'+g.name[len('display_'):]; n.type = mujoco.mjtGeom.mjGEOM_MESH; n.meshname = add_mesh(g.meshname)
    n.pos = np.asarray(g.pos)+OFF; n.quat = g.quat; n.rgba = g.rgba; n.group = 1; n.contype = 0; n.conaffinity = 0; n.mass = 0.
for g in COLS:
    n = ob.add_geom(); n.name = 'right_object_onilab_'+g.name; n.type = mujoco.mjtGeom.mjGEOM_MESH; n.meshname = add_mesh(g.meshname)
    n.pos = np.asarray(g.pos)+OFF; n.quat = g.quat; n.rgba = [.5, .5, .5, 1.]; n.group = 3; n.mass = 0.
    for k, v in CS.items(): setattr(n, k, v)
    NEW.append(n.name)
for o, s_ in partner.items():
    for g in NEW:
        pr = sp.add_pair(); pr.geomname1, pr.geomname2 = o, g
        for k, v in s_.items(): setattr(pr, k, v)
ib = mo.body('pipette').id; ob.mass = float(mo.body_mass[ib]); ob.ipos = mo.body_ipos[ib]+OFF; ob.inertia = mo.body_inertia[ib].copy(); ob.iquat = mo.body_iquat[ib].copy(); ob.explicitinertial = True
ztop = max(float(np.asarray(src_mesh[g.meshname].uservert).reshape(-1, 3)[:, 2].max()) for g in COLS if 'plunger_cap' in g.name)
sp.site('right_object_tip').pos = OFF+[0, 0, -.11329]; sp.site('right_object_cap').pos = OFF+[0, 0, ztop]
for f in sorted({ms.file for ms in sp.meshes if ms.file} | {tx.file for tx in sp.textures if tx.file}):
    if not f.startswith('..') and not Path(f).is_absolute() and not (dst/f).exists(): (dst/f).parent.mkdir(parents=True, exist_ok=True); shutil.copy(src/f, dst/f)
sp.modelfiledir = str(dst); (dst/'scene.xml').write_text(sp.to_xml())
m2 = mujoco.MjModel.from_xml_path(str(dst/'scene.xml')); d2 = mujoco.MjData(m2)

# ---- home state on the new joint list, rest pose, home command
g15 = np.load(ROOT/'tracker/grips/p01_left4v_final_v15m.npz', allow_pickle=True); q = m2.qpos0.copy(); qs = np.asarray(g15['qpos'], float)
for j in range(m2.njnt):
    js = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, m2.joint(j).name); assert js >= 0, m2.joint(j).name
    n_ = {0: 7, 1: 4, 2: 1, 3: 1}[int(m2.jnt_type[j])]; q[m2.jnt_qposadr[j]:m2.jnt_qposadr[j]+n_] = qs[m.jnt_qposadr[js]:m.jnt_qposadr[js]+n_]
O = np.asarray(g15['O'], float).copy()
np.savez_compressed(dst/'home_grip.npz', qpos=q, O=O, info=json.dumps(dict(source='skills/make_onilab_task.py', note='v15m home state on this scene; the pipette pose of v15m (same pipette frame as _rp)')))
r = np.load(src/'reference.npz', allow_pickle=True)
np.savez_compressed(dst/'reference.npz', ctrl_sim=np.asarray(r['ctrl_sim'])[:1], pipette_rest=np.asarray(r['pipette_rest']), actuator_names=r['actuator_names'])
z = lambda part: [float(OFF[2]+v) for v in mo.geom_aabb[mo.geom(part).id][[2]]]
V = {g.name: np.asarray(src_mesh[g.meshname].uservert).reshape(-1, 3)+OFF for g in DISP}
zr = lambda n: (float(V[n][:, 2].min()), float(V[n][:, 2].max()))
obj = dict(name='pipette', label='pipette', kind='mesh', model='ONiLAB 0.5-10 uL (%s)' % mfile.parent.name,
           note='pipette frame of the _rp task: barrel axis x = c_x, +x hook side, +z toward the plunger (m); ONiLAB parts moved by %s mm' % (OFF*1e3).round(2).tolist(),
           c_x=float(OFF[0]), z_nb=float(OFF[2]), z_bt=zr('display_shell')[1]-.0005, z_bb=zr('display_plunger_cap')[0], z_end=zr('display_tip')[0], z_top=zr('display_plunger_cap')[1],
           # display parts -> sample labels for the tracker: 1 = the blue parts it looks for (hook pad, ejector button, plunger cap), 2 = nozzle
           blue_parts=['onilab_hook_pad', 'onilab_eject_button', 'onilab_plunger_cap'], nozzle_parts=['onilab_tip', 'onilab_nose', 'onilab_red', 'onilab_shaft', 'onilab_base', 'onilab_flare'],
           mass_g=round(float(mo.body_mass[ib])*1e3, 2))
(dst/'object.json').write_text(json.dumps(obj, indent=1))
t = json.loads((src/'task.json').read_text())
t = dict(mode=t.get('mode'), created='skills/make_onilab_task.py', from_task=str(src.relative_to(ROOT)), object='pipette (ONiLAB model)', robot_base=t.get('robot_base'), sim_dt=t.get('sim_dt'),
         onilab=dict(model=str(mfile), offset_mm=(OFF*1e3).round(3).tolist(), mass_g=obj['mass_g'], collision_pieces=len(NEW), display_parts=len(DISP), pairs_with=len(partner), removed_bodies=sorted(gone_b)))
(dst/'task.json').write_text(json.dumps(t, indent=1))
mujoco.mj_resetData(m2, d2); d2.qpos[:] = q; mujoco.mj_forward(m2, d2)
print('wrote', dst, '| nq %d -> %d, bodies %d -> %d, geoms %d -> %d, meshes %d -> %d, pairs %d -> %d (%d other geoms x %d pieces)' % (m.nq, m2.nq, m.nbody, m2.nbody, m.ngeom, m2.ngeom, m.nmesh, m2.nmesh, m.npair, m2.npair, len(partner), len(NEW)))
print('pipette: mass %.1f g, com %s mm, z marks %s' % (obj['mass_g'], ((mo.body_ipos[ib]+OFF)*1e3).round(1).tolist(), {k: round(obj[k]*1e3, 1) for k in ('z_nb', 'z_bt', 'z_bb', 'z_end', 'z_top')}))
print('home: pipette at', d2.xpos[m2.body('right_object').id].round(3), '| contacts at home', d2.ncon)
