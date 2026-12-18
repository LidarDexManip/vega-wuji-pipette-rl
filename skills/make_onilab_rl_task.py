"""(12-14, user: "the new pipette model is here: .../ONiLAB-model/ Use this for training simulation")
RL-loadable copy of the ONiLAB pipette task.

tasks/task_p01L4vtecG_left_take4_onilab (skills/make_onilab_task.py) holds the scene and a one-row reference: enough for the retarget
tools, not for the RL env (rl/vega_res_env.py), which also needs
  - the joint 'pipette_plunger' and the bodies 'plunger_carrier' / 'pipette_plunger' (plunger depth in the observation, the pipette's body set);
  - the task's full reference table (reference.npz: qpos_ref / qvel_ref / ctrl_sim / gates ...) and the contact links (contact_ref.npz);
  - task.json 'pipette_radial' for dr.pipette_diameter.
This script writes DST = a copy of the ONiLAB task with
  scene.xml      + an INERT plunger under right_object: body plunger_carrier (no joint, no mass) > body pipette_plunger (0.1 g, no geoms) on
                 the slide joint 'pipette_plunger' along the pipette's +z, with the _rp plunger's range / spring / damping / armature. It
                 touches nothing (the ONiLAB plunger is part of the one rigid body's collision pieces) and stays at 0; the pipette is 90.1 g.
  reference.npz  the _rp task's table with qpos_ref / qvel_ref re-laid by joint name (the pc_* carrier joints dropped). The ONiLAB pipette
                 has the _rp pipette's frame, so the poses carry over.
  task.json      the _rp task's + the ONiLAB block + 'pipette_radial' for the ONiLAB barrel pieces (tracker/pipette_edit.py's two rules:
                 a piece around the axis = its mean support radius, a piece beside it = its centroid's distance; hook, ejector, plunger not listed)
  contact_ref.npz / .json, wrist_targets.npz, left_demo.*, build_report.json   copied from the _rp task (the pickup reference's labels)
  home_grip.npz  the ONiLAB task's, qpos re-laid
   make_onilab_rl_task.py [--src tasks/task_p01L4vtecG_left_take4_onilab] [--rp tasks/task_p01L4vtecG_left_take4_rp] [--dst ..._onilab_rl]"""
import argparse, json, shutil
from pathlib import Path
import numpy as np, mujoco

ROOT = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument('--src', default='tasks/task_p01L4vtecG_left_take4_onilab'); ap.add_argument('--rp', default='tasks/task_p01L4vtecG_left_take4_rp')
ap.add_argument('--dst', default='tasks/task_p01L4vtecG_left_take4_onilab_rl'); ap.add_argument('--plunger-mass', type=float, default=1e-4)
A = ap.parse_args(); SRC, RP, DST = ROOT/A.src, ROOT/A.rp, ROOT/A.dst
assert SRC.resolve() != DST.resolve() and RP.resolve() != DST.resolve()
if DST.exists(): shutil.rmtree(DST)
shutil.copytree(SRC, DST)

# ---- scene: the inert plunger
oj = json.loads((SRC/'object.json').read_text()); s = (DST/'scene.xml').read_text()
mr = mujoco.MjModel.from_xml_path(str(RP/'scene.xml')); jr = mr.joint('pipette_plunger')
anchor = '<site name="right_object_tip"'; assert s.count(anchor) == 1 and 'name="pipette_plunger"' not in s
plg = (f'<body name="plunger_carrier" pos="{oj["c_x"]:.6g} 0 {oj["z_bt"]:.6g}">\n'
       f'        <body name="pipette_plunger">\n'
       f'          <inertial pos="0 0 0" mass="{A.plunger_mass:g}" diaginertia="1e-08 1e-08 1e-08"/>\n'
       f'          <joint name="pipette_plunger" type="slide" axis="0 0 1" limited="true" range="{jr.range[0]:g} {jr.range[1]:g}" stiffness="{float(jr.stiffness[0]):g}" '
       f'damping="{float(jr.damping[0]):g}" armature="{float(jr.armature[0]):g}" solreflimit="0.01" solimplimit="0.95 0.99"/>\n'
       f'        </body>\n      </body>\n      ')
(DST/'scene.xml').write_text(s.replace(anchor, plg+anchor))
m = mujoco.MjModel.from_xml_path(str(DST/'scene.xml')); mo = mujoco.MjModel.from_xml_path(str(SRC/'scene.xml'))
assert m.nq == mo.nq+1 and m.nu == mo.nu == mr.nu and m.npair == mo.npair and m.ngeom == mo.ngeom
pb = [m.body(n).id for n in ('right_object', 'plunger_carrier', 'pipette_plunger')]

# ---- reference table: the _rp task's, qpos / qvel re-laid by joint name
names = [m.joint(j).name for j in range(m.njnt)]; qi, vi = [], []
for n in names:
    jn, jo = m.joint(n), mr.joint(n); assert jn.type[0] == jo.type[0], n
    nq_ = {0: 7, 1: 4, 2: 1, 3: 1}[int(jn.type[0])]; nv_ = {0: 6, 1: 3, 2: 1, 3: 1}[int(jn.type[0])]
    assert int(jn.qposadr[0]) == len(qi) and int(jn.dofadr[0]) == len(vi)
    qi += list(range(int(jo.qposadr[0]), int(jo.qposadr[0])+nq_)); vi += list(range(int(jo.dofadr[0]), int(jo.dofadr[0])+nv_))
assert len(qi) == m.nq and len(vi) == m.nv
r = dict(np.load(RP/'reference.npz', allow_pickle=True))
assert [str(x) for x in r['actuator_names']] == [m.actuator(i).name for i in range(m.nu)]
r['qpos_ref'] = r['qpos_ref'][:, qi]; r['qvel_ref'] = r['qvel_ref'][:, vi]; r['qpos_joint_names'] = np.array(names)
np.savez_compressed(DST/'reference.npz', **r)
for f in ('contact_ref.npz', 'contact_ref.json', 'wrist_targets.npz', 'left_demo.json', 'left_demo.npz', 'build_report.json'):
    if (RP/f).exists(): shutil.copy2(RP/f, DST/f)
h = dict(np.load(SRC/'home_grip.npz', allow_pickle=True)); q0 = m.qpos0.copy()   # the ONiLAB task's grip: same joints, one more (the plunger, 0)
for j in range(mo.njnt):
    a, b = int(mo.jnt_qposadr[j]), int(m.joint(mo.joint(j).name).qposadr[0]); n_ = {0: 7, 1: 4, 2: 1, 3: 1}[int(mo.jnt_type[j])]; q0[b:b+n_] = h['qpos'][a:a+n_]
h['qpos'] = q0; np.savez_compressed(DST/'home_grip.npz', **h)

# ---- radius table for dr.pipette_diameter (the barrel pieces)
c = np.array([float(oj['c_x']), 0.]); ob = m.body('right_object').id; th = np.linspace(0, 2*np.pi, 32, endpoint=False); U = np.stack([np.cos(th), np.sin(th)], 1)
SKIP = ('hook', 'eject_pad', 'eject_stem', 'plunger'); geoms = {}
for g in range(m.ngeom):
    n = m.geom(g).name
    if m.geom_bodyid[g] != ob or not m.geom_contype[g] or any(k in n for k in SKIP): continue
    mid = m.geom_dataid[g]; V = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid]+m.mesh_vertnum[mid]]; R = np.zeros(9); mujoco.mju_quat2Mat(R, m.geom_quat[g])
    xy = (V@R.reshape(3, 3).T+m.geom_pos[g])[:, :2]-c; sup = (xy@U.T).max(0)
    geoms[n] = round(float(sup.mean() if sup.min() > 0 else np.linalg.norm(xy.mean(0)))*1e3, 3)   # around the axis: support; beside it: centroid
tj = json.loads((RP/'task.json').read_text()); to = json.loads((SRC/'task.json').read_text())
tj['pipette_radial'] = {'axis_xy_mm_body': [round(float(x)*1e3, 3) for x in c], 'axis_dir_body': [0., 0., 1.], 'geoms_R_mm': geoms,
                        'note': 'ONiLAB barrel pieces (hook, ejector, plunger not listed); dr.pipette_diameter [lo, hi]: margin of these geoms and their pairs = (s - 1) R'}
tj['onilab'] = to.get('onilab'); tj['object'] = to.get('object'); tj.pop('real_pipette', None)
tj['onilab_rl'] = {'created': 'skills/make_onilab_rl_task.py', 'scene_from': A.src, 'reference_from': A.rp, 'inert_plunger_mass_g': A.plunger_mass*1e3,
                   'pipette_mass_g': round(float(sum(m.body_mass[b] for b in pb))*1e3, 3), 'nq': int(m.nq), 'nv': int(m.nv), 'npair': int(m.npair)}
tj['mode'] = tj.get('mode', '')+'; (12-14) ONiLAB pipette model (one rigid body, inert plunger joint for the RL env): skills/make_onilab_rl_task.py'
(DST/'task.json').write_text(json.dumps(tj, indent=1))

# ---- checks: the plunger stays put, the scene steps
d = mujoco.MjData(m); d.qpos[:] = q0; mujoco.mj_forward(m, d); ja = int(m.joint('pipette_plunger').qposadr[0]); z = []
for _ in range(400): mujoco.mj_step(m, d); z.append(d.qpos[ja])
print(f'{DST.relative_to(ROOT)}: nq {m.nq} nv {m.nv} npair {m.npair} | pipette {tj["onilab_rl"]["pipette_mass_g"]} g | plunger joint at qpos {ja}, |q| max over 1 s free {np.abs(z).max()*1e3:.4f} mm')
print('radius table (mm):', geoms)
