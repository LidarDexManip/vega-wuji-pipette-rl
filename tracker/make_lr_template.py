"""(11-26) Left-hand pickup: a copy of the builder template (tasks/task_kin_noprior_press) with the robot's LEFT and RIGHT labels swapped
(layer: TASK EXPORT helper). User (11-26): "this dataset is using the left hand, so this time let's fix right hand and have all the reward
related to right hand moved to left hand".

Why relabel instead of editing the code: the whole pipeline (tracker/build_pickup_task.py, rl/vega_extras.py rewards, tracker/amp.py,
rl/eval_pickup.py, the contact pairs) ties "right" to the pipette hand. Swapping the names in the SCENE makes every "right_*" / "R_arm_*" /
"r_*" element the PHYSICAL LEFT arm and hand, so all of that code runs unchanged on the physical left hand; the physical right arm (now
"L_arm_*" / "l_*" / "left_*") is the inactive side (extras.active_sides ['right'] = the physical left), still at its template posture.
  renamed   every name / joint attribute: left <-> right, L_arm <-> R_arm, L_ee <-> R_ee, l_ <-> r_ (joints); NOT the objects (right_object =
            the pipette, left_object = the tube, plunger / carrier / furniture keep their names) and NOT the mesh assets / files
  kept      <pair> and <exclude> text as is: they keep their CODE meaning (pairs "collision_hand_right_* x right_object_*" now bind the physical
            left hand to the pipette; the physical right hand gets the tube pairs; excludes stay within one hand either way)
  moved     the tube rack (furn_rack*) and the tube to a far table corner (--rack-xy), out of the physical left arm's way
DEPLOYMENT: a policy trained on such a task outputs "R_arm_*" / "r_*" actions = the physical LEFT arm / hand (swap the names back).
The arms / hands are mirror-symmetric (checked 11-26: q_L = (-1,-1,-1,1,-1,-1,-1) q_R puts the wrists at mirror poses to < 0.2 mm, the left
wrist frame = S R_right S with S = diag(1,-1,1); finger joints mirror with the SAME values, fingertips within 0-2 mm).
   make_lr_template.py [--src tasks/task_kin_noprior_press] [--dst tasks/task_kin_noprior_press_lr] [--rack-xy -0.25 0.50]"""
import argparse, json, re, shutil
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np, mujoco

V = Path(__file__).resolve().parent.parent
p = argparse.ArgumentParser(); p.add_argument('--src', type=Path, default=V/'tasks/task_kin_noprior_press'); p.add_argument('--dst', type=Path, default=V/'tasks/task_kin_noprior_press_lr')
p.add_argument('--rack-xy', type=float, nargs=2, default=[-.25, .50], help='new centre (world xy) of the tube rack; the tube moves with it')
a = p.parse_args()

KEEP = ('right_object', 'left_object', 'plunger', 'pipette', 'furn_', 'pc_')


def swap(v):
    if not v or v.startswith(KEEP): return v
    v = re.sub(r'(?<![A-Za-z])(left|right)(?=_|$)', lambda mm: {'left': 'right', 'right': 'left'}[mm.group(1)], v)
    v = re.sub(r'(?<![A-Za-z])(L|R)_(arm|ee)', lambda mm: {'L': 'R', 'R': 'L'}[mm.group(1)]+'_'+mm.group(2), v)
    v = re.sub(r'(^|_)(l|r)_', lambda mm: mm.group(1)+{'l': 'r', 'r': 'l'}[mm.group(2)]+'_', v)
    return v


tree = ET.parse(a.src/'scene.xml'); root = tree.getroot(); n_ren = 0
for el in root.iter():
    if el.tag in ('pair', 'exclude', 'mesh', 'material', 'texture'): continue
    for at in ('name', 'joint', 'body1', 'body2', 'site', 'objname', 'target'):
        v = el.get(at)
        if v is not None and swap(v) != v: el.set(at, swap(v)); n_ren += 1

# tube rack + tube to a far corner: rack geoms (worldbody, prefix furn_rack) and the tube body translated together
m0 = mujoco.MjModel.from_xml_path(str(a.src/'scene.xml')); d0 = mujoco.MjData(m0); r0 = np.load(a.src/'reference.npz')
d0.qpos[:] = r0['qpos_ref'][0]; mujoco.mj_kinematics(m0, d0)
rk = [g for g in range(m0.ngeom) if (m0.geom(g).name or '').startswith('furn_rack') and m0.geom_bodyid[g] == 0]
c = np.mean([d0.geom_xpos[g][:2] for g in rk], 0); dxy = np.array(a.rack_xy)-c; n_rk = 0
for g in root.iter('geom'):
    if (g.get('name') or '').startswith('furn_rack'):
        pp = np.array([float(x) for x in g.get('pos', '0 0 0').split()]); pp[:2] += dxy; g.set('pos', ' '.join(f'{x:.9f}' for x in pp)); n_rk += 1
for b in root.iter('body'):
    if b.get('name') == 'left_object':
        pp = np.array([float(x) for x in b.get('pos', '0 0 0').split()]); pp[:2] += dxy; b.set('pos', ' '.join(f'{x:.9f}' for x in pp))
assert n_rk == len(rk), (n_rk, len(rk))

a.dst.mkdir(parents=True, exist_ok=True); tree.write(a.dst/'scene.xml')
m = mujoco.MjModel.from_xml_path(str(a.dst/'scene.xml'))
# reference: same qpos / actuator ORDER (the physical tree is unchanged); the tube's free joint moved; name arrays relabelled
r = dict(np.load(a.src/'reference.npz', allow_pickle=True)); ua = int(m.jnt_qposadr[m.joint('left_object_joint').id])
for k in ('qpos_ref',): r[k] = r[k].copy(); r[k][:, ua:ua+2] += dxy.astype(r[k].dtype)
for k in ('actuator_names', 'qpos_joint_names'):
    if k in r: r[k] = np.array([swap(str(x)) for x in r[k]])
for gk in ('gate_grasp_shift', 'gate_grasp_gate'):
    if f'{gk}_right' in r: r[f'{gk}_right'], r[f'{gk}_left'] = r[f'{gk}_left'].copy(), r[f'{gk}_right'].copy()
assert list(r['actuator_names']) == [m.actuator(i).name for i in range(m.nu)], 'actuator order changed'
assert list(r['qpos_joint_names']) == [m.joint(j).name for j in range(m.njnt)], 'joint order changed'
np.savez_compressed(a.dst/'reference.npz', **r)
for f in a.src.iterdir():
    if f.name not in ('scene.xml', 'reference.npz', 'task.json') and f.is_file(): pass   # contact refs / audits belong to the source task, not copied
tj = json.loads((a.src/'task.json').read_text()) if (a.src/'task.json').exists() else {}
tj['lr_relabel'] = {'from': str(a.src), 'renamed_attrs': n_ren, 'rack_moved_xy_m': dxy.round(4).tolist(), 'rack_centre_xy': a.rack_xy,
                    'note': '(11-26) LEFT/RIGHT labels swapped (tracker/make_lr_template.py): right_* / R_arm_* / r_* = the PHYSICAL LEFT arm and hand; '
                            'right_object = the pipette (its contact pairs bind it to the physical left hand); deploy by swapping the action names back'}
(a.dst/'task.json').write_text(json.dumps(tj, indent=1, default=float)+'\n')

# checks: the "right" wrist is the physical left one (y < 0 at the template posture: the left arm sits at y < 0), pairs of the "right" hand
d = mujoco.MjData(m); d.qpos[:] = r['qpos_ref'][0]; mujoco.mj_kinematics(m, d)
wy = {s: float(d.xpos[m.body(f'{s}_wrist').id][1]) for s in ('right', 'left')}
hand = {s: {g for g in range(m.ngeom) if (m.geom(g).name or '').startswith(f'collision_hand_{s}')} for s in ('right', 'left')}
pip = {m.body(n).id for n in ('right_object', 'plunger_carrier', 'pipette_plunger')}
npair = {s: sum(1 for j in range(m.npair) if (m.pair_geom1[j] in hand[s] and m.geom_bodyid[m.pair_geom2[j]] in pip) or (m.pair_geom2[j] in hand[s] and m.geom_bodyid[m.pair_geom1[j]] in pip)) for s in hand}
print(json.dumps({'renamed_attrs': n_ren, 'rack_geoms_moved': n_rk, 'rack_shift_xy_m': dxy.round(3).tolist(), 'wrist_y': wy, 'hand_pipette_pairs': npair,
                  'tube_xy': d.xpos[m.body('left_object').id][:2].round(3).tolist(), 'first_actuators': [m.actuator(i).name for i in range(3)]}, indent=1))
assert wy['right'] < 0 < wy['left'], wy
