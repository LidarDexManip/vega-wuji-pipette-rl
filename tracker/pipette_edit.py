"""(11-20, user: "remove the blue ejector on the side of the model, then add randomization on the contour diameters of the pipette")
Copy of a task with the pipette edited:
  --drop-ejector  removes the tip-ejector button on the pipette's side (the blue block next to the plunger, x -31.8..-17.8 mm, z 81..104 mm in
                  the pipette body frame): its collision hulls (right_object_furn_9 / _10, right_object_38 / _39), its visual mesh
                  (pipette_env_01_pipette_visual_4_body) and every explicit <pair> that uses one of them. The pipette's mass / inertia are set
                  by an explicit <inertial>, so they do not change.
  radial table    task.json['pipette_radial'] = the pipette axis in the body frame and, for every collision geom of the barrel (handle, upper
                  housing, display ridges, nose cone, shaft, tip), its radius R_mm about that axis. The hook and the plunger are not listed.
                  The env's DR key dr.pipette_diameter [lo, hi] (rl/vega_res_env.py) draws a diameter factor s per world and sets the contact
                  margin of these geoms (geom_margin, for default contacts such as the table) and of their explicit pairs (pair_margin, hand /
                  tube) to (s - 1) R_mm: MuJoCo drives a contact to distance = margin, so a positive margin inflates the surface outward by
                  that much and a negative one lets it sink in, i.e. the barrel's contact surface moves as if its diameter were scaled by s.
                  The meshes stay exact at s = 1 (reference, contact_ref and the CPU tools unchanged); the camera still renders the nominal mesh.
reference.npz is copied unchanged; rebuild contact_ref (tracker/build_kin_contact_ref.py) and the valid starts (rl/audit_starts.py) next.
  --restore-ejector SCENE (12-01, user: "put the ejector back on the pipette") the reverse: the ejector geoms and every pair that uses one
                  of them are copied from SCENE (a scene that still has them, e.g. the template tasks/task_kin_noprior_press_lr/scene.xml); each
                  pair's contact parameters come from the destination's pair of the same other geom with right_object_25 (hulls) or
                  right_object_furn_0 (collision_v2 pieces), so thicken_hand.py's settings carry over. The v15 / v15m grip rests the palm on
                  this button; without it the palm is 8.3 mm off the barrel.
   pipette_edit.py SRC_TASK DST_TASK [--drop-ejector | --restore-ejector SCENE]"""
import argparse, copy, json, shutil
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np, mujoco

p = argparse.ArgumentParser(); p.add_argument('src', type=Path); p.add_argument('dst', type=Path); p.add_argument('--drop-ejector', action='store_true')
p.add_argument('--restore-ejector', type=Path, default=None, help='(12-01) a scene.xml that still has the ejector (e.g. tasks/task_kin_noprior_press_lr/scene.xml): '
               'its ejector geoms + their pairs are put back (pair parameters from the destination\'s matching pipette pairs)'); A = p.parse_args()
assert not (A.drop_ejector and A.restore_ejector), '--drop-ejector and --restore-ejector exclude each other'
EJECTOR = ('right_object_furn_9', 'right_object_furn_10', 'right_object_38', 'right_object_39', 'pipette_env_01_pipette_visual_4_body')
# barrel parts and how their radius is measured: 'support' = mean support distance about the axis (axis inside the part), 'centroid' = distance of
# the part's centre from the axis (a ridge on the handle's surface moves with the surface)
PARTS = {'handle': (('right_object_furn_0', 'right_object_25'), 'support'),
         'upper_housing': (('right_object_36', 'right_object_37'), 'support'),
         'display_ridges': (tuple(f'right_object_furn_{k}' for k in range(11, 18))+('right_object_24',), 'centroid'),
         'nose_cone': (('right_object_22', 'right_object_shaft_5'), 'support'),
         'shaft': (('right_object_19', 'right_object_20', 'right_object_21', 'right_object_shaft_3', 'right_object_shaft_4'), 'support'),
         'tip': (('right_object_18', 'right_object_23', 'right_object_shaft_0', 'right_object_shaft_1', 'right_object_shaft_2'), 'support')}

if A.dst.exists(): shutil.rmtree(A.dst)
shutil.copytree(A.src, A.dst, ignore=shutil.ignore_patterns('valid_starts*', 'audit*', 'contact_ref*'))
tree = ET.parse(A.dst/'scene.xml'); root = tree.getroot(); rep = {}
if A.drop_ejector:
    gone = set()
    for par in root.iter():
        for g in list(par.findall('geom')):
            if g.get('name') in EJECTOR: par.remove(g); gone.add(g.get('name'))
    assert gone == set(EJECTOR), f'not found: {set(EJECTOR)-gone}'
    cp = root.find('contact'); npr = 0
    for pr in list(cp.findall('pair')):
        if pr.get('geom1') in gone or pr.get('geom2') in gone: cp.remove(pr); npr += 1
    rep['drop_ejector'] = {'geoms': sorted(gone), 'pairs_removed': npr}
if A.restore_ejector:   # (12-01, user: "put the ejector back on the pipette": the v15 / v15m grip rests the palm on the ejector button, without it the palm is 8.3 mm off)
    src_root = ET.parse(A.restore_ejector).getroot(); dst_geoms = {g.get('name') for g in root.iter('geom')}; dst_meshes = {m_.get('name') for m_ in root.iter('mesh')}
    assert not (set(EJECTOR) & dst_geoms), f'ejector already present: {set(EJECTOR) & dst_geoms}'
    ob_ = next(b for b in root.iter('body') if b.get('name') == 'right_object'); added = []
    for g in src_root.iter('geom'):
        if g.get('name') in EJECTOR:
            assert g.get('mesh') in dst_meshes, f"mesh {g.get('mesh')} not defined in {A.dst/'scene.xml'}"; ob_.append(copy.deepcopy(g)); added.append(g.get('name'))
    assert set(added) == set(EJECTOR), f'not in {A.restore_ejector}: {set(EJECTOR)-set(added)}'
    # pairs: every template pair with an ejector geom; its contact parameters copied from the DESTINATION's pair of the same other geom with a
    # pipette geom of the same kind (hull right_object_25 for right_object_38 / _39, collision_v2 right_object_furn_0 for _furn_9 / _10), so the
    # destination's own settings (e.g. thicken_hand.py's condim 4 / friction on the hand pairs) carry over; the template's only as a fallback
    cp = root.find('contact'); REF = {'right_object_38': 'right_object_25', 'right_object_39': 'right_object_25', 'right_object_furn_9': 'right_object_furn_0', 'right_object_furn_10': 'right_object_furn_0'}
    dpairs = {frozenset((p_.get('geom1'), p_.get('geom2'))): p_ for p_ in cp.findall('pair')}; n_dst = n_src = n_skip = 0
    for p_ in src_root.find('contact').findall('pair'):
        g1, g2 = p_.get('geom1'), p_.get('geom2'); ej = g1 if g1 in REF else g2 if g2 in REF else None
        if ej is None: continue
        other = g2 if ej == g1 else g1
        if other not in dst_geoms: n_skip += 1; continue
        ref = dpairs.get(frozenset((other, REF[ej]))); new = copy.deepcopy(ref if ref is not None else p_)
        new.set('geom1', g1); new.set('geom2', g2); new.attrib.pop('name', None); cp.append(new)
        n_dst += ref is not None; n_src += ref is None
    rep['restore_ejector'] = {'from': str(A.restore_ejector), 'geoms': sorted(added), 'pairs_added': n_dst+n_src, 'pairs_params_from_dst': n_dst,
                              'pairs_params_from_template': n_src, 'pairs_skipped_other_geom_missing': n_skip}
tree.write(A.dst/'scene.xml')

# radius table, from the compiled model (geom frames relative to the pipette body)
m = mujoco.MjModel.from_xml_path(str(A.dst/'scene.xml'))
def body_verts(g):
    mid = m.geom_dataid[g]; V = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid]+m.mesh_vertnum[mid]]
    R = np.zeros(9); mujoco.mju_quat2Mat(R, m.geom_quat[g]); return V@R.reshape(3, 3).T+m.geom_pos[g]
shaft = np.concatenate([body_verts(m.geom(n).id) for n in PARTS['shaft'][0]]); c = np.array([(shaft[:, 0].min()+shaft[:, 0].max())/2, (shaft[:, 1].min()+shaft[:, 1].max())/2])
th = np.linspace(0, 2*np.pi, 32, endpoint=False); U = np.stack([np.cos(th), np.sin(th)], 1)
geoms, parts = {}, {}
for part, (names, how) in PARTS.items():
    for n in names:
        xy = body_verts(m.geom(n).id)[:, :2]-c
        r = float(np.mean((xy@U.T).max(0))) if how == 'support' else float(np.linalg.norm(xy.mean(0)))
        geoms[n] = round(r*1e3, 3)
    parts[part] = [round(min(geoms[n] for n in names), 2), round(max(geoms[n] for n in names), 2)]
rep['pipette_radial'] = {'axis_xy_mm_body': [round(float(x)*1e3, 3) for x in c], 'axis_dir_body': [0., 0., 1.], 'geoms_R_mm': geoms, 'parts_R_mm': parts,
                         'note': 'dr.pipette_diameter [lo, hi]: margin of these geoms and their pairs = (s - 1) R (rl/vega_res_env.py)'}
tj = json.loads((A.dst/'task.json').read_text())
if 'pipette_edit' in tj: tj.setdefault('pipette_edit_history', []).append(tj['pipette_edit'])   # (12-01) keep the earlier edits (e.g. the 11-20 drop)
tj['pipette_edit'] = {'from': str(A.src), **{k: v for k, v in rep.items() if k != 'pipette_radial'}}
tj['pipette_radial'] = rep['pipette_radial']; tj['mode'] = tj.get('mode', '')+'; pipette edit: '+('tip ejector removed (11-20), ' if A.drop_ejector else '')+('tip ejector restored (12-01), ' if A.restore_ejector else '')+'radial table for dr.pipette_diameter'
(A.dst/'task.json').write_text(json.dumps(tj, indent=1)+'\n')
print(json.dumps(rep.get('drop_ejector')), '| axis', rep['pipette_radial']['axis_xy_mm_body'], '| part radii mm', parts)
