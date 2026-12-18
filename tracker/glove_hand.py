"""(12-09, user: "could you use glove version rather than bare version to train this: https://github.com/wuji-technology/wuji-description")
Copy of a task whose PHYSICAL-LEFT hand (scene names right_* / collision_hand_right_*, the L4 relabelled scenes) gets the Wuji Hand 2.x GLOVE model's
collision geometry instead of the bare (+0.5 mm thickened) hardware meshes:

  geometry   per hand link (right_wrist + the 20 finger links) the collision geoms are replaced by the glove model's collision geoms of the same link:
             the bare hardware mesh, the fixed cover links (finger middle / proximal-abd covers, the palm covers on the proximal links, the
             thenar / hypothenar / mid-palm / adductor covers on the wrist) and, for Hand 2.2, the fingertip sensor frame. In the glove model these
             are rigid links at identity under their parent link, so they become extra geoms of our link body (no new bodies, no new joints).
             The finger chains of our scene and of Hand 2.x are identical (segment offsets, joint axes / ranges); the wrist frame differs by a
             small rigid transform (fitted on the 20 finger link origins, printed), applied to the wrist-link geoms (hardware + palm covers).
             The +0.5 mm inflation of tracker/thicken_hand.py is NOT applied (the glove model's own geometry).
  names      the first hardware geom of a link keeps the old geom name (its explicit <pair>s stay valid); every other geom of the link is
             collision_hand_right_<part>_<k> (k >= 10, part as the old name: palm / thumb / index / middle / ring / pinky), contype 4 /
             conaffinity 1 / condim 4 like the old ones.
  pairs      every extra geom gets a copy of each explicit <pair> of the old geom whose other geom is NOT a right-hand geom (pipette, plunger,
             furniture, the other hand), same parameters. Hand self-collision pairs stay hardware-hardware only (the glove model filters
             hardware-cover and cover-cover contacts inside one hand).
  mass       each cover link's mass / inertia (glove model) is added to its parent link's inertial (parallel axis); the sensor frames are not
             added (our scene has its own tip sensor-frame bodies).
  visuals    the hand's visual geoms (group 1) are replaced by the glove model's visual meshes (shell, covers, nail caps), coloured dark grey /
             silver so they show on the render background; collision geoms are invisible (alpha 0).
reference.npz etc. copied unchanged; contact_ref / valid starts are not copied: rebuild them (tracker/build_kin_contact_ref.py, rl/audit_starts.py).
   .venv-rl-head/bin/python -I tracker/glove_hand.py SRC_TASK DST_TASK --repo PATH/wuji-description [--hand 2_2]"""
import argparse, json, shutil
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation as Rot

p = argparse.ArgumentParser(); p.add_argument('src', type=Path); p.add_argument('dst', type=Path); p.add_argument('--repo', type=Path, required=True)
p.add_argument('--hand', default='2_2', choices=['2_1', '2_2']); p.add_argument('--fit-only', action='store_true'); A = p.parse_args()
FING = ('thumb', 'index_finger', 'middle_finger', 'ring_finger', 'pinky'); SEGS = ('proximal', 'proximal_abd', 'middle', 'distal')
GREY, COVER, NAIL = '0.30 0.30 0.32 1', '0.20 0.20 0.22 1', '0.64 0.66 0.69 1'

body_dir = A.repo/f'hand2/hand{A.hand}/body'; gx = body_dir/'mjcf/left_with_glove.xml'
G = mujoco.MjModel.from_xml_path(str(gx)); gd = mujoco.MjData(G); mujoco.mj_forward(G, gd)
gt = ET.parse(gx).getroot(); meshdir = (gx.parent/(gt.find('compiler').get('meshdir') or '')).resolve()
gmesh = {e.get('name'): (meshdir/e.get('file')).resolve() for e in gt.iter('mesh')}

S = mujoco.MjModel.from_xml_path(str(A.src/'scene.xml')); sd = mujoco.MjData(S); mujoco.mj_forward(S, sd)


def T_of(m, d, b):
    X = np.eye(4); X[:3, :3] = d.xmat[b].reshape(3, 3); X[:3, 3] = d.xpos[b]; return X


# ---- the rigid transform repo-wrist -> our-wrist from the 20 finger link origins
links = [f'{f}_{s}' for f in FING for s in SEGS]
Wg, Ws = np.linalg.inv(T_of(G, gd, G.body('l_wrist').id)), np.linalg.inv(T_of(S, sd, S.body('right_wrist').id))
Pg = np.array([(Wg@T_of(G, gd, G.body('l_'+n).id))[:3, 3] for n in links]); Ps = np.array([(Ws@T_of(S, sd, S.body('right_'+n).id))[:3, 3] for n in links])
cg, cs = Pg.mean(0), Ps.mean(0); U, _, Vt = np.linalg.svd((Pg-cg).T@(Ps-cs)); D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T@U.T))]); R = Vt.T@D@U.T
Tw = np.eye(4); Tw[:3, :3] = R; Tw[:3, 3] = cs-R@cg
res = np.linalg.norm((Pg@R.T+Tw[:3, 3])-Ps, axis=1)*1e3
rot_err = [np.degrees(Rot.from_matrix((Tw@Wg@T_of(G, gd, G.body('l_'+n).id))[:3, :3].T@(Ws@T_of(S, sd, S.body('right_'+n).id))[:3, :3]).magnitude()) for n in links]
fit = dict(rot_deg=round(float(np.degrees(Rot.from_matrix(R).magnitude())), 2), shift_mm=np.round(Tw[:3, 3]*1e3, 2).tolist(),
           residual_mm={n: round(float(r), 2) for n, r in zip(links, res)}, link_rot_err_deg={n: round(float(r), 2) for n, r in zip(links, rot_err)})
print('repo wrist -> our wrist: rot %.2f deg, shift %s mm, finger-origin residual max %.2f mm, link rotation error max %.2f deg'
      % (fit['rot_deg'], fit['shift_mm'], res.max(), max(rot_err)))
# (12-09) index / middle / ring agree to 0.1-0.35 mm / 0.35 deg; our thumb middle + distal differ 2.3 deg and the pinky 1.1 deg (our model's own
# finger kinematics, kept: finger geoms are attached in OUR link frames, only the wrist-link geoms use Tw)
assert res.max() < 1.5 and max(rot_err) < 3., 'finger chains differ beyond a small rigid wrist transform'
if A.fit_only: raise SystemExit(0)


def link_of(b):   # glove body -> its link (nearest ancestor with a joint, or l_wrist)
    while b > 0 and G.body_jntnum[b] == 0 and G.body(b).name != 'l_wrist': b = G.body_parentid[b]
    return b   # 0 (world) for l_mount: not a hand link, skipped


def pose_str(X):
    q = Rot.from_matrix(X[:3, :3]).as_quat()[[3, 0, 1, 2]]; return ' '.join(f'{v:.9g}' for v in X[:3, 3]), ' '.join(f'{v:.9g}' for v in q)


# ---- per our link: the glove geoms (collision / visual) in our link frame, and the cover inertials
ours = {'right_wrist': 'l_wrist'} | {'right_'+n: 'l_'+n for n in links}
per = {k: dict(col=[], vis=[], inert=[]) for k in ours}
lid = {G.body(v).id: k for k, v in ours.items()}
for g in range(G.ngeom):
    b = G.geom_bodyid[g]; L = link_of(b)
    if L not in lid or G.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH: continue
    k = lid[L]; X = np.linalg.inv(T_of(G, gd, L))@T_of(G, gd, b)
    # the XML pose of the mesh geom in the link frame = the fixed body chain (the repo geoms have no pos / quat of their own; checked below).
    # NOT the compiled geom_xpos / xmat: MuJoCo re-centres a mesh geom on the mesh's inertial frame, and writing that pose back to XML would
    # apply the offset twice (12-09: the first build put the palm 22 mm into the pipette)
    Xg = X.copy()
    if k == 'right_wrist': Xg = Tw@Xg
    mn = G.mesh(G.geom_dataid[g]).name; e = dict(mesh=mn, X=Xg, cover='cover' in mn, sensor='sensor' in mn, nail='nail' in mn)
    (per[k]['vis'] if (G.geom_contype[g] == 0 and G.geom_conaffinity[g] == 0) else per[k]['col']).append(e)
for b in range(G.nbody):
    n = G.body(b).name
    if G.body_jntnum[b] == 0 and 'cover' in n and link_of(b) in lid:
        L = link_of(b); X = np.linalg.inv(T_of(G, gd, L))@T_of(G, gd, b)
        if lid[L] == 'right_wrist': X = Tw@X
        Ri = X[:3, :3]@Rot.from_quat(G.body_iquat[b][[1, 2, 3, 0]]).as_matrix()
        per[lid[L]]['inert'].append(dict(name=n, m=float(G.body_mass[b]), c=X[:3, :3]@G.body_ipos[b]+X[:3, 3], I=Ri@np.diag(G.body_inertia[b])@Ri.T))
for k in per: per[k]['col'].sort(key=lambda e: (e['cover'], e['sensor']))   # hardware first

# ---- edit the scene XML
if A.dst.exists(): shutil.rmtree(A.dst)
shutil.copytree(A.src, A.dst, ignore=shutil.ignore_patterns('valid_starts*', 'audit*', 'contact_ref*')); (A.dst/'meshes/glove').mkdir(parents=True)
tree = ET.parse(A.dst/'scene.xml'); root = tree.getroot(); asset = root.find('asset')
used = sorted({e['mesh'] for k in per for e in per[k]['col']+per[k]['vis']})
for mn in used:
    f = gmesh[mn]; shutil.copy2(f, A.dst/'meshes/glove'/f.name); ET.SubElement(asset, 'mesh', {'name': 'glove_'+mn, 'file': f'meshes/glove/{f.name}'})
bodies = {e.get('name'): e for e in root.iter('body')}
pairs = list(root.iter('pair')); contact = root.find('contact')
old_hand = {g.get('name') for g in root.iter('geom') if (g.get('name') or '').startswith('collision_hand_right_')}
rep, k_next, n_pairs = {}, 10, 0
for k, src in per.items():
    be = bodies[k]; gl = list(be.findall('geom'))
    old_col = [g for g in gl if (g.get('name') or '').startswith('collision_hand_right_')]
    assert len(old_col) == 1, (k, [g.get('name') for g in old_col]); oc = old_col[0]; oname = oc.get('name'); part = oname.split('_')[3]
    tmpl = {a: oc.get(a) for a in ('contype', 'conaffinity', 'condim', 'friction', 'solref', 'solimp', 'margin', 'gap', 'priority') if oc.get(a) is not None}
    for g in gl:
        if g is oc or (g.get('contype') == '0' and g.get('conaffinity') == '0'): be.remove(g)   # old collision + old visuals
    names = []
    for i, e in enumerate(src['col']):
        nm = oname if i == 0 else f'collision_hand_right_{part}_{k_next}'
        if i: k_next += 1
        pos, quat = pose_str(e['X']); a = dict(type='mesh', mesh='glove_'+e['mesh'], name=nm, pos=pos, quat=quat, rgba='0.5 0.5 0.5 0', density='0', **tmpl)
        ET.SubElement(be, 'geom', a); names.append((nm, e['mesh']))
    for e in src['vis']:
        pos, quat = pose_str(e['X'])
        ET.SubElement(be, 'geom', dict(type='mesh', mesh='glove_'+e['mesh'], pos=pos, quat=quat, contype='0', conaffinity='0', group='1', density='0',
                                       rgba=NAIL if e['nail'] else COVER if e['cover'] else GREY))
    # explicit pairs of the old geom (non-right-hand partners) copied to every extra geom
    extra = [nm for nm, _ in names[1:]]
    if extra:
        for pr in pairs:
            g1, g2 = pr.get('geom1'), pr.get('geom2')
            if oname not in (g1, g2): continue
            other = g2 if g1 == oname else g1
            if other in old_hand: continue
            for nm in extra:
                a = dict(pr.attrib); a['geom1' if g1 == oname else 'geom2'] = nm; a.pop('name', None); ET.SubElement(contact, 'pair', a); n_pairs += 1
    # cover inertials -> the link's inertial
    if src['inert']:
        ie = be.find('inertial'); bid = S.body(k).id
        Ri = Rot.from_quat(S.body_iquat[bid][[1, 2, 3, 0]]).as_matrix(); items = [dict(m=float(S.body_mass[bid]), c=S.body_ipos[bid].copy(), I=Ri@np.diag(S.body_inertia[bid])@Ri.T)]+src['inert']
        M = sum(x['m'] for x in items); C = sum(x['m']*x['c'] for x in items)/M
        I = sum(x['I']+x['m']*((x['c']-C)@(x['c']-C)*np.eye(3)-np.outer(x['c']-C, x['c']-C)) for x in items)
        w, V = np.linalg.eigh(I)
        if np.linalg.det(V) < 0: V[:, 0] *= -1
        q = Rot.from_matrix(V).as_quat()[[3, 0, 1, 2]]
        for a in list(ie.attrib): del ie.attrib[a]
        ie.set('pos', ' '.join(f'{v:.9g}' for v in C)); ie.set('quat', ' '.join(f'{v:.9g}' for v in q)); ie.set('mass', f'{M:.9g}'); ie.set('diaginertia', ' '.join(f'{v:.9g}' for v in w))
    rep[k] = dict(geoms=[n for n in names], covers_mass_g=round(1e3*sum(x['m'] for x in src['inert']), 1))
tree.write(A.dst/'scene.xml')

M2 = mujoco.MjModel.from_xml_path(str(A.dst/'scene.xml'))   # compiles?
hand_new = [g for g in range(M2.ngeom) if (M2.geom(g).name or '').startswith('collision_hand_right_')]
tj = json.loads((A.dst/'task.json').read_text())
tj['glove_hand'] = dict(src=str(A.src), repo='wuji-technology/wuji-description', hand=f'hand{A.hand} left_with_glove', wrist_fit=fit,
                        hand_geoms=[len(old_hand), len(hand_new)], pairs_added=n_pairs, npair=[int(S.npair), int(M2.npair)],
                        hand_mass_kg=[round(float(S.body_subtreemass[S.body('right_wrist').id]), 4), round(float(M2.body_subtreemass[M2.body('right_wrist').id]), 4)],
                        links=rep, note='(12-09) glove collision geometry; rebuild contact_ref + valid starts; starts / goals made on the bare hand do not apply')
(A.dst/'task.json').write_text(json.dumps(tj, indent=1)+'\n')
print(json.dumps({k: v for k, v in tj['glove_hand'].items() if k != 'links'}))
for k in ('right_wrist', 'right_index_finger_proximal', 'right_index_finger_middle', 'right_index_finger_distal', 'right_thumb_proximal'): print(' ', k, rep[k])
