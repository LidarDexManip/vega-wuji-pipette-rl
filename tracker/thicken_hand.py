"""(11-20, user: "expand each rigid body on the fingers by 0.5 mm thickness and apply condim 4 as the contact model on all parts of the hand")
Copy of a task with a thicker finger collision model and condim 4 on every hand contact:
  thickness   every FINGER collision mesh (collision_hand_<side>_<finger>_*, both hands; the palm / wrist mesh is not touched) is replaced by an
              inflated copy of its convex hull (MuJoCo collides meshes as their convex hulls): each hull facet's plane moved outward by --mm
              (the hull of {v + mm n_f} over the facets f around every hull vertex v: facets exact, edges / corners chamfered, i.e. at most
              mm (1 - cos(dihedral / 2)) inside the true rounded offset). New STL files in DST/meshes/, new mesh assets <name>_thick; the
              visual meshes (shared assets) are unchanged.
  condim      condim 4 (sliding + torsional; no rolling) on every hand collision geom (both hands, palm included: the default contacts, e.g.
              against the furniture) and on every explicit <pair> that involves a hand geom (hand-object: 6 -> 4, its rolling coefficients
              were 0; hand-hand: 3 -> 4). A pair whose torsional coefficient is 0 gets --tors-frac x its sliding coefficient (MuJoCo warns
              that a zero coefficient on an active friction dimension may give NaNs). DR torsion_hand_object still overrides the hand-object
              torsional coefficient in training.
reference.npz etc. are copied unchanged; rebuild contact_ref (tracker/build_kin_contact_ref.py) and the valid starts (rl/audit_starts.py) next.
   thicken_hand.py SRC_TASK DST_TASK [--mm 0.5 --condim 4 --tors-frac 0.1]"""
import argparse, json, shutil, struct
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull

p = argparse.ArgumentParser(); p.add_argument('src', type=Path); p.add_argument('dst', type=Path); p.add_argument('--mm', type=float, default=.5)
p.add_argument('--condim', type=int, default=4); p.add_argument('--tors-frac', type=float, default=.1); A = p.parse_args()
FINGERS = ('thumb', 'index', 'middle', 'ring', 'pinky')


def read_stl(path):
    b = path.read_bytes()
    if b[:5].lower() == b'solid' and b.count(b'facet') > 0 and b'endsolid' in b[-300:].lower():
        v = [list(map(float, ln.split()[1:4])) for ln in b.decode(errors='ignore').splitlines() if ln.strip().startswith('vertex')]
        return np.asarray(v, float)
    n = struct.unpack('<I', b[80:84])[0]; a = np.frombuffer(b[84:84+50*n], dtype=np.dtype([('n', '<f4', 3), ('v', '<f4', (3, 3)), ('a', '<u2')]))
    return a['v'].reshape(-1, 3).astype(float)


def write_stl(path, P, tri):
    c = P.mean(0); out = bytearray(b'thickened convex hull (tracker/thicken_hand.py)'.ljust(80, b' ')); out += struct.pack('<I', len(tri))
    for t in tri:
        a, b, d = P[t]; n = np.cross(b-a, d-a)
        if n@(a-c) < 0: b, d = d, b; n = -n   # outward winding
        n = n/max(np.linalg.norm(n), 1e-12); out += struct.pack('<12fH', *n, *a, *b, *d, 0)
    path.write_bytes(bytes(out))


def inflate(V, r):
    h = ConvexHull(V); P = []
    for s, eq in zip(h.simplices, h.equations): P.append(V[s]+r*eq[:3])
    P = np.concatenate(P); h2 = ConvexHull(P); return P, h2.simplices, h, h2


tree = ET.parse(A.src/'scene.xml'); root = tree.getroot(); asset = root.find('asset'); meshes = {e.get('name'): e for e in asset.findall('mesh')}
if A.dst.exists(): shutil.rmtree(A.dst)
shutil.copytree(A.src, A.dst, ignore=shutil.ignore_patterns('valid_starts*', 'audit*', 'contact_ref*')); (A.dst/'meshes').mkdir()
hand_geoms, thick, rep = set(), {}, {}
for g in root.iter('geom'):
    n = g.get('name') or ''
    if not n.startswith('collision_hand_'): continue
    hand_geoms.add(n); g.set('condim', str(A.condim))
    part = n.split('_')[3]   # collision_hand_<side>_<part>_<k>
    if part not in FINGERS: continue
    mn = g.get('mesh'); src_e = meshes[mn]
    if mn not in thick:
        f = (A.src/src_e.get('file')).resolve(); V = read_stl(f); sc = np.array([float(x) for x in (src_e.get('scale') or '1 1 1').split()])
        P, tri, h0, h1 = inflate(V*sc, A.mm*1e-3); out = A.dst/'meshes'/f'{mn}_thick.stl'; write_stl(out, P/sc, tri)   # back to file units (scale re-applied by MuJoCo)
        e = ET.SubElement(asset, 'mesh', {'name': f'{mn}_thick', 'file': f'meshes/{out.name}'})
        if src_e.get('scale'): e.set('scale', src_e.get('scale'))
        thick[mn] = f'{mn}_thick'; rep[mn] = {'hull_verts': int(len(h0.vertices)), 'thick_verts': int(len(h1.vertices)), 'volume_cm3': [round(h0.volume*1e6, 3), round(h1.volume*1e6, 3)]}
    g.set('mesh', thick[mn])
npair, nt = 0, 0
for pr in root.iter('pair'):
    if pr.get('geom1') in hand_geoms or pr.get('geom2') in hand_geoms:
        pr.set('condim', str(A.condim)); npair += 1
        fr = [float(x) for x in (pr.get('friction') or '1 1 0.005 0.0001 0.0001').split()]
        if len(fr) >= 3 and fr[2] <= 0: fr[2] = A.tors_frac*fr[0]; nt += 1
        pr.set('friction', ' '.join(f'{x:g}' for x in fr))
tree.write(A.dst/'scene.xml')
tj = json.loads((A.dst/'task.json').read_text())
tj['thicken_hand'] = {'from': str(A.src), 'finger_thickness_mm': A.mm, 'condim': A.condim, 'hand_geoms': len(hand_geoms), 'thickened_meshes': len(thick), 'pairs_set': npair,
                      'pairs_torsion_added': nt, 'tors_frac': A.tors_frac, 'meshes': rep, 'note': '(11-20) rebuild contact_ref + valid starts before training'}
(A.dst/'task.json').write_text(json.dumps(tj, indent=1)+'\n')
print(json.dumps({k: v for k, v in tj['thicken_hand'].items() if k != 'meshes'}), '| e.g.', list(rep.items())[:2])
