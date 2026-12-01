"""(11-24) Copy of a task with explicit contact pairs between the right-hand collision geoms and the table geoms.

Why: the furniture geoms have priority 1 (the hand 0), so a default hand-table contact takes ALL its parameters from the table; the hand's
solimp / solref cannot change it, and softening the table would also sink the pipette into it. With explicit pairs the hand-table contacts
get their own per-world parameters (pair_solimp), which tracker_env's soft penetration allowance (pen_allow.mode = soft) relaxes.
MuJoCo Warp: an explicit pair replaces the default contact of exactly that geom pair (no duplicate, other geoms untouched).
Each pair copies what the default contact used: the higher-priority geom's condim, friction (sliding, sliding, torsional, rolling,
rolling), solref, solimp; margin = the two geoms' margins added (MuJoCo Warp), gap likewise. vega_res_env applies dr.friction_furniture
to these pairs too (the default contacts got it through the furniture geom friction).
   add_hand_table_pairs.py SRC_TASK DST_TASK [--furn-prefix furn_table] [--hand-prefix collision_hand_right]"""
import argparse, json, shutil
import xml.etree.ElementTree as ET
from pathlib import Path
import mujoco

p = argparse.ArgumentParser(); p.add_argument('src', type=Path); p.add_argument('dst', type=Path)
p.add_argument('--furn-prefix', default='furn_table'); p.add_argument('--hand-prefix', default='collision_hand_right'); A = p.parse_args()
assert not A.dst.exists(), f'{A.dst} exists'
m = mujoco.MjModel.from_xml_path(str(A.src/'scene.xml'))
hand = [g for g in range(m.ngeom) if (m.geom(g).name or '').startswith(A.hand_prefix)]
furn = [g for g in range(m.ngeom) if (m.geom(g).name or '').startswith(A.furn_prefix)]
assert hand and furn and all(m.geom(g).name for g in hand+furn), 'unnamed geoms'
existing = {(int(m.pair_geom1[k]), int(m.pair_geom2[k])) for k in range(m.npair)}
f_ = lambda v: ' '.join(f'{float(x):.6g}' for x in v)
shutil.copytree(A.src, A.dst)
tree = ET.parse(A.dst/'scene.xml'); root = tree.getroot(); con = root.find('contact')
if con is None: con = ET.SubElement(root, 'contact')
n = 0
for h in hand:
    for t in furn:
        if (h, t) in existing or (t, h) in existing: continue
        c = (m.geom_contype[h] & m.geom_conaffinity[t]) or (m.geom_contype[t] & m.geom_conaffinity[h])
        if not c: continue   # no default contact today: nothing to replace
        hi = t if m.geom_priority[t] > m.geom_priority[h] else h if m.geom_priority[h] > m.geom_priority[t] else None
        assert hi is not None, 'equal priorities: the default contact mixes parameters (not handled)'
        fr = m.geom_friction[hi]
        ET.SubElement(con, 'pair', {'geom1': m.geom(h).name, 'geom2': m.geom(t).name, 'condim': str(int(m.geom_condim[hi])),
                                    'friction': f_([fr[0], fr[0], fr[1], fr[2], fr[2]]), 'solref': f_(m.geom_solref[hi]), 'solimp': f_(m.geom_solimp[hi]),
                                    'margin': f_([m.geom_margin[h]+m.geom_margin[t]]), 'gap': f_([m.geom_gap[h]+m.geom_gap[t]])})
        n += 1
tree.write(A.dst/'scene.xml')
m2 = mujoco.MjModel.from_xml_path(str(A.dst/'scene.xml')); assert m2.npair == m.npair+n
tj = json.loads((A.dst/'task.json').read_text())
tj['hand_table_pairs'] = {'n': n, 'hand_prefix': A.hand_prefix, 'furn_prefix': A.furn_prefix, 'from': str(A.src), 'tool': 'tracker/add_hand_table_pairs.py'}
(A.dst/'task.json').write_text(json.dumps(tj, indent=1)+'\n')
print(f'{A.dst}: {n} hand-table pairs ({len(hand)} hand geoms x {len(furn)} table geoms), npair {m.npair} -> {m2.npair}')
