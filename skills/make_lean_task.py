"""(12-15, user: "could you use this to train from OP11C 2e8 checkpoint: 精简场景 + 16384 个环境")
Lean copy of a task for the IN-HAND families (the pipette stays in the holding hand, the tube is never used): the same model - every
body, joint, actuator, geom and explicit contact pair is kept, so observations, actions and checkpoints stay compatible - with the parts
of the collision world that the in-hand motions never use switched off:

  tube (left_object)      its colliding piece gets contype / conaffinity 0 and the body gravcomp 1: it hovers where the start state puts it
                          (in its rack hole) instead of resting on 24 rack pieces (24 of the ~29 contacts and 96 of the ~128 constraint
                          rows of every world came from this);
  racks and stands        furn_rackv_*, furn_rack_plate_*, furn_stand_* (763 of the 770 world geoms): contype 0. They only served the tube
                          and the pipette's stand; with them gone the broadphase has ~5 k candidate geom pairs instead of ~150 k.

Kept as they are: the table (furn_table_*) and the guard box, all robot geoms, the pipette, and all 9654 explicit pairs - so the contacts
that DO occur in the in-hand rollouts stay (measured on OP11C 2e8, 88 worlds x 2: forearm link on the table edge in 6 of the 11 clips,
arm link 4 on the lift column in one, arm link 7 on the pipette in 2 worlds, a dropped pipette on the table).
Not for the pickup / rack tasks: there the stand and the racks are part of the task.

   make_lean_task.py SRC_TASK DST_TASK"""
import argparse, re, shutil, json
from pathlib import Path
import mujoco
ROOT = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser(); ap.add_argument('src'); ap.add_argument('dst'); A = ap.parse_args()
SRC, DST = ROOT/A.src, ROOT/A.dst; assert SRC.resolve() != DST.resolve()
OFF = ('furn_rackv_', 'furn_rack_plate_', 'furn_stand_')   # world geoms taken out of the collision world
if DST.exists(): shutil.rmtree(DST)
shutil.copytree(SRC, DST); m0 = mujoco.MjModel.from_xml_path(str(SRC/'scene.xml'))
tube = [m0.geom(g).name for g in range(m0.ngeom) if m0.body(m0.geom_bodyid[g]).name == 'left_object' and (m0.geom_contype[g] or m0.geom_conaffinity[g])]
out = []; n_w = n_t = n_b = 0
def flag(line, k, v):
    return re.sub(rf' {k}="[^"]*"', f' {k}="{v}"', line) if f' {k}="' in line else line.replace('<geom ', f'<geom {k}="{v}" ', 1)
for line in (SRC/'scene.xml').read_text().splitlines():
    mm = re.search(r'<geom name="([^"]+)"', line)
    if mm and mm.group(1).startswith(OFF): line = flag(flag(line, 'contype', 0), 'conaffinity', 0); n_w += 1
    elif mm and mm.group(1) in tube: line = flag(flag(line, 'contype', 0), 'conaffinity', 0); n_t += 1
    if '<body name="left_object"' in line: assert 'gravcomp' not in line; line = line.replace('<body name="left_object"', '<body name="left_object" gravcomp="1"', 1); n_b += 1
    out.append(line)
(DST/'scene.xml').write_text('\n'.join(out)+'\n'); m = mujoco.MjModel.from_xml_path(str(DST/'scene.xml'))
assert n_b == 1 and n_t == len(tube) >= 1 and n_w > 0
assert (m.nq, m.nv, m.nu, m.nbody, m.ngeom, m.npair, m.njnt, m.neq) == (m0.nq, m0.nv, m0.nu, m0.nbody, m0.ngeom, m0.npair, m0.njnt, m0.neq)
assert all(m.geom(g).name == m0.geom(g).name for g in range(m.ngeom)) and (m.pair_geom1 == m0.pair_geom1).all() and (m.pair_geom2 == m0.pair_geom2).all()
assert (m.pair_friction == m0.pair_friction).all() and (m.pair_solimp == m0.pair_solimp).all() and (m.body_mass == m0.body_mass).all()
chg = [g for g in range(m.ngeom) if (m.geom_contype[g], m.geom_conaffinity[g]) != (m0.geom_contype[g], m0.geom_conaffinity[g])]
assert len(chg) == n_w+n_t and all(m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0 for g in chg)
def cand(mm_):   # candidate geom pairs of the contype / conaffinity filter (same body and parent-child excluded roughly: different bodies only)
    c, a, b = mm_.geom_contype, mm_.geom_conaffinity, mm_.geom_bodyid; ok = ((c[:, None] & a[None]) | (c[None] & a[:, None])) != 0
    return int((ok & (b[:, None] != b[None])).sum()//2)
rep = dict(src=A.src, world_geoms_off=n_w, tube_geoms_off=n_t, world_geoms_still_colliding=[m.geom(g).name for g in range(m.ngeom) if m.geom_bodyid[g] == 0 and m.geom_contype[g]],
           candidate_geom_pairs=[cand(m0), cand(m)], explicit_pairs=int(m.npair), tube_gravcomp=float(m.body_gravcomp[m.body('left_object').id]))
(DST/'lean_report.json').write_text(json.dumps(rep, indent=1)+'\n'); print(json.dumps(rep))
