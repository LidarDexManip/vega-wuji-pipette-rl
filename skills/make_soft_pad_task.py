"""(12-15, user: "the hand padding are soft material not rigid body, could you be reflected in the simulation?")
Soft-pad copy of a task: the glove's COVER pieces (the pads: every hand collision geom whose mesh name contains 'cover' - palm, thenar,
proximal and middle-phalanx covers; the bare hardware pieces, fingertips included, stay as they are) get compliant contacts with the pipette.

MuJoCo has rigid bodies only, so the pad is a soft CONTACT, not a deforming body:
  pair solimp  (dmin, dmax, width) = (0.5, 0.95, 3 mm): the contact engages at first touch with a low impedance and stiffens as the pad is
               pressed in, reaching the stiff value at 3 mm - light loads sink in, the pad 'bottoms out' near its thickness;
  option impratio 20 (elliptic cones): friction rows 20x stiffer than the normal ones, so the soft normal does not make the pipette creep
               down the grip under gravity (without it the creep doubles; with it it is below the rigid scene's).
Measured (CPU MuJoCo, the 7 ONiLAB family start grips held 3 s, scratch soft/rig.py): pads sink p50 0.6 mm (max 1.6 mm at ~3 N), pad pieces
in contact 7 -> 23 (the neighbours touch once the pad gives), creep 0.01-0.12 mm/s (rigid scene: 0.09-0.29). The three numbers are a choice,
not a measurement of the real pad: replace them when the pad's thickness / hardness is known.
   make_soft_pad_task.py SRC_TASK DST_TASK [--dmin .5] [--dmax .95] [--width-mm 3] [--impratio 20]"""
import argparse, re, shutil, json
from pathlib import Path
import mujoco
ROOT = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser(); ap.add_argument('src'); ap.add_argument('dst'); ap.add_argument('--dmin', type=float, default=.5); ap.add_argument('--dmax', type=float, default=.95)
ap.add_argument('--width-mm', type=float, default=3.); ap.add_argument('--impratio', type=float, default=20.); A = ap.parse_args()
SRC, DST = ROOT/A.src, ROOT/A.dst; assert SRC.resolve() != DST.resolve()
if DST.exists(): shutil.rmtree(DST)
shutil.copytree(SRC, DST); m = mujoco.MjModel.from_xml_path(str(SRC/'scene.xml'))
cov = {m.geom(g).name for g in range(m.ngeom) if (m.geom(g).name or '').startswith('collision_hand_') and 'cover' in m.mesh(m.geom_dataid[g]).name}
obj = {m.geom(g).name for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name in ('right_object', 'left_object', 'plunger_carrier', 'pipette_plunger')}
imp = f'{A.dmin:g} {A.dmax:g} {A.width_mm*1e-3:g} 0.5 2'; n = 0; out = []
for line in (SRC/'scene.xml').read_text().splitlines():
    mm = re.search(r'<pair geom1="([^"]+)" geom2="([^"]+)"', line)
    if mm and ((mm.group(1) in cov and mm.group(2) in obj) or (mm.group(2) in cov and mm.group(1) in obj)):
        assert 'solimp="' in line; line = re.sub(r'solimp="[^"]*"', f'solimp="{imp}"', line); n += 1
    if '<option ' in line: assert 'impratio' not in line; line = line.replace('<option ', f'<option impratio="{A.impratio:g}" ', 1)
    out.append(line)
(DST/'scene.xml').write_text('\n'.join(out)+'\n'); m2 = mujoco.MjModel.from_xml_path(str(DST/'scene.xml'))
ch = int(((m2.pair_solimp != m.pair_solimp).any(1)).sum()); assert ch == n and m2.npair == m.npair and abs(m2.opt.impratio-A.impratio) < 1e-9
tj = json.loads((DST/'task.json').read_text()); tj['soft_pads'] = dict(source=A.src, cover_geoms=len(cov), pairs=n, solimp=imp, impratio=A.impratio, note='glove cover pieces x pipette: soft contact (skills/make_soft_pad_task.py); values are a choice, not measured on the real pad')
(DST/'task.json').write_text(json.dumps(tj, indent=1))
print(f'{A.dst}: {len(cov)} cover geoms, {n} cover-pipette pairs -> solimp {imp}; impratio {m2.opt.impratio:g}')
