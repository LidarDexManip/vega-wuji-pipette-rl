"""(12-11, user: caliper photos of the 50 mL screw-cap tube of the two-hand clips, "could you first model them in the simulation")
Parametric MuJoCo model of the tube + its screw cap -> assets/tube50/: tube50.xml (the two bodies, to paste / include), scene_tube50.xml
(stand-alone scene to look at it), the visual meshes and tube50_report.json.

Frame: origin at the tube's TIP, +z along the axis toward the cap (so z is "mm above the tip", the way it was measured).
  tube    `tube50`         free joint `tube50_joint`; blunt cone (tip -> cone_h), straight wall up to the rim; hollow: convex wall segments
  thread  `tube50_thread`  child of the tube, no geometry: hinge `tube50_cap_turn` (about z, + = unscrew, counter-clockwise seen from above
                           the cap) + slide `tube50_cap_lift`, tied by the tendon equality `tube50_cap_screw`: lift = lead / (2 pi) x turn; the ranges
                           end where the thread lets go (turns x lead). Turning friction = frictionloss on the hinge.
  cap     `tube50_cap`     its OWN free body (`tube50_cap_joint`), held on the thread by the weld `tube50_cap_hold`. Switch that weld off
                           (data.eq_active) when the turn reaches the end of the thread and the cap is a loose object that can be carried
                           away and collides with the tube: skills/tube50_util.py does this (Tube50.update) and sets / reads states.
A released cap is not caught by the thread again (screwing back on is not modelled). The cap is hollow and clears the tube (radially by
the skirt, 0.3 mm above the rim), so cap-tube contact can stay on all the time. The constraints on these very light parts are deliberately
stiff (solref 0.005 = 2 x the scene's 2.5 ms step; with a longer step MuJoCo clamps it and they get softer).

Measured (caliper, 12-11): body OD 28.89 | cap OD 34.82 (over its colour band) | cap height 13.10 | tip -> underside of the cap 104.21 |
start of the cone -> underside of the cap 90.21 (so the cone is 14.0 high; a separate reading of 14.56 mm was not labelled).
Assumed, not measured: wall 1.2 mm, tip radius 3.5 mm, cap top 1.6 mm / skirt 1.3 mm thick, thread lead 5 mm per turn engaged for 1 turn,
turning friction of the thread 0.01 N m (so a straight pull
below ~12 N does not back-drive it), masses 10.5 g + 2.8 g (typical polypropylene tube), friction as the scene's pipette pairs. The colour bands are drawn as plain rings where
they sit (cap side; body 10.5-19.5 mm below the cap); their stripes are not modelled - the trackers learn the real texture from the video.
   .venv-rl-head/bin/python -I skills/make_tube50.py [--out assets/tube50] [--body-od 28.89] [--cap-od 34.82] [--cap-h 13.10]
                                                    [--tip-to-cap 104.21] [--cyl-to-cap 90.21] [--lead 5] [--turns 1] [--thread-friction 0.01] ..."""
import argparse, json
from pathlib import Path
import numpy as np

p = argparse.ArgumentParser(); p.add_argument('--out', default=str(Path(__file__).resolve().parents[1]/'assets'/'tube50'))
for k, v in dict(body_od=28.89, cap_od=34.82, cap_h=13.10, tip_to_cap=104.21, cyl_to_cap=90.21, tip_r=3.5, wall=1.2, cap_top=1.6, cap_skirt=1.3, rim_h=2.5, rim_extra=0.4,
                 lead=5.0, turns=1.0, thread_friction=0.01, rim_gap=0.3, mass_tube=10.5, mass_cap=2.8, mass_thread=0.3, band_cap_gap=0.5, band_body_top=10.5, band_body_bot=19.5, nseg=24).items():
    p.add_argument('--'+k.replace('_', '-'), type=type(v), default=v)
a = p.parse_args(); mm = 1e-3; out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
R = a.body_od/2*mm; RC = a.cap_od/2*mm; HC = a.cap_h*mm; ZC = a.tip_to_cap*mm; HK = (a.tip_to_cap-a.cyl_to_cap)*mm; RT = a.tip_r*mm; W = a.wall*mm
ZR = ZC+HC-a.cap_top*mm          # the tube's rim sits under the cap's top plate
RCI = RC-a.cap_skirt*mm; LIFT = a.lead*mm*a.turns; TURN = 2*np.pi*a.turns; NS = a.nseg
assert HK > 2*mm and RCI > R+.3*mm, 'cone height / cap clearance'


def revolve(prof, n=72):
    """triangle mesh of a closed (r, z) profile revolved about z (profile counter-clockwise in the r-z half plane -> outward normals)."""
    prof = np.asarray(prof, float); m = len(prof); ang = np.linspace(0, 2*np.pi, n, endpoint=False)
    V = np.array([[r*np.cos(t), r*np.sin(t), z] for t in ang for r, z in prof]); F = []
    for i in range(n):
        j = (i+1) % n
        for k in range(m):
            k2 = (k+1) % m; q = [i*m+k, j*m+k, j*m+k2, i*m+k2]
            if prof[k, 0] < 1e-9 and prof[k2, 0] < 1e-9: continue
            F += [[q[0], q[1], q[2]], [q[0], q[2], q[3]]]
    return V, np.array(F)


def write_obj(path, V, F):
    with open(path, 'w') as f:
        f.write(''.join(f'v {x:.6f} {y:.6f} {z:.6f}\n' for x, y, z in V)); f.write(''.join(f'f {i+1} {j+1} {k+1}\n' for i, j, k in F))


def seg_prism(r0a, r1a, za, r0b, r1b, zb, t0, t1):
    """convex wall piece between angles t0, t1: inner / outer radius r0a, r1a at height za and r0b, r1b at zb."""
    return np.array([[r*np.cos(t), r*np.sin(t), z] for z, (r0, r1) in ((za, (r0a, r1a)), (zb, (r0b, r1b))) for r in (r0, r1) for t in (t0, t1)])


vtx = lambda V: ' '.join(f'{v:.6g}' for v in np.round(np.asarray(V), 7).ravel())
g4 = lambda V: ' '.join('%.4g' % v for v in np.asarray(V).ravel())   # inertias: vtx rounds to 1e-7, too coarse for the cap
# ---- visual meshes (outer + inner surface, so the tube reads as hollow)
tube_prof = [(0, 0), (RT, 0), (R, HK), (R, ZR), (R-W, ZR), (R-W, HK+W*.6), (max(RT-W*.5, .8*mm), W), (0, W)]
cap_prof = [(RCI, 0), (RC+a.rim_extra*mm, 0), (RC+a.rim_extra*mm, a.rim_h*mm), (RC, a.rim_h*mm), (RC, HC), (0, HC), (0, HC-a.cap_top*mm), (RCI, HC-a.cap_top*mm)]
Vt, Ft = revolve(tube_prof); Vc, Fc = revolve(cap_prof); write_obj(out/'tube50_body.obj', Vt, Ft); write_obj(out/'tube50_cap.obj', Vc, Fc)
# ---- collision pieces
ang = np.linspace(0, 2*np.pi, NS+1); tube_pieces = []; cap_pieces = []
tube_pieces.append(np.array([[r*np.cos(t), r*np.sin(t), z] for t in ang[:-1] for r, z in ((RT, 0), (RT+(R-RT)*W/HK, W))]))                     # tip plug (solid)
for i in range(NS):
    tube_pieces.append(seg_prism(max(RT-W*.5, .8*mm), RT+(R-RT)*W/HK, W, R-W, R, HK, ang[i], ang[i+1]))                                         # cone wall
    tube_pieces.append(seg_prism(R-W, R, HK, R-W, R, ZR-a.rim_gap*mm, ang[i], ang[i+1]))                                                                     # straight wall
    cap_pieces.append(seg_prism(RCI, RC, 0, RCI, RC, HC-a.cap_top*mm, ang[i], ang[i+1]))                                                        # cap skirt
cap_pieces.append(np.array([[RC*np.cos(t), RC*np.sin(t), z] for t in ang[:-1] for z in (HC-a.cap_top*mm, HC)]))                                # cap top plate
# ---- inertia of thin shells (about each body's own centre of mass), from the visual meshes' surface
def shell_inertia(V, F, mass):
    """centre of mass and principal inertia (about it) of a thin shell of this mass spread evenly over the mesh surface. 12-12 fixes: the
    centre of mass was not divided by the mass (it came out ~0.6 mm from the tip), and each triangle was lumped at its centroid, which
    undercounts the long wall triangles; now the exact second moment of every triangle."""
    T = V[F]; A = .5*np.linalg.norm(np.cross(T[:, 1]-T[:, 0], T[:, 2]-T[:, 0]), axis=1); w = A/A.sum()*mass; com = (w[:, None]*T.mean(1)).sum(0)/mass
    D = T-com; S = D.sum(1); E = (np.einsum('t,tki,tkj->ij', w, D, D)+np.einsum('t,ti,tj->ij', w, S, S))/12.
    return com, np.array([E[1, 1]+E[2, 2], E[0, 0]+E[2, 2], E[0, 0]+E[1, 1]])
comt, It = shell_inertia(Vt, Ft, (a.mass_tube-a.mass_thread)*mm); comc, Ic = shell_inertia(Vc, Fc, a.mass_cap*mm)
band = lambda name, r, z0, z1, rgba: f'<geom name="{name}" type="cylinder" size="{r+.15*mm:.6f} {(z1-z0)/2:.6f}" pos="0 0 {(z0+z1)/2:.6f}" contype="0" conaffinity="0" group="2" rgba="{rgba}"/>'
L = ['<!-- generated by skills/make_tube50.py - edit the script, not this file. Frame: origin at the tube tip, +z toward the cap. -->',
     '<mujocoinclude>', '  <asset>',
     '    <material name="tube50_clear" specular="0.2" shininess="0.8" rgba="0.86 0.92 0.96 0.38"/>', '    <material name="tube50_blue" specular="0.3" shininess="0.5" rgba="0.08 0.20 0.78 1"/>',
     '    <mesh name="tube50_body" file="tube50_body.obj"/>', '    <mesh name="tube50_cap" file="tube50_cap.obj"/>']
L += [f'    <mesh name="tube50_piece_{i}" vertex="{vtx(P)}"/>' for i, P in enumerate(tube_pieces)]+[f'    <mesh name="tube50_cap_piece_{i}" vertex="{vtx(P)}"/>' for i, P in enumerate(cap_pieces)]
STIFF = 'solref="0.005 1" solimp="0.9995 0.9999 0.0001"'; Z0 = .02
L += ['  </asset>', '  <worldbody>', f'    <body name="tube50" pos="0 0 {Z0}">',
      f'      <inertial pos="{vtx(comt)}" mass="{(a.mass_tube-a.mass_thread)*mm:.5f}" diaginertia="{g4(It)}"/>', '      <joint name="tube50_joint" type="free" armature="0.0001" damping="0.01" frictionloss="0.0001"/>',
      '      <geom name="tube50_visual" type="mesh" mesh="tube50_body" material="tube50_clear" contype="0" conaffinity="0" group="1"/>',
      '      '+band('tube50_band_body', R, ZC-a.band_body_bot*mm, ZC-a.band_body_top*mm, '0.93 0.78 0.20 1')]
L += [f'      <geom name="tube50_col_{i}" type="mesh" mesh="tube50_piece_{i}" group="3" condim="4" friction="1.5 0.02 0.001"/>' for i in range(len(tube_pieces))]
L += [f'      <site name="tube50_tip" size="0.002" pos="0 0 0" group="3"/>', f'      <site name="tube50_mouth" size="0.002" pos="0 0 {ZR:.6f}" group="3"/>',
      f'      <body name="tube50_thread" pos="0 0 {ZC:.6f}">', f'        <inertial pos="0 0 0" mass="{a.mass_thread*mm:.5f}" diaginertia="2e-8 2e-8 2e-8"/>',
      f'        <joint name="tube50_cap_turn" type="hinge" axis="0 0 1" range="0 {TURN:.5f}" limited="true" armature="2e-6" damping="0.0002" frictionloss="{a.thread_friction:g}" '
      f'solreflimit="0.005 1" solimplimit="0.9995 0.9999 0.0001" solreffriction="0.005 1" solimpfriction="0.9995 0.9999 0.0001"/>',
      f'        <joint name="tube50_cap_lift" type="slide" axis="0 0 1" range="0 {LIFT:.6f}" limited="true" armature="0.002" damping="0.02" solreflimit="0.005 1" solimplimit="0.9995 0.9999 0.0001"/>',
      '        <site name="tube50_thread" size="0.002" group="3"/>', '      </body>', '    </body>',
      f'    <body name="tube50_cap" pos="0 0 {Z0+ZC:.6f}">', f'      <inertial pos="{vtx(comc)}" mass="{a.mass_cap*mm:.5f}" diaginertia="{g4(Ic)}"/>',
      '      <joint name="tube50_cap_joint" type="free" armature="0.000002" damping="0.0005" frictionloss="0.00001"/>',
      '      <geom name="tube50_cap_visual" type="mesh" mesh="tube50_cap" material="tube50_blue" contype="0" conaffinity="0" group="1"/>',
      '      '+band('tube50_band_cap', RC, a.rim_h*mm, HC-a.band_cap_gap*mm, '0.90 0.25 0.55 1')]
L += [f'      <geom name="tube50_cap_col_{i}" type="mesh" mesh="tube50_cap_piece_{i}" group="3" condim="4" friction="1.5 0.02 0.001"/>' for i in range(len(cap_pieces))]
L += [f'      <site name="tube50_cap_top" size="0.002" pos="0 0 {HC:.6f}" group="3"/>', '    </body>', '  </worldbody>',
      # the screw as a tendon (lift - lead / 2 pi x turn) held at 0: a tendon equality is scaled by its real inertia; a joint-joint equality
      # is scaled by 1 / (hinge inertia) and came out ~1000 x too soft along the axis (5 N lifted the cap without turning it)
      '  <tendon>', f'    <fixed name="tube50_screw"><joint joint="tube50_cap_lift" coef="1"/><joint joint="tube50_cap_turn" coef="{-a.lead*mm/(2*np.pi):.9f}"/></fixed>', '  </tendon>', '  <equality>',
      f'    <tendon name="tube50_cap_screw" tendon1="tube50_screw" {STIFF}/>',
      f'    <weld name="tube50_cap_hold" body1="tube50_thread" body2="tube50_cap" relpose="0 0 0 1 0 0 0" {STIFF}/>', '  </equality>', '</mujocoinclude>']
(out/'tube50.xml').write_text('\n'.join(L)+'\n')
(out/'scene_tube50.xml').write_text('''<mujoco model="tube50_demo">
  <compiler angle="radian" meshdir="."/>
  <option timestep="0.0025" integrator="implicitfast" cone="elliptic"/>
  <visual><global offwidth="1600" offheight="1200"/><quality shadowsize="4096"/><headlight ambient="0.55 0.55 0.55" diffuse="0.5 0.5 0.5" specular="0.1 0.1 0.1"/></visual>
  <include file="tube50.xml"/>
  <worldbody>
    <light pos="0.3 -0.4 0.6" dir="-0.4 0.5 -0.8" diffuse="0.5 0.5 0.5"/>
    <geom name="floor" type="plane" size="0.5 0.5 0.01" rgba="0.95 0.95 0.95 1" friction="1 0.02 0.001"/>
  </worldbody>
</mujoco>
''')
rep = dict(frame='origin at the tube tip, +z toward the cap, metres', measured_mm=dict(body_od=a.body_od, cap_od=a.cap_od, cap_h=a.cap_h, tip_to_cap_underside=a.tip_to_cap, cone_start_to_cap_underside=a.cyl_to_cap, unlabelled_reading=14.56),
           derived_mm=dict(cone_h=round(HK/mm, 2), tube_len_to_rim=round(ZR/mm, 2), total_len_capped=round((ZC+HC)/mm, 2), cap_inner_d=round(2*RCI/mm, 2)),
           assumed=dict(wall_mm=a.wall, tip_r_mm=a.tip_r, cap_top_mm=a.cap_top, cap_skirt_mm=a.cap_skirt, thread_lead_mm_per_turn=a.lead, turns_engaged=a.turns, thread_turning_friction_Nm=a.thread_friction,
                        mass_tube_g=a.mass_tube, mass_cap_g=a.mass_cap, of_the_tube_mass_on_the_thread_body_g=a.mass_thread, rim_clearance_under_cap_mm=a.rim_gap),
           joints=dict(tube50_joint='free (tube)', tube50_cap_joint='free (cap)', tube50_cap_turn=f'thread hinge about z, 0..{TURN:.3f} rad, + = unscrew', tube50_cap_lift=f'thread slide along z, 0..{LIFT/mm:.1f} mm',
                       tube50_cap_screw='tendon equality: lift = lead / (2 pi) x turn', tube50_cap_hold='weld thread-cap; switch off (data.eq_active) at the end of the thread = cap released'),
           pieces=dict(tube=len(tube_pieces), cap=len(cap_pieces)),
           inertial=dict(tube_com_z_mm=round(float(comt[2])/mm, 2), tube_diaginertia=[float('%.4g' % v) for v in It], cap_com_z_above_its_underside_mm=round(float(comc[2])/mm, 2), cap_diaginertia=[float('%.4g' % v) for v in Ic]))
(out/'tube50_report.json').write_text(json.dumps(rep, indent=1))
print(f'wrote {out}/tube50.xml (+ scene_tube50.xml, 2 obj, report) | cone {HK/mm:.1f} mm, tube to its rim {ZR/mm:.1f} mm, capped length {(ZC+HC)/mm:.1f} mm, cap inner diameter {2*RCI/mm:.1f} mm, '
      f'{len(tube_pieces)} + {len(cap_pieces)} collision pieces, thread {a.lead:g} mm / turn x {a.turns:g} turn')
