"""(12-11, user: "you can adjust our pipette model used in simulation with the real one in the videos", then caliper photos of the real ONiLAB
pipette) Copy a task and re-shape its pipette (body right_object + plunger chain) to the measured pipette, keeping every geom name (contact
pairs, contact_ref, tips rule) and the barrel axis (hand_pose_grip.BARREL, x = -7.75 mm):
  body       width across the display face (pipette x, the hook direction) 22.9 -> --width (32.7) mm, scaled about the barrel axis;
             thickness (y) 25.4 -> --thick (24.6) mm; length (nozzle base -> body top) -> --body-len (120.2) mm
  nozzle     the nozzle end stays at z = -127 mm, its length (body bottom -> end) -> --nozzle-len (113.3) mm, radius unchanged
  top        button top -> body top --top-len (20.3) mm (the plunger rod is shortened, the button cap keeps its size)
  hook       rigid: moved out with the wider body (+ (width - 22.9) / 2 in x), its top --hook-drop (18.5) mm below the button top
  ejector    rigid: moved out (- (width - 22.9) / 2 in x), heights follow the body
Collision pieces are moved as whole pieces where they belong to the hook / ejector / plunger, else per vertex with the (piecewise affine) map;
visual meshes per vertex with smooth blends. Sites right_object_tip / right_object_cap follow. Mass / inertia unchanged.
   .venv-rl-head/bin/python -I skills/make_real_pipette.py tasks/task_p01L4vtecG_left_take4 tasks/task_p01L4vtecG_left_take4_rp"""
import argparse, json, shutil
from pathlib import Path
import numpy as np, mujoco

ROOT = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser(); p.add_argument('src'); p.add_argument('dst')
p.add_argument('--width', type=float, default=32.7); p.add_argument('--thick', type=float, default=24.6); p.add_argument('--body-len', type=float, default=120.2)
p.add_argument('--nozzle-len', type=float, default=113.3); p.add_argument('--top-len', type=float, default=20.3); p.add_argument('--hook-drop', type=float, default=18.5)
p.add_argument('--ejector-drop', type=float, default=0., help='(12-11) mm: the ejector moved down along the body (the video shows its tab ~10 mm below the collar)')
p.add_argument('--keep-body', action='store_true', help='(12-11) keep the body where the default (113.3 mm nozzle) model has it and shorten the nozzle from its end '
               '(a variant with another nozzle in the same pipette frame, e.g. the video pipette)')
p.add_argument('--force', action='store_true'); a = p.parse_args()
src, dst = (ROOT/a.src).resolve(), (ROOT/a.dst).resolve()
assert src.parent == dst.parent, 'keep the same folder depth (the scene uses ../../assets paths)'
if dst.exists():
    assert a.force, f'{dst} exists (--force to overwrite)'
    shutil.rmtree(dst)
shutil.copytree(src, dst)

# ---- old landmarks (pipette frame, m) and the new ones
C_X, H0, T0 = -.00775, .01145, .0127          # barrel axis x, body half width (x), half thickness (y)
Z_END, Z_NB, Z_BT, Z_BB, Z_BTOP = -.127, -.0238, .1037, .1275, .1365   # nozzle end, nozzle base, body top, button cap bottom, button top
HOOK_TOP = .1143
sx = (a.width/2e3)/H0; sy = (a.thick/2e3)/T0; dX = a.width/2e3-H0
z_nb = Z_END+(113.3 if a.keep_body else a.nozzle_len)/1e3; z_end = z_nb-a.nozzle_len/1e3; z_bt = z_nb+a.body_len/1e3; z_btop = z_bt+a.top_len/1e3; z_bb = z_btop-(Z_BTOP-Z_BB)
dZ_btn = z_btop-Z_BTOP; dZ_hook = (z_btop-a.hook_drop/1e3)-HOOK_TOP
KZ = np.array([[Z_END, z_end], [Z_NB, z_nb], [Z_BT, z_bt], [Z_BB, z_bb], [Z_BTOP, z_btop]])
print('new: nozzle base %.1f, body top %.1f, button top %.1f mm (old %.1f / %.1f / %.1f); x scale %.3f, y scale %.3f, hook shift %+.1f / %+.1f mm, button %+.1f mm'
      % (z_nb*1e3, z_bt*1e3, z_btop*1e3, Z_NB*1e3, Z_BT*1e3, Z_BTOP*1e3, sx, sy, dX*1e3, dZ_hook*1e3, dZ_btn*1e3))


def zmap(z): return np.interp(z, KZ[:, 0], KZ[:, 1], left=None, right=None)+np.where(z > Z_BTOP, dZ_btn, 0.)+np.where(z < Z_END, 0., 0.)


def smooth(t): t = np.clip(t, 0., 1.); return t*t*(3-2*t)


def body_map(P):
    """the body / nozzle / top map: z piecewise affine, x (y) scaled about the axis inside the body, protrusions beyond the body moved out"""
    x, y, z = P[:, 0], P[:, 1], P[:, 2]; wb = smooth((z-(Z_NB-.0005))/.001)*smooth((Z_BT+.0008-z)/.0016)   # inside the body height range
    r = x-C_X; xs = np.where(np.abs(r) <= H0, C_X+r*sx, x+np.sign(r)*dX)
    return np.stack([x+wb*(xs-x), y+wb*(y*sy-y), zmap(z)], 1)


def hook_map(P): return P+np.array([dX, 0., dZ_hook])


def ejector_map(P): Q = body_map(P); Q[:, 0] = P[:, 0]-dX; Q[:, 2] -= a.ejector_drop/1e3; return Q


def plunger_map(P): return P+np.array([0., 0., dZ_btn])


def visual_map(P):
    """per vertex with blends: hook (beyond the +x face, top), ejector (beyond the -x face, top), button / rod (top, near the axis), else body"""
    x, z = P[:, 0], P[:, 2]; B = body_map(P)
    wh = smooth((x-.0005)/.004)*smooth((z-.0975)/.002); we = smooth((-(x-C_X)-H0-.0002)/.001)*smooth((z-.078)/.002)
    wp = smooth((z-(Z_BT+.003))/.003)*(np.abs(x-C_X) < .0105)
    Q = B*(1-wh-we-wp)[:, None]+hook_map(P)*wh[:, None]+ejector_map(P)*we[:, None]+plunger_map(P)*wp[:, None]
    return Q


HOOK = {f'right_object_{i}' for i in range(26, 36)} | {f'right_object_furn_{i}' for i in range(1, 9)}
EJECT = {'right_object_38', 'right_object_39', 'right_object_furn_9', 'right_object_furn_10'}

sp = mujoco.MjSpec.from_file(str(src/'scene.xml')); m = sp.compile(); d = mujoco.MjData(m); mujoco.mj_kinematics(m, d)
ob = m.body('right_object').id; pl = m.body('pipette_plunger').id
assert np.allclose(d.xpos[m.body('plunger_carrier').id], 0) and np.allclose(d.xmat[m.body('plunger_carrier').id], np.eye(3).ravel()), 'carrier at the origin at qpos0'
Tpl = d.xpos[pl].copy(); assert np.allclose(d.xmat[pl], np.eye(3).ravel())   # plunger body frame in the carrier (= pipette, welded) frame
(dst/'meshes_rp').mkdir(exist_ok=True); report = {}
for g in range(m.ngeom):
    b = m.geom_bodyid[g]
    if b not in (ob, pl): continue
    nm = m.geom(g).name; gs = sp.geom(nm)
    if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:   # the plunger rod capsule: follow the button
        if b == pl:
            ft = np.asarray(gs.fromto, float)
            if np.isfinite(ft).all(): gs.fromto = ft+np.array([0., 0., dZ_btn, 0., 0., dZ_btn])
            else: gs.pos = gs.pos+np.array([0., 0., dZ_btn])
            report[nm] = 'capsule moved %+.1f mm' % (dZ_btn*1e3)
        continue
    mi = m.geom_dataid[g]; v = m.mesh_vert[m.mesh_vertadr[mi]:m.mesh_vertadr[mi]+m.mesh_vertnum[mi]].astype(np.float64)
    f = m.mesh_face[m.mesh_faceadr[mi]:m.mesh_faceadr[mi]+m.mesh_facenum[mi]]
    R = np.zeros(9); mujoco.mju_quat2Mat(R, m.geom_quat[g]); P = v@R.reshape(3, 3).T+m.geom_pos[g]   # body frame
    if b == pl: P = P+Tpl                                                                            # -> pipette frame
    vis = m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0 and m.geom_group[g] == 1
    if b == pl: Q = visual_map(P) if vis else plunger_map(P); kind = 'plunger'
    elif nm in HOOK: Q = hook_map(P); kind = 'hook'
    elif nm in EJECT: Q = ejector_map(P); kind = 'ejector'
    elif vis: Q = visual_map(P); kind = 'visual'
    else: Q = body_map(P); kind = 'body/nozzle'
    if b == pl: Q = Q-Tpl
    fn = f'meshes_rp/{nm}.obj'
    with open(dst/fn, 'w') as fo:
        fo.write(''.join('v %.7f %.7f %.7f\n' % tuple(q) for q in Q)); fo.write(''.join('f %d %d %d\n' % tuple(t+1) for t in f))
    mname = 'rp_'+nm; ms = sp.add_mesh(); ms.name = mname; ms.file = fn; old = sp.mesh(m.mesh(mi).name)
    ms.inertia = old.inertia; ms.maxhullvert = old.maxhullvert   # (thin visual shells use inertia "shell")
    gs.meshname = mname; gs.pos = [0., 0., 0.]; gs.quat = [1., 0., 0., 0.]
    report[nm] = dict(kind=kind, old_box_mm=[(P-(Tpl if b == pl else 0)).min(0).round(4).tolist(), (P).max(0).round(4).tolist()] if False else None,
                      new_box_mm=(np.r_[(Q+(Tpl if b == pl else 0)).min(0), (Q+(Tpl if b == pl else 0)).max(0)]*1e3).round(1).tolist())
for s_ in ('right_object_tip', 'right_object_cap'):
    ss = sp.site(s_); P = np.asarray(ss.pos, float)[None]; ss.pos = (plunger_map(P) if s_.endswith('cap') else body_map(P))[0]
sp.modelfiledir = str(dst)   # relative mesh paths (meshes_rp/..., ../../assets/...) resolve from the new task folder
xml = sp.to_xml(); (dst/'scene.xml').write_text(xml)
m2 = mujoco.MjModel.from_xml_path(str(dst/'scene.xml')); d2 = mujoco.MjData(m2); mujoco.mj_kinematics(m2, d2)


def extent(mm, dd, bodies):
    V = []
    for g in range(mm.ngeom):
        if mm.body(mm.geom_bodyid[g]).name not in bodies or mm.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or mm.geom_contype[g] == 0: continue
        mi = mm.geom_dataid[g]; v = mm.mesh_vert[mm.mesh_vertadr[mi]:mm.mesh_vertadr[mi]+mm.mesh_vertnum[mi]]; V.append(v@dd.geom_xmat[g].reshape(3, 3).T+dd.geom_xpos[g]-(dd.xpos[mm.body(mm.geom_bodyid[g]).id]-(0 if mm.body(mm.geom_bodyid[g]).name == 'right_object' else dd.xpos[mm.body('plunger_carrier').id])))
    V = np.concatenate(V); return V


def body_box(mm, dd, names):
    V = []
    for nm in names:
        g = mm.geom(nm).id; mi = mm.geom_dataid[g]; v = mm.mesh_vert[mm.mesh_vertadr[mi]:mm.mesh_vertadr[mi]+mm.mesh_vertnum[mi]]; R = np.zeros(9); mujoco.mju_quat2Mat(R, mm.geom_quat[g]); V.append(v@R.reshape(3, 3).T+mm.geom_pos[g])
    V = np.concatenate(V); return V.min(0)*1e3, V.max(0)*1e3


for tag, mm in (('old', m), ('new', m2)):
    lo, hi = body_box(mm, None, ['right_object_25', 'right_object_furn_0']); hk = body_box(mm, None, sorted(HOOK)); ej = body_box(mm, None, sorted(EJECT)); nz = body_box(mm, None, ['right_object_shaft_%d' % i for i in range(6)])
    print('%s body x %.1f..%.1f (width %.1f) y %.1f..%.1f (thick %.1f) z %.1f..%.1f (len %.1f) | hook x ..%.1f top %.1f | ejector x %.1f.. | nozzle z %.1f..%.1f (len %.1f)' % (
        tag, lo[0], hi[0], hi[0]-lo[0], lo[1], hi[1], hi[1]-lo[1], lo[2], hi[2], hi[2]-lo[2], hk[1][0], hk[1][2], ej[0][0], nz[0][2], nz[1][2], nz[1][2]-nz[0][2]))
print('sites:', {m2.site(i).name: m2.site_pos[i].round(4).tolist() for i in range(m2.nsite) if m2.site(i).name.startswith('right_object')})
print('pairs', len(sp.pairs), 'ngeom', m2.ngeom, 'nmesh', m2.nmesh)
t = json.loads((dst/'task.json').read_text())
t['real_pipette'] = dict(source='skills/make_real_pipette.py (12-11, caliper photos of the ONiLAB pipette)', from_task=str(src.relative_to(ROOT)), args=vars(a),
                         new_mm=dict(nozzle_base=z_nb*1e3, body_top=z_bt*1e3, button_top=z_btop*1e3, hook_top=(z_btop*1e3-a.hook_drop)), x_scale=sx, y_scale=sy, hook_shift_mm=[dX*1e3, dZ_hook*1e3],
                         note='geom names unchanged; mass / inertia unchanged; collision pieces of hook / ejector / plunger moved rigidly')
(dst/'task.json').write_text(json.dumps(t, indent=1)); (dst/'real_pipette_report.json').write_text(json.dumps(report, indent=1))
print('wrote', dst)
