"""The OBJECT the take is about, for every stage of the dual RGB-D pipeline (the module keeps its first name: it began as the pipette's).
Which object = which task scene: DUAL_TASK (environment), else "task" in the work folder's take.json (run.sh writes it), else the pipette task.
The scene's body `right_object` is the object; a task whose folder has an object.json (skills/make_tube_task.py writes one) describes
another object, without it the object is the pipette.
  pipette (mesh)   surface samples from the scene's visual meshes, labelled 0 body / 1 blue (button, hook top, ejector) / 2 nozzle;
                   signed distance = convex collision pieces; the hook tells the roll about the axis
  revolve          a solid of revolution about the object z axis, given as (z, r) corners of its outer profile (the 50 mL tube: origin
                   at the tip, +z toward the cap): samples on that surface, labelled 0 body / 1 the coloured part (the blue cap); signed
                   distance analytic; SYM = True: the shape says nothing about the roll, the tracker keeps the roll-free pose (pose_noroll)
NOZ_LEN (m): the pipette's nozzle is remapped to this length (the video pipette has a shorter nozzle than the caliper one)."""
import json, os
import numpy as np, mujoco
from pathlib import Path
from scipy.spatial import ConvexHull
ROOT = Path(__file__).resolve().parents[2]


def _take():
    for d in (os.environ.get('DUAL_WORK'), '.'):
        if d and (Path(d)/'take.json').exists(): return json.loads((Path(d)/'take.json').read_text())
    return {}


TAKE = _take()
TASK = ROOT/(os.environ.get('DUAL_TASK') or TAKE.get('task') or 'tasks/task_p01L4vtecG_left_take4_onilab')   # the scene whose object model is fitted ((12-14) default = the ONiLAB model; the 12-11 takes name _rp in their take.json)
OBJ = json.loads((TASK/'object.json').read_text()) if (TASK/'object.json').exists() else dict(name='pipette', kind='mesh', symmetric=False)
ANY_TILT = str(os.environ.get('DUAL_ANY_TILT', TAKE.get('any_tilt', 0))) == '1'   # (12-17) the object turns over in the take (pipette tip up): no upright prior in the tracker
NAME = OBJ['name']; SYM = bool(OBJ.get('symmetric', False)); HAS_NOZZLE = OBJ['kind'] == 'mesh'
if OBJ['kind'] == 'mesh':     # the pipette: nozzle base, body top, button bottom, nozzle end (z, m); the barrel axis is at x = C_X
    Z_NB, Z_BT, Z_BB, Z_END = -.0137, .1065, .1178, -.127; C_X = -.00775
    if 'z_nb' in OBJ: Z_NB, Z_BT, Z_BB, Z_END, C_X = (float(OBJ[k]) for k in ('z_nb', 'z_bt', 'z_bb', 'z_end', 'c_x'))   # (12-14) the ONiLAB model's own marks (skills/make_onilab_task.py)
    CTR = np.array([C_X, 0, .05]); TOP = np.array([C_X, 0, .1215]); BOT = np.array([C_X, 0, Z_NB])   # body centre, body top and bottom on the axis
    PRI = dict(z_ctr_min=.08, up_min=.5, blue_zmin=.1, blue_rad=.15)   # tracker hinges: body centre above the table (m), axis z component (cos of the tilt), blue pixels above the table and within this of the palm
else:                         # solid of revolution: the names keep their meaning where one exists (Z_BT = where the coloured top part starts, Z_BB = the top)
    PROF = np.array(OBJ['profile'], float); C_X = 0.; Z_END = float(PROF[0, 0]); Z_BB = float(PROF[-1, 0]); Z_BT = float(OBJ['colour']['z'][0]); Z_NB = Z_END-1.
    CTR = np.array(OBJ.get('centre', [0, 0, .5*(Z_END+Z_BB)]), float); TOP = np.array([0, 0, Z_BB]); BOT = np.array([0, 0, Z_END])
    PRI = dict(z_ctr_min=float(OBJ.get('z_ctr_min', .025)), up_min=float(OBJ.get('up_min', 0.)), blue_zmin=float(OBJ.get('blue_zmin', .03)), blue_rad=float(OBJ.get('blue_rad', .15)))


if ANY_TILT: PRI.update(up_min=-2., z_ctr_min=.03, blue_zmin=.03)


def _sample_mesh(n, seed):
    m = mujoco.MjModel.from_xml_path(str(TASK/'scene.xml')); d = mujoco.MjData(m); mujoco.mj_kinematics(m, d)
    ob, pl = m.body('right_object').id, mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'pipette_plunger'); rng = np.random.default_rng(seed); T, A, G = [], [], []   # (12-14) pl = -1: a one-body pipette (ONiLAB)
    for g in range(m.ngeom):
        b = m.geom_bodyid[g]
        if b not in (ob, pl) or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or m.geom_group[g] != 1: continue
        mi = m.geom_dataid[g]; v = m.mesh_vert[m.mesh_vertadr[mi]:m.mesh_vertadr[mi]+m.mesh_vertnum[mi]]; f = m.mesh_face[m.mesh_faceadr[mi]:m.mesh_faceadr[mi]+m.mesh_facenum[mi]]
        R = np.zeros(9); mujoco.mju_quat2Mat(R, m.geom_quat[g]); v = v@R.reshape(3, 3).T+m.geom_pos[g]+(d.xpos[pl] if b == pl else 0.)
        Tr = v[f]; T.append(Tr); A.append(.5*np.linalg.norm(np.cross(Tr[:, 1]-Tr[:, 0], Tr[:, 2]-Tr[:, 0]), axis=1)); G.append(np.full(len(f), g))
    T = np.concatenate(T); A = np.concatenate(A); G = np.concatenate(G); k = rng.choice(len(T), n, p=A/A.sum()); u = rng.random((n, 2)); fl = u.sum(1) > 1; u[fl] = 1-u[fl]
    P = T[k, 0]+u[:, :1]*(T[k, 1]-T[k, 0])+u[:, 1:]*(T[k, 2]-T[k, 0]); x, z = P[:, 0], P[:, 2]
    lab = np.zeros(n, int); lab[((x > .0090) & (z > .0935)) | ((x < -.0245) & (z > .083)) | (z > Z_BB)] = 1; lab[z < Z_NB] = 2
    if 'blue_parts' in OBJ:   # (12-14) labels from the model's named display parts
        nm = np.array([m.geom(int(g)).name for g in G[k]]); lab[:] = 0; lab[np.isin(nm, OBJ['blue_parts'])] = 1; lab[np.isin(nm, OBJ['nozzle_parts'])] = 2
    return P, lab


def _segments():   # the closed outline in the (r, z) half plane: bottom disc, the profile, top disc
    return np.r_[[[PROF[0, 0], 0.]], PROF, [[PROF[-1, 0], 0.]]]


def _sample_revolve(n, seed):
    rng = np.random.default_rng(seed); S = _segments(); z0, r0, z1, r1 = S[:-1, 0], S[:-1, 1], S[1:, 0], S[1:, 1]
    area = np.pi*(r0+r1)*np.hypot(z1-z0, r1-r0); k = rng.choice(len(area), n, p=area/area.sum())   # area of each cone frustum / disc ring
    u = rng.random(n); a_, b_ = r0[k], r1[k]; t = np.where(np.abs(b_-a_) < 1e-12, u, (np.sqrt(a_**2+u*(b_**2-a_**2))-a_)/np.where(np.abs(b_-a_) < 1e-12, 1., b_-a_))   # uniform in area along the generator
    r = a_+t*(b_-a_); z = z0[k]+t*(z1[k]-z0[k]); th = rng.random(n)*2*np.pi; P = np.c_[r*np.cos(th), r*np.sin(th), z]
    lab = np.zeros(n, int); cz = OBJ['colour']['z']; lab[(z >= cz[0]-1e-9) & (z <= cz[1]+1e-9)] = 1
    return P, lab


def sample(n=14000, seed=0):
    """n surface points (object frame, m) and their labels: 0 body, 1 coloured part, 2 nozzle (pipette only)."""
    return _sample_mesh(n, seed) if OBJ['kind'] == 'mesh' else _sample_revolve(n, seed)


def _sdf_revolve(X):
    """signed distance (m, - inside) to the solid of revolution: distance to the outline in the (r, z) half plane, sign from the profile radius."""
    X = np.atleast_2d(X); q = np.c_[np.hypot(X[:, 0], X[:, 1]), X[:, 2]]; S = _segments()[:, ::-1]; a_, b_ = S[:-1], S[1:]; ab = b_-a_   # (r, z) corners
    t = np.clip(((q[:, None]-a_[None])*ab[None]).sum(2)/np.maximum((ab*ab).sum(1), 1e-18)[None], 0., 1.)
    d = np.linalg.norm(q[:, None]-(a_[None]+t[..., None]*ab[None]), axis=2).min(1)
    inside = (q[:, 1] > PROF[0, 0]) & (q[:, 1] < PROF[-1, 0]) & (q[:, 0] < np.interp(q[:, 1], PROF[:, 0]+np.arange(len(PROF))*1e-9, PROF[:, 1]))
    return np.where(inside, -d, d)


def make_sdf(skip_nozzle=False):
    """-> sdf(X (n, 3) object frame, no_hook=False) in m, capped at +0.05 away from the object. Pipette: the convex collision pieces of
    right_object + the plunger (skip_nozzle: without the nozzle pieces; no_hook: without the hook). Revolve: analytic."""
    if OBJ['kind'] != 'mesh':
        return lambda X, no_hook=False: np.minimum(_sdf_revolve(X), .05)
    m = mujoco.MjModel.from_xml_path(str(TASK/'scene.xml')); d = mujoco.MjData(m); mujoco.mj_kinematics(m, d)
    ob, pl = m.body('right_object').id, mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'pipette_plunger'); PL = []
    for g in range(m.ngeom):
        b = m.geom_bodyid[g]
        if b not in (ob, pl) or m.geom_contype[g] == 0 or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH: continue
        mi = m.geom_dataid[g]; v = m.mesh_vert[m.mesh_vertadr[mi]:m.mesh_vertadr[mi]+m.mesh_vertnum[mi]]; R = np.zeros(9); mujoco.mju_quat2Mat(R, m.geom_quat[g])
        v = v@R.reshape(3, 3).T+m.geom_pos[g]+(d.xpos[pl] if b == pl else 0.)
        if skip_nozzle and v[:, 2].max() < Z_NB+.002: continue
        try: E = ConvexHull(v).equations
        except Exception: continue
        PL.append((m.geom(g).name, E, v.min(0)-.03, v.max(0)+.03, v))
    if os.environ.get('DUAL_SDF_EXTERIOR', str(int(bool(TAKE.get('sdf_exterior', 0))))) == '1':
        # (12-15, user: "only use the component at the exterior, no need to consider ... the component inside or too small") biggest piece first,
        # a piece is kept only if it sticks out of the pieces kept so far by > 0.3 mm somewhere (points spread over its hull faces + its vertices)
        # and is not tiny (< 3 mm across). Dropped pieces lie inside the kept ones, so the distance changes by at most that sliver.
        rng = np.random.default_rng(0); keep = []
        for k in sorted(range(len(PL)), key=lambda k: -ConvexHull(PL[k][4]).volume):
            v = PL[k][4]; H = ConvexHull(v); T = v[H.simplices]; w = rng.dirichlet(np.ones(3), (len(T), 8)); P = np.r_[np.einsum('fsk,fkd->fsd', w, T).reshape(-1, 3), v[H.vertices]]
            o = np.full(len(P), 1.)
            for j in keep: o = np.minimum(o, (P@PL[j][1][:, :3].T+PL[j][1][:, 3]).max(1))
            if o.max() > float(os.environ.get('DUAL_SDF_EXT_MM', TAKE.get('sdf_exterior_mm', .3)))*1e-3 and (v.max(0)-v.min(0)).max() >= .003: keep.append(k)
        PL = [PL[k] for k in sorted(keep)]
    PL = [q[:4] for q in PL]
    hook = {f'right_object_{i}' for i in range(26, 36)} | {f'right_object_furn_{i}' for i in range(1, 9)} | {nm for nm, *_ in PL if 'hook' in nm}   # (12-14) ONiLAB: right_object_onilab_real2_hook_*

    def sdf(X, no_hook=False):
        out = np.full(len(X), .05)
        for nm, E, lo, hi in PL:
            if no_hook and nm in hook: continue
            sel = np.all((X > lo) & (X < hi), 1)
            if sel.any(): out[sel] = np.minimum(out[sel], (X[sel]@E[:, :3].T+E[:, 3]).max(1))
        return out
    sdf.pieces = len(PL); return sdf


def normals(P):
    """outward surface normal at surface sample points (n, 3); NaN for a point that is not on the outside (a face buried where two pieces meet).
    For "does this point face the camera": the z-buffer over a few thousand samples lets points of the far side through its gaps, and on a body
    with colour bands those carry the wrong stripe (12-17)."""
    f = make_sdf_grid(); e = 8e-4; G = np.stack([f(P+e*np.eye(3)[k])-f(P-e*np.eye(3)[k]) for k in range(3)], 1); n = G/np.maximum(np.linalg.norm(G, axis=1, keepdims=True), 1e-12)
    n[(np.abs(f(P)) > 1.2e-3) | (np.linalg.norm(G, axis=1) < e)] = np.nan; return n


def facing(N, T, Xw, cam, c_min=.25):
    """points Xw (world) with object-frame normals N at object pose T that face the camera position cam (cosine > c_min)."""
    v = cam-Xw; v /= np.linalg.norm(v, axis=1, keepdims=True)
    with np.errstate(invalid='ignore'): return np.einsum('ij,ij->i', N@T[:3, :3].T, v) > c_min


def make_sdf_grid(h=.0005, margin=.02, skip_nozzle=False):
    """(12-15) The object's signed distance as ONE solid, on a voxel grid: sdf(X (n, 3) object frame, no_hook=False, grad=False) in m, capped
    at +0.05; grad=True also returns the gradient (n, 3). Why: make_sdf() takes the minimum over the convex collision pieces, which is right
    outside the object but not inside it - at the face where two pieces meet the value comes back to 0, a false surface inside the body
    (ONiLAB: ~8 mm under the -x face). A hand pushed that deep (the palm contact term does it) was held there: "touching", no penetration cost.
    Here: outside = that same piece distance; inside (any of ALL pieces, holes filled) = minus the distance to the nearest outside grid node,
    corrected by that node's own distance (sub-voxel). Trilinear interpolation; ~20x faster than the pieces. Built once per model and cached
    in runs/dual_rgbd/_cache (memory-mapped, shared between the processes of a pass). Revolve objects keep their analytic distance.
    skip_nozzle: without the nozzle pieces, as make_sdf(skip_nozzle=True) (the tracker has its own nozzle term); its own cache files."""
    if OBJ['kind'] != 'mesh':
        f0 = make_sdf(skip_nozzle)

        def sdf_r(X, no_hook=False, grad=False):
            v = f0(X)
            if not grad: return v
            e = 1e-4; return v, np.stack([(f0(X+e*np.eye(3)[k])-f0(X-e*np.eye(3)[k]))/(2*e) for k in range(3)], 1)
        return sdf_r
    import hashlib
    from scipy.ndimage import binary_fill_holes, distance_transform_edt
    m = mujoco.MjModel.from_xml_path(str(TASK/'scene.xml')); d = mujoco.MjData(m); mujoco.mj_kinematics(m, d)
    ob, pl = m.body('right_object').id, mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'pipette_plunger'); PL = []
    for g in range(m.ngeom):
        b = m.geom_bodyid[g]
        if b not in (ob, pl) or m.geom_contype[g] == 0 or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH: continue
        mi = m.geom_dataid[g]; v = m.mesh_vert[m.mesh_vertadr[mi]:m.mesh_vertadr[mi]+m.mesh_vertnum[mi]]; R = np.zeros(9); mujoco.mju_quat2Mat(R, m.geom_quat[g])
        v = v@R.reshape(3, 3).T+m.geom_pos[g]+(d.xpos[pl] if b == pl else 0.)
        if skip_nozzle and v[:, 2].max() < Z_NB+.002: continue
        try: E = ConvexHull(v).equations
        except Exception: continue
        PL.append((m.geom(g).name, E, v.min(0), v.max(0)))
    hook = {f'right_object_{i}' for i in range(26, 36)} | {f'right_object_furn_{i}' for i in range(1, 9)} | {nm for nm, *_ in PL if 'hook' in nm}
    key = hashlib.sha1(b''.join(np.round(E, 7).tobytes() for _, E, *_ in PL)+f'{h}{margin}v2'.encode()).hexdigest()[:12]
    cdir = ROOT/'runs/dual_rgbd/_cache'; base = cdir/f'sdfgrid_{TASK.name}_{key}'
    if not Path(str(base)+'.json').exists():
        cdir.mkdir(parents=True, exist_ok=True); lo = np.min([q[2] for q in PL], 0)-margin; hi = np.max([q[3] for q in PL], 0)+margin; shp = np.ceil((hi-lo)/h).astype(int)+1
        ax = [lo[k]+h*np.arange(shp[k]) for k in range(3)]; out = []
        for nh in (False, True):
            G = np.full(shp, .05, np.float32)
            for nm, E, vlo, vhi in PL:
                if nh and nm in hook: continue
                i0 = np.maximum(np.floor((vlo-.03-lo)/h).astype(int), 0); i1 = np.minimum(np.ceil((vhi+.03-lo)/h).astype(int)+1, shp)   # the piece's box + 30 mm, as make_sdf
                for z0 in range(i0[2], i1[2], 40):
                    z1 = min(z0+40, i1[2]); X = np.stack(np.meshgrid(ax[0][i0[0]:i1[0]], ax[1][i0[1]:i1[1]], ax[2][z0:z1], indexing='ij'), -1).reshape(-1, 3)
                    v = (X@E[:, :3].T+E[:, 3]).max(1).astype(np.float32).reshape(i1[0]-i0[0], i1[1]-i0[1], z1-z0); S = G[i0[0]:i1[0], i0[1]:i1[1], z0:z1]; np.minimum(S, v, out=S)
            ins = binary_fill_holes(G <= 0); dist, idx = distance_transform_edt(ins, sampling=h, return_indices=True); I = np.argwhere(ins); J = idx[:, ins].T; best = np.full(len(I), np.inf)
            for o in np.stack(np.meshgrid(*[[-1, 0, 1]]*3, indexing='ij'), -1).reshape(-1, 3):   # the nearest outside node and its 26 neighbours: |p - p_k| - (the outside distance at k)
                K = np.clip(J+o, 0, shp-1); ok = ~ins[K[:, 0], K[:, 1], K[:, 2]]; dd = np.linalg.norm((I-K)*h, axis=1)-np.maximum(G[K[:, 0], K[:, 1], K[:, 2]], 0.); best = np.where(ok, np.minimum(best, dd), best)
            G[ins] = -np.maximum(best, 0.).astype(np.float32); out.append(G)
        np.save(str(base)+'_f.npy', out[0]); np.save(str(base)+'_n.npy', out[1]); Path(str(base)+'.json').write_text(json.dumps(dict(lo=lo.tolist(), h=h, shape=shp.tolist(), pieces=len(PL))))
    meta = json.loads(Path(str(base)+'.json').read_text()); lo = np.array(meta['lo']); h = meta['h']; shp = np.array(meta['shape'])
    GR = [np.asarray(np.load(str(base)+f'_{c}.npy', mmap_mode='r')).reshape(-1) for c in 'fn']; sx, sy = int(shp[1]*shp[2]), int(shp[2]); top = shp-1.001

    def sdf(X, no_hook=False, grad=False):
        G = GR[1 if no_hook else 0]; u = (np.asarray(X, float)-lo)/h; uc = np.clip(u, 0., top); i = uc.astype(np.int64); w = uc-i; b = i[:, 0]*sx+i[:, 1]*sy+i[:, 2]
        c = [G[b+dx*sx+dy*sy+dz].astype(float) for dx in (0, 1) for dy in (0, 1) for dz in (0, 1)]   # c[4 dx + 2 dy + dz]
        wx, wy, wz = w[:, 0], w[:, 1], w[:, 2]; c00 = c[0]+(c[4]-c[0])*wx; c01 = c[1]+(c[5]-c[1])*wx; c10 = c[2]+(c[6]-c[2])*wx; c11 = c[3]+(c[7]-c[3])*wx
        c0 = c00+(c10-c00)*wy; c1 = c01+(c11-c01)*wy; v = c0+(c1-c0)*wz; ex = (u-uc)*h; far = (ex != 0).any(1)
        if far.any(): v = np.where(far, v+np.linalg.norm(ex, axis=1), v)
        cap = v > .05; v = np.minimum(v, .05)
        if not grad: return v
        gx = ((c[4]-c[0])*(1-wy)+(c[6]-c[2])*wy)*(1-wz)+((c[5]-c[1])*(1-wy)+(c[7]-c[3])*wy)*wz; gy = (c10-c00)*(1-wz)+(c11-c01)*wz; gz = c1-c0; g = np.stack([gx, gy, gz], 1)/h
        if far.any(): g[far] = g[far]*(ex[far] == 0)+ex[far]/np.maximum(np.linalg.norm(ex[far], axis=1, keepdims=True), 1e-12)   # outside the grid box: the clamped value + the distance to the box
        g[cap] = 0.; return v, g
    sdf.pieces = meta['pieces']; sdf.h = h; return sdf


def pose_noroll(x):
    """x = rotvec + t with the roll about the object's z axis removed: the rotation becomes the shortest turn that takes world z to the
    object axis (a function of the axis alone), the point CTR on the axis stays where it is. Singular only for an axis pointing straight down."""
    from scipy.spatial.transform import Rotation as Rot
    R = Rot.from_rotvec(x[:3]); ax = R.apply([0, 0, 1.]); c = R.apply(CTR)+x[3:6]; v = np.cross([0, 0, 1.], ax); s = np.linalg.norm(v)
    Rn = Rot.from_rotvec(v/s*np.arctan2(s, ax[2])) if s > 1e-9 else (Rot.identity() if ax[2] > 0 else Rot.from_rotvec([np.pi, 0, 0]))
    return np.r_[Rn.as_rotvec(), c-Rn.apply(CTR)]


def renozzle(P, noz_len):
    Q = P.copy(); s = Q[:, 2] < Z_NB; Q[s, 2] = Z_NB+(Q[s, 2]-Z_NB)*noz_len/(Z_NB-Z_END); return Q
