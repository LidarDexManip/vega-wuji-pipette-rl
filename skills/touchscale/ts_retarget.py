"""(12-18) ts_retarget.py = skills/dual_rgbd/retarget2.py for a TouchScale work folder (one moving head RGB-D camera + tactile gloves):
same unknowns, terms and output, with
  - ONE view: the WiLoR 2D keypoints of the head camera; everything in the head camera frame of its own frame (hand_cam.npz, pip_cam.npz);
    the "least certain direction" of the hand-object correction is the camera ray through the palm (it was the camera-camera line);
  - --tactile tactile.npz (ts_prep.py): contact from the glove instead of from the video. Per pad on = force above --tac-on N (palm pads
    --tac-on-palm), off below --tac-off, hysteresis + 3-frame minimum. Fingertip pads decide the fingertip contact flags (the video's rule:
    the human tip within --contact-mm of the surface); the middle / proximal phalanx pads put a touch term on that Wuji link (--w-tac); the
    thenar / hypothenar pads switch the palm plate term (instead of --palm-ramp / --palm-always); a finger pad that is off keeps its Wuji link
    at least --off-mm from the surface (--w-off, one-sided). The palm has no off term (the glove has no pad in the middle of the palm).
Without --tactile the result is the video-only retarget (the A of the A/B). Pads -> Wuji links: 0 thumb distal, 1 thumb middle, 3/4/5 index
distal/middle/proximal, 7/8/9 middle, 11/12/13 ring, 15/16 pinky distal/middle, 2 thenar + 18 hypothenar -> palm plate.
--- retarget2.py's notes:
(12-15) retarget2.py = retarget.py rewritten: same unknowns, same residual terms, same files in and out, but
  1. the object distance is pip_model.make_sdf_grid(): the signed distance of the object as ONE solid. retarget.py's distance (minimum over the
     convex pieces) has false zero surfaces inside the body where two pieces meet; with the palm term pushing the hand ~10 mm in, the fingers
     went through the real surface and stayed on the false one (take 2, ONiLAB: cost > 8 on 35-53 % of the rotation frames);
  2. analytic Jacobian (MuJoCo body Jacobians, grid gradient, camera projection) instead of 26 finite-difference evaluations per iteration:
     ~50 x fewer residual evaluations per solve, and each one ~20 x cheaper;
  3. --palm-always (user 12-15: "the palm is in touch with the pipette all the time"): the palm term is on in every frame instead of where the
     human palm skin is within --palm-mm (that flag flickered: 34 switches in 26 s of rotation, the wrist jumped 7 mm at each);
  4. --w-mpen: penetration also piece against piece, as MuJoCo collides them (mj_collision with the object placed from the wrist, 0.2 ms). The
     point term cannot see a thin object part (ejector pad, hook) that cuts into a link between the sample points: take 2 had the thumb's middle
     link 4-6 mm through the ejector pad at a segment start, and the start settle of the reference build threw the pipette 11 mm off.
x per frame = [wrist rotvec, wrist position] in the object frame + 20 finger joints. See retarget.py for the terms.
   .venv-rl-head/bin/python retarget2.py HAND.npz PIP.npz OUT.npz [--frames a:b] [--warm N] [--wrist-prior W.npz] [--finger-prior F.npz] [--w-ptouch 600 --palm-part plate --palm-always]"""
import argparse, sys, json, time
from pathlib import Path
import numpy as np, mujoco
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation as Rot
from scipy.ndimage import gaussian_filter1d, median_filter
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'dual_rgbd')); import pip_model as pm, ts as D; S = D.S   # S = the work folder

p = argparse.ArgumentParser(); p.add_argument('hand'); p.add_argument('pip'); p.add_argument('out'); p.add_argument('--frames', default=''); p.add_argument('--stride', type=int, default=1); p.add_argument('--warm', type=int, default=0, help='solve this many frames before the window (warm start), not saved'); p.add_argument('--touch-only', action='store_true')
p.add_argument('--contact-mm', type=float, default=10.); p.add_argument('--att-mm', type=float, default=20.); p.add_argument('--w-hpen', type=float, default=30.); p.add_argument('--press-mm', type=float, default=2.5); p.add_argument('--smooth', type=float, default=2.)
p.add_argument('--w-dir', type=float, default=1.); p.add_argument('--w-free', type=float, default=8.); p.add_argument('--w-touch', type=float, default=300.)
p.add_argument('--w-pen', type=float, default=400.); p.add_argument('--w-palm', type=float, default=3.); p.add_argument('--w-kp', type=float, default=5.); p.add_argument('--w-2d', type=float, default=3.); p.add_argument('--w-cpt', type=float, default=12.); p.add_argument('--w-t', type=float, default=.3)
p.add_argument('--wrist-prior', default='', help='make_wrist_prior.py output: target wrist pose per frame (x) + fingers (q)'); p.add_argument('--w-wr', type=float, default=1., help='wrist prior weight (residual 1 at 5 mm / 5 deg)')
p.add_argument('--finger-prior', default='', help='npz with q (n, 20): temporally smoothed finger joints of the previous pass'); p.add_argument('--w-q', type=float, default=5., help='finger prior weight per rad')
p.add_argument('--w-ptouch', type=float, default=0., help='palm contact weight per m; 0 = off'); p.add_argument('--palm-mm', type=float, default=3.); p.add_argument('--palm-n', type=int, default=0); p.add_argument('--palm-part', default='side', choices=['side', 'plate', 'both'])
p.add_argument('--palm-always', action='store_true', help='the palm term is on in every frame (not only where the human palm skin is within --palm-mm)')
p.add_argument('--palm-ramp', default='', help='"7,11" (mm): the palm plate follows the human palm - on the surface while the human palm is within the first gap, free from the second on; between them the gap the plate may keep grows to --palm-free, smoothed over ~0.5 s, so the release is gradual. For takes with pinch grips, where the palm is clearly off the object (12-17: human gap 11-17 mm in the pinch, < 6 mm in the fist). Overrides --palm-always'); p.add_argument('--palm-free', type=float, default=50., help='mm')
p.add_argument('--pt-mm', type=float, default=3., help='spacing (mm) of the sample points on the hand collision pieces (their convex hulls, as MuJoCo collides them): faces included, so an object edge cannot sink into a flat hand face between two points; 0 = 40 random mesh vertices per piece as retarget.py (there the palm plate sat 2.3 mm inside the object at the median)')
p.add_argument('--cull-mm', type=float, default=15., help='per solve only the hand points within this of the object at the start take part (+ all fingertip-link points); the solve is repeated with a new set if another point ends inside')
p.add_argument('--w-mpen', type=float, default=400., help='penetration as MuJoCo collides the pieces (hand piece vs object piece, per m beyond the same 0.5 mm): catches a thin object part (hook, ejector pad) that cuts into a link between the sample points, which the point term cannot see; 0 = off')
p.add_argument('--tactile', default='', help='tactile.npz of ts_prep.py: contact from the glove (see the header)'); p.add_argument('--tac-on', type=float, default=.3); p.add_argument('--tac-on-palm', type=float, default=.15)
p.add_argument('--tac-off', type=float, default=.1); p.add_argument('--w-tac', type=float, default=300., help='touch weight per m for a middle / proximal link whose pad is on (the fingertip one is --w-touch)')
p.add_argument('--w-off', type=float, default=300., help='per m: a finger link whose pad is off stays --off-mm from the surface'); p.add_argument('--off-mm', type=float, default=1.5)
p.add_argument('--tol', type=float, default=1e-6, help='ftol = xtol of the per-frame solve'); p.add_argument('--max-nfev', type=int, default=80); p.add_argument('--check-jac', action='store_true', help='compare the analytic Jacobian with finite differences on the first frames and stop'); a = p.parse_args()
FPR = np.load(a.finger_prior)['q'] if a.finger_prior else None
WPR = np.load(a.wrist_prior) if a.wrist_prior else None
TASK = pm.TASK
m = mujoco.MjModel.from_xml_path(str(TASK/'scene.xml')); d = mujoco.MjData(m); mujoco.mj_kinematics(m, d)
sdf = pm.make_sdf_grid()   # sdf(X, no_hook=False, grad=False)

# ---------------- Wuji hand: sample points in their body frames, FK + Jacobians in the wrist frame
wb = m.body('right_wrist').id; FING = ['thumb', 'index_finger', 'middle_finger', 'ring_finger', 'pinky']
fj = [int(m.actuator(i).trnid[0]) for i in range(7, 27)]; fadr = np.array([m.jnt_qposadr[j] for j in fj]); dofs = np.array([m.jnt_dofadr[j] for j in fj]); lo_q, hi_q = m.jnt_range[fj, 0], m.jnt_range[fj, 1]
KB = [wb]+[m.body(f'right_{f}_{s}').id for f in FING for s in ('proximal', 'middle', 'distal', 'tip')]   # 21 keypoints in MANO order
CG, CP, CB = [], [], []; rng = np.random.default_rng(0)


def surf_pts(v, sp):   # ~one point per sp x sp of the convex hull's surface: hull vertices first, then points on its faces, one kept per cell of size sp
    H = ConvexHull(v); T = v[H.simplices]; A = .5*np.linalg.norm(np.cross(T[:, 1]-T[:, 0], T[:, 2]-T[:, 0]), axis=1); nS = int(6*A.sum()/sp**2)+1
    k = rng.choice(len(T), nS, p=A/A.sum()); u = rng.random((nS, 2)); fl = u.sum(1) > 1; u[fl] = 1-u[fl]; Pn = T[k, 0]+u[:, :1]*(T[k, 1]-T[k, 0])+u[:, 1:]*(T[k, 2]-T[k, 0])
    C_ = np.r_[v[H.vertices], Pn]; _, first = np.unique(np.floor(C_/sp).astype(np.int64), axis=0, return_index=True); return C_[np.sort(first)]


for g in range(m.ngeom):
    if not m.geom(g).name.startswith('collision_hand_right') or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH: continue
    mi = m.geom_dataid[g]; v = m.mesh_vert[m.mesh_vertadr[mi]:m.mesh_vertadr[mi]+m.mesh_vertnum[mi]]
    CG.append(g); CP.append(surf_pts(v, a.pt_mm*1e-3) if a.pt_mm > 0 else v[rng.choice(len(v), min(40, len(v)), replace=False)]); CB.append(m.body(m.geom_bodyid[g]).name)
if a.palm_n > 0:   # denser points on the palm plate (own random stream: the default points above stay as they were)
    rng2 = np.random.default_rng(1)
    for g in [g for g in CG if m.geom_bodyid[g] == wb]:
        mi = m.geom_dataid[g]; v = m.mesh_vert[m.mesh_vertadr[mi]:m.mesh_vertadr[mi]+m.mesh_vertnum[mi]]; CG.append(g); CP.append(v[rng2.choice(len(v), min(a.palm_n, len(v)), replace=False)]); CB.append('right_wrist')


def _gmat(g): R = np.zeros(9); mujoco.mju_quat2Mat(R, m.geom_quat[g]); return R.reshape(3, 3)


PBl = [CP[i]@_gmat(g).T+m.geom_pos[g] for i, g in enumerate(CG)]; GB = [int(m.geom_bodyid[g]) for g in CG]; UB = sorted(set(GB) | set(KB)); UBi = {b: k for k, b in enumerate(UB)}; UBa = np.array(UB); NB = len(UB)
PB = np.concatenate(PBl); PBI = np.concatenate([np.full(len(v), UBi[b]) for v, b in zip(PBl, GB)]); off = np.r_[0, np.cumsum([len(v) for v in PBl])]; KBI = np.array([UBi[b] for b in KB])


def gidx(L): return np.concatenate([np.arange(off[j], off[j+1]) for j in L]) if len(L) else np.zeros(0, int)


DISTI = {f: gidx([i for i, b in enumerate(CB) if b == f'right_{f}_distal']) for f in FING}
_side = ['right_wrist']+([f'right_{f}_{s_}' for f in FING[1:] for s_ in ('proximal', 'proximal_abd')] if a.palm_part != 'plate' else [])
PALMI = gidx([i for i, b in enumerate(CB) if b in _side]); PALMPI = gidx([i for i, b in enumerate(CB) if b == 'right_wrist']); PALMBI = gidx([i for i, b in enumerate(CB) if b in _side and b != 'right_wrist'])
PGS = (PALMPI, PALMBI) if a.palm_part == 'both' else (PALMI,); DISTALL = np.concatenate([DISTI[f] for f in FING]); NPT = len(PB)
q_home = d.qpos.copy(); _jp = np.zeros((3, m.nv)); _jr = np.zeros((3, m.nv))
# the object in the same MuJoCo scene (placed from the wrist per evaluation) for the collision term
ob = m.body('right_object').id; _oj = int(m.body(ob).jntadr[0]); OQ = int(m.jnt_qposadr[_oj]); RW0 = d.xmat[wb].reshape(3, 3).copy(); PW0 = d.xpos[wb].copy(); _qu = np.zeros(4)
HGB = np.full(m.ngeom, -1); ISP = np.zeros(m.ngeom, bool)
for g in range(m.ngeom):
    if (m.geom(g).name or '').startswith('collision_hand_right') and int(m.geom_bodyid[g]) in UBi: HGB[g] = UBi[int(m.geom_bodyid[g])]
    b = int(m.geom_bodyid[g])
    while b > 0 and b != ob: b = int(m.body_parentid[b])
    ISP[g] = b == ob
MJS = m.jnt_type[_oj] == mujoco.mjtJoint.mjJNT_FREE and mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, 'pc_x') < 0; MJP = MJS and a.w_mpen > 0   # a scene whose plunger rides on its own carrier joints is not placed here: term off


def mjcon(Rm, tw):   # after fkj (d holds the fingers): the object placed from the wrist pose, collision as the physics does it -> the hand-object contacts (indices into d.contact)
    RO = RW0@Rm.T; d.qpos[OQ:OQ+3] = PW0-RO@tw; mujoco.mju_mat2Quat(_qu, np.ascontiguousarray(RO).ravel()); d.qpos[OQ+3:OQ+7] = _qu; mujoco.mj_kinematics(m, d); mujoco.mj_collision(m, d)
    if not d.ncon: return np.zeros(0, int)
    c = d.contact; g1, g2 = c.geom1, c.geom2; return np.flatnonzero(((HGB[g1] >= 0) & ISP[g2]) | ((HGB[g2] >= 0) & ISP[g1]))


def fkj(q, jac=True, sel=None):
    """-> keypoints (21, 3) and sample points (N, 3) in the wrist frame; with jac: per body the translational / rotational Jacobian w.r.t. the 20
    finger joints (wrist frame) and the body origins, so that d(point)/dq = JP[b] + JR[b] x (point - origin[b])"""
    d.qpos[:] = q_home; d.qpos[fadr] = q; mujoco.mj_kinematics(m, d); Rw = d.xmat[wb].reshape(3, 3).copy(); pw = d.xpos[wb].copy(); XB = d.xpos[UBa]; XM = d.xmat[UBa].reshape(-1, 3, 3)
    bi, pb = (PBI, PB) if sel is None else (PBI[sel], PB[sel]); pts = (XB[bi]+np.einsum('nij,nj->ni', XM[bi], pb)-pw)@Rw; kp = (d.xpos[KB]-pw)@Rw   # sel: only these sample points
    if not jac: return kp, pts
    mujoco.mj_comPos(m, d); JP = np.empty((NB, 3, 20)); JR = np.empty((NB, 3, 20))
    for k, b in enumerate(UB): mujoco.mj_jacBody(m, d, _jp, _jr, b); JP[k] = _jp[:, dofs]; JR[k] = _jr[:, dofs]
    return kp, pts, np.einsum('ji,bjk->bik', Rw, JP), np.einsum('ji,bjk->bik', Rw, JR), (XB-pw)@Rw


def fk(q):   # retarget.py's interface (diagnostics): keypoints + the points per geom
    kp, pts = fkj(q, False); return kp, [pts[off[j]:off[j+1]] for j in range(len(CG))]


def skew1(r): return np.array([[0., -r[2], r[1]], [r[2], 0., -r[0]], [-r[1], r[0], 0.]])


def rotm(r):
    th = np.linalg.norm(r)
    if th < 1e-9: return np.eye(3)+skew1(r)
    K_ = skew1(r/th); return np.eye(3)+np.sin(th)*K_+(1-np.cos(th))*K_@K_


def rjac(r):   # right Jacobian of SO(3): R(r + dr) = R(r) Exp(rjac(r) dr)
    th = np.linalg.norm(r); K_ = skew1(r)
    if th < 1e-6: return np.eye(3)-.5*K_
    return np.eye(3)-(1-np.cos(th))/th**2*K_+(th-np.sin(th))/th**3*K_@K_


def jpts(Rm, Jr, pl, dp):   # points pl (S, 3) in the wrist frame with d/dq dp (S, 3, 20) -> d(Rm pl + t)/dx (S, 3, 26)
    n_ = len(pl); J = np.zeros((n_, 3, 26)); sk = np.zeros((n_, 3, 3)); sk[:, 0, 1] = -pl[:, 2]; sk[:, 0, 2] = pl[:, 1]; sk[:, 1, 0] = pl[:, 2]; sk[:, 1, 2] = -pl[:, 0]; sk[:, 2, 0] = -pl[:, 1]; sk[:, 2, 1] = pl[:, 0]
    J[:, :, :3] = -(Rm@sk)@Jr; J[:, :, 3:6] = np.eye(3); J[:, :, 6:] = Rm@dp; return J


# ---------------- human data in the object frame (mirrored to the left hand)
HW = dict(np.load(a.hand)); PW = dict(np.load(a.pip)); VF = PW['frames'].astype(int); _hr = [list(HW['frames']).index(f) for f in VF]   # rows = the pipette track's frames
for _k in ('joints', 'verts', 'solved'): HW[_k] = HW[_k][_hr]
HW['frames'] = VF; n = len(VF)
_wz = np.load(S/'wilor_head.npz'); _wf = [int(Path(str(f)).stem) for f in _wz['frames']]; KPOK = np.array([bool(HW['solved'][i]) for i in range(n)])   # frames the fuse left out (no / wrong detection): no 2D term
WIL = {'head': np.stack([_wz['kp2d'][_wf.index(f)] for f in VF])}
f0, f1 = (0, n) if not a.frames else [int(q) for q in a.frames.split(':')]; fs = max(0, f0-a.warm)
fr = np.arange(fs, f1, a.stride)   # solved; saved: fr >= f0
M = D.M3; noz = .0717 if pm.NAME == 'pipette' else 0.
RP = np.stack([Rot.from_rotvec(x[:3]).as_matrix() for x in PW['x']]); TP = PW['x'][:, 3:6]
KP2 = {'head': {i: np.nan_to_num(WIL['head'][i]) for i in fr}}
W2D = np.r_[0., .2, .4, .7, 1., np.tile([.4, .7, .7, 1.], 4)]   # per MANO joint: wrist off, thumb CMC .. tip, finger MCP / PIP / DIP / tip
HJ = np.einsum('nkj,nji->nki', HW['joints']-TP[:, None], RP)@M; HV = np.einsum('nkj,nji->nki', HW['verts']-TP[:, None], RP)@M
TIPS = [4, 8, 12, 16, 20]; FR_MM = 7.   # finger pad radius: the MANO tip keypoint sits ~7 mm inside the pad
# hand-object correction: per frame a hand translation (|d| regularised) removing the MANO mesh penetration and pulling the fingertips within
# --att-mm of the surface onto it; Gaussian-smoothed over time
DEL = np.zeros((n, 3)); VS = np.arange(0, 778, 2)
for i in fr:
    g0 = sdf(HJ[i, TIPS])-FR_MM*1e-3; near = np.abs(g0) < a.att_mm*1e-3
    vray = M@RP[i].T@(HW['joints'][i][[0, 5, 9, 13, 17]].mean(0)/np.linalg.norm(HW['joints'][i][[0, 5, 9, 13, 17]].mean(0)))   # the camera ray through the palm in the (mirrored) object frame: the least certain direction of the single-view hand

    def rd(dl):   # along the camera ray cheap; across it (pinned by the 2D keypoints) 10x dearer
        al = dl@vray; lat = dl-al*vray
        return np.r_[a.w_hpen*np.minimum(sdf(HV[i, VS]+dl)+.001, 0.), 3.*(sdf(HJ[i, TIPS][near]+dl)-FR_MM*1e-3), .2*al/.01, 2.*lat/.01]
    DEL[i] = least_squares(rd, np.zeros(3), diff_step=1e-3, max_nfev=50).x
DEL[fr] = gaussian_filter1d(DEL[fr], 3., axis=0, mode='nearest'); HJ = HJ+DEL[:, None]; HV = HV+DEL[:, None]
print('hand-object correction |d| mm p50 %.1f p90 %.1f max %.1f' % tuple(np.percentile(np.linalg.norm(DEL[fr], axis=1)*1e3, [50, 90, 100])))
HJs = HJ.copy(); HVs = HV.copy(); HJs[fr] = gaussian_filter1d(HJ[fr], a.smooth, axis=0, mode='nearest'); HVs[fr] = gaussian_filter1d(HV[fr], a.smooth, axis=0, mode='nearest')
dt_ = np.zeros((n, 5)); dt_[fr] = np.stack([sdf(HJs[i, TIPS]) for i in fr])*1e3   # fingertip joint centre -> surface (mm)
raw = dt_-FR_MM < a.contact_mm
con = np.zeros_like(raw); con[fr] = raw[fr]
for k in range(5):   # min duration 5 frames (both on and off runs)
    x = con[:, k].astype(int); i0 = fr[0]
    while i0 < fr[-1]+1:
        i1 = i0
        while i1 < fr[-1]+1 and x[i1] == x[i0]: i1 += 1
        if i1-i0 < 5 and i0 > fr[0]: con[i0:i1, k] = con[i0-1, k]
        i0 = i1
PCON = np.zeros(n, bool); pd = np.zeros(n); SLK = np.zeros(n)   # palm contact: every frame (--palm-always), or where the MANO palm skin is within --palm-mm of the object
if a.w_ptouch > 0:
    pv = np.isin(np.linalg.norm(HVs[fr[0]][:, None]-HJs[fr[0]][None], axis=-1).argmin(1), [0, 5, 9, 13, 17]); pd[fr] = [sdf(HVs[i][pv]).min()*1e3 for i in fr]; PCON = pd < a.palm_mm; PCON[:fr[0]] = False; PCON[fr[-1]+1:] = False
    if a.palm_always: PCON[fr] = True
    if a.palm_ramp:
        g0, g1 = [float(v) for v in a.palm_ramp.split(',')]; SLK[fr] = a.palm_free*1e-3*gaussian_filter1d(np.clip((median_filter(pd[fr], 9, mode='nearest')-g0)/(g1-g0), 0., 1.), 5., mode='nearest'); SLK[SLK < 2e-4] = 0.; PCON[fr] = SLK[fr] < .98e-3*a.palm_free
    print('human palm gap to the surface (mm, p10/p50/p90):', np.percentile(pd[fr], [10, 50, 90]).round(1).tolist(), '| palm contact share %.2f' % PCON[fr].mean())
PADS = [0, 1, 2, 3, 4, 5, 7, 8, 9, 11, 12, 13, 15, 16, 18]; PADL = {0: 'right_thumb_distal', 1: 'right_thumb_middle', 3: 'right_index_finger_distal', 4: 'right_index_finger_middle', 5: 'right_index_finger_proximal',
    7: 'right_middle_finger_distal', 8: 'right_middle_finger_middle', 9: 'right_middle_finger_proximal', 11: 'right_ring_finger_distal', 12: 'right_ring_finger_middle', 13: 'right_ring_finger_proximal',
    15: 'right_pinky_distal', 16: 'right_pinky_middle', 2: 'right_wrist', 18: 'right_wrist'}
PADI = {k: gidx([j for j, b in enumerate(CB) if b == PADL[k]]) for k in PADS}   # sample points per pad's Wuji link (the palm pads: the palm plate)
TIPPAD = [0, 3, 7, 11, 15]; LINKPAD = [1, 4, 5, 8, 9, 12, 13, 16]
TON = np.zeros((n, len(PADS)), bool); TOFF = np.zeros((n, len(PADS)), bool); TF = np.zeros((n, len(PADS)))
if a.tactile:
    TZ = np.load(a.tactile); tfr = list(TZ['frames']); TF = np.stack([[TZ[f'force_{k}'][tfr.index(f)] for k in PADS] for f in VF])
    for c_, k in enumerate(PADS):   # hysteresis, then runs shorter than 3 frames take the previous state
        on_ = a.tac_on_palm if k in (2, 18) else a.tac_on; st = False
        for i in range(n): st = TF[i, c_] > on_ if not st else TF[i, c_] > a.tac_off; TON[i, c_] = st
        x_ = TON[:, c_].astype(int); i0 = 0
        while i0 < n:
            i1 = i0
            while i1 < n and x_[i1] == x_[i0]: i1 += 1
            if i1-i0 < 3 and i0 > 0: TON[i0:i1, c_] = TON[i0-1, c_]
            i0 = i1
    TOFF = ~TON & (TF < a.tac_off)
    con = np.zeros_like(con); con[fr] = TON[fr][:, [PADS.index(k) for k in TIPPAD]]   # fingertip contact = the fingertip pad
    if a.w_ptouch > 0: PCON[:] = False; PCON[fr] = TON[fr][:, [PADS.index(2), PADS.index(18)]].any(1); SLK[:] = 0.
    print('tactile: share of frames on per pad', {k: round(float(TON[fr, c_].mean()), 2) for c_, k in enumerate(PADS)}, '| palm term on %.2f' % PCON[fr].mean())
print('human fingertip gap to the surface (mm, p10/p50/p90 per finger):', [np.percentile(dt_[fr, k]-FR_MM, [10, 50, 90]).round(0).tolist() for k in range(5)])
print('contact share per finger (thumb..little):', con[fr].mean(0).round(2).tolist())

BONES = [(0, 5), (0, 17), (5, 17), (0, 9)]+[(1, 2), (2, 3), (3, 4)]+[(b, b+1) for f in range(1, 5) for b in (4*f+1, 4*f+2, 4*f+3)]; BA = np.array([b[0] for b in BONES]); BB = np.array([b[1] for b in BONES])
PALM = [0, 5, 9, 13, 17]; MIDJ = [2, 3, 6, 7, 10, 11, 14, 15, 18, 19]   # thumb MCP / IP, finger PIP / DIP: which side of the object each finger is on
SCT = a.w_t*np.r_[np.full(3, .3), np.full(3, 30.), np.full(20, .3)]; LB = np.r_[np.full(6, -np.inf), lo_q]; UBD = np.r_[np.full(6, np.inf), hi_q]; XS = np.r_[np.full(3, .2), np.full(3, .01), np.full(20, .2)]


def unit(v): return v/np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


NFEV = []; NCAND = []; RESOLVE = [0]   # per solve: solver iterations, points in the set; solves repeated with a bigger set


MC = 60   # rows of the penetration block: the active points' rows, or (more than MC active) their QR factor = the same cost, gradient and J^T J


def cands(x):   # the sample points that take part in a solve started at x, and every point's distance there
    sd = sdf(fkj(x[6:], False)[1]@rotm(x[:3]).T+x[3:6]); keep = sd < a.cull_mm*1e-3; keep[DISTALL] = True
    if a.tactile: keep[np.concatenate([PADI[k] for k in LINKPAD])] = True
    for PG in PGS: keep[PG[sd[PG] < sd[PG].min()+.01]] = True
    return np.flatnonzero(keep), sd


def make_rj(i, xprev, target_mm, qpri=None, wpri=None, cand=None):
    """residuals and their Jacobian for frame i -> f(x) = (r, J); cand = the sample points used (sorted indices)"""
    cand = np.arange(NPT) if cand is None else cand; PBIc = PBI[cand]; DL = {fn: np.searchsorted(cand, DISTI[fn]) for fn in FING}; PGL = [np.searchsorted(cand, PG[np.isin(PG, cand)]) for PG in PGS]
    PL_ = {k: np.searchsorted(cand, PADI[k]) for k in TIPPAD+LINKPAD} if a.tactile else {}
    H = HJs[i]; hb = unit(H[BB]-H[BA]); hpalm = H[PALM].mean(0); c = con[i]; tg = target_mm*1e-3
    v_, g_ = sdf(H[TIPS], grad=True); proj_t = H[TIPS]-unit(g_)*v_[:, None]   # the human contact point = its tip pulled onto the surface along the gradient
    CAM = [(D.K@RP[i]@M, D.K@TP[i], KP2['head'][i], float(KPOK[i]))]   # homogeneous pixel = A K + b for a keypoint K in the (mirrored) object frame (camera frame = the frame's world)
    wp, ww = (wpri, 10.) if wpri is not None else (WPR['x'][i], a.w_wr) if WPR is not None else (None, 0.)
    wRT = rotm(wp[:3]).T if wp is not None else None; last = {}

    def f(x):
        key = x.tobytes()
        if last.get('k') == key: return last['v']
        Rm = rotm(x[:3]); Jr = rjac(x[:3]); tw = x[3:6]; kp, pts, JPl, JRl, OB = fkj(x[6:], True, cand); K = kp@Rm.T+tw; P = pts@Rm.T+tw; JK = jpts(Rm, Jr, kp, JPl[KBI])

        def jp(sel): bi = PBIc[sel]; return jpts(Rm, Jr, pts[sel], JPl[bi]+np.cross(JRl[bi].transpose(0, 2, 1), (pts[sel]-OB[bi])[:, None, :]).transpose(0, 2, 1))
        v = K[BB]-K[BA]; nv = np.linalg.norm(v, axis=1, keepdims=True); u = v/nv; dv = JK[BB]-JK[BA]; du = (dv-u[:, :, None]*np.einsum('bi,bik->bk', u, dv)[:, None, :])/nv[:, :, None]
        r = [a.w_dir*(u-hb).ravel()]; J = [a.w_dir*du.reshape(-1, 26)]
        sd, g = sdf(P, grad=True); val = sd+tg+.0005; act = np.flatnonzero(val < 0); rn = np.zeros(MC); Jn = np.zeros((MC, 26)); ra = np.zeros(0); Ja = np.zeros((0, 26))
        if len(act): ra = a.w_pen*val[act]; Ja = a.w_pen*np.einsum('si,sik->sk', g[act], jp(act))
        if MJP:   # piece against piece: value = contact distance, direction = contact normal (geom1 -> geom2), acting on the hand piece's body at the contact point
            k = mjcon(Rm, tw)
            if len(k):
                c_ = d.contact; k = k[c_.dist[k]+tg+.0005 < 0]
            if len(k):
                h1 = HGB[c_.geom1[k]] >= 0; bi = np.where(h1, HGB[c_.geom1[k]], HGB[c_.geom2[k]]); pl = (c_.pos[k]-PW0)@RW0; nrm = (c_.frame[k, :3]@RW0)@Rm.T*np.where(h1, -1., 1.)[:, None]
                Jc = jpts(Rm, Jr, pl, JPl[bi]+np.cross(JRl[bi].transpose(0, 2, 1), (pl-OB[bi])[:, None, :]).transpose(0, 2, 1))
                ra = np.r_[ra, a.w_mpen*(c_.dist[k]+tg+.0005)]; Ja = np.vstack([Ja, a.w_mpen*np.einsum('si,sik->sk', nrm, Jc)])
        if len(ra):
            if len(ra) <= MC: rn[:len(ra)] = ra; Jn[:len(ra)] = Ja
            else: Q_, R_ = np.linalg.qr(Ja); c_ = Q_.T@ra; rn[:26] = c_; Jn[:26] = R_; rn[26] = np.sqrt(max(ra@ra-c_@c_, 0.))
        r.append(rn); J.append(Jn)
        for k, fn in enumerate(FING):
            if c[k]:
                idx = DL[fn]; sk_, gk = sdf(P[idx], no_hook=True, grad=True); j = int(sk_.argmin()); r.append([a.w_touch*(sk_[j]+tg)]); J.append(a.w_touch*(gk[j]@jp(idx[j:j+1])[0])[None])
                r.append(a.w_cpt*(K[TIPS[k]]-proj_t[k])); J.append(a.w_cpt*JK[TIPS[k]])
            else: r.append(a.w_free*(K[TIPS[k]]-H[TIPS[k]])); J.append(a.w_free*JK[TIPS[k]])
        if a.tactile:   # middle / proximal links whose pad is on touch; finger links whose pad is off stay --off-mm away (zero rows when satisfied: fixed length)
            for k in TIPPAD+LINKPAD:
                c_ = PADS.index(k); idx = PL_[k]
                if not ((k in LINKPAD and TON[i, c_]) or TOFF[i, c_]): continue
                sk_, gk = (sd[idx], g[idx]) if k in LINKPAD else sdf(P[idx], no_hook=True, grad=True); j = int(sk_.argmin())
                if k in LINKPAD and TON[i, c_]: r.append([a.w_tac*(sk_[j]+tg)]); J.append(a.w_tac*(gk[j]@jp(idx[j:j+1])[0])[None])
                else: e_ = sk_[j]-a.off_mm*1e-3; on_ = e_ < 0; r.append([a.w_off*e_*on_]); J.append(a.w_off*on_*(gk[j]@jp(idx[j:j+1])[0])[None])
        if PCON[i]:
            for PG in PGL:
                j = PG[int(sd[PG].argmin())]; e = sd[j]+tg-SLK[i]
                on = not (SLK[i] > 0 and e < 0)     # inside the gap the plate may keep: free (a zero row, the residual's length must not change)
                r.append([a.w_ptouch*e*on]); J.append(a.w_ptouch*on*(g[j]@jp(np.array([j]))[0])[None])
        for A, b, k2, ok2 in CAM:
            q = K@A.T+b; uv = q[:, :2]/q[:, 2:3]; r.append(ok2*a.w_2d*(W2D[:, None]*(uv-k2)/100.).ravel())
            dq = np.einsum('ij,njk->nik', A, JK); J.append((ok2*a.w_2d/100.*W2D[:, None, None]*(dq[:, :2]-uv[:, :, None]*dq[:, 2:3])/q[:, 2, None, None]).reshape(-1, 26))
        if wp is not None:
            def e(rr): return Rot.from_matrix(wRT@rotm(rr)).as_rotvec()/np.radians(5.)
            r.append(ww*np.r_[(tw-wp[3:6])/.005, e(x[:3])]); Jw = np.zeros((6, 26)); Jw[:3, 3:6] = np.eye(3)*ww/.005
            for kk in range(3): dd = np.zeros(3); dd[kk] = 1e-6; Jw[3:, kk] = ww*(e(x[:3]+dd)-e(x[:3]-dd))/2e-6
            J.append(Jw)
        if qpri is not None: r.append(a.w_q*(x[6:]-qpri)); Jq = np.zeros((20, 26)); Jq[:, 6:] = a.w_q*np.eye(20); J.append(Jq)
        r.append(a.w_kp*(K[MIDJ]-H[MIDJ]).ravel()); J.append(a.w_kp*JK[MIDJ].reshape(-1, 26)); r.append(a.w_palm*(K[PALM].mean(0)-hpalm)); J.append(a.w_palm*JK[PALM].mean(0))
        r.append(SCT*(x-xprev)); J.append(np.diag(SCT))
        last['k'] = key; last['v'] = (np.concatenate([np.ravel(q_) for q_ in r]), np.vstack(J)); return last['v']
    return f


def solve(i, x0, xprev, target_mm, qpri=None, wpri=None):   # qpri: finger joints to stay near (w_q); wpri: wrist pose to hold (press pass = the touch wrist)
    x0 = np.clip(x0, LB+1e-6, UBD-1e-6); cand, _ = cands(x0); nf = 0
    for rnd in range(3):
        f = make_rj(i, xprev, target_mm, qpri, wpri, cand); s = least_squares(lambda x: f(x)[0], x0, jac=lambda x: f(x)[1], bounds=(LB, UBD), x_scale=XS, max_nfev=a.max_nfev, ftol=a.tol, xtol=a.tol); nf += s.nfev
        c2, sd = cands(s.x); out_ = np.setdiff1d(np.flatnonzero(sd+target_mm*1e-3+.0005 < 0), cand)   # a point that was not in the set ended inside the object: take it in and solve again from here
        if not len(out_): break
        cand = np.union1d(cand, c2); x0 = np.clip(s.x, LB+1e-6, UBD-1e-6); RESOLVE[0] += 1
    NFEV.append(nf); NCAND.append(len(cand)); return s.x, s.cost


def init_x(i):   # wrist orientation from the palm frame, position from the palm centre
    H = HJs[i]; kp, _ = fkj(np.zeros(20), False); A = np.stack([kp[5]-kp[0], kp[17]-kp[0], kp[9]-kp[0]]); B = np.stack([H[5]-H[0], H[17]-H[0], H[9]-H[0]])
    Rw, _ = Rot.align_vectors(unit(B), unit(A)); Rw = Rw.as_matrix(); tw = H[PALM].mean(0)-kp[PALM].mean(0)@Rw.T
    return np.r_[Rot.from_matrix(Rw).as_rotvec(), tw, np.zeros(20)]


if a.check_jac:
    rs_ = np.random.default_rng(0)
    for i in fr[:3]:
        x = init_x(i)+np.r_[rs_.normal(0, .05, 3), rs_.normal(0, .004, 3), np.clip(rs_.normal(.5, .3, 20), lo_q+.01, hi_q-.01)]; f = make_rj(i, x+.01, 0., x[6:]*.9, x[:6]+.01 if i == fr[1] else None)
        r0, J0 = f(x); Jn = np.stack([(f(x+e_)[0]-f(x-e_)[0])/2e-6 for e_ in 1e-6*np.eye(26)], 1); df = np.abs(J0-Jn); bad = np.argwhere(df > 1e-3*(1+np.abs(Jn)))
        sl = slice(57, 57+MC); ga = J0[sl].T@r0[sl]; gn = np.array([(.5*(f(x+e_)[0][sl]**2).sum()-.5*(f(x-e_)[0][sl]**2).sum())/2e-6 for e_ in 1e-6*np.eye(26)])
        print('frame', i, 'penetration block: cost %.3f | gradient analytic vs difference: max |diff| %.3e of max %.3e' % (.5*(r0[sl]**2).sum(), np.abs(ga-gn).max(), np.abs(gn).max()))
        print('frame', i, 'residuals', len(r0), '| max |J - J_fd| %.2e (max |J| %.1f) | entries off by > 1e-3 relative: %d' % (df.max(), np.abs(Jn).max(), len(bad)), '| rows', sorted(set(bad[:, 0].tolist()))[:12], 'cols', sorted(set(bad[:, 1].tolist())))
    sys.exit()

out = {}; AB_ = np.array([lo_q[k] < -.15 and hi_q[k] < .8 for k in range(20)])   # the sideways joints
for tag, tgt in ((('touch', 0.),) if a.touch_only else (('touch', 0.), ('press', a.press_mm))):
    X = np.zeros((n, 26)); Cst = np.zeros(n); t0 = time.time(); xprev = None; hist = []; RETRY = []
    for i in fr:
        x0 = (init_x(i) if xprev is None else xprev) if tag == 'touch' else out['touch'][i]
        if WPR is not None and tag == 'touch': x0 = np.r_[WPR['x'][i], WPR['q'][i] if xprev is None else xprev[6:]]   # wrist from the prior
        if FPR is not None and tag == 'touch': x0 = np.r_[x0[:6], FPR[i]]
        qpri = (FPR[i] if tag == 'touch' else out['touch'][i, 6:]) if FPR is not None else None; wpri = out['touch'][i, :6] if (FPR is not None and tag == 'press') else None
        x, c = solve(i, x0, x0 if xprev is None else xprev, tgt, qpri, wpri); ref = np.median(hist[-15:]) if len(hist) >= 5 else np.inf
        if c > max(5., min(2.*ref, 8.)):   # (12-17) stopped in a bad spot for one frame (cost 3 -> 22 -> 3, the wrist 15 mm off): start again from the last pose and from a few small moves off the start
            rs_ = np.random.default_rng(i); c_0 = c
            st = [xprev, np.r_[xprev[:6], x0[6:]]] if xprev is not None else [np.r_[x0[:6], np.clip(np.where(AB_, 0., v), lo_q, hi_q)] for v in (.3, .6, .9, 1.2)]   # first frame of a chunk: the open hand can close around the wrong side, so also start half closed
            for x1 in st+[x0+np.r_[rs_.normal(0, .02, 3), rs_.normal(0, .002, 3), rs_.normal(0, .05, 20)] for _ in range(3)]:
                x2, c2 = solve(i, x1, x1 if xprev is None else xprev, tgt, qpri, wpri)
                if c2 < c: x, c = x2, c2
            RETRY.append((i, round(c_0, 1), round(c, 1)))
        X[i] = x; Cst[i] = c; xprev = x; hist.append(c)
        if i % 20 == 0: print('%s frame %3d cost %.3f (%.0f s)' % (tag, i, c, time.time()-t0), flush=True)
    out[tag] = X; out[tag+'_cost'] = Cst
    if RETRY: print(tag, 'frames solved again (frame, cost before, after):', RETRY)

# ---------------- diagnostics of the touch solution (column 11: the palm plate's gap to the object, mm; column 12: the deepest hand-object contact as MuJoCo collides the pieces, mm)
diag = []; LG = []
for i in fr:
    x = out['touch'][i]; Rw = Rot.from_rotvec(x[:3]).as_matrix(); tw = x[3:6]; kp, pts = fkj(x[6:], False); allp = pts@Rw.T+tw; sd = sdf(allp); dm = [sdf(allp[DISTI[f]], True).min()*1e3 for f in FING]
    kc = mjcon(Rw, tw) if MJS else np.zeros(0, int); mjd = float(d.contact.dist[kc].min())*1e3 if len(kc) else 0.
    K_ = kp@Rw.T+tw; X_ = (K_@M)@RP[i].T+TP[i]
    e2 = [np.linalg.norm(D.project(X_)[0][1:]-KP2['head'][i][1:], axis=1)]*2; LG.append([sdf(allp[PADI[k]], k in TIPPAD).min()*1e3 for k in PADS])
    diag.append([sd.min()*1e3]+dm+[np.median(e2[0]), np.median(e2[1]), e2[0][[3, 7, 11, 15, 19]].mean(), e2[1][[3, 7, 11, 15, 19]].mean(), np.linalg.norm(K_[TIPS]-HJs[i][TIPS], axis=1).mean()*1e3, sd[PALMPI].min()*1e3, mjd])
diag = np.array(diag); print('touch: deepest penetration p50 %.1f mm worst %.1f | distal gap per finger p50 (mm):' % (np.median(diag[:, 0]), diag[:, 0].min()), np.median(diag[:, 1:6], 0).round(1).tolist(),
      '| image error vs WiLoR 2D: joints p50 %.0f / (same) %.0f px, tips %.0f / (same) %.0f px | Wuji tip vs human tip (3D) p50 %.1f mm | palm plate gap p50 %.1f p90 %.1f mm | piece-against-piece penetration (MuJoCo) p50 %.1f p5 %.1f worst %.1f mm' % (*np.median(diag[:, 6:11], 0), np.median(diag[:, 11]), np.percentile(diag[:, 11], 90), np.median(diag[:, 12]), np.percentile(diag[:, 12], 5), diag[:, 12].min()))
out.setdefault('press', out['touch']); out.setdefault('press_cost', out['touch_cost'])
sv = fr[fr >= f0]; dsv = diag[np.searchsorted(fr, sv)]; LG = np.array(LG)[np.searchsorted(fr, sv)]
np.savez_compressed(a.out, touch=out['touch'][sv], press=out['press'][sv], touch_cost=out['touch_cost'][sv], press_cost=out['press_cost'][sv], contact=con[sv], human_j=HJs[sv], human_v=HVs[sv],
                    tip_gap_mm=(dt_-FR_MM)[sv], hand_shift=DEL[sv], frames=sv, video_frames=VF[sv], fps=round(D.FPS)/a.stride, pads=np.array(PADS), pad_link_gap_mm=LG, tac_force=TF[sv], tac_on=TON[sv], tac_off=TOFF[sv], noz=noz, finger_names=np.array([m.joint(j).name for j in fj]), diag=dsv, palm_on=PCON[sv], human_palm_gap_mm=pd[sv],
                    meta=json.dumps(dict(source='TouchScale head RGB-D '+D.REC.name, solver='ts_retarget.py (retarget2.py, single view'+(', tactile contact)' if a.tactile else ', video contact)'), args=vars(a), task=str(TASK), object=pm.NAME, human_hand=D.HAND, mirrored=bool(D.MIRROR), note='x = [wrist rotvec, wrist pos] in the pipette frame + 20 finger joints (actuator order r_*)')))
print('wrote', a.out, '| solver iterations per solve: mean %.1f, at the limit (%d) on %.0f %% | hand points %d, in a solve p50 %d, solves repeated with a bigger set %d' % (np.mean(NFEV), a.max_nfev, 100*np.mean(np.array(NFEV) >= a.max_nfev), NPT, np.median(NCAND), RESOLVE[0]))
