"""(12-12: the object and the recorded hand now come from the take - pip_model.py / dual.py: pipette or a round object such as the 50 mL tube; a
right-hand take is mirrored onto the robot's left hand, a left-hand take is not. The text below was written for the right hand and the pipette.)
(12-11) Object-aware retargeting of the human hand (right) onto the Wuji glove hand (the scene's right_* = a LEFT hand) holding the corrected
pipette - DUAL calibrated RGB-D version (RealSense + ZED Mini recording, see dual.py): the human hand (fuse_hand.py:
WiLoR in both views + both depth maps) and the pipette (track_pip.py: both depth maps) are already in the world (ChArUco board, z up), so the
human joints in the pipette frame need no monocular depth guess. Mirrored y -> -y (the pipette is symmetric in y); contacts = human fingertips
within --contact-mm of the surface (hysteresis, min duration).
Per frame (warm start, smoothness): the Wuji wrist pose in the pipette frame + 20 finger joints: bone directions vs the human's | contact
fingers: distal link touches the surface, tip near the human contact point | free fingers: tip near the human tip | no penetration | palm centre
near the human's (weak) | WiLoR 2D keypoints in BOTH views | joint limits. Hand-object correction: a per-frame hand shift removing MANO mesh
penetration and pulling near tips onto the surface, cheap along the camera-camera line (the least certain direction), dear across it.
Two passes: target 0 mm (touch: the posture / reference qf) and --press-mm inside (the command with grip force).
One solver for the three passes of run.sh: plain (pass 1), --wrist-prior (pass 2: the wrist follows the human palm with a slowly varying offset),
--wrist-prior + --finger-prior (pass 3: fingers near the smoothed pass-2 fingers, press pass tied to the touch solution).
   .venv-rl-head/bin/python retarget.py HAND.npz PIP.npz OUT.npz [--frames a:b] [--warm N] [--wrist-prior W.npz] [--finger-prior F.npz]"""
import argparse, sys, json, time
from pathlib import Path
import numpy as np, mujoco
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation as Rot
from scipy.ndimage import gaussian_filter1d
sys.path.insert(0, str(Path(__file__).resolve().parent)); import pip_model as pm, dual as D; S = D.S   # S = the work folder

p = argparse.ArgumentParser(); p.add_argument('hand'); p.add_argument('pip'); p.add_argument('out'); p.add_argument('--frames', default=''); p.add_argument('--stride', type=int, default=1); p.add_argument('--warm', type=int, default=0, help='solve this many frames before the window (warm start), not saved'); p.add_argument('--touch-only', action='store_true')
p.add_argument('--contact-mm', type=float, default=10.); p.add_argument('--att-mm', type=float, default=20.); p.add_argument('--w-hpen', type=float, default=30.); p.add_argument('--press-mm', type=float, default=2.5); p.add_argument('--smooth', type=float, default=2.)
p.add_argument('--w-dir', type=float, default=1.); p.add_argument('--w-free', type=float, default=8.); p.add_argument('--w-touch', type=float, default=300.)
p.add_argument('--w-pen', type=float, default=400.); p.add_argument('--w-palm', type=float, default=3.); p.add_argument('--w-kp', type=float, default=5.); p.add_argument('--w-2d', type=float, default=3.); p.add_argument('--w-cpt', type=float, default=12.); p.add_argument('--w-t', type=float, default=.3)
p.add_argument('--wrist-prior', default='', help='make_wrist_prior.py output: target wrist pose per frame (x) + pass-1 fingers (q); the wrist follows the human palm with a slowly varying offset')
p.add_argument('--w-wr', type=float, default=1., help='wrist prior weight (residual 1 at 5 mm / 5 deg)')
p.add_argument('--finger-prior', default='', help='npz with q (n, 20): temporally smoothed finger joints of the previous pass; the touch pass stays near them (kills the per-frame jitter between equivalent finger configurations)')
p.add_argument('--w-q', type=float, default=5., help='finger prior weight per rad (touch pass: vs --finger-prior; press pass: vs the same frame touch solution)')
p.add_argument('--w-ptouch', type=float, default=0., help='(12-14) palm contact: where the human palm (MANO skin of the heel / the finger-base pads) is within --palm-mm of the object, the nearest point of the Wuji palm side (palm + finger base links) is pulled onto the surface with this weight per m; 0 = off')
p.add_argument('--palm-mm', type=float, default=3.); p.add_argument('--palm-n', type=int, default=0, help='extra surface points per palm-plate collision piece for the penetration and palm terms (the default 40 per piece are ~8 mm apart on the plate: it sank 2-3 mm into the object between them); 0 = none'); p.add_argument('--palm-part', default='side', choices=['side', 'plate', 'both'], help='side = palm plate + finger base links, plate = the palm plate (wrist body) alone, both = the plate AND the finger base links each pulled onto the surface (two terms)')
p.add_argument('--palm-always', action='store_true', help='(12-15, user) the palm touches all the time: the palm term is on in every frame, not only where the human palm skin is within --palm-mm')
p.add_argument('--tol', type=float, default=1e-8, help='ftol = xtol of the per-frame solve (scipy default 1e-8)'); a = p.parse_args()
FPR = np.load(a.finger_prior)['q'] if a.finger_prior else None
WPR = np.load(a.wrist_prior) if a.wrist_prior else None
TASK = pm.TASK
m = mujoco.MjModel.from_xml_path(str(TASK/'scene.xml')); d = mujoco.MjData(m); mujoco.mj_kinematics(m, d)

# ---------------- object signed distance in the object frame (pip_model.py: the pipette's convex collision pieces, or a round object's profile)
_sdf = pm.make_sdf()


def sdf(X, no_hook=False): return _sdf(X, no_hook)


# ---------------- Wuji hand FK in the wrist frame
wb = m.body('right_wrist').id; FING = ['thumb', 'index_finger', 'middle_finger', 'ring_finger', 'pinky']
fj = [int(m.actuator(i).trnid[0]) for i in range(7, 27)]; fadr = np.array([m.jnt_qposadr[j] for j in fj]); lo_q, hi_q = m.jnt_range[fj, 0], m.jnt_range[fj, 1]
KB = [wb]+[m.body(f'right_{f}_{s}').id for f in FING for s in ('proximal', 'middle', 'distal', 'tip')]   # 21 keypoints in MANO order
CG, CP, CB = [], [], []; rng = np.random.default_rng(0)
for g in range(m.ngeom):
    if not m.geom(g).name.startswith('collision_hand_right') or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH: continue
    mi = m.geom_dataid[g]; v = m.mesh_vert[m.mesh_vertadr[mi]:m.mesh_vertadr[mi]+m.mesh_vertnum[mi]]; k = rng.choice(len(v), min(40, len(v)), replace=False)
    CG.append(g); CP.append(v[k]); CB.append(m.body(m.geom_bodyid[g]).name)
if a.palm_n > 0:   # denser points on the palm plate (own random stream: the default points above stay as they were)
    rng2 = np.random.default_rng(1)
    for g in [g for g in CG if m.geom_bodyid[g] == wb]:
        mi = m.geom_dataid[g]; v = m.mesh_vert[m.mesh_vertadr[mi]:m.mesh_vertadr[mi]+m.mesh_vertnum[mi]]; CG.append(g); CP.append(v[rng2.choice(len(v), min(a.palm_n, len(v)), replace=False)]); CB.append('right_wrist')
DIST = {f: [i for i, g in enumerate(CG) if m.body(m.geom_bodyid[g]).name == f'right_{f}_distal'] for f in FING}
PALMG = [i for i, g in enumerate(CG) if m.body(m.geom_bodyid[g]).name in ['right_wrist']+([f'right_{f}_{s_}' for f in FING[1:] for s_ in ('proximal', 'proximal_abd')] if a.palm_part != 'plate' else [])]   # the palm side of the hand: palm + finger base links
PALMP = [i for i in PALMG if CB[i] == 'right_wrist']; PALMB = [i for i in PALMG if CB[i] != 'right_wrist']   # plate / finger base links
q_home = d.qpos.copy()


def fk(q):
    d.qpos[:] = q_home; d.qpos[fadr] = q; mujoco.mj_kinematics(m, d); Rw = d.xmat[wb].reshape(3, 3); pw = d.xpos[wb]
    kp = (d.xpos[KB]-pw)@Rw
    pts = [((CP[i]@d.geom_xmat[g].reshape(3, 3).T+d.geom_xpos[g])-pw)@Rw for i, g in enumerate(CG)]
    return kp, pts


# ---------------- human data in the pipette frame (mirrored to the left hand)
HW = dict(np.load(a.hand)); PW = dict(np.load(a.pip)); assert (HW['frames'] == PW['frames']).all(); n = len(HW['frames'])
WIL = {'rs': np.load(S/'wilor_rs.npz')['kp2d'], 'zed': np.load(S/'wilor_zed.npz')['kp2d']}
f0, f1 = (0, n) if not a.frames else [int(q) for q in a.frames.split(':')]; fs = max(0, f0-a.warm)
fr = np.arange(fs, f1, a.stride)   # solved; saved: fr >= f0
M = D.M3; noz = .0717 if pm.NAME == 'pipette' else 0.   # M: a right-hand take is mirrored (y -> -y) onto the robot's left hand, a left-hand take is used as it is (dual.py)
RP = np.stack([Rot.from_rotvec(x[:3]).as_matrix() for x in PW['x']]); TP = PW['x'][:, 3:6]
KP2 = {}
for i in range(n):
    j0, j1, w = D.zed_interp(i); KP2.setdefault('rs', []).append(WIL['rs'][i]); KP2.setdefault('zed', []).append((1-w)*WIL['zed'][j0]+w*WIL['zed'][j1])
KP2 = {c: np.array(v) for c, v in KP2.items()}
W2D = np.r_[0., .2, .4, .7, 1., np.tile([.4, .7, .7, 1.], 4)]   # per MANO joint: wrist off, thumb CMC .. tip, finger MCP / PIP / DIP / tip
HJ = np.einsum('nkj,nji->nki', HW['joints']-TP[:, None], RP)@M; HV = np.einsum('nkj,nji->nki', HW['verts']-TP[:, None], RP)@M
LINE = D.T_wc['zed'][:3, 3]-D.T_wc['rs'][:3, 3]; LINE /= np.linalg.norm(LINE)
# the video pipette has a shorter nozzle; the hand is on the body (z > nozzle base), so the frames agree there
TIPS = [4, 8, 12, 16, 20]; FR_MM = 7.   # finger pad radius: the MANO tip keypoint sits ~7 mm inside the pad
# hand-object correction (monocular depth error ~1 cm): per frame a hand translation (|d| regularised) removing the MANO mesh penetration and
# pulling the fingertips within --att-mm of the surface onto it; Gaussian-smoothed over time
DEL = np.zeros((n, 3)); VS = np.arange(0, 778, 2)
for i in fr:
    g0 = sdf(HJ[i, TIPS])-FR_MM*1e-3; near = np.abs(g0) < a.att_mm*1e-3
    vray = M@RP[i].T@LINE   # the camera-camera line in the (mirrored) pipette frame: the least certain direction of the fused hand

    def rd(dl):   # along the camera-camera line cheap; across it (pinned by both views' 2D) 10x dearer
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
PCON = np.zeros(n, bool)   # human palm in contact: MANO skin nearest to the wrist or a finger MCP joint within --palm-mm of the object
if a.w_ptouch > 0:
    pv = np.isin(np.linalg.norm(HVs[fr[0]][:, None]-HJs[fr[0]][None], axis=-1).argmin(1), [0, 5, 9, 13, 17]); pd = np.zeros(n); pd[fr] = [sdf(HVs[i][pv]).min()*1e3 for i in fr]; PCON = pd < a.palm_mm; PCON[:fr[0]] = False; PCON[fr[-1]+1:] = False
    if a.palm_always: PCON[fr] = True
    print('human palm gap to the surface (mm, p10/p50/p90):', np.percentile(pd[fr], [10, 50, 90]).round(1).tolist(), '| palm contact share %.2f' % PCON[fr].mean())
print('human fingertip gap to the surface (mm, p10/p50/p90 per finger):', [np.percentile(dt_[fr, k]-FR_MM, [10, 50, 90]).round(0).tolist() for k in range(5)])
print('contact share per finger (thumb..little):', con[fr].mean(0).round(2).tolist())

BONES = [(0, 5), (0, 17), (5, 17), (0, 9)]+[(1, 2), (2, 3), (3, 4)]+[(b, b+1) for f in range(1, 5) for b in (4*f+1, 4*f+2, 4*f+3)]
PALM = [0, 5, 9, 13, 17]; MIDJ = [2, 3, 6, 7, 10, 11, 14, 15, 18, 19]   # thumb MCP / IP, finger PIP / DIP: which side of the pipette each finger is on


def unit(v): return v/np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


NFEV = []   # solver iterations per solve (reported at the end)


def solve(i, x0, xprev, target_mm, qpri=None, wpri=None):   # qpri: finger joints to stay near (w_q); wpri: wrist pose to hold (press pass = the touch wrist)
    H = HJs[i]; hb = unit(np.stack([H[b]-H[a_] for a_, b in BONES])); hpalm = H[PALM].mean(0); c = con[i]
    proj_t = H[TIPS].copy()
    for k in range(5):   # the human contact point = its tip pulled onto the surface along the sdf gradient (numerical)
        e = 1e-4; g = np.array([(sdf(H[TIPS[k]][None]+e*np.eye(3)[j])-sdf(H[TIPS[k]][None]-e*np.eye(3)[j]))[0]/(2*e) for j in range(3)])
        proj_t[k] = H[TIPS[k]]-unit(g)*sdf(H[TIPS[k]][None])[0]

    Rp_, tp_ = RP[i], TP[i]; RWP = Rot.from_rotvec(WPR['x'][i, :3]).as_matrix() if WPR is not None else None
    RWH = Rot.from_rotvec(wpri[:3]).as_matrix() if wpri is not None else None

    def uvs(K, c):   # Wuji keypoints (mirrored pipette frame) -> un-mirrored -> world -> camera c pixels
        return D.project(c, (K@M)@Rp_.T+tp_)[0]

    def res(x):
        Rw = Rot.from_rotvec(x[:3]).as_matrix(); tw = x[3:6]; kp, pts = fk(x[6:]); K = kp@Rw.T+tw
        wbn = unit(np.stack([K[b]-K[a_] for a_, b in BONES])); r = [a.w_dir*(wbn-hb).ravel()]
        allp = np.concatenate(pts)@Rw.T+tw; sd = sdf(allp); r.append(a.w_pen*np.minimum(sd+target_mm*1e-3+.0005, 0.))
        for k, f in enumerate(FING):
            if c[k]:
                dp = np.concatenate([pts[j] for j in DIST[f]])@Rw.T+tw; sdk = sdf(dp, no_hook=True)
                r.append([a.w_touch*(sdk.min()+target_mm*1e-3)]); r.append(a.w_cpt*(K[TIPS[k]]-proj_t[k]))
            else: r.append(a.w_free*(K[TIPS[k]]-H[TIPS[k]]))
        if PCON[i]:
            for PG in ((PALMP, PALMB) if a.palm_part == 'both' else (PALMG,)): r.append([a.w_ptouch*(sdf(np.concatenate([pts[j] for j in PG])@Rw.T+tw).min()+target_mm*1e-3)])
        for c_ in ('rs', 'zed'): r.append(a.w_2d*(W2D[:, None]*(uvs(K, c_)-KP2[c_][i])/100.).ravel())
        if wpri is not None: r.append(10.*np.r_[(tw-wpri[3:6])/.005, Rot.from_matrix(RWH.T@Rw).as_rotvec()/np.radians(5.)])
        elif WPR is not None: r.append(a.w_wr*np.r_[(tw-WPR['x'][i, 3:6])/.005, Rot.from_matrix(RWP.T@Rw).as_rotvec()/np.radians(5.)])
        if qpri is not None: r.append(a.w_q*(x[6:]-qpri))
        r.append(a.w_kp*(K[MIDJ]-H[MIDJ]).ravel()); r.append(a.w_palm*(K[PALM].mean(0)-hpalm)); r.append(a.w_t*(x-xprev)*np.r_[np.full(3, .3), np.full(3, 30.), np.full(20, .3)])
        return np.concatenate([np.ravel(q) for q in r])
    lb = np.r_[np.full(6, -np.inf), lo_q]; ub = np.r_[np.full(6, np.inf), hi_q]
    x0 = np.clip(x0, lb+1e-6, ub-1e-6); s = least_squares(res, x0, bounds=(lb, ub), x_scale=np.r_[np.full(3, .2), np.full(3, .01), np.full(20, .2)], max_nfev=60, diff_step=1e-3, ftol=a.tol, xtol=a.tol); NFEV.append(s.nfev)
    return s.x, s.cost


def init_x(i):   # wrist orientation from the palm frame, position from the palm centre
    H = HJs[i]; kp, _ = fk(np.zeros(20)); A = np.stack([kp[5]-kp[0], kp[17]-kp[0], kp[9]-kp[0]]); B = np.stack([H[5]-H[0], H[17]-H[0], H[9]-H[0]])
    Rw, _ = Rot.align_vectors(unit(B), unit(A)); Rw = Rw.as_matrix(); tw = H[PALM].mean(0)-kp[PALM].mean(0)@Rw.T
    return np.r_[Rot.from_matrix(Rw).as_rotvec(), tw, np.zeros(20)]


out = {}
for tag, tgt in ((('touch', 0.),) if a.touch_only else (('touch', 0.), ('press', a.press_mm))):
    X = np.zeros((n, 26)); Cst = np.zeros(n); t0 = time.time(); xprev = None
    for i in fr:
        x0 = (init_x(i) if xprev is None else xprev) if tag == 'touch' else out['touch'][i]
        if WPR is not None and tag == 'touch': x0 = np.r_[WPR['x'][i], WPR['q'][i] if xprev is None else xprev[6:]]   # wrist from the prior
        if FPR is not None and tag == 'touch': x0 = np.r_[x0[:6], FPR[i]]
        qpri = (FPR[i] if tag == 'touch' else out['touch'][i, 6:]) if FPR is not None else None; wpri = out['touch'][i, :6] if (FPR is not None and tag == 'press') else None
        x, c = solve(i, x0, x0 if xprev is None else xprev, tgt, qpri, wpri); X[i] = x; Cst[i] = c; xprev = x
        if i % 20 == 0: print('%s frame %3d cost %.3f (%.0f s)' % (tag, i, c, time.time()-t0), flush=True)
    out[tag] = X; out[tag+'_cost'] = Cst

# ---------------- diagnostics of the touch solution
diag = []
for i in fr:
    x = out['touch'][i]; Rw = Rot.from_rotvec(x[:3]).as_matrix(); tw = x[3:6]; kp, pts = fk(x[6:])
    allp = np.concatenate(pts)@Rw.T+tw; sd = sdf(allp); dm = [sdf(np.concatenate([pts[j] for j in DIST[f]])@Rw.T+tw, True).min()*1e3 for f in FING]
    K_ = kp@Rw.T+tw; X_ = (K_@M)@RP[i].T+TP[i]
    e2 = [np.linalg.norm(D.project(c_, X_)[0][1:]-KP2[c_][i][1:], axis=1) for c_ in ('rs', 'zed')]
    diag.append([sd.min()*1e3]+dm+[np.median(e2[0]), np.median(e2[1]), e2[0][[3, 7, 11, 15, 19]].mean(), e2[1][[3, 7, 11, 15, 19]].mean(), np.linalg.norm(K_[TIPS]-HJs[i][TIPS], axis=1).mean()*1e3])
diag = np.array(diag); print('touch: deepest penetration p50 %.1f mm worst %.1f | distal gap per finger p50 (mm):' % (np.median(diag[:, 0]), diag[:, 0].min()), np.median(diag[:, 1:6], 0).round(1).tolist(),
      '| image error vs WiLoR 2D: joints p50 RS %.0f / ZED %.0f px, tips RS %.0f / ZED %.0f px | Wuji tip vs human tip (3D) p50 %.1f mm' % tuple(np.median(diag[:, 6:11], 0)))
out.setdefault('press', out['touch']); out.setdefault('press_cost', out['touch_cost'])
sv = fr[fr >= f0]; dsv = diag[np.searchsorted(fr, sv)]
np.savez_compressed(a.out, touch=out['touch'][sv], press=out['press'][sv], touch_cost=out['touch_cost'][sv], press_cost=out['press_cost'][sv], contact=con[sv], human_j=HJs[sv], human_v=HVs[sv],
                    tip_gap_mm=(dt_-FR_MM)[sv], hand_shift=DEL[sv], frames=sv, fps=round(D.FPS)/a.stride, noz=noz, finger_names=np.array([m.joint(j).name for j in fj]), diag=dsv,
                    meta=json.dumps(dict(source='dual RGB-D '+D.REC.name, args=vars(a), task=str(TASK), object=pm.NAME, human_hand=D.HAND, mirrored=bool(D.MIRROR), note='x = [wrist rotvec, wrist pos] in the pipette frame + 20 finger joints (actuator order r_*)')))
print('wrote', a.out, '| solver iterations per solve: mean %.1f, at the limit (60) on %.0f %%' % (np.mean(NFEV), 100*np.mean(np.array(NFEV) >= 60)))
