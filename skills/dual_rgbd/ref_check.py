"""(12-15) Does a built reference still say what the retarget said?   cd WORK && python -I <this> PREFIX [PREFIX ...]
PREFIX = skills/data/video_<NAME>_<label> (reads PREFIX_ref.npz; its meta holds the video-frame window). Per reference, on every 3rd 20 ms step
after the pre-hold: the hand-object relation and the finger joints against WORK/ret_dual.npz at the same time, and the gap between the palm plate
and the object surface (the grid distance of pip_model.make_sdf_grid, the points of the plate every 2 mm), for the reference and for the retarget.
Why: the start settle of skills/build_video_ref.py shifts the object in the hand; carried through the clip (before --settle-fade) it took the palm
off the surface in every step of references whose retarget had the palm on it. Good (12-15, 11 clips): wrist p50 0.3-0.5 mm, p95 <= 2 mm; plate
gap < 2 mm on 96-100 % of the steps. Needs the work folder for the object model (take.json), so run it there or set DUAL_WORK."""
import sys, json, numpy as np, mujoco
from pathlib import Path
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation as Rot
sys.path.insert(0, str(Path(__file__).resolve().parent)); import pip_model as P, dual as D
if len(sys.argv) < 2: print(__doc__); sys.exit(2)
sdf = P.make_sdf_grid(); m = mujoco.MjModel.from_xml_path(str(P.TASK/'scene.xml')); d = mujoco.MjData(m); mujoco.mj_kinematics(m, d); q_home = d.qpos.copy()
wb = m.body('right_wrist').id; fadr = np.array([m.jnt_qposadr[int(m.actuator(i).trnid[0])] for i in range(7, 27)])


def _surf(v, sp=.002, rng=np.random.default_rng(5)):   # one point per sp x sp of the convex hull's surface
    H = ConvexHull(v); T = v[H.simplices]; A = .5*np.linalg.norm(np.cross(T[:, 1]-T[:, 0], T[:, 2]-T[:, 0]), axis=1); nS = int(6*A.sum()/sp**2)+1; k = rng.choice(len(T), nS, p=A/A.sum()); u = rng.random((nS, 2)); fl = u.sum(1) > 1; u[fl] = 1-u[fl]
    C_ = np.r_[v[H.vertices], T[k, 0]+u[:, :1]*(T[k, 1]-T[k, 0])+u[:, 1:]*(T[k, 2]-T[k, 0])]; _, f = np.unique(np.floor(C_/sp).astype(np.int64), axis=0, return_index=True); return C_[np.sort(f)]


PG = [g for g in range(m.ngeom) if m.geom(g).name.startswith('collision_hand_right') and m.geom_bodyid[g] == wb]
PV = [_surf(m.mesh_vert[m.mesh_vertadr[m.geom_dataid[g]]:m.mesh_vertadr[m.geom_dataid[g]]+m.mesh_vertnum[m.geom_dataid[g]]]) for g in PG]


def plate(x):   # x = wrist rotvec + position in the object frame, 20 finger joints -> smallest distance of the palm plate to the object (mm)
    d.qpos[:] = q_home; d.qpos[fadr] = x[6:]; mujoco.mj_kinematics(m, d); Rw = d.xmat[wb].reshape(3, 3); pw = d.xpos[wb]; Rx = Rot.from_rotvec(x[:3]).as_matrix()
    return min(float(sdf(((v@d.geom_xmat[g].reshape(3, 3).T+d.geom_xpos[g])-pw)@Rw@Rx.T+x[3:6]).min()) for g, v in zip(PG, PV))*1e3


Z = np.load(D.S/'ret_dual.npz', allow_pickle=True); X = Z['touch']; F = Z['frames']
for pre_ in sys.argv[1:]:
    Rf = np.load(pre_+'_ref.npz', allow_pickle=True); meta = json.loads(str(Rf['meta'])); a = meta['window'][0]; fps = float(meta.get('fps', 30.)); pre = int(round(meta['pre_s']/.02)); K = int(Rf['motion_frames'])-pre
    dp, dr, dq, g1, g2 = [], [], [], [], []
    for k in range(0, K, 3):
        L = np.eye(4); L[:3, :3] = Rf['LR'][pre+k]; L[:3, 3] = Rf['Lp'][pre+k]; Wk = np.linalg.inv(L); t = a+k*.02*fps/float(meta.get('slow', 1.)); i0 = int(np.floor(t)); i1 = min(i0+1, int(F[-1])); u = t-i0
        j0 = int(np.searchsorted(F, i0)); j1 = int(np.searchsorted(F, i1)); xr = X[j0]*(1-u)+X[j1]*u; R0 = Rot.from_rotvec(X[j0, :3]); Rr = R0*Rot.from_rotvec(u*(R0.inv()*Rot.from_rotvec(X[j1, :3])).as_rotvec()); xr[:3] = Rr.as_rotvec()
        dp.append(np.linalg.norm(Wk[:3, 3]-xr[3:6])*1e3); dr.append(np.degrees(np.linalg.norm((Rot.from_matrix(Wk[:3, :3])*Rr.inv()).as_rotvec()))); dq.append(np.degrees(np.abs(Rf['qf'][pre+k]-xr[6:]).max()))
        g1.append(plate(np.r_[Rot.from_matrix(Wk[:3, :3]).as_rotvec(), Wk[:3, 3], Rf['qf'][pre+k]])); g2.append(plate(xr))
    dp, dr, dq, g1, g2 = map(np.array, (dp, dr, dq, g1, g2))
    print('%-34s frames %d:%d | reference vs retarget: wrist p50 %.1f p95 %.1f mm, %.1f / %.1f deg, fingers (largest joint) p50 %.1f p95 %.1f deg | palm plate gap: reference p50 %.1f mm, < 1 mm %3.0f %%, < 2 mm %3.0f %% | retarget p50 %.1f mm, < 1 mm %3.0f %%' % (
        Path(pre_).name, a, meta['window'][1], np.median(dp), np.percentile(dp, 95), np.median(dr), np.percentile(dr, 95), np.median(dq), np.percentile(dq, 95), np.median(g1), 100*(g1 < 1).mean(), 100*(g1 < 2).mean(), np.median(g2), 100*(g2 < 1).mean()))
