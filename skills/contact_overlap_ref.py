"""(12-16) The reference's contact polyhedra for the contact-overlap term (ihg.spec.rew.w_cvol, skills/ihg_spec.py): for every clip and frame of a kinematic
reference the hand links within --margin-mm of the pipette give one point each (the link's mean contact point, as the stab term's reference volumes);
their convex hull, in HAND (right_wrist) coordinates, is stored as S uniform sample points (cm) + its volume (cm^3). Frames after a clip's end repeat its last.
   .venv-rl-head/bin/python -I skills/contact_overlap_ref.py TASK REF.npz START.npz OUT.npz [--margin-mm 2] [--samples 128]"""
import argparse, json, sys
from pathlib import Path
import numpy as np, torch, mujoco
from scipy.spatial.transform import Rotation as Rot
sys.path.insert(0, str(Path(__file__).resolve().parent))
import contact_volume as CV


def scene(task, margin):
    m = mujoco.MjModel.from_xml_path(str(task/'scene.xml')); m.geom_margin[:] = np.maximum(m.geom_margin, margin)
    if m.npair: m.pair_margin[:] = np.maximum(m.pair_margin, margin)
    z = np.load(task/'contact_ref.npz', allow_pickle=True); L = [str(n) for n, s in zip(z['links'], z['side_of_link']) if s == 0]; pip = {m.body('right_object').id}
    for b in range(m.nbody):   # bodies in tree order: a child of a pipette body is a pipette body
        if int(m.body_parentid[b]) in pip and b: pip.add(b)
    if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'plunger_carrier') >= 0:
        pip.add(m.body('plunger_carrier').id)
        for b in range(m.nbody):
            if int(m.body_parentid[b]) in pip and b: pip.add(b)
    return m, mujoco.MjData(m), {m.body(n).id: i for i, n in enumerate(L)}, pip, L


def main():
    p = argparse.ArgumentParser(); p.add_argument('task', type=Path); p.add_argument('ref', type=Path); p.add_argument('start', type=Path); p.add_argument('out', type=Path)
    p.add_argument('--margin-mm', type=float, default=2.); p.add_argument('--samples', type=int, default=128); a = p.parse_args(); mg = a.margin_mm*1e-3
    R = np.load(a.ref, allow_pickle=True); St = np.load(a.start, allow_pickle=True); m, d, links, pip, names = scene(a.task, mg); fam = R['cmd'].ndim == 3
    F = lambda k: R[k] if fam else R[k][None]; cmd, qf, LR, Lp = F('cmd'), F('qf'), F('LR'), F('Lp'); G, T = cmd.shape[:2]; fr = R['frames'] if 'frames' in R.files else np.full(G, T)
    an = [str(x) for x in R['act_names']]; qa = {m.actuator(j).name: int(m.jnt_qposadr[m.actuator_trnid[j, 0]]) for j in range(m.nu)}; ai = [k for k, x in enumerate(an) if not x.startswith('r_')]
    aq = [qa[an[k]] for k in ai]; fq = [qa[x] for x in an if x.startswith('r_')]; wb, ob = m.body('right_wrist').id, m.body('right_object').id; oq = int(m.jnt_qposadr[m.body('right_object').jntadr[0]])
    pc = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, 'pc_x'); pcq = int(m.jnt_qposadr[pc]) if pc >= 0 else None; qarm = F('qarm') if 'qarm' in R.files else None
    P = np.zeros((G, T, len(names), 3)); M = np.zeros((G, T, len(names)), bool)
    for g in range(G):
        for k in range(int(fr[g])):
            q = np.asarray(St['qpos'][g if fam else 0], float).copy(); q[aq] = qarm[g, k] if qarm is not None else cmd[g, k][ai]; q[fq] = qf[g, k]; d.qpos[:] = q; mujoco.mj_kinematics(m, d)
            Rw = d.xmat[wb].reshape(3, 3); O = Rw@LR[g, k]; po = d.xpos[wb]+Rw@Lp[g, k]; q[oq:oq+3] = po; q[oq+3:oq+7] = Rot.from_matrix(O).as_quat()[[3, 0, 1, 2]]
            if pcq is not None: q[pcq:pcq+3] = po; q[pcq+3:pcq+6] = Rot.from_matrix(O).as_euler('XYZ')
            d.qpos[:] = q; mujoco.mj_kinematics(m, d); mujoco.mj_collision(m, d); n = np.zeros(len(names)); Rw = d.xmat[wb].reshape(3, 3)
            for i in range(d.ncon):
                c = d.contact[i]; b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
                l = links[b1] if b1 in links and b2 in pip else links[b2] if b2 in links and b1 in pip else -1
                if l >= 0 and c.dist <= mg: P[g, k, l] += (c.pos-d.xpos[wb])@Rw; n[l] += 1
            P[g, k] /= np.maximum(n, 1)[:, None]; M[g, k] = n > 0
        P[g, int(fr[g]):] = P[g, int(fr[g])-1]; M[g, int(fr[g]):] = M[g, int(fr[g])-1]
    P *= 100.; X = np.zeros((G, T, a.samples, 3), np.float32); V = np.zeros((G, T), np.float32); q = torch.quasirandom.SobolEngine(3, scramble=True, seed=0).draw(2**16).double()
    for g in range(G):
        for k in range(int(fr[g])):
            if M[g, k].sum() < 4: continue
            Pt, Mt = torch.as_tensor(P[g, k][None]), torch.as_tensor(M[g, k][None]); pl = CV.hull_planes(Pt, Mt, K=len(names)); lo, hi = Pt[0][Mt[0]].amin(0), Pt[0][Mt[0]].amax(0)
            Y = lo+(hi-lo)*q; i = CV.inside(Y[None], *pl)[0]; V[g, k] = float(CV.hull_volume(Pt, Mt, K=len(names))[0])
            if int(i.sum()) < a.samples: V[g, k] = 0.; continue   # a sliver: treated as no reference hull
            X[g, k] = Y[i][:a.samples].numpy()
        X[g, int(fr[g]):] = X[g, int(fr[g])-1]; V[g, int(fr[g]):] = V[g, int(fr[g])-1]
    rep = dict(ref=str(a.ref), task=str(a.task), margin_mm=a.margin_mm, unit='cm', frame='right_wrist', links=names, samples=a.samples, V_p50=[round(float(np.median(V[g, :int(fr[g])])), 2) for g in range(G)], V_lt2=[round(float((V[g, :int(fr[g])] < 2).mean()), 3) for g in range(G)])
    np.savez_compressed(a.out, X=X, V=V, n_links=M.sum(-1), info=json.dumps(rep)); rep.pop('links'); print(json.dumps(rep))


if __name__ == '__main__': main()
