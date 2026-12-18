"""(12-07, user: "design a new term, in which we don't specify how many contacts but we specify how stable the contacts: if all contacts are
along a line then we should penalize that, instead if the volume of the polyhedron is large, this usually means the contact is stable, then we
encourage that, we can use the final holding pose polyhedron volume as the reference")

Grasp-polyhedron volume = volume of the convex hull of the hand's contact points on the pipette, one point per hand link in contact (palm +
20 finger links; the link's mean contact point, pipette frame). Points on a line or in a plane give 0, a grip that wraps the barrel from
several sides along a stretch of it gives a large volume.

  hull_volume(P, M)   batched torch (N, L, 3) points + (N, L) mask -> (N,) volume (units of P cubed). Exact for points in general position:
                      a triangle (i, j, k) of valid points is a hull facet iff all valid points lie on one side of its plane (a fixed 1e-4 jitter
                      breaks exact coplanarity);
                      volume = sum over facets of the tetrahedron (facet, centroid). At most K points per world are used (the first K valid).
  CLI                 reference volumes for skills/inhand_goal.py (ihg.w_stab): for every goal of a goals file (make_inhand_goals.py) the goal
                      grip is posed kinematically (the start's arm, the goal fit's fingers, the pipette at the goal relation) and its hand-pipette
                      contacts within --margin-mm are taken (MuJoCo collision with the geom / pair margins raised), per link averaged; the same
                      for every start grip (settled physics states) as a check of the scale.
   .venv-rl-head/bin/python -I skills/contact_volume.py tasks/task_p01L4vtec_left_take4 skills/data/skill_starts_hp.npz skills/data/inhand_goals_big.npz skills/data/inhand_goals_big_vol.npz"""
import argparse, itertools, json
from pathlib import Path
import numpy as np, torch

_COMB = {}


def hull_volume(P, M, K=14, jitter=1e-4):
    """P (N, L, 3), M (N, L) bool -> (N,) convex-hull volume; worlds with < 4 valid points -> 0. A fixed tiny per-slot jitter (P's units) puts
    exactly coplanar points (e.g. a cube's faces) in general position, so a face with > 3 points is triangulated once, not over-counted."""
    N, L, _ = P.shape; dev = P.device
    if jitter:
        if ('J', L, str(dev)) not in _COMB: g = torch.Generator().manual_seed(12345); _COMB[('J', L, str(dev))] = (torch.rand(L, 3, generator=g)*2-1).to(dev)
        P = P+jitter*_COMB[('J', L, str(dev))].to(P.dtype)
    if L > K:
        o = torch.argsort((~M).to(torch.int8), dim=1, stable=True)[:, :K]; P = torch.gather(P, 1, o[..., None].expand(-1, -1, 3)); M = torch.gather(M, 1, o)
    K_ = P.shape[1]
    if K_ < 4: return torch.zeros(N, device=dev)
    if (K_, str(dev)) not in _COMB: _COMB[(K_, str(dev))] = torch.as_tensor(list(itertools.combinations(range(K_), 3)), device=dev)
    C = _COMB[(K_, str(dev))]; a, b, c = P[:, C[:, 0]], P[:, C[:, 1]], P[:, C[:, 2]]
    n = torch.cross(b-a, c-a, dim=-1); nn_ = n.norm(dim=-1)
    s = ((P[:, None]-a[:, :, None])*n[:, :, None]).sum(-1)/nn_.clamp(min=1e-12)[..., None]   # signed distances to each triangle's plane (N, T, K)
    if ('own', K_, str(dev)) not in _COMB: own = torch.zeros(len(C), K_, dtype=torch.bool, device=dev); own[torch.arange(len(C), device=dev)[:, None], C] = True; _COMB[('own', K_, str(dev))] = own
    vm = M[:, None, :] & ~_COMB[('own', K_, str(dev))][None]   # the triangle's own vertices are on its plane: not tested
    pos = ((s > 1e-9) & vm).any(-1); neg = ((s < -1e-9) & vm).any(-1)
    ok = M[:, C[:, 0]] & M[:, C[:, 1]] & M[:, C[:, 2]] & (nn_ > 1e-12) & ~(pos & neg)
    cnt = M.sum(1); c0 = (P*M[..., None]).sum(1)/cnt.clamp(min=1)[:, None]
    v6 = ((a-c0[:, None])*torch.cross(b-c0[:, None], c-c0[:, None], dim=-1)).sum(-1).abs()
    return torch.where(cnt >= 4, (v6*ok).sum(1)/6., torch.zeros(N, device=dev))


def hull_planes(P, M, K=14, jitter=1e-4):
    """(12-16) the facets of each world's convex hull: P (N, L, 3), M (N, L) bool -> outward unit normals (N, T, 3), offsets (N, T) (x inside: n.x <= off for
    every facet) and the facet mask (N, T) (all False when < 4 points). Same facet test, jitter and K as hull_volume."""
    N, L, _ = P.shape; dev = P.device
    if jitter:
        if ('J', L, str(dev)) not in _COMB: g = torch.Generator().manual_seed(12345); _COMB[('J', L, str(dev))] = (torch.rand(L, 3, generator=g)*2-1).to(dev)
        P = P+jitter*_COMB[('J', L, str(dev))].to(P.dtype)
    K = min(K, max(4, int(M.sum(1).max()))) if len(M) else K   # no more slots than the fullest world needs
    if L > K: o = torch.argsort((~M).to(torch.int8), dim=1, stable=True)[:, :K]; P = torch.gather(P, 1, o[..., None].expand(-1, -1, 3)); M = torch.gather(M, 1, o)
    K_ = P.shape[1]
    if (K_, str(dev)) not in _COMB: _COMB[(K_, str(dev))] = torch.as_tensor(list(itertools.combinations(range(K_), 3)), device=dev)
    C = _COMB[(K_, str(dev))]; a, b, c = P[:, C[:, 0]], P[:, C[:, 1]], P[:, C[:, 2]]; n = torch.cross(b-a, c-a, dim=-1); nn_ = n.norm(dim=-1); n = n/nn_.clamp(min=1e-12)[..., None]
    off = (n*a).sum(-1); s = torch.einsum('ntd,nkd->ntk', n, P)-off[..., None]
    if ('own', K_, str(dev)) not in _COMB: own = torch.zeros(len(C), K_, dtype=torch.bool, device=dev); own[torch.arange(len(C), device=dev)[:, None], C] = True; _COMB[('own', K_, str(dev))] = own
    vm = M[:, None, :] & ~_COMB[('own', K_, str(dev))][None]; pos = ((s > 1e-9) & vm).any(-1); neg = ((s < -1e-9) & vm).any(-1)
    ok = M[:, C[:, 0]] & M[:, C[:, 1]] & M[:, C[:, 2]] & (nn_ > 1e-12) & ~(pos & neg) & (M.sum(1) >= 4)[:, None]; sg = torch.where(pos, -1., 1.).to(P.dtype)
    return n*sg[..., None], off*sg, ok


def inside(X, n, off, ok):
    """X (N, S, 3) points -> (N, S) bool: inside the hull given by hull_planes (False for a world without facets)"""
    return ~(((torch.einsum('ntd,nsd->nts', n, X)-off[..., None]) > 0) & ok[..., None]).any(1) & ok.any(1)[:, None]


def overlap(P, M, X, K=14, chunk=2048):
    """|hull(P) n R| / |R| per world: the share of the reference hull's uniform sample points X (N, S, 3) that lie in the hull of the contact points P (N, L, 3) with
    mask M (N, L); worlds with < 4 contact points -> 0. Same frame and unit for P and X."""
    out = torch.zeros(len(P), device=P.device); ix = torch.nonzero(M.sum(1) >= 4)[:, 0]
    for i in ix.split(chunk): out[i] = inside(X[i], *hull_planes(P[i], M[i], K)).float().mean(1)
    return out


def _link_points(m, d, links, pip, margin):
    """per-link mean contact point (world) of the hand links on the pipette within margin -> (L, 3), (L,) mask"""
    import mujoco
    mujoco.mj_forward(m, d); L = len(links); acc = np.zeros((L, 3)); n = np.zeros(L)
    for i in range(d.ncon):
        c = d.contact[i]
        if c.dist > margin: continue
        b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
        if b1 in links and b2 in pip: k = links[b1]
        elif b2 in links and b1 in pip: k = links[b2]
        else: continue
        acc[k] += c.pos; n[k] += 1
    return acc/np.maximum(n, 1)[:, None], n > 0


def main():
    import mujoco
    p = argparse.ArgumentParser(); p.add_argument('task', type=Path); p.add_argument('starts', type=Path); p.add_argument('goals', type=Path); p.add_argument('out', type=Path)
    p.add_argument('--margin-mm', type=float, default=1.); a = p.parse_args(); mg = a.margin_mm*1e-3
    m = mujoco.MjModel.from_xml_path(str(a.task/'scene.xml')); d = mujoco.MjData(m)
    m.geom_margin[:] = np.maximum(m.geom_margin, mg)
    if m.npair: m.pair_margin[:] = np.maximum(m.pair_margin, mg)
    z = np.load(a.task/'contact_ref.npz', allow_pickle=True); names = [str(x) for x in z['links']]; side = np.asarray(z['side_of_link'])
    rn = [n for n, s in zip(names, side) if s == 0]; links = {m.body(n).id: i for i, n in enumerate(rn)}
    def subtree(r):
        s = {r}
        for b in range(m.nbody):
            q = b
            while q > 0:
                if q in s: s.add(b); break
                q = int(m.body_parentid[q])
        return s
    pip = subtree(m.body('right_object').id) | subtree(m.body('plunger_carrier').id); ob, wb = m.body('right_object').id, m.body('right_wrist').id
    oq = int(m.jnt_qposadr[m.body('right_object').jntadr[0]])
    S = np.load(a.starts, allow_pickle=True); Q = S['qpos']; G = np.load(a.goals); fn = json.loads(str(G['info']))['finger_names']
    fa = np.array([m.jnt_qposadr[m.actuator(n).trnid[0]] for n in fn])
    T = lambda b: np.block([[d.xmat[b].reshape(3, 3), d.xpos[b][:, None]], [np.zeros((1, 3)), np.ones((1, 1))]])

    def vol_of(q):
        P, Mk = _link_points(m, d, links, pip, mg); O = T(ob); Pl = (P-O[:3, 3])@O[:3, :3]   # pipette frame
        v = float(hull_volume(torch.as_tensor(Pl[None]*100.), torch.as_tensor(Mk[None]), K=len(rn))[0]); return v, int(Mk.sum())
    VS = np.zeros(len(Q)); NS = np.zeros(len(Q), int)
    for j, q in enumerate(Q):
        d.qpos[:] = q; VS[j], NS[j] = vol_of(q)
    VG = np.zeros(len(G['j'])); NG = np.zeros(len(G['j']), int)
    for i, (j, L, qf) in enumerate(zip(G['j'], G['L'], G['q'])):
        q = Q[j].copy(); d.qpos[:] = q; mujoco.mj_kinematics(m, d); W = T(wb); Og = W@L
        q[fa] = qf; q[oq:oq+3] = Og[:3, 3]; qt = np.zeros(4); mujoco.mju_mat2Quat(qt, Og[:3, :3].reshape(-1)); q[oq+3:oq+7] = qt
        d.qpos[:] = q; VG[i], NG[i] = vol_of(q)
    kind = np.asarray(G['kind'])
    rep = {'goals': str(a.goals), 'margin_mm': a.margin_mm, 'links': rn, 'unit': 'cm^3',
           'start_vol_p10_50_90': np.percentile(VS, [10, 50, 90]).round(2).tolist(), 'start_links_p50': float(np.median(NS)),
           'goal_vol_p10_50_90': {nm: np.percentile(VG[kind == k], [10, 50, 90]).round(2).tolist() for k, nm in enumerate(('axial', 'roll', 'flip')) if (kind == k).any()},
           'goal_links_p50': float(np.median(NG)), 'goal_vol_zero': int((VG <= 1e-6).sum())}
    np.savez_compressed(a.out, V_goal=VG.astype(np.float32), n_goal=NG, V_start=VS.astype(np.float32), n_start=NS, info=json.dumps(rep))
    print(json.dumps(rep, indent=1))


if __name__ == '__main__':
    main()
