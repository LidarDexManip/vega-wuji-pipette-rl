"""(12-17, user: "shorten the total training time from 8hr to 2hr on a single gpu, please use WM way on object reaction to hand movement /
interaction") World-model line. Everything of the OP11S-style training env EXCEPT the physics, in plain torch on a compact per-world state:

  command path   policy action (26) -> wrist offset -> arm joints (damped least squares through the arm Jacobian, own forward kinematics)
                 -> 100 Hz arm streamer (limits, speed cap, lag model) -> motor targets of the 2 ticks of a control step; finger targets
  observations   skills/ihg_spec.py Spec.observe (actor noisy / critic clean + privileged)
  after physics  termination, the gated reference index, errors, reward (Spec.reward with the OP11S terms), episode end, reset

The physics in between (arm joints, finger joints, pipette pose / velocity in the hand, contact flags, contact-hull volume) is either the
real simulation's result (check mode: the port must reproduce the real env's observations / rewards / commands) or the learned world model's
prediction (skills/wmd/wm.py). Only the branches the OP11S config uses are ported (multi-reference family, gate pay 'advance', absolute
wrist offset + absolute finger residual, fgoal_mode 'sum', roll obs / final, no action delay, no contact-overlap term); tables() asserts it.

State S: dict of (N, ...) tensors, see export(). Tables T: constants taken from the constructed real env (tables())."""
import math
from types import SimpleNamespace as NS
import torch

PHYS = ('qa', 'qda', 'qf', 'qdf', 'Op', 'OR', 'Ov', 'Ow')   # the physical part of the state (what the world model moves)


def six(R): return R[..., :, :2].transpose(-1, -2).flatten(-2)


def rotvec(R):
    c = ((R.diagonal(dim1=-2, dim2=-1).sum(-1)-1)/2).clamp(-1, 1); th = torch.arccos(c)
    v = torch.stack([R[..., 2, 1]-R[..., 1, 2], R[..., 0, 2]-R[..., 2, 0], R[..., 1, 0]-R[..., 0, 1]], -1)
    s = torch.sin(th); k = torch.where(s.abs() > 1e-6, th/(2*s), torch.full_like(th, .5)); return v*k[..., None]


def rodrigues(v):
    th = v.norm(dim=-1, keepdim=True).clamp(min=1e-9); k = v/th; K = torch.zeros(*v.shape[:-1], 3, 3, device=v.device, dtype=v.dtype)
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 0], K[..., 1, 2], K[..., 2, 0], K[..., 2, 1] = -k[..., 2], k[..., 1], k[..., 2], -k[..., 0], -k[..., 1], k[..., 0]
    s, c = torch.sin(th)[..., None], torch.cos(th)[..., None]; return torch.eye(3, device=v.device, dtype=v.dtype)+s*K+(1-c)*(K@K)


def ang(A, B): return torch.arccos((((A*B).sum((-1, -2))-1)/2).clamp(-1, 1))


def twz(A, B):   # twist of A^T B about the local z axis (rad)
    dR = A.transpose(-1, -2)@B; return torch.atan2(dR[..., 1, 0]-dR[..., 0, 1], dR[..., 0, 0]+dR[..., 1, 1])


def mv(R, v): return (R@v[..., None])[..., 0]


def tmv(R, v): return (R.transpose(-1, -2)@v[..., None])[..., 0]


# ---------------------------------------------------------------------------------------------------------------- constants from the real env
def tables(env, h):
    import numpy as np, mujoco
    sp = h.spec; m = env.mjm; dev = env.device; f = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=dev); S = sp.cfg; R = S['rew']; C = h.cfg
    assert h.ref_multi and h.gate is not None and h.gate['pay'] == 'advance' and S.get('fin_abs') and sp.wa.get('abs') and R['fgoal_mode'] == 'sum' and sp.roll_obs and sp.roll_final
    assert not R['fg_per_finger'] and not sp.tip and sp.cv is None and env.a_buf is None and not h.ref_delta and S['voc'] == 'pd' and env.terminate and S.get('act_used_only')
    assert not float(sp.wa.get('vmax_m') or 0.) and not S.get('fin_open') and not S.get('fin_pre') and not S.get('fin_funnel') and h.gV is not None and h.tips is not None and not h.tips['success']
    assert sp.arm.tolist() == list(range(7)) and sp.fing.tolist() == list(range(7, 27)) and h.fq.tolist() == list(range(7, 27)) and sp.fv.tolist() == list(range(7, 27)) and h.ref_act.tolist() == list(range(27))
    assert env.x_arm.tolist()[:7] == list(range(7)) and env.xcfg['real_cmd'] and env.xcfg['vel_ff'] and env.xcfg.get('finger_speed_cap') is None and env.xcfg.get('wrist_speed_cap') is None
    T = NS(dev=dev, dt=float(env.dt), sub=int(env.substeps)); T.hold = max(1, int(round(1./(env.xcfg['cmd_hz']*env.dt)))); T.nt = max(1, T.sub//T.hold); T.dtc = T.sub*T.dt
    # right-arm chain (fixed base): per body its offset in the parent, and its hinge (anchor, axis in the body frame)
    b = int(sp.wb); ch = []
    while b > 0: ch.append(b); b = int(m.body_parentid[b])
    T.fk = []
    for b in ch[::-1]:
        q = np.zeros(9); mujoco.mju_quat2Mat(q, m.body_quat[b]); nj = int(m.body_jntnum[b]); assert nj <= 1
        j = int(m.body_jntadr[b]) if nj else -1
        if nj: assert m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE and int(m.jnt_qposadr[j]) == len([1 for x in T.fk if x[2]])
        T.fk.append((f(m.body_pos[b]), f(q.reshape(3, 3)), bool(nj), f(m.jnt_pos[j]) if nj else None, f(m.jnt_axis[j]) if nj else None))
    assert sum(x[2] for x in T.fk) == 7
    # reference family
    T.r_cmd = h.r_cmd.float(); T.r_q = h.r_q.float(); T.rqd = sp.rqd.float(); T.r_L = h.r_L.float(); T.rW = sp.rW.float(); T.rroll = sp.rroll.float(); T.gL = h.gL.float(); T.gq = h.gq.float()
    T.G, T.TT = T.r_q.shape[:2]; T.T1 = T.TT-1; T.Kg = h.ref_Kg.long(); T.gV = h.gV.float(); T.gcls = h.gcls.long(); T.ncls = len(h.CN)
    T.gP = h.gP.float(); T.g_rot = h.g_rot; T.g_sgn = h.g_sgn.float(); T.g_s0 = h.g_s0.float(); T.g_lo = h.g_lo.float(); T.g_hi = h.g_hi.float(); T.g_T = h.g_T.long(); T.g_cap = h.g_cap.long()
    G = h.gate; T.stall_frames = float(G['stall_frames']); T.stall_steps = int(round(float(G['stall_s'])/.02))
    T.members = [x.long() if torch.is_tensor(x) else torch.as_tensor(x, dtype=torch.long, device=dev) for x in h.members]; T.allowed = sorted({c for L_ in h.levels[:h.level+1] for c in L_ if len(h.members[c])})
    # command path
    wa = sp.wa; T.sc_m, T.sc_r, T.rot_w, T.damp = float(wa['scale_m']), float(wa['scale_rad']), float(wa['rot_w']), float(wa['damp'])
    T.fsc = env.scale[sp.fing].float(); T.lo = env.lo[:27].float(); T.hi = env.hi[:27].float(); T.alo = env.x_alo[:7].float(); T.ahi = env.x_ahi[:7].float()
    T.cap = float(env.xcfg['speed_cap']); T.caff = bool(env.xcfg.get('clamp_after_ff')); L = env.x_lag; T.lag_arm = L['arm'][:7].clone(); T.lag_D = int(L['D'])
    # observation / reward / termination numbers
    T.off = list(sp.off); T.nz = {k: float(v) for k, v in S['obs_noise'].items()}; T.R = {k: (float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else v) for k, v in R.items()}
    T.w_stab = float(C['w_stab']); T.A = dict(C['achieve']); T.SU = dict(C['success']); T.RS = float(env.reward_scale); T.term_fail = float(env.xcfg['w'].get('term_fail', 0.))
    assert not float(C['w_style']) and not float(C['w_lat']) and not float(env.xcfg['w'].get('alive', 0.)) and not float(env.xcfg['w'].get('smooth', .01))
    T.drop = float(env.xcfg['term_relax'].get('drop_dist_m', .16)); T.zmin = float(env.x_trelax_z) if getattr(env, 'x_trelax_z', None) is not None else -1e9
    assert bool(env.x_trelax.all()) and (getattr(env, 'x_trelax_zg', None) is None or bool(env.x_trelax_zg.all()))
    T.voc_kp, T.voc_kd = float(S['voc_kp']), float(S['voc_kd']); T.om = float(env.obj_mass['right']); T.oi = float(env.obj_inert['right'])
    P = env.x_pert; T.pc = dict(P['cfg']) if P is not None else None; T.wb = int(sp.wb)
    if P is not None: assert P['ids'].tolist() == [T.wb]
    T.rh = h.rh.long(); T.nrh = len(T.rh); T.stab_K = int(C['stab_K']); assert env.av[7:27].tolist() == list(range(7, 27))
    T.nctx = 4+54+20; T.ndrv = env.dr_vec.shape[1]
    T.hk = hand_tree(env, T.wb, h.rh)   # the holding hand's kinematic tree below the wrist (wrist frame): for the model's geometric inputs (hand links relative to the pipette)
    # (12-22) member sampling by failure rate (the real env's probabilities, updated in place), the gate's extra criteria, the finger-place term
    T.mw = getattr(h, 'mw', None); T.g_x = getattr(h, 'g_x', None); T.gx = getattr(h, 'gx', None)
    T.rtip = sp.rtip.float() if getattr(sp, 'rtip', None) is not None else None; T.tip_i = sp.tipo_i if T.rtip is not None else None
    return T


def hand_tree(env, wb, rh):
    """the holding hand's kinematic tree below the wrist body wb (wrist frame) + the pad centre of each contact link rh: the tables of hand_pts"""
    import numpy as np, mujoco
    m = env.mjm; dev = env.device; f = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=dev)
    sub = [b_ for b_ in range(m.nbody) if b_ != wb and _under(m, b_, wb)]; ix = {b_: i for i, b_ in enumerate(sub)}; dep = []; rows = []
    for b_ in sub:
        q = np.zeros(9); mujoco.mju_quat2Mat(q, m.body_quat[b_]); nj = int(m.body_jntnum[b_]); assert nj <= 1; j = int(m.body_jntadr[b_]) if nj else -1; par = int(m.body_parentid[b_])
        if nj: assert m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE and 7 <= int(m.jnt_qposadr[j]) < 27
        rows.append((ix.get(par, -1), m.body_pos[b_], q.reshape(3, 3), bool(nj), m.jnt_axis[j] if nj else np.array([0., 0., 1.]), m.jnt_pos[j] if nj else np.zeros(3), int(m.jnt_qposadr[j])-7 if nj else 0))
        d_ = 0; x = par
        while x != wb: d_ += 1; x = int(m.body_parentid[x])
        dep.append(d_)
    lg = lambda *a_: torch.as_tensor(np.asarray(a_[0]), dtype=a_[1], device=dev); dep = np.asarray(dep)
    cen = []
    for i in rh.tolist():   # each contact link: the mean centre of its collision geoms, in its body frame
        b_ = m.body(env.x_link_names[i]).id; gg = [g_ for g_ in range(m.ngeom) if int(m.geom_bodyid[g_]) == b_ and int(env.x_gl[g_]) == i]; cen.append((ix.get(b_, len(sub)), np.mean([m.geom_pos[g_] for g_ in gg], 0) if gg else np.zeros(3)))   # the palm = the wrist body itself -> the extra slot
    return dict(par=lg([r[0] for r in rows], torch.long), pos=f([r[1] for r in rows]), R=f([r[2] for r in rows]), has=lg([r[3] for r in rows], torch.bool), ax=f([r[4] for r in rows]), an=f([r[5] for r in rows]),
                qi=lg([r[6] for r in rows], torch.long), lv=[lg(np.flatnonzero(dep == d_), torch.long) for d_ in range(int(dep.max())+1)], li=lg([c_[0] for c_ in cen], torch.long), lc=f([c_[1] for c_ in cen]))


def _under(m, b, root):
    while b > 0:
        if b == root: return True
        b = int(m.body_parentid[b])
    return False


def hand_pts(H, qf):
    """the 21 contact links' pad centres in the wrist frame, (N, 21, 3); H = tables().hk"""
    N = qf.shape[0]; B = len(H['par']); dev = qf.device; P = torch.zeros(N, B+1, 3, device=dev, dtype=qf.dtype); R = torch.zeros(N, B+1, 3, 3, device=dev, dtype=qf.dtype); I = torch.eye(3, device=dev, dtype=qf.dtype); R[:, B] = I   # slot B = the wrist
    for idx in H['lv']:
        par = H['par'][idx]; root = (par < 0)[None, :, None]; pc = par.clamp(min=0); Rp = torch.where(root[..., None], I, R[:, pc]); pp = torch.where(root, torch.zeros_like(P[:, pc]), P[:, pc])
        Rb = Rp@H['R'][idx]; pb = pp+(Rp@H['pos'][idx][..., None])[..., 0]; q = qf[:, H['qi'][idx]]*H['has'][idx]
        Rn = Rb@rodrigues(H['ax'][idx][None]*q[..., None]); c = pb+(Rb@H['an'][idx][..., None])[..., 0]; P[:, idx] = c-(Rn@H['an'][idx][..., None])[..., 0]; R[:, idx] = Rn
    return P[:, H['li']]+(R[:, H['li']]@H['lc'][..., None])[..., 0]


def fk(T, qa):
    """right wrist pose + the 7 hinge anchors / axes (world): (N,3), (N,3,3), (N,7,3), (N,7,3)"""
    N = qa.shape[0]; dev = qa.device; R = torch.eye(3, device=dev).expand(N, 3, 3); p = torch.zeros(N, 3, device=dev); an, ax = [], []; j = 0
    for bp, bR, has, jp, ja in T.fk:
        p = p+R@bp; R = R@bR
        if has:
            a_w = R@ja; c_w = p+R@jp; an.append(c_w); ax.append(a_w)
            R = R@rodrigues(ja[None]*qa[:, j:j+1]); p = c_w-R@jp; j += 1
    return p, R, torch.stack(an, 1), torch.stack(ax, 1)


def jac(Wp, an, ax):   # (N, 6, 7) world Jacobian of the wrist origin
    return torch.cat([torch.cross(ax, Wp[:, None]-an, dim=-1).transpose(1, 2), ax.transpose(1, 2)], 1)


def ctx_of(env):
    """the world model's per-world context: hand-pipette friction factor, pipette mass factor, log torsional friction, pipette diameter factor,
    kp / kv factors of the right arm + hand actuators (27 + 27), finger joint friction loss (20)"""
    nu = env.nu; v = env.dr_vec; N = env.num_envs; dev = env.device; one = torch.ones(N, device=dev)
    tors = torch.log(env.x_tors) if getattr(env, 'x_tors_rng', None) is not None else torch.zeros(N, device=dev)
    pd = env.x_pdiam if getattr(env, 'x_pdiam', None) is not None else one
    fl = env.mf['dof_frictionloss'][:, 7:27] if 'dof_frictionloss' in getattr(env, 'mf', {}) else torch.zeros(N, 20, device=dev)
    z = lambda x: torch.where(x == 0, torch.ones_like(x), x)   # DR off: the vector is 0 -> factor 1
    return torch.cat([z(v[:, 0:1]), z(v[:, 3:4]), tors[:, None], pd[:, None], z(v[:, 7:7+27]), z(v[:, 7+nu:7+nu+27]), fl*25.], 1).float()


def export(env, h):
    """the compact state of every world of the real env, as it is after env.step() returned (reset worlds: their fresh start state)"""
    sp = h.spec; W, O = env._poses('right'); ov = env.obj_v['right']; L = env.x_lag; P = env.x_pert; N = env.num_envs; dev = env.device
    assert not bool(h.need.any()) and not bool(sp.rfresh.any())
    S = dict(qa=env.qpos[:, :7], qda=env.qvel[:, :7], qf=env.qpos[:, 7:27], qdf=env.qvel[:, 7:27], Op=O[:, :3, 3], OR=O[:, :3, :3], Ov=env.qvel[:, ov:ov+3], Ow=env.qvel[:, ov+3:ov+6],
             prev_arm=env.x_prev_arm[:, :7], lag_buf=L['buf'][:, :, :7].transpose(0, 1), lag_y=L['y'][:, :7], lag_d=L['d'], lag_tau=L['tau'][:, :7], lag_al=L['alpha'][:, :7], ffr=env.x_ffr[:7][None].expand(N, 7),
             a_cur=sp.a_cur, paid=sp.paid, v_prev=sp.v_prev, w_prev=sp.w_prev, vfresh=sp.vfresh, roll=sp.roll, LRp=sp.LRp,
             g=h.g, W0=h.W0, e0=h.e0, ph=h.ph, phf=h.phf, g_rate=h.g_rate, g_mph=h.g_mph, g_mt=h.g_mt, run=h.run, reached=h.reached, t=env.episode_length_buf, tf_T=env.tf_T,
             voc=env.voc_scale.float(), vfree=env.voc_free if hasattr(env, 'voc_free') else torch.zeros(N, dtype=torch.bool, device=dev), drv=env.dr_vec if env.dr_on else torch.zeros(N, 7+4*env.nu, device=dev),
             ctx=ctx_of(env), pW=P['W'][:, 0] if P is not None else torch.zeros(N, 6, device=dev), pt=P['t'][:, 0] if P is not None else torch.zeros(N, device=dev), pT=P['T'][:, 0] if P is not None else torch.zeros(N, device=dev))
    return {k: v.clone() for k, v in S.items()}


def phys_of(env):
    """the physical part only (the state right after the physics, before a reset)"""
    W, O = env._poses('right'); ov = env.obj_v['right']
    S = dict(qa=env.qpos[:, :7], qda=env.qvel[:, :7], qf=env.qpos[:, 7:27], qdf=env.qvel[:, 7:27], Op=O[:, :3, 3], OR=O[:, :3, :3], Ov=env.qvel[:, ov:ov+3], Ow=env.qvel[:, ov+3:ov+6])
    return {k: v.clone() for k, v in S.items()}


def take(S, ids): return {k: v[ids] for k, v in S.items()}


# ---------------------------------------------------------------------------------------------------------------- the port
class Port:
    def __init__(self, T): self.T = T

    def kin(self, S):
        """wrist pose, Jacobian parts, pipette in the wrist frame"""
        Wp, WR, an, ax = fk(self.T, S['qa']); Lp = tmv(WR, S['Op']-Wp); LR = WR.transpose(1, 2)@S['OR']
        return NS(Wp=Wp, WR=WR, an=an, ax=ax, Lp=Lp, LR=LR)

    # ------------------------------------------------------------------ action -> motor targets of this control step (updates the command state)
    def command(self, S, a, K=None):
        T = self.T; K = K or self.kin(S); A = torch.nan_to_num(a, 0.).clamp(-1, 1); g = S['g']
        rate = ((A-S['a_cur'])**2).sum(1); S['a_cur'] = A
        k = (S['ph']+1).clamp(max=T.T1); rc = T.r_cmd[g, k]
        J = jac(K.Wp, K.an, K.ax); J = torch.cat([J[:, :3], T.rot_w*J[:, 3:]], 1); er = torch.cat([A[:, :3]*T.sc_m, T.rot_w*A[:, 3:6]*T.sc_r], 1)
        dq = (J.transpose(1, 2)@torch.linalg.solve(J@J.transpose(1, 2)+T.damp*torch.eye(6, device=T.dev), er[..., None]))[..., 0]
        ca = rc[:, :7]+dq; cf = (rc[:, 7:]+A[:, 6:]*T.fsc).clamp(T.lo[7:], T.hi[7:]); ticks = []
        lim = T.cap*T.hold*T.dt; dtt = T.hold*T.dt; ar = torch.arange(len(g), device=T.dev); buf = S['lag_buf']; y = S['lag_y']; d = S['lag_d']; pa = S['prev_arm']
        for i in range(T.nt):
            q = ca.clamp(T.alo, T.ahi); q = pa+(q-pa).clamp(-lim, lim); pa = q; tk = q.clamp(T.alo, T.ahi) if T.caff else q
            buf = torch.roll(buf, 1, 1); buf[:, 0] = tk; cd = buf[ar, d]; cp = buf[ar, d+1]
            y = y+(dtt/S['lag_tau']).clamp(max=1.)*(cd-y)+S['lag_al']*(cd-cp); tk = torch.where(T.lag_arm[None], y, tk).clamp(T.alo, T.ahi)
            ticks.append(tk.clamp(T.lo[:7], T.hi[:7]))
        S['lag_buf'] = buf; S['lag_y'] = y; S['prev_arm'] = pa
        return torch.stack(ticks, 1), cf, rate

    def push(self, S, scale, gen=None):
        """vega_extras.perturb_step for the one pushed body (right wrist): the wrench applied during this control step (world)"""
        T = self.T; c = T.pc; N = len(S['g']); dev = T.dev
        if c is None: return torch.zeros(N, 6, device=dev)
        dt = T.dtc; idle = S['pt'] >= S['pT']; start = idle & (S['t'].float()*dt >= float(c['start_delay_s'])) & (torch.rand(N, device=dev, generator=gen) < float(c['rate_hz'])*dt)
        u = lambda lh: float(lh[0])+(float(lh[1])-float(lh[0]))*torch.rand(N, device=dev, generator=gen)
        df = torch.randn(N, 3, device=dev, generator=gen); df = df/df.norm(dim=-1, keepdim=True).clamp_min(1e-9); dq = torch.randn(N, 3, device=dev, generator=gen); dq = dq/dq.norm(dim=-1, keepdim=True).clamp_min(1e-9)
        Wn = torch.cat([df*u(c['force_n'])[:, None], dq*u(c['torque_nm'])[:, None]], 1)
        S['pW'] = torch.where(start[:, None], Wn, S['pW']); S['pT'] = torch.where(start, u(c['dur_s']), S['pT']); S['pt'] = torch.where(start, torch.zeros_like(S['pt']), S['pt'])
        act = S['pt'] < S['pT']; en = torch.where(act, torch.sin(math.pi*(S['pt']/S['pT'].clamp_min(1e-6)).clamp(0, 1)), torch.zeros_like(S['pt']))
        S['pt'] = torch.where(act, S['pt']+dt, S['pt']); return S['pW']*(en*scale)[:, None]

    def voc_target(self, S):
        """the assist's target pipette pose during this control step (world): the reference of frame ph + 1 on the world's own wrist start"""
        T = self.T; k = (S['ph']+1).clamp(max=T.T1); Gw = S['W0']@T.rW[S['g'], k]@T.r_L[S['g'], k]; return Gw[:, :3, 3], Gw[:, :3, :3]

    # ------------------------------------------------------------------ observations (Spec.observe); cur = the contact flags of the last physics step
    def observe(self, S, cur, K=None, noise=True):
        T = self.T; K = K or self.kin(S); g = S['g']; N = len(g); dev = T.dev; kb = S['ph']; ref = []; nz = T.nz
        W = torch.eye(4, device=dev).repeat(N, 1, 1); W[:, :3, :3] = K.WR; W[:, :3, 3] = K.Wp; Lc = torch.eye(4, device=dev).repeat(N, 1, 1); Lc[:, :3, :3] = K.LR; Lc[:, :3, 3] = K.Lp
        for o in T.off:
            k = (kb+o).clamp(max=T.T1); Wd = T.rW[g, k]; Wt = S['W0']@Wd; Lr = T.r_L[g, k]; Wl = torch.linalg.solve(W, Wt); dL = torch.linalg.solve(Lc, Lr)
            ref += [T.r_q[g, k], T.rqd[g, k], Wd[:, :3, 3], six(Wd[:, :3, :3]), Wl[:, :3, 3], six(Wl[:, :3, :3]), Lr[:, :3, 3], six(Lr[:, :3, :3]), dL[:, :3, 3], rotvec(dL[:, :3, :3])]
        ref.append((kb.float()/T.g_T[g].float())[:, None])
        rerr = torch.stack([T.rroll[g, (kb+o).clamp(max=T.T1)] for o in T.off], 1)-S['roll'][:, None]
        q, qd = S['qf'], S['qdf']; v = (jac(K.Wp, K.an, K.ax)@S['qda'][..., None])[..., 0]; vl, va = v[:, :3], v[:, 3:]; vlw, vaw = tmv(K.WR, vl), tmv(K.WR, va)
        A = S['a_cur']; offs = torch.cat([A[:, :3]*T.sc_m, A[:, 3:6]*T.sc_r, A[:, 6:]*T.fsc], 1)
        clean = ref+[q, qd, vlw, vaw, A, offs, K.Lp, six(K.LR), rerr/math.pi]
        lo = S['Ov']; ao = mv(S['OR'], S['Ow'])
        priv = [K.Wp, six(K.WR), vl, va, S['Op'], six(S['OR']), lo, ao, cur.float(), S['voc'][:, None], S['drv']]
        oc = torch.nan_to_num(torch.cat(clean+priv, 1), 0., 0., 0.).clamp(-1e3, 1e3)
        if not noise: return torch.nan_to_num(torch.cat(clean, 1), 0., 0., 0.).clamp(-1e3, 1e3), oc
        rn = lambda x, s: x+float(s)*torch.randn_like(x)
        Rn = K.LR@rodrigues(math.radians(nz['obj_deg'])*torch.randn(N, 3, device=dev)) if nz['obj_deg'] else K.LR
        own = [rn(q, nz['q']), rn(qd, nz['qd']), rn(vlw, nz['wv']), rn(vaw, nz['ww'])]; Lpn = rn(K.Lp, nz['obj_mm']*1e-3)   # the draws in their earlier order
        own += [A, offs, Lpn, six(Rn), rn(rerr, math.radians(nz['obj_deg']))/math.pi]
        refn = ref; wmm, wdg = nz.get('wrist_mm') or 0., nz.get('wrist_deg') or 0.
        if nz.get('ref_obj') or wmm or wdg:   # (12-23) Spec.observe's obs_noise.ref_obj / wrist_mm / wrist_deg: the actor's wrist-target / relation-error blocks from the estimates
            Lx, Wx = Lc, W
            if nz.get('ref_obj'): Lx = Lc.clone(); Lx[:, :3, :3] = Rn; Lx[:, :3, 3] = Lpn
            if wmm or wdg:
                E = torch.eye(4, device=dev).repeat(N, 1, 1); E[:, :3, :3] = rodrigues(math.radians(wdg)*torch.randn(N, 3, device=dev)); E[:, :3, 3] = wmm*1e-3*torch.randn(N, 3, device=dev); Wx = W@E
            refn = list(ref)
            for i, o in enumerate(T.off):
                k = (kb+o).clamp(max=T.T1); Wl = torch.linalg.solve(Wx, S['W0']@T.rW[g, k]); dL = torch.linalg.solve(Lx, T.r_L[g, k])
                refn[10*i+4:10*i+6] = [Wl[:, :3, 3], six(Wl[:, :3, :3])]; refn[10*i+8:10*i+10] = [dL[:, :3, 3], rotvec(dL[:, :3, :3])]
        noisy = refn+own
        return torch.nan_to_num(torch.cat(noisy, 1), 0., 0., 0.).clamp(-1e3, 1e3), oc

    def acc_term(self, S, Nx):
        """the acceleration-spike cost of one transition (Spec.reward's ra, before its weight; not masked at an episode's first step)"""
        T = self.T; R = T.R; acc = (Nx['Ov']-S['Ov'])/T.dtc; alp = (mv(Nx['OR'], Nx['Ow'])-mv(S['OR'], S['Ow']))/T.dtc
        ra = ((acc.norm(dim=-1)-R['acc_dead_a']).clamp(min=0.)/R['acc_a0'])**2+((alp.norm(dim=-1)-R['acc_dead_al']).clamp(min=0.)/R['acc_al0'])**2
        return ra.clamp(max=R['acc_cap']) if R['acc_cap'] > 0 else ra

    def tol(self, S, D):
        f = float(D['frac']); pt = torch.clamp(f*S['e0'][:, 0], min=float(D['min_mm'])*1e-3).clamp(max=float(D['pos_mm'])*1e-3)
        rt = torch.clamp(f*S['e0'][:, 1], min=math.radians(float(D['min_deg']))).clamp(max=math.radians(float(D['rot_deg']))); return pt, rt

    # ------------------------------------------------------------------ after the physics: S already holds the new physical state
    def post(self, S, rate, v3, ssc, ra_hat=None):
        """rate: the action-rate term of command(); v3: cube root of the contact-hull volume (cm); ssc: the contact-volume term's ramp (0..1);
        ra_hat: the acceleration-spike cost from the world model's head (None = from the velocities in S).
        Returns reward, done, success (= time-out), info; S is left as the state right before a reset."""
        T = self.T; R = T.R; g = S['g']; S['t'] = S['t']+1; c = S['t']; K = self.kin(S); Lp, LR = K.Lp, K.LR; dev = T.dev
        fin_ok = torch.stack([torch.isfinite(S[k_]).flatten(1).all(1) for k_ in PHYS], 1).all(1)
        Oz = S['Op'][:, 2]; fail = ((S['Op']-K.Wp).norm(dim=-1) > T.drop) | (Oz < T.zmin) | (Oz < .06) | (S['Ov'].norm(dim=-1) > 10) | (S['Ow'].norm(dim=-1) > 500) | ~fin_ok
        # cumulative roll, gated reference index
        S['roll'] = S['roll']+twz(S['LRp'], LR); S['LRp'] = LR
        x = torch.where(T.g_rot[g], torch.rad2deg(S['roll']), -(LR[:, :, 2]*Lp).sum(-1)*1e3-T.g_s0[g]); p = T.g_sgn[g]*x
        P0, P1 = T.gP[g, S['ph'].clamp(max=T.T1)], T.gP[g, (S['ph']+1).clamp(max=T.T1)]
        gr = ((T.g_hi[g]-(P1-p))/(T.g_hi[g]-T.g_lo[g])).clamp(0., 1.); gr = torch.where(P1 > P0, gr, torch.ones_like(gr))
        gD = torch.where(P1 > P0, ((P1-p)-T.g_lo[g])/(T.g_hi[g]-T.g_lo[g]), torch.zeros_like(gr))   # (12-22) the deficit (inhand_goal._gate_step, spec.rew.w_gate_x)
        if T.g_x is not None:   # (12-22) extra members: + the twist and sideways error to the frame asked next (inhand_goal._gate_step)
            k1 = (S['ph']+1).clamp(max=T.T1); Lr_ = T.r_L[g, k1]; er_ = torch.rad2deg((S['roll']-T.rroll[g, k1]).abs()); dv_ = Lp-Lr_[:, :3, 3]; zr_ = Lr_[:, :3, 2]
            es_ = (dv_-zr_*(dv_*zr_).sum(-1, keepdim=True)).norm(dim=-1)*1e3; a0, a1, m0, m1 = T.gx
            rx = torch.minimum(((a1-er_)/(a1-a0)).clamp(0., 1.), ((m1-es_)/(m1-m0)).clamp(0., 1.)); gr = torch.where(T.g_x[g], torch.minimum(gr, rx), gr)
            gD = torch.where(T.g_x[g], torch.maximum(gD, torch.maximum((er_-a0)/(a1-a0), (es_-m0)/(m1-m0))), gD)
        S['phf'] = S['phf']+gr; S['ph'] = S['phf'].floor().long(); S['g_rate'] = gr
        adv = (S['phf']-S['g_mph']) >= T.stall_frames; S['g_mph'] = torch.where(adv, S['phf'], S['g_mph']); S['g_mt'] = torch.where(adv, c, S['g_mt'])
        Tg = T.g_T[g]; cap = T.g_cap[g]; fin = S['ph'] >= Tg; stall = ~fin & ((c-S['g_mt']) >= T.stall_steps); late = ~fin & ~stall & (c >= cap)
        end = fin | stall | late; S['tf_T'] = torch.where(end, c, cap+1)
        # errors vs the reference frame of now and vs the final goal
        kk = S['ph'].clamp(max=T.T1); gL = T.r_L[g, kk]; gq = T.r_q[g, kk]; Wt = S['W0']@T.rW[g, kk]
        ep_w = (K.Wp-Wt[:, :3, 3]).norm(dim=-1); er_w = ang(K.WR, Wt[:, :3, :3]); ep_c = (Lp-gL[:, :3, 3]).norm(dim=-1); er_c = ang(LR, gL[:, :3, :3]); dq = S['qf']-gq
        fL = T.gL[g]; ep_f = (Lp-fL[:, :3, 3]).norm(dim=-1); er_f = torch.maximum(ang(LR, fL[:, :3, :3]), (S['roll']-T.rroll[g, -1]).abs())
        pt, rt = self.tol(S, T.A); near = (ep_f < pt) & (er_f < rt); S['run'] = torch.where(near, S['run']+1, torch.zeros_like(S['run'])); S['reached'] = S['reached'] | (S['run'] >= int(T.A['steps']))
        # reward (Spec.reward)
        ms = (dq**2).mean(1); kq = torch.exp(-ms/math.radians(R['s_q_deg'])**2)
        if R.get('q_wide_deg'): kq = .5*kq+.5*torch.exp(-ms/math.radians(R['q_wide_deg'])**2)
        ko = torch.exp(-.5*((ep_c*1e3/R['s_obj_mm'])**2+(torch.rad2deg(er_c)/R['s_obj_deg'])**2)); kw = torch.exp(-.5*((ep_w*1e3/R['s_w_mm'])**2+(torch.rad2deg(er_w)/R['s_w_deg'])**2))
        dqg = S['qf']-T.gq[g]; nr = max(1., R['fg_ramp_s']/T.dtc); gg = ((S['ph'].float()-(T.Kg[g].float()-nr))/nr).clamp(0., 1.); gg = gg*gg*(3.-2.*gg)
        epm, erd, rq = ep_f*1e3, torch.rad2deg(er_f), torch.rad2deg((dqg**2).mean(1).sqrt())
        kgp = gg*(.5*torch.exp(-.5*((epm/R['s_goal_mm'])**2+(erd/R['s_goal_deg'])**2))+.5*torch.exp(-.5*((epm/R['s_goal_wide_mm'])**2+(erd/R['s_goal_wide_deg'])**2)))
        kgq = gg*(.5*torch.exp(-.5*(rq/R['s_goal_q_deg'])**2)+.5*torch.exp(-.5*(rq/R['s_goal_q_wide_deg'])**2))
        kgi = gg*torch.sigmoid((R['in_mm']-epm)/R['in_tau_mm'])*torch.sigmoid((R['in_deg']-erd)/R['in_tau_deg']) if R['w_fg_in'] else torch.zeros_like(kgp)   # (12-22) the success zone (Spec.reward fg_in)
        if R['w_fg_in'] and R.get('in_wrist_mm', 0.) > 0: kgi = kgi*torch.sigmoid((R['in_wrist_mm']-ep_w*1e3)/R['in_tau_wrist_mm'])*torch.sigmoid((R['in_wrist_deg']-torch.rad2deg(er_w))/R['in_tau_wrist_deg'])   # (12-22) + the wrist part
        ea = ((-(LR[:, :, 2]*Lp).sum(-1))-(-(gL[:, :3, 2]*gL[:, :3, 3]).sum(-1))).abs()*1e3; ka = .5*(1.-ea/R['ax_lin_mm']).clamp(min=0.)+.5*torch.exp(-.5*(ea/R['ax_s_mm'])**2)
        dv = Lp-gL[:, :3, 3]; zr = gL[:, :3, 2]; esd = (dv-zr*(dv*zr).sum(-1, keepdim=True)).norm(dim=-1)*1e3; kd = .5*(1.-esd/R['side_lin_mm']).clamp(min=0.)+.5*torch.exp(-.5*(esd/R['side_s_mm'])**2)   # (12-20) sideways
        erl = torch.rad2deg((S['roll']-T.rroll[g, kk]).abs()); kr = .5*(1.-erl/R['roll_lin_deg']).clamp(min=0.)+.5*torch.exp(-.5*(erl/R['roll_s_deg'])**2)
        kt = torch.zeros_like(kq)
        if T.rtip is not None:   # (12-22) each finger's place on the pipette (Spec.reward obj_tip)
            Po = torch.einsum('nji,nkj->nki', LR, hand_pts(T.hk, S['qf'])[:, T.tip_i]-Lp[:, None]); et = (Po-T.rtip[g, kk]).norm(dim=-1).reshape(-1, 5, 2).mean(-1)*1e3
            kt = (.5*(1.-et/R['tipo_lin_mm']).clamp(min=0.)+.5*torch.exp(-.5*(et/R['tipo_s_mm'])**2)).mean(-1)
        rb = (S['reached'] & ~S['paid']).float(); S['paid'] = S['paid'] | S['reached']
        lin = S['Ov']; an_ = mv(S['OR'], S['Ow']); ok = ~S['vfresh']; acc = (lin-S['v_prev'])/T.dtc; alp = (an_-S['w_prev'])/T.dtc; S['v_prev'] = lin.clone(); S['w_prev'] = an_.clone(); S['vfresh'] = torch.zeros_like(S['vfresh'])
        ra = ((acc.norm(dim=-1)-R['acc_dead_a']).clamp(min=0.)/R['acc_a0'])**2+((alp.norm(dim=-1)-R['acc_dead_al']).clamp(min=0.)/R['acc_al0'])**2
        ra = (ra.clamp(max=R['acc_cap']) if R['acc_cap'] > 0 else ra)*ok.float()
        if ra_hat is not None: ra = ra_hat.clamp(min=0.)*ok.float()   # the model's own estimate of the expected cost (its mean velocities hide the spikes)
        rres = ((torch.rad2deg(S['a_cur'][:, 6:]*T.fsc)/R['s_res_deg'])**2).mean(1).clamp(max=R['res_cap'])
        rst = (((v3**3)/T.gV[g]).clamp(min=0.)**(1./3.)).clamp(max=1.)
        rgx = (gD-1.).clamp(0., R['gate_x_cap']) if R.get('w_gate_x') else torch.zeros_like(gr)   # (12-22) a closed gate: how far past the closing limit (Spec.reward gate_x)
        add = (R['w_q']*kq+R['w_obj']*ko+R['w_obj_ax']*ka+R['w_obj_roll']*kr+R['w_obj_side']*kd+R['w_obj_tip']*kt+R['w_wrist']*kw)*gr+R['w_fg_pose']*kgp+R['w_fg_q']*kgq+R['w_fg_in']*kgi+R['w_reach']*rb-R['w_rate']*rate-R['w_acc']*ra-R['w_res']*rres-R.get('w_gate_x', 0.)*rgx+T.w_stab*ssc*rst
        rew = torch.nan_to_num((add-T.term_fail*fail.float())*T.RS, 0., 0., 0.)
        endt = c >= S['tf_T']; success = endt & ~fail; done = fail | success
        SU = T.SU; pts, rts = self.tol(S, SU); okk = success & (ep_f < pts) & (er_f < rts) & (ep_w*1e3 < SU['wrist_mm']) & (torch.rad2deg(er_w) < SU['wrist_deg'])
        wt = dict(q=R['w_q']*kq*gr, obj=R['w_obj']*ko*gr, ax=R['w_obj_ax']*ka*gr, roll=R['w_obj_roll']*kr*gr, side=R['w_obj_side']*kd*gr, tip=R['w_obj_tip']*kt*gr, wrist=R['w_wrist']*kw*gr, fg_pose=R['w_fg_pose']*kgp, fg_q=R['w_fg_q']*kgq, fg_in=R['w_fg_in']*kgi, reach=R['w_reach']*rb, rate=-R['w_rate']*rate,
                  acc=-R['w_acc']*ra, res=-R['w_res']*rres, gate_x=-R.get('w_gate_x', 0.)*rgx, stab=T.w_stab*ssc*rst, fail=-T.term_fail*fail.float())
        info = dict(wt=wt, fail=fail, ok=okk, ok_pose=success & (ep_f < pts) & (er_f < rts), ep_f=ep_f, er_f=er_f, ep_w=ep_w, er_w=er_w, terms=dict(kq=kq, ko=ko, ka=ka, kr=kr, kd=kd, kt=kt, kw=kw, kgp=kgp, kgq=kgq, kgi=kgi, rb=rb, rate=rate, ra=ra, rres=rres, rst=rst, gr=gr, rgx=rgx))
        return rew, done, success, info

    # ------------------------------------------------------------------ world-model interface: features of (state, commands), targets, state advance
    def feat(self, S, K, ticks, cf, push, cur):
        """(N, NX): joints, pipette in the wrist frame + its velocities there, wrist twist, gravity direction, motor target errors of the two arm
        ticks and the fingers, the assist (scale, pose error to its target), the push wrench on the wrist, the randomisation context"""
        WR = K.WR; tw_ = (jac(K.Wp, K.an, K.ax)@S['qda'][..., None])[..., 0]; Gp, GR = self.voc_target(S); vs = S['voc'][:, None]
        X = [S['qa'], S['qda'], S['qf'], S['qdf'], K.Lp, six(K.LR), tmv(WR, S['Ov']), tmv(WR, mv(S['OR'], S['Ow'])), tmv(WR, tw_[:, :3]), tmv(WR, tw_[:, 3:]), WR[:, 2, :],
             ticks[:, 0]-S['qa'], ticks[:, -1]-S['qa'], cf-S['qf'], vs, vs*tmv(WR, Gp-S['Op']), vs*tmv(WR, rotvec(GR@S['OR'].transpose(1, 2))), tmv(WR, push[:, :3]), tmv(WR, push[:, 3:]), S['ctx'], cur.float()]
        return torch.cat(X, 1)

    def target(self, S, K, Nx):
        """(N, 66): the change of the physical state over one control step; Nx = the next physical state (dict of PHYS)"""
        Wp2, WR2, _, _ = fk(self.T, Nx['qa']); Lp2 = tmv(WR2, Nx['Op']-Wp2); LR2 = WR2.transpose(1, 2)@Nx['OR']
        return torch.cat([Nx['qa']-S['qa'], Nx['qda']-S['qda'], Nx['qf']-S['qf'], Nx['qdf']-S['qdf'], Lp2-K.Lp, rotvec(K.LR.transpose(1, 2)@LR2),
                          tmv(WR2, Nx['Ov'])-tmv(K.WR, S['Ov']), tmv(WR2, mv(Nx['OR'], Nx['Ow']))-tmv(K.WR, mv(S['OR'], S['Ow']))], 1)

    def advance(self, S, K, Y):
        """apply a (predicted) change Y to the physical part of S"""
        ov = tmv(K.WR, S['Ov'])+Y[:, 60:63]; ow = tmv(K.WR, mv(S['OR'], S['Ow']))+Y[:, 63:66]
        S['qa'] = S['qa']+Y[:, :7]; S['qda'] = S['qda']+Y[:, 7:14]; S['qf'] = S['qf']+Y[:, 14:34]; S['qdf'] = S['qdf']+Y[:, 34:54]
        Wp2, WR2, _, _ = fk(self.T, S['qa']); Lp2 = K.Lp+Y[:, 54:57]; LR2 = K.LR@rodrigues(Y[:, 57:60])
        S['Op'] = Wp2+mv(WR2, Lp2); S['OR'] = WR2@LR2; S['Ov'] = mv(WR2, ov); S['Ow'] = tmv(S['OR'], mv(WR2, ow))


NX = 7+7+20+20+3+6+3+3+3+3+3+7+7+20+1+3+3+3+3+78+21; NY = 66


def to_dev(T, dev):
    """a saved tables namespace on another device"""
    mvt = lambda x: x.to(dev) if torch.is_tensor(x) else x
    for k, v in list(vars(T).items()):
        if torch.is_tensor(v): setattr(T, k, v.to(dev))
        elif isinstance(v, list) and v and isinstance(v[0], tuple): setattr(T, k, [tuple(mvt(x) for x in t) for t in v])
        elif isinstance(v, list) and v and torch.is_tensor(v[0]): setattr(T, k, [x.to(dev) for x in v])
    T.dev = dev; return T
