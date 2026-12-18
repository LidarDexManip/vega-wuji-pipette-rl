"""(12-03, step 3 of the spectral-skill plan; user: "for step 3, we could possibly use AMP?" -> conditional AMP + latent consistency, trained
first as a small prototype on the local RTX 4080) Skill-conditioned low-level controller (LLC) hooks for tracker/train_tracker.py
(config "skill"), on top of tracker_env's time-free mode (clock frozen, incremental actions):

  starts   every episode starts from a settled in-hand state of skills/make_skill_starts.py (demo grip + demo fingers, pipette in the air)
  z        each world plays the z sequence of its start's demo clip: z_t = E(demo window starting at the clip frame f0 + t) of the frozen
           spectral-skill encoder (skills/spectral_skills.py, e.g. skills/runs/ss_v3); at the clip end, and with probability switch_hz x dt
           per step, it jumps to another clip's sequence (skill transitions). z is appended to the actor / critic observation (env.x_skill_z,
           read by vega_extras.obs_extra).
  style    conditional discriminator D(f(s), f(s'), z) (LSGAN + gradient penalty, as tracker/amp.py), f = fingers 20 | grip = wrist in the
           pipette frame: position 3, rotation 6 | gravity in the pipette frame 3; demo transitions = consecutive 50 Hz frames of the HELD-
           type segments (skills/data/segments.json) with a confident pipette pose, each with its own z. reward softplus(d) / softplus(1).
  consist  the encoder applied to the policy's own last H states (same 47-d anchor-frame state as the demos) must give back the z that
           was commanded at the window start: r = exp(-mean((zhat - z)^2) / sigma^2).
  object   (12-03, user: "I also want the pipette has the corresponding transformation from its starting moment after hands fingers doing the
           motion") from the clip anchor (episode start, or the step a world switches clip) the pipette must move as in the demo clip:
           world (r_obj): its displacement and long-axis direction change since the anchor = the demo's since the clip frame, mapped into
           the sim by the yaw that best aligns the two pipettes at the anchor; grip (r_grip): the wrist's axial / radial position in the
           pipette frame and the pipette axis in the wrist frame change as in the demo (the in-hand part the fingers make). Roll about the
           pipette axis is left out (unreliable demo roll). Gaussian kernels; only where both demo frames have a confident pipette pose.
Rewards enter the env reward as reward_scale x (w_style r_style + w_cons r_cons + w_obj r_obj + w_grip r_grip) (logged t_skill_*)."""
import json, math, sys
from pathlib import Path
import numpy as np, torch, torch.nn as nn

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import spectral_skills as SS

DEF = dict(model='skills/runs/ss_v3/model.pt', series='skills/data/skill_series.npz', segments='skills/data/segments.json', starts='skills/data/skill_starts.npz',
           w_style=2., w_cons=2., cons_sigma=.7, switch_hz=.2, w_obj=0., w_grip=0., obj_sigma=[.04, 20.], grip_sigma=[.02, 20.], held_labels=['lift', 'transport', 'reorient', 'regrasp', 'gait_step', 'hold', 'press'],
           disc=dict(hidden=[512, 256], lr=1e-4, gp=10., wd=1e-4, logit_reg=.05, updates=2, batch=4096, buffer=262144, demo_noise=.05, reward_max=1.5),
           scale_margin=.15)
SP1 = math.log1p(math.e)
r6 = lambda R: torch.cat([R[..., :, 0], R[..., :, 1]], -1)


class SkillLLC:
    def __init__(self, env, cfg):
        self.env = env; C = {**DEF, **cfg}; C['disc'] = {**DEF['disc'], **(cfg.get('disc') or {})}; self.cfg = C; dev = env.device; self.dev = dev
        P = lambda x: (Path(x) if Path(x).is_absolute() else ROOT/x)
        ck = torch.load(P(C['model']), map_location=dev, weights_only=False); A0 = ck['args'] if isinstance(ck['args'], dict) else vars(ck['args'])
        self.H = int(A0['H']); self.P_ = int(A0['P']); self.L = int(A0['L'])
        net = SS.SpectralSkill(self.P_, self.H, self.L, d=A0['d'], e=A0['e'], r=A0['r'], m_hid=json.loads(A0.get('m_hid', '[1024, 1024]'))).to(dev)
        net.load_state_dict(ck['net']); net.eval(); [p.requires_grad_(False) for p in net.parameters()]; self.E = net.E; self.d = int(A0['d'])
        self.mu, self.sd = ck['mu'].to(dev), ck['sd'].to(dev)
        # ---- demo series: z for every frame of the pipette clips (all speeds); conditional-AMP demo transitions
        S = np.load(P(C['series'])); info = json.loads(str(S['info'])); sp = [float(x) for x in info['speeds'].split(',')]; seg = json.loads(P(C['segments']).read_text())['segments']
        T = lambda k: torch.as_tensor(S[k], device=dev)
        self.q, self.wp, self.wR, self.op, self.oR, self.om = T('q').float(), T('wp').float(), T('wR').float(), T('op').float(), T('oR').float(), T('om').bool()
        st, ln = S['starts'], S['lens']; Ftot = len(self.q); self.Z = torch.zeros(Ftot, self.d, device=dev); zok = torch.zeros(Ftot, dtype=torch.bool, device=dev)
        held = torch.zeros(Ftot, dtype=torch.bool, device=dev); hl = set(C['held_labels'])
        for j in range(len(ln)):
            if S['kind'][j] not in ('pickup', 'rotate', 'vertical'): continue
            s0, n = int(st[j]), int(ln[j]); k = torch.arange(s0, s0+n-self.H+1, device=dev)
            for i in range(0, len(k), 8192): self.Z[k[i:i+8192]] = self._enc_demo(k[i:i+8192])
            zok[k] = True
            piece = info['pieces'][j//len(sp)]; t0 = piece['span_s'][0]; tt = t0+np.arange(n)*info['dt']*float(S['speed'][j])
            hm = np.zeros(n, bool)
            for r in seg:
                if r['take'] == S['take'][j] and r['label'] in hl: hm |= (tt >= r['t0']) & (tt < r['t1'])
            held[s0:s0+n] = torch.as_tensor(hm, device=dev)
        self.zok = zok
        a = torch.arange(Ftot-1, device=dev); same = torch.zeros(Ftot-1, dtype=torch.bool, device=dev)
        for j in range(len(ln)): same[int(st[j]):int(st[j])+int(ln[j])-1] = True
        dm = same & zok[a] & held[a] & held[a+1] & self.om[a] & self.om[a+1]; ia = a[dm]
        fa, fb = self._feat_demo(ia), self._feat_demo(ia+1)
        self.fmu = torch.cat([fa, fb]).mean(0); self.fsd = torch.cat([fa, fb]).std(0).clamp(min=1e-3)
        self.demo = torch.cat([self._fn(fa), self._fn(fb), self.Z[ia]], 1)
        # ---- start bank -> the env's time-free RSI (all episodes) and the z clip each start plays
        B = np.load(P(C['starts'])); self.bq = torch.as_tensor(B['qpos'], dtype=torch.float32, device=dev); cmd = torch.as_tensor(B['cmd'], dtype=torch.float32, device=dev)
        self.bf0 = torch.as_tensor(st[B['seq']]+B['frame'], device=dev).long(); self.bend = torch.as_tensor(st[B['seq']]+ln[B['seq']]-self.H, device=dev).long()
        assert bool(zok[self.bf0].all()), 'start frames without z'
        r0 = cmd-env.tf_cmd0[None]; self._sideonly(r0)
        need = r0.abs().amax(0)+float(C['scale_margin']); act = torch.as_tensor([n.startswith(('R_arm', 'r_')) for n in env.action_names], device=dev)
        old = env.scale.clone(); env.scale[act] = torch.maximum(env.scale[act], need[act]); self.r0 = r0
        self.scale_info = {n: round(float(env.scale[i]), 3) for i, n in enumerate(env.action_names) if act[i] and float(env.scale[i]) > float(old[i])+1e-6}
        N = env.num_envs; self.ptr = torch.zeros(N, dtype=torch.long, device=dev); self.pend = torch.zeros(N, dtype=torch.long, device=dev)
        self.zc = torch.zeros(N, self.d, device=dev); env.x_skill_z = self.zc
        self.hS = {k: torch.zeros(N, self.H, *s, device=dev) for k, s in (('q', (20,)), ('wp', (3,)), ('wR', (3, 3)), ('op', (3,)), ('oR', (3, 3)))}
        self.hZ = torch.zeros(N, self.H, self.d, device=dev); self.cnt = torch.zeros(N, dtype=torch.long, device=dev)
        self.fa = torch.zeros(N, dtype=torch.long, device=dev); self.anc_need = torch.ones(N, dtype=torch.bool, device=dev)
        self.aOp = torch.zeros(N, 3, device=dev); self.aOR = torch.eye(3, device=dev).repeat(N, 1, 1); self.agp = torch.zeros(N, 3, device=dev); self.agR = torch.eye(3, device=dev).repeat(N, 1, 1)
        self.Rpsi = torch.eye(3, device=dev).repeat(N, 1, 1)
        self.prev = None; self.zprev = self.zc.clone(); self.gen = torch.Generator(device=dev); self.gen.manual_seed(int(env.cfg.get('seed', 0)) if isinstance(env.cfg, dict) else 0)
        acts = env.action_names; self.fq = torch.as_tensor([int(env.aq[acts.index(n)]) for n in acts if n.startswith('r_')], device=dev)
        # ---- discriminator
        D = C['disc']; F = self.demo.shape[1]; L_ = []; i_ = F
        for h in D['hidden']: L_ += [nn.Linear(i_, h), nn.ReLU()]; i_ = h
        self.out = nn.Linear(i_, 1); self.D = nn.Sequential(*L_, self.out).to(dev)
        self.opt = torch.optim.Adam([{'params': [p for p in self.D.parameters() if p is not self.out.weight and p is not self.out.bias], 'weight_decay': float(D['wd'])},
                                     {'params': [self.out.weight, self.out.bias]}], lr=float(D['lr']))
        self.buf = torch.zeros(int(D['buffer']), F, device=dev); self.n = 0; self.bp = 0; self.st = {}
        # ---- hook the env's resets (time-free RSI from the bank, z clip per world)
        env.tf_rsi = {'k': torch.zeros(1, dtype=torch.long, device=dev), 'q': self.bq, 'r0': r0, 'frac': 1.}
        self._orig_apply = env._tf_apply; env._tf_apply = self._tf_apply
        self._tf_apply(torch.arange(N, device=dev)); env._launch(env.g_kin); self.after_step(); env.obs = env._observe()
        self.summary = {'encoder': str(P(C['model'])), 'H': self.H, 'd': self.d, 'demo_transitions': int(len(self.demo)), 'start_states': int(len(self.bq)),
                        'disc_input': int(F), 'scale_raised': self.scale_info}

    # ------------------------------------------------------------------ features
    def _rel(self, q, wp, wR, op, oR):
        """(n, H, ...) raw states -> (n, H, 47) in the frame of the window's first state (as spectral_skills.Windows.build)"""
        zax = wR[:, 0, :, 2]; yaw = torch.atan2(zax[:, 1], zax[:, 0]); c, s = torch.cos(yaw), torch.sin(yaw); n = len(q)
        Ry = torch.zeros(n, 3, 3, device=self.dev); Ry[:, 0, 0] = c; Ry[:, 0, 1] = -s; Ry[:, 1, 0] = s; Ry[:, 1, 1] = c; Ry[:, 2, 2] = 1.
        RyT = Ry.transpose(1, 2)[:, None]; o = wp[:, :1]
        gp = (oR.transpose(-1, -2)@(wp-op)[..., None])[..., 0]; gR = oR.transpose(-1, -2)@wR
        return torch.cat([q, (RyT@(wp-o)[..., None])[..., 0], r6(RyT@wR), (RyT@(op-o)[..., None])[..., 0], r6(RyT@oR), gp, r6(gR)], -1)

    def _encode(self, x, m):
        xn = (x-self.mu)/self.sd; xn[..., SS.OBJ] = torch.where(m[..., None], xn[..., SS.OBJ], torch.zeros_like(xn[..., SS.OBJ]))
        return self.E(torch.cat([xn, m[..., None].float()], -1).flatten(1))

    @torch.no_grad()
    def _enc_demo(self, k):
        ix = k[:, None]+torch.arange(self.H, device=self.dev)[None]
        x = self._rel(self.q[ix], self.wp[ix], self.wR[ix], self.op[ix], self.oR[ix]); m = self.om[ix]
        x[..., SS.OBJ] = torch.where(m[..., None], x[..., SS.OBJ], torch.zeros_like(x[..., SS.OBJ])); return self._encode(x, m)

    @staticmethod
    def _f(q, wp, wR, op, oR):
        gp = (oR.transpose(-1, -2)@(wp-op)[..., None])[..., 0]; gR = oR.transpose(-1, -2)@wR; gz = oR[..., 2, :]   # world up in the pipette frame
        return torch.cat([q, gp, r6(gR), gz], -1)

    def _feat_demo(self, i): return self._f(self.q[i], self.wp[i], self.wR[i], self.op[i], self.oR[i])

    def _fn(self, f): return ((f-self.fmu)/self.fsd).clamp(-10., 10.)

    def _sim(self):
        e = self.env; W, O = e._poses('right'); return e.qpos[:, self.fq], W[:, :3, 3], W[:, :3, :3], O[:, :3, 3], O[:, :3, :3]

    def _anchor(self, w, fa, cur):
        """clip anchor for worlds w: demo frame fa, the current sim pipette / grip pose, and the yaw mapping demo world -> sim world"""
        q_, wp_, wR_, op_, oR_ = (c_[w] for c_ in cur); self.fa[w] = fa; self.aOp[w] = op_; self.aOR[w] = oR_
        self.agp[w] = (oR_.transpose(-1, -2)@(wp_-op_)[..., None])[..., 0]; self.agR[w] = oR_.transpose(-1, -2)@wR_
        M = oR_@self.oR[fa].transpose(-1, -2); psi = torch.atan2(M[:, 1, 0]-M[:, 0, 1], M[:, 0, 0]+M[:, 1, 1]); c, s_ = torch.cos(psi), torch.sin(psi)
        R = torch.zeros(len(w), 3, 3, device=self.dev); R[:, 0, 0] = c; R[:, 0, 1] = -s_; R[:, 1, 0] = s_; R[:, 1, 1] = c; R[:, 2, 2] = 1.; self.Rpsi[w] = R
        self.anc_need[w] = False

    @staticmethod
    def _ang(R):   # rotation angle (rad) of (n, 3, 3)
        return torch.arccos(((R.diagonal(dim1=-2, dim2=-1).sum(-1)-1)/2).clamp(-1, 1))

    def _track(self, cur):
        """object / grip tracking rewards of the state cur (= demo frame ptr + 1) vs the clip anchor"""
        q_, wp_, wR_, op_, oR_ = cur; f = self.ptr+1; fa = self.fa
        ok = ~self.anc_need & self.om[f] & self.om[fa]
        dpd = (self.Rpsi@(self.op[f]-self.op[fa])[..., None])[..., 0]; dRd = self.Rpsi@self.oR[f]@self.oR[fa].transpose(-1, -2)@self.Rpsi.transpose(-1, -2)
        # roll about the pipette's own axis is not used (the demo roll is unreliable, worst on the rotate takes: hook test 38-49 %, rotate 4 none)
        ep = (op_-self.aOp-dpd).norm(dim=-1); ax_t = (dRd@self.aOR[..., :, 2:3])[..., 0]   # target long axis = the demo's axis change applied to the anchor axis
        er = torch.arccos((oR_[..., :, 2]*ax_t).sum(-1).clamp(-1, 1))
        gd = lambda i: (self.oR[i].transpose(-1, -2)@(self.wp[i]-self.op[i])[..., None])[..., 0]; ud = lambda i: (self.wR[i].transpose(-1, -2)@self.oR[i][..., :, 2:3])[..., 0]
        gs = (oR_.transpose(-1, -2)@(wp_-op_)[..., None])[..., 0]; us = (wR_.transpose(-1, -2)@oR_[..., :, 2:3])[..., 0]   # pipette axis in the wrist frame
        ga = self.agp; ua = (self.agR.transpose(-1, -2)@torch.tensor([0., 0., 1.], device=self.dev).expand(len(ga), 3)[..., None])[..., 0]   # anchor: wrist-in-pipette rot^T e_z
        g0, g1 = gd(fa), gd(f); dax = (gs[:, 2]-ga[:, 2])-(g1[:, 2]-g0[:, 2]); drad = (gs[:, :2].norm(dim=-1)-ga[:, :2].norm(dim=-1))-(g1[:, :2].norm(dim=-1)-g0[:, :2].norm(dim=-1))
        eg = torch.sqrt(dax**2+drad**2); egr = ((us-ua)-(ud(f)-ud(fa))).norm(dim=-1)   # chord ~ angle (rad) for small changes
        so, sg = self.cfg['obj_sigma'], self.cfg['grip_sigma']
        ro = torch.exp(-(ep/float(so[0]))**2-(er/math.radians(float(so[1])))**2); rg = torch.exp(-(eg/float(sg[0]))**2-(egr/math.radians(float(sg[1])))**2)
        z_ = torch.zeros_like(ro); ro, rg = torch.where(ok, ro, z_), torch.where(ok, rg, z_)
        for k_, v in (('nt', ok.sum()), ('ro', ro.sum()), ('rg', rg.sum()), ('ep', (ep*ok).sum()), ('er', (er*ok).sum()), ('eg', (eg*ok).sum()), ('egr', (egr*ok).sum())):
            self.st[k_] = self.st.get(k_, 0.)+float(v)
        return ro, rg, ok

    def _sideonly(self, r0):
        side = torch.as_tensor([n.startswith(('R_arm', 'r_')) for n in self.env.action_names], device=r0.device); r0[:, ~side] = 0.

    # ------------------------------------------------------------------ env hooks
    def _tf_apply(self, ids, j=None):
        e = self.env; e.tf_base[ids] = e.tf_cmd0; e.tf_racc[ids] = 0.
        if not len(ids): return
        if j is None: j = torch.randint(len(self.bq), (len(ids),), device=self.dev, generator=self.gen)   # (12-03) j given: chosen start states (recording)
        r0 = torch.maximum(torch.minimum(self.r0[j], e.scale), -e.scale)
        e.qpos[ids] = self.bq[j]; e.qvel[ids] = 0.; cmd = e.tf_base[ids]+r0; e.ctrl[ids] = cmd.clamp(e.lo, e.hi)
        e.x_af[ids] = r0; e.prev[ids] = r0; e.prev2[ids] = r0; e.res[ids] = r0; e.tf_racc[ids] = r0; e.prev_a[ids] = 0.
        e.x_rlast[ids] = r0; e.x_rprev[ids] = r0; ca = e.ctrl[ids][:, e.x_arm]; e.x_prev_arm[ids] = ca; e.x_tick[ids] = ca; e.x_tickq[ids] = ca
        if getattr(e, 'x_q1', None) is not None:
            e.x_q1[ids] = e.qpos[ids][:, e.aq]; e.x_q2[ids] = e.x_q1[ids]
            if getattr(e, 'x_q3', None) is not None: e.x_q3[ids] = e.x_q1[ids]
        L = getattr(e, 'x_lag', None)
        if L is not None: L['buf'][:, ids] = ca[None]; L['y'][ids] = ca
        self.ptr[ids] = self.bf0[j]; self.pend[ids] = self.bend[j]; self.zc[ids] = self.Z[self.bf0[j]]; self.cnt[ids] = 0
        self.fa[ids] = self.bf0[j]; self.anc_need[ids] = True

    @torch.no_grad()
    def step_reward(self):
        """in the env's reward hook (state s_t just stepped, before resets): (style reward, consistency reward, consistency valid mask)"""
        cur = self._sim(); fc = self._f(*cur); N = self.env.num_envs
        if self.prev is None: self.prev = fc
        x = torch.cat([self._fn(self.prev), self._fn(fc), self.zprev], 1)
        m = len(x); i = (torch.arange(m, device=self.dev)+self.bp) % len(self.buf); self.buf[i] = x; self.bp = int((self.bp+m) % len(self.buf)); self.n = min(self.n+m, len(self.buf))
        d = self.D(x).squeeze(-1); rs = (nn.functional.softplus(d)/SP1).clamp(max=float(self.cfg['disc']['reward_max']))
        # consistency: window = the last H-1 pushed states + s_t, anchored at the oldest of them; target = the z commanded there
        ok = self.cnt >= self.H-1; rc = torch.zeros(N, device=self.dev)
        if bool(ok.any()):
            w = ok.nonzero().squeeze(-1); H = self.H; idx = (self.cnt[w, None]-(H-1)+torch.arange(H-1, device=self.dev)[None]) % H
            parts = []
            for k_, c_ in zip(('q', 'wp', 'wR', 'op', 'oR'), cur):
                h_ = self.hS[k_][w[:, None], idx]; parts.append(torch.cat([h_, c_[w][:, None]], 1))
            zh = self._encode(self._rel(*parts), torch.ones(len(w), H, dtype=torch.bool, device=self.dev))
            zt = self.hZ[w, idx[:, 0]]; rc[w] = torch.exp(-((zh-zt)**2).mean(-1)/float(self.cfg['cons_sigma'])**2)
        for k_, v in (('n', N), ('d', d.sum()), ('rs', rs.sum()), ('rc', rc.sum()), ('nc', ok.sum())): self.st[k_] = self.st.get(k_, 0.)+float(v)
        ro, rg, okt = self._track(cur)
        # advance every world's z clip (resets overwrite it in _tf_apply)
        self.ptr += 1; sw = (self.ptr > self.pend) | (torch.rand(N, device=self.dev, generator=self.gen) < float(self.cfg['switch_hz'])*.02)
        if bool(sw.any()):
            j = torch.randint(len(self.bf0), (int(sw.sum()),), device=self.dev, generator=self.gen); self.ptr[sw] = self.bf0[j]; self.pend[sw] = self.bend[j]
            self._anchor(sw.nonzero().squeeze(-1), self.bf0[j], cur)   # the new clip is tracked from here (s_t <-> its first frame)
            self.st['switch'] = self.st.get('switch', 0.)+float(sw.sum())
        self.zc[:] = self.Z[self.ptr]
        return rs, rc, ok, ro, rg, okt

    @torch.no_grad()
    def after_step(self):
        """after the env's resets: push the current state (s_t, or s_0 of a reset world) and the z it observes"""
        cur = self._sim(); H = self.H; pos = self.cnt % H; ar = torch.arange(self.env.num_envs, device=self.dev)
        for k_, c_ in zip(('q', 'wp', 'wR', 'op', 'oR'), cur): self.hS[k_][ar, pos] = c_
        self.hZ[ar, pos] = self.zc; self.cnt += 1; self.prev = self._f(*cur); self.zprev = self.zc.clone()
        if bool(self.anc_need.any()): w = self.anc_need.nonzero().squeeze(-1); self._anchor(w, self.fa[w], cur)

    def update(self):
        Dc = self.cfg['disc']; B = int(Dc['batch'])
        if self.n < B: return {}
        acc = {'skd_loss': 0., 'skd_gp': 0., 'skd_d_demo': 0., 'skd_d_agent': 0.}; U = int(Dc['updates'])
        for _ in range(U):
            xa = self.buf[torch.randint(self.n, (B,), device=self.dev)]; xd = self.demo[torch.randint(len(self.demo), (B,), device=self.dev)]
            if Dc['demo_noise']: xd = xd+float(Dc['demo_noise'])*torch.randn_like(xd)
            xd = xd.clone().requires_grad_(True); dd, da = self.D(xd).squeeze(-1), self.D(xa).squeeze(-1)
            g = torch.autograd.grad(dd.sum(), xd, create_graph=True)[0]; gp = g.pow(2).sum(1).mean()
            loss = ((dd-1.)**2).mean()+((da+1.)**2).mean()+.5*float(Dc['gp'])*gp+float(Dc['logit_reg'])*self.out.weight.pow(2).sum()
            self.opt.zero_grad(); loss.backward(); self.opt.step()
            for k, v in (('skd_loss', loss), ('skd_gp', gp), ('skd_d_demo', dd.mean()), ('skd_d_agent', da.mean())): acc[k] += float(v.detach())/U
        n = max(self.st.get('n', 0.), 1.); nc = max(self.st.get('nc', 0.), 1.)
        acc.update({'skill_style_r': self.st.get('rs', 0.)/n, 'skill_d': self.st.get('d', 0.)/n, 'skill_cons_r': self.st.get('rc', 0.)/nc, 'skill_cons_valid': nc/n,
                    'skill_switch_per_step': self.st.get('switch', 0.)/n})
        nt = max(self.st.get('nt', 0.), 1.)
        acc.update({'skill_obj_r': self.st.get('ro', 0.)/nt, 'skill_grip_r': self.st.get('rg', 0.)/nt, 'skill_track_valid': nt/n, 'skill_obj_err_mm': 1e3*self.st.get('ep', 0.)/nt,
                    'skill_obj_err_deg': math.degrees(self.st.get('er', 0.)/nt), 'skill_grip_err_mm': 1e3*self.st.get('eg', 0.)/nt, 'skill_grip_err_deg': math.degrees(self.st.get('egr', 0.)/nt)}); self.st = {}
        return acc

    def state_dict(self): return {'D': self.D.state_dict(), 'opt': self.opt.state_dict(), 'fmu': self.fmu, 'fsd': self.fsd}

    def load_state_dict(self, s): self.D.load_state_dict(s['D']); self.opt.load_state_dict(s['opt'])
