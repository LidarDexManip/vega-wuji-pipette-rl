"""(12-05, user: "set the hand pose at this basic holding position (you can slightly optimize the grip based on the part of the pipette it is
gripping) when you initialize the grip at the different part of the pipette"; then: "make sure after you optimize, all fingertip link and
palm link has a contact with the pipette body at least" and "not just having the hand on the top of the pipette, but other parts (lower
part, different yaw orientation, flipped), but make sure the pipette is going through the hollow part between palm the all fingers")

Fit the pipette into a basic holding hand pose (the user's CSV: model_joint l_* -> the relabelled scene's r_*, angle_rad; 20 finger joints).

Grip = (part, roll, flip): part = pipette z (barrel axis) at the fist centre, roll = azimuth of the wrist about the pipette axis in the
pipette frame (make_skill_starts.py definition; the pipette's yaw about its own long axis), flip = pipette reversed in the hand (tip to the
thumb side). Placement: the base relation (basic pose, pipette in the fist, from v15m's relation) slid along the axis to the part, flipped
about the fist point, turned about its barrel axis to the roll. Then one least-squares fit of
   x = [2 shifts across the axis, 2 tilts about the fist point, 20 finger joint offsets from the basic pose]
   residuals: palm + the 5 distal links touch the pipette body (signed distance -> -0.3 mm, 1 / mm), no other hand link deeper than 0.2 mm in the
   pipette (3 / mm), finger offsets small (flex sigma 0.2 rad, spread 0.1 rad, weight 0.3), shift / 6 mm, tilt / 10 deg (weight 0.3).
Check (`caged`, also a residual on the palm + distal nearest points): the contacts (all links within 1 mm) seen from the barrel axis at the fist leave no free gap > 150 deg
around it, i.e. the pipette runs through the hollow between the palm and the fingers and cannot leave sideways.
Pipette geoms = those with explicit hand <pair>s in the scene (right_object_18..39; the furn_* / shaft_* copies never touch the hand).
Fingers: start qpos = the fit, command = fit + squeeze (largest joint step) along minus the gradient of each distal link's distance to the
pipette over that finger's joints (thumb: all 4; others: MCP flex / PIP / DIP), i.e. every fingertip presses into the pipette."""
import csv
import numpy as np, mujoco
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation as Rot

BARREL = np.array([-.0077, 0., 0.])   # pipette frame: the barrel axis is the line BARREL + t z
FIST = ('middle_finger_middle', 'ring_finger_middle', 'pinky_middle', 'middle_finger_proximal', 'ring_finger_proximal', 'pinky_proximal')
TIPS = ('thumb_distal', 'index_finger_distal', 'middle_finger_distal', 'ring_finger_distal', 'pinky_distal')
FINGERS = ('thumb', 'index', 'middle', 'ring', 'pinky')


def load_pose(path, scene_finger_joints):
    """CSV rows (model_joint, angle_rad) -> vector in the scene finger order; l_* in the CSV = the relabelled scene's r_*"""
    rows = {r['model_joint'].replace('l_', 'r_', 1): float(r['angle_rad']) for r in csv.DictReader(open(path))}
    missing = [n for n in scene_finger_joints if n not in rows]; assert not missing, ('hand pose CSV lacks', missing)
    return np.array([rows[n] for n in scene_finger_joints])


def rotz(a):
    c, s = np.cos(a), np.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])


class HandFit:
    def __init__(self, m, d, fin_qadr, fin_names, base, squeeze=.15, sig_flex=.2, sig_abd=.1, w_reg=.3, max_gap=150., pen_tol=.2,
                 w_vol=0., vol_ref=30., vol_margin=1.):
        # (12-09, user: "bring the contact volume ideas, where to maximize the volume of the polyhedron composed by all the contact points while
        # still keeping the csv pose file and each fingertip should have a contact with pipette requirements") w_vol > 0 adds the residual
        # w_vol (1 - V / vol_ref)_+ , V = contact_volume() in cm^3; every other residual (touch, CSV-pose prior, penetration, cage) unchanged
        self.w_vol, self.vol_ref, self.vol_margin = float(w_vol), float(vol_ref), float(vol_margin)
        # (12-09, user picked "opposite the index, thumb keeps its own height") w_opp > 0: the thumb's contact point is pulled round the barrel
        # to the contour point opposite the index contact (seen down the pipette axis; residual = w_opp x arc length in mm), its height along
        # the pipette held at the fit's starting value (0.5 w_opp per mm)
        self.w_opp, self._opp_z, self.opp_hold_z = 0., None, True   # opp_hold_z False (12-10): no height term, the volume term places the thumb
        self.m, self.d, self.fa, self.base, self.squeeze = m, d, np.asarray(fin_qadr), np.asarray(base, float), squeeze
        self.wb, self.ob = m.body('right_wrist').id, m.body('right_object').id; self.oq = int(m.jnt_qposadr[m.body('right_object').jntadr[0]])
        jid = [m.jnt_qposadr.tolist().index(a) for a in self.fa]; self.lo, self.hi = m.jnt_range[jid, 0], m.jnt_range[jid, 1]
        # (12-09, glove hand: several collision geoms per link) one entry per hand LINK: self.hand = its first collision geom (the representative,
        # = the only one in the bare scenes), self.hgeoms = all of its geoms; distances / self pairs take the min over a link's geoms
        hall = [k for k in range(m.ngeom) if (m.geom(k).name or '').startswith('collision_hand_right')]; by = {}
        for k in hall: by.setdefault(int(m.geom_bodyid[k]), []).append(k)
        self.hgeoms = list(by.values()); self.hand = [g[0] for g in self.hgeoms]
        bn = [m.body(m.geom_bodyid[k]).name for k in self.hand]
        self.palm = next(i for i, k in enumerate(self.hand) if m.geom_bodyid[k] == self.wb)
        self.tips = [bn.index('right_'+t) for t in TIPS]; self.must = [self.palm]+self.tips; self.other = [i for i in range(len(self.hand)) if i not in self.must]
        self.link = ['palm' if i == self.palm else bn[i].replace('right_', '') for i in range(len(self.hand))]
        # the pipette geoms the hand really collides with: explicit <pair>s in the scene (right_object_18..39 + the plunger's 47 / 48);
        # bitmask fallback. The plunger rides on the pc_* joints, put on the pipette pose in set().
        self.pip_bodies = {self.ob}|{m.body(n).id for n in ('plunger_carrier', 'pipette_plunger') if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) >= 0}
        hs = set(hall); pr = {int(b) for a, b in zip(m.pair_geom1, m.pair_geom2) if a in hs and m.geom_bodyid[b] in self.pip_bodies} | \
                                {int(a) for a, b in zip(m.pair_geom1, m.pair_geom2) if b in hs and m.geom_bodyid[a] in self.pip_bodies}
        h0 = self.hand[0]
        self.pip = sorted(pr) if pr else [k for k in range(m.ngeom) if m.geom_bodyid[k] == self.ob and ((m.geom_contype[k] & m.geom_conaffinity[h0]) or (m.geom_contype[h0] & m.geom_conaffinity[k]))]
        self.pc = int(m.jnt_qposadr[m.joint('pc_x').id]) if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, 'pc_x') >= 0 else None
        self.tip_excl = set()   # (12-10) pipette geoms that do not count for the distal links' touch (set_tip_excl); empty = every pipette geom counts
        # hand self-collision pairs (thumb / finger proximal + middle links of different fingers): kept apart in the fit
        ix = {k: i for i, g in enumerate(self.hgeoms) for k in g}; sp = {}
        for a, b in zip(m.pair_geom1, m.pair_geom2):
            if a in hs and b in hs and ix[int(a)] != ix[int(b)]: sp.setdefault((ix[int(a)], ix[int(b)]), []).append((int(a), int(b)))
        self.self_pairs = list(sp); self.self_geom_pairs = list(sp.values())
        # every hand link -> its finger (press directions keep that finger's touching links where they are)
        self.finger_of = [next((f for f in FINGERS if self.link[i].startswith(f)), 'palm') for i in range(len(self.hand))]
        self.abd = np.array(['abd' in n for n in fin_names]); self.sig = np.where(self.abd, sig_abd, sig_flex); self.w_reg = w_reg
        self.thumb = np.array([n.startswith('r_thumb') for n in fin_names]); self.sig0 = self.sig.copy()
        # joints that press each distal link onto the pipette (the command): thumb all 4, the others MCP flex / PIP / DIP (spread kept)
        self.press = [[fin_names.index(n) for n in fin_names if n.startswith('r_thumb')]]
        for f in FINGERS[1:]:
            p = 'r_%s_finger_' % f if f != 'pinky' else 'r_pinky_'; self.press.append([fin_names.index(p+k) for k in ('mcp_flex', 'pip', 'dip')])
        self.ft = np.zeros(6); self.q = None; self.c = None; self.max_gap = max_gap; self.pen_tol = pen_tol
        self.shift_max, self.tilt_max = .015, np.radians(25)   # fit bounds of the cross-axis shift / tilt (12-06 goal fits: tighter)

    def set_thumb(self, mult=1., fmult=1.):
        """(12-09, user: "the thumb can slide right a little bit ... reduce the thumb weight to stick to the csv nominal pose") the thumb joints'
        CSV-prior sigma x mult (their pull towards the CSV pose / mult); (12-10) the index / middle / ring / little sigma x fmult (< 1 = held
        closer to the CSV pose)"""
        self.sig = self.sig0*np.where(self.thumb, float(mult), float(fmult))

    # -- geometry -------------------------------------------------------------------------------------------------------------------
    def T(self, b):
        d = self.d; T = np.eye(4); T[:3, :3] = d.xmat[b].reshape(3, 3); T[:3, 3] = d.xpos[b]; return T

    def set(self, qf, L):
        m, d = self.m, self.d; q = self.q.copy(); q[self.fa] = qf; d.qpos[:] = q; mujoco.mj_kinematics(m, d); O = self.T(self.wb)@L
        d.qpos[self.oq:self.oq+3] = O[:3, 3]; qt = np.zeros(4); mujoco.mju_mat2Quat(qt, O[:3, :3].reshape(-1)); d.qpos[self.oq+3:self.oq+7] = qt
        if self.pc is not None:
            from scipy.spatial.transform import Rotation as R_; d.qpos[self.pc:self.pc+3] = O[:3, 3]; d.qpos[self.pc+3:self.pc+6] = R_.from_matrix(O[:3, :3]).as_euler('XYZ')
        mujoco.mj_kinematics(m, d)

    def self_dists(self):
        """signed distance (m) of each hand self-collision pair (capped at 10 mm)"""
        m, d = self.m, self.d; out = np.full(len(self.self_pairs), .01)
        for n, gp in enumerate(self.self_geom_pairs):
            for a, b in gp:
                if np.linalg.norm(d.geom_xpos[a]-d.geom_xpos[b]) > m.geom_rbound[a]+m.geom_rbound[b]+.01: continue
                out[n] = min(out[n], mujoco.mj_geomDistance(m, d, a, b, .01, self.ft))
        return out

    def dists(self, points=False):
        """signed distance (m) of every hand collision geom to the pipette body (capped at 30 mm, the palm / distal links at 150 mm so that
        they keep a gradient when far); optionally the nearest points (world, hand side then pipette side)"""
        m, d = self.m, self.d; cap = np.where(np.isin(np.arange(len(self.hand)), self.must), .15, .03); out = cap.copy(); P = np.zeros((len(self.hand), 6)) if points else None
        tips = set(self.tips) if self.tip_excl else ()   # (12-10) the distal links: distance / nearest point to the pipette WITHOUT the tip_excl geoms
        for i, hg in enumerate(self.hgeoms):
            for h in hg:
                for p in self.pip:
                    if i in tips and p in self.tip_excl: continue
                    if np.linalg.norm(d.geom_xpos[h]-d.geom_xpos[p]) > m.geom_rbound[h]+m.geom_rbound[p]+cap[i]: continue
                    v = mujoco.mj_geomDistance(m, d, h, p, cap[i], self.ft)
                    if v < out[i]:
                        out[i] = v
                        if points: P[i] = self.ft
        return (out, P) if points else out

    def set_tip_excl(self, names):
        """(12-10, user: "when we ask all fingertips to make contact with the pipette, we mean ... they can contact with the hook, but they should
        also every finger tip in contact with the body or the plunger of the pipette, not including the hook") these pipette geoms (the hook) do
        not count for the 5 distal links' touch: dists() measures the distal links to the rest of the pipette only; a distal link pushed INTO
        one of them is still penetration (tip_excl_dists, in resid and the fit's 'deep')"""
        m = self.m; self.tip_excl = {m.geom(n).id for n in names if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n) >= 0} & set(self.pip)
        return self.tip_excl

    def tip_excl_dists(self, cap=.01):
        """signed distance (m) of each of the 5 distal links to the tip_excl geoms (capped at 10 mm)"""
        m, d = self.m, self.d; out = np.full(len(self.tips), cap); ft = np.zeros(6)
        for n, i in enumerate(self.tips):
            for h in self.hgeoms[i]:
                for p in self.tip_excl:
                    if np.linalg.norm(d.geom_xpos[h]-d.geom_xpos[p]) > m.geom_rbound[h]+m.geom_rbound[p]+cap: continue
                    out[n] = min(out[n], mujoco.mj_geomDistance(m, d, h, p, cap, ft))
        return out

    def use_arm(self, q):
        """the full qpos whose arm sets the wrist (only the relative geometry matters); computes the fist centre in the wrist frame"""
        self.q = np.array(q, float).copy(); self.set(self.base, np.eye(4)); Wi = np.linalg.inv(self.T(self.wb)); m = self.m
        pts = [self.d.xpos[m.body('right_'+n).id] for n in FIST]; self.c = (Wi@np.r_[np.mean(pts, 0), 1])[:3]

    def part(self, L):
        """pipette z (m) of the barrel-axis point nearest the fist centre, and that point (wrist frame)"""
        a0 = L[:3, :3]@BARREL+L[:3, 3]; u = L[:3, 2]; z = float((self.c-a0)@u); return z, a0+z*u

    @staticmethod
    def slide(L, dz):   # move the pipette along its own axis by dz (pipette z of the point at the fist changes by -dz)
        S = np.eye(4); S[2, 3] = dz; return L@S

    @staticmethod
    def turn(L, a):   # turn the pipette about its barrel axis by a (rad)
        B = np.eye(4); B[:3, 3] = BARREL; R = np.eye(4); R[:3, :3] = rotz(a); return L@B@R@np.linalg.inv(B)

    @staticmethod
    def flip(L, z):   # reverse the pipette in the hand: 180 deg about its x axis through the barrel point at z (that point stays put)
        B = np.eye(4); B[:3, 3] = BARREL+np.array([0, 0, z]); R = np.diag([1., -1., -1., 1.]); return L@B@R@np.linalg.inv(B)

    @staticmethod
    def roll(L):   # deg: azimuth of the wrist about the pipette z axis in the pipette frame (make_skill_starts.py definition)
        G = np.linalg.inv(L); return float(np.degrees(np.arctan2(G[1, 3], G[0, 3])))

    def place(self, Lb, z_part, roll_deg=None, flip=False):
        z0, _ = self.part(Lb); L = self.slide(Lb, z0-z_part)
        if flip: L = self.flip(L, z_part)
        if roll_deg is not None:
            for _ in range(4): L = self.turn(L, np.radians((self.roll(L)-roll_deg+180.) % 360.-180.))
        return L

    def moved(self, x, L0):
        _, P = self.part(L0); e1, e2 = L0[:3, 0], L0[:3, 1]
        R = Rot.from_rotvec(x[2]*e1+x[3]*e2).as_matrix(); T = np.eye(4); T[:3, :3] = R; T[:3, 3] = P-R@P+x[0]*e1+x[1]*e2; return T@L0

    # -- fit ------------------------------------------------------------------------------------------------------------------------
    def resid(self, x, L0):
        L = self.moved(x[:4], L0); qf = np.clip(self.base+x[4:], self.lo, self.hi); self.set(qf, L); D, P = self.dists(points=True); D = D*1e3
        r_c = D[self.must]+.3   # touch: signed distance -> -0.3 mm
        r_p = 3.*np.maximum(0., -D[self.other]-self.pen_tol)   # other links: no deeper than pen_tol (pushing them out turns the finger away)
        r_s = 3.*np.maximum(0., -self.self_dists()*1e3-self.pen_tol)   # fingers / thumb not inside each other
        r_r = self.w_reg*np.r_[x[4:]/self.sig, np.hypot(x[0], x[1])/.006, np.hypot(x[2], x[3])/np.radians(10)]
        g = self.cage_gap(L, D*1e-3, P, tol=None)   # the pipette in the hollow: the palm / distal contacts spread around the axis
        r = np.r_[r_c, r_p, r_s, r_r, max(0., g-self.max_gap)/10.]
        if self.tip_excl: r = np.r_[r, 3.*np.maximum(0., -self.tip_excl_dists()*1e3-self.pen_tol)]   # (12-10) the distal links not into the hook either
        if self.w_vol > 0: r = np.r_[r, self.w_vol*max(0., 1.-self.contact_volume(D*1e-3, P)/self.vol_ref)]
        if self.w_opp > 0:
            e, rt, zt = self.thumb_opp(P); r = np.r_[r, self.w_opp*e*rt*1e3] if not self.opp_hold_z else np.r_[r, self.w_opp*e*rt*1e3, .5*self.w_opp*(zt-self._opp_z)*1e3]
        return r

    def thumb_opp(self, P):
        """(angle error to opposite the index contact (rad, 0 = opposite), thumb contact radius (m), thumb contact height (m, pipette z))"""
        O = self.T(self.ob); Rp, op = O[:3, :3], O[:3, 3]
        pt = Rp.T@(P[self.tips[0], 3:]-op)-BARREL; pi = Rp.T@(P[self.tips[1], 3:]-op)-BARREL
        e = (np.arctan2(pt[1], pt[0])-np.arctan2(pi[1], pi[0])) % (2*np.pi)-np.pi
        return e, max(float(np.hypot(pt[0], pt[1])), 2e-3), float(pt[2])

    def contact_volume(self, D, P):
        """convex-hull volume (cm^3) of the pipette-side nearest points of the palm + 5 distal links (always: they must touch) and of every
        other hand link within vol_margin of the pipette (skills/contact_volume.py's polyhedron, one point per link)"""
        idx = [i for i in range(len(self.hand)) if i in self.must or D[i] < self.vol_margin*1e-3]
        if len(idx) < 4: return 0.
        try: return float(ConvexHull(P[idx, 3:]).volume*1e6)
        except Exception: return 0.   # degenerate (coplanar) set

    def fit(self, L0, x0=None, tries=((0, 0), (.006, 0), (-.006, 0), (0, .006), (0, -.006))):
        best = None
        for sx, sy in tries:
            x0_ = np.zeros(4+len(self.fa)) if x0 is None else np.asarray(x0, float).copy(); x0_[:2] += (sx, sy); f = self._fit(L0, x0_)
            key = (not f['ok'], f['cost'])
            if best is None or key < best[0]: best = (key, f)
            if f['ok']: break
        return best[1]

    def _fit(self, L0, x0=None):
        n = 4+len(self.fa); x0 = np.zeros(n) if x0 is None else np.asarray(x0, float)
        sm, tm = self.shift_max, self.tilt_max
        lo = np.r_[-sm, -sm, -tm, -tm, np.maximum(self.lo-self.base, np.where(self.abd, -.3, -1.))]
        hi = np.r_[sm, sm, tm, tm, np.minimum(self.hi-self.base, np.where(self.abd, .3, 1.))]
        x0 = np.clip(x0, lo+1e-6, hi-1e-6)
        if self.w_opp > 0 and self.opp_hold_z:   # the thumb's height is held where the fit starts
            self.set(np.clip(self.base+x0[4:], self.lo, self.hi), self.moved(x0[:4], L0)); _, P0 = self.dists(points=True); self._opp_z = self.thumb_opp(P0)[2]
        r = least_squares(self.resid, x0, args=(L0,), bounds=(lo, hi), diff_step=1e-3, x_scale=np.r_[.005, .005, .1, .1, np.full(len(self.fa), .1)], max_nfev=120)
        x = r.x; L = self.moved(x[:4], L0); qf = np.clip(self.base+x[4:], self.lo, self.hi); self.set(qf, L); D, P = self.dists(points=True)
        touch = bool((D[self.must] < .001).all()); deep = float(max(-D.min(), -self.self_dists().min()) if self.self_pairs else -D.min()); gap = self.cage_gap(L, D, P)
        if self.tip_excl: deep = max(deep, float(-self.tip_excl_dists().min()))
        return dict(x=x, L=L, qf=qf, D=D, cost=float(r.cost), touch=touch, deep=deep, gap=gap, ok=touch and deep < .001 and gap <= self.max_gap+5,
                    vol=self.contact_volume(D, P))

    def cage_gap(self, L, D, P, tol=.001):
        """largest free angle (deg) around the barrel axis at the fist between hand contacts (all links within tol; tol None = the palm and
        distal links' nearest points wherever they are); 360 = no contact"""
        z, A = self.part(L); u = L[:3, 2]; W = self.T(self.wb); Wi = np.linalg.inv(W); e1 = L[:3, 0]; e2 = np.cross(u, e1); ang = []
        for i in (np.where(D < tol)[0] if tol is not None else self.must):
            p = (Wi@np.r_[P[i, 3:], 1])[:3]-A; p = p-(p@u)*u   # the contact point on the pipette side, wrist frame, across the axis
            if np.linalg.norm(p) < 1e-4: continue
            ang.append(np.degrees(np.arctan2(p@e2, p@e1)))
        if not ang: return 360.
        a = np.sort(np.array(ang) % 360.); g = np.diff(np.r_[a, a[0]+360.]); return float(g.max())

    def press_dir_at(self, qpos, f, touch_tol=.0005):
        """at a full state qpos (pipette wherever it is): joint-space direction (20,) that drives finger f's distal link into the pipette
        while that finger's other links already touching (within touch_tol) stay where they are = minus the distal link's distance gradient
        over the finger's press joints, projected onto the null space of the touching links' gradients; largest step 1"""
        m, d = self.m, self.d; h = 1e-3; t, J = self.tips[f], self.press[f]
        d.qpos[:] = qpos; mujoco.mj_kinematics(m, d); D0 = self.dists()
        ks = [t]+[i for i in range(len(self.hand)) if self.finger_of[i] == FINGERS[f] and i != t and D0[i] < touch_tol]
        Gm = np.zeros((len(ks), len(J)))
        for n, j in enumerate(J):
            for sg in (1, -1):
                d.qpos[:] = qpos; d.qpos[self.fa[j]] += sg*h; mujoco.mj_kinematics(m, d); Gm[:, n] += sg*self.dists()[ks]/(2*h)
        g = -Gm[0]
        if len(ks) > 1:
            A = Gm[1:]; gp = g-A.T@np.linalg.lstsq(A@A.T+1e-9*np.eye(len(A)), A@g, rcond=None)[0]
            if -Gm[0]@gp > .2*np.linalg.norm(Gm[0])*np.linalg.norm(gp): g = gp   # else nothing useful is left: plain press
        v = np.zeros(len(self.fa))
        if np.abs(g).max() > 1e-9: v[J] = g/np.abs(g).max()
        return v

    def press_dirs(self, qf, L):
        """press_dir_at for the 5 fingers at the fitted state"""
        self.set(qf, L); q = self.d.qpos.copy(); out = np.array([self.press_dir_at(q, f) for f in range(5)]); self.set(qf, L); return out

    def command(self, qf, L, dirs=None):
        """finger command: the fitted pose moved by `squeeze` along each finger's press direction"""
        dirs = self.press_dirs(qf, L) if dirs is None else dirs; return np.clip(qf+self.squeeze*dirs.sum(0), self.lo, self.hi)

    def palm_dir(self, L):
        """unit vector (wrist frame) from the palm towards the barrel axis at the fist, across the axis"""
        self.set(self.base, L); D, P = self.dists(points=True); Wi = np.linalg.inv(self.T(self.wb)); z, A = self.part(L); u = L[:3, 2]
        p = A-(Wi@np.r_[P[self.palm, :3], 1])[:3]; p = p-(p@u)*u; return p/max(np.linalg.norm(p), 1e-9)
