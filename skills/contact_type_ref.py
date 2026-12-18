"""(12-13, user: "do 1. 按接触类型修参考指令 and see how it improves") Fix a time-indexed video reference (skills/build_video_ref.py _ref.npz) by
CONTACT TYPE. The contact type of every hand link at every frame comes from the reference itself (kinematics only): a link is in contact when its
collision geoms are within --gap-mm of the pipette's hand-contact geoms; at the contact point its motion relative to the pipette is split into
tangential slip (stick < --v-stick mm/s <= slow slip < 20 <= slide), rolling and spin about the normal (timeline()).

The fix: in the frames where a link SLIPS (slow slip or slide) the retargeted fingers are still 3-13 mm inside the pipette (thumb 6-13, middle /
ring / pinky 3-8), and position-controlled fingers tracking that clamp it (kin_p01L4ihgVRF / VRG never shift the pipette). So, per finger and frame,
the smallest joint offset (least squares, warm-started from the previous frame, smoothed in time) that
  - puts every SLIPPING link no deeper than --slide-cmd-mm in the base command (cmd) and --slide-qf-mm in the tracking target (qf),
  - keeps every STICKING link of that finger at its original depth (the grip is untouched),
  - keeps links that do not touch from touching.
Frames without a slipping link that is too deep are not changed (start / end holds are identical, so the _start / _goal files stay valid).
--palm: the palm cannot be moved by finger joints; where it slips and is inside the pipette the pipette relation (Lp) is shifted out of the palm
along the contact normal first (a few mm), and the fingers are solved against the shifted pipette.
Writes a NEW file; --timeline dumps the contact timeline (json, the format of the contact-timeline viewer) of any reference and exits.

  .venv-rl-head/bin/python -I skills/contact_type_ref.py skills/data/video_regrasp_cwfi_ref.npz skills/data/video_regrasp_cwfc_ref.npz
  .venv-rl-head/bin/python -I skills/contact_type_ref.py skills/data/video_regrasp_cwfc_ref.npz --timeline tl.json"""
import argparse, json, numpy as np, mujoco
from scipy.spatial.transform import Rotation as Rot
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares

FING = ['thumb', 'index_finger', 'middle_finger', 'ring_finger', 'pinky']; SEG = ('proximal', 'middle', 'distal'); DT = .02


class Geo:
    """the task model + helpers: put the hand / pipette at a reference frame, gaps of hand links to the pipette"""
    def __init__(s, task, an):
        m = s.m = mujoco.MjModel.from_xml_path(task+'/scene.xml'); s.d = mujoco.MjData(m); s.wb, s.ob = m.body('right_wrist').id, m.body('right_object').id
        qadr = {m.actuator(i).name: m.jnt_qposadr[m.actuator_trnid[i, 0]] for i in range(m.nu)}; s.fn = [n for n in an if n.startswith('r_')]
        s.fq = np.array([qadr[n] for n in s.fn]); s.aq = np.array([qadr[n] for n in an if not n.startswith('r_')]); s.oq = m.jnt_qposadr[m.body_jntadr[s.ob]]
        j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, 'pc_x'); s.pc = int(m.jnt_qposadr[j]) if j >= 0 else None   # plunger carrier follows the pipette (3 slides + XYZ Euler)
        s.B = {'palm': s.wb}
        for f in FING:
            for l in SEG: s.B[f.replace('_finger', '')+' '+l] = m.body(f'right_{f}_{l}').id
        pip = {s.ob} | {i for i in range(m.nbody) if m.body(i).name in ('plunger_carrier', 'pipette_plunger')}
        s.og = [g for g in range(m.ngeom) if m.geom_bodyid[g] in pip and m.geom_contype[g] == 2 and m.geom_conaffinity[g] == 0]
        s.hg = {n: [g for g in range(m.ngeom) if m.geom_bodyid[g] == b and m.geom_contype[g]+m.geom_conaffinity[g] > 0] for n, b in s.B.items()}
        hk = [m.geom_pos[g][2] for g in range(m.ngeom) if m.geom(g).name in {f'right_object_{i}' for i in range(26, 36)}]; s.hookz = float(np.mean(hk)) if hk else 0.
        s.jr = m.jnt_range[[m.actuator_trnid[m.actuator(n).id, 0] for n in s.fn]]; s.cr = m.actuator_ctrlrange[[m.actuator(n).id for n in s.fn]]

    def frame(s, qarm, qfin, L):
        """hand at (qarm, qfin), pipette at wrist . L; returns the wrist pose"""
        m, d = s.m, s.d; q = m.qpos0.copy(); q[s.aq] = qarm; q[s.fq] = qfin; d.qpos[:] = q; mujoco.mj_kinematics(m, d)
        W = np.eye(4); W[:3, :3] = d.xmat[s.wb].reshape(3, 3); W[:3, 3] = d.xpos[s.wb]; s.put(W@L); return W

    def put(s, O):
        d = s.d; d.qpos[s.oq:s.oq+3] = O[:3, 3]; d.qpos[s.oq+3:s.oq+7] = Rot.from_matrix(O[:3, :3]).as_quat()[[3, 0, 1, 2]]
        if s.pc is not None: d.qpos[s.pc:s.pc+3] = O[:3, 3]; d.qpos[s.pc+3:s.pc+6] = Rot.from_matrix(O[:3, :3]).as_euler('XYZ')
        mujoco.mj_kinematics(s.m, d)

    def fingers(s, qfin): s.d.qpos[s.fq] = qfin; mujoco.mj_kinematics(s.m, s.d)

    def near(s, link, dmax=.02):
        ft = np.zeros(6); return [o for o in s.og if min(mujoco.mj_geomDistance(s.m, s.d, g, o, dmax, ft) for g in s.hg[link]) < dmax]

    def gap(s, link, og=None, dmax=.03):
        """smallest signed distance (m; < 0 = inside) of the link to the pipette, the two nearest points (link, pipette)"""
        best = (dmax, None); ft = np.zeros(6)
        for g in s.hg[link]:
            for o in (s.og if og is None else og):
                dd = mujoco.mj_geomDistance(s.m, s.d, g, o, dmax, ft)
                if dd < best[0]: best = (dd, ft.copy())
        return best


def state_of(slip, v_stick=5.): return 0 if slip is None else 1 if slip < v_stick else 2 if slip < 20. else 3   # none / stick / slow slip / slide


def timeline(G, K, set_frame, TH=1.0, r_roll=8., r_spin=4.):
    """per link: gap mm, slip mm/s, axial slip mm/s, roll deg/s, spin deg/s, contact position along the pipette (mm from the hook) per frame; None = no
    contact. set_frame(k) puts the model at frame k."""
    d = G.d; rec = {n: [] for n in G.B}
    for k in range(K):
        set_frame(k); Ro = d.xmat[G.ob].reshape(3, 3).copy(); po = d.xpos[G.ob].copy()
        for n, b in G.B.items():
            dd, ft = G.gap(n); Rb = d.xmat[b].reshape(3, 3); pb = d.xpos[b]
            if ft is None: rec[n].append([30., None, None, Ro.T@Rb, Ro.T@(pb-po), None]); continue
            p1, p2 = ft[:3], ft[3:]; nv = p2-p1; nn = np.linalg.norm(nv); nv = nv/nn if nn > 2e-4 else None
            rec[n].append([dd*1e3, Rb.T@(p1-pb), None if nv is None else Ro.T@nv*np.sign(dd if dd != 0 else 1.), Ro.T@Rb, Ro.T@(pb-po), float((Ro.T@(p2-po))[2]-G.hookz)*1e3])
    out = {}
    for n in G.B:
        r = rec[n]; idx = [k for k in range(K) if r[k][2] is not None]
        for k in range(K):
            if r[k][1] is not None and r[k][2] is None and idx: r[k][2] = r[min(idx, key=lambda i: abs(i-k))][2]
        iv = [None]*(K-1)
        for k in range(K-1):
            d0, pf, nv = r[k][:3]; d1 = r[k+1][0]
            if d0 >= TH or d1 >= TH or pf is None or nv is None: continue
            dx = (r[k+1][3]@pf+r[k+1][4])-(r[k][3]@pf+r[k][4]); t = dx-(dx@nv)*nv; tz = np.array([0., 0., 1.])-nv[2]*nv; tzn = np.linalg.norm(tz); axs = (t@tz/tzn) if tzn > 1e-6 else 0.
            w = Rot.from_matrix(r[k+1][3]@r[k][3].T).as_rotvec(); sp = w@nv; ro = np.linalg.norm(w-sp*nv)
            iv[k] = (np.linalg.norm(t)/DT*1e3, axs/DT*1e3, np.degrees(ro)/DT, np.degrees(abs(sp))/DT)
        g, sl, ax, ro, sp, ps = [], [], [], [], [], []
        for k in range(K):
            v = [iv[j] for j in range(max(k-1, 0), min(k+2, K-1)) if iv[j] is not None] if r[k][0] < TH else []   # 3 intervals around the frame (60 ms)
            g.append(round(min(r[k][0], 30.), 2))
            if not v: sl.append(None); ax.append(None); ro.append(None); sp.append(None); ps.append(None); continue
            v = np.mean(v, 0); sl.append(round(float(v[0]), 1)); ax.append(round(float(v[1]), 1)); ro.append(int(round(v[2]))); sp.append(int(round(v[3]))); ps.append(round(r[k][5], 1))
        out[n] = dict(gap=g, slip=sl, ax=ax, roll=ro, spin=sp, pos=ps)
    return out


def ref_timeline(G, R, TH=1.0, key='qf'):
    K = len(R['qf']); L = np.tile(np.eye(4), (K, 1, 1)); L[:, :3, :3] = R['LR']; L[:, :3, 3] = R['Lp']; qfin = R['qf'] if key == 'qf' else R['cmd'][:, -len(G.fn):]
    return timeline(G, K, lambda k: G.frame(R['qarm'][k], qfin[k], L[k]), TH), [float((-L[k, :3, :3].T@L[k, :3, 3])[2]*1e3) for k in range(K)]


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('src'); p.add_argument('out', nargs='?'); p.add_argument('--timeline', help='only write the contact timeline json of src')
    p.add_argument('--gap-mm', type=float, default=1.0, help='a link closer than this is in contact'); p.add_argument('--v-stick', type=float, default=5., help='mm/s: slower = sticking')
    p.add_argument('--slide-cmd-mm', type=float, default=-1.0, help='depth (negative = inside) of a slipping link in the base command'); p.add_argument('--slide-qf-mm', type=float, default=0., help='the same in the tracking target')
    p.add_argument('--band-mm', type=float, default=.3, help='a slipping link may sit up to this far outside its depth'); p.add_argument('--clear-mm', type=float, default=.5, help='links that do not touch stay at least this far off')
    p.add_argument('--palm', action='store_true', help='shift the pipette relation out of the palm where the palm slips'); p.add_argument('--palm-mm', type=float, default=0.)
    p.add_argument('--smooth', type=float, default=2., help='Gaussian sigma (frames) on the offsets'); p.add_argument('--max-deg', type=float, default=30.)
    p.add_argument('--reg', type=float, default=.02, help='mm per degree of offset'); p.add_argument('--treg', type=float, default=.1, help='mm per degree of change from the previous frame')
    p.add_argument('--states', default='slow,slide', help='contact states that get the fix')
    p.add_argument('--window', default='auto', help="frames that may be fixed: 'auto' = the main transport of the pipette through the hand (longest run of axial speed >= --v-axial, padded by --pad-s), 'all', or T0,T1 in s")
    p.add_argument('--v-axial', type=float, default=40.); p.add_argument('--pad-s', type=float, default=.1); a = p.parse_args()
    R = dict(np.load(a.src, allow_pickle=True)); R0 = dict(R); meta = json.loads(str(R['meta'])); an = [str(x) for x in R['act_names']]; G = Geo(meta['task'], an); K = len(R['qf']); nf = len(G.fn); fi = [an.index(n) for n in G.fn]
    TL, s_ax = ref_timeline(G, R, a.gap_mm)
    if a.timeline:
        json.dump({'dt': DT, 'K': K, 'gap_mm': a.gap_mm, 'v_thr': a.v_stick, 'r_roll': 8., 'r_spin': 4., 's_ax': [round(x, 1) for x in s_ax], 'links': TL}, open(a.timeline, 'w')); print('wrote', a.timeline); raise SystemExit
    if a.window == 'all': win = np.ones(K, bool)
    elif a.window == 'auto':   # why not all frames: in the two-finger pinch before / the settling after, slipping links are the only support; relaxing them drops the pipette (zero-action test, 12-13)
        v = np.abs(np.gradient(gaussian_filter1d(np.array(s_ax), 1.5), DT)) >= a.v_axial; runs = []; k = 0
        while k < K:
            if v[k]:
                j = k
                while j+1 < K and v[j+1]: j += 1
                runs.append((k, j)); k = j+1
            else: k += 1
        k0, k1 = max(runs, key=lambda r_: r_[1]-r_[0]); pad = int(round(a.pad_s/DT)); win = np.zeros(K, bool); win[max(k0-pad, 0):k1+pad+1] = True
    else: t0_, t1_ = [float(x) for x in a.window.split(',')]; win = (np.arange(K)*DT >= t0_-1e-9) & (np.arange(K)*DT <= t1_+1e-9)
    print('window: %d frames, %.2f-%.2f s (%s)' % (win.sum(), np.flatnonzero(win).min()*DT, np.flatnonzero(win).max()*DT, a.window))
    FIX = {dict(stick=1, slow=2, slide=3)[x] for x in a.states.split(',')}; ST = {n: np.array([state_of(x, a.v_stick) for x in TL[n]['slip']]) for n in G.B}; G0 = {n: np.array(TL[n]['gap']) for n in G.B}
    L = np.tile(np.eye(4), (K, 1, 1)); L[:, :3, :3] = R['LR']; L[:, :3, 3] = R['Lp']; sh = np.zeros((K, 3))
    if a.palm:   # the palm is the wrist body: its gap depends on the relation only. Shift the pipette along the contact normal (wrist frame) until the palm sits at --palm-mm
        for k in range(K):
            if not win[k] or ST['palm'][k] not in FIX or G0['palm'][k] >= a.palm_mm: continue
            W = G.frame(R['qarm'][k], R['qf'][k], L[k]); Lk = L[k].copy()
            for _ in range(4):
                dd, ft = G.gap('palm')
                if ft is None or dd*1e3 >= a.palm_mm-.05: break
                nv = ft[3:]-ft[:3]; nn = np.linalg.norm(nv)
                if nn < 1e-5: break
                nv = nv/nn*np.sign(dd)   # from the palm point to the pipette point when apart; flipped when inside -> always pointing out of the palm
                Lk[:3, 3] += W[:3, :3].T@(nv*(a.palm_mm*1e-3-dd)); G.put(W@Lk)
            sh[k] = Lk[:3, 3]-L[k, :3, 3]
        if a.smooth > 0: sh = np.stack([gaussian_filter1d(sh[:, i], a.smooth) for i in range(3)], 1)
        L[:, :3, 3] += sh; print('palm: pipette relation shifted in %d frames, max %.1f mm' % ((np.linalg.norm(sh, axis=1) > 1e-5).sum(), 1e3*np.linalg.norm(sh, axis=1).max()))
    mx = np.radians(a.max_deg); OFF = {}
    for key, depth in (('qf', a.slide_qf_mm), ('cmd', a.slide_cmd_mm)):
        Q = (R['qf'] if key == 'qf' else R['cmd'][:, fi]).astype(float); off = np.zeros((K, nf))
        for f in FING:
            ln = [f.replace('_finger', '')+' '+l for l in SEG]; ji = [i for i, n in enumerate(G.fn) if n.startswith('r_'+f)]; prev = np.zeros(len(ji))
            for k in range(K):
                G.frame(R['qarm'][k], Q[k], L[k]); og = {n: G.near(n) for n in ln}; g0 = {n: G.gap(n, og[n] or None)[0]*1e3 for n in ln}
                need = [n for n in ln if win[k] and ST[n][k] in FIX and g0[n] < depth-1e-3]
                if not need: prev = np.zeros(len(ji)); continue
                def res(o, k=k, prev=prev, og=og, g0=g0):
                    q = Q[k].copy(); q[ji] = np.clip(q[ji]+o, G.jr[ji, 0], G.jr[ji, 1]); G.fingers(q); r = []
                    for n in ln:
                        g = G.gap(n, og[n] or None)[0]*1e3; s_ = ST[n][k]
                        if s_ in FIX: r.append(max(0., depth-g)+max(0., g-depth-a.band_mm) if g0[n] < depth+a.band_mm else max(0., min(g0[n], depth)-g))   # slipping: into [depth, depth + band]; one already shallower is only kept from going deeper
                        elif s_ == 0: r.append(max(0., min(g0[n], a.clear_mm)-g))   # no contact: do not start one
                        else: r.append(.5*(g-g0[n]))   # sticking: keep the grip depth
                    return np.r_[r, a.reg*np.degrees(o), a.treg*np.degrees(o-prev)]
                sol = least_squares(res, np.clip(prev, -mx+1e-6, mx-1e-6), bounds=(-mx, mx), diff_step=2e-3, xtol=1e-6, ftol=1e-8, max_nfev=80); off[k, ji] = sol.x; prev = sol.x
        if a.smooth > 0: off = np.stack([gaussian_filter1d(off[:, i], a.smooth) for i in range(nf)], 1)
        OFF[key] = off
    qf = np.clip(R['qf'].astype(float)+OFF['qf'], G.jr[:, 0], G.jr[:, 1]); cmd = R['cmd'].astype(float).copy(); cmd[:, fi] = np.clip(cmd[:, fi]+OFF['cmd'], G.cr[:, 0], G.cr[:, 1])
    ch = (np.abs(OFF['qf']).max(1) > 1e-5) | (np.abs(OFF['cmd']).max(1) > 1e-5) | (np.linalg.norm(sh, axis=1) > 1e-6)
    print('frames changed %d of %d (%.2f-%.2f s) | first / last frame changed: %s / %s' % (ch.sum(), K, np.flatnonzero(ch).min()*DT, np.flatnonzero(ch).max()*DT, ch[0], ch[-1]))
    for f in FING:
        ji = [i for i, n in enumerate(G.fn) if n.startswith('r_'+f)]
        print('  %-14s max |offset| deg: target %s | command %s' % (f, ' '.join('%4.1f' % x for x in np.degrees(np.abs(OFF['qf'][:, ji]).max(0))), ' '.join('%4.1f' % x for x in np.degrees(np.abs(OFF['cmd'][:, ji]).max(0)))))
    v0 = np.abs(np.diff(R['qf'].astype(float), axis=0)).max()/DT; v1 = np.abs(np.diff(qf, axis=0)).max()/DT; c0 = np.abs(np.diff(R['cmd'][:, fi].astype(float), axis=0)).max()/DT; c1 = np.abs(np.diff(cmd[:, fi], axis=0)).max()/DT
    print('finger joint speed max rad/s: target %.2f -> %.2f | command %.2f -> %.2f' % (v0, v1, c0, c1))
    meta['contact_type'] = dict(src=a.src, gap_mm=a.gap_mm, v_stick=a.v_stick, slide_cmd_mm=a.slide_cmd_mm, slide_qf_mm=a.slide_qf_mm, band_mm=a.band_mm, clear_mm=a.clear_mm, palm=bool(a.palm), palm_mm=a.palm_mm,
                                states=a.states, window=[round(float(np.flatnonzero(win).min()*DT), 2), round(float(np.flatnonzero(win).max()*DT), 2)], frames=int(ch.sum()), palm_shift_max_mm=round(float(1e3*np.linalg.norm(sh, axis=1).max()), 2))
    R['qf'] = qf.astype(R['qf'].dtype); R['cmd'] = cmd.astype(R['cmd'].dtype); R['Lp'] = L[:, :3, 3].astype(R['Lp'].dtype); R['meta'] = np.array(json.dumps(meta)); np.savez_compressed(a.out, **R); print('wrote', a.out)
    # ---- check: depth of the links per state, before -> after (target and command)
    R2 = dict(np.load(a.out, allow_pickle=True)); T2, _ = ref_timeline(G, R2, a.gap_mm); C1, _ = ref_timeline(G, R0, a.gap_mm, 'cmd'); C2, _ = ref_timeline(G, R2, a.gap_mm, 'cmd')
    print('link: slipping frames in the window | depth there mm (median / deepest): target before -> after | command before -> after || all other contact frames: command before -> after (median)')
    for n in G.B:
        s_ = np.isin(ST[n], list(FIX)) & win; t_ = (ST[n] == 1) | (np.isin(ST[n], list(FIX)) & ~win)
        if not s_.any(): continue
        f_ = lambda T, mk: '%+5.1f / %+5.1f' % (np.median(np.array(T[n]['gap'])[mk]), np.array(T[n]['gap'])[mk].min())
        print('  %-15s %3d | %s -> %s | %s -> %s || %3d: %s' % (n, s_.sum(), f_(TL, s_), f_(T2, s_), f_(C1, s_), f_(C2, s_), t_.sum(), '%+5.1f -> %+5.1f' % (np.median(np.array(C1[n]['gap'])[t_]), np.median(np.array(C2[n]['gap'])[t_])) if t_.any() else '-'))
    S2 = {n: np.array([state_of(x, a.v_stick) for x in T2[n]['slip']]) for n in G.B}
    print('contact state kept (same none / stick / slip class as before) in %.1f %% of link-frames; contact lost in %d link-frames, gained in %d' % (
        100*np.mean([(np.minimum(ST[n], 2) == np.minimum(S2[n], 2)).mean() for n in G.B]), sum(((ST[n] > 0) & (S2[n] == 0)).sum() for n in G.B), sum(((ST[n] == 0) & (S2[n] > 0)).sum() for n in G.B)))
