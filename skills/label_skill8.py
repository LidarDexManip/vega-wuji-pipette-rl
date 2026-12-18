"""(12-08) Eight AMP skill categories for the glove demos. User: "for AMP, let's divide into more categories: vertically upward, vertically
downward, rotate clockwise, rotate anticlockwise, ungrasp, regrasp, flip outward, flip inward".
The HF takes are labelled only by task (vertical / rotate / grasp / flip), so the direction is read from the motion. Every frame t of the 50 Hz
series (build_skill4_data.py --object; all speeds) gets the category of the motion over the W frames before it (the AMP windows look back
from t), or -1 (no clear motion of the take's kind):
  up / down        vertical takes, named by the HAND's motion along the pipette (12-09, user: "vertical up mean hand moves up along the
                   pipette ... let's keep this convention"; --convention hand, the default): ax = the pipette's slide relative to the hand
                   along its OWN axis over [t-W, t] (+ = plunger-ward); up = ax <= -ax_mm (the hand moves towards the plunger, the pipette
                   slides tip-ward through the fist), down = ax >= +ax_mm; swing < swing_deg. Swing-robust: under a swing about the grip the
                   pipette origin moves along the axis by only L (1 - cos theta). --convention pipette = the pre-12-09 naming (the pipette's
                   motion: up = ax >= +ax_mm), kept for skill8_labels_50hz.npz / the UP1 run.
  ccw / cw         rotate takes: the twist about the pipette's +z (plunger) axis >= +tw_deg / <= -tw_deg, swing < swing_rot_deg.
                   + = counter-clockwise seen from the plunger end (from above when held upright). The roll fit wobbles by +-20-50 deg
                   over seconds in the vertical / grasp takes, so only fast, sustained turns (>= 50 deg/s) count.
  ungrasp / regrasp grasp takes: the fingers open / close: summed flexion angles change by <= -clo_rad / >= +clo_rad over [t-W, t]
                   (needs no pipette pose).
  flip_out / flip_in flip takes: frames inside a flip event (the long axis, in the hand frame, turns > 120 deg within flip_max_s between two
                   usable frames; a usable frame 50-130 deg into it gives the rotation axis w = a0 x a_mid). flip_out = w . v_out > 0,
                   v_out = the principal axis of the flip rotation axes (37 of 46 events at speed 1, 12-08): in the world those turn about
                   the forward axis with the upper end moving left, i.e. away from the body midline for the left hand. flip_in = the rest.
Pose windows need every frame of [t-W, t] usable (om). Output: lab (n_frames,) int8 aligned with the series, names, meta (thresholds,
v_out, per-category frame counts at speed 1 and over all speeds).
   python3 -I skills/label_skill8.py skills/data/skill4obj_series_50hz.npz skills/data/skill8h_labels_50hz.npz   (hand convention)"""
import argparse, json
import numpy as np

NAMES = ['up', 'down', 'cw', 'ccw', 'ungrasp', 'regrasp', 'flip_out', 'flip_in']
p = argparse.ArgumentParser(); p.add_argument('series'); p.add_argument('out')
p.add_argument('--W', type=int, default=20); p.add_argument('--ax-mm', type=float, default=4.); p.add_argument('--swing-deg', type=float, default=15.)
p.add_argument('--tw-deg', type=float, default=20.); p.add_argument('--swing-rot-deg', type=float, default=20.); p.add_argument('--clo-rad', type=float, default=1.)
p.add_argument('--convention', default='hand', choices=['hand', 'pipette']); p.add_argument('--flip-deg', type=float, default=120.); p.add_argument('--flip-max-s', type=float, default=2.5)
a = p.parse_args()
Z = np.load(a.series); info = json.loads(str(Z['info'])); fn = info['finger_names']; fn = eval(fn) if isinstance(fn, str) else fn
flex = [i for i, n in enumerate(fn) if 'abd' not in n]
st, ln, kd, tk, sp = Z['starts'], Z['lens'], Z['kind'], Z['take'], Z['speed']
q, oL, om = Z['q'], Z['oL'].astype(np.float64), Z['om']; wR = Z['wR'].astype(np.float64)
lab = np.full(len(q), -1, np.int8); W = a.W


def flip_events(L, m, maxf):
    """(i0, i1, w_hand) per flip event of one series entry"""
    A = L[:, :3, 2]; U = np.flatnonzero(m); ev = []; last = -1
    for i0 in U:
        if i0 <= last: continue
        cand = U[(U > i0) & (U <= i0+maxf)]; ang = np.degrees(np.arccos(np.clip(A[cand]@A[i0], -1, 1))); j = np.flatnonzero(ang > a.flip_deg)
        if not len(j): continue
        i1 = cand[j[0]]; mids = cand[(cand > i0) & (cand < i1)]; last = i1
        if not len(mids): continue
        am = np.degrees(np.arccos(np.clip(A[mids]@A[i0], -1, 1))); ok = np.flatnonzero((am > 50) & (am < 130))
        if not len(ok): continue
        im = mids[ok[np.argmin(abs(am[ok]-90))]]; w = np.cross(A[i0], A[im]); ev.append((i0, i1, w/np.linalg.norm(w)))
    return ev


# flip direction axis: principal axis of the speed-1 events' rotation axes, signed so the majority is positive ("out")
E1 = []
for i in np.flatnonzero((kd == 'flip') & (sp == 1.0)):
    s0, n = st[i], ln[i]; E1 += [w for _, _, w in flip_events(oL[s0:s0+n], om[s0:s0+n], int(round(a.flip_max_s*50)))]
Wm = np.array(E1); v_out = np.linalg.svd(Wm)[2][0]; v_out = v_out if (Wm@v_out > 0).sum() >= (Wm@v_out < 0).sum() else -v_out
for i in range(len(st)):
    s0, n, k_ = int(st[i]), int(ln[i]), str(kd[i]); sl = slice(s0, s0+n); L = oL[sl]; m = om[sl]; Q = q[sl]
    if n <= W: continue
    t = np.arange(W, n); t0 = t-W; cb = np.concatenate([[0], np.cumsum(~m)]); full = (cb[t+1]-cb[t0]) == 0   # every frame of [t-W, t] usable
    Ra = L[t0, :3, :3]; dR = np.einsum('nji,njk->nik', Ra, L[t, :3, :3]); swing = np.degrees(np.arccos(np.clip(dR[:, 2, 2], -1, 1)))
    out = np.full(len(t), -1, np.int8)
    if k_ == 'vertical':
        ax = np.einsum('nji,nj->ni', Ra, L[t, :3, 3]-L[t0, :3, 3])[:, 2]*1e3; ok = full & (swing < a.swing_deg)
        u_, d_ = ('down', 'up') if a.convention == 'hand' else ('up', 'down')   # (12-09) hand: pipette plunger-ward = the hand moves down the pipette
        out[ok & (ax >= a.ax_mm)] = NAMES.index(u_); out[ok & (ax <= -a.ax_mm)] = NAMES.index(d_)
    elif k_ == 'rotate':
        tw = np.degrees(np.arctan2(dR[:, 1, 0]-dR[:, 0, 1], dR[:, 0, 0]+dR[:, 1, 1])); ok = full & (swing < a.swing_rot_deg)
        out[ok & (tw >= a.tw_deg)] = NAMES.index('ccw'); out[ok & (tw <= -a.tw_deg)] = NAMES.index('cw')
    elif k_ == 'grasp':
        dc = Q[t][:, flex].sum(1)-Q[t0][:, flex].sum(1)
        out[dc <= -a.clo_rad] = NAMES.index('ungrasp'); out[dc >= a.clo_rad] = NAMES.index('regrasp')
    elif k_ == 'flip':
        for i0, i1, w in flip_events(L, m, int(round(a.flip_max_s*50/float(sp[i])))):
            c = NAMES.index('flip_out') if w@v_out > 0 else NAMES.index('flip_in'); j = (t >= i0) & (t <= i1); out[j] = c
    lab[s0+W:s0+n] = out
cnt = lambda msk: {nm: int(((lab == c) & msk).sum()) for c, nm in enumerate(NAMES)}
fr1 = np.zeros(len(q), bool)
for i in np.flatnonzero(sp == 1.0): fr1[st[i]:st[i]+ln[i]] = True
meta = dict(names=NAMES, convention=a.convention, W=W, ax_mm=a.ax_mm, swing_deg=a.swing_deg, tw_deg=a.tw_deg, swing_rot_deg=a.swing_rot_deg, clo_rad=a.clo_rad, flip_deg=a.flip_deg,
            flip_max_s=a.flip_max_s, v_out=np.round(v_out, 4).tolist(), flip_events_speed1=len(E1), flip_out_events_speed1=int((Wm@v_out > 0).sum()),
            frames_speed1=cnt(fr1), frames_all=cnt(np.ones(len(q), bool)), n_frames=int(len(q)), series=a.series)
np.savez_compressed(a.out, lab=lab, names=np.array(NAMES), v_out=v_out, meta=json.dumps(meta))
print(json.dumps(meta, indent=1))
