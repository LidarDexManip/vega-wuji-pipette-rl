"""(12-03, user: "for each episode, you can dissect into different types of motion ... pickup = pick up from a surface and regrasp, rack = pickup
from a rack rail and regrasp. Could we divide them into the most granular / modular motion, which could be as short as a few seconds")
Rule-based segmentation of every take of the HF glove release into short motion primitives (30 Hz, the release's own frames).

Boundaries come from the HAND only (robust): wrist translation speed, wrist rotation speed, finger activity, and the finger-closure
cycles of in-hand gaiting. The pipette pose (pipette_pose_v7dp, confident frames only; its frame-to-frame jitter is tens of mm/s, so
only NET changes over a segment are used) names the macro events and the held segments:
  macro   pre (pipette at rest, before the grasp) | grasp (closure rising up to lift-off) | held | post (after it is back at rest)
          hand-only takes (rack, cap twist): grasp / release = large finger-closure rises / drops
  labels  pre:  reach, preshape, idle                       post: release, retreat, idle
          grasp_surface / grasp_rack / grasp_cap
          held: lift (rack: extract), place, transport, reorient (pipette tilt change; cap: twist), press (plunger, trusted takes),
                gait_step (one finger-closure cycle: slide = net axial change, roll = net azimuth change, else adjust), regrasp, hold
   python skills/segment_motions.py ~/Downloads/wuji-glove-demo_hf skills/data/segments.json"""
import argparse, json, os
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.signal import find_peaks

T_SIM_PLY = np.array([[0., -1, 0, 0], [1, 0, 0, 0], [0, 0, 1, .0055], [0, 0, 0, 1]])
PRESS_OK = {'pickup_4', 'pickup_5', 'pickup_8'}   # pipette_pose_v7dp README: presses recovered (4: false detections at 6.2-6.7 and 15.5-16.0 s)
PRESS_FALSE = {'pickup_4': [(6.2, 6.7), (15.5, 16.0)]}
TH = dict(v_move=.06, w_turn=1.2, f_act=.5, th_act=.8, win_s=.25, v_slow=.03, w_slow=.4, q_slow=.12, long_s=3., piece_s=.8, min_seg=.3, cyc_prom=.10, cyc_dist=.4, lift_mm=8., grasp_back_s=2.5, rise=.15, rise_win=2.)
DT = 1/30.


def signals(bundle, folder):
    h = np.load(bundle/folder/'left_trajectory.npz'); t = np.asarray(h['relative_time_s'], float); W = h['T_world_robot_wrist']; Q = np.asarray(h['qpos'], float)
    names = [str(n) for n in h['joint_names']]; sm = lambda x, s=2.: gaussian_filter1d(x, s, axis=0, mode='nearest')
    wp = sm(W[:, :3, 3]); v = np.gradient(wp, DT, axis=0); R = W[:, :3, :3]
    dR = np.einsum('nji,njk->nik', R[:-1], R[1:]); w = np.arccos(np.clip((np.trace(dR, axis1=1, axis2=2)-1)/2, -1, 1))/DT
    flex = [i for i, n in enumerate(names) if any(k in n for k in ('mcp_flex', '_pip', '_dip')) and 'thumb' not in n]; thb = [i for i, n in enumerate(names) if 'thumb' in n]
    S = dict(t=t, v=np.linalg.norm(v, axis=1), vz=v[:, 2], w=sm(np.r_[w, w[-1]]), clo=sm(Q[:, flex].mean(1), 3.), fa=sm(np.abs(np.gradient(sm(Q, 1.5), DT, axis=0)).mean(1), 3.), wp=wp,
             fth=sm(np.abs(np.gradient(sm(Q[:, thb], 1.5), DT, axis=0)).mean(1), 3.))
    # slow manipulation hides under the instantaneous thresholds (rack: 10 s of in-hand reorienting read as hold): NET change over +-win_s
    k = int(round(TH['win_s']/DT)); a_, b_ = np.clip(np.arange(len(t))-k, 0, len(t)-1), np.clip(np.arange(len(t))+k, 0, len(t)-1); span = (b_-a_)*DT+1e-9
    Qs = sm(Q, 2.); dRw = np.einsum('nji,njk->nik', R[a_], R[b_])
    S.update(v_win=np.linalg.norm(wp[b_]-wp[a_], axis=1)/span, w_win=np.arccos(np.clip((np.trace(dRw, axis1=1, axis2=2)-1)/2, -1, 1))/span,
             q_win=np.abs(Qs[b_]-Qs[a_]).mean(1)/span)   # thumb alone (diluted in the 20-joint mean)
    pz = bundle/'pipette_pose_v7dp'/folder/'object_pose_pipette_v7dp.npz'
    if pz.exists():
        p = np.load(pz); P = p['T_world_object']@np.linalg.inv(T_SIM_PLY); ok = (p['confidence'] == 1) & np.isfinite(P).all((1, 2)); ph = np.array(p['phase_names'])[p['phase']]
        rest = (ph == 'REST') & ok; z0 = np.median(P[rest, 2, 3]) if rest.any() else np.median(P[ok, 2, 3][:15])
        G = np.linalg.inv(P)@W; az = np.degrees(np.arctan2(G[:, 1, 3], G[:, 0, 3]))   # wrapped; differences via circular means (robust_ang)
        S.update(ok=ok, phase=ph, lift=(P[:, 2, 3]-z0)*1e3, tilt=np.degrees(np.arccos(np.clip(np.abs(P[:, 2, 2]), 0, 1))), ax=G[:, 2, 3]*1e3, az=az,
                 press=np.asarray(p['plunger_state']))
    return S


def robust(x, ok, i0, i1, end):
    """median of the confident values in the first / last 25 % (min 3 frames) of [i0, i1)"""
    n = max(3, (i1-i0)//4); sl = slice(i0, i0+n) if not end else slice(max(i0, i1-n), i1); v = x[sl][ok[sl]]
    return float(np.median(v)) if len(v) else np.nan


def robust_ang(x, ok, i0, i1, end):
    """circular mean (deg) of the confident values in the first / last 25 % of [i0, i1)"""
    n = max(3, (i1-i0)//4); sl = slice(i0, i0+n) if not end else slice(max(i0, i1-n), i1); v = np.radians(x[sl][ok[sl]])
    return float(np.degrees(np.arctan2(np.sin(v).mean(), np.cos(v).mean()))) if len(v) else np.nan


def runs(lab):
    b = np.flatnonzero(np.r_[True, lab[1:] != lab[:-1]]); return [(int(s), int(e)) for s, e in zip(b, np.r_[b[1:], len(lab)])]


def merge_short(lab, min_n):
    lab = lab.copy()
    for _ in range(5):
        R = runs(lab); changed = False
        for k, (s, e) in enumerate(R):
            if e-s >= min_n: continue
            left = lab[s-1] if s > 0 else None; right = lab[e] if e < len(lab) else None
            nb = left if (right is None or (left is not None and (R[k-1][1]-R[k-1][0]) >= (R[k+1][1]-R[k+1][0] if k+1 < len(R) else 0))) else right
            if nb is not None: lab[s:e] = nb; changed = True
        if not changed: break
    return lab


def segment(bundle, folder, take, kind):
    S = signals(bundle, folder); t = S['t']; n = len(t); has_obj = 'ok' in S; mn = int(round(TH['min_seg']/DT))
    mv = (S['v'] > TH['v_move']) | (S['v_win'] > TH['v_slow']); tn = (S['w'] > TH['w_turn']) | (S['w_win'] > TH['w_slow'])
    fg = (S['fa'] > TH['f_act']) | (S['fth'] > TH['th_act']) | (S['q_win'] > TH['q_slow'])
    base = np.where(mv, 'move', np.where(tn, 'turn', np.where(fg, 'fingers', 'still')))
    base = np.array(merge_short(base, mn), dtype=object)
    macro = np.array(['held']*n, dtype=object); ev = {}
    if has_obj:
        ok = S['ok']; fin = np.isfinite(S['lift'])
        # macro events from the pose file's own HELD phase + height, confidence NOT required (pickups 2 / 5 / 6 / 7 / 13 have no confident held frame)
        up = fin & (S['phase'] == 'HELD') & (S['lift'] > TH['lift_mm'])
        k_lift = next((k for k in range(n-6) if up[k:k+6].sum() >= 5), None)
        if k_lift is not None:
            j0 = max(0, k_lift-int(TH['grasp_back_s']/DT)); k_g = j0+int(np.argmin(S['clo'][j0:k_lift+1])); k_g = min(k_g, k_lift-mn)
            macro[:max(k_g, 0)] = 'pre'; macro[max(k_g, 0):k_lift] = 'grasp'; ev.update(grasp_s=float(t[max(k_g, 0)]), lift_s=float(t[k_lift]))
            down = fin & ((S['phase'] == 'REST') | (ok & (S['lift'] < TH['lift_mm']))) & (np.arange(n) > k_lift+int(1./DT))   # back on the table and stays there
            k_pl = next((k for k in np.flatnonzero(down) if ((S['phase'][k:] == 'HELD') & fin[k:] & (S['lift'][k:] > 2*TH['lift_mm'])).sum() < 3), None)
            if k_pl is not None: macro[int(k_pl):] = 'post'; ev['place_s'] = float(t[int(k_pl)])
        else: macro[:] = 'pre'
    else:   # hand only: grasp = the first large closure rise; release = the last large drop after it
        c = S['clo']; win = int(TH['rise_win']/DT); d = c[win:]-c[:-win]
        rises = np.flatnonzero(d > TH['rise']); drops = np.flatnonzero(d < -TH['rise'])
        if len(rises):
            k0 = int(rises[0]); k_g = k0+int(np.argmin(c[k0:k0+win])); k_top = k0+win
            macro[:k_g] = 'pre'; macro[k_g:k_top] = 'grasp'; ev['grasp_s'] = float(t[k_g])
            dr = drops[drops > k_top]
            if len(dr):
                k1 = int(dr[-1]); k_rel = k1+int(np.argmax(c[k1:k1+win])); macro[k_rel:] = 'post'; ev['release_s'] = float(t[k_rel])
        else: macro[:] = 'held'
    # finger-closure cycles inside held (gaiting / regrasp steps)
    hidx = np.flatnonzero(macro == 'held'); cyc = []
    if len(hidx):
        c = S['clo']; mins, _ = find_peaks(-c, prominence=TH['cyc_prom'], distance=int(TH['cyc_dist']/DT)); cyc = [int(m) for m in mins if macro[m] == 'held']
    # assemble the per-frame label
    lab = np.empty(n, dtype=object)
    for k in range(n):
        m, b = macro[k], base[k]
        if m == 'pre': lab[k] = {'move': 'reach', 'turn': 'reach', 'fingers': 'preshape', 'still': 'idle'}[b]
        elif m == 'grasp': lab[k] = {'rack': 'grasp_rack', 'twist': 'grasp_cap'}.get(kind, 'grasp_surface')
        elif m == 'post': lab[k] = {'move': 'retreat', 'turn': 'retreat', 'fingers': 'release', 'still': 'idle'}[b]
        else: lab[k] = {'move': 'transport', 'turn': 'twist' if kind == 'twist' else 'reorient', 'fingers': 'regrasp', 'still': 'hold'}[b]
    if has_obj and take in PRESS_OK:
        pr = (S['press'] == 1) & (macro == 'held')
        for a, b_ in PRESS_FALSE.get(take, []): pr &= ~((t >= a) & (t <= b_))
        pr = median_filter(pr.astype(int), 7) > 0; lab[pr] = 'press'
    # gait cycles: in held, a closure cycle [min_i, min_i+1) whose span is mostly regrasp / hold becomes one gait_step
    for a, b_ in zip(cyc[:-1], cyc[1:]):
        if b_-a > int(3./DT): continue
        seg = lab[a:b_]
        if np.isin(seg, ['regrasp', 'hold', 'reorient']).mean() > .6 and (macro[a:b_] == 'held').all(): lab[a:b_] = 'gait_step'
    lab = np.array(merge_short(lab, mn), dtype=object)
    # long active runs (> long_s; not hold / idle / gait) are cut at minima of the combined activity into pieces >= piece_s
    act = gaussian_filter1d(S['v']/TH['v_move']+S['w']/TH['w_turn']+S['fa']/TH['f_act']+S['q_win']/TH['q_slow'], 6.)
    cuts = set()
    for s0, e0 in runs(lab):
        if lab[s0] in ('hold', 'idle', 'gait_step') or (e0-s0)*DT <= TH['long_s']: continue
        pk, _ = find_peaks(-act[s0:e0], distance=int(TH['piece_s']/DT), prominence=.3)
        last = s0
        for q in pk:
            if q+s0-last >= int(TH['piece_s']/DT) and e0-(q+s0) >= int(TH['piece_s']/DT): cuts.add(int(q+s0)); last = q+s0
    # split consecutive gait steps at the cycle minima (merge_short / runs would join them)
    seg_id = np.zeros(n, int); sid = 0
    for k in range(1, n):
        if lab[k] != lab[k-1] or (lab[k] == 'gait_step' and k in cyc) or k in cuts: sid += 1
        seg_id[k] = sid
    out = []
    for s_ in range(sid+1):
        ix = np.flatnonzero(seg_id == s_); i0, i1 = int(ix[0]), int(ix[-1])+1; L = lab[i0]
        r = {'take': take, 'kind': kind, 't0': round(float(t[i0]), 2), 't1': round(float(t[min(i1, n-1)]), 2), 'label': L,
             'wrist_travel_mm': round(float(np.linalg.norm(S['wp'][min(i1, n-1)]-S['wp'][i0])*1e3), 1), 'wrist_dz_mm': round(float((S['wp'][min(i1, n-1), 2]-S['wp'][i0, 2])*1e3), 1),
             'closure_change_rad': round(float(S['clo'][min(i1, n-1)]-S['clo'][i0]), 3)}
        r['dur'] = round(r['t1']-r['t0'], 2)
        if has_obj:
            ok = S['ok']; d = lambda x: robust(x, ok, i0, i1, True)-robust(x, ok, i0, i1, False)
            da = robust_ang(S['az'], ok, i0, i1, True)-robust_ang(S['az'], ok, i0, i1, False); da = (da+180.) % 360.-180. if np.isfinite(da) else da
            r.update(d_lift_mm=round(d(S['lift']), 1), d_tilt_deg=round(d(S['tilt']), 1), d_axial_mm=round(d(S['ax']), 1), d_azimuth_deg=round(float(da), 1),
                     obj_conf_frac=round(float(ok[i0:i1].mean()), 2))
            if L == 'transport' and macro[i0] == 'held' and (ev.get('lift_s') is not None) and r['t0'] <= ev['lift_s']+1.5 and not any(o['label'] == 'lift' for o in out) \
                    and (r['d_lift_mm'] > 20 or r['wrist_dz_mm'] > 25): r['label'] = 'lift'   # wrist rise covers takes without confident pipette frames
            if L in ('transport', 'hold') and ev.get('place_s') is not None and r['t1'] >= ev['place_s']-1.5 and r['t0'] < ev['place_s']+.2 and (r['d_lift_mm'] < -20 or r['wrist_dz_mm'] < -40): r['label'] = 'place'
            if L in ('gait_step', 'regrasp'):
                sub = []
                if np.isfinite(r['d_axial_mm']) and abs(r['d_axial_mm']) >= 10: sub.append('slide %s' % ('up' if r['d_axial_mm'] > 0 else 'down'))
                if np.isfinite(r['d_azimuth_deg']) and abs(r['d_azimuth_deg']) >= 15: sub.append('roll')
                r['detail'] = ' + '.join(sub) if sub else ('adjust' if r['obj_conf_frac'] > .3 else 'unknown (pipette occluded)')
            if L == 'reorient' and np.isfinite(r['d_tilt_deg']) and abs(r['d_tilt_deg']) >= 10: r['detail'] = 'toward upright' if r['d_tilt_deg'] < 0 else 'tilt down'
        elif kind == 'rack' and L == 'transport' and ev.get('grasp_s') is not None and r['t0'] <= ev['grasp_s']+5. and not any(o['label'] == 'extract' for o in out): r['label'] = 'extract'
        if L in ('regrasp', 'hold') and out and out[-1]['label'] == 'place' and r['closure_change_rad'] < -.08: r['label'] = 'release'; r.pop('detail', None)
        out.append(r)
    if kind == 'rack':   # the last downward transport puts the pipette back on the rail
        down = [o for o in out if o['label'] == 'transport' and o['wrist_dz_mm'] < -25 and o['t0'] > out[-1]['t1']-6.]
        if down: down[-1]['label'] = 'place_rack'
    return out, ev, S, lab


def main():
    p = argparse.ArgumentParser(); p.add_argument('bundle', type=Path); p.add_argument('out', type=Path); A = p.parse_args()
    takes = [(f'left_pipette_pickup_{i}', f'pickup_{i}', 'pickup') for i in range(1, 17)]+[(f'left_pipette_rotate_{i}', f'rotate_{i}', 'rotate') for i in (1, 2, 4)]
    takes += [(f'left_pipette_vertical_{i}', f'vertical_{i}', 'vertical') for i in (1, 2)]+[(f'left_pipette_rack_pickup_{i}', f'rack_pickup_{i}', 'rack') for i in range(1, 6)]
    takes += [(f'cap_twist_{i}', f'cap_twist_{i}', 'twist') for i in range(1, 11)]
    allseg = []; events = {}
    for folder, take, kind in takes:
        seg, ev, _, _ = segment(A.bundle, folder, take, kind); allseg += seg; events[take] = ev
    A.out.parent.mkdir(parents=True, exist_ok=True); A.out.write_text(json.dumps({'thresholds': TH, 'events': events, 'segments': allseg}, indent=1)+'\n')
    import csv
    keys = ['take', 'kind', 't0', 't1', 'dur', 'label', 'detail', 'wrist_travel_mm', 'wrist_dz_mm', 'closure_change_rad', 'd_lift_mm', 'd_tilt_deg', 'd_axial_mm', 'd_azimuth_deg', 'obj_conf_frac']
    with open(A.out.with_suffix('.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); [w.writerow({k: r.get(k, '') for k in keys}) for r in allseg]
    from collections import Counter
    cnt = Counter(r['label'] for r in allseg); dur = {k: round(float(np.median([r['dur'] for r in allseg if r['label'] == k])), 2) for k in cnt}
    print('segments', len(allseg), 'over', len(takes), 'takes'); [print('  %-14s %4d  median %.2f s' % (k, v, dur[k])) for k, v in cnt.most_common()]


if __name__ == '__main__':
    main()
