"""(12-12, user: "Divide the two clips we have retargeted so far to four categories: slide up, slide down, rotation clockwise, rotation
anticlockwise, to huggingface") Cut retargeted takes into category clips and lay them out as a dataset folder:
   OUT/<category>/<clip id>/motion.npz               the retarget + pipette + human hand over the clip's frames (30 fps, take frame numbers kept)
   OUT/<category>/<clip id>/{ref,start,goal}.npz     the RL reference of the clip (skills/data/video_<NAME>_<label>_*.npz from build_refs.sh)
   OUT/clips.csv, OUT/clips.json                     one row per clip with the measured motion, so a wrong label shows
Categories and their sign (robot LEFT-hand frame, the retarget's frame; see the skill's Step 3):
   slide_up                 the hand moves up the pipette, toward the plunger     palm along the pipette +z  > +MIN_MM
   slide_down               the hand moves toward the tip                         palm along the pipette +z  < -MIN_MM
   rotation_anticlockwise   the pipette turns ccw vs the hand, seen from the plunger end   twist > +MIN_DEG
   rotation_clockwise       the same, cw                                                    twist < -MIN_DEG
The script refuses a clip whose measured motion contradicts its category. Videos are not made here (render_video_ref.py, ffmpeg; SKILL.md Step 7).
   hf_export.py CLIPS.json OUT
CLIPS.json: {"takes": [{"id": "take1", "recording": "20261211_140035_dual", "name": "dual", "ret": "skills/data/video_dual_src/ret_dual.npz",
   "pip": "skills/data/video_dual_src/pip_world.npz", "clips": [["slide_down", "slide_down1", 52, 290], ["rotation_clockwise", "rot_cw", 965, 1625]]}]}
   (clip = [category, label of the reference built by build_refs.sh, first frame, end frame (exclusive)]; paths relative to the repo root)"""
import csv, json, re, shutil, sys
from pathlib import Path
import numpy as np
from scipy.ndimage import median_filter, gaussian_filter1d
from scipy.spatial.transform import Rotation as Rot
ROOT = Path(__file__).resolve().parents[2]; MIN_MM, MIN_DEG, MIN_CLOSE = 15., 20., 10.   # MIN_DEG was 120 until 12-17 (take d1217t05 turns only 32 and 56 deg)
SIGN = dict(slide_up=('slide', 1), slide_down=('slide', -1), rotation_anticlockwise=('twist', 1), rotation_clockwise=('twist', -1),
            pinch_to_grasp=('closure', -1), grasp_to_pinch=('closure', 1),   # (12-17) closure = mean distance of the human index..little tips from the palm centre: shrinks into a fist
            regrasp_to_fist=('closure', -1), regrasp_to_pinch=('closure', 1))   # the 12-17 names of the two above (renamed 12-18, user: "from pinch ... to grasp ... and the reverse")
# (12-18, user) pinch = all five fingertips on the pipette while the palm is hollow; grasp = the palm on the pipette. Checked on the Wuji hand of the retarget
# (diag [1:6] distal gaps, [11] palm plate gap): a pinch_to_grasp clip must start in a pinch and end in a grasp, grasp_to_pinch the reverse.
TIP_MM, HOLLOW_MM, PALM_MM = 1.5, 15., 1.0
GRIP_ENDS = dict(pinch_to_grasp=('pinch', 'grasp'), grasp_to_pinch=('grasp', 'pinch'))


def grip_state(dg, f):
    if dg.shape[1] <= 11: return ''
    return 'pinch' if (dg[f, 1:6] < TIP_MM).all() and dg[f, 11] > HOLLOW_MM else 'grasp' if dg[f, 11] < PALM_MM else 'other'

FING = ['thumb', 'index', 'middle', 'ring', 'little']
# the retarget is the mirror image of the recorded right hand: a slide keeps its direction, a rotation shows the opposite one in the recording
SEEN = dict(slide_up='slide up', slide_down='slide down', rotation_anticlockwise='rotation clockwise', rotation_clockwise='rotation anticlockwise',
            regrasp_to_fist='pinch to fist', regrasp_to_pinch='fist to pinch', pinch_to_grasp='pinch to grasp', grasp_to_pinch='grasp to pinch')


def T44(x):
    T = np.tile(np.eye(4), (len(x), 1, 1)); T[:, :3, :3] = Rot.from_rotvec(x[:, :3]).as_matrix(); T[:, :3, 3] = x[:, 3:6]; return T


def twist_of(R):   # unwrapped turn (deg) of the pipette about its +z relative to the wrist, from wrist-in-pipette rotations R (n, 3, 3); + = ccw from the plunger end
    rel = np.einsum('ij,nkj->nik', R[0], R); return np.degrees(np.unwrap(np.arctan2(rel[:, 1, 0]-rel[:, 0, 1], rel[:, 0, 0]+rel[:, 1, 1])))


def main():
    cfg = json.load(open(sys.argv[1])); out = Path(sys.argv[2]); rows = []
    for tk in cfg['takes']:
        Z = np.load(ROOT/tk['ret'], allow_pickle=True); P = np.load(ROOT/tk['pip'], allow_pickle=True); fps = float(Z['fps']); assert (Z['frames'] == P['frames']).all()
        Tw = T44(Z['touch']); Tp = T44(Z['press']); To = T44(P['x']); tw = median_filter(twist_of(Tw[:, :3, :3]), 9, mode='nearest')
        palm = gaussian_filter1d(Z['human_j'][:, [0, 5, 9, 13, 17], 2].mean(1)*1e3, 3., mode='nearest'); count = {}
        H = Z['human_j']; clo = gaussian_filter1d(np.linalg.norm(H[:, [8, 12, 16, 20]]-H[:, [0, 5, 9, 13, 17]].mean(1)[:, None], axis=2).mean(1)*1e3, 3., mode='nearest')
        dg = Z['diag']   # retarget.py diagnostics of the touch solution: [0] deepest hand point vs the pipette surface (mm, - = inside), [1:6] distal link gap per finger, [10] Wuji vs human fingertips (mm)
        for cat, label, a, b in tk['clips']:
            pc = re.search(r'_([pc])(\d+)$', label); piece = int(pc.group(2)) if pc else 0   # (12-18) label X_pK = piece K of a clip split to <= 5 s, X_cK = group K of three gait cycles of a rotation: id <take>_<cat>_<n>_pK / _cK, n counts the unsplit windows
            if piece <= 1: count[cat] = count.get(cat, 0)+1
            cid = '%s_%s_%d' % (tk['id'], cat, count[cat]) + ('_%s%d' % (pc.group(1), piece) if piece else ''); d = out/cat/cid; d.mkdir(parents=True, exist_ok=True); s = slice(a, b)
            g0, g1 = grip_state(Z['diag'], a), grip_state(Z['diag'], b-1)
            if cat in GRIP_ENDS: assert (g0, g1) == GRIP_ENDS[cat], '%s: labelled %s but the Wuji hand is in %s at the first and %s at the last frame' % (cid, cat, g0, g1)
            dz, dt, dc = float(palm[b-1]-palm[a]), float(tw[b-1]-tw[a]), float(clo[b-1]-clo[a]); kind, sg = SIGN[cat]
            assert dict(slide=sg*dz > MIN_MM, twist=sg*dt > MIN_DEG, closure=sg*dc > MIN_CLOSE)[kind], '%s: labelled %s but the palm moves %+.1f mm, the twist is %+.1f deg, the closure changes %+.1f mm' % (cid, cat, dz, dt, dc)
            pre = ROOT/('skills/data/video_%s_%s' % (tk['name'], label)); R = np.load(str(pre)+'_ref.npz', allow_pickle=True); rm = json.loads(str(R['meta']))
            assert rm['window'] == [a, b], '%s: the reference %s was built for frames %s, not %d:%d' % (cid, pre.name, rm['window'], a, b)
            rtw = twist_of(np.transpose(R['LR'], (0, 2, 1))); st = rm['start']
            meta = dict(clip=cid, category=cat, take=tk['id'], recording=tk['recording'], frames=[a, b], fps=fps, seconds=round((b-a)/fps, 2), slide_mm=round(dz, 1), twist_deg=round(dt, 1), closure_change_mm=round(dc, 1), grip_first_frame=g0, grip_last_frame=g1,
                        frame='robot LEFT hand = mirror image of the recorded right hand; pipette frame (scene body right_object): +z along the pipette toward the plunger, hook and ejector on the +-x sides',
                        source=dict(retarget=tk['ret'], pipette=tk['pip'], reference=pre.name))
            np.savez_compressed(d/'motion.npz', fps=fps, frames=Z['frames'][s], wrist_T=Tw[s].astype(np.float32), finger_q=Z['touch'][s, 6:].astype(np.float32), wrist_T_press=Tp[s].astype(np.float32),
                                finger_q_press=Z['press'][s, 6:].astype(np.float32), finger_names=Z['finger_names'], contact=Z['contact'][s], contact_names=np.array(FING), tip_gap_mm=Z['tip_gap_mm'][s].astype(np.float32),
                                human_joints=Z['human_j'][s].astype(np.float32), pipette_T_world=To[s].astype(np.float32), slide_mm=(palm[s]-palm[a]).astype(np.float32), twist_deg=(tw[s]-tw[a]).astype(np.float32),
                                solve_cost=Z['touch_cost'][s].astype(np.float32), penetration_mm=dg[s, 0].astype(np.float32), distal_gap_mm=dg[s, 1:6].astype(np.float32), tip_error_mm=dg[s, 10].astype(np.float32), meta=json.dumps(meta),
                                **(dict(palm_plate_gap_mm=dg[s, 11].astype(np.float32), deepest_contact_mujoco_mm=dg[s, 12].astype(np.float32)) if dg.shape[1] > 12 else {}))   # fast-path retarget (retarget2.py) only
            for k in ('ref', 'start', 'goal'): shutil.copyfile(str(pre)+'_%s.npz' % k, d/('%s.npz' % k))
            rows.append(dict(clip=cid, category=cat, recorded_right_hand_video_shows=SEEN[cat], take=tk['id'], recording=tk['recording'], frame_start=a, frame_end=b, seconds=meta['seconds'], slide_mm=meta['slide_mm'], twist_deg=meta['twist_deg'], closure_change_mm=meta['closure_change_mm'], grip_first_frame=g0, grip_last_frame=g1,
                             fingers_touching_first_frame=int(Z['contact'][a].sum()), fingers_touching_last_frame=int(Z['contact'][b-1].sum()), five_finger_contact_share=round(float(Z['contact'][s].all(1).mean()), 2), deepest_penetration_mm=round(float(-dg[s, 0].min()), 1),
                             contact_gap_p95_mm=round(float(np.percentile(dg[s, 1:6][Z['contact'][s]], 95)), 1), fingertip_error_p50_mm=round(float(np.median(dg[s, 10])), 1),
                             ref_steps_50hz=len(R['qf']), ref_axial_mm=rm['axial_mm'], ref_twist_deg=round(float(rtw[-1]-rtw[0]), 1), ref_arm_ik_max_mm=rm['wrist']['ik_max_mm'], ref_start_drift_mm=st['drift_mm'], ref_start_drift_deg=st['drift_deg'],
                             ref_start_links_touching=' '.join(c.replace('right_', '').replace('_finger', '') for c in st['contacts']), palm_plate_gap_p50_mm=round(float(np.median(dg[s, 11])), 1) if dg.shape[1] > 12 else '', folder='%s/%s' % (cat, cid), reference_label='video_%s_%s' % (tk['name'], label)))
            print('%-34s frames %4d:%-4d %5.1f s | slide %+7.1f mm | twist %+8.1f deg | ref: axial %+7.1f mm, twist %+8.1f deg, IK %.2f mm, start drift %.1f mm %.1f deg' % (cid, a, b, meta['seconds'], dz, dt, rm['axial_mm'], rows[-1]['ref_twist_deg'], rm['wrist']['ik_max_mm'], st['drift_mm'], st['drift_deg']))
    order = list(SIGN); rows.sort(key=lambda r: (order.index(r['category']), r['clip']))
    with open(out/'clips.csv', 'w', newline='') as f: w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    json.dump(rows, open(out/'clips.json', 'w'), indent=1); print('wrote', len(rows), 'clips ->', out, '|', {c: sum(r['category'] == c for r in rows) for c in order})


if __name__ == '__main__': main()
