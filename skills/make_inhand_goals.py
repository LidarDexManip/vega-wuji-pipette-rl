"""(12-06, user: "from those basic grasps at different locations of the pipette you previously generated, use AMP to copy one type of motion
(vertical, rotate or flip) ... to a nearby hand pose on the pipette (the same grasp pose but with the pipette in hand moved 0.3-3 cm
vertically or 5 to 45 degree in yaw along the axis, or 180 degree flipped) as the final goal pose"; then: "use one policy to learn motion to
all different new pose. We don't need to do regrasp for now. ... the wrist doesn't move too much during the motion and at the beginning and
final the wrist should at the same position in the world coordinate")

Goal grips for the in-hand goal policy (skills/inhand_goal.py). For every settled basic-pose start of skills/data/skill_starts_hp.npz
(make_skill_starts.py --hand-pose) the start relation L0 = pipette pose in the wrist frame is moved IN THE HAND, the wrist staying where it is:
  axial   the pipette slides along its own axis: the pipette z at the fist (the grip "part") changes by d (mm), |d| ~ U(3, 10) and U(10, 30)
  roll    the pipette turns about its barrel axis by a (deg), |a| ~ U(5, 15) and U(15, 45)
  flip    the pipette is reversed in the hand: 180 deg about its x axis through the barrel point at the fist (part kept)
(random signs; a failed fit is retried once with the other sign). The moved relation is then fitted with the same basic holding pose
(hand_pose_grip.HandFit: 2 shifts across the axis + 2 tilts about the fist point + 20 finger offsets from the basic pose; palm + 5 distal links
touch, nothing deeper than 0.2 mm, cage gap <= 150 deg), so the goal is again "the same grasp pose" with the pipette in the hollow of the fist.
The fit's cross-axis shift / tilt are bounded (--shift-mm 5, --tilt-deg 5) so the goal stays the requested relation; they leave the axial /
roll / flip change in place (achieved change measured as: axial = pipette z at the fist; roll = twist about the pipette axis).
Output per goal: start index, kind (0 axial, 1 roll, 2 flip), value (mm / deg; 180 for flip), goal relation L (4x4, wrist frame), goal fingers
(20, scene order of the r_* actuators), fit stats, and the achieved change (part / roll of the fitted relation vs the start's).
   python -I skills/make_inhand_goals.py tasks/task_p01L4vtec_left_take4 skills/data/skill_starts_hp.npz skills/data/inhand_goals.npz"""
import argparse, json, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np, mujoco
sys.path.insert(0, str(Path(__file__).resolve().parent))
from hand_pose_grip import HandFit, load_pose

G = {}


def twist_deg(La, Lb):   # rotation of Lb vs La about the pipette's own z axis (twist part of La^T Lb, pipette frame)
    R = La[:3, :3].T@Lb[:3, :3]; return float(np.degrees(np.arctan2(R[1, 0]-R[0, 1], R[0, 0]+R[1, 1])))


def axial_mm(hf, La, Lb):   # pipette z at the fist (barrel point nearest the fist centre) in Lb minus in La
    return (hf.part(Lb)[0]-hf.part(La)[0])*1e3


def _init(task, csv, squeeze, max_gap, shift_mm=5., tilt_deg=5., ax_r=((3, 10), (10, 30)), ro_r=((5, 15), (15, 45)), kinds=(0, 1, 2), both_signs=False):
    m = mujoco.MjModel.from_xml_path(str(Path(task)/'scene.xml')); acts = [m.actuator(i).name for i in range(m.nu)]
    fin = [i for i, n in enumerate(acts) if n.startswith('r_')]; qa = np.array([m.jnt_qposadr[m.actuator_trnid[i, 0]] for i in fin])
    fn = [acts[i] for i in fin]; base = load_pose(csv, fn)
    hf = HandFit(m, mujoco.MjData(m), qa, fn, base, squeeze=squeeze, max_gap=max_gap); hf.shift_max, hf.tilt_max = shift_mm*1e-3, np.radians(tilt_deg)
    G.update(m=m, hf=hf, fn=fn, ax_r=ax_r, ro_r=ro_r, kinds=tuple(kinds), both=bool(both_signs))


def _rel(hf, q):
    hf.d.qpos[:] = q; mujoco.mj_kinematics(hf.m, hf.d); return np.linalg.inv(hf.T(hf.wb))@hf.T(hf.ob)


def job(a):
    j, q, seed = a; hf = G['hf']; rng = np.random.default_rng(seed); out = []
    hf.use_arm(q); L0 = _rel(hf, q); z0, _ = hf.part(L0); r0 = hf.roll(L0); W = hf.T(hf.wb).copy(); P0 = W@L0   # wrist / pipette in the world at the start
    specs = [(0, rng.uniform(*r_)) for r_ in G['ax_r']]+[(1, rng.uniform(*r_)) for r_ in G['ro_r']]+[(2, 180.)]
    for kind, mag in specs:
        if kind not in G['kinds']: continue
        signs = [1., -1.] if rng.random() < .5 else [-1., 1.]
        if kind == 2: signs = [1.]
        for sg in signs:
            v = sg*mag; t0 = time.time()
            if kind == 0: Lg = hf.slide(L0, -v*1e-3)   # part (pipette z at the fist) changes by +v mm
            elif kind == 1: Lg = hf.turn(L0, np.radians(v))
            else: Lg = hf.flip(L0, z0)
            f = hf.fit(Lg)
            rec = dict(j=j, kind=kind, value=float(v), L=f['L'], q=f['qf'], ok=bool(f['ok']), touch=bool(f['touch']), deep_mm=f['deep']*1e3, gap=f['gap'], cost=f['cost'],
                       d_part_mm=axial_mm(hf, L0, f['L']), d_roll_deg=twist_deg(L0, f['L']), x=f['x'], s=time.time()-t0, L_req=Lg,
                       dev_deg=float(np.degrees(np.arccos(np.clip((np.trace(Lg[:3, :3].T@f['L'][:3, :3])-1)/2, -1, 1)))), dev_mm=float(np.linalg.norm(f['L'][:3, 3]-Lg[:3, 3])*1e3),
                       dz_world_mm=float(((W@f['L'])[2, 3]-P0[2, 3])*1e3), axis_up=float(P0[2, 2]))   # (12-07) world height change of the pipette origin; world z of its axis at the start
            out.append(rec)
            if f['ok'] and not G['both']: break
    return j, L0, out


def main():
    p = argparse.ArgumentParser(); p.add_argument('task', type=Path); p.add_argument('starts', type=Path); p.add_argument('out', type=Path)
    p.add_argument('--hand-pose', default='skills/data/wuji_left_hand_pose_20261204_164600.csv'); p.add_argument('--procs', type=int, default=30)
    p.add_argument('--limit', type=int, default=0); p.add_argument('--seed', type=int, default=0); p.add_argument('--squeeze', type=float, default=.15)
    p.add_argument('--max-gap', type=float, default=150.); p.add_argument('--shift-mm', type=float, default=5.); p.add_argument('--tilt-deg', type=float, default=5.)
    p.add_argument('--axial-mm', default='3,10,10,30', help='(12-06) axial goal ranges, pairs lo,hi (one goal per range)'); p.add_argument('--roll-deg', default='5,15,15,45', help='roll goal ranges, pairs lo,hi')
    p.add_argument('--kinds', default='axial,roll,flip', help='(12-07) goal kinds to generate'); p.add_argument('--both-signs', action='store_true', help='(12-07) keep a goal for EACH sign that fits (else the first that fits)')
    A = p.parse_args(); pr = lambda s_: tuple(tuple(float(v) for v in s_.split(',')[i:i+2]) for i in range(0, len(s_.split(',')), 2)); A.ax_r, A.ro_r = pr(A.axial_mm), pr(A.roll_deg)
    A.kinds_i = tuple(('axial', 'roll', 'flip').index(k) for k in A.kinds.split(','))
    S = np.load(A.starts, allow_pickle=True); Q = S['qpos']; n = len(Q) if not A.limit else min(A.limit, len(Q))
    jobs = [(j, Q[j], A.seed*100003+j) for j in range(n)]; t0 = time.time()
    with Pool(A.procs, initializer=_init, initargs=(str(A.task), A.hand_pose, A.squeeze, A.max_gap, A.shift_mm, A.tilt_deg, A.ax_r, A.ro_r, A.kinds_i, A.both_signs)) as pool: res = pool.map(job, jobs, chunksize=2)
    L0 = np.zeros((n, 4, 4)); recs = []
    for j, L, out in res: L0[j] = L; recs += out
    ok = np.array([r['ok'] for r in recs]); kinds = np.array([r['kind'] for r in recs])
    keep = [r for r in recs if r['ok']]
    arr = {k: np.array([r[k] for r in keep]) for k in ('j', 'kind', 'value', 'L', 'q', 'deep_mm', 'gap', 'cost', 'd_part_mm', 'd_roll_deg', 'x', 'L_req', 'dev_deg', 'dev_mm', 'dz_world_mm', 'axis_up')}
    _init(str(A.task), A.hand_pose, A.squeeze, A.max_gap, A.shift_mm, A.tilt_deg, A.ax_r, A.ro_r, A.kinds_i, A.both_signs)
    rep = {'starts': str(A.starts), 'n_starts': n, 'kinds': A.kinds, 'both_signs': A.both_signs, 'axial_mm_ranges': A.ax_r, 'roll_deg_ranges': A.ro_r, 'fits': len(recs), 'ok': int(ok.sum()), 'minutes': round((time.time()-t0)/60, 1), 'finger_names': G['fn'],
           'per_kind_ok': {nm: [int((ok & (kinds == k)).sum()), int((kinds == k).sum())] for k, nm in enumerate(('axial', 'roll', 'flip'))},
           'fit_s_p50': round(float(np.median([r['s'] for r in recs])), 2)}
    starts_with = {nm: int(len(set(arr['j'][arr['kind'] == k].tolist()))) for k, nm in enumerate(('axial', 'roll', 'flip'))}; rep['starts_with_goal'] = starts_with
    for k, nm in enumerate(('axial', 'roll', 'flip')):
        s = arr['kind'] == k
        if not s.any(): continue
        req = arr['value'][s]; got = arr['d_part_mm'][s] if k == 0 else arr['d_roll_deg'][s]
        rep[nm] = {'request_abs_p10_50_90': np.percentile(np.abs(req), [10, 50, 90]).round(1).tolist(), 'n': int(s.sum()), 'n_world_up': int((arr['dz_world_mm'][s] > 0).sum()),
                   'dz_world_mm_p10_50_90': np.percentile(arr['dz_world_mm'][s], [10, 50, 90]).round(1).tolist(), 'axis_up_p10_50_90': np.percentile(arr['axis_up'][s], [10, 50, 90]).round(2).tolist(),
                   'achieved_minus_request_p50_90': (np.percentile(np.abs(got-req), [50, 90]).round(1).tolist() if k < 2 else None),
                   'finger_offset_rms_deg_p50': round(float(np.degrees(np.median(np.sqrt((arr['x'][s][:, 4:]**2).mean(1))))), 1),
                   'shift_mm_p50': round(float(np.median(np.hypot(arr['x'][s][:, 0], arr['x'][s][:, 1]))*1e3), 1),
                   'tilt_deg_p50': round(float(np.degrees(np.median(np.hypot(arr['x'][s][:, 2], arr['x'][s][:, 3])))), 1),
                   'fit_vs_requested_relation_p50_90': {'deg': np.percentile(arr['dev_deg'][s], [50, 90]).round(1).tolist(), 'mm': np.percentile(arr['dev_mm'][s], [50, 90]).round(1).tolist()}}
    np.savez_compressed(A.out, info=json.dumps(rep), L0=L0, **arr)
    Path(str(A.out).replace('.npz', '.log')).write_text(json.dumps(rep, indent=1)+'\n'); print(json.dumps(rep, indent=1))


if __name__ == '__main__':
    main()
