"""(12-03, plan phase B, approach B2; user: "could you do B2 approach for phase B") Per-start references for residual RL from an in-hand grip
to the v15m hold, stitched from the glove demos and from JsctRhf rollouts that reach v15m.

Why the rollouts: no held demo frame reaches the v15m grip (v15m axial +75 mm vs demo p95 <= +58 mm; pipette axis in the wrist frame 27-51 deg
off in median), so a demo-only chain cannot end at v15m. The JsctRhf 2e8 teacher does reach it in simulation (rollouts recorded by
rl/record_pickup.py --full --save-tick from 3.3 s; skills/data/tails_jsct_dr.npz). Those rollouts ("tails") are the last piece of every
reference: physically valid, ending at the frame closest to v15m.

Grip graph (10 Hz nodes):
  demo nodes   speed-1 frames of the pipette takes inside HELD-type segments with a confident pipette pose; sequential edges inside a take
  tail nodes   rollout frames from the lift (>= tail_from_s) to the rollout's goal frame (closest to v15m in [goal_lo_s, goal_hi_s]); terminal
  transitions  demo node -> any node with a similar grip: roll-invariant features = wrist axial / radial position in the pipette frame,
               pipette axis in the wrist frame, 20 finger joints (scaled: 10 mm, 10 mm, 10 deg, 0.1 rad RMS); cost blend_s0 + blend_k x distance
Dijkstra from the terminals gives every node its cost-to-go (seconds) and successor.

References (50 Hz), per start:
  demo start   (skills/skill_starts.npz state) its node's path: demo pieces play the demo wrist motion anchored at the current reference wrist
               pose (full rotation: continuous wrist; arm by damped least-squares IK, warm-started) and the demo fingers; at every transition the
               wrist holds while the fingers blend (smoothstep); into a tail the arm joints and fingers blend to the tail's command, then the
               tail's executed command (arm: streamed target before the lag model; fingers: ctrl) plays to its goal frame
  tail start   a rollout state (qpos, qvel) at a time in [tail_from_s, goal - 0.2 s]: the rest of that rollout
  both         end with hold_s of the goal-frame command
Stored per frame: the active-side command (27), the reference pipette pose (world; demo pieces: the demo pipette under the wrist anchor,
roll about the pipette axis unreliable), reference grip features (axial, radial, axis in the wrist frame; demo pieces: the start grip plus the
demo's change since the piece start). Per reference: start qpos / qvel / command, offset, length, goal_from (first frame where the goal reward
applies: the tail's 5.0 s, as JsctRhf's goal.from_s), kind, cost-to-go.
   .venv-rl-head/bin/python -I skills/build_b2_refs.py tasks/task_p01L4vtec_left_take4 skills/data/b2_refs.npz

(12-04, user: "Did you consider adding the hand rotate motion to rotate the pipette along the central axis" -> "sure, do these suggestions")
Roll about the pipette axis (= azimuth of the wrist position about the axis, pipette frame; v15m -162 deg) is part of the plan:
  - starts: skills/data/skill_starts_roll.npz (make_skill_starts.py --roll-offsets): each demo grip at set rolls, exact in simulation
  - demo pieces keep the roll, except the gait window (first to last gait_step) of the rotate takes whose demo roll turns steadily
    (rotate_1, rotate_2): there the roll turns at the take's mean rate (pipette-estimate net change over the window / its duration; the
    per-step estimates are too noisy to use)
  - graph state = (demo node, roll bin of --roll-bin deg) in a frame co-rotating with the take's planned roll, so sequential edges keep the
    bin; a transition keeps the roll (one rounding to the bin); a tail can be entered only within --roll-tol of its exact roll
  - reference pipette pose in demo pieces: the demo pipette under the wrist anchor, turned about its own axis to the planned roll
  - per frame `roll` (deg vs v15m) for the roll reward / VOC; per reference roll0, roll_off (start class), roll_need (planned demo turn)
   .venv-rl-head/bin/python -I skills/build_b2_refs.py tasks/task_p01L4vtec_left_take4 skills/data/b2_refs_roll.npz --starts skills/data/skill_starts_roll.npz

(12-05, user: "rotate_1 and rotate_2 are same, they have the same rotation hand motion" / "they should be one skill, also each rotation could
have some little different rate of pipette rotation") --roll-model cycle (default): the takes in --rotate-skill are one skill (finger posture
<= 6 deg apart, first finger PC cosine 0.99, 12 / 13 cycles at 1.6 / 1.8 s; rotate_4 is a different motion: 13 deg apart, 1.0 s cycles). The
pipette turns per finger cycle, not per second: cycles = peaks of the skill's first finger PC inside the gait window (the fingers keep cycling
through the segments labelled transport / reorient there); turn per cycle = pooled demo estimate (sum of net turns / sum of cycles, the
per-take rates -23 / -32 deg/s were estimate noise) unless --turn-per-cycle; each cycle x U(1 -/+ --cycle-jitter) (seeded); linear inside a
cycle, the partial cycles at the window ends pro rata. --roll-model rate = the 12-04 per-take mean rate.
   .venv-rl-head/bin/python -I skills/build_b2_refs.py tasks/task_p01L4vtec_left_take4 skills/data/b2_refs_cyc.npz --starts skills/data/skill_starts_roll.npz"""
import argparse, json, os
from pathlib import Path
from multiprocessing import Pool
import numpy as np, mujoco
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.ndimage import median_filter, gaussian_filter1d
from scipy.signal import find_peaks
from scipy.spatial.transform import Rotation as Rot

ROOT = Path(__file__).resolve().parents[1]
HELD = {'lift', 'transport', 'reorient', 'regrasp', 'gait_step', 'hold', 'press'}
V15 = ROOT/'tracker/grips/p01_left4v_final_v15m.npz'
SIG = dict(a=.01, r=.01, u=np.radians(10.), q=.1)
G = {}   # per-process model


def _init(task):
    m = mujoco.MjModel.from_xml_path(str(Path(task)/'scene.xml')); d = mujoco.MjData(m)
    acts = [m.actuator(i).name for i in range(m.nu)]; arm = [acts.index(f'R_arm_j{j}') for j in range(1, 8)]; fin = [i for i, n in enumerate(acts) if n.startswith('r_')]
    qa = np.array([m.jnt_qposadr[m.actuator_trnid[i, 0]] for i in range(m.nu)]); va = np.array([m.jnt_dofadr[m.actuator_trnid[i, 0]] for i in range(m.nu)])
    lo = m.jnt_range[m.actuator_trnid[arm, 0], 0]+.1; hi = m.jnt_range[m.actuator_trnid[arm, 0], 1]-.1
    G.update(m=m, d=d, acts=acts, arm=arm, fin=fin, qa=qa, va=va, lo=lo, hi=hi, wb=m.body('right_wrist').id, ob=m.body('right_object').id)


def fk(q):
    m, d = G['m'], G['d']; d.qpos[:] = q; mujoco.mj_kinematics(m, d)
    W = np.eye(4); W[:3, :3] = d.xmat[G['wb']].reshape(3, 3); W[:3, 3] = d.xpos[G['wb']]
    O = np.eye(4); O[:3, :3] = d.xmat[G['ob']].reshape(3, 3); O[:3, 3] = d.xpos[G['ob']]; return W, O


def log_rot(R):
    c = np.clip((np.trace(R)-1)/2, -1, 1); th = np.arccos(c)
    if th < 1e-6: return np.zeros(3)
    return th/(2*np.sin(th))*np.array([R[2, 1]-R[1, 2], R[0, 2]-R[2, 0], R[1, 0]-R[0, 1]])


def exp_rot(v):
    th = np.linalg.norm(v)
    if th < 1e-9: return np.eye(3)
    k = v/th; K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]]); return np.eye(3)+np.sin(th)*K+(1-np.cos(th))*K@K


def ik(T, q, iters=60):
    """damped least squares on the right (= physical left) arm, warm start q (full qpos); returns qpos, err mm, err deg"""
    m, d = G['m'], G['d']; q = q.copy(); jp = np.zeros((3, m.nv)); jr = np.zeros((3, m.nv)); dofs = G['va'][G['arm']]; qadr = G['qa'][G['arm']]
    for _ in range(iters):
        d.qpos[:] = q; mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
        p = d.xpos[G['wb']]; R = d.xmat[G['wb']].reshape(3, 3); ep = T[:3, 3]-p; er = log_rot(T[:3, :3]@R.T)
        if np.linalg.norm(ep) < 5e-4 and np.linalg.norm(er) < np.radians(.3): break
        mujoco.mj_jacBody(m, d, jp, jr, G['wb']); J = np.r_[jp[:, dofs], .3*jr[:, dofs]]; e = np.r_[ep, .3*er]
        dq = J.T@np.linalg.solve(J@J.T+1e-4*np.eye(6), e); q[qadr] = np.clip(q[qadr]+np.clip(dq, -.2, .2), G['lo'], G['hi'])
    d.qpos[:] = q; mujoco.mj_kinematics(m, d); R = d.xmat[G['wb']].reshape(3, 3)
    return q, float(np.linalg.norm(T[:3, 3]-d.xpos[G['wb']])*1e3), float(np.degrees(np.linalg.norm(log_rot(T[:3, :3]@R.T))))


def gfeat(W, O):
    """roll-invariant grip: wrist axial / radial position in the pipette frame, pipette axis in the wrist frame"""
    gp = O[:3, :3].T@(W[:3, 3]-O[:3, 3]); u = W[:3, :3].T@O[:3, 2]; return np.r_[gp[2], np.linalg.norm(gp[:2]), u]


def roll_of(W, O):
    """roll about the pipette axis: azimuth (deg) of the wrist position about the axis, pipette frame"""
    gp = O[:3, :3].T@(W[:3, 3]-O[:3, 3]); return float(np.degrees(np.arctan2(gp[1], gp[0])))


def rotz(a):
    c, s = np.cos(a), np.sin(a); R = np.eye(4); R[:2, :2] = [[c, -s], [s, c]]; return R


def wrapd(x): return (np.asarray(x)+180.) % 360.-180.


def tail_fk(args):
    w, Q = args; out = np.zeros((len(Q), 2, 4, 4))
    for k in range(len(Q)): out[k, 0], out[k, 1] = fk(Q[k])
    return w, out


def smooth_T(T, sig):
    """(12-04, user: "I noticed some wrist shaking in the reference") zero-phase gaussian smoothing of a pose sequence (n, 4, 4): positions, and
    rotations as sign-continuous quaternions (renormalised)"""
    if sig <= 0 or len(T) < 3: return T
    q = Rot.from_matrix(T[:, :3, :3]).as_quat(); sg = np.sign(np.sum(q[1:]*q[:-1], 1)); q[1:] *= np.cumprod(np.where(sg == 0, 1, sg))[:, None]
    q = gaussian_filter1d(q, sig, axis=0, mode='nearest'); q /= np.linalg.norm(q, axis=1, keepdims=True)
    out = T.copy(); out[:, :3, :3] = Rot.from_quat(q).as_matrix(); out[:, :3, 3] = gaussian_filter1d(T[:, :3, 3], sig, axis=0, mode='nearest'); return out


def lowpass(x, sig, n0=15):
    """zero-phase gaussian low-pass along axis 0, anchored at the first frame (the start state's own command / pose): the start offset fades
    over n0 frames"""
    if sig <= 0 or len(x) < 3: return x
    y = gaussian_filter1d(x, sig, axis=0, mode='nearest'); k = min(n0, len(x)); u = np.arange(k)/k; w = 1.-u*u*(3-2*u)   # w[0] = 1: frame 0 exact
    y[:k] += (x[0]-y[0])[None]*w.reshape(-1, *([1]*(x.ndim-1))); return y


def quat_lowpass(q, sig):
    q = q.copy(); sg = np.sign(np.sum(q[1:]*q[:-1], 1)); q[1:] *= np.cumprod(np.where(sg == 0, 1, sg))[:, None]; q = lowpass(q, sig); return q/np.linalg.norm(q, axis=1, keepdims=True)


def lerp_T(T0, T1, s):
    """pose interpolation: position linear, rotation along the geodesic"""
    T = np.eye(4); T[:3, :3] = exp_rot(s*log_rot(T1[:3, :3]@T0[:3, :3].T))@T0[:3, :3]; T[:3, 3] = T0[:3, 3]+s*(T1[:3, 3]-T0[:3, 3]); return T


def smooth(n):
    s = (np.arange(1, n+1))/n; return s*s*(3-2*s)


def build_ref(job):
    """one reference: job = dict(kind, start qpos, start cmd (54), pieces [...]); returns arrays (T, 27), (T, 7), (T, 5), goal_from, diagnostics"""
    m = G['m']; arm, fin, qa = G['arm'], G['fin'], G['qa']; q = job['qpos'].copy(); W0, O0 = fk(q)
    cmd_a, cmd_f = job['cmd'][arm].copy(), job['cmd'][fin].copy(); Wc, Oc = W0, O0; gc = gfeat(W0, O0); rc = roll_of(W0, O0); turn = 0.
    q[qa[arm]] = cmd_a   # IK warm start = the commanded arm
    C, P, Gf, SRC, RL, WP = [], [], [], [], [], []; goal_from = None; ikerr = []; src = [0, '', 0.]   # per frame: (0 demo / 1 blend / 2 tail / 3 hold, take or tail id, its time)
    def emit(ca, cf, O, g, r, W):   # W: the reference wrist pose (demo: the IK target; tail: the rollout's wrist; blends: held / interpolated)
        SRC.append(tuple(src)); C.append(np.r_[ca, cf]); qt = np.zeros(4); mujoco.mju_mat2Quat(qt, O[:3, :3].reshape(-1)); P.append(np.r_[O[:3, 3], qt]); Gf.append(g); RL.append(r)
        qw = np.zeros(4); mujoco.mju_mat2Quat(qw, W[:3, :3].reshape(-1)); WP.append(np.r_[W[:3, 3], qw])
    for pc in job['pieces']:
        if pc['type'] == 'demo':
            fW, fO, fq = pc['W'], pc['O'], pc['q']; nb = pc['blend']; psi, phd = pc['psi'], pc['phid']
            A = Wc@np.linalg.inv(fW[0]); Lc = np.linalg.inv(Wc)@Oc; L0 = np.linalg.inv(fW[0])@fO[0]@rotz(np.radians(phd[0]-rc))   # pipette in the wrist: now / the piece's first frame
            if nb > 0:   # wrist holds, fingers blend to the piece's first frame; the pipette moves in the hand with them (relation interpolated)
                src[:] = [1, pc['take'], float(pc['tt'][0])]
                for s in smooth(nb): emit(cmd_a, cmd_f+(fq[0]-cmd_f)*s, Wc@lerp_T(Lc, L0, s), gc, rc, Wc)
                Lc = L0; Oc = Wc@L0   # (a zero-length piece goes straight on to the next blend from here)
            nd = 15 if nb == 0 else 0; sd = smooth(nd) if nd else None   # no blend (the start): settle drift + roll fix decay over 0.3 s instead of a jump
            cmd_f = fq[0].copy(); gd0 = gfeat(fW[0], fO[0]); g0 = gc.copy(); r0 = rc; turn += float(psi[-1]-psi[0])
            for i in range(1, len(fW)):
                src[:] = [0, pc['take'], float(pc['tt'][i])]; Wt = A@fW[i]; qp = q[qa[arm]].copy(); q, e_mm, e_deg = ik(Wt, q)
                if job['ik_vmax'] > 0:   # (12-04) per-frame joint step limit: no IK branch flips (12 refs had 0.15-2 rad jumps in one frame)
                    lim = job['ik_vmax']*.02; dq = q[qa[arm]]-qp
                    if np.abs(dq).max() > lim:
                        q[qa[arm]] = qp+np.clip(dq, -lim, lim); Wq, _ = fk(q); e_mm = float(np.linalg.norm(Wt[:3, 3]-Wq[:3, 3])*1e3); e_deg = float(np.degrees(np.linalg.norm(log_rot(Wt[:3, :3]@Wq[:3, :3].T))))
                ikerr.append((e_mm, e_deg)); cmd_a = q[qa[arm]].copy(); cmd_f = fq[i].copy()
                rc = r0+float(psi[i]-psi[0]); Wc = Wt; Li = np.linalg.inv(fW[i])@fO[i]@rotz(np.radians(phd[i]-rc))   # demo pipette turned about its axis to the planned roll
                if sd is not None and i <= nd: Li = lerp_T(Lc@np.linalg.inv(L0)@Li, Li, sd[i-1])   # the start's own relation, carried along, fading into the demo's
                Oc = Wt@Li
                gd = gfeat(fW[i], fO[i]); g = g0+(gd-gd0); g[2:] /= max(np.linalg.norm(g[2:]), 1e-6); gc = g
                emit(cmd_a, cmd_f, Oc, gc, rc, Wc)
        else:   # tail: blend arm joints + fingers to its entry command, then its executed commands
            ta, tf_, TW, TO = pc['arm'], pc['fing'], pc['W'], pc['O']; nb = pc['blend']
            if nb > 0:
                src[:] = [1, 'tail%d' % pc['w'], 3.3+.02*pc['k0']]; Oe = TO[0]; ge = gfeat(TW[0], TO[0]); rv = log_rot(Oe[:3, :3]@Oc[:3, :3].T); dr = float(wrapd(roll_of(TW[0], TO[0])-rc))
                for s in smooth(nb):
                    Os = np.eye(4); Os[:3, :3] = exp_rot(s*rv)@Oc[:3, :3]; Os[:3, 3] = Oc[:3, 3]+s*(Oe[:3, 3]-Oc[:3, 3])
                    g = gc+s*(ge-gc); g[2:] /= max(np.linalg.norm(g[2:]), 1e-6); emit(cmd_a+(ta[0]-cmd_a)*s, cmd_f+(tf_[0]-cmd_f)*s, Os, g, rc+s*dr, lerp_T(Wc, TW[0], s))
            for i in range(len(ta)):
                src[:] = [2, 'tail%d' % pc['w'], 3.3+.02*(pc['k0']+i)]
                if pc['goal_i'] is not None and i == pc['goal_i'] and goal_from is None: goal_from = len(C)
                cmd_a, cmd_f = ta[i].copy(), tf_[i].copy(); Wc, Oc = TW[i], TO[i]; gc = gfeat(TW[i], TO[i]); rc = roll_of(TW[i], TO[i]); emit(cmd_a, cmd_f, Oc, gc, rc, Wc)
            if goal_from is None: goal_from = len(C)-len(ta)
    src[0] = 3
    for _ in range(job['hold']): emit(cmd_a, cmd_f, Oc, gc, rc, Wc)
    if goal_from is None: goal_from = len(C)
    ik_ = np.array(ikerr) if ikerr else np.zeros((1, 2))
    C, P, WP, RL = np.array(C), np.array(P), np.array(WP), np.array(RL)
    sa, sf, vl = job['smooth']   # (12-04) the whole reference: arm / finger commands low-passed (start-anchored), arm speed limited; poses + roll alike
    if sa > 0:
        C[:, :7] = lowpass(C[:, :7], sa); P[:, :3] = lowpass(P[:, :3], sa); P[:, 3:] = quat_lowpass(P[:, 3:], sa); WP[:, :3] = lowpass(WP[:, :3], sa); WP[:, 3:] = quat_lowpass(WP[:, 3:], sa)
        RL = np.degrees(np.unwrap(np.radians(RL))); RL = lowpass(RL, sa)
    if sf > 0: C[:, 7:] = lowpass(C[:, 7:], sf)
    if vl > 0:
        lim = vl*.02
        for k in range(1, len(C)): C[k, :7] = C[k-1, :7]+np.clip(C[k, :7]-C[k-1, :7], -lim, lim)
    return (job['id'], np.array(C, np.float32), np.array(P, np.float32), np.array(Gf, np.float32), int(goal_from), (float(ik_[:, 0].max()), float(ik_[:, 1].max()), float(np.median(ik_[:, 0]))), SRC,
            np.array(RL, np.float32), turn, np.array(WP, np.float32))


def main():
    p = argparse.ArgumentParser(); p.add_argument('task', type=Path); p.add_argument('out', type=Path)
    p.add_argument('--series', type=Path, default=ROOT/'skills/data/skill_series.npz'); p.add_argument('--segments', type=Path, default=ROOT/'skills/data/segments.json')
    p.add_argument('--starts', type=Path, default=ROOT/'skills/data/skill_starts.npz'); p.add_argument('--tails', type=Path, default=ROOT/'skills/data/tails_jsct_dr.npz')
    p.add_argument('--tail-from-s', type=float, default=4.6); p.add_argument('--goal-lo-s', type=float, default=7.5); p.add_argument('--goal-hi-s', type=float, default=9.5)
    p.add_argument('--goal-reward-s', type=float, default=5.0, help='tail time from which the goal reward applies (JsctRhf goal.from_s)')
    p.add_argument('--blend-s0', type=float, default=.4); p.add_argument('--blend-k', type=float, default=.1); p.add_argument('--max-dist', type=float, default=4.)
    p.add_argument('--knn', type=int, default=12); p.add_argument('--time-w', type=float, default=.2, help='path cost per second of motion (jumps cost more: the path follows demo motions)'); p.add_argument('--jump-c0', type=float, default=.5); p.add_argument('--jump-k', type=float, default=.3); p.add_argument('--tail-q-sigma', type=float, default=.3, help='finger scale (rad RMS) of demo -> tail matching: the demo and JsctRhf hold the pipette with different fingers (nearest finger RMS 0.4 rad), so match on the grip geometry and let the blend time grow with the finger change')
    p.add_argument('--tail-max-dist', type=float, default=2.); p.add_argument('--tail-geo-k', type=float, default=.25, help='blend seconds per (scaled grip-geometry distance)^2 into a tail: big virtual jumps are expensive'); p.add_argument('--finger-k', type=float, default=1., help='extra blend seconds per rad of finger RMS change (demo -> tail)'); p.add_argument('--hold-s', type=float, default=1.5); p.add_argument('--max-s', type=float, default=20.)
    p.add_argument('--tail-starts-every-s', type=float, default=.5); p.add_argument('--tail-worlds', type=int, default=256)
    p.add_argument('--procs', type=int, default=max(1, os.cpu_count()-2)); p.add_argument('--analyse', action='store_true', help='graph statistics only')
    p.add_argument('--smooth-demo', type=float, default=3., help='(12-04) gaussian sigma (50 Hz frames) on the demo wrist / pipette poses before IK')
    p.add_argument('--smooth-arm', type=float, default=4., help='gaussian sigma (frames) on the reference arm command + poses + roll (80 ms: -60 %% at 2 Hz, ~0 above 5 Hz)')
    p.add_argument('--smooth-fing', type=float, default=2., help='gaussian sigma (frames) on the reference finger command'); p.add_argument('--arm-vlim', type=float, default=2., help='rad/s per arm joint after smoothing (the streamer caps 2.5)')
    p.add_argument('--ik-vmax', type=float, default=3., help='rad/s per arm joint and IK frame')
    p.add_argument('--roll-bin', type=float, default=15., help='(12-04) deg per roll bin of the graph state'); p.add_argument('--roll-tol', type=float, default=30., help='deg: max roll mismatch into a tail')
    p.add_argument('--roll-sigma', type=float, default=30., help='deg: roll mismatch scale in the tail-entry jump cost'); p.add_argument('--tail-knn', type=int, default=40, help='tail candidates per demo node (then filtered by roll)')
    p.add_argument('--roll-min-rate', type=float, default=5., help='deg/s: rotate takes slower than this keep the roll'); p.add_argument('--roll-rates', default='', help='override, e.g. rotate_1:-16,rotate_2:-47 (deg/s over the gait window)')
    p.add_argument('--roll-model', choices=('cycle', 'rate'), default='cycle', help='(12-05) cycle: one rotate skill, the pipette turns per finger cycle; rate: 12-04 per-take mean rate')
    p.add_argument('--rotate-skill', default='rotate_1,rotate_2', help='takes that are the one rotate skill (others keep the roll)'); p.add_argument('--turn-per-cycle', type=float, default=None, help='deg per finger cycle (default: pooled demo estimate)')
    p.add_argument('--cycle-jitter', type=float, default=.2, help='each cycle turns x U(1-j, 1+j)'); p.add_argument('--cycle-seed', type=int, default=0); p.add_argument('--cycle-prom', type=float, default=.4, help='peak prominence on the first finger PC (rad)')
    A = p.parse_args(); _init(str(A.task)); m = G['m']; arm, fin = G['arm'], G['fin']
    S = dict(np.load(A.series)); info = json.loads(str(S['info'])); seg = json.loads(A.segments.read_text())['segments']; sp = [float(x) for x in info['speeds'].split(',')]
    gv = np.load(V15); rel = gv['rel']
    # ---- demo nodes (speed 1, held, confident pipette), every 5 frames (10 Hz)
    DN = []   # (seq j, local frame i, flat frame f)
    for j in range(len(S['lens'])):
        if S['kind'][j] not in ('pickup', 'rotate', 'vertical') or S['speed'][j] != 1.: continue
        piece = info['pieces'][j//len(sp)]; t0 = piece['span_s'][0]; s0, n = int(S['starts'][j]), int(S['lens'][j]); tt = t0+np.arange(n)*info['dt']
        hm = np.zeros(n, bool)
        for r in seg:
            if r['take'] == S['take'][j] and r['label'] in HELD: hm |= (tt >= r['t0']) & (tt < r['t1'])
        ok = hm & S['om'][s0:s0+n]
        for i in range(0, n, 5):
            if ok[i]: DN.append((j, i, s0+i))
    DN = np.array(DN); fD = DN[:, 2]
    Wd = np.tile(np.eye(4), (len(S['q']), 1, 1)); Wd[:, :3, :3] = S['wR']; Wd[:, :3, 3] = S['wp']; Od = np.tile(np.eye(4), (len(S['q']), 1, 1)); Od[:, :3, :3] = S['oR']; Od[:, :3, 3] = S['op']
    # ---- (12-04) roll model of the demo pieces: rotate takes turn the pipette at their mean rate over the gait window, everything else keeps it
    gpd = np.einsum('nji,nj->ni', S['oR'], S['wp']-S['op']); phD_all = np.degrees(np.arctan2(gpd[:, 1], gpd[:, 0]))   # demo roll per series frame (estimate)
    if A.smooth_demo > 0:   # (12-04) the glove / pipette pose estimates jitter (series wrist p99 7 mm above a 60 ms gaussian): smooth per take sequence
        for j in sorted(set(DN[:, 0].tolist())):
            s0, n = int(S['starts'][j]), int(S['lens'][j]); Wd[s0:s0+n] = smooth_T(Wd[s0:s0+n], A.smooth_demo); Od[s0:s0+n] = smooth_T(Od[s0:s0+n], A.smooth_demo)
    gps = np.einsum('nji,nj->ni', Od[:, :3, :3], Wd[:, :3, 3]-Od[:, :3, 3]); phD_s = np.degrees(np.arctan2(gps[:, 1], gps[:, 0]))   # roll of the smoothed poses (the turn fix)
    over = {k: float(v) for k, v in (x.split(':') for x in A.roll_rates.split(','))} if A.roll_rates else None; RR = {}; RMI = dict(model=A.roll_model)
    t0_of = lambda j: info['pieces'][j//len(sp)]['span_s'][0]
    EST = {}
    for j in sorted(set(DN[:, 0].tolist())):
        if S['kind'][j] != 'rotate': continue
        tk = str(S['take'][j]); gs = [r for r in seg if r['take'] == tk and r['label'] == 'gait_step']
        if not gs: continue
        w0, w1 = min(r['t0'] for r in gs), max(r['t1'] for r in gs); s0, n = int(S['starts'][j]), int(S['lens'][j]); om = S['om'][s0:s0+n]; tt = t0_of(j)+np.arange(n)*info['dt']
        ph = median_filter(np.unwrap(np.radians(phD_all[s0:s0+n][om])), 25); ph = np.degrees(ph); net = float(np.interp(w1, tt[om], ph)-np.interp(w0, tt[om], ph)); rate = net/(w1-w0)
        EST[j] = (tk, w0, w1, net, rate, s0, n, tt)
        print('roll model %-9s gait window %4.1f-%4.1f s, demo estimate %+5.0f deg = %+5.1f deg/s' % (tk, w0, w1, net, rate), flush=True)
    if A.roll_model == 'rate':
        for j, (tk, w0, w1, net, rate, *_) in EST.items():
            use = over.get(tk, 0.) if over is not None else (rate if abs(rate) >= A.roll_min_rate else 0.)
            print('roll model %-9s -> planned %+5.1f deg/s' % (tk, use), flush=True)
            if use: RR[j] = (np.array([w0, w1]), np.array([0., use*(w1-w0)]))
    else:   # (12-05) one rotate skill, turn per finger cycle with a per-cycle factor
        sk = set(A.rotate_skill.split(',')); js = [j for j in EST if EST[j][0] in sk]; assert js, 'no --rotate-skill take found'
        X = np.concatenate([S['q'][s0:s0+n][(tt >= w0) & (tt < w1)] for (_, w0, w1, _, _, s0, n, tt) in (EST[j] for j in js)]); mu = X.mean(0); v1 = np.linalg.svd(X-mu, full_matrices=False)[2][0]
        CY = {}
        for j in js:
            tk, w0, w1, net, rate, s0, n, tt = EST[j]; pc = gaussian_filter1d((S['q'][s0:s0+n]-mu)@v1, 6); i0, i1 = np.flatnonzero((tt >= w0) & (tt < w1))[[0, -1]]
            pk = find_peaks(pc[i0:i1+1], distance=int(.8/info['dt']), prominence=A.cycle_prom)[0]+i0; tp = tt[pk]; per = float(np.median(np.diff(tp)))
            tb = np.r_[w0, tp, w1]; fr = np.diff(tb)/per; fr[1:-1] = 1.; fr[[0, -1]] = np.minimum(fr[[0, -1]], 1.); CY[j] = (tb, fr, per)
        cbar = float(A.turn_per_cycle) if A.turn_per_cycle is not None else sum(EST[j][3] for j in js)/sum(CY[j][1].sum() for j in js)
        rng = np.random.default_rng(A.cycle_seed); RMI.update(turn_per_cycle=cbar, jitter=A.cycle_jitter, seed=A.cycle_seed, takes={})
        print('roll model: ONE rotate skill %s, turn per finger cycle %+.1f deg (%s), per-cycle factor U(%.2f, %.2f)' % (sorted(sk), cbar, 'given' if A.turn_per_cycle is not None else 'pooled demo estimate', 1-A.cycle_jitter, 1+A.cycle_jitter), flush=True)
        for j in js:
            tb, fr, per = CY[j]; fac = rng.uniform(1-A.cycle_jitter, 1+A.cycle_jitter, len(fr)); turn = cbar*fr*fac; RR[j] = (tb, np.r_[0., np.cumsum(turn)])
            tk, w0, w1 = EST[j][:3]; RMI['takes'][tk] = dict(t=tb.round(3).tolist(), turn=turn.round(2).tolist(), period=per)
            print('roll model %-9s %d finger cycles (%.1f with the partial ends), period p50 %.2f s, per-cycle turn %+.0f..%+.0f deg -> %+.0f deg over %.1f s (%+.1f deg/s; demo estimate %+.0f)'
                  % (tk, len(fr)-2, fr.sum(), per, turn[1:-1].max(), turn[1:-1].min(), turn.sum(), w1-w0, turn.sum()/(w1-w0), EST[j][3]), flush=True)
        for j in EST:
            if j not in js: print('roll model %-9s not in --rotate-skill (different motion): keeps the roll' % EST[j][0], flush=True)

    def psi_of(j, t):   # planned roll turned since the take's start (deg)
        t = np.asarray(t, float)
        if j not in RR: return np.zeros_like(t)
        tb, cum = RR[j]; return np.interp(t, tb, cum)
    psiD = np.array([float(psi_of(int(j), t0_of(int(j))+i*info['dt'])) for j, i, _ in DN])
    featD = np.array([np.r_[gfeat(Wd[f], Od[f]), S['q'][f]] for f in fD])
    # ---- tails: FK, goal frame per world
    Tz = np.load(A.tails); TQ, TV, TC, TK = Tz['qpos'], Tz['qvel'], Tz['ctrl'], Tz['arm_tickq']; ai = list(Tz['arm_idx']); ia = [ai.index(i) for i in arm]
    tt_t = Tz['frame'][:, 0]*.01; okw = np.flatnonzero(Tz['first_fail'] < 0)[:A.tail_worlds]
    with Pool(A.procs, initializer=_init, initargs=(str(A.task),)) as pool: res = dict(pool.map(tail_fk, [(w, TQ[:, w]) for w in okw], chunksize=4))
    k_from = int(np.searchsorted(tt_t, A.tail_from_s-1e-6)); glo, ghi = int(np.searchsorted(tt_t, A.goal_lo_s)), int(np.searchsorted(tt_t, A.goal_hi_s))
    tails = {}
    for w in okw:
        WO = res[w]; L = np.linalg.inv(WO[:, 0])@WO[:, 1]; ep = np.linalg.norm(L[:, :3, 3]-rel[:3, 3], axis=1)*1e3
        er = np.degrees(np.arccos(np.clip((np.einsum('kij,ij->k', L[:, :3, :3], rel[:3, :3])-1)/2, -1, 1))); tl = np.degrees(np.arccos(np.clip(WO[:, 1, 2, 2], -1, 1)))
        sc = ep/10.+er/10.+tl/10.; g = glo+int(np.argmin(sc[glo:ghi]))
        tails[w] = dict(g=g, err=(float(ep[g]), float(er[g]), float(tl[g])), WO=WO)
    TN = []   # (world, step)
    for w in okw:
        ks = list(range(k_from, tails[w]['g'], 5))+[tails[w]['g']]
        for k in ks: TN.append((w, k))
    TN = np.array(TN)
    featT = np.array([np.r_[gfeat(tails[w]['WO'][k, 0], tails[w]['WO'][k, 1]), TC[k, w, fin]] for w, k in TN])
    phiT = np.array([roll_of(tails[w]['WO'][k, 0], tails[w]['WO'][k, 1]) for w, k in TN]); Gv = np.linalg.inv(rel); phiv = float(np.degrees(np.arctan2(Gv[1, 3], Gv[0, 3])))
    print('tail roll vs v15m p10/50/90 at the entry window (4.6-5.2 s) %s | at the goal %s' % (np.percentile(wrapd(phiT[(TN[:, 1] >= k_from) & (TN[:, 1] < k_from+30)]-phiv), [10, 50, 90]).round(0),
          np.percentile(wrapd(np.array([phiT[i] for i in range(len(TN)) if TN[i, 1] == tails[TN[i, 0]]['g']])-phiv), [10, 50, 90]).round(0)), flush=True)
    nD, nT = len(DN), len(TN); print('nodes: demo', nD, '| tail', nT, 'from', len(okw), 'rollouts | goal err at the tail goal frame p50 mm %.1f deg %.1f tilt %.1f' %
                                     tuple(np.median([tails[w]['err'] for w in okw], 0)), flush=True)
    scl = np.r_[1/SIG['a'], 1/SIG['r'], [1/SIG['u']]*3, [1/(SIG['q']*np.sqrt(20))]*20]
    XD, XT = featD*scl, featT*scl; Xall = np.r_[XD, XT]
    # ---- edges on the product graph (demo node a, roll bin c) + tail nodes. c = planned roll minus the take's own planned turn psi (co-rotating):
    # sequential edges keep c; a transition a -> b keeps the roll, c' = c + (psi_a - psi_b) / bin (rounded); a tail takes over within roll_tol
    NB = int(round(360./A.roll_bin)); RB = 360./NB; nP = nD*NB; cb = np.arange(NB)
    R_, C_, K_ = [], [], []
    BL = {}   # blend seconds per transition edge (node pair; the cost is not a duration any more)
    for i in range(nD-1):
        if DN[i+1, 0] == DN[i, 0] and DN[i+1, 1] == DN[i, 1]+5: R_.append(i*NB+cb); C_.append((i+1)*NB+cb); K_.append(np.full(NB, .1*A.time_w))
    for i in range(nT-1):
        if TN[i+1, 0] == TN[i, 0]: R_.append([nP+i]); C_.append([nP+i+1]); K_.append([.02*(TN[i+1, 1]-TN[i, 1])*A.time_w])
    tree = cKDTree(XD); dd, ii = tree.query(XD, k=A.knn+1, distance_upper_bound=A.max_dist); ntr = [0, 0, 0]
    for a_ in range(nD):   # demo -> demo
        for dist, b_ in zip(dd[a_], ii[a_]):
            if not np.isfinite(dist) or b_ == a_ or b_ >= nD: continue
            if DN[b_, 0] == DN[a_, 0] and abs(DN[b_, 1]-DN[a_, 1]) <= 50: continue   # same take within 1 s: the sequential edges cover it
            bs = A.blend_s0+A.blend_k*dist; sh = int(round((psiD[a_]-psiD[b_])/RB))
            R_.append(a_*NB+cb); C_.append(b_*NB+(cb+sh) % NB); K_.append(np.full(NB, A.jump_c0+A.jump_k*dist**2+A.time_w*bs)); BL[(a_, b_)] = bs; ntr[0] += 1
    scl2 = scl.copy(); scl2[5:] = 1/(A.tail_q_sigma*np.sqrt(20)); XD2, XT2 = featD*scl2, featT*scl2   # demo -> tail: grip geometry first
    dd2, ii2 = cKDTree(XT2).query(XD2, k=A.tail_knn, distance_upper_bound=A.tail_max_dist)
    for a_ in range(nD):
        for dist, b_ in zip(dd2[a_], ii2[a_]):
            if not np.isfinite(dist): continue
            dr = wrapd(cb*RB+psiD[a_]-phiT[b_]); okc = np.abs(dr) <= A.roll_tol
            if not okc.any(): ntr[2] += 1; continue
            rms = float(np.sqrt(((featD[a_, 5:]-featT[b_, 5:])**2).mean())); geo = float(np.linalg.norm(XD2[a_, :5]-XT2[b_, :5]))
            bs = min(1.2, A.blend_s0+A.blend_k*geo+A.finger_k*rms); c0_ = A.jump_c0+A.jump_k*(geo**2+(rms/A.tail_q_sigma)**2)+A.time_w*bs
            R_.append(a_*NB+cb[okc]); C_.append(np.full(okc.sum(), nP+b_)); K_.append(c0_+A.jump_k*(dr[okc]/A.roll_sigma)**2); BL[(a_, nD+b_)] = bs; ntr[1] += 1
    tree = cKDTree(Xall)
    Gm = csr_matrix((np.concatenate(K_), (np.concatenate(R_), np.concatenate(C_))), shape=(nP+nT, nP+nT))
    term = np.array([nP+i for i in range(nT) if TN[i, 1] == tails[TN[i, 0]]['g']]); tset = set(term.tolist())
    dist_, pred, _src = dijkstra(Gm.T.tocsr(), directed=True, indices=term, return_predecessors=True, min_only=True)
    reach = np.isfinite(dist_[:nP]).reshape(nD, NB); print('edges: transitions demo->demo', ntr[0], 'demo->tail', ntr[1], '(+%d candidates off in roll)' % ntr[2], '| product edges', Gm.nnz,
                                         '| demo nodes reaching v15m at some roll', int(reach.any(1).sum()), 'of', nD, ', at every roll', int(reach.all(1).sum()), flush=True)
    dn_near = tree.query(XD, k=1)[0]; tn_near = cKDTree(XT).query(XD, k=1)[0]; print('nearest neighbour distance (scaled): any node p50 %.2f | tail node p10/50/90 %s' % (np.median(dn_near), np.percentile(tn_near, [10, 50, 90]).round(2)))
    node_of = lambda s_: s_//NB if s_ < nP else nD+(s_-nP)
    # ---- starts -> references
    B = dict(np.load(A.starts)); key = {(int(j), int(i)): n for n, (j, i, _) in enumerate(DN)}
    hold = int(round(A.hold_s/.02)); jobs = []; meta = []; maxT = int(round(A.max_s/.02))
    def tail_piece(w, k0, blend):
        g = tails[w]['g']; ks = np.arange(k0, g+1); kg = int(np.searchsorted(tt_t[ks], A.goal_reward_s-1e-6))
        return dict(type='tail', arm=TK[ks, w][:, ia], fing=TC[ks, w][:, fin], W=tails[w]['WO'][ks, 0], O=tails[w]['WO'][ks, 1], blend=blend, goal_i=kg if kg < len(ks) else None, w=int(w), k0=int(k0))
    nodemiss = 0; roff = B.get('roll_off', np.full(len(B['qpos']), np.nan))
    for b in range(len(B['qpos'])):
        j, i = int(B['seq'][b]), int(B['frame'][b]); n0 = key.get((j, i - i % 5))
        if n0 is None: nodemiss += 1; continue
        Ws, Os = fk(B['qpos'][b]); phs = roll_of(Ws, Os); s0 = n0*NB+int(round((phs-psiD[n0])/RB)) % NB
        if not np.isfinite(dist_[s0]): nodemiss += 1; continue
        sp_ = [s0]
        while sp_[-1] not in tset:
            nx = pred[sp_[-1]]
            if nx < 0: break
            sp_.append(int(nx))
        path = [node_of(x) for x in sp_]
        pieces = []; cur = None
        for a_, b_ in zip(path[:-1], path[1:]):
            if b_ < nD and a_ < nD and DN[b_, 0] == DN[a_, 0] and DN[b_, 1] == DN[a_, 1]+5:   # demo sequential
                if cur is None: cur = dict(j=int(DN[a_, 0]), f0=int(DN[a_, 2]), f1=int(DN[b_, 2]), blend=0)
                else: cur['f1'] = int(DN[b_, 2])
            elif b_ >= nD:   # into the tail: finish the demo piece, tail from the entry
                if cur is not None: pieces.append(cur); cur = None
                w, k = TN[b_-nD]; pieces.append(dict(tail=True, w=int(w), k=int(k), blend=int(round(BL[(a_, b_)]*50)) if a_ < nD else 0)); break
            else:   # demo -> demo transition
                if cur is not None: pieces.append(cur)
                cur = dict(j=int(DN[b_, 0]), f0=int(DN[b_, 2]), f1=int(DN[b_, 2]), blend=int(round(BL[(a_, b_)]*50)))
        P_ = []; turn = 0.
        for pc in pieces:
            if pc.get('tail'): P_.append(tail_piece(pc['w'], pc['k'], pc['blend']))
            else:
                fr = np.arange(pc['f0'], pc['f1']+1); jj = pc['j']; t0_ = t0_of(jj)+(fr-int(S['starts'][jj]))*info['dt']; psi = psi_of(jj, t0_); turn += float(psi[-1]-psi[0])
                P_.append(dict(type='demo', W=Wd[fr], O=Od[fr], q=S['q'][fr].astype(float), blend=pc['blend'], take=str(S['take'][jj]), tt=t0_, psi=psi, phid=phD_s[fr]))
        jobs.append(dict(id=len(jobs), qpos=B['qpos'][b], cmd=B['cmd'][b], pieces=P_, hold=hold, smooth=(A.smooth_arm, A.smooth_fing, A.arm_vlim), ik_vmax=A.ik_vmax))
        meta.append(dict(kind='demo', start=b, take=str(B['take'][b]), label=str(B['label'][b]), cost=float(dist_[s0]), qvel=np.zeros(m.nv), roll0=float(wrapd(phs-phiv)), roll_off=float(roff[b]), turn=turn,
                         path=[('tail %d@%.2f' % (pc['w'], 3.3+.02*pc['k'])) if pc.get('tail') else ('%s %.2f-%.2f' % (S['take'][pc['j']], (pc['f0']-S['starts'][pc['j']])*.02, (pc['f1']-S['starts'][pc['j']])*.02)) for pc in pieces]))
    print('demo starts with a reference', len(jobs), '| without (no node / no path)', nodemiss, flush=True)
    if A.analyse:
        import collections
        ent = [float(p_[-1].split('@')[1]) for p_ in (mt['path'] for mt in meta)]; nd = [sum(not x.startswith('tail') for x in mt['path']) for mt in meta]
        ds = [sum(float(x.split()[1].split('-')[1])-float(x.split()[1].split('-')[0]) for x in mt['path'] if not x.startswith('tail')) for mt in meta]
        print('demo pieces per start', dict(sorted(collections.Counter(nd).items())), '| demo seconds p50 %.1f p90 %.1f | tail entry time p10/50/90 %s | distinct tails %d' %
              (np.median(ds), np.percentile(ds, 90), np.percentile(ent, [10, 50, 90]).round(2), len(set(mt['path'][-1].split('@')[0] for mt in meta))))
        ro = np.array([mt['roll_off'] for mt in meta]); tu = np.array([mt['turn'] for mt in meta]); ds = np.array(ds)
        for o in sorted(set(ro[np.isfinite(ro)].tolist())):
            k_ = ro == o; print('roll offset %+5.0f: %3d starts | planned demo turn p10/50/90 %s deg | demo seconds p50 %.1f p90 %.1f' % (o, k_.sum(), np.percentile(tu[k_], [10, 50, 90]).round(0), np.median(ds[k_]), np.percentile(ds[k_], 90)))
        for mt in sorted(meta, key=lambda x: x['cost'])[::40]: print(round(mt['cost'], 2), mt['take'], mt['label'], 'roll0 %+.0f turn %+.0f' % (mt['roll0'], mt['turn']), mt['path'])
        return
    ev = int(round(A.tail_starts_every_s/.02))
    for w in okw:
        for k0 in range(k_from, tails[w]['g']-10, ev):
            q_ = TQ[k0, w]; c_ = np.array(TC[k0, w], float); c_[arm] = TK[k0, w][ia]
            jobs.append(dict(id=len(jobs), qpos=q_, cmd=c_, pieces=[tail_piece(w, k0, 0)], hold=hold, smooth=(A.smooth_arm, A.smooth_fing, A.arm_vlim), ik_vmax=A.ik_vmax))
            Ws, Os = fk(q_); meta.append(dict(kind='tail', start=int(w), take='tail', label='%.2f' % tt_t[k0], cost=float(.02*(tails[w]['g']-k0)), qvel=TV[k0, w], path=['tail %d@%.2f' % (w, tt_t[k0])],
                                              roll0=float(wrapd(roll_of(Ws, Os)-phiv)), roll_off=np.nan, turn=0.))
    print('references', len(jobs), '(tail starts', len(jobs)-sum(mt['kind'] == 'demo' for mt in meta), ')', flush=True)
    with Pool(A.procs, initializer=_init, initargs=(str(A.task),)) as pool: out = pool.map(build_ref, jobs, chunksize=8)
    out.sort(key=lambda x: x[0]); keep = [o for o in out if len(o[1]) <= maxT]; print('kept', len(keep), 'of', len(out), '(max length %.1f s)' % A.max_s)
    lens = np.array([len(o[1]) for o in keep]); offs = np.r_[0, np.cumsum(lens)[:-1]]; ids = [o[0] for o in keep]
    ikd = np.array([o[5] for o in keep if meta[o[0]]['kind'] == 'demo'])
    if len(ikd): print('IK (demo references): max err mm p50 %.1f p90 %.1f | deg p50 %.1f p90 %.1f' % (np.median(ikd[:, 0]), np.percentile(ikd[:, 0], 90), np.median(ikd[:, 1]), np.percentile(ikd[:, 1], 90)))
    kinds = np.array([meta[i]['kind'] for i in ids]); print('length s: demo p50 %.1f max %.1f | tail p50 %.1f' % (np.median(lens[kinds == 'demo'])*.02 if (kinds == 'demo').any() else 0, lens[kinds == 'demo'].max()*.02 if (kinds == 'demo').any() else 0, np.median(lens[kinds == 'tail'])*.02))
    A.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(A.out, cmd=np.concatenate([o[1] for o in keep]), opose=np.concatenate([o[2] for o in keep]), grip=np.concatenate([o[3] for o in keep]), off=offs, len=lens,
                        goal_from=np.array([o[4] for o in keep]), qpos=np.array([jobs[i]['qpos'] for i in ids]), qvel=np.array([meta[i]['qvel'] for i in ids]),
                        start_cmd=np.array([jobs[i]['cmd'] for i in ids]), kind=kinds, take=np.array([meta[i]['take'] for i in ids]), label=np.array([meta[i]['label'] for i in ids]),
                        cost=np.array([meta[i]['cost'] for i in ids]), path=np.array([json.dumps(meta[i]['path']) for i in ids]), ik_err=np.array([o[5] for o in keep]),
                        roll=wrapd(np.concatenate([o[7] for o in keep])-phiv).astype(np.float32), roll0=np.array([meta[i]['roll0'] for i in ids]), roll_off=np.array([meta[i]['roll_off'] for i in ids]),
                        roll_turn=np.array([o[8] for o in keep]), phiv=phiv, wpose=np.concatenate([o[9] for o in keep]),
                        act_idx=np.array(arm+fin), src_code=np.array([x[0] for o in keep for x in o[6]], np.int8), src_id=np.array([x[1] for o in keep for x in o[6]]), src_t=np.array([x[2] for o in keep for x in o[6]], np.float32), task=str(A.task), roll_model=json.dumps(RMI), info=json.dumps({k: (str(v) if isinstance(v, Path) else v) for k, v in vars(A).items()}))
    print('wrote', A.out, 'frames', int(lens.sum()), flush=True)
    if (kinds == 'demo').any():
        ro = np.array([meta[i]['roll_off'] for i in ids]); RLk = [o[7] for o in keep]
        for o in sorted(set(ro[np.isfinite(ro)].tolist())):
            k_ = np.flatnonzero(ro == o); print('roll offset %+5.0f: %3d refs | length p50 %.1f s max %.1f | turn p50 %+.0f | reference roll vs v15m at the end |p50| %.0f deg' % (
                o, len(k_), np.median(lens[k_])*.02, lens[k_].max()*.02, np.median([keep[x][8] for x in k_]), np.median([abs(wrapd(RLk[x][-1]-phiv)) for x in k_])))


if __name__ == '__main__':
    main()
