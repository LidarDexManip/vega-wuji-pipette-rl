"""Real-robot runtime (layer: MOVES). End-effector-space (Cartesian) moves through the bridge, instead of its straight joint-space GOTO
(12-02: a joint-space move to the start pose dragged the hand over the table; the old clearance check only looked at the wrist and a guessed
fingertip point).

  plan     each arm whose target differs: the wrist goes along a STRAIGHT LINE (position) with slerped orientation, min-jerk timing; IK every
           10 ms, seeded from the previous step, with a null-space pull toward the joint-space interpolation (so the elbow follows the usual
           posture and the move ends on the target joints); fingers interpolate in joint space. Checked on every step: IK residual, joint
           limits (bridge margins), joint speed (< 2 rad/s), and the CLEARANCE of every hand / forearm mesh vertex above the table. If the
           straight line comes closer than min_clear, the move goes up first: start -> start lifted -> target lifted -> target.
  execute  RUN + 100 Hz ticks (arm q and its slope as qd, hand q) streamed like the policy runner, then HOLD (the bridge holds the end).

  mv = CartMover(core, link); plan = mv.plan(q_from54, q_to54); mv.execute(plan)
  CLI:  .venv-rl-head/bin/python -I deploy/cart_move.py --to start [--task ... --config ... --ckpt ...] [--dry-run]
"""
from __future__ import annotations

import math, sys, time
from pathlib import Path

import numpy as np
import mujoco

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'deploy'/'hw'), str(ROOT/'rl')]
import protocol as P, bridge as B          # noqa: E402

DT = .01


def _slerp(R0, R1, s):
    q0 = np.zeros(4); q1 = np.zeros(4); mujoco.mju_mat2Quat(q0, R0.ravel()); mujoco.mju_mat2Quat(q1, R1.ravel())
    if q0@q1 < 0: q1 = -q1
    d = float(np.clip(q0@q1, -1, 1)); th = math.acos(d)
    q = q0 if th < 1e-6 else (math.sin((1-s)*th)*q0+math.sin(s*th)*q1)/math.sin(th)
    R = np.zeros(9); mujoco.mju_quat2Mat(R, q/np.linalg.norm(q)); return R.reshape(3, 3), 2*th


def _minjerk(n):
    t = np.linspace(0, 1, n); return 10*t**3-15*t**4+6*t**5


class CartMover:
    def __init__(self, core, link=None, v_lin=.08, v_ang=.6, v_hand=.5, min_clear=.025, lift=.10):
        self.core = core; self.link = link; self.m = m = core.mjm; self.d = mujoco.MjData(m)
        self.q0 = core.qpos_ref_np[0].copy(); self.qadr = m.jnt_qposadr[m.actuator_trnid[:, 0]]
        tg = m.geom('furn_table_0').id; self.tz = float(m.geom_pos[tg, 2]+m.geom_size[tg, 2])
        self.v_lin, self.v_ang, self.v_hand, self.min_clear, self.lift = v_lin, v_ang, v_hand, min_clear, lift
        # sides: scene right_wrist = physical LEFT (arm columns 0-6 of the 14), scene left_wrist = physical RIGHT (7-13)
        self.sides = []
        for k, (wb, pre) in enumerate((('right_wrist', 'R_arm'), ('left_wrist', 'L_arm'))):
            cols = np.array([core.action_names.index(f'{pre}_j{j}') for j in range(1, 8)])
            dofs = m.jnt_dofadr[m.actuator_trnid[cols, 0]]
            elbow = int(m.jnt_bodyid[m.actuator_trnid[core.action_names.index(f'{pre}_j4'), 0]])
            self.sides.append(dict(name=('left (physical)', 'right (physical)')[k], wb=m.body(wb).id, cols=cols, dofs=dofs, ai=np.arange(7)+7*k,
                                   verts=self._subtree_points(elbow)))
        self.lo, self.hi = np.r_[B.ARM_LO]+B.ARM_MARGIN, np.r_[B.ARM_HI]-B.ARM_MARGIN

    def _subtree_points(self, root):
        """(geom id, local points) of every geom below root (forearm, wrist, hand, fingers): mesh vertices (subsampled), primitive corners"""
        m = self.m; bodies = set()
        for b in range(m.nbody):
            p = b
            while p > 0:
                if p == root: bodies.add(b); break
                p = int(m.body_parentid[p])
        out = []
        for g in range(m.ngeom):
            if int(m.geom_bodyid[g]) not in bodies: continue
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                mid = m.geom_dataid[g]; v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid]+m.mesh_vertnum[mid]]; v = v[::max(1, len(v)//150)]
            else:
                sz = m.geom_size[g]; r = float(sz[0])
                if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX: v = np.array([[x, y, z] for x in (-sz[0], sz[0]) for y in (-sz[1], sz[1]) for z in (-sz[2], sz[2])])
                elif m.geom_type[g] in (mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_CYLINDER):
                    h = float(sz[1]); v = np.array([[dx, dy, dz] for dz in (-h, h) for dx, dy in ((r, 0), (-r, 0), (0, r), (0, -r))]+[[0, 0, -h-r], [0, 0, h+r]])
                else: v = np.array([[0, 0, -r], [0, 0, r], [r, 0, 0], [-r, 0, 0], [0, r, 0], [0, -r, 0]])
            out.append((g, np.asarray(v, float)))
        return out

    # ------------------------------------------------------------------------------------------------------------------------ kinematics
    def fk(self, q54):
        d = self.d; d.qpos[:] = self.q0; d.qpos[self.qadr] = q54; mujoco.mj_kinematics(self.m, d); mujoco.mj_comPos(self.m, d)

    def wrist(self, q54, sd):
        self.fk(q54); T = np.eye(4); T[:3, :3] = self.d.xmat[sd['wb']].reshape(3, 3); T[:3, 3] = self.d.xpos[sd['wb']]; return T

    def clearance(self, q54, sd):
        """lowest point of the side's forearm / hand / fingers above the table (m), and the body it belongs to"""
        self.fk(q54); d = self.d; low, who = 1e9, None
        for g, v in sd['verts']:
            z = float(((d.geom_xmat[g].reshape(3, 3)@v.T).T+d.geom_xpos[g])[:, 2].min())
            if z < low: low, who = z, g
        return low-self.tz, self.m.body(int(self.m.geom_bodyid[who])).name

    def ik_step(self, q, sd, Tt, q_bias, iters=30, k_null=.2):
        m, d = self.m, self.d; c = sd['cols']
        for _ in range(iters):
            self.fk(q); R = d.xmat[sd['wb']].reshape(3, 3); R0 = Tt[:3, :3]
            er = .5*(np.cross(R[:, 0], R0[:, 0])+np.cross(R[:, 1], R0[:, 1])+np.cross(R[:, 2], R0[:, 2])); e = np.r_[Tt[:3, 3]-d.xpos[sd['wb']], er]
            jp = np.zeros((3, m.nv)); jr = np.zeros((3, m.nv)); mujoco.mj_jacBody(m, d, jp, jr, sd['wb']); J = np.r_[jp[:, sd['dofs']], jr[:, sd['dofs']]]
            Jp = J.T@np.linalg.inv(J@J.T+1e-4*np.eye(6)); dq = Jp@e+(np.eye(7)-Jp@J)@(k_null*(q_bias[c]-q[c]))
            q = q.copy(); q[c] += np.clip(dq, -.05, .05)
            if np.linalg.norm(e[:3]) < 2e-4 and np.linalg.norm(e[3:]) < 2e-3: break
        return q, float(np.linalg.norm(e[:3])), float(np.linalg.norm(e[3:]))

    # ------------------------------------------------------------------------------------------------------------------------ planning
    def _segment(self, q_from, q_to, T_from, T_to, sd_list, hand_from, hand_to):
        """one straight Cartesian segment per moving side, same duration; returns (N, 54) joint targets"""
        dur = 1.
        for sd in sd_list:
            p0, p1 = T_from[sd['name']][:3, 3], T_to[sd['name']][:3, 3]; _, ang = _slerp(T_from[sd['name']][:3, :3], T_to[sd['name']][:3, :3], 1.)
            dur = max(dur, np.linalg.norm(p1-p0)/self.v_lin*1.875, ang/self.v_ang*1.875)   # min-jerk peak speed = 1.875 x mean
        dur = max(dur, np.abs(hand_to-hand_from).max()/self.v_hand*1.875); n = int(math.ceil(dur/DT))+1; s = _minjerk(n)
        out = np.zeros((n, 54)); q = q_from.copy(); fi = self.core.finger_idx
        for i, si in enumerate(s):
            ql = q_from+(q_to-q_from)*si                                                  # joint-space interpolation: null-space bias + fingers
            for sd in sd_list:
                T0, T1 = T_from[sd['name']], T_to[sd['name']]; Tt = np.eye(4); Tt[:3, 3] = T0[:3, 3]+(T1[:3, 3]-T0[:3, 3])*si
                Tt[:3, :3], _ = _slerp(T0[:3, :3], T1[:3, :3], si); q, ep, er = self.ik_step(q, sd, Tt, ql)
                if ep > 3e-3 or er > .03: raise RuntimeError(f'{sd["name"]} arm: IK off the line by {ep*1e3:.1f} mm / {math.degrees(er):.1f} deg at s={si:.2f}')
            q[fi] = ql[fi]
            for sd in self.sides:
                if not any(sd is x for x in sd_list): q[sd['cols']] = q_from[sd['cols']]   # a side that does not move holds
            out[i] = q
        return out

    def plan(self, q_from, q_to, allow_lift=True):
        q_from = np.asarray(q_from, float); q_to = np.asarray(q_to, float)
        moving = [sd for sd in self.sides if np.abs(q_to[sd['cols']]-q_from[sd['cols']]).max() > 1e-3]
        Tf = {sd['name']: self.wrist(q_from, sd) for sd in self.sides}; Tt = {sd['name']: self.wrist(q_to, sd) for sd in self.sides}
        fi = self.core.finger_idx; how = 'straight'
        try:
            path = self._segment(q_from, q_to, Tf, Tt, moving, q_from[fi], q_to[fi]); self.check(path, moving)
        except RuntimeError as e:
            if not allow_lift: raise
            how = f'lifted ({e})'
            # up from the start, across at the higher of the two heights + lift, down to the target; fingers move during the middle segment
            up = {k: v.copy() for k, v in Tf.items()}; over = {k: v.copy() for k, v in Tt.items()}
            for sd in moving:
                zz = max(Tf[sd['name']][2, 3], Tt[sd['name']][2, 3])+self.lift; up[sd['name']][2, 3] = zz; over[sd['name']][2, 3] = zz
            q_up = q_from.copy()
            for sd in moving: q_up, *_ = self.ik_step(q_up, sd, up[sd['name']], q_from, iters=200)
            q_over = q_to.copy()
            for sd in moving: q_over, *_ = self.ik_step(q_over, sd, over[sd['name']], q_to, iters=200)
            q_up[fi] = q_from[fi]; q_over[fi] = q_to[fi]
            path = np.concatenate([self._segment(q_from, q_up, Tf, up, moving, q_from[fi], q_from[fi]),
                                   self._segment(q_up, q_over, up, over, moving, q_from[fi], q_to[fi])[1:],
                                   self._segment(q_over, q_to, over, Tt, moving, q_to[fi], q_to[fi])[1:]])
            self.check(path, moving)
        low = min(self.clearance(path[i], sd)[0] for sd in moving for i in range(0, len(path), 5)) if moving else float('nan')
        return {'q': path, 'how': how, 'duration_s': len(path)*DT, 'lowest_m': low, 'sides': [sd['name'] for sd in moving]}

    def check(self, path, sides):
        ai = self.core.arm_idx; arm = path[:, ai]
        if ((arm < self.lo) | (arm > self.hi)).any(): raise RuntimeError('outside the arm joint range')
        v = np.abs(np.diff(arm, axis=0)).max()/DT
        if v > 2.: raise RuntimeError(f'joint speed {v:.2f} rad/s')
        for sd in sides:
            for i in list(range(0, len(path), 5))+[len(path)-1]:
                c, who = self.clearance(path[i], sd)
                if c < self.min_clear: raise RuntimeError(f'{sd["name"]} {who} {c*100:.1f} cm above the table at {i*DT:.2f} s')

    # ------------------------------------------------------------------------------------------------------------------------ execute
    def execute(self, plan, settle=.3):
        from deploy.run_student import mode_name
        link = self.link; q = plan['q']; ai, fi = self.core.arm_idx, self.core.finger_idx
        s = link.state(wait=.5)
        if mode_name(s) != 'hold': raise RuntimeError(f'bridge in {mode_name(s)}, need hold')
        if np.abs(s['arm_q']-q[0][ai]).max() > .05: raise RuntimeError('the robot is not at the planned start')
        qd = np.vstack([np.zeros((1, 14)), np.diff(q[:, ai], axis=0)/DT])
        n_tail = int(settle/DT); qq = np.vstack([q, np.repeat(q[-1:], n_tail, 0)]); qd = np.vstack([qd, np.zeros((n_tail, 14))])
        link.send(P.CMD_RUN); t_next = time.monotonic()
        for k in range(0, len(qq), 2):
            sl = slice(k, min(k+2, len(qq)))
            link.send(P.CMD_TICKS, n=sl.stop-sl.start, arm_q=qq[sl][:, ai], arm_qd=qd[sl], hand_q=qq[sl][:, fi])
            t_next += .02; dt = t_next-time.monotonic()
            if dt > 0: time.sleep(dt)
            s = link.state(wait=0.)
            if k > 4 and mode_name(s) != 'run': raise RuntimeError(f'bridge left RUN: {mode_name(s)} {s["fault"].decode()}')
        link.send(P.CMD_HOLD); time.sleep(.2); s = link.state(wait=.2)
        return float(np.abs(s['arm_q']-q[-1][ai]).max()), float(np.abs(s['hand_q']-q[-1][fi]).max())


def main():
    import argparse
    from deploy.direct_core import DirectCore
    from deploy.run_student import Link, q54, mode_name
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--to', default='start', help="'start' (the checkpoint start command) or a .json with q54 / q_target")
    p.add_argument('--task', default='tasks/task_p01L4vtec_left_take4'); p.add_argument('--config', default='rl/configs/student_p01L4Ad2cDtCV.json')
    p.add_argument('--ckpt', default='rl/runs/student_p01L4Ad2cDtCV_g3/student_p01L4Ad2cDtCV_it289_deploy.pt')
    p.add_argument('--v-lin', type=float, default=.08); p.add_argument('--min-clear', type=float, default=.025); p.add_argument('--dry-run', action='store_true')
    a = p.parse_args()
    core = DirectCore(ROOT/a.ckpt, ROOT/a.config, ROOT/a.task); link = Link(); s = link.state(wait=2.)
    if s is None: sys.exit('no bridge state')
    if a.to == 'start': qt = core.start_pose()
    else:
        import json; j = json.loads(Path(a.to).read_text()); qt = np.asarray(j.get('q_target') or j.get('q54'), float)
    q_now = q54(core, s); q_now[core.arm_idx] = s['arm_cmd']; q_now[core.finger_idx] = s['hand_cmd']   # from the held command (what the bridge streams)
    mv = CartMover(core, link, v_lin=a.v_lin, min_clear=a.min_clear); pl = mv.plan(q_now, qt)
    print(f"plan: {pl['how']}; sides {pl['sides']}; {pl['duration_s']:.1f} s; lowest hand / forearm point {pl['lowest_m']*100:.1f} cm above the table")
    if a.dry_run: return
    ea, eh = mv.execute(pl); print(f'done: arm error {ea:.3f} rad, hand error {eh:.3f} rad; bridge {mode_name(link.state(wait=.2))}')


if __name__ == '__main__':
    main()
