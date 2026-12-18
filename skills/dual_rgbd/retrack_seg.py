"""Repair tool: re-track a stretch where the merged pipette track is wrong, from one frame whose pose is right (checked by eye with bigov.py).
It uses the tracker's own fit / score (track_pip2.py) without chunking, so a good start pose is carried through the stretch in both directions.
BASE.npz:key = the existing full track (for the score comparison). Modes:
   init  OUT.npz BASE.npz:key f1 f2 ...             independent init_pose at these frames (+ score of the existing track there)
   score OUT.npz BASE.npz:key a b                   gate-free score of the existing track on frames a..b
   track OUT.npz BASE.npz:key START.npz:key:frame a b   track from that frame (pose from START) down to a and up to b
Then splice OUT into the full track (frames where its score is better / the overlay is right), slerp across what is still wrong, and rerun
roll_hmm.py + roll_vit.py on the spliced track.  History: 12-11 take, frames 225-305 (before the tracker's outside-image fix)."""
import sys, time
import numpy as np
from multiprocessing import Pool
mode, out, base_, rest = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
src = (__import__('pathlib').Path(__file__).resolve().parent/'track_pip2.py').read_text().split('\nOBS = {}')[0]; sys.argv = ['track_pip2.py', 'hand_world.npz', '/dev/null']; exec(src)   # the tracker's model, observation, fit and score (run from the work folder: hand_world.npz)
BASE = np.load(base_.split(':')[0])[base_.split(':')[1]]


def ijob(i):
    obs, palm, J = observe(i); x = init_pose(obs, palm, J); return i, x, score(obs, x, palm), score(obs, BASE[i], palm)


def scjob(args):
    i, x = args; obs, palm, J = observe(i); return score(obs, x, palm)


OBS = {}


def get_obs(i):
    if i not in OBS:
        if len(OBS) >= 4: OBS.pop(next(iter(OBS)))
        OBS[i] = observe(i)
    return OBS[i]


def run(args):
    order, x0 = args; X = {}; S = {}; xp = xpp = None
    for i in order:
        obs, palm, J = get_obs(i)
        if xp is None: x = fit(obs, x0, None, palm)
        else:
            xg = xp if xpp is None else np.r_[(Rot.from_rotvec(xp[:3])*Rot.from_rotvec(.5*(Rot.from_rotvec(xpp[:3]).inv()*Rot.from_rotvec(xp[:3])).as_rotvec())).as_rotvec(), 1.5*xp[3:]-.5*xpp[3:]]
            x = fit(obs, xg, xp, palm)
        X[i] = x; S[i] = score(obs, x, palm); xpp, xp = xp, x
    return X, S, {i: score(get_obs(i)[0], BASE[i], get_obs(i)[1]) for i in order[::5]}


if __name__ == '__main__':
    t0 = time.time()
    if mode == 'init':
        fr_ = [int(v) for v in rest]
        with Pool(len(fr_)) as pool: res = pool.map(ijob, fr_)
        for i, x, s, sb in res: print(f'frame {i}: init score {s:.0f} | existing track {sb:.0f} | tilt {np.degrees(np.arccos(Rot.from_rotvec(x[:3]).apply([0, 0, 1.])[2])):.1f} (existing {np.degrees(np.arccos(Rot.from_rotvec(BASE[i, :3]).apply([0, 0, 1.])[2])):.1f})')
        np.savez(out, frames=np.array(fr_), x=np.array([r[1] for r in res]), s=np.array([r[2] for r in res]), s_base=np.array([r[3] for r in res]))
    elif mode == 'score':
        XX = BASE; fr_ = list(range(int(rest[0]), int(rest[1])+1))
        with Pool(12) as pool: sc = pool.map(scjob, [(i, XX[i]) for i in fr_], chunksize=2)
        np.savez(out, frames=np.array(fr_), x=XX[fr_], s=np.array(sc))
    else:
        f_, k_, i0 = rest[0].split(':'); i0 = int(i0); Z = np.load(f_); x0 = Z[k_][list(Z['frames']).index(i0)]; a_, b_ = int(rest[1]), int(rest[2])
        with Pool(2) as pool: (Xb, Sb, Bb), (Xf, Sf, Bf) = pool.map(run, [(list(range(i0, a_-1, -1)), x0), (list(range(i0, b_+1)), x0)])
        X = {**Xb, **Xf}; S = {**Sb, **Sf}; fr_ = sorted(X); np.savez(out, frames=np.array(fr_), x=np.array([X[i] for i in fr_]), s=np.array([S[i] for i in fr_]))
        for i in sorted({**Bb, **Bf}): print(f'frame {i}: retrack score {S[i]:.0f} | existing {({**Bb, **Bf})[i]:.0f}')
    print('wrote', out, f'{time.time()-t0:.0f} s')
