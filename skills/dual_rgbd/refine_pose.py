"""Refit every frame of an object track from better start poses (12-17, after the roll stage): where the roll was wrong the tracker also tilted and
shifted the body to make the hook fit, so a corrected roll alone leaves the pose off. Per frame the tracker's own fit (depth, blue parts, band colour)
from each START pose; the tracker's chunk files + this file then go through merge_pip2.py together (Viterbi over all candidates).
   cd WORK && refine_pose.py OUT.npz START1.npz:key [START2.npz:key ...] --tex TEX.npz [--w-col .3] [--procs 24]"""
import sys, time
import numpy as np
from multiprocessing import Pool
av = sys.argv[1:]; PROCS = int(av[av.index('--procs')+1]) if '--procs' in av else 24; TEXF = av[av.index('--tex')+1]; WC = av[av.index('--w-col')+1] if '--w-col' in av else '.3'
out = av[0]; ST = [v for v in av[1:] if '.npz:' in v]
src = (__import__('pathlib').Path(__file__).resolve().parent/'track_pip2.py').read_text().split('\nOBS = {}')[0]
sys.argv = ['track_pip2.py', 'hand_world.npz', '/dev/null', '--tex', TEXF, '--w-col', WC, '--w-cols', '1', '--tol', '1e-4']; exec(src)
X0 = [np.load(v.split(':')[0])[v.split(':')[1]] for v in ST]


def job(i):
    obs, palm, J = observe(i); r = []
    for X in X0:
        x = fit(obs, X[i], X[i], palm, outer=3); r.append((x, score(obs, x, palm)))
    r.sort(key=lambda q: q[1]); r = (r*2)[:2]; return i, r


if __name__ == '__main__':
    t0 = time.time()
    with Pool(PROCS) as pool: res = sorted(pool.map(job, fr, chunksize=4), key=lambda q: q[0])
    np.savez_compressed(out, frames=np.array([q[0] for q in res]), x_fwd=np.array([q[1][0][0] for q in res]), s_fwd=np.array([q[1][0][1] for q in res]), x_bwd=np.array([q[1][1][0] for q in res]), s_bwd=np.array([q[1][1][1] for q in res]))
    print('wrote', out, '%.0f s' % (time.time()-t0))
