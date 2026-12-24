"""fork_live.py SRC DST : seed tracker/runs/DST so that train_tracker.py RESUMES the RUNNING run SRC from its last 5-minute save (latest.pt, ihg_latest.pt,
wm_latest.pt, b2_latest.json, state.json are written together). Waits for a save that is at least 8 s old and has 5 consistent time stamps, copies, and
checks that no file changed meanwhile. Prints the env step count of the fork."""
import json, shutil, sys, time
from pathlib import Path
R = Path('/data/jren313/vega-wuji-pipette-rl/tracker/runs'); src = R/sys.argv[1]; dst = R/sys.argv[2]; F = ['latest.pt', 'ihg_latest.pt', 'wm_latest.pt', 'b2_latest.json', 'state.json']
assert not dst.exists(), dst; tmp = R/('_seed_'+sys.argv[2]); shutil.rmtree(tmp, ignore_errors=True)
for _ in range(200):
    m0 = [(src/f).stat().st_mtime for f in F]; age = time.time()-max(m0)
    if max(m0)-min(m0) > 5 or age < 8 or age > 240: time.sleep(4); continue
    tmp.mkdir()
    for f in F: shutil.copy2(src/f, tmp/f)
    if [(src/f).stat().st_mtime for f in F] == m0: break
    shutil.rmtree(tmp); time.sleep(4)
else: raise SystemExit('no consistent save found')
s = json.load(open(tmp/'state.json')); b2 = json.load(open(tmp/'b2_latest.json'))
st = dict(env_steps=s['env_steps'], wall_s=s['wall_s'], it=s['it'], status='forked', starts=0, ckpts=[], real_steps=s['real_steps'], voc_scale=s['voc_scale'], its_at_level=s['its_at_level'],
          forked_from='%s latest save at %d env steps (it %d), itself %s' % (src, s['env_steps'], s['it'], s.get('forked_from')))
(tmp/'state.json').write_text(json.dumps(st, indent=1)+'\n'); tmp.rename(dst)
print('seeded', dst.name, 'from', src.name, 'env_steps', s['env_steps'], 'it', s['it'], 'real', s['real_steps'], 'stab_on', b2.get('stab_on'), '| save age %.0f s' % age)
