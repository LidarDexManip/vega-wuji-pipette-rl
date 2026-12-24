"""fork_final.py SRC DST : as fork_live.py, for a run SRC that has ENDED: seed tracker/runs/DST from SRC's last save (latest.pt, ihg_latest.pt, wm_latest.pt, b2_latest.json, state.json),
whatever its age; the five files must have consistent time stamps and must not change during the copy."""
import json, shutil, sys, time
from pathlib import Path
R = Path('/data/jren313/vega-wuji-pipette-rl/tracker/runs'); src = R/sys.argv[1]; dst = R/sys.argv[2]; F = ['latest.pt', 'ihg_latest.pt', 'wm_latest.pt', 'b2_latest.json', 'state.json']
assert not dst.exists(), dst; tmp = R/('_seed_'+sys.argv[2]); shutil.rmtree(tmp, ignore_errors=True)
for _ in range(60):
    m0 = [(src/f).stat().st_mtime for f in F]; age = time.time()-max(m0)
    if max(m0)-min(m0) > 90 or age < 8: time.sleep(4); continue
    tmp.mkdir()
    for f in F: shutil.copy2(src/f, tmp/f)
    if [(src/f).stat().st_mtime for f in F] == m0: break
    shutil.rmtree(tmp); time.sleep(4)
else: raise SystemExit('no consistent save found')
s = json.load(open(tmp/'state.json')); b2 = json.load(open(tmp/'b2_latest.json'))
st = dict(env_steps=s['env_steps'], wall_s=s['wall_s'], it=s['it'], status='forked', starts=0, ckpts=[], real_steps=s['real_steps'], voc_scale=s['voc_scale'], its_at_level=s['its_at_level'],
          forked_from='%s final save at %d env steps (it %d, status %s), itself %s' % (src, s['env_steps'], s['it'], s.get('status'), s.get('forked_from')))
(tmp/'state.json').write_text(json.dumps(st, indent=1)+'\n'); tmp.rename(dst)
print('seeded', dst.name, 'from', src.name, 'env_steps', s['env_steps'], 'it', s['it'], 'real', s['real_steps'], 'stab_on', b2.get('stab_on'), '| save age %.0f s | spread of the 5 time stamps %.0f s' % (age, max(m0)-min(m0)))
