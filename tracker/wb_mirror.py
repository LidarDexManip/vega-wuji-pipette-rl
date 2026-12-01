"""(11-24) Mirror a train_tracker run on a node without a wandb login to wandb from this machine: every PERIOD s rsync its progress.jsonl
and log the new rows (flattened as train_tracker's own wandb logging: train/*, reward/*, share/*, raw/*) to one run, resumed by id (rows
already in the wandb run are skipped: its summary 'it'). Ends when done.marker appears on the node.
   wb_mirror.py HOST REMOTE_RUN_DIR LOCAL_DIR CONFIG.json NAME [--period 300] [--run-id ID] [--project vega-pipette] [--group p01_glove1]
e.g. setsid nohup .venv-rl-head/bin/python tracker/wb_mirror.py USER@NODE /data/USER/vega-wuji-pipette-rl/tracker/runs/kin_p01g1b_g3 \
       tracker/runs/kin_p01g1b_g3_wbmirror tracker/configs/kin_p01g1b_g3.json kin_p01g1b_g3 --run-id 046afeb456bc > .../mirror.log 2>&1 &"""
import argparse, json, os, subprocess, time, uuid
import wandb

p = argparse.ArgumentParser(); p.add_argument('host'); p.add_argument('rdir'); p.add_argument('ldir'); p.add_argument('config'); p.add_argument('name')
p.add_argument('--period', type=float, default=300.); p.add_argument('--run-id'); p.add_argument('--project', default='vega-pipette'); p.add_argument('--group', default='p01_glove1')
p.add_argument('--once', action='store_true', help='one pass, then finish (e.g. a run that was stopped without done.marker)')
A = p.parse_args()
SSH = 'ssh -o BatchMode=yes -o ConnectTimeout=20'
os.makedirs(A.ldir, exist_ok=True); stf = os.path.join(A.ldir, 'mirror_state.json')
S = json.load(open(stf)) if os.path.exists(stf) else {'id': A.run_id or uuid.uuid4().hex[:12], 'last_it': 0}
if A.run_id: S['id'] = A.run_id
run = wandb.init(project=A.project, name=A.name, group=A.group, tags=['teacher', 'glove1', 'mirrored'], id=S['id'], resume='allow', dir=A.ldir,
                 config=json.load(open(A.config)), notes=f'mirrored from {A.host}:{A.rdir}/progress.jsonl every {A.period:g} s')
S['last_it'] = max(S['last_it'], int(run.summary.get('it', 0) or 0))
print('URL', run.url, 'resuming after it', S['last_it'], flush=True)


def row2log(r):
    skip = ('it', 'env_steps', 'episode_return', 'episode_len_steps', 'episodes_ended')
    d = {f'train/{k}': v for k, v in r.items() if isinstance(v, (int, float)) and not isinstance(v, bool) and k not in skip and not k.startswith('reward_')}
    if 'reward_total_per_step' in r:
        d.update({'reward/total_per_step': r['reward_total_per_step'], 'reward/positive_per_step': r['reward_pos_per_step'],
                  'reward/negative_per_step': r['reward_neg_per_step'], 'reward/_other': r['reward_other_per_step']})
        d.update({f'reward/{k}': v for k, v in r['reward_terms'].items()}); d.update({f'share/{k}': v for k, v in r['reward_share'].items()})
        d.update({f'raw/{k}': v for k, v in r['reward_raw'].items()})
    if 'episode_return' in r: d['reward/episode_return'] = r['episode_return']; d['train/episode_len_steps'] = r['episode_len_steps']
    d['it'] = r['it']; return d


while True:
    subprocess.run(f'rsync -q -e "{SSH}" {A.host}:{A.rdir}/progress.jsonl {A.ldir}/progress.jsonl', shell=True)
    n = 0
    if os.path.exists(f'{A.ldir}/progress.jsonl'):
        for l in open(f'{A.ldir}/progress.jsonl'):
            if not l.strip(): continue
            r = json.loads(l)
            if r['it'] <= S['last_it']: continue
            run.log(row2log(r), step=int(r['env_steps'])); S['last_it'] = r['it']; n += 1
    json.dump(S, open(stf, 'w')); print(time.strftime('%H:%M:%S'), 'logged', n, 'rows, last it', S['last_it'], flush=True)
    if A.once: break
    if subprocess.run(f'{SSH} {A.host} test -f {A.rdir}/done.marker', shell=True).returncode == 0: print('run done', flush=True); break
    time.sleep(A.period)
run.finish()
