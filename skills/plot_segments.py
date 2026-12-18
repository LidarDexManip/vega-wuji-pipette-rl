"""(12-03) views of skills/data/segments.json (system python3: matplotlib + PIL)
  timeline:  python3 skills/plot_segments.py timeline skills/data/segments.json out.png
  sheet:     python3 skills/plot_segments.py sheet skills/data/segments.json out.jpg TAKE [TAKE ...]
             one RGB frame per segment (its middle), labelled; frames are fetched from the HF release on demand into
             ~/Downloads/wuji-glove-demo_hf/<folder>/rgb/ (the release's own layout)"""
import csv, json, os, sys, urllib.request
from pathlib import Path
import numpy as np

COL = {'idle': '#e9ecef', 'reach': '#74c0fc', 'preshape': '#a5d8ff', 'grasp_surface': '#1864ab', 'grasp_rack': '#1864ab', 'grasp_cap': '#1864ab',
       'lift': '#2b8a3e', 'extract': '#2b8a3e', 'transport': '#8ce99a', 'reorient': '#fab005', 'twist': '#fab005', 'regrasp': '#e8590c', 'gait_step': '#c92a2a',
       'press': '#9c36b5', 'hold': '#ced4da', 'place': '#5c940d', 'place_rack': '#5c940d', 'release': '#4dabf7', 'retreat': '#a5d8ff'}
BUNDLE = Path(os.path.expanduser('~/Downloads/wuji-glove-demo_hf')); REPO = 'LIDAR-GT/wuji-glove-demo'
folder = lambda take: take if take.startswith('cap') else f'left_pipette_{take}'


def timeline(segs, out):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; from matplotlib.patches import Patch
    takes = list(dict.fromkeys(r['take'] for r in segs)); fig, ax = plt.subplots(figsize=(18, .32*len(takes)+1.6))
    for i, tk in enumerate(takes):
        for r in (r for r in segs if r['take'] == tk):
            ax.barh(i, r['t1']-r['t0'], left=r['t0'], color=COL.get(r['label'], 'k'), edgecolor='white', linewidth=.4, height=.8)
    ax.set_yticks(range(len(takes))); ax.set_yticklabels(takes, fontsize=7); ax.invert_yaxis(); ax.set_xlabel('time (s)'); ax.grid(axis='x', alpha=.3)
    used = list(dict.fromkeys(r['label'] for r in segs)); ax.legend(handles=[Patch(color=COL.get(k, 'k'), label=k) for k in COL if k in used], ncol=10, fontsize=7, loc='upper center', bbox_to_anchor=(.5, 1.06))
    ax.set_title('motion segments per take (%d segments)' % len(segs), pad=28); fig.tight_layout(); fig.savefig(out, dpi=100); print('wrote', out)


def sheet(segs, out, takes, ncol=8):
    from PIL import Image, ImageDraw
    tiles = []
    for tk in takes:
        f = folder(tk); rows = list(csv.DictReader(open(BUNDLE/f/'frames.csv'))); t = np.array([float(r['relative_time_s']) for r in rows])
        for r in (r for r in segs if r['take'] == tk):
            row = rows[int(np.argmin(np.abs(t-.5*(r['t0']+r['t1']))))]; dst = BUNDLE/f/row['rgb_path']
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True); urllib.request.urlretrieve(f'https://huggingface.co/datasets/{REPO}/resolve/main/{f}/{row["rgb_path"]}', dst)
            im = Image.open(dst).convert('RGB').resize((240, 180)); d = ImageDraw.Draw(im)
            txt = '%s %.1f-%.1f s\n%s %s' % (tk.replace('rack_pickup', 'rack').replace('cap_twist', 'cap'), r['t0'], r['t1'], r['label'], r.get('detail', '') or '')
            d.rectangle([0, 0, 240, 28], fill=COL.get(r['label'], 'black')); d.text((3, 2), txt, fill='black' if r['label'] in ('idle', 'hold', 'transport', 'preshape', 'retreat', 'reach', 'release') else 'white')
            tiles.append(im)
    W = Image.new('RGB', (240*ncol, 180*((len(tiles)+ncol-1)//ncol)), 'white')
    for i, im in enumerate(tiles): W.paste(im, (240*(i % ncol), 180*(i//ncol)))
    W.save(out, quality=88); print('wrote', out, len(tiles), 'tiles')


if __name__ == '__main__':
    cmd, src, out = sys.argv[1:4]; segs = json.loads(Path(src).read_text())['segments']
    timeline(segs, out) if cmd == 'timeline' else sheet(segs, out, sys.argv[4:])
