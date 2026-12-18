#!/usr/bin/env python
"""(12-12) One line per segment of WORK/mppi (mppi_refs.sh): open loop, the MPPI result, contacts, how nominal it is.
   mppi_table.py WORK [--json OUT.json]"""
import sys, json, glob
from pathlib import Path
W = Path(sys.argv[1])/'mppi'; rows = []
for f in sorted(glob.glob(str(W/'*_robust.json'))):
    l = Path(f).name[:-len('_robust.json')]; s = json.load(open(W/f'{l}_log.json'))['summary']; o = json.load(open(W/f'{l}_open_log.json'))['summary']; rb = json.load(open(f))
    acc = None
    rows.append(dict(label=l, steps=s['steps'], open_loop='lost at %.1f s' % o['drop_s'] if o['dropped'] else 'held, end %.0f mm %.0f deg' % (o['centre_mm']['end'], o['axis_deg']['end']),
                     held=not s['dropped'], centre=s['centre_mm'], axis=s['axis_deg'], roll_end=s['roll_deg']['end'], links_p50=s['links_p50'], links_min=s['links_min'], under2=s['steps_under2_links'],
                     distal=s['distal_share'], res_rms=s['residual_rad']['rms'], res_max=s['residual_rad']['max'], cmd_step_max=s['cmd_step_rad']['max'], robust_held=sum(r['held'] for r in rb[1:]), robust_n=len(rb)-1,
                     wall_s=s['wall_s'], args={k: s['args'].get(k) for k in ('K', 'H', 'knots', 'sig_f', 'w_hold', 'hold_below', 'w_con', 'ess')}))
print('%-9s | %-22s | %-5s | centre mm p50 / p95 / end | axis deg p50 / p95 / end | roll end | links p50, min, steps < 2 | residual rms | perturbed replays held' % ('segment', 'open loop', 'MPPI'))
for r in rows:
    print('%-9s | %-22s | %-5s | %6.1f / %5.1f / %5.1f     | %6.1f / %5.1f / %5.1f    | %6.0f   | %d, %d, %3d                 | %.3f        | %d of %d' % (
        r['label'], r['open_loop'], 'held' if r['held'] else 'LOST', r['centre']['p50'], r['centre']['p95'], r['centre']['end'], r['axis']['p50'], r['axis']['p95'], r['axis']['end'], r['roll_end'],
        r['links_p50'], r['links_min'], r['under2'], r['res_rms'], r['robust_held'], r['robust_n']))
if '--json' in sys.argv: json.dump(rows, open(sys.argv[sys.argv.index('--json')+1], 'w'), indent=1)
