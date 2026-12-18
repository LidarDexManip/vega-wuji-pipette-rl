"""data.json for the dual-view retarget viewer (index.html): one record per clip.
   python -I export_view.py RET.npz PIP.npz OUT.json "ID|LABEL|PREFIX|REPLAY.npz|VIDEO.mp4|STRIDE|WHAT" ...     (REPLAY.npz may be empty: reference only)
(12-12) REPLAY may list recordings separated by commas; one made by mppi_ref.py (its ckpt starts with MPPI) turns the clip into
reference | open loop | MPPI: error curves of both against the reference, the MPPI contacts as a second set of strips, and its notes."""
import sys, json
from pathlib import Path
import numpy as np, mujoco
from scipy.ndimage import median_filter
from scipy.spatial.transform import Rotation as Rot
ROOT = Path(__file__).resolve().parents[3]; ret, pip, out = sys.argv[1], sys.argv[2], sys.argv[3]; REFS = [a.split('|') for a in sys.argv[4:]]
TK = json.loads((Path(ret).parent/'take.json').read_text()) if (Path(ret).parent/'take.json').exists() else {}   # run.sh's take.json in the work folder: task (object) and recorded hand
TASK = ROOT/(__import__('os').environ.get('DUAL_TASK') or TK.get('task') or 'tasks/task_p01L4vtecG_left_take4_onilab'); HANDN = TK.get('hand', 'right')
OBJ = json.loads((TASK/'object.json').read_text()) if (TASK/'object.json').exists() else dict(name='pipette'); PIPETTE = OBJ['name'] == 'pipette'; ON = OBJ.get('label', OBJ['name'])   # how the texts call the object
TOP = 'plunger' if PIPETTE else OBJ.get('colour', {}).get('part', 'top')   # the end that +z of the object frame points to
Z = np.load(ret, allow_pickle=True); P = np.load(pip); n = len(Z['touch']); FING = ['thumb', 'index', 'middle', 'ring', 'little']
SEG = json.loads(Path(out).with_name('segments.json').read_text())   # [{a, b, label}]


def flicks(roll, win=8, thr=25.):
    ws = median_filter(roll, 9, mode='nearest'); v = np.r_[ws[win:]-ws[:-win], np.zeros(win)]; mov = np.abs(v) > thr; runs = []; s = None
    for i in range(len(roll)+1):
        if i < len(roll) and mov[i]:
            if s is None: s = i
        elif s is not None:
            a, b = s, min(i-1+win, len(roll)-1)
            if runs and a <= runs[-1][1]: runs[-1][1] = b
            else: runs.append([a, b])
            s = None
    return runs


def curve(name, short, unit, y, y2=None):
    y = np.asarray(y, float); lo, hi = float(y.min()), float(y.max())
    if y2 is not None: lo, hi = min(lo, float(np.min(y2))), max(hi, float(np.max(y2)))
    c = dict(name=name, short=short, unit=unit, y=np.round(y, 1).tolist(), min=round(lo, 1), max=round(hi, 1))
    if y2 is not None: c['y2'] = np.round(np.asarray(y2, float), 1).tolist()
    return c


wr = P['world_roll']-P['world_roll'][0]; H = Z['human_j']; pz = H[:, [0, 5, 9, 13, 17], 2].mean(1)*1e3; fl = flicks(wr); turnsA = turnsB = 0.
clips = [dict(id='take', label='Recorded take with the retarget overlaid', video='align.mp4', fps=30, frames=n, frame0=0, frameStep=1, frameName='frame',
              lede=f'A {n/30:.0f} s {HANDN}-hand demonstration of in-hand {ON} handling, recorded by two facing RGB-D cameras and retargeted to the Wuji glove hand. Pick a clip, then play it or drag the timeline to any frame.',
              caption='Left pair: RealSense D435i. Right pair: ZED Mini (left eye). In each pair the raw crop is beside the same crop with the retargeted Wuji hand and the tracked '+ON+' drawn over it (magenta outline). The overlay is the kinematic solution'+(', mirrored back to the right hand.' if HANDN == 'right' else ' (a left-hand take goes onto the left robot hand as it is, without mirroring).'),
              bands=SEG, ticks=fl, tickLabel='finger flick' if PIPETTE else 'fast roll', fingers=FING, contact=[''.join('1' if v else '0' for v in Z['contact'][:, k]) for k in range(5)],
              curves=[curve(f'Roll of the {ON} about its axis, in the world', 'roll', 'deg', wr), curve(f'Palm position along the {ON} axis '+('(+ toward the plunger, - toward the tip)' if PIPETTE else f'(0 = tip, {TOP} end at %.0f mm)' % (OBJ.get('z_top', 0)*1e3)), 'palm', 'mm', pz)],
              notes=json.loads(Path(out).with_name('notes_take.json').read_text()))]
if REFS:
    m = mujoco.MjModel.from_xml_path(str(TASK/'scene.xml')); d = mujoco.MjData(m); wb, ob = m.body('right_wrist').id, m.body('right_object').id
for cid, label, prefix, replay, video, stride, what in REFS:
    R = np.load(prefix+'_ref.npz', allow_pickle=True); meta = json.loads(str(R['meta'])); LR, Lp, con = R['LR'], R['Lp'], R['contact']; T = len(LR); st = int(stride); ks = np.arange(0, T, st); pre = int(round(meta['pre_s']/.02)); mf = int(R['motion_frames'])
    rel = np.einsum('ji,njk->nik', LR[0], LR); tw = np.degrees(np.unwrap(np.arctan2(rel[:, 1, 0]-rel[:, 0, 1], rel[:, 0, 0]+rel[:, 1, 1]))); zw = -np.einsum('ni,ni->n', LR[:, :, 2], Lp)*1e3; zw = zw-zw[0]
    curves = [curve(f'Twist of the {ON} about its axis, relative to the hand', 'twist', 'deg', tw[ks]), curve(f'Hand shift along the {ON} since the start', 'slide', 'mm', zw[ks])]
    recs = [r for r in replay.split(',') if r and Path(r).exists()]; rk = {('mppi' if str(dict(np.load(r, allow_pickle=True)).get('ckpt', '')).startswith('MPPI') else 'open'): r for r in recs}; phys = 'mppi' in rk
    has_rep = bool(replay and Path(replay).exists()) and not phys
    notes = [dict(title='What this clip is', items=[
        'Frames %d to %d of the take at real speed, as a 50 Hz reference: %.1f s of motion after a %.1f s start hold, then a %.1f s final hold.' % (meta['window'][0], meta['window'][1], meta['motion_s'], meta['pre_s'], meta['hold_s']),
        ('Columns: the kinematic reference'+(', its commands played open loop in physics' if 'open' in rk else '')+', and the physically feasible motion found by MPPI. Rows: two fixed views.') if phys else
        'Left two tiles: the kinematic reference from two fixed views. Right two tiles: the same commands played open loop in physics, with no policy.' if has_rep else 'The kinematic reference from two fixed views (no physics).',
        what,
        f'Twist of the {ON} relative to the hand at the end of the clip: %.0f deg (range %.0f to %.0f). Positive = counter-clockwise seen from the {TOP} end. Hand shift along the {ON}: %.0f to %.0f mm (negative = toward the tip).' % (tw[-1], tw.min(), tw.max(), zw.min(), zw.max()),
        'Files: %s_ref.npz, _start.npz and _goal.npz.' % Path(prefix).relative_to(ROOT),
        'Wrist path from the video: up to %.0f mm of travel and %.0f deg of turn; arm IK error at most %.1f mm.' % (meta['wrist']['travel_max_mm'], meta['wrist']['rot_max_deg'], meta['wrist']['ik_max_mm'])])]
    if has_rep:
        Q = np.load(replay, allow_pickle=True)['qpos'][:, 0]; e = np.zeros(T); ea = np.zeros(T); dist = np.zeros(T)
        for k in range(T):
            d.qpos[:] = Q[min(k, len(Q)-1)]; mujoco.mj_kinematics(m, d); Rw = d.xmat[wb].reshape(3, 3); Lr = Rw.T@d.xmat[ob].reshape(3, 3); lp = Rw.T@(d.xpos[ob]-d.xpos[wb])
            e[k] = np.linalg.norm(lp-Lp[k])*1e3; ea[k] = np.degrees(np.arccos(np.clip((np.trace(LR[k].T@Lr)-1)/2, -1, 1))); dist[k] = np.linalg.norm(lp)*1e3
        drop = np.flatnonzero(dist > 180); curves.append(curve('Open-loop replay: pipette pose error vs the reference', 'replay err', 'deg', np.minimum(ea[ks], 180.)))
        notes.append(dict(title='Open-loop replay', items=[
            ('The pipette leaves the hand at %.1f s.' % (drop[0]*.02) if len(drop) else 'The pipette stays in the hand for the whole clip, but it does not follow the reference.')+' This plays the reference commands with no feedback. The reference is finger gaiting with fingertips that slide on the surface, so position commands alone do not carry the pipette; a policy has to supply the grip forces.',
            'Pose error against the reference: median %.0f mm and %.0f deg over the clip.' % (np.median(e), np.median(ea))]))
    fing_c, con_c = FING, [''.join('1' if v else '0' for v in con[ks, k]) for k in range(5)]
    if phys:
        CZ_ = .5*max(p_[0] for p_ in OBJ['profile']) if OBJ.get('kind') == 'revolve' else .06
        def errs_(Q):   # object centre (mm) and axis (deg) against the reference relation; the roll about the axis is left out
            ec = np.zeros(T); ea = np.zeros(T)
            for k in range(T):
                d.qpos[:] = Q[min(k, len(Q)-1)]; mujoco.mj_kinematics(m, d); Rw = d.xmat[wb].reshape(3, 3); Lr = Rw.T@d.xmat[ob].reshape(3, 3); lp = Rw.T@(d.xpos[ob]-d.xpos[wb])
                ec[k] = np.linalg.norm(lp+CZ_*Lr[:, 2]-Lp[k]-CZ_*LR[k][:, 2])*1e3; ea[k] = np.degrees(np.arccos(np.clip(Lr[:, 2]@LR[k][:, 2], -1, 1)))
            return ec, ea
        ecm, eam = errs_(np.load(rk['mppi'], allow_pickle=True)['qpos'][:, 0]); eo = errs_(np.load(rk['open'], allow_pickle=True)['qpos'][:, 0]) if 'open' in rk else None
        curves.append(curve(f'Centre of the {ON} against the kinematic reference: MPPI'+(' (line), open loop (dashed, capped at 60)' if eo else ''), 'centre err', 'mm', ecm[ks], np.minimum(eo[0][ks], 60.) if eo else None))
        curves.append(curve(f'Axis of the {ON} against the kinematic reference: MPPI'+(' (line), open loop (dashed, capped at 60)' if eo else ''), 'axis err', 'deg', eam[ks], np.minimum(eo[1][ks], 60.) if eo else None))
        mpre = str(rk['mppi'])[:-len('_rec.npz')]; Mp = np.load(mpre+'_ref.npz', allow_pickle=True); mm = json.loads(str(Mp['meta']))['mppi']; conM = np.asarray(Mp['contact'], bool); ag = mm['args']
        rob = json.loads(Path(mpre+'_robust.json').read_text()) if Path(mpre+'_robust.json').exists() else None
        fing_c = FING+[f_+', MPPI' for f_ in FING]; con_c = con_c+[''.join('1' if v else '0' for v in conM[ks, k]) for k in range(5)]
        items = ['The right column is real physics with nothing helping the %s: every 20 ms the finger commands of the reference get a residual that is planned from %d sampled rollouts over %.1f s (MPPI); the arm plays the reference. Replaying the stored commands from the start state gives exactly this motion.' % (ON, ag['K'], ag['H']),
                 'The %s against the kinematic reference: centre %.1f mm median, %.1f mm at the 95th percentile, %.1f mm at the end; axis %.1f deg median, %.1f deg at the 95th percentile, %.1f deg at the end.' % (
                     ON, mm['centre_mm']['p50'], mm['centre_mm']['p95'], mm['centre_mm']['end'], mm['axis_deg']['p50'], mm['axis_deg']['p95'], mm['axis_deg']['end']),
                 'Roll about its own axis is only weakly held (the %s is round): %.0f deg median from the reference, %.0f deg at the end.' % (ON, mm['roll_deg']['p50'], mm['roll_deg']['end']),
                 ('The %s is touched by at least %d hand links at every step' % (ON, mm['links_min']) if mm['steps_under2_links'] == 0 else 'Fewer than two hand links touch the %s on %d of %d steps (%.2f s)' % (ON, mm['steps_under2_links'], mm['steps'], mm['steps_under2_links']*.02))
                 +' (median %d). Fingertips touching, thumb to little finger: %s of the steps; in the kinematic reference %s. The lower five strips on the timeline are the MPPI contacts.' % (
                     mm['links_p50'], ', '.join('%.0f %%' % (100*v) for v in mm['distal_share']), ', '.join('%.0f %%' % (100*v) for v in con.mean(0))),
                 'Finger commands differ from the reference by %.2f rad rms (largest %.2f rad). Largest command step in 20 ms: %.2f rad.' % (mm['residual_rad']['rms'], mm['residual_rad']['max'], mm['cmd_step_rad']['max'])]
        if rob: items.append('How nominal it is: the same commands replayed open loop with the physics changed (friction x 0.8 and 1.2, %s mass x 0.7 and 1.5, finger gain x 0.9 and 1.1, command noise 0.01 rad three times) keep the %s in the hand in %d of %d runs%s. A policy that tracks this reference has to supply the feedback.' % (
            ON, ON, sum(o['held'] for o in rob[1:]), len(rob)-1, '' if all(o['held'] for o in rob[1:]) else '; dropped with: '+', '.join(o['name'] for o in rob[1:] if not o['held'])))
        fin_ = prefix+'_mppi' if Path(prefix+'_mppi_ref.npz').exists() else mpre
        items.append('Files: %s_ref.npz, _start.npz and _goal.npz, same format as the kinematic ones (commands = executed, relation, fingers and contacts = achieved).' % Path(fin_).relative_to(ROOT))
        notes.append(dict(title='Physically feasible motion (MPPI)', items=items))
        if eo:
            dr_ = np.flatnonzero(eo[0] > 60.); where = 'is more than 60 mm from its place in the hand from %.1f s on' % (dr_[0]*.02) if len(dr_) else 'stays in the hand but does not follow'
            notes.append(dict(title='Open loop (middle column)', items=['The reference commands played with no feedback: the %s %s (end: %.0f mm, %.0f deg off).' % (ON, where, eo[0][-1], eo[1][-1])]))
    bands = [dict(a=0, b=(pre-1)//st, label='start hold'), dict(a=pre//st, b=(mf-1)//st, label='motion'), dict(a=mf//st, b=len(ks)-1, label='final hold')]
    clips.append(dict(id=cid, label=label, video=video, fps=50/st, frames=len(ks), frame0=0, frameStep=st, frameName='step', lede='',
                      caption=('Simulation, white background. Columns: kinematic reference'+(', open-loop replay' if 'open' in rk else '')+', MPPI result; rows: two fixed views. Hand in tan, ' if phys else 'Simulation, white background: reference from two views'+(', then its open-loop physics replay from the same views' if has_rep else '')+'. Hand in tan, ')+('pipette in blue, hook, button and ejector in orange.' if PIPETTE else f'{ON} in blue, its {TOP} in orange.'),
                      bands=bands, ticks=flicks(tw[ks], win=max(2, round(8*50/30/st)), thr=25.), tickLabel='fast twist', fingers=fing_c, contact=con_c, curves=curves, notes=notes))
Path(out).write_text('[\n'+',\n'.join(json.dumps(c, separators=(',', ':')) for c in clips)+'\n]\n'); print('wrote', out, '%.0f KB' % (Path(out).stat().st_size/1e3), [c['id'] for c in clips])
