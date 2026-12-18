"""Contact-type timeline site for a set of reference clips (user 12-14: "check the contact type for the 11 episodes ... generate the contact
type time table and viewer"). Per clip and 20 ms reference step, every hand link gets a contact type from the reference's kinematics alone
(skills/contact_type_ref.py timeline(): in contact = gap < 1 mm; slip speed at the contact point < 5 mm/s = stick, 5-20 = slow slip,
>= 20 = slide; rolling / spin about the normal as side tracks). Unlike contact_type_ref.py's own link list this one also has the five
proximal_abd bodies (they carry collision geoms and do touch).

   python -I make_site.py CLIPS.json HF_DIR OUT_DIR
CLIPS.json = the dataset's clips.json (clip, category, folder, take, ...); HF_DIR/<folder>/{ref,start}.npz. Writes OUT_DIR/episodes.json,
tl_<clip>.json, poly_<clip>.json (12-15: the contact polyhedron, below), pose_<clip>.json (float32 [K, bodies, 7] pos + quat wxyz, base64 in JSON as the artifact host serves no .bin), scene3d.json.
index.html (next to this file) is the page.
Contact polyhedron (user 12-15: "visualize the contact point polyhedron"): per step the convex hull of the contact points, one point per link that
the page shows in contact = the mean of its MuJoCo contacts within 1 mm (margins raised), the definition of skills/contact_volume.py (the training
reward's contact volume); fewer than 4 points = no volume. poly json: data = float32 [K, links, 3] world points (NaN = no contact) + uint8 triangles,
nt = triangles per step, vol = cm^3 per step."""
import sys, json, copy, base64, numpy as np, mujoco
from scipy.spatial import ConvexHull, QhullError
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import contact_type_ref as C
clips = json.load(open(sys.argv[1])); PAGE = json.load(open(sys.argv[4])) if len(sys.argv) > 4 else None   # optional PAGE.json: title, intro, notes, overlay video
HF, OUT = Path(sys.argv[2]), Path(sys.argv[3]); OUT.mkdir(parents=True, exist_ok=True)
V_STICK, V_SLIDE, GAP, NEAR, W_ROT = 5., 20., 1., 5., 35.
b64 = lambda a: base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()
FI = ['thumb', 'index', 'middle', 'ring', 'pinky']; G = None; scene = None; eps = []
for c in clips:
    R = dict(np.load(HF/c['folder']/'ref.npz', allow_pickle=True)); St = np.load(HF/c['folder']/'start.npz', allow_pickle=True); meta = json.loads(str(R['meta'])); an = [str(x) for x in R['act_names']]
    if G is None:
        G = C.Geo(meta['task'], an); m, d = G.m, G.d; task = meta['task']
        if not any(m.geom_bodyid[g] == G.ob for g in G.og): G.og = [g for g in range(m.ngeom) if m.geom_bodyid[g] == G.ob and m.geom_contype[g]+m.geom_conaffinity[g] > 0 and m.geom_group[g] != 1]   # (12-15) Geo selects contype 2 / conaffinity 0 (the _rp pieces); the ONiLAB pieces have other masks
        assert G.og, 'no pipette collision pieces found'
        hk = [m.geom_pos[g][2] for g in range(m.ngeom) if m.geom_bodyid[g] == G.ob and 'hook' in m.geom(g).name and m.geom_group[g] != 1]   # (12-15) ONiLAB names its hook pieces *_hook_*; Geo only knows the old ones
        if G.hookz == 0. and hk: G.hookz = float(np.mean(hk)); print('hook height from %d pieces: %.4f m' % (len(hk), G.hookz))
        for f in C.FING:   # + the abduction bodies
            n = f.replace('_finger', '')+' proximal_abd'; b = m.body(f'right_{f}_proximal_abd').id; G.B[n] = b; G.hg[n] = [g for g in range(m.ngeom) if m.geom_bodyid[g] == b and m.geom_contype[g]+m.geom_conaffinity[g] > 0]
        link_of = {b: n for n, b in G.B.items()}
        for b in range(m.nbody):   # tips etc. take the colour of the link they hang on
            x = b
            while x and x not in link_of: x = m.body_parentid[x]
            if x and b not in link_of: link_of[b] = link_of[x]
        hand = set(link_of); keep = {G.ob} | {i for i in range(m.nbody) if m.body(i).name in ('plunger_carrier', 'pipette_plunger')}
        bodies, parts, verts, faces, nv, nf = [], [], [], [], 0, 0; DARK = ('hook', 'eject_button', 'plunger_cap', 'visual_4_body', 'visual_4_cap')
        for g in range(m.ngeom):
            b = int(m.geom_bodyid[g])
            if b not in keep | hand or m.geom_group[g] != 1 or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH: continue
            me = m.geom_dataid[g]; v = m.mesh_vert[m.mesh_vertadr[me]:m.mesh_vertadr[me]+m.mesh_vertnum[me]].astype(np.float64); f = m.mesh_face[m.mesh_faceadr[me]:m.mesh_faceadr[me]+m.mesh_facenum[me]]
            Rg = np.zeros(9); mujoco.mju_quat2Mat(Rg, m.geom_quat[g]); v = v@Rg.reshape(3, 3).T+m.geom_pos[g]
            if b not in bodies: bodies.append(b)
            parts.append(dict(body=bodies.index(b), link=link_of.get(b), dark=int(any(s in m.geom(g).name for s in DARK)), v0=nv, nv=len(v), f0=nf, nf=len(f)))
            verts.append(v.astype(np.float32)); faces.append(f.astype(np.uint32)); nv += len(v); nf += len(f)
        (OUT/'scene3d.json').write_text(json.dumps(dict(data=b64(np.concatenate(verts))+b64(np.concatenate(faces))))); scene = dict(mesh='scene3d.json', nbody=len(bodies), nvert=nv, nface=nf, parts=parts)
        oq = G.oq; LN = list(G.B); li_ = {b: i for i, b in enumerate(G.B.values())}; m2 = copy.copy(m); m2.geom_margin[:] = np.maximum(m2.geom_margin, GAP*1e-3); d2 = mujoco.MjData(m2)   # a copy with a 1 mm contact margin, for the contact points only
        if m2.npair: m2.pair_margin[:] = np.maximum(m2.pair_margin, GAP*1e-3)
    assert meta['task'] == task, 'one page = one task model'
    K = len(R['qf']); TL, s_ax = C.ref_timeline(G, R, GAP); mf = int(R['motion_frames']); pre = int(round(meta['pre_s']/C.DT)); LR = R['LR']
    tw = np.degrees(np.unwrap([np.arctan2(*(LR[0].T@LR[k])[[1, 0], 0]) for k in range(K)]))   # pipette turn vs the hand about its own axis, + = ccw seen from the plunger end
    L = np.tile(np.eye(4), (K, 1, 1)); L[:, :3, :3] = LR; L[:, :3, 3] = R['Lp']; P = np.zeros((K, len(bodies), 7), np.float32); q0 = St['qpos'][0].astype(float); CP = np.full((K, len(LN), 3), np.nan, np.float32)
    for k in range(K):
        d.qpos[:] = q0; d.qpos[G.aq] = R['qarm'][k]; d.qpos[G.fq] = R['qf'][k]; mujoco.mj_kinematics(m, d); W = np.eye(4); W[:3, :3] = d.xmat[G.wb].reshape(3, 3); W[:3, 3] = d.xpos[G.wb]; G.put(W@L[k])
        P[k, :, :3] = d.xpos[bodies]; P[k, :, 3:] = d.xquat[bodies]
        if k == 0: palm = W[:3, :3]@np.array([0., -1., 0.])
        d2.qpos[:] = d.qpos; mujoco.mj_kinematics(m2, d2); mujoco.mj_collision(m2, d2); acc = np.zeros((len(LN), 3)); cnt = np.zeros(len(LN))
        for i in range(d2.ncon):
            x = d2.contact[i]; b1, b2 = int(m.geom_bodyid[x.geom1]), int(m.geom_bodyid[x.geom2]); j = li_.get(b1) if b2 in keep else li_.get(b2) if b1 in keep else None
            if j is not None and x.dist <= GAP*1e-3: acc[j] += x.pos; cnt[j] += 1
        CP[k][cnt > 0] = acc[cnt > 0]/cnt[cnt > 0][:, None]
    st = {n: np.array([0 if x is None else 1 if x < V_STICK else 2 if x < V_SLIDE else 3 for x in TL[n]['slip']]) for n in TL}
    CP[np.stack([st[n] == 0 for n in LN], 1)] = np.nan; has = np.isfinite(CP[:, :, 0]); miss = int(sum((st[n] > 0).sum() for n in LN)-has.sum()); tri, nt, vol = [], [], []   # vertices = exactly the links coloured as touching
    for k in range(K):
        j = np.flatnonzero(has[k]); f, v = np.zeros((0, 3), int), 0.
        if len(j) == 3: f = np.array([[0, 1, 2]])
        elif len(j) > 3:
            try: h = ConvexHull(CP[k, j].astype(float)); f, v = h.simplices, h.volume*1e6
            except QhullError: pass   # all points in one plane
        tri.append(j[f].astype(np.uint8)); nt.append(len(f)); vol.append(round(float(v), 2))
    (OUT/f"poly_{c['clip']}.json").write_text(json.dumps(dict(links=LN, nt=nt, data=base64.b64encode(CP.tobytes()+np.concatenate(tri).tobytes()).decode()), separators=(',', ':')))
    fing = {}
    for f in FI+['palm']:   # finger = its most-moving touching link; shares over the motion window
        s = np.max([st[n] for n in TL if n.split(' ')[0] == f], 0)[pre:mf]; fing[f] = [round(float((s == i).mean()), 4) for i in range(4)]
    s = np.max([st[n] for n in TL if n == 'palm' or (n.split(' ')[0] != 'thumb' and n.split(' ')[-1] in ('proximal', 'proximal_abd'))], 0)[pre:mf]; fing['palmside'] = [round(float((s == i).mean()), 4) for i in range(4)]   # palm side = palm plate + the four fingers' base links (12-15)
    for n in TL: TL[n]['gap'] = [round(x, 1) for x in TL[n]['gap']]
    (OUT/f"tl_{c['clip']}.json").write_text(json.dumps(dict(links=TL), separators=(',', ':'))); (OUT/f"pose_{c['clip']}.json").write_text(json.dumps(dict(data=b64(P))))
    ctr = P[:, [bodies.index(G.wb), bodies.index(G.ob)], :3].reshape(-1, 3)   # (the plunger body's origin is far from its mesh)
    bad = [[int(np.clip(round(pre+(x-c['frame_start'])/30./C.DT), 0, K)), int(np.clip(round(pre+(y-c['frame_start'])/30./C.DT), 0, K))] for x, y in c.get('bad', [])]   # video frame ranges the solver failed on -> reference steps
    eps.append(dict(bad=bad, tag=c.get('tag', ''), **({'video': c['video']} if c.get('video') else {}), id=c['clip'], category=c['category'], take=c['take'], shows=c['recorded_right_hand_video_shows'], frames=[c['frame_start'], c['frame_end']], K=K, pre=pre, mot=mf, slide_mm=round(s_ax[mf-1]-s_ax[pre], 1), twist_deg=round(float(tw[mf-1]-tw[pre]), 1),
                    s_ax=[round(x-s_ax[0], 1) for x in s_ax], tw=[round(float(x), 1) for x in tw], fing=fing, vol=vol, poly=f"poly_{c['clip']}.json", tl=f"tl_{c['clip']}.json", pose=f"pose_{c['clip']}.json",
                    centre=np.round(.5*(ctr.min(0)+ctr.max(0)), 4).tolist(), palm=np.round(palm, 3).tolist()))
    print('%-32s K %4d slide %+6.1f mm twist %+7.1f deg | ' % (c['clip'], K, eps[-1]['slide_mm'], eps[-1]['twist_deg'])+' '.join('%s %d/%d/%d/%d' % (f[:2], *[round(100*x) for x in fing[f]]) for f in fing)+' | polyhedron cm3 p5/50/95 %s, points p50 %d, touching links without a point %d' % ('/'.join('%.1f' % x for x in np.percentile(vol[pre:mf], [5, 50, 95])), np.median(has[pre:mf].sum(1)), miss), flush=True)
(OUT/'episodes.json').write_text(json.dumps(dict(dt=C.DT, v_stick=V_STICK, v_slide=V_SLIDE, gap=GAP, near=NEAR, w_rot=W_ROT, task=task, scene=scene, episodes=eps, **(dict(page=PAGE) if PAGE else {})), separators=(',', ':')))
print('scene3d: %d parts %d vertices %d triangles; %d episodes -> %s' % (len(parts), nv, nf, len(eps), OUT))
