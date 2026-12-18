"""unwrapped view of a learned pipette texture (roll_colour.py --save-tex): angle about the pipette axis (x, 0..360 deg, counter-clockwise
seen from the plunger end, 0 = the hook side +x... as the model defines it) against height along the axis (y, plunger end up), one panel
per camera. Sharp stripes in the designed order = the poses the texture was learned from have the right roll.   tex_unwrap.py TEX.npz OUT.jpg"""
import sys, numpy as np, cv2
z = np.load(sys.argv[1]); P = z['pts']; wl = float(z['wl']) if 'wl' in z.files else 1.; S = 4; W, H = 360, int(np.ceil((P[:, 2].max()-P[:, 2].min())*1e3))+1; panels = []
th = (np.degrees(np.arctan2(P[:, 1], P[:, 0])) % 360).astype(int); y = ((P[:, 2].max()-P[:, 2])*1e3).astype(int)
for c in ('rs', 'zed'):
    T = z[c].astype(np.float32).copy(); ok = np.isfinite(T).all(1); T[:, 0] /= wl; lab = np.zeros((H, W, 3), np.float32); cnt = np.zeros((H, W), np.float32)
    np.add.at(lab, (y[ok], th[ok]), T[ok]); np.add.at(cnt, (y[ok], th[ok]), 1); m = cnt > 0; lab[m] /= cnt[m][:, None]
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 5)); num = cv2.blur(lab*m[..., None], (9, 5)); den = cv2.blur(m.astype(np.float32), (9, 5)); f = den > .02; lab[f] = num[f]/den[f][:, None]
    img = (np.clip(cv2.cvtColor(lab.astype(np.float32), cv2.COLOR_LAB2BGR), 0, 1)*255).astype(np.uint8); img[~f] = 255; img = cv2.resize(img, (W*S, H*S), interpolation=cv2.INTER_NEAREST)
    for a in range(0, 361, 45): cv2.line(img, (min(a*S, W*S-1), 0), (min(a*S, W*S-1), 10), (0, 0, 0), 1); cv2.putText(img, str(a), (min(a*S, W*S-40)+3, 22), 0, .45, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(img, f'{c}: angle about the axis (deg) ->   |   plunger end at the top, {H} mm', (8, H*S-10), 0, .5, (0, 0, 0), 1, cv2.LINE_AA); panels.append(img)
cv2.imwrite(sys.argv[2], np.vstack(panels), [cv2.IMWRITE_JPEG_QUALITY, 88]); print('wrote', sys.argv[2])
