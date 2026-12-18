"""raw frames, both views, downscaled.  rawstrip.py OUT.jpg frames..."""
import sys, numpy as np, cv2, dual as D
rows = []
for c in ('rs', 'zed'):
    t = []
    for i in [int(v) for v in sys.argv[2:]]:
        k = i if c == 'rs' else D.zed_for_rs(i)[0]; im = D.frame(c, k); H, W = im.shape[:2]
        if c == 'zed': im = im[:, W//4:]   # the pipette is in the right part
        im = cv2.resize(im, (300, int(300*im.shape[0]/im.shape[1]))); cv2.putText(im, f'{c} {i}', (4, 16), 0, .5, (255, 255, 255), 1); t.append(im)
    rows.append(np.concatenate(t, 1))
w = min(r.shape[1] for r in rows); cv2.imwrite(sys.argv[1], np.concatenate([r[:, :w] for r in rows], 0), [cv2.IMWRITE_JPEG_QUALITY, 85])
