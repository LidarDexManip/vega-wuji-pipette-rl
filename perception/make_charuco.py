"""Printable A4 ChArUco calibration board (PDF + PNG at exact physical scale) for perception/dual_cam_view.py's Calibrate mode.
Default: 7 x 9 squares of 25.4 mm (600 px at 600 dpi, so the print scale is exact), markers 19.05 mm, DICT_5X5_100 (OpenCV's
current, non-legacy ChArUco layout), on a portrait A4 page with a 100 mm scale bar to check the printer did not rescale.
Print at 100 % / "actual size" (no fit-to-page), glue it flat on a rigid board, measure a square with the caliper and pass that value
to the viewer (--charuco-square) if it is not 25.4 mm.
   .venv-rl-head/bin/python perception/make_charuco.py [--cols 7 --rows 9 --square-px 600 --marker-frac 0.75 --dict DICT_5X5_100] [--out DIR]"""
import argparse
from pathlib import Path
import zlib
import numpy as np, cv2

def write_pdf(path, gray, dpi):
    """One-page PDF, the 8-bit grey image losslessly (Flate) filling a page of exactly its physical size (no JPEG)."""
    h, w = gray.shape; pw, ph = w*72/dpi, h*72/dpi; img = zlib.compress(gray.tobytes(), 9); cs = f'q {pw:.4f} 0 0 {ph:.4f} 0 0 cm /Im0 Do Q'.encode()
    objs = [b'<< /Type /Catalog /Pages 2 0 R >>', b'<< /Type /Pages /Kids [3 0 R] /Count 1 >>',
            f'<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {pw:.4f} {ph:.4f}] /Resources << /XObject << /Im0 4 0 R >> >> /Contents 5 0 R >>'.encode(),
            f'<< /Type /XObject /Subtype /Image /Width {w} /Height {h} /ColorSpace /DeviceGray /BitsPerComponent 8 /Interpolate false '
            f'/Filter /FlateDecode /Length {len(img)} >>\nstream\n'.encode()+img+b'\nendstream',
            f'<< /Length {len(cs)} >>\nstream\n'.encode()+cs+b'\nendstream']
    out = bytearray(b'%PDF-1.4\n'); offs = []
    for i, o in enumerate(objs, 1): offs.append(len(out)); out += f'{i} 0 obj\n'.encode()+o+b'\nendobj\n'
    x = len(out); out += f'xref\n0 {len(objs)+1}\n0000000000 65535 f \n'.encode()+b''.join(f'{o:010d} 00000 n \n'.encode() for o in offs)
    out += f'trailer\n<< /Size {len(objs)+1} /Root 1 0 R >>\nstartxref\n{x}\n%%EOF\n'.encode(); Path(path).write_bytes(out)


p = argparse.ArgumentParser(); p.add_argument('--cols', type=int, default=7); p.add_argument('--rows', type=int, default=9)
p.add_argument('--square-px', type=int, default=600); p.add_argument('--marker-frac', type=float, default=.75); p.add_argument('--dict', default='DICT_5X5_100')
p.add_argument('--dpi', type=int, default=600); p.add_argument('--out', default=str(Path(__file__).resolve().parent/'calib_boards')); a = p.parse_args()
mm = 25.4/a.dpi; sq_mm = a.square_px*mm; mk_px = int(round(a.square_px*a.marker_frac)); mk_mm = mk_px*mm
W, H = int(round(210/mm)), int(round(297/mm))
bw, bh = a.cols*a.square_px, a.rows*a.square_px
assert bw < W-2*10/mm and bh < H-(18+35)/mm, 'board does not fit on A4 with the scale bar and text'
board = cv2.aruco.CharucoBoard((a.cols, a.rows), sq_mm/1000, mk_mm/1000, cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, a.dict)))
img = board.generateImage((bw, bh), marginSize=0, borderBits=1)
page = np.full((H, W), 255, np.uint8); x0, y0 = (W-bw)//2, int(round(18/mm)); page[y0:y0+bh, x0:x0+bw] = img
# scale bar 100 mm with 10 mm ticks, and the description, under the board
yb = y0+bh+int(round(9/mm)); xb = x0; L = int(round(100/mm)); t = max(2, int(round(.3/mm)))
cv2.rectangle(page, (xb, yb), (xb+L, yb+t), 0, -1)
for i in range(11):
    x = xb+int(round(i*10/mm)); h = int(round((4 if i % 5 == 0 else 2.5)/mm)); cv2.rectangle(page, (x, yb-h), (x+t, yb+t), 0, -1)
F = cv2.FONT_HERSHEY_SIMPLEX; fs = 1.6*a.dpi/600; th = max(2, int(round(3*a.dpi/600)))
cv2.putText(page, '100 mm', (xb+L+int(round(3/mm)), yb+t), F, fs, 0, th, cv2.LINE_AA)
lines = [f'ChArUco {a.cols} x {a.rows} squares, {a.dict}, square {sq_mm:.2f} mm, marker {mk_mm:.2f} mm (OpenCV {cv2.__version__}, non-legacy layout)',
         f'Print at 100 % / actual size (NO fit-to-page). Check: scale bar = 100 mm, square = {sq_mm:.2f} mm. Mount flat on a rigid board.']
for i, s in enumerate(lines): cv2.putText(page, s, (xb, yb+int(round((9+6*i)/mm))), F, fs*.9, 0, th, cv2.LINE_AA)
out = Path(a.out); out.mkdir(parents=True, exist_ok=True); stem = out/f'charuco_A4_{a.cols}x{a.rows}_{sq_mm:.1f}mm_{a.dict.replace("DICT_", "").lower()}'
cv2.imwrite(str(stem)+'.png', page); write_pdf(str(stem)+'.pdf', page, a.dpi)
# self-check: the generated board must be detected with the same settings the viewer uses
det = cv2.aruco.CharucoDetector(board); cc, ci, _, _ = det.detectBoard(cv2.resize(img, None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA))
print(f'wrote {stem}.pdf / .png | page {W}x{H} px at {a.dpi} dpi = {W*mm:.1f} x {H*mm:.1f} mm | board {bw*mm:.1f} x {bh*mm:.1f} mm | '
      f'self-check: {0 if ci is None else len(ci)} / {(a.cols-1)*(a.rows-1)} ChArUco corners detected')
