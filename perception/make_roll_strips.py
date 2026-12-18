#!/usr/bin/env python
"""Printable A4 sheet of colour-stripe bands for the pipette body. Roll about the pipette axis is the weakest part of the dual
RGB-D pipette tracking (the bare body looks almost the same from every side). Each band wraps once around the body; its 8
stripes run along the pipette, so their edges move sideways in the image when the pipette rolls. The cyclic colour order
G M Y G K Y M K holds every ordered neighbour pair only once, so two neighbouring stripes seen by one camera fix the roll without
a 180 deg ambiguity. Colours: pure green / magenta / yellow / black inks, chosen against the scene (grey body, blue hook and
nozzle, skin, tan desk). Vector PDF at exact physical size with a 100 mm bar to check that the printer did not rescale.
    python perception/make_roll_strips.py [--stripe 12.5] [--height 20] [--tab 12] [--bands 5] [--out DIR]
Stripes 1..8 (left to right on the sheet, arrow up) go counter-clockwise around the body seen from the plunger end, starting
next to the white tab, which is centred on the narrow face under the finger hook.
"""
import argparse, math, zlib
from pathlib import Path

MM = 72/25.4; PW, PH = 210., 297.
INK = {'G': (1, 0, 1, 0), 'M': (0, 1, 0, 0), 'Y': (0, 0, 1, 0), 'K': (0, 0, 0, 1)}; SEQ = 'GMYGKYMK'
BODY = (16.35, 12.3, 6.76)   # half width (hook direction), half thickness, corner radius of the model cross-section, mm

p = argparse.ArgumentParser(); p.add_argument('--stripe', type=float, default=12.5); p.add_argument('--height', type=float, default=20.)
p.add_argument('--tab', type=float, default=12.); p.add_argument('--bands', type=int, default=5)
p.add_argument('--out', default=str(Path(__file__).resolve().parent/'calib_boards')); a = p.parse_args()
assert len({SEQ[i]+SEQ[(i+1) % 8] for i in range(8)}) == 8, 'neighbour pairs must be unique'
ops = []
X = lambda x: x*MM
Y = lambda y: (PH-y)*MM                      # page mm from the top-left corner -> PDF points


def col(c, stroke=False):
    if isinstance(c, (int, float)): return f'{c:.3f} {"G" if stroke else "g"}'
    return ' '.join(f'{v:.3f}' for v in c)+(' K' if stroke else ' k')


def rect(x, y, w, h, fill=None, stroke=None, lw=.15):
    o = 'q '+(col(fill)+' ' if fill is not None else '')+(f'{col(stroke, True)} {lw*MM:.3f} w ' if stroke is not None else '')
    ops.append(o+f'{X(x):.3f} {Y(y+h):.3f} {w*MM:.3f} {h*MM:.3f} re '+('B' if fill is not None and stroke is not None else 'f' if fill is not None else 'S')+' Q')


def poly(pts, stroke=None, lw=.2, fill=None, close=False, cap=0):
    o = f'q {cap} J 2 j '+(col(fill)+' ' if fill is not None else '')+(f'{col(stroke, True)} {lw*MM:.3f} w ' if stroke is not None else '')
    o += ' '.join(f'{X(x):.3f} {Y(y):.3f} {"m" if i == 0 else "l"}' for i, (x, y) in enumerate(pts))+(' h' if close else '')
    ops.append(o+(' B' if fill is not None and stroke is not None else ' f' if fill is not None else ' S')+' Q')


def text(x, y, s, size=9, bold=False, gray=0., center=False):
    if center: x -= .5*len(s)*size*.5/MM          # rough Helvetica width, good enough for short labels
    s = s.replace('\\', '\\\\').replace('(', '\\(').replace(')', '\\)')
    ops.append(f'BT {gray:.2f} g /F{2 if bold else 1} {size} Tf {X(x):.3f} {Y(y):.3f} Td ({s}) Tj ET')


def outline(ha, hb, r, ds=.2):
    """Rounded rectangle, counter-clockwise (y up) from the middle of the -x (hook) face: points with outward normals, perimeter."""
    P = []
    def line(x0, y0, x1, y1, nx, ny):
        n = max(1, int(math.hypot(x1-x0, y1-y0)/ds)); P.extend((x0+(x1-x0)*i/n, y0+(y1-y0)*i/n, nx, ny) for i in range(n))
    def arc(cx, cy, t0):
        n = max(1, int(r*math.pi/2/ds)); P.extend((cx+r*math.cos(t0+math.pi/2*i/n), cy+r*math.sin(t0+math.pi/2*i/n),
                                                   math.cos(t0+math.pi/2*i/n), math.sin(t0+math.pi/2*i/n)) for i in range(n))
    line(-ha, 0, -ha, -(hb-r), -1, 0); arc(-(ha-r), -(hb-r), math.pi); line(-(ha-r), -hb, ha-r, -hb, 0, -1); arc(ha-r, -(hb-r), 1.5*math.pi)
    line(ha, -(hb-r), ha, hb-r, 1, 0); arc(ha-r, hb-r, 0.); line(ha-r, hb, -(ha-r), hb, 0, 1); arc(-(ha-r), hb-r, .5*math.pi); line(-ha, hb-r, -ha, 0, -1, 0)
    S = [0.]
    for i in range(1, len(P)+1): S.append(S[-1]+math.hypot(P[i % len(P)][0]-P[i-1][0], P[i % len(P)][1]-P[i-1][1]))
    return P, S, S[-1]


W = a.tab+8*a.stripe; x0 = 15.
# ---- header and scale bar
text(15, 17, 'Pipette roll bands  (colour stripes for tracking the roll about the pipette axis)', 13, True)
text(15, 23.5, "Print at 100 % ('actual size', no fit-to-page) on plain matte paper or a matte label sheet. Check: the bar below is 100 mm long.", 8.5)
rect(15, 30.8, 100, .4, fill=0.)
for i in range(11): rect(15+i*10-.15, 30.8-(3.5 if i % 5 == 0 else 2.), .3, 3.5 if i % 5 == 0 else 2., fill=0.)
text(118, 31.6, '100 mm', 8.5)
# ---- the bands
yb = 44.
text(x0+a.tab/2, yb-1.5, 'tab', 7, gray=.35, center=True)
for k in range(8): text(x0+a.tab+(k+.5)*a.stripe, yb-1.5, str(k+1), 7, gray=.35, center=True)
text(x0+W+3, yb+3.5, 'top edge =', 7, gray=.35); text(x0+W+3, yb+6.7, 'plunger side', 7, gray=.35)
for b in range(a.bands):
    y = yb+b*(a.height+7)
    for k, c in enumerate(SEQ): rect(x0+a.tab+k*a.stripe, y, a.stripe+(.05 if k < 7 else 0), a.height, fill=INK[c])
    rect(x0, y, W, a.height, stroke=.45, lw=.15)                                                  # cut line
    xc = x0+a.tab/2; poly([(xc, y+a.height-7.5), (xc, y+6)], stroke=.45, lw=.5)                   # arrow: this way up
    poly([(xc-2.2, y+7), (xc, y+3), (xc+2.2, y+7)], fill=.45, close=True); text(xc, y+a.height-3, 'UP', 6.5, gray=.35, center=True)
ye = yb+a.bands*(a.height+7)-7
# ---- how it sits: cross-section seen from the plunger end
ha, hb, r = BODY; P, S, per = outline(ha, hb, r); sc = 1.2; cx, cy = 166., yb+a.height+7+32.; yd = yb+a.height+7+3.
lap = per-a.tab/2                                     # arc length where the band meets its own tab again: it lifts over the tab there
off = lambda s: 1.5+2.5*min(1., max(0., (s-(lap-4))/4))
def at(s, off):
    s %= per; i = min(range(len(P)), key=lambda j: abs(S[j]-s)); return cx+sc*(P[i][0]+P[i][2]*off), cy-sc*(P[i][1]+P[i][3]*off)
def band(s0, s1, **kw):
    n = max(2, int((s1-s0)/.25)); poly([at(s0+(s1-s0)*i/n, off(s0+(s1-s0)*i/n)) for i in range(n+1)], **kw)
text(cx-33, yd, 'How it sits (seen from the plunger end)', 8.5, True)
rect(cx-sc*(ha+11), cy-sc*4.5, sc*13, sc*9, fill=(.30, .12, 0, 0), stroke=.45, lw=.2); text(cx-sc*(ha+10), cy+1, 'hook', 6.5, gray=.2)
poly([(cx+sc*q[0], cy-sc*q[1]) for q in P], fill=.90, stroke=.45, lw=.2, close=True)
ops.append(f'q 0.45 G {0.2*MM:.3f} w '+' '.join(f'{X(cx+sc*4*math.cos(t/16*math.pi)):.3f} {Y(cy+sc*4*math.sin(t/16*math.pi)):.3f} {"m" if t == 0 else "l"}' for t in range(33))+' S Q')
band(-a.tab/2, a.tab/2, stroke=.45, lw=sc*2.2); band(-a.tab/2+.25, a.tab/2-.25, stroke=1., lw=sc*2.2-.45)
for k, c in enumerate(SEQ):
    s0 = a.tab/2+k*a.stripe; band(s0, s0+a.stripe, stroke=INK[c], lw=sc*2.2)
    sl = s0+(a.stripe/2 if k < 7 else 2.5); tx, ty = at(sl, off(sl)+4.6); text(tx, ty+.9, str(k+1), 6.5, gray=.35, center=True)
text(cx-33, cy+sc*hb+15, 'White tab centred under the hook. Stripes 1-8 go', 7.5, gray=.2); text(cx-33, cy+sc*hb+18.5, 'counter-clockwise; the black end closes on the tab.', 7.5, gray=.2)
text(cx-33, cy+sc*hb+23.5, f'Drawn for the model perimeter of {per:.0f} mm; a real one of', 7.5, gray=.2)
text(cx-33, cy+sc*hb+27, f'{8*a.stripe-4:.0f}-{8*a.stripe+a.tab-2:.0f} mm works (overlap or a white gap at the seam).', 7.5, gray=.2)
# ---- perimeter ruler
yr = ye+9.; L = 130
rect(x0, yr, L, 8, stroke=.45, lw=.15)
for i in range(L+1):
    h = 4.2 if i % 10 == 0 else 3. if i % 5 == 0 else 1.8
    if 0 < i < L: rect(x0+i-.06, yr, .12, h, fill=0.)
    if i % 10 == 0 and 0 < i < L: text(x0+i, yr+7.2, str(i), 6, center=True)
text(x0+L+3, yr+5.2, 'perimeter ruler, mm from the left edge (optional)', 7, gray=.35)
# ---- instructions
t = ['1.  Cut out two bands along the grey outline. The others are spares, or put a third one on the middle of the body.',
     '2.  Keep every band the same way up: the arrow on the white tab points to the plunger (the top of the pipette).',
     '3.  Stick the white tab first, centred on the narrow face that carries the finger hook. Wrap the band around the body,',
     '     printed side out; the black end closes on top of the tab. An overlap or a small white gap at the seam is fine.',
     '4.  One band at the lower end of the grey body (just above the nozzle), one just below the hook. The stripes must run',
     '     along the pipette, the band edges square to it, and the seams of all bands on the same line.',
     '5.  Cover each band with matte tape (for example Scotch Magic) so that sweat cannot smear it. No glossy tape, no laminate.',
     '6.  Optional: wrap the ruler around the bare body, read the perimeter where it meets its own left edge, and note the value.']
yt = yr+19.; text(15, yt, 'How to use', 10, True)
for i, s in enumerate(t): text(15, yt+6.5+i*4.9, s, 8.5)
text(15, 287, f'perception/make_roll_strips.py: {a.bands} bands {W:.1f} x {a.height:.0f} mm = tab {a.tab:.0f} mm + 8 stripes of {a.stripe:g} mm, order {" ".join(SEQ)} '
              f'(G green, M magenta, Y yellow, K black), pure CMYK inks.', 6.5, gray=.4)

cs = zlib.compress('\n'.join(ops).encode('latin-1'), 9)
objs = [b'<< /Type /Catalog /Pages 2 0 R >>', b'<< /Type /Pages /Kids [3 0 R] /Count 1 >>',
        f'<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {PW*MM:.4f} {PH*MM:.4f}] /Resources << /Font << /F1 4 0 R /F2 5 0 R >> >> /Contents 6 0 R >>'.encode(),
        b'<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>',
        b'<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>',
        f'<< /Length {len(cs)} /Filter /FlateDecode >>\nstream\n'.encode()+cs+b'\nendstream']
out = bytearray(b'%PDF-1.4\n'); offs = []
for i, o in enumerate(objs, 1): offs.append(len(out)); out += f'{i} 0 obj\n'.encode()+o+b'\nendobj\n'
xr = len(out); out += f'xref\n0 {len(objs)+1}\n0000000000 65535 f \n'.encode()+b''.join(f'{o:010d} 00000 n \n'.encode() for o in offs)
out += f'trailer\n<< /Size {len(objs)+1} /Root 1 0 R >>\nstartxref\n{xr}\n%%EOF\n'.encode()
dst = Path(a.out); dst.mkdir(parents=True, exist_ok=True); f = dst/f'pipette_roll_bands_A4_{a.stripe:g}mm.pdf'; f.write_bytes(out)
print(f'wrote {f} ({len(out)} bytes): band {W:.1f} x {a.height:.0f} mm, model perimeter {per:.1f} mm, bottom of the text at {yt+6.5+7*4.9:.0f} mm')
