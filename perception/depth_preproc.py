"""(12-02) Real wrist-depth preprocessing for the deployed student (the robot side of the sim / real depth recipe).

User (12-02): "for depth image randomization, apply depth clipping, pixel-level Gaussian noise, and random artifacts to the raw rendered depth
image, and apply depth clipping, hole filling, spatial smoothing and temporal smoothing to the raw real-world depth image".
  sim  : rl/vega_extras.py depth_simple (extras.student.depth.model = 'simple')
  real : this file -- DepthPreproc, one instance per camera stream, reset() at the start of every episode

Pipeline on the raw D405 depth (metres, 0 = no depth), at the stream resolution:
  1. clip      valid pixels saturated to [zmin, zmax] (the sim's clip_m; 0 stays 0 = a hole)
  2. fill      holes filled: 'farthest' = iteratively with the farthest valid 3x3 neighbour (librealsense hole filling mode 1, keeps
               foreground edges from growing into the background) or 'nearest' = the nearest valid pixel (Euclidean distance transform)
  3. spatial   edge-preserving recursive smoothing (the librealsense spatial filter's domain-transform idea): left->right, right->left,
               top->bottom, bottom->top passes, z = alpha z + (1 - alpha) z_prev where |z - z_prev| < delta, `iters` times
  4. temporal  per-pixel exponential smoothing with the previous output, z = alpha z + (1 - alpha) z_prev where |z - z_prev| < delta
               (a bigger change = motion or an edge: the new value is kept)
  5. to_student (optional) resample to the student's pinhole grid: default 112 x 63, f 57.06 px = 88.9 x 57.8 deg = the D405 stream (extras.student.depth res, f256 130.4)
               with the real intrinsics; nearest sample; output int16 mm like the sim's ring buffer.
The camera's orientation relative to the sim camera (the sim image has the table at the TOP) and the intrinsics crop must come from the
wrist-camera calibration (pending real snapshots, 12-02).

  python perception/depth_preproc.py --selftest
"""
import argparse
import numpy as np


class DepthPreproc:
    def __init__(self, zmin=.07, zmax=.40, fill='farthest', fill_iters=64, spatial_alpha=.5, spatial_delta=.02, spatial_iters=2,
                 temporal_alpha=.4, temporal_delta=.02):
        self.zmin, self.zmax, self.fill, self.fill_iters = float(zmin), float(zmax), fill, int(fill_iters)
        self.sa, self.sd, self.si = float(spatial_alpha), float(spatial_delta), int(spatial_iters)
        self.ta, self.td = float(temporal_alpha), float(temporal_delta); self.prev = None

    def reset(self):
        self.prev = None

    def clip(self, z):
        z = np.asarray(z, np.float32); v = z > 0
        return np.where(v, np.clip(z, self.zmin, self.zmax), 0.).astype(np.float32)

    def fill_holes(self, z):
        hole = z <= 0
        if not hole.any(): return z
        if not (~hole).any(): return np.full_like(z, self.zmax)
        if self.fill == 'nearest':
            from scipy.ndimage import distance_transform_edt
            _, (iy, ix) = distance_transform_edt(hole, return_indices=True); return z[iy, ix]
        z = z.copy()
        for _ in range(self.fill_iters):   # farthest valid 3x3 neighbour, grown inwards one ring per pass
            p = np.pad(z, 1, constant_values=0.)
            nb = np.stack([p[1+dy:1+dy+z.shape[0], 1+dx:1+dx+z.shape[1]] for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx]).max(0)
            h = (z <= 0) & (nb > 0); z[h] = nb[h]
            if not (z <= 0).any(): break
        z[z <= 0] = self.zmax
        return z

    def _pass(self, z, axis, rev):
        z = np.moveaxis(z, axis, 0); idx = range(z.shape[0]-1, -1, -1) if rev else range(z.shape[0])
        out = z.copy(); prev = None
        for i in idx:
            cur = out[i]
            if prev is not None:
                m = np.abs(cur-prev) < self.sd; cur = np.where(m, self.sa*cur+(1-self.sa)*prev, cur); out[i] = cur
            prev = cur
        return np.moveaxis(out, 0, axis)

    def spatial(self, z):
        for _ in range(self.si):
            for axis in (1, 0):
                z = self._pass(z, axis, False); z = self._pass(z, axis, True)
        return z

    def temporal(self, z):
        if self.prev is None or self.prev.shape != z.shape: self.prev = z.copy(); return z
        m = np.abs(z-self.prev) < self.td; out = np.where(m, self.ta*z+(1-self.ta)*self.prev, z).astype(np.float32); self.prev = out
        return out

    def __call__(self, z_raw):
        """raw depth (H, W) metres, 0 = no depth -> processed depth (H, W) metres, all valid in [zmin, zmax]"""
        return self.temporal(self.spatial(self.fill_holes(self.clip(z_raw))))


def to_student(z, K_real, out_hw=(63, 112), f_out=57.06, R_sim_from_real=None):
    """Resample a processed real depth image (metres, real camera intrinsics K_real = [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]) to the student's
    pinhole grid (out_hw, focal f_out px, principal point at the centre, the sim's row 0 = top convention), nearest sample of the ray.
    R_sim_from_real (3x3): rotation from the real optical frame to the sim camera's optical frame (x right, y down, z forward) -- from the
    calibration (e.g. a 90 / 180 deg roll). Depth stays planar along the sim axis (approximately: small rotations only). Returns int16 mm."""
    H, W = out_hw; v, u = np.mgrid[0:H, 0:W].astype(np.float32)
    ray = np.stack([(u+.5-W/2)/f_out, (v+.5-H/2)/f_out, np.ones_like(u)], -1)               # sim optical frame
    if R_sim_from_real is not None: ray = ray@np.asarray(R_sim_from_real, np.float32)          # -> real optical frame (R^T x as row vectors)
    fx, fy, cx, cy = K_real[0][0], K_real[1][1], K_real[0][2], K_real[1][2]
    ur = np.round(ray[..., 0]/ray[..., 2]*fx+cx-.5).astype(int); vr = np.round(ray[..., 1]/ray[..., 2]*fy+cy-.5).astype(int)
    ok = (ur >= 0) & (ur < z.shape[1]) & (vr >= 0) & (vr < z.shape[0]) & (ray[..., 2] > 0)
    out = np.zeros((H, W), np.float32); out[ok] = z[vr[ok], ur[ok]]
    return np.clip(np.round(out*1000.), 0, 32767).astype(np.int16)


def _selftest():
    rng = np.random.default_rng(0); H, W = 270, 480
    yy, xx = np.mgrid[0:H, 0:W]; z = .30-.0004*yy                                    # a tilted table
    z[100:160, 200:320] = .18                                                        # an object, 12 cm nearer
    raw = z+rng.normal(0, .003, z.shape); raw[rng.random(z.shape) < .1] = 0.          # noise + 10 % holes
    raw[120:130, 230:260] = 0.; raw[:5] = .9                                         # a hole block, a far (beyond zmax) strip
    P = DepthPreproc(); outs = [P(raw+rng.normal(0, .002, z.shape)*(raw > 0)) for _ in range(5)]
    o = outs[-1]; err = np.abs(o-np.clip(z, .07, .40))
    print('selftest: valid %.3f | median |err| %.2f mm, p99 %.1f mm | object edge kept: inside %.3f m, table next to it %.3f m | range [%.3f, %.3f]' % (
        (o > 0).mean(), 1e3*np.median(err), 1e3*np.percentile(err, 99), o[130, 260], o[130, 340], o.min(), o.max()))
    K = [[253., 0, 240.], [0, 253., 135.], [0, 0, 1]]; s = to_student(o, K); print('to_student:', s.shape, s.dtype, 'mm range', int(s[s > 0].min()), int(s.max()), 'valid %.2f' % (s > 0).mean())


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--selftest', action='store_true'); a = ap.parse_args()
    if a.selftest: _selftest()
