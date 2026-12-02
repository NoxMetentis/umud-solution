"""Minimal copy of code/measure/dir_baseline.py: only what measure40.py tilt members (T1 geom, T2 stream, T3 stream_chord) call
(tensor_field, TensorField, streamline, orient_of, circ_median_orient and their constants). Code copied verbatim; the evaluation / label parts are left out."""
import math
import numpy as np
from scipy import ndimage as ndi

SUPPORT_MIN = 0.05
GRAD_SIGMA = {"E1": 1.5, "E2": 2.0, "E2n": 4.0}
MASK_MARGIN = {"E1": 2.0, "E2": 8.0, "E2n": 12.0}
PAINT_THR = 128
STREAM_STEP = 2.0


def orient_of(vx, vy):
    return math.degrees(math.atan2(vy, vx)) % 180.0



class TensorField:
    """Structure tensor field J (H, W, 5) = (Jxx, Jyy, Jxy, paint support, valid share); orientation of the fibre = dominant gradient direction + 90 deg."""

    def __init__(self, J, fb_theta, name=""):
        self.J = J
        self.H, self.W = J.shape[:2]
        self.fb_theta = float(fb_theta)
        self.name = name
        tr = J[..., 0] + J[..., 1]
        self.tr_max = float(tr.max())
        self.support_min = SUPPORT_MIN
        self.fb_used = 0
        self.n_eval = 0

    def _bil(self, x, y):
        x = np.clip(x, 0.0, self.W - 1.0)
        y = np.clip(y, 0.0, self.H - 1.0)
        x0 = np.minimum(np.floor(x).astype(int), self.W - 2)
        y0 = np.minimum(np.floor(y).astype(int), self.H - 2)
        fx, fy = (x - x0)[..., None], (y - y0)[..., None]
        J = self.J
        return ((1 - fy) * ((1 - fx) * J[y0, x0] + fx * J[y0, x0 + 1]) + fy * ((1 - fx) * J[y0 + 1, x0] + fx * J[y0 + 1, x0 + 1]))

    def orient_many(self, P):
        P = np.asarray(P, float).reshape(-1, 2)
        j = self._bil(P[:, 0], P[:, 1])
        tr = j[:, 0] + j[:, 1]
        ok = (tr > 1e-10 * max(self.tr_max, 1e-300)) & (j[:, 3] >= self.support_min) & (j[:, 4] >= self.support_min)
        phi = 0.5 * np.arctan2(2.0 * j[:, 2], j[:, 0] - j[:, 1])
        th = (np.degrees(phi) + 90.0) % 180.0
        th = np.where(ok, th, self.fb_theta)
        return th, (~ok).astype(int)

    def vec(self, x, y):
        th, fb = self.orient_many(np.array([[x, y]]))
        self.fb_used += int(fb[0])
        self.n_eval += 1
        t = math.radians(float(th[0]))
        return math.cos(t), math.sin(t)



def tensor_field(src, sup, deep, sigma_g, rho, margin, name, paint=None, normalize=False, roi=None):
    """Structure tensor of `src` (float H x W) with normalised convolution inside the muscle (between the true borders, `margin` px inside).
    Channel 3 = support: share of the Gaussian window (sigma rho) that is painted (`paint` indicator; all-ones for a raw picture). The field is only
    "defined" where support >= SUPPORT_MIN (X9 amendment: far Gaussian tails of a paint fragment point at its end cap, perpendicular to the fibre).
    Channel 4 = valid share of the window (muscle AND inside `roi` = the ruler's ultrasound field l, t, r, b; X24 amendment: NeuAge pictures have a black
    screen area whose vertical field edge dominated the raw tensor); a point is only defined where that share is also >= SUPPORT_MIN."""
    H, W = src.shape
    g = src.astype(np.float64)
    gx = ndi.gaussian_filter(g, sigma_g, order=(0, 1))
    gy = ndi.gaussian_filter(g, sigma_g, order=(1, 0))
    xs = np.arange(W, dtype=float)
    ys, yd = sup(xs), deep(xs)
    R = np.arange(H, dtype=float)[:, None]
    m = ((R >= ys[None, :] + margin) & (R <= yd[None, :] - margin)).astype(np.float64)
    if roi is not None:
        ins = int(math.ceil(3 * sigma_g))               # the Gaussian derivative leaks the field edge ~3 sigma into the field
        l, t, r, b = roi[0] + ins, roi[1] + ins, roi[2] - ins, roi[3] - ins
        C = np.arange(W)[None, :]
        m = m * ((C >= l) & (C <= r - 1) & (R >= t) & (R <= b - 1))
    den_raw = ndi.gaussian_filter(m, rho, mode="constant")
    den = np.maximum(den_raw, 1e-12)
    if normalize:                                   # orientation-only weights: strong bright structures do not dominate (E2n)
        mag = np.hypot(gx, gy)
        mean_mag = float((m * mag).sum() / max(m.sum(), 1.0))
        gx, gy = gx / (mag + 0.1 * mean_mag + 1e-12), gy / (mag + 0.1 * mean_mag + 1e-12)
    J = np.empty((H, W, 5), np.float64)
    for k, a in enumerate((gx * gx, gy * gy, gx * gy)):
        J[..., k] = ndi.gaussian_filter(m * a, rho, mode="constant") / den
    J[..., 3] = 1.0 if paint is None else ndi.gaussian_filter(m * paint.astype(np.float64), rho, mode="constant") / den
    J[..., 4] = den_raw
    # muscle-global orientation (fallback where the local tensor is numerically zero)
    s = [float((m * a).sum()) for a in (gx * gx, gy * gy, gx * gy)]
    phi = 0.5 * math.atan2(2.0 * s[2], s[0] - s[1])
    fb = (math.degrees(phi) + 90.0) % 180.0 if (s[0] + s[1]) > 0 else 0.0
    return TensorField(J, fb, name)


# ------------------------------------------------------------------------------------------------------------------------ streamlines
def _align(v, ref):
    return v if (v[0] * ref[0] + v[1] * ref[1]) >= 0 else (-v[0], -v[1])


def streamline(field, start, sup, deep, shape, step=STREAM_STEP, reach_tol=0.0):
    """RK2 (midpoint) streamline from `start` heading towards the deep border until it crosses the TRUE deep border curve.
    Returns dict(pts, reached, reason, hit, length). Failure reasons: wrong_way (far above the superficial border), margin (left the tool margin), maxlen."""
    H, W = shape
    x, y = float(start[0]), float(start[1])
    sl = float(deep.slope(x))
    n = np.array([-sl, 1.0]) / math.hypot(1.0, sl)
    d = _align(field.vec(x, y), (n[0], n[1]))
    pts = [(x, y)]
    diag = math.hypot(W, H)
    max_steps = int(3 * diag / step)
    length = 0.0
    for _ in range(max_steps):
        k1 = _align(field.vec(x, y), d)
        k2 = _align(field.vec(x + 0.5 * step * k1[0], y + 0.5 * step * k1[1]), k1)
        nx, ny = x + step * k2[0], y + step * k2[1]
        g0, g1 = y - float(deep(x)), ny - float(deep(nx))
        if g0 < 0 <= g1:
            t = -g0 / (g1 - g0) if g1 != g0 else 1.0
            hx, hy = x + t * (nx - x), y + t * (ny - y)
            length += t * step
            pts.append((hx, hy))
            return dict(pts=np.array(pts), reached=True, reason="", hit=(hx, hy), length=length)
        length += step
        x, y, d = nx, ny, k2
        pts.append((x, y))
        if y - float(sup(x)) < -40.0:
            return dict(pts=np.array(pts), reached=False, reason="wrong_way", hit=None, length=length)
        if x < -0.6 * W - 2 or x > 1.6 * W + 2 or y < -0.4 * H - 2 or y > 1.4 * H + 2:
            return dict(pts=np.array(pts), reached=False, reason="margin", hit=None, length=length)
    return dict(pts=np.array(pts), reached=False, reason="maxlen", hit=None, length=length)


# ------------------------------------------------------------------------------------------------------------------------ ruler / flow (E3, E4)
def circ_median_orient(thetas):
    """Median of orientations (deg mod 180) around their circular (doubled-angle) mean."""
    th = np.asarray(thetas, float)
    c = 0.5 * math.degrees(math.atan2(np.sin(np.deg2rad(2 * th)).sum(), np.cos(np.deg2rad(2 * th)).sum()))
    dev = (th - c + 90.0) % 180.0 - 90.0
    return (c + float(np.median(dev))) % 180.0
