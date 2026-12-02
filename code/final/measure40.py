#!/usr/bin/env python3
"""measure.py - painted probability maps -> PA / FL / MT the way the two UMUD raters measured them (brief 05b).

Input  : <maps_dir>/<image_id>_apo.png and <image_id>_fasc.png, uint8 = probability * 255, original image size.
Scale  : ruler csv (px_per_mm, roi_l/t/r/b, layout).
Output : <out>/pred.csv (image_id,pa_deg,fl_mm,mt_mm - Kaggle format), debug.csv (one row per image: flags, counts, MT per x,
         fallbacks), fascicles.csv (one row per candidate fascicle), overlays/*.png (optional).

Method (all coordinates are ROI-crop pixels, x right, y down, pixel centre = integer index, square pixels):
 1. Aponeuroses: threshold the apo map at --thr, label 8-connected components, per column take the band run (top and bottom
    edge by LINEAR interpolation of the threshold crossing -> sub-pixel), chain x-disjoint fragments that line up, keep the long
    ones (>= --min-band-frac of the ROI width), sort by height, take the TOP TWO. Superficial border = lower edge of the upper
    band, deep border = upper edge of the lower band (--mt-edge inner, default) or both band centres (center). Edge profiles are
    median(9) + moving average(21) filtered (odd-reflected ends, so a slope is not flattened) and sampled every 32 px into a
    polyline in exactly the dict format of code/labeltool/geometry.py (pts, slope_l, slope_r): beyond the detected span a border
    continues straight along the slope fitted on the last 15 % of the band (flag apo_extrap_l/r).
 2. MT = mean over the x positions --mt-xs (default 25/50/75 % of the overlap of the two detected x-extents) of the VERTICAL
    distance between the borders, / px_per_mm.
 3. Fascicles: fascicle map thresholded at --fthr, restricted to the muscle interior (between the borders, 2 px margin),
    8-connected components; each elongated component -> one straight line (PCA/TLS over its pixels, endpoints = extreme
    projections); non-line components (X / branches) are split by a Hough line search. Each straight line goes through
    geometry.eval_fl_border (two end points = straight extension to BOTH borders, exactly the geometry of the labelling tool):
    FL = length between the borders; PA = acute angle to the deep border tangent at the insertion (--pa-tangent local:
    regression over +-40 px of the deep edge profile; segment: geometry.pa_from_fl_deg on the 32 px polyline).
 4. Selection --fl-select central (rank by |x_mid - x_centre|/half span + extrapolation fraction) | all | longest-visible,
    --n-fasc, aggregation --agg median | trimmed.
 5. Fallbacks (never NaN, each flagged): MT -> layout median; PA -> layout median; FL -> 1.0696*MT/sin(max(PA,5 deg)).
"""
import argparse
import copy
import csv
import datetime
import glob
import json
import math
import os
import sys
import time

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
import geometry as G  # noqa: E402  (code/final/geometry.py = copy of code/labeltool/geometry.py)

DEFAULT_RULER = None          # code/final: the ruler csv is always passed in (fresh content-mode run of the input folder)
PHYS_FL_RATIO = 1.0696          # FL = ratio * MT / sin(PA)  (median 7-expert FL*sinPA/MT, notes/competition-facts.md)
FL_RANGE_MM = (15.0, 250.0)     # same range as geometry.FL_WARN_MM
PA_RANGE_DEG = (1.0, 70.0)
MT_RANGE_MM = (1.0, 80.0)
# brief 06c (all options default OFF): physiology window used by --relax, relaxation steps (fthr, min_vis_mm), texture limits
PHYS_PA_DEG = (3.0, 45.0)
PHYS_FL_MM = (20.0, 250.0)
RELAX_STEPS = ((0.35, 3.0), (0.35, 2.0), (0.2, 2.0), (0.2, 1.0))
TEX_MIN_COH = 0.30
TEX_MIN_PIX = 150
TEX_SIGMA = 1.5

# Fallback constants, used ONLY when a measurement is impossible (flagged fb_*). Medians per layout of the 80 hand labels
# (user hand labels of 80 test images, declared in code/final/params/PARAMS.md; pa_deg, fl_mm, mt_mm) and of the ruler csv (px_per_mm).
LAYOUT_FALLBACK = {
    "siemens_1200x800_tif_rticks": {"pa": 17.09, "fl": 80.22, "mt": 21.60, "ppm": 15.232},
    "bottomticks_L853_tif": {"pa": 18.07, "fl": 55.83, "mt": 14.41, "ppm": 16.674},
    "bottomticks_small_tif": {"pa": 17.73, "fl": 58.81, "mt": 18.45, "ppm": 7.754},
    "telemed_1088x644_tif_lticks": {"pa": 15.36, "fl": 103.03, "mt": 27.40, "ppm": 12.63},
    "telemed_1200x800_tif_lticks": {"pa": 14.26, "fl": 78.55, "mt": 21.16, "ppm": 14.817},
    "lumify_1200x800_png_lticks": {"pa": 23.47, "fl": 48.41, "mt": 19.09, "ppm": 15.09},
}
GLOBAL_FALLBACK = {"pa": 18.42, "fl": 73.72, "mt": 20.32, "ppm": 14.817}

CSV_PRED = ["image_id", "pa_deg", "fl_mm", "mt_mm"]
CSV_DEBUG = ["image_id", "layout", "ppm", "roi", "flags", "n_bands", "n_long", "sup_thick_mm", "deep_thick_mm",
             "mt_mm", "mt_1", "mt_2", "mt_3", "mt_x_span", "n_cand", "n_drop_geom", "n_drop_range", "n_used",
             "pa_deg", "fl_mm", "fl_alt_mm", "fl_sd_mm", "pa_sd_deg", "fb_mt", "fb_pa", "fb_fl", "ms"]
CSV_DEBUG_EXT = CSV_DEBUG + ["pair", "pair_mass", "relax_step", "tex_coh"]   # only written when a 06c option is on
CSV_FASC = ["image_id", "idx", "used", "x_mid", "vis_px", "fl_mm", "pa_deg", "ext_frac", "rank_key"]


class Opts:
    """Tunable knobs (CLI flags use the same names with '-' for '_')."""
    thr = 0.5               # apo threshold (probability)
    fthr = 0.5              # fascicle threshold
    mt_edge = "inner"       # inner | center
    mt_xs = (0.25, 0.5, 0.75)
    fl_select = "central"   # central | all | longest-visible
    n_fasc = 10
    min_depth = 0.0         # prefer fascicle pieces whose middle lies below this depth (0 = top border, 1 = deep border)
    agg = "median"          # median | trimmed
    pa_tangent = "local"    # local | segment
    pa_frac = 0.5           # fibre direction for PA from the deep-end fraction of the visible fascicle (1 = whole line)
    min_band_frac = 0.30
    gap_frac = 0.20
    min_vis_mm = 3.0
    vertex_px = 32
    tan_win = 40
    tan_out = "geom"        # border slope at a point outside the band extent: geom (extrapolation) | line (whole band) | end (nearest 3*tan_win px)
    extrap_frac = 0.15
    edge_margin_px = 2.0
    thick_warn_mm = 6.0
    edge_method = "mass"   # mass | cross (linear interpolation of the --thr crossing)
    band_pick = "first"     # first (top two long bands) | fascicles (adjacent pair of >= 3 bands with most fascicle mass)
    relax = False           # retry with relaxed fascicle filters (physiology window PA 3-45, FL 20-250) when < 3 candidates
    pa_texture = False      # last resort before the layout fallback: fibre angle from the fascicle-map structure tensor
    roi_clamp = False       # clip the ROI to the image instead of slicing with negative/overlong indices
    # brief 06d (all default = old behaviour)
    pa_mode = "fl_lines"    # fl_lines (PA of the same fascicle lines as FL) | insertion (host style: pieces ending at the deep border)
    ins_frac = 0.25         # insertion: deep end of the visible piece within this fraction of the muscle thickness above the deep border
    n_pa = 3                # insertion: median of the best N pieces (nearest the ROI centre)
    fl_rank = "centre_ext"  # centre_ext (distance from centre + extrapolated fraction) | centre (distance from centre only)
    mt_ref = "overlap"      # overlap (--mt-xs fractions of the x-overlap of the two bands) | image (fractions of the ROI width)
    hampel = False          # DL_Track-style Hampel filter (window 4, 1 MAD) on per-fascicle PA and FL before the median
    # brief 06f (default OFF = old behaviour)
    bridge = False          # longer fascicles: hysteresis (bridge_lo .. fthr) + join collinear pieces (gap bridge_gap_mm, angle bridge_ang)
    bridge_lo = 0.30        # hysteresis low threshold (components of F >= lo that contain F >= fthr); >= fthr = no hysteresis
    bridge_gap_mm = 8.0     # max gap between facing ends of two pieces to be joined (0 = no joining)
    bridge_ang = 5.0        # max direction difference (deg, mod 180) of two pieces to be joined
    # brief 06j (default OFF = old behaviour)
    fibre_trace = False     # trace whole (curved) fibres through the muscle (curve.py); needed for pa_at != lines / fl_mode != lines
    pa_at = "lines"         # lines | insertion_tangent (tangent of the traced fibre over its last tan_len_mm vs the LOCAL deep tangent) | chord
    tan_len_mm = 5.0        # insertion_tangent: path length before the deep border over which the tangent is fitted
    fl_mode = "lines"       # lines (old straight pieces) | chord (traced fibre, straight chord between the borders) | arc (length along the trace)
    curve_img_w = 0.0       # weight of the raw-image structure tensor in the orientation field (needs --images-dir; 0 = fascicle map only)
    curve_tan_ext_max = 1.0 # PA traces: only fibres whose tangent window is at most this share extrapolated (1 = all)
                            # PA traces are also limited to fibres painted down to within ins_frac of the thickness above the deep border
                            # (as pa_mode insertion); none left -> all valid traces, flag curve_ins_fb
    curve_gap_mm = 15.0     # unsupported path after which the curvature continuation decays to a straight line
    deep_edge = "as_is"     # as_is | inner_strict (06j: move the deep border up to the raw-image upper edge of the bright band where it lies below)
    # aponeurosis extension outside the picture (FL-tail fix, default off = old behaviour)
    chain = False           # v3: chain painted pieces across gaps (DL_Track curved style); FL = arc of the chained curve + straight end-tangent extensions
    pick = "old"            # chain only: old (rank by distance of the visible centre to the band centre) | consensus (central 60 %, pick_n angles closest to the median)
                            # | middepth (v4, no chaining: straight pieces whose visible centre is in the middle third of the depth and the central 60 %)
    pick_n = 4
    fl_central = 0          # 0 = off; N > 0: FL (and line-PA) from the N pieces whose VISIBLE-piece centre is nearest the horizontal centre of the muscle band (ties: longer piece first)
    ext_mode = "off"        # off | top (old top border, deep border parallel to it with a 40 px direction blend) | edge (start at the own old edge value, common slope) | par (common slope of the two whole-picture fitted lines, anchored on each own fitted line) |
                            # par_mt (same slope, outside thickness = centre thickness MT around the midline) | local (control: old edge slopes, anchored on the border)
    mimic = "off"           # mimic NeuAge (runs/neuage_style): off | full2 | full3 (v2 / v3, see FAILURE_MODES U, W) | borders (straight whole-line borders + learned offsets, old fibre selection) | full (borders + exactly 3 curved lines, FL/PA read like extract.py)
    tilt = "off"            # brief 07d: off | geom (common whole-line direction of the ruler's own lines for FL and PA) | stream (E1 structure-tensor streamlines from the ruler's own start points to its own deep border) | stream_chord (stream, FL = chord)
    fl_consist = "off"      # brief 07h: off | piece (drop FL-selection candidates whose own FL*sin(PA)/thickness-at-their-visible-centre exceeds fl_consist_tau; needs >= 3 survivors)
    fl_consist_tau = 1.37   # q90 of the piece ratio over the used pieces of expert35 + NeuAge half A (brief 07h section 4)
    local_out = False       # brief 07h: write local.csv (MT_local at the visible / middle position of the used pieces); only adds a file
    apo_rescue = False      # brief 07i: when the normal search finds < 2 long bands (apo_lt2 -> layout-median fallback), retry once with a wider fragment merge before falling back
    apo_rescue_gap = 0.40   # brief 07i: max gap (fraction of the ROI width) between two x-disjoint fragments that are chained in the retry (normal: gap_frac = 0.20)
    # audit40 / brief 07bj (default OFF = bit-identical to code/measure/measure.py)
    apo_thr_retry = ()      # rule F: when < 2 long bands (normal + relaxed), retry find_bands at these lower apo thresholds, first with >= 2 long bands wins (flag apo_thr=<t>)
    wmed_pow = None         # rule W: None = off; else the median over pieces is a weighted median with weights vis_px ** wmed_pow (0.0 = all weights 1 = plain median)
    border_hook = None      # brief 07e (error-source swaps only): callable(image_id, (l, t, r, b)) -> (sup, deep) border dicts in ROI-crop pixels (geometry.py format + xs/ys/x0/x1) or None; replaces the ruler's own borders. None = old behaviour

    def __init__(self, **kw):
        for k, v in kw.items():
            if not hasattr(Opts, k):
                raise TypeError("unknown option %r" % k)
            setattr(self, k, v)


# ---------------------------------------------------------------------------------------------------------------------
# 1. aponeuroses
# ---------------------------------------------------------------------------------------------------------------------
def _pad_odd(y, k):
    k = max(1, min(k, len(y) - 1))
    return np.pad(y, k, mode="reflect", reflect_type="odd"), k


def smooth_profile(y, med=9, avg=21):
    """median then moving average; ends padded by ODD reflection so a linear trend survives (no flattened slope)."""
    n = len(y)
    if n < 12:
        return np.asarray(y, float).copy()
    med = min(med, n | 1)
    avg = min(avg, n | 1)
    yp, k = _pad_odd(np.asarray(y, float), max(med, avg) // 2 + 1)
    yp = ndi.median_filter(yp, size=med, mode="nearest")
    yp = ndi.uniform_filter1d(yp, size=avg, mode="nearest")
    return yp[k:k + n]


def _fill(xs, arr, valid):
    if valid.all():
        return arr
    if not valid.any():
        return arr
    return np.interp(xs, xs[valid], arr[valid])


def _mass_edges(P, xs, top_r, bot_r, ytop, ybot, k=2, min_contrast=0.3):
    """Sub-pixel edges from the normalised ramp mass: with c = (P - P_out)/(P_in - P_out) over rows -k..+k around the first
    (last) band row, edge = (last window row + 0.5) - sum(c)  [top]  /  (first window row - 0.5) + sum(c)  [bottom].
    Exact for an anti-aliased edge (linear interpolation of the threshold crossing is biased by up to ~0.1 px when one of
    the two rows is clipped); equals the 50 % point of any symmetric ramp; independent of the plateau level. Columns
    where the window does not fit (band thinner than 2k+1 rows, image border, low contrast) keep the interpolated edge."""
    H = P.shape[0]
    off = np.arange(-k, k + 1)
    ok_t = (top_r - k >= 0) & (top_r + k <= H - 1) & ((bot_r - top_r) >= 2 * k + 1)
    ok_b = (bot_r + k <= H - 1) & (bot_r - k >= 0) & ((bot_r - top_r) >= 2 * k + 1)
    ytop, ybot = ytop.copy(), ybot.copy()
    for ok, r0, sgn, out in ((ok_t, top_r, +1, ytop), (ok_b, bot_r, -1, ybot)):
        idx = np.flatnonzero(ok)
        if not len(idx):
            continue
        rows = r0[idx][:, None] + off[None, :]
        W_ = P[rows, xs[idx][:, None]]
        if sgn > 0:
            p_out, p_in = W_[:, 0], W_[:, -1]
        else:
            p_out, p_in = W_[:, -1], W_[:, 0]
        con = p_in - p_out
        good = con >= min_contrast
        c = (W_ - p_out[:, None]) / np.where(good, con, 1.0)[:, None]
        if sgn > 0:
            e = (r0[idx] + k + 0.5) - c.sum(1)
        else:
            e = (r0[idx] - k - 0.5) + c.sum(1)
        out[idx[good]] = e[good]
    return ytop, ybot


def _component_band(P, lab, i, sl, thr, runsep=4, edge_method="mass"):
    """Column profile of component i: sub-pixel top/bottom edge per column, valid mask."""
    y0s, x0s = sl[0].start, sl[1].start
    C = (lab[sl] == i)
    h, w = C.shape
    any_ = C.any(0)
    first = C.argmax(0)
    last = h - 1 - C[::-1].argmax(0)
    cnt = C.sum(0)
    multi = any_ & (cnt != (last - first + 1))
    top_r = first + y0s
    bot_r = last + y0s
    for j in np.flatnonzero(multi):
        rows = np.flatnonzero(C[:, j])
        brk = np.flatnonzero(np.diff(rows) > runsep)
        starts = np.r_[0, brk + 1]
        ends = np.r_[brk, len(rows) - 1]
        best, bm = None, -1.0
        for s, e in zip(starts, ends):
            m = float(P[rows[s] + y0s:rows[e] + y0s + 1, x0s + j].sum())
            if m > bm:
                best, bm = (s, e), m
        top_r[j] = rows[best[0]] + y0s
        bot_r[j] = rows[best[1]] + y0s
    xs = np.arange(x0s, x0s + w)
    Hh = P.shape[0]
    pt = P[top_r, xs]
    pv = P[np.maximum(top_r - 1, 0), xs]
    ok = (top_r > 0) & (pt > pv)
    ytop = np.where(ok, top_r - 1 + np.clip((thr - pv) / np.maximum(pt - pv, 1e-9), 0.0, 1.0), top_r.astype(float))
    pb = P[bot_r, xs]
    pn = P[np.minimum(bot_r + 1, Hh - 1), xs]
    ok = (bot_r < Hh - 1) & (pb > pn)
    ybot = np.where(ok, bot_r + np.clip((pb - thr) / np.maximum(pb - pn, 1e-9), 0.0, 1.0), bot_r.astype(float))
    if edge_method == "mass":
        ytop, ybot = _mass_edges(P, xs, top_r, bot_r, ytop, ybot)
    missing = float((~any_).mean())
    return {"x": xs, "top": _fill(xs, ytop, any_), "bot": _fill(xs, ybot, any_), "missing": missing}


def _finish_band(b):
    b["x0"], b["x1"] = int(b["x"][0]), int(b["x"][-1])
    b["cen"] = 0.5 * (b["top"] + b["bot"])
    b["thick"] = b["bot"] - b["top"]
    return b


def _merge_fragments(bands, W, opts):
    """Chain x-disjoint fragments whose gap is small and whose heights agree with a linear continuation."""
    merged = False
    changed = True
    while changed:
        changed = False
        for i in range(len(bands)):
            for j in range(len(bands)):
                if i == j:
                    continue
                A, B = bands[i], bands[j]
                gap = B["x0"] - A["x1"] - 1
                if gap < 0 or gap > opts.gap_frac * W:
                    continue
                n = len(A["x"])
                m = min(n, max(30, int(0.15 * n)))
                sl = float(np.polyfit(A["x"][-m:], A["cen"][-m:], 1)[0]) if m >= 3 else 0.0
                pred = A["cen"][-1] + sl * (B["x0"] - A["x1"])
                bc = float(np.median(B["cen"][:5]))
                tol = max(6.0, 1.5 * max(float(np.median(A["thick"])), float(np.median(B["thick"])))) + 0.15 * gap
                if abs(pred - bc) > tol:
                    continue
                xg = np.arange(A["x1"] + 1, B["x0"])
                top = np.r_[A["top"], np.interp(xg, [A["x1"], B["x0"]], [A["top"][-1], B["top"][0]]), B["top"]]
                bot = np.r_[A["bot"], np.interp(xg, [A["x1"], B["x0"]], [A["bot"][-1], B["bot"][0]]), B["bot"]]
                nb = _finish_band({"x": np.arange(A["x0"], B["x1"] + 1), "top": top, "bot": bot,
                                   "missing": (A["missing"] * len(A["x"]) + B["missing"] * len(B["x"]) + len(xg)) /
                                              (B["x1"] - A["x0"] + 1)})
                bands = [b for k, b in enumerate(bands) if k not in (i, j)] + [nb]
                merged = True
                changed = True
                break
            if changed:
                break
    return bands, merged


def find_bands(P, opts):
    """All band candidates (>= 5 % of the width) of the apo crop P (float 0..1). Returns (bands, merged_flag)."""
    H, W = P.shape
    M = P >= opts.thr
    if not M.any():
        return [], False
    lab, n = ndi.label(M, structure=np.ones((3, 3), bool))
    objs = ndi.find_objects(lab)
    out = []
    for i, sl in enumerate(objs, 1):
        if sl is None or (sl[1].stop - sl[1].start) < max(8, 0.05 * W):
            continue
        out.append(_finish_band(_component_band(P, lab, i, sl, opts.thr, edge_method=opts.edge_method)))
    return _merge_fragments(out, W, opts)


def build_border(x, y, opts):
    """Border dict (geometry.py format) from a per-column edge profile y(x) (consecutive integer x)."""
    ys = smooth_profile(y)
    x0, x1 = int(x[0]), int(x[-1])
    xv = np.unique(np.r_[np.arange(x0, x1, opts.vertex_px), x1])
    if len(xv) > 2 and xv[-1] - xv[-2] < opts.vertex_px / 2:
        xv = np.delete(xv, -2)
    pts = [[float(v), float(ys[v - x0])] for v in xv]
    n = len(x)
    m = min(n, max(int(opts.extrap_frac * n), 40))
    sl = float(np.polyfit(x[:m], y[:m], 1)[0]) if m >= 3 else 0.0
    sr = float(np.polyfit(x[-m:], y[-m:], 1)[0]) if m >= 3 else 0.0
    return {"pts": pts, "slope_l": sl, "slope_r": sr, "x0": x0, "x1": x1, "xs": np.asarray(x, float), "ys": ys}


def border_ys(b, xs):
    """Vectorised geometry.border_y."""
    P = b["pts"]
    px = np.array([p[0] for p in P])
    py = np.array([p[1] for p in P])
    y = np.interp(xs, px, py)
    y = np.where(xs < px[0], py[0] + b["slope_l"] * (xs - px[0]), y)
    y = np.where(xs > px[-1], py[-1] + b["slope_r"] * (xs - px[-1]), y)
    return y


def local_tangent(b, x, win, out="geom"):
    """Slope dy/dx of the border at x: regression of the smoothed edge profile over +-win px (inside the band extent).
    Outside the extent: out=geom -> geometry extrapolation, line -> straight fit of the whole band,
    end -> straight fit of the 3*win px at the nearest band end."""
    if b["x0"] <= x <= b["x1"]:
        sel = (b["xs"] >= x - win) & (b["xs"] <= x + win)
        if sel.sum() >= 10:
            return float(np.polyfit(b["xs"][sel], b["ys"][sel], 1)[0])
    elif out == "line" and len(b["xs"]) >= 10:
        return float(np.polyfit(b["xs"], b["ys"], 1)[0])
    elif out == "end":
        sel = (b["xs"] <= b["x0"] + 3 * win) if x < b["x0"] else (b["xs"] >= b["x1"] - 3 * win)
        if sel.sum() >= 10:
            return float(np.polyfit(b["xs"][sel], b["ys"][sel], 1)[0])
    return G.border_slope(b, x)


# ---------------------------------------------------------------------------------------------------------------------
# 3. fascicles
# ---------------------------------------------------------------------------------------------------------------------
TOP_BLEND_PX = 40          # v3 ext_mode top: direction blend length of the deep border (pre-registered)
CHAIN_COEFF_LIMIT = 0.0004  # DL_Track_US hard-coded quadratic limit |a| (px^-1); above it the chain falls back to a straight line
CHAIN_PERP_PX = 10.0        # a piece joins if its start lies within +-10 px (perpendicular) of the extended chain curve
CHAIN_MAX_OVERLAP_PX = 5.0  # candidate pieces must continue the chain, not run beside it (x overlap allowed)
CHAIN_END_FRAC = 0.15       # end tangent = last 15 % of the chained curve
CHAIN_CENTRAL_FRAC = 0.60   # consensus pick: candidates whose visible-part centre lies in the central 60 % of the band width
CHAIN_EXT_MAX_PX = 20000.0
MID_WIN = (1.0 / 3.0, 2.0 / 3.0)    # v4 pick middepth: depth window (fraction of the local superficial-to-deep distance at the visible-piece centre)
MID_WIN_WIDE = (0.25, 0.75)         # widened window when < 2 candidates


def _with_edge_vertex(b, x, side):
    """Copy of border b with a vertex at picture column x carrying the OLD (extrapolated) value there; nothing changes inside the picture."""
    c = dict(b)
    P = [list(p) for p in b["pts"]]
    y = float(border_ys(b, np.array([float(x)]))[0])
    if side == "l" and P[0][0] > x:
        P.insert(0, [float(x), y])
    if side == "r" and P[-1][0] < x:
        P.append([float(x), y])
    c["pts"] = P
    return c


def extend_borders(sup, deep, W, mt_px, mode):
    """Replace the straight continuation of both aponeurosis lines OUTSIDE the picture (columns < 0 and > W-1 of the ROI crop).
    Inside the picture every border value is unchanged (vertices at x = 0 and x = W-1 carry the old values).
    par    : slope s = mean of the slopes of the least-squares lines fitted to ALL in-picture points (b['xs'], b['ys']) of each border; outside the
             picture each border is  y = fit_i(x_edge) + s (x - x_edge)  (continuous with its own fitted line at the edge, parallel borders).
    par_mt : same s; outside, the borders are the centre thickness mt_px around the midline of the two fitted lines, continued with slope s.
    local  : control; outside slope = the old slope_l / slope_r anchored on the actual border value at the edge (reproduces the old geometry).
    A one-pixel step (x_edge -> x_edge -/+ 1) joins the old value at the edge to the new outside line.
    Returns (sup2, deep2, info); info = dict(ok, skipped, slope, jump_{l,r}_{sup,deep} (px))."""
    info = {"ok": False, "skipped": ""}
    if mode == "off":
        return sup, deep, info
    xl, xr = 0.0, float(W - 1)
    if mode in ("top", "blend"):
        # v3: superficial border outside = exactly the old extension; deep border starts at its own edge value and turns, linearly in ANGLE over TOP_BLEND_PX px,
        # from its local edge direction (last polyline segment, or the old extension slope if the band ends before the edge) to the direction of the top border's outside line.
        out = [_with_edge_vertex(_with_edge_vertex(b, xl, "l"), xr, "r") for b in (sup, deep)]
        c = out[1]
        P = c["pts"]
        for side in ("l", "r"):
            xe = xl if side == "l" else xr
            sg = -1.0 if side == "l" else 1.0
            th0 = math.atan(G.border_slope(deep, xe - 0.5 * sg))
            th1 = math.atan(sup["slope_" + side])
            if mode == "blend":
                # v4: 50/50 mean of the deep border's OWN whole-picture least-squares direction and the superficial border's outside direction
                if len(deep["xs"]) < 10:
                    info["skipped"] = "few_points"
                    return sup, deep, info
                th1 = 0.5 * (math.atan(float(np.polyfit(deep["xs"], deep["ys"], 1)[0])) + th1)
            y = float(border_ys(deep, np.array([xe]))[0])
            x = xe
            new = []
            for k in range(1, TOP_BLEND_PX + 1):
                th = th0 + (th1 - th0) * k / TOP_BLEND_PX
                x += sg
                y += sg * math.tan(th)
                new.append([x, y])
            if side == "l":
                P[:0] = new[::-1]
            else:
                P.extend(new)
            c["slope_" + side] = math.tan(th1)
            info["blend_dth_deg_" + side] = math.degrees(abs(th1 - th0)) / TOP_BLEND_PX
        for x_ in (xl - TOP_BLEND_PX, xr + TOP_BLEND_PX):
            if float(border_ys(out[1], np.array([x_]))[0]) - float(border_ys(out[0], np.array([x_]))[0]) <= 1.0:
                info["skipped"] = "thin_after_blend"
                return sup, deep, info
        info["ok"] = True
        return out[0], out[1], info
    if mode == "edge":
        # zero-jump variant: start exactly at the old value of each border at the picture edge, continue with the COMMON slope
        fits = []
        for b in (sup, deep):
            if len(b["xs"]) < 10 or b["xs"][-1] - b["xs"][0] < 10:
                info["skipped"] = "few_points"
                return sup, deep, info
            fits.append(np.polyfit(b["xs"], b["ys"], 1))
        out = [_with_edge_vertex(_with_edge_vertex(b, xl, "l"), xr, "r") for b in (sup, deep)]
        for side, x in (("l", xl), ("r", xr)):
            if float(border_ys(out[1], np.array([x]))[0]) - float(border_ys(out[0], np.array([x]))[0]) <= 1.0:
                info["skipped"] = "thin_edge"
                return sup, deep, info
        s = 0.5 * (float(fits[0][0]) + float(fits[1][0]))
        info["slope"] = s
        for c in out:
            c["slope_l"], c["slope_r"] = s, s
        info["ok"] = True
        return out[0], out[1], info
    if mode == "local":
        out = [_with_edge_vertex(_with_edge_vertex(b, xl, "l"), xr, "r") for b in (sup, deep)]
        info["ok"] = True
        return out[0], out[1], info
    fits = []
    for b in (sup, deep):
        if len(b["xs"]) < 10 or b["xs"][-1] - b["xs"][0] < 10:
            info["skipped"] = "few_points"
            return sup, deep, info
        fits.append(np.polyfit(b["xs"], b["ys"], 1))
    yl_f = [float(np.polyval(f, xl)) for f in fits]
    yr_f = [float(np.polyval(f, xr)) for f in fits]
    if mode == "par" and (yl_f[1] - yl_f[0] < 1.0 or yr_f[1] - yr_f[0] < 1.0):
        info["skipped"] = "fit_lines_cross_at_edge"          # no thickness at a picture edge: keep the old lines
        return sup, deep, info
    s = 0.5 * (float(fits[0][0]) + float(fits[1][0]))
    info["slope"] = s
    out = []
    for k, b in enumerate((sup, deep)):
        c = _with_edge_vertex(_with_edge_vertex(b, xl, "l"), xr, "r")
        if mode == "par_mt":
            off = (-0.5, 0.5)[k] * mt_px
            tl, tr = 0.5 * (yl_f[0] + yl_f[1]) + off, 0.5 * (yr_f[0] + yr_f[1]) + off
        else:
            tl, tr = yl_f[k], yr_f[k]
        nm = ("sup", "deep")[k]
        info["jump_l_" + nm] = tl - float(border_ys(c, np.array([xl]))[0])
        info["jump_r_" + nm] = tr - float(border_ys(c, np.array([xr]))[0])
        P = c["pts"]
        P.insert(0, [xl - 1.0, tl - s])
        P.append([xr + 1.0, tr + s])
        c["slope_l"], c["slope_r"] = s, s
        out.append(c)
    info["ok"] = True
    return out[0], out[1], info


def _pca_line(xs, ys, w=None):
    """(Weighted) total-least-squares line: centre, unit direction, projections t along and p across the line."""
    if w is None:
        w = np.ones_like(xs)
    sw = float(w.sum())
    cx, cy = float((w * xs).sum() / sw), float((w * ys).sum() / sw)
    dx, dy = xs - cx, ys - cy
    sxx, syy, sxy = float((w * dx * dx).sum() / sw), float((w * dy * dy).sum() / sw), float((w * dx * dy).sum() / sw)
    th = 0.5 * math.atan2(2 * sxy, sxx - syy)
    ux, uy = math.cos(th), math.sin(th)
    t = dx * ux + dy * uy
    p = -dx * uy + dy * ux
    return cx, cy, ux, uy, t, p


def _segment_from(xs, ys, w=None, core=None):
    """Segment of a pixel set. Direction/centre from the probability-weighted pixels (sub-pixel accurate), the visible
    extent (end points) from the thresholded core pixels (boolean mask over the same arrays, default all)."""
    cx, cy, ux, uy, t, p = _pca_line(xs, ys, w)
    tc = t if core is None else t[core]
    pc = p if core is None else p[core]
    t0, t1 = float(tc.min()), float(tc.max())
    return {"p0": (cx + t0 * ux, cy + t0 * uy), "p1": (cx + t1 * ux, cy + t1 * uy), "vis_px": t1 - t0,
            "n": int(len(tc)), "p95": float(np.percentile(np.abs(pc), 95)), "c": (cx, cy), "u": (ux, uy),
            "t0": t0, "t1": t1, "px": (xs, ys, (np.ones_like(xs) if w is None else w), t)}


def _local_dir(seg, deep_pt, frac):
    """Unit direction of the fibre near its DEEP end (what the raters' FIJI angle tool measures at the insertion):
    probability-weighted TLS over the pixels within the deep-end `frac` of the visible length (frac >= 1: whole line)."""
    if frac >= 1.0:
        return seg["u"]
    cx, cy = seg["c"]
    ux, uy = seg["u"]
    td = (deep_pt[0] - cx) * ux + (deep_pt[1] - cy) * uy
    xs, ys, w, t = seg["px"]
    L = frac * (seg["t1"] - seg["t0"])
    sel = (t >= seg["t1"] - L) if td > 0.5 * (seg["t0"] + seg["t1"]) else (t <= seg["t0"] + L)
    if sel.sum() < 8 or w[sel].sum() <= 0:
        return seg["u"]
    _, _, vx, vy, _, _ = _pca_line(xs[sel], ys[sel], w[sel])
    return (vx, vy)


def _hough_split(xs, ys, min_len, min_pix, wts=None, tol=2.5, max_lines=6):
    pts = np.column_stack([xs, ys]).astype(float)
    wts = np.ones(len(pts)) if wts is None else np.asarray(wts, float)
    th = np.deg2rad(np.arange(0, 180, 1.0))
    ns, nc = -np.sin(th), np.cos(th)
    segs = []
    for _ in range(max_lines):
        if len(pts) < min_pix:
            break
        rho = pts[:, 0:1] * ns[None, :] + pts[:, 1:2] * nc[None, :]
        rb = np.round(rho / 2.0).astype(np.int64)
        rb -= rb.min()
        nb = int(rb.max()) + 1
        votes = np.bincount((np.arange(180)[None, :] * nb + rb).ravel(), minlength=180 * nb)
        k = int(votes.argmax())
        if votes[k] < min_pix:
            break
        a, r0 = k // nb, (k % nb)
        near = np.abs(rb[:, a] - r0) <= 1
        if near.sum() < min_pix:
            break
        cx, cy, ux, uy, _, _ = _pca_line(pts[near, 0], pts[near, 1], wts[near])
        d = -(pts[:, 0] - cx) * uy + (pts[:, 1] - cy) * ux
        inl = np.abs(d) <= tol
        tt = (pts[:, 0] - cx) * ux + (pts[:, 1] - cy) * uy
        idx = np.flatnonzero(inl)
        order = idx[np.argsort(tt[idx])]
        brk = np.flatnonzero(np.diff(tt[order]) > 8.0)
        chains = np.split(order, brk + 1)
        ch = max(chains, key=lambda c: tt[c].max() - tt[c].min())
        if len(ch) >= min_pix and (tt[ch].max() - tt[ch].min()) >= min_len:
            segs.append(_segment_from(pts[ch, 0], pts[ch, 1], wts[ch]))
        keep = np.ones(len(pts), bool)
        keep[ch] = False
        if keep.all():
            break
        pts, wts = pts[keep], wts[keep]
    return segs


def _bridge_pieces(M, inside, ppm, opts):
    """Join collinear line pieces of the boolean mask M by drawing a 1 px line between their facing ends (06f, FAILURE_MODES H7).
    Pieces join only if gap <= bridge_gap_mm, direction difference < bridge_ang (mod 180), both facing ends within the lateral
    tolerance max(2 px, gap*tan(ang)) of the other piece's line, no overlap along the axis, every end used once, and the whole
    joining line inside the muscle interior. Greedy by increasing gap. Returns (new mask, number of joins)."""
    lab, n = ndi.label(M, structure=np.ones((3, 3), bool))
    if n < 2:
        return M, 0
    gap_px = opts.bridge_gap_mm * ppm
    tan_a = math.tan(math.radians(opts.bridge_ang))
    objs = ndi.find_objects(lab)
    pcs = []
    for i, sl in enumerate(objs, 1):
        if sl is None:
            continue
        yy, xx = np.nonzero(lab[sl] == i)
        if len(yy) < 6:
            continue
        xx = xx.astype(float) + sl[1].start
        yy = yy.astype(float) + sl[0].start
        cx, cy, ux, uy, t, p = _pca_line(xx, yy)
        if ux < 0 or (abs(ux) < 1e-9 and uy < 0):
            ux, uy, t = -ux, -uy, -t
        t0, t1 = float(t.min()), float(t.max())
        if t1 - t0 < 6.0 or (t1 - t0) / max(1.0, float(np.percentile(np.abs(p), 95))) < 4.0:
            continue
        pcs.append({"c": np.array([cx, cy]), "u": np.array([ux, uy]), "e": (np.array([cx + t0 * ux, cy + t0 * uy]),
                                                                          np.array([cx + t1 * ux, cy + t1 * uy]))})
    cands = []
    for i in range(len(pcs)):
        for j in range(i + 1, len(pcs)):
            A, B = pcs[i], pcs[j]
            da = math.degrees(math.acos(min(1.0, abs(float(A["u"] @ B["u"])))))
            if da >= opts.bridge_ang:
                continue
            best = None
            for ka in (0, 1):
                for kb in (0, 1):
                    d = B["e"][kb] - A["e"][ka]
                    g = float(np.hypot(d[0], d[1]))
                    if 1.0 <= g <= gap_px and (best is None or g < best[0]):
                        best = (g, ka, kb)
            if best is None:
                continue
            g, ka, kb = best
            ea, eb = A["e"][ka], B["e"][kb]
            if float((eb - ea) @ (ea - A["c"])) <= 0 or float((ea - eb) @ (eb - B["c"])) <= 0:
                continue                                  # pieces overlap along the axis (not end to end)
            lat = max(2.0, g * tan_a)
            la = abs(float((eb - A["c"])[0] * A["u"][1] - (eb - A["c"])[1] * A["u"][0]))
            lb = abs(float((ea - B["c"])[0] * B["u"][1] - (ea - B["c"])[1] * B["u"][0]))
            if la > lat or lb > lat:
                continue
            cands.append((g, i, ka, j, kb))
    cands.sort()
    used = set()
    out = M.copy()
    nj = 0
    H, W = M.shape
    for g, i, ka, j, kb in cands:
        if (i, ka) in used or (j, kb) in used:
            continue
        ea, eb = pcs[i]["e"][ka], pcs[j]["e"][kb]
        m = int(math.ceil(max(abs(eb[0] - ea[0]), abs(eb[1] - ea[1])))) + 1
        xs_ = np.rint(np.linspace(ea[0], eb[0], m)).astype(int)
        ys_ = np.rint(np.linspace(ea[1], eb[1], m)).astype(int)
        if xs_.min() < 0 or ys_.min() < 0 or xs_.max() >= W or ys_.max() >= H or not inside[ys_, xs_].all():
            continue
        out[ys_, xs_] = True
        used.add((i, ka))
        used.add((j, kb))
        nj += 1
    return out, nj


def _hysteresis_bridge(F, Mhi, inside, ppm, opts):
    """06f: hysteresis (components of F >= bridge_lo inside the interior that contain a pixel F >= fthr) then _bridge_pieces."""
    M = Mhi
    if opts.bridge_lo < opts.fthr:
        lab, n = ndi.label((F >= opts.bridge_lo) & inside, structure=np.ones((3, 3), bool))
        keep = np.unique(lab[Mhi])
        keep = keep[keep > 0]
        M = np.isin(lab, keep) | Mhi
    nj = 0
    if opts.bridge_gap_mm > 0:
        M, nj = _bridge_pieces(M, inside, ppm, opts)
    return M, nj


def extract_segments(F, sup, deep, ppm, opts):
    """Straight line segments (visible parts of fascicles) of the interior of the fascicle crop F (float 0..1)."""
    H, W = F.shape
    xs = np.arange(W, dtype=float)
    yt = border_ys(sup, xs) + opts.edge_margin_px
    yb = border_ys(deep, xs) - opts.edge_margin_px
    R = np.arange(H, dtype=float)[:, None]
    M = (F >= opts.fthr) & (R > yt[None, :]) & (R < yb[None, :])
    extract_segments.last_bridged = 0
    if opts.bridge and M.any():
        M, extract_segments.last_bridged = _hysteresis_bridge(F, M, (R > yt[None, :]) & (R < yb[None, :]), ppm, opts)
    if not M.any():
        return [], 0
    lab, n = ndi.label(M, structure=np.ones((3, 3), bool))
    sizes = np.bincount(lab.ravel(), minlength=n + 1)
    min_len = max(10.0, opts.min_vis_mm * ppm)
    min_pix = max(10, int(0.5 * min_len))
    objs = ndi.find_objects(lab)
    segs, dropped = [], 0
    for i, sl in enumerate(objs, 1):
        if sl is None or sizes[i] < min_pix:
            continue
        core = (lab[sl] == i)
        # probability-weighted pixels of the component and its 2 px neighbourhood: sub-pixel accurate direction
        y0, y1 = max(0, sl[0].start - 2), min(H, sl[0].stop + 2)
        x0, x1 = max(0, sl[1].start - 2), min(W, sl[1].stop + 2)
        comp = (lab[y0:y1, x0:x1] == i)
        near = ndi.binary_dilation(comp, iterations=2) & (F[y0:y1, x0:x1] > 0.02)
        yy, xx = np.nonzero(near)
        wts = F[y0:y1, x0:x1][yy, xx].astype(float)
        cmask = comp[yy, xx]
        yy = yy + y0
        xx = xx + x0
        s = _segment_from(xx.astype(float), yy.astype(float), wts, cmask)
        spread = max(1.0, s["p95"])
        if s["vis_px"] >= min_len and s["vis_px"] / spread >= 12.0 and s["p95"] <= max(2.5, 0.06 * s["vis_px"]):
            segs.append(s)
        else:
            sub = _hough_split(xx[cmask], yy[cmask], min_len, min_pix, wts[cmask])
            if sub:
                segs.extend(sub)
            else:
                dropped += 1
    return segs, dropped


def eval_segment(seg, sup, deep, ppm, opts):
    """One straight segment -> dict(fl_mm, pa_deg, x_mid, ext_frac, vis_px) via geometry.eval_fl_border, or None."""
    px, mm, _w, geom = G.eval_fl_border([list(seg["p0"]), list(seg["p1"])], sup, deep, ppm)
    sp, dp = geom["sup_pt"], geom["deep_pt"]
    if opts.pa_tangent == "segment":
        pa = G.pa_from_fl_deg(geom, deep["pts"])
    else:
        u = _local_dir(seg, dp, opts.pa_frac)
        v = (1.0, local_tangent(deep, dp[0], opts.tan_win, opts.tan_out))
        ang = math.degrees(math.atan2(abs(G.cross(u, v)), u[0] * v[0] + u[1] * v[1]))
        pa = min(ang, 180.0 - ang)
    if pa is None:
        return None
    xm, ym = 0.5 * (seg["p0"][0] + seg["p1"][0]), 0.5 * (seg["p0"][1] + seg["p1"][1])
    ys, yd = border_ys(sup, np.array([xm]))[0], border_ys(deep, np.array([xm]))[0]
    depth = float((ym - ys) / (yd - ys)) if yd != ys else 0.5
    # fraction of the muscle thickness between the DEEP end of the visible piece and the deep border (< 0: piece crosses it)
    ends = np.array([[seg["p0"][0], seg["p0"][1]], [seg["p1"][0], seg["p1"][1]]])
    ysE, ydE = border_ys(sup, ends[:, 0]), border_ys(deep, ends[:, 0])
    thk = np.where(ydE != ysE, ydE - ysE, 1.0)
    ins_gap = float(1.0 - ((ends[:, 1] - ysE) / thk).max())
    return {"ins_gap": ins_gap, "depth": depth, "fl_mm": mm, "fl_px": px, "pa_deg": pa, "x_mid": 0.5 * (sp[0] + dp[0]), "x_vis": xm,
            "ext_frac": (geom["ext_sup_px"] + geom["ext_deep_px"]) / px, "vis_px": seg["vis_px"],
            "sup_pt": sp, "deep_pt": dp}


def _fit_chain_curve(x, y, coeff_limit=CHAIN_COEFF_LIMIT):
    """DL_Track style: quadratic y(x); straight line when |a| > CHAIN_COEFF_LIMIT (considered too curved). Returns (coeffs [a,b,c], is_line)."""
    if len(np.unique(x)) >= 3:
        c2 = np.polyfit(x, y, 2)
        if abs(c2[0]) <= coeff_limit:
            return c2, False
    c1 = np.polyfit(x, y, 1)
    return np.array([0.0, c1[0], c1[1]]), True


def _ray_hit(P, d, border, above):
    """Distance t > 0 along the ray P + t d at which the ray meets the border polyline (first sign change of y - border(x)); None if never within CHAIN_EXT_MAX_PX.
    above=True: the ray starts below the border (y > border) and goes up to it (superficial border); False: starts above it (deep border)."""
    def g(t):
        return (P[1] + t * d[1]) - float(border_ys(border, np.array([P[0] + t * d[0]]))[0])
    ts = np.arange(0.0, CHAIN_EXT_MAX_PX, 2.0)
    xs = P[0] + ts * d[0]
    gv = (P[1] + ts * d[1]) - border_ys(border, xs)
    sgn0 = gv[0] > 0
    idx = np.flatnonzero((gv > 0) != sgn0)
    if len(idx) == 0 or sgn0 != above:
        return None
    lo, hi = float(ts[idx[0] - 1]), float(ts[idx[0]])
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        if (g(mid) > 0) == sgn0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def chain_fibres(segs, sup, deep, ppm, opts, perp_px=CHAIN_PERP_PX, coeff_limit=CHAIN_COEFF_LIMIT, max_gap=None, max_ang=None, keep_pts=False):
    """v3 --chain. segs = extract_segments() pieces (painted pixels in seg['px'], F >= fthr). For every piece as seed: fit a quadratic (line if |a| > limit) to its painted pixels,
    extend it, and add the unused piece whose START (the end nearest the chain along x) lies within +-CHAIN_PERP_PX (perpendicular) of the extended curve and continues the chain
    (x overlap <= CHAIN_MAX_OVERLAP_PX), nearest gap first, both directions; refit on ALL collected points after each addition; until nothing joins.
    FL = arc length of the chained curve between its extreme painted points + straight extensions along the END TANGENTS (secant over the last CHAIN_END_FRAC of the chained curve)
    to the two borders. Duplicate / sub-chains are dropped. Returns list of dicts (valid chains only: both borders met)."""
    pcs = []
    for k, sg in enumerate(segs):
        xs_, ys_, w_, _t = sg["px"]
        m = w_ >= opts.fthr
        if m.sum() < 5:
            continue
        pts = np.column_stack([xs_[m], ys_[m]]).astype(float)
        e = sorted([sg["p0"], sg["p1"]], key=lambda q: q[0])
        pcs.append({"k": k, "pts": pts, "left": e[0], "right": e[1], "xc": 0.5 * (e[0][0] + e[1][0])})
    sets = {}
    for s0 in range(len(pcs)):
        used = [s0]
        X = pcs[s0]["pts"]
        cf, is_line = _fit_chain_curve(X[:, 0], X[:, 1], coeff_limit)
        while True:
            xmin, xmax = float(X[:, 0].min()), float(X[:, 0].max())
            xm = 0.5 * (xmin + xmax)
            best = None
            for j in range(len(pcs)):
                if j in used:
                    continue
                pj = pcs[j]
                if pj["xc"] >= xm:
                    st, gap = pj["left"], pj["left"][0] - xmax
                else:
                    st, gap = pj["right"], xmin - pj["right"][0]
                if gap < -CHAIN_MAX_OVERLAP_PX:
                    continue
                if max_gap is not None and gap > max_gap:
                    continue
                fy = np.polyval(cf, st[0])
                dfy = 2 * cf[0] * st[0] + cf[1]
                perp = abs(st[1] - fy) / math.sqrt(1.0 + dfy * dfy)
                if max_ang is not None and perp <= perp_px:
                    # v2: the piece must also continue the chain in DIRECTION (acute angle between the piece and the chain tangent at the join)
                    pv = (pj["right"][0] - pj["left"][0], pj["right"][1] - pj["left"][1])
                    ca = abs(pv[0] + pv[1] * dfy) / (math.hypot(*pv) * math.hypot(1.0, dfy) + 1e-12)
                    if math.degrees(math.acos(min(1.0, ca))) > max_ang:
                        continue
                if perp <= perp_px and (best is None or gap < best[0]):
                    best = (gap, j)
            if best is None:
                break
            used.append(best[1])
            X = np.vstack([X, pcs[best[1]]["pts"]])
            cf, is_line = _fit_chain_curve(X[:, 0], X[:, 1], coeff_limit)
        key = frozenset(used)
        if key not in sets:
            sets[key] = (used, X, cf, is_line)
    keys_ = list(sets)
    out = []
    for key in keys_:
        if any(key < o for o in keys_):
            continue
        used, X, cf, is_line = sets[key]
        xmin, xmax = float(X[:, 0].min()), float(X[:, 0].max())
        if xmax - xmin < 5:
            continue
        xx = np.arange(xmin, xmax + 1.0, 1.0)
        if xx[-1] < xmax:
            xx = np.r_[xx, xmax]
        yy = np.polyval(cf, xx)
        arc = float(np.hypot(np.diff(xx), np.diff(yy)).sum())
        L = min(max(CHAIN_END_FRAC * (xmax - xmin), 5.0), xmax - xmin)
        pl, pr = np.array([xmin, np.polyval(cf, xmin)]), np.array([xmax, np.polyval(cf, xmax)])
        dl = pl - np.array([xmin + L, np.polyval(cf, xmin + L)])
        dr = pr - np.array([xmax - L, np.polyval(cf, xmax - L)])
        dl, dr = dl / np.hypot(*dl), dr / np.hypot(*dr)
        if pl[1] <= pr[1]:
            Ps, ds, Pd, dd = pl, dl, pr, dr
        else:
            Ps, ds, Pd, dd = pr, dr, pl, dl
        ts = _ray_hit(Ps, ds, sup, True)
        td = _ray_hit(Pd, dd, deep, False)
        if ts is None or td is None:
            continue
        sp, dp = Ps + ts * ds, Pd + td * dd
        fl_px = arc + ts + td
        chord = dp - sp
        slope_d = local_tangent(deep, float(dp[0]), opts.tan_win, opts.tan_out)
        ang = math.degrees(math.atan2(abs(chord[0] * slope_d - chord[1]), chord[0] + chord[1] * slope_d))
        pa = min(ang, 180.0 - ang)
        out.append({"pieces": [pcs[u]["k"] for u in used], "n_pieces": len(used), "coef": cf, "is_line": bool(is_line), "x0": xmin, "x1": xmax,
                    "x_vis": 0.5 * (xmin + xmax), "vis_len": arc, "fl_mm": fl_px / ppm, "fl_px": fl_px, "pa_chord": pa, "sup_pt": (float(sp[0]), float(sp[1])), "deep_pt": (float(dp[0]), float(dp[1])),
                    "end_s": (float(Ps[0]), float(Ps[1])), "end_d": (float(Pd[0]), float(Pd[1])), "arc_px": arc, "piece_ends": [(pcs[u]["left"], pcs[u]["right"]) for u in used]}
                   | ({"X": X} if keep_pts else {}))
    return out


def pick_consensus(cands, n, xa, xb):
    """v3 --pick consensus: candidates whose visible-part centre lies in the central CHAIN_CENTRAL_FRAC of the band width [xa, xb] (none -> all candidates);
    keep the n whose chord angle (vs the deep border) is closest to the median angle of those candidates (ties: longer visible length). Returns (picks, used_fallback)."""
    xc, half = 0.5 * (xa + xb), 0.5 * CHAIN_CENTRAL_FRAC * (xb - xa)
    cen = [c for c in cands if abs(c["x_vis"] - xc) <= half]
    fb = False
    if not cen:
        cen, fb = list(cands), True
    med = float(np.median([c["pa_chord"] for c in cen]))
    return sorted(cen, key=lambda c: (abs(c["pa_chord"] - med), -c["vis_len"]))[:n], fb


def middepth_pick(cand, deep, n, xa, xb, opts):
    """v4 --pick middepth: straight pieces (candidates of the usual extraction) whose visible-piece centre lies in the depth window AND in the central CHAIN_CENTRAL_FRAC of the
    band width; keep the n whose angle (the piece's own straight line extended to both borders: chord vs the local deep tangent) is closest to the median angle of the candidates
    (ties: longer visible piece). Window 1/3..2/3; < 2 candidates -> 1/4..3/4; still < 2 -> None (caller falls back to the old selection).
    Returns (picks, level) with level 0 = middle third, 1 = middle half, or (None, 2)."""
    xc, half = 0.5 * (xa + xb), 0.5 * CHAIN_CENTRAL_FRAC * (xb - xa)
    for level, (lo, hi) in enumerate((MID_WIN, MID_WIN_WIDE)):
        pool = [e for e in cand if lo <= e["depth"] <= hi and abs(e["x_vis"] - xc) <= half]
        if len(pool) >= 2:
            for e in pool:
                ch = (e["deep_pt"][0] - e["sup_pt"][0], e["deep_pt"][1] - e["sup_pt"][1])
                sd = local_tangent(deep, float(e["deep_pt"][0]), opts.tan_win, opts.tan_out)
                ang = math.degrees(math.atan2(abs(ch[0] * sd - ch[1]), ch[0] + ch[1] * sd))
                e["mid_angle"] = min(ang, 180.0 - ang)
                e["mid_cand"] = 1
            med = float(np.median([e["mid_angle"] for e in pool]))
            return sorted(pool, key=lambda e: (abs(e["mid_angle"] - med), -e["vis_px"]))[:n], level
    return None, 2


def central_key(e, xc):
    """--fl-central ordering: distance of the VISIBLE-piece centre from the horizontal band centre xc; ties: longer visible piece first."""
    return (abs(e["x_vis"] - xc), -e["vis_px"])


def hampel_filter(v, window=4, n_mad=1.0):
    """Hampel filter (the `hampel` package convention): v in sequence order; every value further than n_mad * 1.4826 * MAD
    from the median of its +-window neighbourhood is replaced by that median. Returns a new array."""
    v = np.asarray(v, float)
    out = v.copy()
    for i in range(len(v)):
        w = v[max(0, i - window):i + window + 1]
        med = float(np.median(w))
        mad = 1.4826 * float(np.median(np.abs(w - med)))
        if abs(v[i] - med) > n_mad * mad:
            out[i] = med
    return out


def _wmedian(v, w):
    """Weighted median (audit40 rule W). Equal weights give exactly np.median (the two middle values are averaged when the cumulative weight is exactly one half)."""
    v = np.asarray(v, float)
    w = np.asarray(w, float)
    o = np.argsort(v, kind="stable")
    v, w = v[o], w[o]
    cw = np.cumsum(w) / float(w.sum())
    i = int(np.searchsorted(cw, 0.5 - 1e-12, side="left"))
    if abs(cw[i] - 0.5) <= 1e-12 and i + 1 < len(v):
        return float(np.mean([v[i], v[i + 1]]))
    return float(v[i])


def _agg_w(v, w, opts):
    """_aggregate with the rule-W weights (w = visible length of each piece); off -> the old call."""
    if opts.wmed_pow is None or opts.agg != "median" or len(v) == 0:
        return _aggregate(v, opts.agg)
    return _wmedian(v, np.maximum(np.asarray(w, float), 1e-9) ** opts.wmed_pow)


def _aggregate(v, how):
    v = np.sort(np.asarray(v, float))
    if how == "trimmed" and len(v) >= 5:
        k = int(0.2 * len(v))
        return float(v[k:len(v) - k].mean())
    return float(np.median(v))


# ---------------------------------------------------------------------------------------------------------------------
# 3a. mimic NeuAge (runs/neuage_style/rules.md; all numbers learned on half A of the persons only; FAILURE_MODES.md section T)
# ---------------------------------------------------------------------------------------------------------------------
MIMIC_RULES = {
    "rules_json_sha256": "ed4b5e36db0e718b8786d15ef1011fa683a9b266397f1ed0de704754f2457804",
    "x_rel": (0.1766, 0.3403, 0.5196),      # mid-depth crossing of fibre 1/2/3 from the left, share of the picture width (median, half A)
    "x_sd": (0.1202, 0.1285, 0.1116),       # IQR / 1.349 of the above
    "min_spacing_rel": 0.0835,              # 10th percentile of the spacing between neighbouring fibres / width
    "perp_px": 4.19,                        # 90th percentile of the offset of a painted piece from the experts' fibre path (px)  -> chain join tolerance
    "max_gap_px": 118.2,                    # 90th percentile of the gap between consecutive painted pieces of one expert fibre (px along the path)
    "quad_a_max": 0.00027,                  # 95th percentile of |a| of the experts' fibres (y(x) quadratic coefficient)
    "pa_sd_deg": 2.33,                      # 90th percentile of |PA of one fibre - median PA of its image|
    "off_sup_px": -2.14,                    # our whole-line fit of the superficial border minus the experts' line (+ = ours lower) -> shift by minus that
    "off_deep_px": 2.79,                    # same for the deep border (ours - theirs = -2.79) -> shift down by 2.79
    "q_min": 0.215,                         # a line must be painted at least this share of its length (25th percentile of the experts' fibres: painted share of the whole path, half A)
    "support_weight": 2.0,                  # cost bonus per fully painted line (pre-registered, not fitted)
    "pa_last_frac": 0.15,                   # PA = direction of the last 15 % of the path vs the deep line (extract.py)
    "n_lines": 3,
    "max_cands": 24,
}
MIMIC_FAR = 3000.0


def mimic_borders(sup, deep, W, R=None):
    """mimic rule 1: both aponeurosis borders become ONE straight line each (least squares over the in-picture edge profile), extended without limit, shifted by the learned offset
    (superficial up by 2.14 px, deep down by 2.79 px). Returns (sup2, deep2, info). The MT of the run is NOT changed (computed before)."""
    R = R or MIMIC_RULES
    info = {"ok": False, "skipped": ""}
    fits = []
    for b, off in ((sup, R["off_sup_px"]), (deep, R["off_deep_px"])):
        if len(b["xs"]) < 10 or b["xs"][-1] - b["xs"][0] < 10:
            info["skipped"] = "few_points"
            return sup, deep, info
        sl, ic = np.polyfit(b["xs"], b["ys"], 1)
        fits.append((float(sl), float(ic) + off))
    for x in (0.0, 0.5 * (W - 1), float(W - 1)):
        if (fits[1][0] * x + fits[1][1]) - (fits[0][0] * x + fits[0][1]) <= 1.0:
            info["skipped"] = "thin"
            return sup, deep, info
    out = []
    xs_ = np.arange(W, dtype=float)
    for (sl, ic), b in zip(fits, (sup, deep)):
        c = dict(b)
        c["pts"] = [[-MIMIC_FAR, sl * (-MIMIC_FAR) + ic], [MIMIC_FAR, sl * MIMIC_FAR + ic]]
        c["slope_l"] = c["slope_r"] = sl
        c["x0"], c["x1"] = 0, W - 1
        c["xs"], c["ys"] = xs_, sl * xs_ + ic
        out.append(c)
    info["ok"] = True
    return out[0], out[1], info


def mimic_path(c):
    """Drawn polyline (N x 2, ROI px) of a chain: superficial meeting point -> straight end extension -> painted quadratic -> straight end extension -> deep meeting point."""
    xx = np.arange(c["x0"], c["x1"] + 1.0, 1.0)
    if xx[-1] < c["x1"]:
        xx = np.r_[xx, c["x1"]]
    curve = np.column_stack([xx, np.polyval(c["coef"], xx)])
    if abs(curve[0, 0] - c["end_s"][0]) > abs(curve[-1, 0] - c["end_s"][0]):
        curve = curve[::-1]
    return np.vstack([np.array(c["sup_pt"], float)[None, :], curve, np.array(c["deep_pt"], float)[None, :]])


def _resample1(P, step=1.0):
    seg = np.hypot(*np.diff(P, axis=0).T)
    s = np.r_[0.0, np.cumsum(seg)]
    n = max(3, int(s[-1] / step) + 1)
    ss = np.linspace(0.0, s[-1], n)
    return np.column_stack([np.interp(ss, s, P[:, 0]), np.interp(ss, s, P[:, 1])]), float(s[-1])


def mimic_read(P, sup, deep, R=None):
    """Read one drawn path like code/neuage/extract.py reads an expert fibre: FL = path length, PA = angle between the last 15 % of the path and the (straight) deep line,
    x_mid = x of the mid-depth crossing (vertical depth fraction 0.5 between the borders). Returns (fl_px, pa_deg, x_mid)."""
    R = R or MIMIC_RULES
    Q, L = _resample1(P)
    k = max(2, int(round(R["pa_last_frac"] * (len(Q) - 1))))
    v = Q[-1] - Q[-1 - k]
    sd = float(deep["slope_r"])
    ang = math.degrees(math.atan2(abs(v[0] * sd - v[1]), v[0] + v[1] * sd))
    pa = min(ang, 180.0 - ang)
    ys, yd = border_ys(sup, Q[:, 0]), border_ys(deep, Q[:, 0])
    f = (Q[:, 1] - ys) / np.where(yd != ys, yd - ys, 1.0)
    j = np.flatnonzero(np.diff(np.sign(f - 0.5)) != 0)
    if len(j):
        j = int(j[0])
        t = (0.5 - f[j]) / (f[j + 1] - f[j])
        xm = float(Q[j, 0] + t * (Q[j + 1, 0] - Q[j, 0]))
    else:
        xm = float(Q[int(np.argmin(np.abs(f - 0.5))), 0])
    return L, pa, xm


def mimic_pick(cands, W, R=None, prior=True):
    """mimic rules 2-4: choose exactly n_lines (3) lines among the chain candidates (each with x_rel = mid-depth crossing / W, pa, q = painted share of the line, pieces).
    Cost of a triple sorted by x = sum over lines ((x_rel - prior_x[rank]) / x_sd[rank])^2 + sum ((pa - median pa) / pa_sd)^2 - support_weight * sum q ;
    triples must have disjoint pieces and neighbour spacing >= min_spacing_rel. If no triple is feasible, pairs, then single lines. Pairs/singles use the best rank subset.
    prior=False (test hook) drops the position and angle terms. Returns the chosen candidates in x order."""
    import itertools
    R = R or MIMIC_RULES
    if not cands:
        return []
    npass = sum(1 for c in cands if c["q"] >= R["q_min"])
    cands = sorted(cands, key=lambda c: -c["q"])[:max(R["n_lines"], npass)]       # lines painted less than q_min are used only to fill up to 3 lines
    cs = sorted(cands, key=lambda c: (min(abs(c["x_rel"] - t) / s for t, s in zip(R["x_rel"], R["x_sd"])) - R["support_weight"] * c["q"]))[:R["max_cands"]]
    cs.sort(key=lambda c: c["x_rel"])
    for k in range(min(R["n_lines"], len(cs)), 0, -1):
        best = None
        for combo in itertools.combinations(range(len(cs)), k):
            tr = [cs[i] for i in combo]
            if any(tr[i + 1]["x_rel"] - tr[i]["x_rel"] < R["min_spacing_rel"] for i in range(k - 1)):
                continue
            ps = [set(c["pieces"]) for c in tr]
            if any(ps[i] & ps[j] for i in range(k) for j in range(i + 1, k)):
                continue
            med = float(np.median([c["pa"] for c in tr]))
            ang = sum(((c["pa"] - med) / R["pa_sd_deg"]) ** 2 for c in tr) if k > 1 else 0.0
            pos = min(sum(((c["x_rel"] - R["x_rel"][r]) / R["x_sd"][r]) ** 2 for c, r in zip(tr, rs)) for rs in itertools.combinations(range(R["n_lines"]), k))
            cost = (pos + ang if prior else 0.0) - R["support_weight"] * sum(c["q"] for c in tr)
            key = (cost, combo)
            if best is None or key < best[0]:
                best = (key, tr)
        if best is not None:
            return best[1]
    return []


def mimic_lines(Fm, sup, deep, ppm, opts, W, R=None, prior=True):
    """mimic rules 2-5 on straight borders: chain painted pieces (tolerances learned), read each chain like an expert fibre, pick 3. Returns (lines, n_cand);
    lines = list of dict(path, fl_px, fl_mm, pa, x_rel, q, pieces, is_line, a)."""
    R = R or MIMIC_RULES
    segs, _dg = extract_segments(Fm, sup, deep, ppm, opts)
    chains = chain_fibres(segs, sup, deep, ppm, opts, perp_px=R["perp_px"], coeff_limit=R["quad_a_max"], max_gap=R["max_gap_px"])
    cands = []
    for c in chains:
        P = mimic_path(c)
        L, pa, xm = mimic_read(P, sup, deep, R)
        mm = L / ppm
        if not (FL_RANGE_MM[0] <= mm <= FL_RANGE_MM[1] and PA_RANGE_DEG[0] <= pa <= PA_RANGE_DEG[1]):
            continue
        cands.append({"path": P, "fl_px": L, "fl_mm": mm, "pa": pa, "x_rel": xm / W, "q": min(1.0, c["arc_px"] / L), "pieces": c["pieces"], "is_line": c["is_line"], "a": float(c["coef"][0]),
                      "sup_pt": c["sup_pt"], "deep_pt": c["deep_pt"], "arc_px": c["arc_px"]})
    return mimic_pick(cands, W, R, prior), len(cands)


# ---------------------------------------------------------------------------------------------------------------------
# 3a'. mimic NeuAge v2 (`--mimic full2`; runs/neuage_style/rules2.md; every constant learned on half A of the persons only; FAILURE_MODES.md section U)
# ---------------------------------------------------------------------------------------------------------------------
MIMIC2_RULES = {
    "rules2_json_sha256": "1416241c911a01da7bc8a7d78d5503722c4a9a3cb7cfb175ea73289f934431e9",
    "t_ang_deg": 1.8662,           # a piece joins a chain only if its direction differs from the chain tangent at the join by at most this
    "t_off_px": 4.2995,           # ... and its perpendicular offset from the extended chain curve is at most this
    "stiff_px": 50.0,            # curvature stiffness: a is damped to a L^2 / (L^2 + stiff_px^2) with L = painted x extent of the chain (short painted parts cannot say how curved the fibre is); 0 = off
    "sec_frac": 0.15,            # direction at which the fibre leaves the painted part: slope of the fitted parabola at the centre of the last sec_frac of the painted x extent (0 = slope at the very end; 0.15 = secant over the last 15 %, as v1)
    "lam": 0.5,                 # outside the painted part the fibre continues as y = y_e + s_e dx + lam a dx^2 (0 = straight along the end tangent, 1 = the fitted parabola goes on)
    "q_clear": 0.3,            # a chain painted over at least this share of its length is 'clear'
    "nbr_dist": 0.35,           # clear chains within this distance (share of the picture width, mid-depth crossing) are the neighbours of a faint chain
    "nbr_mode": 'curvdir',         # off | curv (faint chain takes the median curvature of its clear neighbours) | curvdir (and their median direction at its depth)
    "pick_w": {"b0": -0.9726, "dp": -0.4149, "dp2": -0.2964, "q": -0.1519, "arc": 0.0803},   # learned on half A (logistic fit: is a chain on an expert fibre?): score = b0 + dp*d + dp2*d^2 + q*(painted share) + arc*(painted length, mm); d = distance of the mid-depth x to the nearest prior position in sd units
    "border_curv_thr": None,    # |a| of the least-squares parabola of our in-picture border above which the border is a parabola (None = never: always straight)
    "border_fit": 'robust',     # lsq | robust (iteratively re-weighted straight fit of our edge profile, 2 sigma, floor 1 px)
}
M2_RANGE = 4000


def _robust_line(xs, ys, deg=1, n_it=8):
    m = np.ones(len(xs), bool)
    c = np.polyfit(xs, ys, deg)
    for _ in range(n_it):
        res = ys - np.polyval(c, xs)
        sg = 1.4826 * float(np.median(np.abs(res[m] - np.median(res[m])))) + 1e-6
        m2 = np.abs(res) < 2.0 * max(sg, 1.0)
        if m2.sum() < max(10, 0.3 * len(xs)):
            break
        m = m2
        c = np.polyfit(xs[m], ys[m], deg)
    return c


def mimic2_borders(sup, deep, W, R=None):
    """v2 rule 4: each border = straight line (robust or plain least squares of our in-picture edge profile, + learned offsets), or a parabola when the profile's own curvature |a| exceeds
    border_curv_thr (learned on half A; None = never). Parabolas continue outside along the fitted parabola for 1500 px, then straight. Returns (sup2, deep2, info)."""
    R = R or MIMIC2_RULES
    M1 = MIMIC_RULES
    info = {"ok": False, "skipped": "", "curved": []}
    cs = []
    for nm, b, off in (("sup", sup, M1["off_sup_px"]), ("deep", deep, M1["off_deep_px"])):
        if len(b["xs"]) < 10 or b["xs"][-1] - b["xs"][0] < 10:
            info["skipped"] = "few_points"
            return sup, deep, info
        c2 = np.polyfit(b["xs"], b["ys"], 2)
        thr = R["border_curv_thr"]
        if thr is not None and abs(c2[0]) > thr:
            c = c2.copy()
            info["curved"].append(nm)
        else:
            c = np.polyfit(b["xs"], b["ys"], 1) if R["border_fit"] == "lsq" else _robust_line(b["xs"], b["ys"], 1)
            c = np.r_[0.0, c]
        c = c.copy()
        c[2] += off
        cs.append(c)
    for x in (0.0, 0.5 * (W - 1), float(W - 1)):
        if np.polyval(cs[1], x) - np.polyval(cs[0], x) <= 1.0:
            info["skipped"] = "thin"
            return sup, deep, info
    out = []
    xs_ = np.arange(W, dtype=float)
    for c, b in zip(cs, (sup, deep)):
        cc = dict(b)
        if c[0] == 0.0:
            sl = float(c[1])
            cc["pts"] = [[-MIMIC_FAR, sl * (-MIMIC_FAR) + c[2]], [MIMIC_FAR, sl * MIMIC_FAR + c[2]]]
            cc["slope_l"] = cc["slope_r"] = sl
        else:
            xp = np.arange(-1500.0, W + 1500.0 + 1, 4.0)
            cc["pts"] = [[float(x), float(np.polyval(c, x))] for x in xp]
            cc["slope_l"] = float(2 * c[0] * xp[0] + c[1])
            cc["slope_r"] = float(2 * c[0] * xp[-1] + c[1])
        cc["x0"], cc["x1"] = 0, W - 1
        cc["xs"], cc["ys"] = xs_, np.polyval(c, xs_)
        cc["coef"] = c
        out.append(cc)
    info["ok"] = True
    return out[0], out[1], info


def _border_slope_at(b, x):
    return float((border_ys(b, np.array([x + 1.0]))[0] - border_ys(b, np.array([x - 1.0]))[0]) / 2.0)


def _continue(coef, xe, sgn, lam, border, above, half_win=0.0):
    """Continue the fitted parabola beyond the painted end xe (sgn = -1 left, +1 right) with the damped curvature lam until it meets `border`. Returns the polyline (from the end to the border) or None."""
    a, b, c0 = coef
    ye = float(np.polyval(coef, xe))
    se = 2 * a * (xe - sgn * half_win) + b
    dx = sgn * np.arange(0.0, M2_RANGE, 1.0)
    xs = xe + dx
    ys = ye + se * dx + lam * a * dx * dx
    g = ys - border_ys(border, xs)
    sg0 = g[0] > 0
    idx = np.flatnonzero((g > 0) != sg0)
    if len(idx) == 0 or sg0 != above:
        return None
    k = int(idx[0])
    t = g[k - 1] / (g[k - 1] - g[k])
    xc = xs[k - 1] + t * (xs[k] - xs[k - 1])
    yc = ys[k - 1] + t * (ys[k] - ys[k - 1])
    return np.vstack([np.column_stack([xs[:k], ys[:k]]), [[xc, yc]]])


def mimic2_path(coef, x0, x1, sup, deep, lam, sec_frac=0.0):
    """Drawn path: superficial meeting point -> (damped) parabola continuation -> painted parabola over [x0, x1] -> continuation -> deep meeting point. None if it misses a border."""
    xx = np.arange(x0, x1 + 1.0, 1.0)
    if xx[-1] < x1:
        xx = np.r_[xx, x1]
    curve = np.column_stack([xx, np.polyval(coef, xx)])
    if curve[0, 1] <= curve[-1, 1]:
        s_end, s_sgn, d_end, d_sgn = x0, -1.0, x1, 1.0
        body = curve
    else:
        s_end, s_sgn, d_end, d_sgn = x1, 1.0, x0, -1.0
        body = curve[::-1]
    hw = 0.5 * sec_frac * (x1 - x0)
    es = _continue(coef, s_end, s_sgn, lam, sup, True, hw)
    ed = _continue(coef, d_end, d_sgn, lam, deep, False, hw)
    if es is None or ed is None:
        return None
    return np.vstack([es[::-1], body[1:-1], ed]) if len(body) > 2 else np.vstack([es[::-1], ed])


def mimic2_read(P, sup, deep, R=None, frac=None):
    """FL = path length, PA = angle between the last `frac` (default 15 %) of the path and the LOCAL tangent of the deep border at the path end, x_mid = mid-depth crossing."""
    frac = 0.15 if frac is None else frac
    Q, L = _resample1(P)
    k = max(2, int(round(frac * (len(Q) - 1))))
    v = Q[-1] - Q[-1 - k]
    sd = _border_slope_at(deep, float(Q[-1, 0]))
    ang = math.degrees(math.atan2(abs(v[0] * sd - v[1]), v[0] + v[1] * sd))
    pa = min(ang, 180.0 - ang)
    ys, yd = border_ys(sup, Q[:, 0]), border_ys(deep, Q[:, 0])
    f = (Q[:, 1] - ys) / np.where(yd != ys, yd - ys, 1.0)
    j = np.flatnonzero(np.diff(np.sign(f - 0.5)) != 0)
    if len(j):
        j = int(j[0])
        t = (0.5 - f[j]) / (f[j + 1] - f[j])
        xm = float(Q[j, 0] + t * (Q[j + 1, 0] - Q[j, 0]))
    else:
        xm = float(Q[int(np.argmin(np.abs(f - 0.5))), 0])
    return L, pa, xm


def _refit_fixed(X, a, s=None):
    """Parabola with the curvature a fixed. s None: free slope (least squares on the painted points); else the slope at the centre of the painted points is s."""
    x, y = X[:, 0], X[:, 1]
    xb = float(x.mean())
    u = x - xb
    if s is None:
        s = float(np.polyfit(u, y - a * (u * u - np.mean(u * u)), 1)[0])
    yb = float(np.mean(y - a * (u * u - np.mean(u * u))))
    return np.array([a, s - 2 * a * xb, yb - s * xb + a * xb * xb - a * float(np.mean(u * u))])


def mimic2_chains(Fm, sup, deep, ppm, opts, W, R=None):
    """chain candidates of v2 with their own parabola, path, FL, PA, painted share q and mid-depth x (before the neighbour rule). Returns (cands, segs)."""
    R = R or MIMIC2_RULES
    M1 = MIMIC_RULES
    segs, _dg = extract_segments(Fm, sup, deep, ppm, opts)
    chains = chain_fibres(segs, sup, deep, ppm, opts, perp_px=R["t_off_px"], coeff_limit=M1["quad_a_max"], max_gap=M1["max_gap_px"], max_ang=R["t_ang_deg"], keep_pts=True)
    cands = []
    for c in chains:
        cd = {"pieces": c["pieces"], "X": c["X"], "coef": np.array(c["coef"], float), "x0": float(c["x0"]), "x1": float(c["x1"]), "arc_px": c["arc_px"], "faint": 0, "nbr": 0}
        if R["stiff_px"] > 0:
            Lp = cd["x1"] - cd["x0"]
            cd["coef"] = _refit_fixed(cd["X"], float(cd["coef"][0]) * Lp * Lp / (Lp * Lp + R["stiff_px"] ** 2), None)
        cands.append(cd)
    return cands, segs


def mimic2_finish(cands, sup, deep, ppm, W, R=None):
    """path + readings of every candidate; neighbour rule; range filter. Returns the surviving candidate dicts (path, fl_px, fl_mm, pa, pa30, x_rel, q, a, ...)."""
    R = R or MIMIC2_RULES
    M1 = MIMIC_RULES

    def build(cd, coef=None):
        co = cd["coef"] if coef is None else coef
        P = mimic2_path(co, cd["x0"], cd["x1"], sup, deep, R["lam"], R["sec_frac"])
        if P is None:
            return False
        L, pa, xm = mimic2_read(P, sup, deep, R)
        cd.update(path=P, fl_px=L, fl_mm=L / ppm, pa=pa, pa30=mimic2_read(P, sup, deep, R, 0.30)[1], x_rel=xm / W, q=min(1.0, cd["arc_px"] / L), a=float(co[0]), coef_used=co, arc_mm=cd["arc_px"] / ppm)
        return True
    ok = [cd for cd in cands if build(cd)]
    if R["nbr_mode"] != "off":
        clear = [cd for cd in ok if cd["q"] >= R["q_clear"]]
        for cd in ok:
            if cd["q"] >= R["q_clear"]:
                continue
            nb = [d for d in clear if not (set(d["pieces"]) & set(cd["pieces"])) and abs(d["x_rel"] - cd["x_rel"]) <= R["nbr_dist"]]
            if not nb:
                continue
            a_nb = float(np.median([d["a"] for d in nb]))
            s = None
            if R["nbr_mode"] == "curvdir":
                # direction (angle against the deep border) of the clear neighbours at the depth of this chain's painted centre
                xb = float(cd["X"][:, 0].mean())
                yb = float(np.polyval(cd["coef"], xb))
                fcen = (yb - float(border_ys(sup, np.array([xb]))[0])) / max(1e-6, float(border_ys(deep, np.array([xb]))[0] - border_ys(sup, np.array([xb]))[0]))
                angs = []
                for d in nb:
                    Q, _l = _resample1(d["path"])
                    ys_, yd_ = border_ys(sup, Q[:, 0]), border_ys(deep, Q[:, 0])
                    f_ = (Q[:, 1] - ys_) / np.where(yd_ != ys_, yd_ - ys_, 1.0)
                    j = int(np.argmin(np.abs(f_ - fcen)))
                    j0, j1 = max(0, j - 20), min(len(Q) - 1, j + 20)
                    v = Q[j1] - Q[j0]
                    angs.append(math.atan2(v[1], v[0]) - math.atan(_border_slope_at(deep, float(Q[j, 0]))))
                if angs:
                    th = float(np.median(angs))
                    s = math.tan(math.atan(_border_slope_at(deep, xb)) + th)
            co = _refit_fixed(cd["X"], a_nb, s)
            keep = {k: cd[k] for k in ("path", "fl_px", "fl_mm", "pa", "pa30", "x_rel", "q", "a", "coef_used", "arc_mm")}
            if build(cd, co):
                cd["faint"], cd["nbr"] = 1, len(nb)
            else:
                cd.update(keep)
    out = []
    for cd in ok:
        if M1 is not None and FL_RANGE_MM[0] <= cd["fl_mm"] <= FL_RANGE_MM[1] and PA_RANGE_DEG[0] <= cd["pa"] <= PA_RANGE_DEG[1]:
            out.append(cd)
    return out


def mimic2_score(c, R=None):
    """learned clarity / plausibility score of a chain (log-odds that it lies on an expert fibre): position prior + painted share + painted length."""
    R = R or MIMIC2_RULES
    M1 = MIMIC_RULES
    pw = R["pick_w"]
    d = min(abs(c["x_rel"] - t) / s_ for t, s_ in zip(M1["x_rel"], M1["x_sd"]))
    c["dp"] = d
    return pw["b0"] + pw["dp"] * d + pw["dp2"] * d * d + pw["q"] * c["q"] + pw["arc"] * c["arc_mm"]


def mimic2_pick(cands, W, R=None, prior=True):
    """v2 pick of exactly 3 chains: maximise the sum of the learned scores minus the angle-spread term ((PA - median PA)/pa_sd)^2; pieces disjoint; neighbours >= min_spacing_rel apart;
    fewer than 3 feasible -> pairs, singles. prior=False (test hook): the scores are replaced by the painted share alone."""
    import itertools
    R = R or MIMIC2_RULES
    M1 = MIMIC_RULES
    if not cands:
        return []
    for c in cands:
        c["score"] = mimic2_score(c, R) if prior else 2.0 * c["q"]
    cs = sorted(cands, key=lambda c: -c["score"])[:M1["max_cands"]]
    cs.sort(key=lambda c: c["x_rel"])
    for k in range(min(M1["n_lines"], len(cs)), 0, -1):
        best = None
        for combo in itertools.combinations(range(len(cs)), k):
            tr = [cs[i] for i in combo]
            if any(tr[i + 1]["x_rel"] - tr[i]["x_rel"] < M1["min_spacing_rel"] for i in range(k - 1)):
                continue
            ps = [set(c["pieces"]) for c in tr]
            if any(ps[i] & ps[j] for i in range(k) for j in range(i + 1, k)):
                continue
            med = float(np.median([c["pa"] for c in tr]))
            ang = sum(((c["pa"] - med) / M1["pa_sd_deg"]) ** 2 for c in tr) if k > 1 else 0.0
            cost = -sum(c["score"] for c in tr) + (ang if prior else 0.0)
            key = (cost, combo)
            if best is None or key < best[0]:
                best = (key, tr)
        if best is not None:
            return best[1]
    return []


def mimic2_lines(Fm, sup, deep, ppm, opts, W, R=None, prior=True):
    """v2 lines: chains (angle + offset tolerant) -> parabola paths with damped continuation -> neighbour rule -> learned-score pick of 3. Returns (lines, n_cand)."""
    R = R or MIMIC2_RULES
    cands, _segs = mimic2_chains(Fm, sup, deep, ppm, opts, W, R)
    fin = mimic2_finish(cands, sup, deep, ppm, W, R)
    return mimic2_pick(fin, W, R, prior), len(fin)


# ---------------------------------------------------------------------------------------------------------------------
# 3a''. mimic NeuAge v3 (`--mimic full3`; runs/neuage_style/rules3.md; every constant learned on half A of the persons only, person-grouped CV; FAILURE_MODES.md section W)
#       v1 borders + v2 chaining / continuation / neighbour rule + learned pick on FL reliability (minimum painted length) + direction consensus
# ---------------------------------------------------------------------------------------------------------------------
MIMIC3_FEATS = ("dp", "dp2", "q", "arc_mm", "log_arc", "n_pieces", "faint", "pa_gap")
MIMIC3_RULES = {
    "rules3_json_sha256": '9fc5d65fb0d4c65f028373e058fc54bda01ec6b35277863e8aa2366aea6d0178',
    "t_ang_deg": 1.8662472837501503,         # chaining: a piece joins a chain only if its direction differs from the chain tangent by at most this (None = no angle test, as v1)
    "t_off_px": 4.299549198875213,          # ... and its offset from the extended chain curve is at most this
    "stiff_px": 50.0,          # as v2
    "sec_frac": 0.15,          # as v2
    "lam": 0.5,                # as v2
    "q_clear": 0.3,            # as v2 (neighbour rule)
    "nbr_dist": 0.35,
    "nbr_mode": 'curvdir',
    "lmin_mm": 0.0,            # candidates with a painted length below this are not picked unless fewer than 3 lines would result
    "c_err": 0.05,              # score = logistic on-fibre score - c_err * predicted abs FL error (mm)
    "L0_mm": 40.0,              # direction consensus weight of a line = L / (L + L0), L = painted length (mm); 0 = consensus off
    "log_w": {"b0": -0.9632522349234517, "dp": -0.39589157363460603, "dp2": -0.30305566563961545, "q": -0.1435079996799221, "arc_mm": 0.07758141162944923},     # logistic: is the chain on an expert fibre?
    "reg": {"b0": 11.297011240270798, "mu": [2.3289298258846225, 10.15660799671392, 0.13726967244648075, 11.422122170792425, 2.330190563080292, 1.1405797101449275, 0.37971014492753624, 1.7949200927589648], "sd": [2.1754755496603253, 15.694260232571036, 0.10356862338414795, 8.290748695170791, 0.6000834028726839, 0.3870433609570887, 0.48531469351058715, 2.020881803329202], "coef": [1.3976672567681672, 0.23676713525594312, -9.616294182489241, 7.203373293804018, 1.2983528854155921, -0.06783309604117231, -1.620802934664949, 3.796371616831381]},   # ridge on the standardised MIMIC3_FEATS: abs FL error vs the nearest expert fibre (mm, clipped at 40)
}


def mimic3_features(cands):
    """feature matrix (n x 8, order MIMIC3_FEATS) of finished candidates; also sets c['dp']."""
    M1 = MIMIC_RULES
    med = float(np.median([c["pa"] for c in cands])) if cands else 0.0
    F = []
    for c in cands:
        d = min(abs(c["x_rel"] - t) / s_ for t, s_ in zip(M1["x_rel"], M1["x_sd"]))
        c["dp"] = d
        F.append([d, d * d, float(c["q"]), float(c["arc_mm"]), math.log(float(c["arc_mm"]) + 1.0), float(len(c["pieces"])), float(c.get("faint", 0)), abs(float(c["pa"]) - med)])
    return np.array(F, float).reshape(-1, len(MIMIC3_FEATS))


def mimic3_score_from(F, R):
    """(logistic on-fibre score, predicted abs FL error, combined score) of feature rows F."""
    lw, rg = R["log_w"], R["reg"]
    z = lw["b0"] + lw["dp"] * F[:, 0] + lw["dp2"] * F[:, 1] + lw["q"] * F[:, 2] + lw["arc_mm"] * F[:, 3]
    pred = rg["b0"] + ((F - np.array(rg["mu"])) / np.array(rg["sd"])) @ np.array(rg["coef"])
    return z, pred, z - R["c_err"] * pred


def _pick_best(cs0, M1, prior=True):
    import itertools
    if not cs0:
        return []
    cs = sorted(cs0, key=lambda c: -c["score"])[:M1["max_cands"]]
    cs.sort(key=lambda c: c["x_rel"])
    for k in range(min(M1["n_lines"], len(cs)), 0, -1):
        best = None
        for combo in itertools.combinations(range(len(cs)), k):
            tr = [cs[i] for i in combo]
            if any(tr[i + 1]["x_rel"] - tr[i]["x_rel"] < M1["min_spacing_rel"] for i in range(k - 1)):
                continue
            ps = [set(c["pieces"]) for c in tr]
            if any(ps[i] & ps[j] for i in range(k) for j in range(i + 1, k)):
                continue
            med = float(np.median([c["pa"] for c in tr]))
            ang = sum(((c["pa"] - med) / M1["pa_sd_deg"]) ** 2 for c in tr) if k > 1 else 0.0
            cost = -sum(c["score"] for c in tr) + (ang if prior else 0.0)
            key = (cost, combo)
            if best is None or key < best[0]:
                best = (key, tr)
        if best is not None:
            return best[1]
    return []


def mimic3_pick(cands, W, R=None, prior=True):
    """v3 pick of exactly 3 chains: score = logistic on-fibre score - c_err * predicted abs FL error; candidates painted shorter than lmin_mm are left out unless that leaves fewer than 3 lines;
    then as v2 (angle-spread term, disjoint pieces, spacing). prior=False (test hook): score = 2 * painted share."""
    R = R or MIMIC3_RULES
    M1 = MIMIC_RULES
    if not cands:
        return []
    F = mimic3_features(cands)
    z, pred, sc = mimic3_score_from(F, R)
    for c, s_, p_, z_ in zip(cands, sc, pred, z):
        c["score"] = float(s_) if prior else 2.0 * c["q"]
        c["pred_err"], c["z_on"] = float(p_), float(z_)
    pool = [c for c in cands if c["arc_mm"] >= R["lmin_mm"]]
    res = _pick_best(pool, M1, prior)
    if len(res) < M1["n_lines"] and len(pool) < len(cands):
        res2 = _pick_best(cands, M1, prior)
        if len(res2) > len(res):
            res = res2
    return res


def mimic3_consensus(lines, sup, deep, ppm, W, R=None):
    """direction consensus: the direction (angle against the local deep border) of every picked line moves towards the painted-length weighted mean direction of the picked lines with weight
    1 - w, w = L / (L + L0), L = painted length (mm). Curvature and the painted points stay (parabola refitted with fixed curvature and the new slope at the painted centre). L0 = 0 or
    fewer than 2 lines: nothing changes. Returns NEW line dicts (inputs untouched)."""
    R = R or MIMIC3_RULES
    L0 = R["L0_mm"]
    if L0 <= 0 or len(lines) < 2:
        return list(lines)
    info = []
    for cd in lines:
        co = np.asarray(cd["coef_used"], float)
        xb = float(cd["X"][:, 0].mean())
        sd = math.atan(_border_slope_at(deep, xb))
        info.append((xb, math.atan(2 * co[0] * xb + co[1]) - sd, sd, float(cd["arc_mm"])))
    wts = np.array([i[3] for i in info])
    th_c = float(np.sum(wts * np.array([i[1] for i in info])) / wts.sum())
    out = []
    for cd, (xb, th, sd, L) in zip(lines, info):
        w = L / (L + L0)
        thn = w * th + (1.0 - w) * th_c
        co2 = _refit_fixed(cd["X"], float(np.asarray(cd["coef_used"], float)[0]), math.tan(thn + sd))
        P = mimic2_path(co2, cd["x0"], cd["x1"], sup, deep, R["lam"], R["sec_frac"])
        if P is None:
            out.append(cd)
            continue
        Lp, pa, xm = mimic2_read(P, sup, deep, R)
        n = dict(cd)
        n.update(path=P, fl_px=Lp, fl_mm=Lp / ppm, pa=pa, pa30=mimic2_read(P, sup, deep, R, 0.30)[1], x_rel=xm / W, q=min(1.0, cd["arc_px"] / Lp), a=float(co2[0]), coef_used=co2, cons_dtheta_deg=math.degrees(thn - th))
        out.append(n)
    return out


def mimic3_lines(Fm, sup, deep, ppm, opts, W, R=None, prior=True):
    """v3 lines: v2 chains / continuation / neighbour rule -> learned pick (reliability, minimum painted length) -> direction consensus. Returns (lines, n_cand)."""
    R = R or MIMIC3_RULES
    cands, _segs = mimic2_chains(Fm, sup, deep, ppm, opts, W, R)
    fin = mimic2_finish(cands, sup, deep, ppm, W, R)
    return mimic3_consensus(mimic3_pick(fin, W, R, prior), sup, deep, ppm, W, R), len(fin)


# ---------------------------------------------------------------------------------------------------------------------
# 3b. brief 06c helpers (band pair choice, candidate collection with optional relaxation, fibre texture)
# ---------------------------------------------------------------------------------------------------------------------
def pick_pair(long_, Fm, opts):
    """Adjacent pair (i, i+1) of the height-sorted long bands with the largest fascicle-map mass between the inner edges
    (sum of F >= fthr over the x-overlap of the pair); ties (equal mass) -> larger mean gap. Returns (i, [(mass, gap), ...])."""
    H = Fm.shape[0]
    R = np.arange(H, dtype=float)[:, None]
    info = []
    for i in range(len(long_) - 1):
        A, B = long_[i], long_[i + 1]
        xa, xb = max(A["x0"], B["x0"]), min(A["x1"], B["x1"])
        if xb <= xa:
            info.append((0.0, 0.0))
            continue
        yt = A["bot"][xa - A["x0"]:xb - A["x0"] + 1] + opts.edge_margin_px
        yb = B["top"][xa - B["x0"]:xb - B["x0"] + 1] - opts.edge_margin_px
        Fc = Fm[:, xa:xb + 1]
        inside = (R > yt[None, :]) & (R < yb[None, :])
        mass = float((Fc * (Fc >= opts.fthr) * inside).sum())
        info.append((mass, float(np.mean(B["top"][xa - B["x0"]:xb - B["x0"] + 1] - A["bot"][xa - A["x0"]:xb - A["x0"] + 1]))))
    best = 0
    for i in range(1, len(info)):
        if (round(info[i][0], 6), info[i][1]) > (round(info[best][0], 6), info[best][1]):
            best = i
    return best, info


def collect_candidates(Fm, sup, deep, ppm, opts, fl_rng, pa_rng):
    """Fascicle candidates of one parameter set: (cand, n_drop_geom, n_drop_range)."""
    segs, dg = extract_segments(Fm, sup, deep, ppm, opts)
    dr = 0
    cand = []
    for s in segs:
        try:
            e = eval_segment(s, sup, deep, ppm, opts)
        except G.GeometryError:
            dg += 1
            continue
        if e is None:
            dg += 1
            continue
        if not (fl_rng[0] <= e["fl_mm"] <= fl_rng[1] and pa_rng[0] <= e["pa_deg"] <= pa_rng[1]):
            dr += 1
            continue
        cand.append(e)
    return cand, dg, dr


def collect_relaxed(Fm, sup, deep, ppm, opts):
    """--relax: step 0 = the user's filters, then RELAX_STEPS (only ever lower thresholds); every step inside physiology.
    First step with >= 3 candidates wins, else the step with the most candidates (earliest on ties). -> (cand, dg, dr, step)"""
    best = None
    steps = [(opts.fthr, opts.min_vis_mm)] + [st for st in RELAX_STEPS if st[0] < opts.fthr or st[1] < opts.min_vis_mm]
    for k, (ft, mv) in enumerate(steps):
        o = copy.copy(opts)
        o.fthr, o.min_vis_mm = min(opts.fthr, ft), min(opts.min_vis_mm, mv)
        cand, dg, dr = collect_candidates(Fm, sup, deep, ppm, o, PHYS_FL_MM, PHYS_PA_DEG)
        if len(cand) >= 3:
            return cand, dg, dr, k
        if best is None or len(cand) > len(best[0]):
            best = (cand, dg, dr, k)
    return best


def texture_estimate(Fm, sup, deep, geom, ppm, opts):
    """--pa-texture: dominant fibre direction of the fascicle-probability map inside the muscle (structure tensor), PA against the
    deep border at the band centre, FL from the straight line at that angle through the centre point. Returns
    (dict(pa_deg, fl_mm, coh) or None, coherence or None)."""
    H, W = Fm.shape
    xa, xb = int(math.ceil(geom["xa"])), int(math.floor(geom["xb"]))
    if xb - xa < 20:
        return None, None
    xs = np.arange(W, dtype=float)
    yt = border_ys(sup, xs) + opts.edge_margin_px
    yb = border_ys(deep, xs) - opts.edge_margin_px
    R = np.arange(H, dtype=float)[:, None]
    inside = (R > yt[None, :]) & (R < yb[None, :])
    inside[:, :xa] = False
    inside[:, xb + 1:] = False
    if int(((Fm > 0.1) & inside).sum()) < TEX_MIN_PIX:
        return None, None
    F64 = Fm.astype(np.float64)
    gx = ndi.gaussian_filter(F64, TEX_SIGMA, order=(0, 1))       # Gaussian derivatives: isotropic, no Sobel angle bias
    gy = ndi.gaussian_filter(F64, TEX_SIGMA, order=(1, 0))
    jxx, jyy, jxy = float((gx * gx)[inside].sum()), float((gy * gy)[inside].sum()), float((gx * gy)[inside].sum())
    tr = jxx + jyy
    if tr <= 0:
        return None, None
    coh = math.hypot(jxx - jyy, 2 * jxy) / tr
    if coh < TEX_MIN_COH:
        return None, coh
    th = 0.5 * math.atan2(2 * jxy, jxx - jyy) + 0.5 * math.pi        # gradient orientation + 90 deg = fibre direction
    ux, uy = math.cos(th), math.sin(th)
    xc = 0.5 * (geom["xa"] + geom["xb"])
    yc = 0.5 * (G.border_y(sup, xc) + G.border_y(deep, xc))
    seg = {"p0": (xc, yc), "p1": (xc + 80.0 * ux, yc + 80.0 * uy), "vis_px": 80.0, "u": (ux, uy)}
    o = copy.copy(opts)
    o.pa_frac = 1.0
    try:
        e = eval_segment(seg, sup, deep, ppm, o)
    except G.GeometryError:
        return None, coh
    if e is None:
        return None, coh
    return {"pa_deg": e["pa_deg"], "fl_mm": e["fl_mm"], "coh": coh}, coh


# ---------------------------------------------------------------------------------------------------------------------
# 3b. tilt in the real ruler (brief 07d; FAILURE_MODES.md section Y). Everything below runs ONLY with opts.tilt != "off".
# ---------------------------------------------------------------------------------------------------------------------
TILT_RHO = 32               # E1 integration sigma (px), fixed by name (07c E1_r32)
TILT_LAST_FRAC = 0.20       # T2/T3 PA: chord of the last 20 % of the streamline (arc length)


class _CropBorder:
    """Border dict of the ROI crop seen as a callable y(x) / slope(x) in the full-picture pixel-index frame (what dir_baseline.streamline / tensor_field expect)."""

    def __init__(self, b, l, t):
        self.b, self.l, self.t = b, l, t

    def __call__(self, x):
        return border_ys(self.b, np.asarray(x, float) - self.l) + self.t

    def slope(self, x, w=20.0):
        return (self(x + w) - self(x - w)) / (2.0 * w)


def _acute(a, b):
    d = abs(float(a) - float(b)) % 180.0
    return min(d, 180.0 - d)


def tilt_field(fasc_full, sup, deep, roi):
    """E1_r32 field (dir_baseline.tensor_field, unchanged) of the full-size fascicle map at the ruler's OWN borders. -> (field, supA, deepA)."""
    import dir_baseline_min as DB            # lazy: 07c module, never imported with the default options
    l, t, r, b = roi
    sA, dA = _CropBorder(sup, l, t), _CropBorder(deep, l, t)
    F = fasc_full.astype(np.float64)
    fld = DB.tensor_field(F / 255.0, sA, dA, DB.GRAD_SIGMA["E1"], TILT_RHO, DB.MASK_MARGIN["E1"], "E1_r32", paint=(F >= DB.PAINT_THR), roi=(l, t, r, b))
    return fld, sA, dA


def tilt_apply(opts, sel, ins, sup, deep, fasc_full, roi, ppm, field=None):
    """Tilt candidates. sel = pieces used for FL, ins = pieces used for the PA reading (empty -> sel). Returns dict(fl, pa, info); fl / pa None = keep the H_tex50 value.
    All coordinates of pieces are ROI-crop pixels. `field` may be injected (tests): a tuple (field, supA, deepA)."""
    import dir_baseline_min as DB
    l, t, r, b = roi
    pa_pieces = list(ins) if ins else list(sel)
    info = {"mode": opts.tilt, "n_sel": len(sel), "n_pa": len(pa_pieces), "pa_src": "pa_ins" if ins else "sel", "fl_ok": 0, "pa_ok": 0, "fl_fb": 0, "pa_fb": 0,
            "theta": float("nan"), "fb_share": float("nan"), "n_reached": 0, "n_streams": 0}
    out = {"fl": None, "pa": None, "info": info}
    if opts.tilt == "geom":
        th = [DB.orient_of(e["deep_pt"][0] - e["sup_pt"][0], e["deep_pt"][1] - e["sup_pt"][1]) for e in pa_pieces]
        if opts.wmed_pow is None:
            theta = DB.circ_median_orient(th)
        else:                                       # audit40 rule W: same anchor (doubled-angle mean), weighted median of the deviations
            th_ = np.asarray(th, float)
            c_ = 0.5 * math.degrees(math.atan2(np.sin(np.deg2rad(2 * th_)).sum(), np.cos(np.deg2rad(2 * th_)).sum()))
            dev_ = (th_ - c_ + 90.0) % 180.0 - 90.0
            theta = (c_ + _agg_w(list(dev_), [e["vis_px"] for e in pa_pieces], opts)) % 180.0
        info["theta"] = theta
        xd = float(np.median([e["deep_pt"][0] for e in pa_pieces]))
        th_d = math.degrees(math.atan(local_tangent(deep, xd, opts.tan_win, opts.tan_out)))
        pa = _acute(theta, th_d)
        if PA_RANGE_DEG[0] <= pa <= PA_RANGE_DEG[1]:
            out["pa"] = pa
            info["pa_ok"] = 1
        u = np.array([math.cos(math.radians(theta)), math.sin(math.radians(theta))])
        if u[1] < 0:
            u = -u                                  # superficial -> deep = increasing y
        fls, flw = [], []
        for e in sel:
            tt = _ray_hit(e["sup_pt"], u, deep, False)
            if tt is not None and FL_RANGE_MM[0] <= tt / ppm <= FL_RANGE_MM[1]:
                fls.append(tt / ppm)
                flw.append(e["vis_px"])
        info["fl_ok"] = len(fls)
        if fls:
            out["fl"] = _agg_w(fls, flw, opts)
        info["fl_fb"], info["pa_fb"] = int(out["fl"] is None), int(out["pa"] is None)
        return out
    # stream / stream_chord
    if field is None:
        field, sA, dA = tilt_field(fasc_full, sup, deep, roi)
    else:
        field, sA, dA = field
    H, W = fasc_full.shape
    done = {}
    for e in list(sel) + [q for q in pa_pieces if not any(q is s_ for s_ in sel)]:
        st = (e["sup_pt"][0] + l, e["sup_pt"][1] + t)
        done[id(e)] = (st, DB.streamline(field, st, sA, dA, (H, W)))
    info["n_streams"] = len(done)
    info["n_reached"] = sum(1 for v in done.values() if v[1]["reached"])
    info["fb_share"] = field.fb_used / max(field.n_eval, 1)
    fls, flw = [], []
    for e in sel:
        st, sr = done[id(e)]
        if not sr["reached"]:
            continue
        L = sr["length"] if opts.tilt == "stream" else math.hypot(sr["hit"][0] - st[0], sr["hit"][1] - st[1])
        if FL_RANGE_MM[0] <= L / ppm <= FL_RANGE_MM[1]:
            fls.append(L / ppm)
            flw.append(e["vis_px"])
    pas, paw = [], []
    for e in pa_pieces:
        st, sr = done[id(e)]
        if not sr["reached"]:
            continue
        P = sr["pts"]
        seg = np.hypot(np.diff(P[:, 0]), np.diff(P[:, 1]))
        s = np.r_[0.0, np.cumsum(seg)]
        if s[-1] <= 0:
            continue
        s80 = (1.0 - TILT_LAST_FRAC) * s[-1]
        p80 = np.array([np.interp(s80, s, P[:, 0]), np.interp(s80, s, P[:, 1])])
        ch = np.asarray(sr["hit"], float) - p80
        if math.hypot(ch[0], ch[1]) < 1.0:
            continue
        th_d = math.degrees(math.atan(local_tangent(deep, float(sr["hit"][0]) - l, opts.tan_win, opts.tan_out)))
        pa = _acute(DB.orient_of(ch[0], ch[1]), th_d)
        if PA_RANGE_DEG[0] <= pa <= PA_RANGE_DEG[1]:
            pas.append(pa)
            paw.append(e["vis_px"])
    info["fl_ok"], info["pa_ok"] = len(fls), len(pas)
    if fls:
        out["fl"] = _agg_w(fls, flw, opts)
    if pas:
        out["pa"] = _agg_w(pas, paw, opts)
    info["fl_fb"], info["pa_fb"] = int(out["fl"] is None), int(out["pa"] is None)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# 4. one image
# ---------------------------------------------------------------------------------------------------------------------
def _fb(layout):
    return LAYOUT_FALLBACK.get(layout, GLOBAL_FALLBACK)


def thickness_mm(sup, deep, x, ppm):
    """Vertical distance (mm) between the two (extended) aponeurosis lines at column x (ROI-crop px)."""
    xv = np.array([float(x)])
    return float((border_ys(deep, xv)[0] - border_ys(sup, xv)[0]) / ppm)


def piece_ratio(e, sup, deep, ppm, where="vis"):
    """Brief 07h: FL*sin(PA)/thickness of ONE fibre piece; thickness at the centre of its visible piece (vis) or at the middle of its extrapolated line (mid)."""
    th = thickness_mm(sup, deep, e["x_vis"] if where == "vis" else e["x_mid"], ppm)
    return e["fl_mm"] * math.sin(math.radians(e["pa_deg"])) / th if th > 0 else float("inf")


def local_mt(sel, sup, deep, ppm):
    """Brief 07h: MT_local = median thickness (mm) at the visible-piece centres of the used pieces, and the same at the middle of their lines. NaN without pieces."""
    if not sel:
        return float("nan"), float("nan")
    return (float(np.median([thickness_mm(sup, deep, e["x_vis"], ppm) for e in sel])),
            float(np.median([thickness_mm(sup, deep, e["x_mid"], ppm) for e in sel])))


def measure_image(apo_u8, fasc_u8, ppm, roi, layout, opts=None, want_geom=False, img_u8=None, iid=None):
    """apo_u8/fasc_u8: full-size uint8 maps (or None = missing). ppm: px per mm (None -> layout median, flagged).
    roi: (l, t, r, b). Returns dict(pa, fl, mt, flags, dbg, fascs, geom). Never NaN."""
    opts = opts or Opts()
    t_start = time.perf_counter()
    flags = []
    fb = _fb(layout)
    if not (ppm and math.isfinite(ppm) and ppm > 0):
        ppm = fb["ppm"]
        flags.append("fb_ppm")
    l, t, r, b = [int(v) for v in roi]
    if opts.roi_clamp:
        shp = None
        for arr in (apo_u8, fasc_u8):
            if arr is not None and arr.ndim == 2:
                shp = arr.shape
        if shp is not None:
            cl, ct, cr, cb = max(l, 0), max(t, 0), min(r, shp[1]), min(b, shp[0])
            if (cl, ct, cr, cb) != (l, t, r, b) and cr > cl and cb > ct:
                flags.append("roi_clamp")
                l, t, r, b = cl, ct, cr, cb
    dbg = {"layout": layout, "ppm": ppm, "roi": "%d %d %d %d" % (l, t, r, b), "n_bands": 0, "n_long": 0,
           "n_cand": 0, "n_drop_geom": 0, "n_drop_range": 0, "n_used": 0, "fb_mt": 0, "fb_pa": 0, "fb_fl": 0}
    res = {"mt": None, "pa": None, "fl": None}
    fascs, geom = [], {}
    ext_info_all = {}
    A = Fm = None
    for nm, arr in (("apo", apo_u8), ("fasc", fasc_u8)):
        if arr is None:
            flags.append("map_missing_" + nm)
        elif arr.ndim != 2 or arr.shape[0] < b or arr.shape[1] < r:
            flags.append("map_size_" + nm)
        else:
            c = arr[t:b, l:r].astype(np.float32) / 255.0
            if nm == "apo":
                A = c
            else:
                Fm = c
    sup = deep = None
    if A is not None:
        W = A.shape[1]
        bands, gm = find_bands(A, opts)
        if gm:
            flags.append("apo_gap_merge")
        dbg["n_bands"] = len(bands)
        long_ = [bd for bd in bands if len(bd["x"]) >= opts.min_band_frac * W]
        if len(long_) < 2:
            long_ = [bd for bd in bands if len(bd["x"]) >= 0.5 * opts.min_band_frac * W]
            if len(long_) >= 2:
                flags.append("apo_relaxed")
        if len(long_) < 2 and opts.apo_thr_retry:              # audit40 rule F: the apo map may peak just below the threshold -> retry at lower thresholds before rescue / fallback
            for thr_r in opts.apo_thr_retry:
                o_t = copy.copy(opts)
                o_t.thr = thr_r
                bands_t, _gm_t = find_bands(A, o_t)
                long_t = [bd for bd in bands_t if len(bd["x"]) >= opts.min_band_frac * W]
                if len(long_t) >= 2:
                    long_ = long_t
                    flags.append("apo_thr=%.2f" % thr_r)
                    break
        if len(long_) < 2 and opts.apo_rescue:                 # brief 07i (default off): chain collinear fragments across wider gaps before giving up
            o_r = copy.copy(opts)
            o_r.gap_frac = opts.apo_rescue_gap
            bands_r, _gm_r = find_bands(A, o_r)
            long_r = [bd for bd in bands_r if len(bd["x"]) >= opts.min_band_frac * W]
            if len(long_r) < 2:
                long_r = [bd for bd in bands_r if len(bd["x"]) >= 0.5 * opts.min_band_frac * W]
            if len(long_r) >= 2:
                long_ = long_r
                flags.append("apo_rescue")
        dbg["n_long"] = len(long_)
        if len(long_) < 2:
            flags.append("apo_lt2")
            if len(long_) == 1 and (opts.relax or opts.pa_texture):
                flags.append("apo_one_band")        # E4: the second border is never invented
        else:
            long_.sort(key=lambda bd: float(bd["cen"].mean()))
            bs, bd_ = long_[0], long_[1]
            if opts.band_pick == "fascicles" and len(long_) >= 3 and Fm is not None:
                pi, pinfo = pick_pair(long_, Fm, opts)
                bs, bd_ = long_[pi], long_[pi + 1]
                dbg["pair"] = "%d-%d" % (pi, pi + 1)
                dbg["pair_mass"] = round(pinfo[pi][0], 1)
                if pi != 0:
                    flags.append("band_pair=%d" % pi)
            ey = {"inner": (bs["bot"], bd_["top"]), "center": (bs["cen"], bd_["cen"])}[opts.mt_edge]
            if opts.deep_edge == "inner_strict" and opts.mt_edge == "inner":
                if img_u8 is not None and img_u8.ndim == 2 and img_u8.shape[0] >= b and img_u8.shape[1] >= r:
                    import curve as _curve_e         # lazy: 06j
                    new_top, n_chg = _curve_e.refine_deep_edge(img_u8[t:b, l:r].astype(np.float32), bd_["x"], ey[1], ppm)
                    if n_chg:
                        ey = (ey[0], new_top)
                        flags.append("deep_edge_up=%d" % n_chg)
                else:
                    flags.append("deep_edge_noimg")
            sup = build_border(bs["x"], ey[0], opts)
            deep = build_border(bd_["x"], ey[1], opts)
            for nm, bd in (("sup", bs), ("deep", bd_)):
                th = float(np.median(bd["thick"])) / ppm
                dbg[nm + "_thick_mm"] = round(th, 3)
                if th > opts.thick_warn_mm:
                    flags.append("apo_thick_" + nm)
                if bd["missing"] > 0.2:
                    flags.append("apo_missing_" + nm)
            for nm, bd in (("sup", bs), ("deep", bd_)):
                gl, gr = bd["x0"], W - 1 - bd["x1"]
                for sd, g in (("l", gl), ("r", gr)):
                    if g > 0.05 * W:
                        flags.append("apo_extrap_%s_%s=%d" % (nm, sd, g))
            xa, xb = max(bs["x0"], bd_["x0"]), min(bs["x1"], bd_["x1"])
            if xb - xa < 0.1 * W:
                flags.append("mt_extrap")
                xa, xb = min(bs["x0"], bd_["x0"]), max(bs["x1"], bd_["x1"])
            xs = [xa + f * (xb - xa) for f in opts.mt_xs]
            if opts.mt_ref == "image":
                xs = [f * (W - 1) for f in opts.mt_xs]
                nout = sum(1 for x in xs if not (bs["x0"] <= x <= bs["x1"] and bd_["x0"] <= x <= bd_["x1"]))
                if nout:
                    flags.append("mt_img_extrap=%d" % nout)
            mts = [(G.border_y(deep, x) - G.border_y(sup, x)) / ppm for x in xs]
            dbg["mt_x_span"] = "%.0f %.0f" % (xa, xb)
            for k, v in enumerate(mts[:3]):
                dbg["mt_%d" % (k + 1)] = round(v, 4)
            mt = float(np.mean(mts))
            if not (MT_RANGE_MM[0] <= mt <= MT_RANGE_MM[1]) or min(mts) <= 0:
                flags.append("mt_range")
                sup = deep = None
            else:
                res["mt"] = mt
                if opts.ext_mode != "off":
                    sup, deep, ext_info = extend_borders(sup, deep, W, mt * ppm, opts.ext_mode)
                    flags.append("ext_" + opts.ext_mode + ("" if ext_info["ok"] else "_skip=" + ext_info["skipped"]))
                    ext_info_all.update(ext_info)
                if opts.mimic in ("borders", "full", "full3"):
                    sup, deep, mim_info = mimic_borders(sup, deep, W)
                    flags.append("mimic_borders" + ("" if mim_info["ok"] else "_skip=" + mim_info["skipped"]))
                    ext_info_all.update({"mimic_" + k: v for k, v in mim_info.items()})
                elif opts.mimic == "full2":
                    sup, deep, mim_info = mimic2_borders(sup, deep, W)
                    flags.append("mimic2_borders" + ("" if mim_info["ok"] else "_skip=" + mim_info["skipped"]))
                    ext_info_all.update({"mimic_" + k: v for k, v in mim_info.items()})
                geom = {"sup": sup, "deep": deep, "xs": xs, "xa": xa, "xb": xb}
    if opts.border_hook is not None and iid is not None:          # brief 07e: true borders instead of the ruler's own (default: no hook, nothing happens)
        tb = opts.border_hook(iid, (l, t, r, b))
        if tb is not None:
            sup_t, deep_t = tb
            had_geom = bool(geom)
            if had_geom:
                xa_t, xb_t, xs_t = geom["xa"], geom["xb"], geom["xs"]
            else:
                xa_t, xb_t = 0.0, float(r - l - 1)
                xs_t = [xa_t + f * (xb_t - xa_t) for f in opts.mt_xs]
            mts_t = [(G.border_y(deep_t, x) - G.border_y(sup_t, x)) / ppm for x in xs_t]
            mt_t = float(np.mean(mts_t))
            if MT_RANGE_MM[0] <= mt_t <= MT_RANGE_MM[1] and min(mts_t) > 0:
                sup, deep = sup_t, deep_t
                res["mt"] = mt_t
                for k, v in enumerate(mts_t[:3]):
                    dbg["mt_%d" % (k + 1)] = round(v, 4)
                dbg["mt_x_span"] = "%.0f %.0f" % (xa_t, xb_t)
                geom = {"sup": sup, "deep": deep, "xs": xs_t, "xa": xa_t, "xb": xb_t}
                flags.append("true_borders" if had_geom else "true_borders_roi_x")
            else:
                flags.append("true_borders_mt_range")
    # fascicles
    cand = []
    if sup is not None and Fm is not None:
        if opts.relax:
            cand, dg_, dr_, rk = collect_relaxed(Fm, sup, deep, ppm, opts)
            if rk > 0:
                flags.append("relax_step=%d" % rk)
                dbg["relax_step"] = rk
        else:
            cand, dg_, dr_ = collect_candidates(Fm, sup, deep, ppm, opts, FL_RANGE_MM, PA_RANGE_DEG)
        dbg["n_drop_geom"] += dg_
        dbg["n_drop_range"] += dr_
        if opts.bridge and getattr(extract_segments, "last_bridged", 0):
            flags.append("bridge=%d" % extract_segments.last_bridged)
    dbg["n_cand"] = len(cand)
    sel = []
    n_consist_drop = 0
    if cand:
        xa, xb = geom["xa"], geom["xb"]
        half = max(1.0, 0.5 * (xb - xa))
        xc = 0.5 * (xa + xb)
        for e in cand:
            e["rank_key"] = abs(e["x_mid"] - xc) / half + (e["ext_frac"] if opts.fl_rank == "centre_ext" else 0.0)
        pool = cand
        if opts.min_depth > 0:
            deep_c = [e for e in cand if e["depth"] >= opts.min_depth]
            if len(deep_c) >= 3:
                pool = deep_c
            else:
                flags.append("depth_fb")
        if opts.fl_consist == "piece":
            keep = [e for e in pool if piece_ratio(e, sup, deep, ppm) <= opts.fl_consist_tau]
            if len(keep) >= 3:
                n_consist_drop = len(pool) - len(keep)
                pool = keep
                if n_consist_drop:
                    flags.append("consist_drop=%d" % n_consist_drop)
            else:
                flags.append("consist_fb")
        if opts.fl_central > 0:
            sel = sorted(pool, key=lambda e: central_key(e, xc))[:opts.fl_central]
        elif opts.fl_select == "all":
            sel = list(pool)
        elif opts.fl_select == "longest-visible":
            sel = sorted(pool, key=lambda e: -e["vis_px"])[:opts.n_fasc]
        else:
            sel = sorted(pool, key=lambda e: e["rank_key"])[:opts.n_fasc]
        for e in sel:
            e["used"] = 1
        if len(sel) < 3:
            flags.append("few_fasc")
        # a fascicle meeting a border outside the detected band extent relies on the straight continuation
        nx = sum(1 for e in sel if not (geom["sup"]["x0"] <= e["sup_pt"][0] <= geom["sup"]["x1"] and
                                          geom["deep"]["x0"] <= e["deep_pt"][0] <= geom["deep"]["x1"]))
        if nx:
            flags.append("fasc_on_extrap_border=%d" % nx)
    dbg["n_used"] = len(sel)
    if sel:
        fl_v, pa_v = [e["fl_mm"] for e in sel], [e["pa_deg"] for e in sel]
        if opts.hampel:
            seq = sorted(sel, key=lambda e: e["x_mid"])
            fl_v = list(hampel_filter([e["fl_mm"] for e in seq]))
            pa_v = list(hampel_filter([e["pa_deg"] for e in seq]))
            flags.append("hampel")
        if opts.wmed_pow is not None and opts.hampel:
            raise ValueError("audit40 rule W is not defined together with hampel")
        res["fl"] = _agg_w(fl_v, [e["vis_px"] for e in sel], opts)
        res["pa"] = _agg_w(pa_v, [e["vis_px"] for e in sel], opts)
        if opts.pa_mode == "insertion":
            xcen = 0.5 * (r - l)
            ins = sorted([e for e in cand if e["ins_gap"] <= opts.ins_frac], key=lambda e: abs(e["deep_pt"][0] - xcen))
            ins = ins[:max(1, opts.n_pa)]
            if ins:
                res["pa"] = _agg_w([e["pa_deg"] for e in ins], [e["vis_px"] for e in ins], opts)
                flags.append("pa_ins=%d" % len(ins))
                for e in ins:
                    e["pa_ins"] = 1
            else:
                flags.append("pa_ins_fb")
        dbg["fl_sd_mm"] = round(float(np.std([e["fl_mm"] for e in sel])), 3)
        dbg["pa_sd_deg"] = round(float(np.std([e["pa_deg"] for e in sel])), 3)
        dbg["fl_alt_mm"] = round(float(np.median([e["fl_mm"] for e in cand])), 3)
    tilt_out = None
    if opts.tilt != "off" and sel and sup is not None and Fm is not None and fasc_u8 is not None:
        tilt_out = tilt_apply(opts, sel, [e for e in cand if e.get("pa_ins")], sup, deep, fasc_u8, (l, t, r, b), ppm)
        if tilt_out["fl"] is not None:
            res["fl"] = tilt_out["fl"]
        if tilt_out["pa"] is not None:
            res["pa"] = tilt_out["pa"]
        flags.append("tilt_%s=fl%d%s_pa%d%s" % (opts.tilt, tilt_out["info"]["fl_ok"], "fb" if tilt_out["info"]["fl_fb"] else "", tilt_out["info"]["pa_ok"], "fb" if tilt_out["info"]["pa_fb"] else ""))
    if not sel and opts.pa_texture and sup is not None and Fm is not None:
        tx, coh = texture_estimate(Fm, sup, deep, geom, ppm, opts)
        if coh is not None:
            dbg["tex_coh"] = round(coh, 3)
        if tx is not None and PHYS_PA_DEG[0] <= tx["pa_deg"] <= PHYS_PA_DEG[1] and PHYS_FL_MM[0] <= tx["fl_mm"] <= PHYS_FL_MM[1]:
            res["pa"], res["fl"] = tx["pa_deg"], tx["fl_mm"]
            flags.append("pa_texture")
        elif coh is not None:
            flags.append("pa_texture_reject")
    chains_out, pa_chain = [], None
    if opts.chain and sup is not None and Fm is not None:
        segs_c, _dgc = extract_segments(Fm, sup, deep, ppm, opts)
        allc = [c for c in chain_fibres(segs_c, sup, deep, ppm, opts) if FL_RANGE_MM[0] <= c["fl_mm"] <= FL_RANGE_MM[1] and PA_RANGE_DEG[0] <= c["pa_chord"] <= PA_RANGE_DEG[1]]
        if allc:
            if opts.pick == "consensus":
                picks, pfb = pick_consensus(allc, opts.pick_n, geom["xa"], geom["xb"])
                if pfb:
                    flags.append("pick_fb_all")
            else:
                xa_c, xb_c = geom["xa"], geom["xb"]
                picks = sorted(allc, key=lambda c: abs(c["x_vis"] - 0.5 * (xa_c + xb_c)) / max(1.0, 0.5 * (xb_c - xa_c)))[:opts.n_fasc]
            med_fl = float(np.median([c["fl_mm"] for c in picks]))
            for c in allc:
                c["picked"] = int(any(c is q for q in picks))
            res["fl"] = _aggregate([c["fl_mm"] for c in picks], opts.agg)
            pa_chain = _aggregate([c["pa_chord"] for c in picks], opts.agg)
            mi = min(range(len(picks)), key=lambda i: abs(picks[i]["fl_mm"] - med_fl))
            picks[mi]["med"] = 1
            flags.append("chain=%d/%d_joined=%d" % (len(picks), len(allc), sum(c["n_pieces"] - 1 for c in picks)))
            chains_out = allc
        else:
            flags.append("chain_fb")
    mid_out = None
    if opts.pick == "middepth" and not opts.chain and sup is not None and cand:
        mpk, lvl = middepth_pick(cand, deep, opts.pick_n, geom["xa"], geom["xb"], opts)
        if mpk is None:
            flags.append("mid_fb")
            mid_out = {"level": 2, "picks": []}
        else:
            for e in mpk:
                e["mid_pick"] = 1
            mi = min(range(len(mpk)), key=lambda i: abs(mpk[i]["fl_mm"] - float(np.median([q["fl_mm"] for q in mpk]))))
            mpk[mi]["mid_med"] = 1
            res["fl"] = _aggregate([e["fl_mm"] for e in mpk], opts.agg)
            mid_out = {"level": lvl, "picks": mpk, "pa_mid": float(np.mean([e["mid_angle"] for e in mpk]))}
            flags.append("mid=%d_lvl%d" % (len(mpk), lvl))
    traces, tr_pa, tr_fl = [], [], []
    if opts.fibre_trace and sup is not None and Fm is not None:
        import curve as _curve          # lazy: 06j module, never imported with the default options
        Gc = None
        if opts.curve_img_w > 0:
            if img_u8 is not None and img_u8.ndim == 2 and img_u8.shape[0] >= b and img_u8.shape[1] >= r:
                Gc = img_u8[t:b, l:r].astype(np.float32)
            else:
                flags.append("curve_noimg")
        segs_t, _dgt = extract_segments(Fm, sup, deep, ppm, opts)
        traces, n_tdrop, _fld = _curve.trace_image(Fm, Gc, sup, deep, ppm, segs_t, opts, border_ys, local_tangent)
        dbg["n_trace"] = len(traces)
        flk = "fl_arc_mm" if opts.fl_mode == "arc" else "fl_chord_mm"
        pak = "pa_chord" if opts.pa_at == "chord" else "pa_ins"
        valid = [e for e in traces if PA_RANGE_DEG[0] <= e[pak] <= PA_RANGE_DEG[1] and FL_RANGE_MM[0] <= e[flk] <= FL_RANGE_MM[1]]
        dbg["n_trace_valid"] = len(valid)
        xa_, xb_ = geom["xa"], geom["xb"]
        half_, xc_ = max(1.0, 0.5 * (xb_ - xa_)), 0.5 * (xa_ + xb_)
        for e in valid:
            e["rank_key"] = abs(e["x_mid"] - xc_) / half_ + (e["ext_frac"] if opts.fl_rank == "centre_ext" else 0.0)
        if len(valid) < 3:
            flags.append("few_trace")
        if valid and (opts.pa_at != "lines" or opts.fl_mode != "lines"):
            if opts.pa_at != "lines":
                xcen_ = 0.5 * (r - l)
                pool_pa = [e for e in valid if e["ext_tan"] <= opts.curve_tan_ext_max and e["ins_gap"] <= opts.ins_frac]
                if not pool_pa:
                    flags.append("curve_ins_fb")
                    pool_pa = valid
                tr_pa = sorted(pool_pa, key=lambda e: abs(e["deep_pt"][0] - xcen_))[:max(1, opts.n_pa)]
                res["pa"] = _aggregate([e[pak] for e in tr_pa], opts.agg)
                dbg["tan_ext"] = round(float(np.mean([e["ext_tan"] for e in tr_pa])), 3)
                flags.append("curve_pa=%d" % len(tr_pa))
            if opts.fl_mode != "lines":
                pool_ = valid
                tr_fl = pool_ if opts.fl_select == "all" else sorted(pool_, key=lambda e: e["rank_key"])[:opts.n_fasc]
                res["fl"] = _aggregate([e[flk] for e in tr_fl], opts.agg)
                dbg["fl_arc_mm"] = round(float(np.median([e["fl_arc_mm"] for e in tr_fl])), 3)
                dbg["fl_chord_mm"] = round(float(np.median([e["fl_chord_mm"] for e in tr_fl])), 3)
                flags.append("curve_fl=%d" % len(tr_fl))
        elif opts.pa_at != "lines" or opts.fl_mode != "lines":
            flags.append("curve_fb")
        for e in tr_pa:
            e["used_pa"] = 1
        for e in tr_fl:
            e["used_fl"] = 1
    elif opts.fibre_trace:
        flags.append("curve_skip")
    mimic_out = None
    if opts.mimic == "full" and sup is not None and Fm is not None and ext_info_all.get("mimic_ok"):
        mlines, n_mc = mimic_lines(Fm, sup, deep, ppm, opts, A.shape[1])
        if mlines:
            res["fl"] = float(np.mean([m["fl_mm"] for m in mlines]))
            res["pa"] = float(np.mean([m["pa"] for m in mlines]))
            flags.append("mimic=%d/%d" % (len(mlines), n_mc))
            mimic_out = {"lines": mlines, "n_cand": n_mc}
        else:
            flags.append("mimic_fb")
            mimic_out = {"lines": [], "n_cand": n_mc}
    elif opts.mimic == "full":
        flags.append("mimic_fb")
    if opts.mimic == "full2" and sup is not None and Fm is not None and ext_info_all.get("mimic_ok"):
        mlines, n_mc = mimic2_lines(Fm, sup, deep, ppm, opts, A.shape[1])
        if mlines:
            res["fl"] = float(np.mean([m["fl_mm"] for m in mlines]))
            res["pa"] = float(np.mean([m["pa"] for m in mlines]))
            flags.append("mimic2=%d/%d" % (len(mlines), n_mc))
            mimic_out = {"lines": mlines, "n_cand": n_mc}
        else:
            flags.append("mimic2_fb")
            mimic_out = {"lines": [], "n_cand": n_mc}
    elif opts.mimic == "full2":
        flags.append("mimic2_fb")
    if opts.mimic == "full3" and sup is not None and Fm is not None and ext_info_all.get("mimic_ok"):
        mlines, n_mc = mimic3_lines(Fm, sup, deep, ppm, opts, A.shape[1])
        if mlines:
            res["fl"] = float(np.mean([m["fl_mm"] for m in mlines]))
            res["pa"] = float(np.mean([m["pa"] for m in mlines]))
            flags.append("mimic3=%d/%d" % (len(mlines), n_mc))
            mimic_out = {"lines": mlines, "n_cand": n_mc}
        else:
            flags.append("mimic3_fb")
            mimic_out = {"lines": [], "n_cand": n_mc}
    elif opts.mimic == "full3":
        flags.append("mimic3_fb")
    # fallback chain
    if res["mt"] is None:
        res["mt"] = fb["mt"]
        flags.append("fb_mt")
        dbg["fb_mt"] = 1
    if res["pa"] is None:
        res["pa"] = fb["pa"]
        flags.append("fb_pa")
        dbg["fb_pa"] = 1
    if res["fl"] is None:
        res["fl"] = min(FL_RANGE_MM[1], max(FL_RANGE_MM[0], PHYS_FL_RATIO * res["mt"] /
                                            math.sin(math.radians(max(res["pa"], 5.0)))))
        flags.append("fb_fl")
        dbg["fb_fl"] = 1
    for k, kk in (("pa", "pa"), ("fl", "fl"), ("mt", "mt")):
        if not math.isfinite(res[k]):
            res[k] = fb[kk]
            flags.append("nonfinite_" + k)
    dbg["mt_mm"], dbg["pa_deg"], dbg["fl_mm"] = round(res["mt"], 4), round(res["pa"], 4), round(res["fl"], 4)
    dbg["flags"] = ";".join(flags)
    dbg["ms"] = round(1000 * (time.perf_counter() - t_start), 1)
    out = {"pa": res["pa"], "fl": res["fl"], "mt": res["mt"], "flags": flags, "dbg": dbg, "fascs": cand}
    if opts.fibre_trace:
        out["traces"] = traces
    if tilt_out is not None:
        out["tilt"] = tilt_out["info"]
    if mid_out is not None:
        out["mid"] = mid_out
    if mimic_out is not None:
        out["mimic"] = mimic_out
    if opts.chain:
        out["pa_chain"] = pa_chain
        out["chains"] = chains_out
    if opts.local_out:
        mv, mm_ = local_mt(sel, sup, deep, ppm) if (sel and sup is not None) else (float("nan"), float("nan"))
        out["local"] = {"mt_vis": mv, "mt_mid": mm_, "n_sel": len(sel), "n_consist_drop": n_consist_drop}
    if want_geom:
        out["geom"] = geom
        if ext_info_all:
            out["ext_info"] = ext_info_all
        out["sel"] = sel
        out["roi"] = (l, t, r, b)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# 5. directory driver, CSV, overlays
# ---------------------------------------------------------------------------------------------------------------------
def _fmt(v):
    return "%.4f" % v


def read_ruler(path):
    rows = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            rows[r["image_id"]] = r
    return rows


def _stem(s):
    return os.path.splitext(s)[0]


def list_map_ids(maps_dir):
    """ids that have an apo and/or fasc map in maps_dir (filename minus _apo.png / _fasc.png)."""
    ids = set()
    for suf in ("_apo.png", "_fasc.png"):
        for p in glob.glob(os.path.join(maps_dir, "*" + suf)):
            ids.add(os.path.basename(p)[:-len(suf)])
    return sorted(ids)


def load_map(maps_dir, mid, kind):
    p = os.path.join(maps_dir, "%s_%s.png" % (mid, kind))
    if not os.path.exists(p):
        return None
    try:
        im = Image.open(p)
        if im.mode != "L":
            im = im.convert("L")
        return np.asarray(im)
    except Exception:       # noqa: BLE001 - unreadable map -> flagged fallback
        return None


def write_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=header, lineterminator="\n", extrasaction="ignore", restval="")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def load_image(images_dir, rid, mid):
    """gray uint8 raw image for an id (06j), or None. Tries <rid>, <mid> and stem + .tif/.tiff/.png/.jpg."""
    if not images_dir:
        return None
    for nm in (rid, mid, _stem(rid) + ".tif", _stem(mid) + ".tif", _stem(rid) + ".png", _stem(rid) + ".jpg"):
        p = os.path.join(images_dir, nm)
        if os.path.isfile(p):
            try:
                return np.asarray(Image.open(p).convert("L"))
            except Exception:       # noqa: BLE001 - unreadable image -> the image term is off (flag curve_noimg)
                return None
    return None


CSV_LOCAL = ["image_id", "mt_vis", "mt_mid", "n_sel", "n_consist_drop"]
CSV_TILT = ["image_id", "mode", "n_sel", "n_pa", "pa_src", "n_streams", "n_reached", "fl_ok", "pa_ok", "fl_fb", "pa_fb", "theta", "fb_share"]
CSV_TRACE = ["image_id", "idx", "used_pa", "used_fl", "x_mid", "deep_x", "fl_chord_mm", "fl_arc_mm", "pa_chord", "pa_ins",
             "ext_frac", "ext_tan", "rank_key"]
CSV_DEBUG_J = ["n_trace", "n_trace_valid", "tan_ext", "fl_arc_mm", "fl_chord_mm"]


def draw_overlay(path, apo, fasc, out, scale=1.0):
    g = out.get("geom") or {}
    h = w = None
    for a in (apo, fasc):
        if a is not None:
            h, w = a.shape
    if h is None:
        return
    rgb = np.zeros((h, w, 3), np.uint8)
    if fasc is not None:
        rgb[..., 0] = fasc
    if apo is not None:
        rgb[..., 1] = apo
    im = Image.fromarray(rgb)
    d = ImageDraw.Draw(im)
    l, t, r, b = out["roi"]
    d.rectangle([l, t, r - 1, b - 1], outline=(70, 70, 70))
    if g:
        for key, col in (("sup", (255, 255, 0)), ("deep", (0, 255, 255))):
            bd = g[key]
            xs = np.arange(0, r - l, 4.0)
            ys = border_ys(bd, xs)
            d.line([(l + x, t + y) for x, y in zip(xs, ys)], fill=col, width=1)
        for x in g["xs"]:
            ya, yb = G.border_y(g["sup"], x), G.border_y(g["deep"], x)
            d.line([(l + x, t + ya), (l + x, t + yb)], fill=(255, 0, 255), width=1)
        for e in out.get("sel", []):
            sp, dp = e["sup_pt"], e["deep_pt"]
            d.line([(l + sp[0], t + sp[1]), (l + dp[0], t + dp[1])], fill=(255, 255, 255), width=1)
    d.text((l + 4, t + 4), "PA %.2f FL %.1f MT %.2f %s" % (out["pa"], out["fl"], out["mt"], ";".join(out["flags"])[:90]),
           fill=(255, 255, 255))
    im.save(path)


def run_dir(maps_dir, ruler_csv, out_dir, opts, overlays=0, limit=None, log=print, images_dir=None):
    os.makedirs(out_dir, exist_ok=True)
    ruler = read_ruler(ruler_csv)
    by_stem = {_stem(k): k for k in ruler}
    ids = list_map_ids(maps_dir)
    if limit:
        ids = ids[:limit]
    pred, dbg_rows, fasc_rows, trace_rows, tilt_rows, local_rows = [], [], [], [], [], []
    t0 = time.perf_counter()
    for n, mid in enumerate(ids):
        rid = mid if mid in ruler else by_stem.get(_stem(mid))
        if rid is None:
            dbg_rows.append({"image_id": mid, "flags": "no_ruler"})
            log("WARN no ruler row for %s - skipped" % mid)
            continue
        rr = ruler[rid]
        apo, fasc = load_map(maps_dir, mid, "apo"), load_map(maps_dir, mid, "fasc")
        try:
            ppm = float(rr["px_per_mm"])
        except (TypeError, ValueError):
            ppm = None
        roi = (rr["roi_l"], rr["roi_t"], rr["roi_r"], rr["roi_b"])
        want = n < overlays
        img = load_image(images_dir, rid, mid) if (images_dir and ((opts.fibre_trace and opts.curve_img_w > 0) or opts.deep_edge != "as_is")) else None
        out = measure_image(apo, fasc, ppm, roi, rr["layout"], opts, want_geom=want, img_u8=img, iid=rid)
        pred.append({"image_id": rid, "pa_deg": _fmt(out["pa"]), "fl_mm": _fmt(out["fl"]), "mt_mm": _fmt(out["mt"])})
        d = dict(out["dbg"])
        d["image_id"] = rid
        dbg_rows.append(d)
        for k, e in enumerate(out["fascs"]):
            fasc_rows.append({"image_id": rid, "idx": k, "used": e.get("used", 0), "x_mid": round(e["x_mid"], 1),
                              "vis_px": round(e["vis_px"], 1), "fl_mm": _fmt(e["fl_mm"]), "pa_deg": _fmt(e["pa_deg"]),
                              "ext_frac": round(e["ext_frac"], 3), "rank_key": round(e.get("rank_key", -1), 3)})
        if opts.local_out:
            lo = dict(out["local"])
            lo["image_id"] = rid
            local_rows.append(lo)
        if opts.tilt != "off":
            ti = dict(out.get("tilt") or {"mode": opts.tilt, "n_sel": 0, "n_pa": 0, "fl_fb": 1, "pa_fb": 1, "fl_ok": 0, "pa_ok": 0})
            ti["image_id"] = rid
            tilt_rows.append(ti)
        for k, e in enumerate(out.get("traces", [])):
            trace_rows.append({"image_id": rid, "idx": k, "used_pa": e.get("used_pa", 0), "used_fl": e.get("used_fl", 0),
                               "x_mid": round(e["x_mid"], 1), "deep_x": round(e["deep_pt"][0], 1), "fl_chord_mm": _fmt(e["fl_chord_mm"]),
                               "fl_arc_mm": _fmt(e["fl_arc_mm"]), "pa_chord": _fmt(e["pa_chord"]), "pa_ins": _fmt(e["pa_ins"]),
                               "ext_frac": round(e["ext_frac"], 3), "ext_tan": round(e["ext_tan"], 3),
                               "rank_key": round(e.get("rank_key", -1), 3)})
        if want:
            os.makedirs(os.path.join(out_dir, "overlays"), exist_ok=True)
            draw_overlay(os.path.join(out_dir, "overlays", "%s.png" % _stem(rid)), apo, fasc, out)
        if (n + 1) % 50 == 0:
            log("measured %d/%d  elapsed %.1fs" % (n + 1, len(ids), time.perf_counter() - t0))
    write_csv(os.path.join(out_dir, "pred.csv"), CSV_PRED, pred)
    ext = opts.band_pick != "first" or opts.relax or opts.pa_texture
    hdr = CSV_DEBUG_EXT if ext else CSV_DEBUG
    if opts.fibre_trace:
        hdr = hdr + CSV_DEBUG_J
        write_csv(os.path.join(out_dir, "traces.csv"), CSV_TRACE, trace_rows)
    if opts.tilt != "off":
        write_csv(os.path.join(out_dir, "tilt.csv"), CSV_TILT, tilt_rows)
    if opts.local_out:
        write_csv(os.path.join(out_dir, "local.csv"), CSV_LOCAL, [{k: (("%.5f" % v) if isinstance(v, float) else v) for k, v in r.items()} for r in local_rows])
    write_csv(os.path.join(out_dir, "debug.csv"), hdr, dbg_rows)
    write_csv(os.path.join(out_dir, "fascicles.csv"), CSV_FASC, fasc_rows)
    log("done: %d images in %.1fs -> %s" % (len(pred), time.perf_counter() - t0, out_dir))
    return pred, dbg_rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--maps-dir", required=True)
    ap.add_argument("--ruler", default=DEFAULT_RULER)
    ap.add_argument("--out", default=None, help="default runs/measure/<UTC ts>")
    ap.add_argument("--thr", type=float, default=Opts.thr)
    ap.add_argument("--fthr", type=float, default=Opts.fthr)
    ap.add_argument("--mt-edge", choices=("inner", "center"), default=Opts.mt_edge)
    ap.add_argument("--mt-xs", default=",".join(str(v) for v in Opts.mt_xs),
                    help="comma list of fractions of the overlap span")
    ap.add_argument("--fl-select", choices=("central", "all", "longest-visible"), default=Opts.fl_select)
    ap.add_argument("--n-fasc", type=int, default=Opts.n_fasc)
    ap.add_argument("--min-depth", type=float, default=Opts.min_depth,
                    help="use only fascicle pieces below this relative depth (0 top .. 1 deep border) when >= 3 exist")
    ap.add_argument("--agg", choices=("median", "trimmed"), default=Opts.agg)
    ap.add_argument("--pa-tangent", choices=("local", "segment"), default=Opts.pa_tangent)
    ap.add_argument("--pa-frac", type=float, default=Opts.pa_frac)
    ap.add_argument("--tan-out", choices=("geom", "line", "end"), default=Opts.tan_out)
    ap.add_argument("--min-band-frac", type=float, default=Opts.min_band_frac)
    ap.add_argument("--min-vis-mm", type=float, default=Opts.min_vis_mm)
    ap.add_argument("--edge-method", choices=("mass", "cross"), default=Opts.edge_method)
    ap.add_argument("--band-pick", choices=("first", "fascicles"), default=Opts.band_pick,
                    help="3+ bands: first = top two (default); fascicles = adjacent pair with most fascicle-map mass (06c)")
    ap.add_argument("--relax", action="store_true", help="retry with relaxed fascicle filters inside physiology (06c)")
    ap.add_argument("--pa-texture", action="store_true", help="last resort: fibre angle from the fascicle-map structure tensor (06c)")
    ap.add_argument("--roi-clamp", action="store_true", help="clip the ROI to the image (negative roi_l etc.) (06c)")
    ap.add_argument("--pa-mode", choices=("fl_lines", "insertion"), default=Opts.pa_mode,
                    help="fl_lines = PA from the FL lines (default); insertion = host style, pieces ending near the deep border (06d)")
    ap.add_argument("--ins-frac", type=float, default=Opts.ins_frac)
    ap.add_argument("--n-pa", type=int, default=Opts.n_pa)
    ap.add_argument("--fl-rank", choices=("centre_ext", "centre"), default=Opts.fl_rank)
    ap.add_argument("--mt-ref", choices=("overlap", "image"), default=Opts.mt_ref)
    ap.add_argument("--hampel", action="store_true", help="Hampel filter (window 4, 1 MAD) on per-fascicle PA and FL (06d)")
    ap.add_argument("--bridge", action="store_true", help="longer fascicles: hysteresis + join collinear pieces (06f)")
    ap.add_argument("--bridge-lo", type=float, default=Opts.bridge_lo)
    ap.add_argument("--bridge-gap-mm", type=float, default=Opts.bridge_gap_mm)
    ap.add_argument("--bridge-ang", type=float, default=Opts.bridge_ang)
    ap.add_argument("--fibre-trace", action="store_true", help="trace whole curved fibres (curve.py, 06j)")
    ap.add_argument("--pa-at", choices=("lines", "insertion_tangent", "chord"), default=Opts.pa_at,
                    help="PA source with --fibre-trace: lines (old) | insertion_tangent | chord (06j)")
    ap.add_argument("--tan-len-mm", type=float, default=Opts.tan_len_mm)
    ap.add_argument("--fl-mode", choices=("lines", "chord", "arc"), default=Opts.fl_mode)
    ap.add_argument("--curve-img-w", type=float, default=Opts.curve_img_w)
    ap.add_argument("--curve-gap-mm", type=float, default=Opts.curve_gap_mm)
    ap.add_argument("--curve-tan-ext-max", type=float, default=Opts.curve_tan_ext_max)
    ap.add_argument("--deep-edge", choices=("as_is", "inner_strict"), default=Opts.deep_edge)
    ap.add_argument("--chain", action="store_true", help="v3: chain painted pieces across gaps (DL_Track curved style); FL = arc + end-tangent extensions")
    ap.add_argument("--pick", choices=("old", "consensus", "middepth"), default=Opts.pick, help="chain only: old ranking | consensus (central 60 pct, angles closest to the median); middepth (no chain): straight pieces in the middle third of the depth")
    ap.add_argument("--pick-n", type=int, default=Opts.pick_n)
    ap.add_argument("--fl-central", type=int, default=Opts.fl_central,
                    help="0 = off; N: FL from the N pieces whose visible centre is nearest the horizontal centre of the band")
    ap.add_argument("--ext-mode", choices=("off", "top", "blend", "edge", "par", "par_mt", "local"), default=Opts.ext_mode,
                    help="aponeurosis lines outside the picture: off (old) | par | par_mt | local (control)")
    ap.add_argument("--mimic", choices=("off", "borders", "full", "full2", "full3"), default=Opts.mimic, help="mimic NeuAge: off | borders (straight whole-line borders) | full (borders + exactly 3 curved lines)")
    ap.add_argument("--tilt", choices=("off", "geom", "stream", "stream_chord"), default=Opts.tilt, help="07d: fibre tilt for FL/PA: off | geom | stream | stream_chord")
    ap.add_argument("--fl-consist", choices=("off", "piece"), default=Opts.fl_consist, help="07h: drop FL candidates whose own FL*sinPA/thickness exceeds --fl-consist-tau")
    ap.add_argument("--fl-consist-tau", type=float, default=Opts.fl_consist_tau)
    ap.add_argument("--local-out", action="store_true", help="07h: also write local.csv (MT_local)")
    ap.add_argument("--apo-rescue", action="store_true", help="07i: retry a failed aponeurosis search (< 2 long bands) with a wider fragment merge (--apo-rescue-gap) before the layout fallback")
    ap.add_argument("--apo-rescue-gap", type=float, default=Opts.apo_rescue_gap)
    ap.add_argument("--images-dir", default=None, help="raw images (for the 06j orientation field / deep-edge check)")
    ap.add_argument("--overlays", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args(argv)
    opts = Opts(thr=a.thr, fthr=a.fthr, mt_edge=a.mt_edge, mt_xs=tuple(float(v) for v in a.mt_xs.split(",")),
                fl_select=a.fl_select, n_fasc=a.n_fasc, min_depth=a.min_depth, agg=a.agg, pa_tangent=a.pa_tangent, pa_frac=a.pa_frac, tan_out=a.tan_out,
                min_band_frac=a.min_band_frac, min_vis_mm=a.min_vis_mm, edge_method=a.edge_method,
                band_pick=a.band_pick, relax=a.relax, pa_texture=a.pa_texture, roi_clamp=a.roi_clamp,
                pa_mode=a.pa_mode, ins_frac=a.ins_frac, n_pa=a.n_pa, fl_rank=a.fl_rank, mt_ref=a.mt_ref, hampel=a.hampel,
                bridge=a.bridge, bridge_lo=a.bridge_lo, bridge_gap_mm=a.bridge_gap_mm, bridge_ang=a.bridge_ang,
                fibre_trace=a.fibre_trace, pa_at=a.pa_at, tan_len_mm=a.tan_len_mm, fl_mode=a.fl_mode, curve_img_w=a.curve_img_w,
                curve_gap_mm=a.curve_gap_mm, curve_tan_ext_max=a.curve_tan_ext_max, deep_edge=a.deep_edge, ext_mode=a.ext_mode, fl_central=a.fl_central, chain=a.chain, pick=a.pick, pick_n=a.pick_n, mimic=a.mimic, tilt=a.tilt,
                fl_consist=a.fl_consist, fl_consist_tau=a.fl_consist_tau, local_out=a.local_out, apo_rescue=a.apo_rescue, apo_rescue_gap=a.apo_rescue_gap)
    out = a.out or os.path.join(ROOT, "runs", "measure",
                                datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    print("BOOT %s" % datetime.datetime.now(datetime.timezone.utc).strftime("%H:%M:%S"), flush=True)
    print("options: " + json.dumps({k: getattr(opts, k) for k in dir(Opts) if not k.startswith("_") and
                                    not callable(getattr(Opts, k))}), flush=True)
    run_dir(a.maps_dir, a.ruler, out, opts, overlays=a.overlays, limit=a.limit, log=lambda m: print(m, flush=True),
            images_dir=a.images_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
