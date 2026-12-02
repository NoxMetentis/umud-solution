#!/usr/bin/env python3
"""UMUD ruler reader: pixels-per-mm from the printed mm scale of each ultrasound image.

Pure deterministic image processing (numpy, PIL, scipy optional). No ML.
See FAILURE_MODES.md for the failure modes each guard below answers.

Library:  analyze_array(arr, ext) -> dict record ; analyze_path(path) -> (record, thumb)
CLI:      python ruler.py --input DIR [--input DIR2 ...] --out ruler.csv [--split test] [--max-id-gap 1]

Status values:  ok | flagged | no_scale | unknown_layout.  Unknown layouts are never guessed.
"""
import argparse
import glob
import math
import os
import re
import sys

import numpy as np
from PIL import Image

CSV_COLUMNS = ["image_id", "split", "layout", "px_per_mm", "px_per_mm_ticks", "px_per_mm_span",
               "px_per_mm_width", "n_ticks", "tick_fit_resid_px", "roi_l", "roi_t", "roi_r", "roi_b",
               "video_group", "status", "note"]

# ---------------------------------------------------------------------------------------------
# Tolerances (identical to the leader-level goals; they are guards, not tuning knobs)
# ---------------------------------------------------------------------------------------------
READING_TOL = 0.003      # max relative disagreement between available readings
RESID_TOL_PX = 1.0       # status guard: max abs residual of tick centres around the fitted line. Ticks are drawn at
                         # integer screen pixels, so +-0.5..0.9 px jitter is inherent; 1.0 px on >=5 ticks keeps the
                         # slope error < 0.15 %. The (stricter) 0.5 px goal is evaluated separately by run_e2e.py.
GAP_TOL_PX = 1.5         # a tick gap may deviate this much from base spacing before we call a tick missing
MIN_TICKS = 5

# ---------------------------------------------------------------------------------------------
# Layout table. Keyed by exact (W, H, mode, ext). Anything else -> unknown_layout.
# Priors (width_mm / fixed_ppm) are SELF-CALIBRATED CONSISTENCY priors, not absolute truth:
#   width_mm : physical width of the picture area in mm. Measured from the 309 test images (mid-range of the
#              per-depth ROI_width_px / tick_px_per_mm; Siemens 57.36 mm vs nominal 57.5 in the AmbrosM notebook,
#              png 28.95 mm vs its loose 2.8..2.9 cm window). They catch a mis-scaled or 2x/5x-confused tick
#              reading, a missing/extra tick or a wrong depth setting inside a layout; they cannot prove the
#              absolute scale. Per-depth spread of the measured width is +-0.2 % (see run summary).
#   fixed_ppm: layouts with one fixed scale and no width prior (bottom-tick-only): ticks must match it.
# ---------------------------------------------------------------------------------------------
SIEMENS = dict(
    name="siemens_1200x800_tif_rticks", W=1200, H=800, mode="RGB", ext="tif", axis="v",
    core=(1148, 1155), wide=(1146, 1157), thr=50.0, tick_rows=None,
    rule="siemens", y_first=(85.5, 88.5), y_valid=(60.0, 780.0), n_range=(8, 16),
    ppm_range=(5.0, 20.0), bg="black", col_window=(100, 1140), rows=("ticks",), robust_cols=True,
    width_mm=57.36, fixed_ppm=None,
)
TELEMED_V = dict(
    name="telemed_1200x800_tif_lticks", W=1200, H=800, mode="RGB", ext="tif", axis="v",
    core=(66, 70), wide=None, thr=90.0, tick_rows=None,
    rule="fixed10", y_first=(41.0, 44.0), y_valid=(30.0, 790.0), n_range=(6, 6),
    ppm_range=(13.0, 17.0), bg="gray:85,160,300,700", col_window=(100, 1090), rows=("fixed", 43, 793), hstrip=(795, 798),
    width_mm=58.03, fixed_ppm=None,
)
TELEMED_V2 = dict(   # train-only layout (local fasc sample): same Telemed screen as TELEMED_V, ruler 22 px further right
    name="telemed_1200x800_tif_lticks_b", W=1200, H=800, mode="RGB", ext="tif", axis="v",
    core=(90, 93), wide=None, thr=90.0, tick_rows=None,
    rule="fixed10", y_first=(60.5, 65.5), y_valid=(45.0, 790.0), n_range=(6, 6),
    ppm_range=(13.0, 16.0), bg="gray:120,230,300,700", col_window=(115, 1040), rows=("fixed", 62, 790), hstrip=(792, 796),
    width_mm=50.18, fixed_ppm=None,   # provisional: from the 15 local train images only; re-derive from the kernel summary
)
PNG = dict(
    name="lumify_1200x800_png_lticks", W=1200, H=800, mode="RGB", ext="png", axis="v",
    core=(5, 8), wide=(5, 11), thr=50.0, tick_rows=None,
    rule="png", y_first=(116.5, 119.5), y_valid=(100.0, 760.0), n_range=(7, 11),
    ppm_range=(5.0, 25.0), bg="black", col_window=(100, 1100), rows=("ticks",),
    width_mm=28.95, fixed_ppm=None,
)
TELEMED_1088 = dict(
    name="telemed_1088x644_tif_lticks", W=1088, H=644, mode="RGB", ext="tif", axis="v",
    core=(1, 5), wide=None, thr=90.0, tick_rows=None,
    rule="fixed10", y_first=(124.0, 127.0), y_valid=(5.0, 638.0), n_range=(5, 5),
    ppm_range=(10.0, 15.0), bg="gray:20,120,200,600", col_window=(100, 1040), rows=("fixed", 0, 638), hstrip=(639, 642), hstrip_is_reading=True,
    width_mm=63.91, fixed_ppm=None,
)
BOTTOM_L853 = dict(
    name="bottomticks_L853_tif", sizes=[(1069, 853), (959, 853)], mode="L", ext="tif", axis="h",
    tick_rows=5, tick_value=170.0, tick_tol=1.5, rule="cm1", n_range=(6, 6),
    ppm_range=(15.0, 18.5), width_mm=None, fixed_ppm=16.675, roi_bottom_rows=5,
)
BOTTOM_SMALL = dict(
    name="bottomticks_small_tif", sizes=[(465, 513), (461, 513), (465, 512), (463, 513), (464, 513), (466, 513)],
    mode="RGB", ext="tif", axis="h", tick_rows=4, tick_value=168.0, tick_tol=1.5, rule="cm1",
    n_range=(6, 6), ppm_range=(6.5, 9.0), width_mm=None, fixed_ppm=7.757, roi_bottom_rows=5,
)
# (W, H, mode, ext) -> list of candidate layout specs
_CANDIDATES = {}


def _register(spec, sizes):
    for s in sizes:
        _CANDIDATES.setdefault((s[0], s[1], spec["mode"], spec["ext"]), []).append(spec)


for _sp in (SIEMENS, TELEMED_V, TELEMED_V2):
    _register(_sp, [(1200, 800)])
_register(PNG, [(1200, 800)])
_register(TELEMED_1088, [(1088, 644)])
for _sp in (BOTTOM_L853, BOTTOM_SMALL):
    _register(_sp, _sp["sizes"])

# ---------------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------------
def _runs(mask):
    """Runs of True in a 1D bool array -> list of (start, end_exclusive)."""
    m = np.asarray(mask, dtype=np.int8)
    d = np.diff(np.concatenate(([0], m, [0])))
    s = np.where(d == 1)[0]
    e = np.where(d == -1)[0]
    return list(zip(s.tolist(), e.tolist()))


def to_gray(arr):
    a = np.asarray(arr)
    if a.ndim == 3:
        return a[..., :3].astype(np.float32).mean(axis=2)
    return a.astype(np.float32)


def mode_of(arr):
    a = np.asarray(arr)
    return "RGB" if a.ndim == 3 else "L"


def fit_line(c):
    """Least-squares line c_i = a + b*i. Returns a, b, max abs residual, rms residual."""
    c = np.asarray(c, dtype=np.float64)
    i = np.arange(len(c), dtype=np.float64)
    b, a = np.polyfit(i, c, 1)
    r = c - (a + b * i)
    return float(a), float(b), float(np.abs(r).max()), float(math.sqrt((r ** 2).mean()))


# ---------------------------------------------------------------------------------------------
# Tick extraction
# ---------------------------------------------------------------------------------------------
def _aa_ticks(g, core, wide, thr, y_valid):
    """Anti-aliased ticks of a ruler running along axis 0 of g (rows). core = columns every tick covers,
    wide = columns only major ticks cover (or None). Returns (centres, is_major, problems); centres are
    intensity-weighted sub-pixel centroids in continuous pixel coordinates."""
    c0, c1 = core
    H = g.shape[0]
    core_min = g[:, c0:c1].min(axis=1)
    core_mean = g[:, c0:c1].mean(axis=1)
    wmin = None
    if wide is not None:
        w0, w1 = wide
        wmin = g[:, c1:w1].min(axis=1)
        if w0 < c0:
            wmin = np.minimum(wmin, g[:, w0:c0].min(axis=1))
    problems = []
    cen, major = [], []
    for s, e in _runs(core_min > thr):
        if e - s > 4:
            problems.append("run_len_%d_at_%d" % (e - s, s))
            continue
        lo, hi = max(s - 2, 0), min(e + 2, H)
        ref = np.concatenate((core_mean[max(s - 6, 0):max(s - 2, 0)], core_mean[min(e + 2, H):min(e + 6, H)]))
        bg = float(np.median(ref)) if len(ref) else 0.0
        w = np.clip(core_mean[lo:hi] - bg, 0, None).astype(np.float64)
        if w.sum() <= 0:
            continue
        yc = float((np.arange(lo, hi) * w).sum() / w.sum()) + 0.5  # +0.5: continuous pixel coords
        if not (y_valid[0] <= yc <= y_valid[1]):
            continue  # frame lines / text outside the ruler's extent
        cen.append(yc)
        major.append(bool(wmin is not None and (wmin[s:e] > thr).any()))
    return cen, major, problems


def vertical_ticks(g, spec):
    """Ticks on the vertical ruler of a layout. Returns (centres, is_major, problems)."""
    return _aa_ticks(g, spec["core"], spec["wide"], spec["thr"], spec["y_valid"])


def horizontal_aux_ppm(g, spec):
    """Secondary reading from the bottom tick row of layouts that have one (diagnostic only unless
    spec['hstrip_is_reading']). Ticks are assumed 10 mm apart. Returns (ppm, n_ticks, max_resid) or None."""
    hs = spec.get("hstrip")
    if hs is None:
        return None
    cen, _, _ = _aa_ticks(g.T, (hs[0], hs[1]), None, 100.0, (30.0, g.shape[1] - 30.0))
    if len(cen) < 5:
        return None
    a, b, rmax, _ = fit_line(cen)
    if np.abs(np.diff(cen) - b).max() > GAP_TOL_PX:
        return None
    return b / 10.0, len(cen), rmax


def find_border_row(g):
    """Row (among the last 4) that is an (almost) full-width bright line; the tick strip sits just above it."""
    H = g.shape[0]
    for y in range(H - 1, max(H - 5, 0), -1):
        if (g[y] > 100).mean() >= 0.95:
            return y
    return None


def bottom_ticks(g, spec):
    """Ticks on the bottom ruler (all of them exactly tick_value over tick_rows rows above the border row)."""
    border = find_border_row(g)
    problems = []
    if border is None:
        return [], [], ["no_border_row"], None
    n = spec["tick_rows"]
    strip = g[border - n:border, :]
    ok = (np.abs(strip - spec["tick_value"]) <= spec["tick_tol"]).all(axis=0)
    cen = []
    for s, e in _runs(ok):
        if e - s > 4:
            problems.append("run_len_%d_at_%d" % (e - s, s))
            continue
        cen.append((s + e) / 2.0)  # continuous pixel coords: pixels s..e-1 cover [s, e)
    return cen, [False] * len(cen), problems, border


# ---------------------------------------------------------------------------------------------
# ROI (picture area) with sub-pixel edge coverage
# ---------------------------------------------------------------------------------------------
def _edge_pos(act, lo, hi, ratio=0.25):
    """Sub-pixel [left, right) extent of the largest active run of 1D activity profile act within [lo, hi)."""
    seg = act[lo:hi]
    inside = seg[seg > 1.5]
    if len(inside) < 10:
        return None
    thr = max(1.5, ratio * float(np.median(inside)))
    runs = _runs(seg > thr)
    if not runs:
        return None
    merged = [list(runs[0])]
    for s, e in runs[1:]:
        if s - merged[-1][1] <= 3:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    s, e = max(merged, key=lambda r: r[1] - r[0])
    xl, xr = s + lo, e + lo - 1  # first and last active index
    if xr - xl < 20:
        return None
    n = len(act)
    il = float(np.mean(act[xl + 3:xl + 9]))
    ir = float(np.mean(act[xr - 8:xr - 2]))
    cl = np.clip(act[max(xl - 2, 0):xl + 3] / max(il, 1e-6), 0, 1)
    cr = np.clip(act[xr - 2:min(xr + 3, n)] / max(ir, 1e-6), 0, 1)
    left = (xl + 3) - float(cl.sum()) - (0 if xl - 2 >= 0 else 0)
    right = (xr - 2) + float(cr.sum())
    return left, right


def picture_roi(g, spec, ft, lt):
    """Returns (l, t, r, b) as continuous coords, or None. Columns: sub-pixel edge detection on the column activity
    profile of the picture rows. Rows: per-layout rule (see spec['rows'])."""
    H, W = g.shape
    bgspec = spec["bg"]
    if bgspec == "black":
        bg = 0.0
    else:
        x0, x1, y0, y1 = [int(v) for v in bgspec.split(":")[1].split(",")]
        bg = float(np.median(g[y0:y1, x0:x1]))
    r0 = int(ft + 0.35 * (lt - ft))
    r1 = int(ft + 0.85 * (lt - ft))
    dev = np.abs(g[r0:r1, :] - bg)
    # Siemens: menu text overlaps the picture's left edge in some rows -> robust 30th percentile over rows.
    # Other layouts: plain mean (dark pictures on a black surround would vanish under a percentile).
    act_c = np.percentile(dev, 30, axis=0) if spec.get("robust_cols") else dev.mean(axis=0)
    cw = spec["col_window"]
    ex = _edge_pos(act_c, cw[0], cw[1], 0.05 if bgspec == "black" else 0.25)
    if ex is None:
        return None
    left, right = ex
    rows = spec["rows"]
    if rows[0] == "fixed":
        return left, float(rows[1]), right, float(rows[2])
    if rows[0] == "ticks":          # picture spans first..last tick ...
        bt = float(lt)
        # ... unless the picture runs on below the last tick (one Lumify test image: depth 5.0 cm, screen cut at row 800,
        # ruler only drawn to 4 cm). Black surround below a normal picture has a row median of exactly 0.
        cl, cr = int(math.ceil(left)) + 5, int(math.floor(right)) - 5
        y, last = int(lt) + 2, None
        while y < H and float(np.median(np.abs(g[y, cl:cr] - bg))) > 3.0:
            last = y
            y += 1
        if last is not None and last - int(lt) >= 6:
            bt = float(last + 1)
        return left, float(ft), right, bt
    # rows == ("detect", pad_top, pad_bottom): sub-pixel row edges around the ticks (black surround only)
    ra = max(int(ft) - rows[1], 0)
    rb = min(int(lt) + rows[2] + 1, H)
    cl, cr = int(math.ceil(left)) + 10, int(math.floor(right)) - 10
    act_r = np.percentile(np.abs(g[:, cl:cr] - bg), 30, axis=1)
    ey = _edge_pos(act_r, ra, rb, 0.08)
    if ey is None:
        return None
    t, bt = ey
    if not (ft - 1.0 <= t <= ft + 6.0 and lt - 6.0 <= bt <= lt + 1.0):
        return None                  # picture rows do not match the ruler extent: do not guess
    return left, t, right, bt


# ---------------------------------------------------------------------------------------------
# Unit rules: how many mm does one tick step (and one major step) stand for
# ---------------------------------------------------------------------------------------------
def mm_per_index(spec, major, n):
    """Returns (mm per tick index, note) or (None, reason)."""
    rule = spec["rule"]
    if rule in ("fixed10", "cm1"):
        return 10.0, ""
    maj_idx = [i for i, m in enumerate(major) if m]
    if len(maj_idx) < 2 or maj_idx[0] != 0:
        return None, "major_pattern_missing"
    gaps = set(np.diff(maj_idx).tolist())
    if len(gaps) != 1:
        return None, "major_pattern_irregular"
    n_sub = gaps.pop()
    if rule == "siemens":
        if n_sub not in (2, 5):
            return None, "siemens_nsub_%d" % n_sub
        return 10.0 / n_sub, "nsub%d" % n_sub
    if rule == "png":
        if n_sub == 2:
            return 5.0, "nsub2"      # major 10 mm, minor 5 mm
        if n_sub == 5:
            return 10.0, "nsub5"     # major 50 mm, minor 10 mm
        return None, "png_nsub_%d" % n_sub
    return None, "unknown_rule"


def empty_record(image_id, layout, status, note):
    return dict(image_id=image_id, split="", layout=layout, px_per_mm="", px_per_mm_ticks="", px_per_mm_span="",
                px_per_mm_width="", n_ticks=0, tick_fit_resid_px="", roi_l="", roi_t="", roi_r="", roi_b="",
                video_group="", status=status, note=note)


def analyze_one(g, spec, flipped, image_id):
    """Run one candidate layout. Returns (record, thumb_roi_box, valid) ; valid = ticks plausibly present."""
    notes = []
    H, W = g.shape
    if spec["axis"] == "v":
        cen, major, problems = vertical_ticks(g, spec)
        border = None
    else:
        cen, major, problems, border = bottom_ticks(g, spec)
    n = len(cen)
    rec = empty_record(image_id, spec["name"] + ("_hflip" if flipped else ""), "no_scale", "")
    rec["n_ticks"] = n
    if n < MIN_TICKS:
        rec["note"] = "ticks_found=%d<%d %s" % (n, MIN_TICKS, ";".join(problems[:3]))
        return rec, None, "none"
    flags = list(problems)
    structural = True
    lo_n, hi_n = spec["n_range"]
    if not (lo_n <= n <= hi_n):
        flags.append("n_ticks_%d_not_in_%d..%d" % (n, lo_n, hi_n))
        structural = False
    if spec["axis"] == "v":
        yf = spec["y_first"]
        if not (yf[0] <= cen[0] <= yf[1]):
            flags.append("first_tick_%.2f_outside_%.1f..%.1f" % (cen[0], yf[0], yf[1]))
            structural = False
    unit, why = mm_per_index(spec, major, n)
    if unit is None:
        flags.append(why)
        unit = 10.0
    elif why:
        notes.append(why)
    a, b, rmax, rrms = fit_line(cen)
    gaps = np.diff(cen)
    base = b
    # F1c: every gap must be one base step (no missing or doubled ticks)
    if np.abs(gaps - base).max() > GAP_TOL_PX:
        flags.append("gap_dev_%.2fpx" % float(np.abs(gaps - base).max()))
    ppm_ticks = b / unit
    ppm_span = (cen[-1] - cen[0]) / ((n - 1) * unit)
    rec["px_per_mm_ticks"] = ppm_ticks
    rec["px_per_mm_span"] = ppm_span
    rec["tick_fit_resid_px"] = rmax
    if not (spec["ppm_range"][0] <= ppm_ticks <= spec["ppm_range"][1]):
        flags.append("ppm_%.3f_outside_%.1f..%.1f" % (ppm_ticks, *spec["ppm_range"]))
    readings = [ppm_ticks, ppm_span]
    # ROI
    box = None
    wid_px = None
    if spec["axis"] == "v":
        gg = g
        roi = picture_roi(gg, spec, cen[0], cen[-1])
        if roi is None:
            flags.append("roi_not_found")
        else:
            l, t, r, bt = roi
            box = (int(math.ceil(l - 1e-6)), int(math.ceil(t - 1e-6)), int(math.floor(r + 1e-6)), int(math.floor(bt + 1e-6)))
            if flipped:
                box = (W - box[2], box[1], W - box[0], box[3])
            wid_px = r - l
            if spec["rows"][0] == "ticks" and bt - cen[-1] > 3.0:
                notes.append("picture_extends_%dpx_below_last_tick" % int(round(bt - cen[-1])))
            hx = horizontal_aux_ppm(g, spec)
            if hx is not None:
                notes.append("horiz_ppm=%.4f(n%d,aspect_h/v=%.4f)" % (hx[0], hx[1], hx[0] / ppm_ticks))
                if spec.get("hstrip_is_reading"):
                    readings.append(hx[0])
            wmm = spec["width_mm"]
            if wmm is not None:
                ppm_w = wid_px / wmm
                rec["px_per_mm_width"] = ppm_w
                readings.append(ppm_w)
                if abs(ppm_w / ppm_ticks - 1) > READING_TOL:
                    flags.append("width_vs_ticks_%.3f%%" % (100 * (ppm_w / ppm_ticks - 1)))
    else:
        top_of_ticks = border - spec["roi_bottom_rows"]
        box = (0, 0, W, int(top_of_ticks))
        fx = spec["fixed_ppm"]
        if fx is not None and abs(ppm_ticks / fx - 1) > READING_TOL:
            flags.append("ticks_vs_fixed_prior_%.3f%%" % (100 * (ppm_ticks / fx - 1)))
        notes.append("bottom_ticks_assumed_1cm")
    # reading agreement (ticks vs span vs width)
    dis = (max(readings) - min(readings)) / np.mean(readings)
    if dis > READING_TOL:
        flags.append("reading_disagreement_%.3f%%" % (100 * dis))
    if rmax > RESID_TOL_PX:
        flags.append("tick_resid_%.2fpx" % rmax)
    rec["px_per_mm"] = ppm_ticks
    if box is not None:
        rec["roi_l"], rec["roi_t"], rec["roi_r"], rec["roi_b"] = box
    rec["status"] = "flagged" if flags else "ok"
    rec["note"] = ";".join(flags + notes + (["hflip"] if flipped else []))
    return rec, (cen, major, box, wid_px), ("strong" if structural else "weak")


def analyze_array(arr, ext, image_id="array"):
    """Analyze an image array. Returns (record, extras). extras = dict(cen, major, box, spec, flipped)."""
    g = to_gray(arr)
    H, W = g.shape
    mode = mode_of(arr)
    e = ext.lower().lstrip("."); e = {"tiff": "tif", "jpeg": "jpg"}.get(e, e)
    key = (W, H, mode, e)
    cands = _CANDIDATES.get(key)
    if not cands:
        rec = empty_record(image_id, "unknown", "unknown_layout", "size_%dx%d_%s_%s" % (W, H, mode, key[3]))
        return rec, None
    results, weak = [], []
    for spec in cands:
        orientations = [False, True] if spec["axis"] == "v" else [False]
        for flipped in orientations:
            gg = g[:, ::-1] if flipped else g
            rec, ex, kind = analyze_one(gg, spec, flipped, image_id)
            if kind == "strong":
                results.append((rec, ex, spec, flipped))
            elif kind == "weak":
                weak.append((rec, ex, spec, flipped))
    if len(results) == 0 and weak:
        # ticks exist but the structure is wrong for every candidate: never ok
        rec, ex, spec, flipped = max(weak, key=lambda r: r[0]["n_ticks"])
        rec["status"] = "flagged"
        return rec, dict(cen=ex[0], major=ex[1], box=ex[2], wid_px=ex[3], spec=spec, flipped=flipped)
    if len(results) == 0:
        rec = empty_record(image_id, cands[0]["name"], "no_scale", "no_ruler_found_in_any_candidate")
        return rec, None
    if len(results) > 1:
        names = [r[0]["layout"] for r in results]
        rec = empty_record(image_id, "ambiguous", "flagged", "ambiguous_layout:" + ",".join(names))
        return rec, None
    rec, ex, spec, flipped = results[0]
    extras = dict(cen=ex[0], major=ex[1], box=ex[2], wid_px=ex[3], spec=spec, flipped=flipped)
    return rec, extras


def thumb_of(arr, box, size=(96, 64)):
    g = to_gray(arr)
    if box is not None and box[2] - box[0] > 8 and box[3] - box[1] > 8:
        g = g[box[1]:box[3], box[0]:box[2]]
    im = Image.fromarray(np.clip(g, 0, 255).astype(np.uint8)).resize(size, Image.BILINEAR)
    return np.asarray(im, dtype=np.float32)


def analyze_path(path):
    ext = os.path.splitext(path)[1].lower().lstrip(".")
    with Image.open(path) as im:
        arr = np.asarray(im)
    image_id = os.path.basename(path)
    rec, extras = analyze_array(arr, ext, image_id)
    box = extras["box"] if extras else None
    th = thumb_of(arr, box)
    return rec, th, extras


# ---------------------------------------------------------------------------------------------
# Video groups: consecutive ids, same layout, near-identical scale, small mean abs diff of ROI thumbnails
# ---------------------------------------------------------------------------------------------
GROUP_DIFF_MAX = 12.0   # mean abs diff (0..255) of 96x64 ROI thumbnails; test set: same-clip neighbours <= 6.7, different clips >= 18.2


def _id_num(image_id):
    m = re.search(r"(\d+)(?=\.[A-Za-z0-9]+$)", image_id)
    return int(m.group(1)) if m else None


def neighbour_diffs(records, thumbs):
    """List of (i, i+1, id gap, mean abs diff or None) for neighbours in the sorted order."""
    out = []
    for i in range(len(records) - 1):
        a, b = records[i], records[i + 1]
        na, nb = _id_num(a["image_id"]), _id_num(b["image_id"])
        gap = (nb - na) if (na is not None and nb is not None) else None
        d = None
        if thumbs[i] is not None and thumbs[i + 1] is not None and thumbs[i].shape == thumbs[i + 1].shape:
            d = float(np.abs(thumbs[i] - thumbs[i + 1]).mean())
        out.append((i, i + 1, gap, d))
    return out


def assign_video_groups(records, thumbs, max_id_gap=1, diff_max=GROUP_DIFF_MAX, prefix="g"):
    """records sorted by image id. Fills rec['video_group'] in place. Returns list of group sizes."""
    gid = 0
    groups = []
    cur = 0
    for i, rec in enumerate(records):
        join = False
        if i > 0:
            p = records[i - 1]
            same_layout = p["layout"] == rec["layout"] and rec["status"] != "unknown_layout"
            na, nb = _id_num(p["image_id"]), _id_num(rec["image_id"])
            gap_ok = na is not None and nb is not None and 0 < nb - na <= max_id_gap
            d_ok = (thumbs[i] is not None and thumbs[i - 1] is not None and thumbs[i].shape == thumbs[i - 1].shape
                    and float(np.abs(thumbs[i] - thumbs[i - 1]).mean()) <= diff_max)
            join = bool(same_layout and gap_ok and d_ok)
        if not join:
            gid += 1
            groups.append(0)
        groups[-1] += 1
        rec["video_group"] = "%s%04d" % (prefix, gid)
    return groups


GROUP_CONTENT_MAX = 14.0   # content mode: neighbouring-frame steps <= 6.74 (test) / 9.8 (train video); unrelated images >= 18.17 (runs/rebuild/s1, audit s1)
GROUP_GUARD_SIZE = 5       # warn if a content group is larger than this ...
GROUP_GUARD_SPAN = 16.0    # ... or its widest pair is above this (possible chaining of two clips)
GROUP_SCALE_TOL = 0.002


def assign_video_groups_content(records, thumbs, diff_max=GROUP_CONTENT_MAX, prefix="g"):
    """Scene groups from picture content only (file names and order are ignored): single-link over all pairs with the same
    layout, same thumbnail shape, px/mm within GROUP_SCALE_TOL, and ROI-thumbnail mean abs diff <= diff_max.
    Group ids are numbered by first appearance in `records`. Fills rec['video_group']; returns list of group sizes."""
    n = len(records); par = list(range(n))
    def find(i):
        while par[i] != i:
            par[i] = par[par[i]]; i = par[i]
        return i
    def ppm(r):
        try: return float(r["px_per_mm"])
        except (TypeError, ValueError): return None
    for i in range(n):
        a = records[i]
        if thumbs[i] is None or a["status"] not in ("ok", "flagged") or ppm(a) is None: continue
        for j in range(i + 1, n):
            b = records[j]
            if thumbs[j] is None or b["status"] not in ("ok", "flagged") or b["layout"] != a["layout"] or thumbs[j].shape != thumbs[i].shape: continue
            pa, pb = ppm(a), ppm(b)
            if pb is None or abs(pa - pb) / pa > GROUP_SCALE_TOL: continue
            if float(np.abs(thumbs[i] - thumbs[j]).mean()) <= diff_max:
                par[find(j)] = find(i)
    name, sizes = {}, []
    for i, rec in enumerate(records):
        r = find(i)
        if r not in name:
            name[r] = "%s%04d" % (prefix, len(name) + 1); sizes.append(0)
        sizes[int(name[r][len(prefix):]) - 1] += 1
        rec["video_group"] = name[r]
    mem = {}
    for i, rec in enumerate(records): mem.setdefault(rec["video_group"], []).append(i)
    for g, ix in mem.items():
        span = max((float(np.abs(thumbs[a] - thumbs[b]).mean()) for k, a in enumerate(ix) for b in ix[k + 1:]), default=0.0)
        if len(ix) > GROUP_GUARD_SIZE or span > GROUP_GUARD_SPAN:
            print("WARNING content group %s: %d images, widest pair %.2f (guard %d / %.1f) - check before pooling" % (g, len(ix), span, GROUP_GUARD_SIZE, GROUP_GUARD_SPAN), flush=True)
            for i in ix: records[i]["note"] = (records[i].get("note", "") + ";" if records[i].get("note") else "") + "group_guard"
    return sizes


def check_group_scales(records):
    """F7c: inside a group px_per_mm must agree within READING_TOL; flag members otherwise. Returns list of bad groups."""
    by = {}
    for r in records:
        if r["px_per_mm"] != "":
            by.setdefault(r["video_group"], []).append(r)
    bad = []
    for g, rs in sorted(by.items()):
        vals = np.array([float(r["px_per_mm"]) for r in rs])
        spread = (vals.max() - vals.min()) / vals.mean()
        if spread > READING_TOL:
            bad.append((g, float(spread)))
            for r in rs:
                if r["status"] == "ok":
                    r["status"] = "flagged"
                r["note"] = (r["note"] + ";" if r["note"] else "") + "group_scale_spread_%.3f%%" % (100 * spread)
    return bad


# ---------------------------------------------------------------------------------------------
# Batch + CSV
# ---------------------------------------------------------------------------------------------
def list_images(dirs):
    paths = []
    for d in dirs:
        for p in glob.glob(os.path.join(d, "*")):
            if os.path.splitext(p)[1].lower() in (".tif", ".tiff", ".png", ".jpg", ".jpeg"):
                paths.append(p.replace("\\", "/"))
    paths.sort(key=lambda p: (os.path.basename(p)))
    return paths


def analyze_many(paths, split, max_id_gap=1, progress=None, group_mode="ids"):
    recs, thumbs, extras = [], [], []
    for k, p in enumerate(paths):
        try:
            rec, th, ex = analyze_path(p)
        except Exception as e:   # step 4 fallback (code/final only): unreadable / corrupt file -> no ruler, no group; the image keeps a row via build_final's safety net
            rec, th, ex = empty_record(os.path.basename(p), "unknown", "unreadable", "unreadable:%s" % type(e).__name__), None, None
        rec["split"] = split
        recs.append(rec)
        thumbs.append(th)
        extras.append(ex)
        if progress:
            progress(k + 1, len(paths))
    if group_mode == "content":
        groups = assign_video_groups_content(recs, thumbs)
    else:
        groups = assign_video_groups(recs, thumbs, max_id_gap=max_id_gap)
    bad = check_group_scales(recs)
    return recs, thumbs, extras, groups, bad


def analyze_train_splits(split_dirs, max_id_gap=2, progress=None):
    """split_dirs = [(split_name, directory), ...]. Splits are analysed separately (ids repeat across fasc/apo);
    video_group ids are prefixed with the split name. Shared by run_e2e.py and the Kaggle kernel."""
    out = []
    for sp, d in split_dirs:
        paths = list_images([d])
        recs, _, _, _, _ = analyze_many(paths, sp, max_id_gap=max_id_gap,
                                        progress=(lambda a, b, sp=sp: progress(sp, a, b)) if progress else None)
        for r in recs:
            r["video_group"] = sp + "_" + r["video_group"]
        out += recs
    return out


def write_csv(recs, path):
    with open(path, "w", newline="\n", encoding="utf-8") as f:
        f.write(",".join(CSV_COLUMNS) + "\n")
        for r in recs:
            row = []
            for c in CSV_COLUMNS:
                v = r[c]
                if isinstance(v, float):
                    v = "%.6f" % v if c != "tick_fit_resid_px" else "%.4f" % v
                v = str(v)
                if c == "note":
                    v = '"' + v.replace('"', "'") + '"' if ("," in v) else v
                row.append(v)
            f.write(",".join(row) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", action="append", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--max-id-gap", type=int, default=1)
    a = ap.parse_args(argv)
    paths = list_images(a.input)
    recs, _, _, groups, bad = analyze_many(paths, a.split, a.max_id_gap)
    write_csv(recs, a.out)
    from collections import Counter
    print("images", len(recs), dict(Counter(r["status"] for r in recs)))
    print("groups", len(groups), "bad_groups", bad)


if __name__ == "__main__":
    main()
