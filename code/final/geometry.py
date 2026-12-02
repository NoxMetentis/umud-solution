#!/usr/bin/env python3
"""geometry.py - the ONE place where clicks become MT / FL / PA (also reused later by the automatic pipeline).

Host protocol (notes/competition-facts.md; benchmark Readme: FIJI "3 straight lines", "3 segmented lines", "3 angles"):
  MT = mean of 3 VERTICAL straight lines upper->lower aponeurosis (left/middle/right), length = |dy|.
  FL = mean of 3 fascicles as FIJI SEGMENTED lines: length = sum of the segment lengths of the clicked polyline,
       continued straight to the superficial/deep aponeurosis ("extended manually if necessary").
       Since brief 02b the aponeuroses are two BORDER polylines drawn once per image (kinds BT = top/superficial,
       BB = bottom/deep; any number of clicks; beyond the clicked span each border continues straight along its end
       chord). Clicks closer than MERGE_PX to the previous kept click are merged; each fascicle end is extended along
       its END CHORD (chord over the last max(20 % of the traced length, 40 px) of arc), not along the last raw segment.
       LEGACY fascicles (created when no finished borders existed; they carry their own 2+2 aponeurosis clicks) are
       computed exactly as before: first/last segment continued to the 2-click aponeurosis lines.
       The straight-line alternative (TLS line through all clicks, extended to the aponeuroses) is kept as fl_line_mm.
       mt_from_borders_mm (vertical distance between the borders at the 3 MT x positions) is an extra column only.
  PA = mean of 3 FIJI angle-tool measurements: click 1 on the deep aponeurosis, click 2 = vertex at the fascicle
       insertion, click 3 along the fascicle; PA = angle between the two rays, reported acute (min(a, 180 - a)).
       Clicking PA is OPTIONAL since the PA-from-fascicles brief: pa_fl_deg is computed from the user's fascicle lines where
       they meet the deep border (pa_from_fl_deg). pa_deg = mean of the clicked PA when there are PA items, else pa_fl_deg.
Coordinates are image pixels (x right, y down), pixels are square, mm = px / px_per_mm.

Layers
  1. pure geometry   : fit_line, intersect, acute_angle_deg, eval_mt / eval_fl / eval_pa (numbers in, numbers out)
  2. event replay    : events (jsonl) -> effective ops -> items -> image result (status, means, warnings)
  3. measures table  : measure_row / build_measures / write_measures (deterministic, derived from clicks.jsonl alone)
  4. offline helpers : `python code/labeltool/geometry.py score|stats|regen --set NAME`

Event log (labels/<set>/clicks.jsonl, append only, one JSON object per line):
  {"seq","t","ts","sid","set","image_id","ev","ppm","scale_src", ...}
  ev = click {kind,x,y} | finish_fas {} | finish_border {kind} | undo {} | delete_item {item_id} | flag {unsure,skip,note}
Undo is itself an event (the log is never rewritten).
"""
import argparse
import bisect
import csv
import hashlib
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))

KINDS = ("MT", "FL", "PA")     # the measured kinds (3 each)
BORDER_KINDS = ("BT", "BB")    # top (superficial) and bottom (deep) aponeurosis of the top muscle, 1 each per image
ALL_KINDS = KINDS + BORDER_KINDS
N_ITEMS = 3                    # host protocol: exactly 3 of each
MAX_ITEMS = {"MT": 3, "FL": 3, "PA": 3, "BT": 1, "BB": 1}
MERGE_PX = 6.0                 # a click closer than this to the previous KEPT click is dropped (jitter / double click)
END_CHORD_FRAC = 0.20          # end direction = chord over max(20 % of the traced length, 40 px) of arc at that end
END_CHORD_MIN_PX = 40.0
EXT_MAX_PX = 1.0e5             # an end that does not meet its border within this distance is invalid
BORDER_MAX_SLOPE_DEG = 60.0
NEED_BORDERS_MSG = "draw the top and bottom borders first (key 4)"
VERT_TOL_PX = 0.5              # MT pair must be vertical within this
MIN_SEG_PX = 5.0               # shorter segments carry no direction information
MIN_FL_ANGLE_DEG = 2.0         # fascicle vs aponeurosis: below this the extension is meaningless (parallel)
MIN_PA_ANGLE_DEG = 1.0
PA_WARN = (3.0, 60.0)
MT_WARN_MM = (3.0, 80.0)
FL_WARN_MM = (15.0, 250.0)
FIT_RESID_WARN_PX = 4.0
EXTRAP_WARN_FRAC = 0.15        # clicked part of a fascicle < 15 % of its final length -> warning
END_EXT_WARN = 3.0             # an end segment continued > 3x its own length to an aponeurosis -> warning
IDLE_CAP_S = 120.0             # gaps longer than this are not counted as working time
UMUD_TOL = {"pa_deg": 6.0, "fl_mm": 12.0, "mt_mm": 3.0}
TARGETS = ("pa_deg", "fl_mm", "mt_mm")

# stages per kind: (name, number of clicks) ; None = open ended, closed by a finish_fas event
STAGES = {
    "MT": (("top", 1), ("bottom", 1)),
    "FL": (("fas", None), ("sup", 2), ("deep", 2)),    # LEGACY fascicle (own aponeurosis clicks)
    "PA": (("apo", 1), ("vertex", 1), ("fas", 1)),     # FIJI angle tool: arm point, vertex, arm point
    "BT": (("line", None),),
    "BB": (("line", None),),
}
STAGES_FL_BORDER = (("fas", None),)                    # fascicle measured against the image's border polylines


class GeometryError(ValueError):
    pass


# ---------------------------------------------------------------------------------------------------------------------
# 1. pure geometry
# ---------------------------------------------------------------------------------------------------------------------
def fit_line(pts):
    """Orthogonal (total least squares) line through >= 2 points.
    Returns dict(c=(cx,cy), d=(dx,dy) unit, resid=max perpendicular distance, extent=length spanned by the points)."""
    n = len(pts)
    if n < 2:
        raise GeometryError("need at least 2 points")
    cx = sum(p[0] for p in pts) / n
    cy = sum(p[1] for p in pts) / n
    sxx = sum((p[0] - cx) ** 2 for p in pts)
    syy = sum((p[1] - cy) ** 2 for p in pts)
    sxy = sum((p[0] - cx) * (p[1] - cy) for p in pts)
    if sxx + syy <= 0.0:
        raise GeometryError("all points identical")
    th = 0.5 * math.atan2(2.0 * sxy, sxx - syy)
    dx, dy = math.cos(th), math.sin(th)
    resid = max(abs(-dy * (p[0] - cx) + dx * (p[1] - cy)) for p in pts)
    ts = [(p[0] - cx) * dx + (p[1] - cy) * dy for p in pts]
    return {"c": (cx, cy), "d": (dx, dy), "resid": resid, "extent": max(ts) - min(ts)}


def cross(a, b):
    return a[0] * b[1] - a[1] * b[0]


def acute_angle_deg(d1, d2):
    """Acute angle between two undirected lines, in [0, 90] degrees (atan2 form: stable near 0 and 90)."""
    return math.degrees(math.atan2(abs(cross(d1, d2)), abs(d1[0] * d2[0] + d1[1] * d2[1])))


def intersect(l1, l2):
    """Intersection point of two infinite lines given as fit_line dicts (caller guarantees they are not parallel)."""
    p, d, q, e = l1["c"], l1["d"], l2["c"], l2["d"]
    den = cross(d, e)
    if den == 0.0:
        raise GeometryError("parallel lines")
    t = cross((q[0] - p[0], q[1] - p[1]), e) / den
    return (p[0] + t * d[0], p[1] + t * d[1])


def _dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _seg_line(pts, what):
    ln = fit_line(pts)
    if ln["extent"] < MIN_SEG_PX:
        raise GeometryError("%s segment shorter than %.0f px" % (what, MIN_SEG_PX))
    return ln


def eval_mt(top, bottom, ppm):
    """MT from one click pair. Returns (px, mm_or_None, warnings). Raises GeometryError when invalid."""
    dx = abs(bottom[0] - top[0])
    if dx > VERT_TOL_PX:
        raise GeometryError("MT line is not vertical (dx=%.2f px)" % dx)
    dy = bottom[1] - top[1]
    if dy < 1.0:
        raise GeometryError("MT: lower click must be BELOW the upper click")
    mm = dy / ppm if ppm else None
    warn = []
    if mm is not None and not (MT_WARN_MM[0] <= mm <= MT_WARN_MM[1]):
        warn.append("MT %.1f mm outside %g-%g mm" % (mm, MT_WARN_MM[0], MT_WARN_MM[1]))
    return dy, mm, warn


def _two_pt_line(a, b):
    return fit_line([a, b])


def eval_fl(fas_pts, sup_pts, deep_pts, ppm):
    """FL from fascicle clicks + superficial/deep aponeurosis segments (2 clicks each), as a FIJI segmented line:
    the clicked polyline, with its first segment continued straight to the superficial aponeurosis line and its last
    segment continued straight to the deep aponeurosis line (or trimmed back to it if a click lies beyond it).
    Returns (px, mm_or_None, warnings, geom); geom has sup_pt, deep_pt, path (the measured polyline) and the
    straight-line alternative line_px / line_mm (TLS line through all fascicle clicks, extended to both lines)."""
    fas = _seg_line(fas_pts, "fascicle")
    sup = _seg_line(sup_pts, "superficial aponeurosis")
    deep = _seg_line(deep_pts, "deep aponeurosis")
    for nm, ap in (("superficial", sup), ("deep", deep)):
        a = acute_angle_deg(fas["d"], ap["d"])
        if a < MIN_FL_ANGLE_DEG:
            raise GeometryError("fascicle is parallel to the %s aponeurosis (%.2f deg)" % (nm, a))
    ls = intersect(fas, sup)
    ld = intersect(fas, deep)
    if not ls[1] < ld[1]:
        raise GeometryError("superficial intersection is not above the deep one (check aponeurosis order)")
    line_px = _dist(ls, ld)
    # order the clicks from the superficial end to the deep end; they must run monotonically along the fascicle
    c, d = fas["c"], fas["d"]
    proj = lambda p: (p[0] - c[0]) * d[0] + (p[1] - c[1]) * d[1]   # noqa: E731
    sgn = 1.0 if proj(ld) > proj(ls) else -1.0
    pts = [tuple(p) for p in fas_pts]
    s = [sgn * proj(p) for p in pts]
    if all(b > a for a, b in zip(s, s[1:])):
        pass
    elif all(b < a for a, b in zip(s, s[1:])):
        pts.reverse()
    else:
        raise GeometryError("fascicle clicks are not in order along the fascicle (click from one end to the other)")
    for a, b in zip(pts, pts[1:]):
        if _dist(a, b) < MIN_SEG_PX:
            raise GeometryError("two fascicle clicks are closer than %.0f px (undo one)" % MIN_SEG_PX)
    if len(pts) == 2:
        ps, pd = ls, ld
    else:
        first, last = _two_pt_line(pts[0], pts[1]), _two_pt_line(pts[-2], pts[-1])
        for nm, sg, ap in (("superficial", first, sup), ("deep", last, deep)):
            a = acute_angle_deg(sg["d"], ap["d"])
            if a < MIN_FL_ANGLE_DEG:
                raise GeometryError("end of the fascicle is parallel to the %s aponeurosis (%.2f deg)" % (nm, a))
        ps, pd = intersect(first, sup), intersect(last, deep)
        if (ps[0] - pts[1][0]) * (pts[0][0] - pts[1][0]) + (ps[1] - pts[1][1]) * (pts[0][1] - pts[1][1]) <= 0:
            raise GeometryError("fascicle clicks cross the superficial aponeurosis (click inside the muscle)")
        if (pd[0] - pts[-2][0]) * (pts[-1][0] - pts[-2][0]) + (pd[1] - pts[-2][1]) * (pts[-1][1] - pts[-2][1]) <= 0:
            raise GeometryError("fascicle clicks cross the deep aponeurosis (click inside the muscle)")
        if not ps[1] < pd[1]:
            raise GeometryError("superficial end is not above the deep end (check aponeurosis order)")
    path = [list(ps)] + [list(p) for p in pts[1:-1]] + [list(pd)]
    px = sum(_dist(a, b) for a, b in zip(path, path[1:]))
    clicked = sum(_dist(a, b) for a, b in zip(pts, pts[1:]))
    warn = []
    if clicked < EXTRAP_WARN_FRAC * px:
        warn.append("fascicle heavily extrapolated (clicked %.0f%% of its length)" % (100.0 * clicked / px))
    if len(pts) > 2:
        for nm, ext, segl in (("superficial", _dist(ps, pts[1]), _dist(pts[0], pts[1])),
                              ("deep", _dist(pd, pts[-2]), _dist(pts[-1], pts[-2]))):
            if ext > END_EXT_WARN * segl:
                warn.append("short end segment stretched to the %s aponeurosis: put the end clicks further apart"
                            % nm)
    mm = px / ppm if ppm else None
    if mm is not None and not (FL_WARN_MM[0] <= mm <= FL_WARN_MM[1]):
        warn.append("FL %.1f mm outside %g-%g mm" % (mm, FL_WARN_MM[0], FL_WARN_MM[1]))
    geom = {"sup_pt": [ps[0], ps[1]], "deep_pt": [pd[0], pd[1]], "path": path, "line_px": line_px,
            "line_mm": line_px / ppm if ppm else None, "line_sup_pt": [ls[0], ls[1]], "line_deep_pt": [ld[0], ld[1]]}
    return px, mm, warn, geom


def eval_pa(apo_pt, vertex, fas_pt):
    """PA as FIJI's angle tool measures it: 3 clicks = a point on the deep aponeurosis, the VERTEX at the fascicle
    insertion, a point along the fascicle. Angle between the two rays (0-180, FIJI's raw value), reported acute.
    Returns (deg, warnings, geom)."""
    a = (apo_pt[0] - vertex[0], apo_pt[1] - vertex[1])
    f = (fas_pt[0] - vertex[0], fas_pt[1] - vertex[1])
    if math.hypot(*a) < MIN_SEG_PX:
        raise GeometryError("PA: aponeurosis click is closer than %.0f px to the insertion point" % MIN_SEG_PX)
    if math.hypot(*f) < MIN_SEG_PX:
        raise GeometryError("PA: fascicle click is closer than %.0f px to the insertion point" % MIN_SEG_PX)
    raw = math.degrees(math.atan2(abs(cross(a, f)), a[0] * f[0] + a[1] * f[1]))
    ang = min(raw, 180.0 - raw)
    if ang < MIN_PA_ANGLE_DEG:
        raise GeometryError("fascicle is parallel to the aponeurosis (%.2f deg)" % ang)
    warn = []
    if not (PA_WARN[0] <= ang <= PA_WARN[1]):
        warn.append("PA %.1f deg outside %g-%g deg" % (ang, PA_WARN[0], PA_WARN[1]))
    return ang, warn, {"raw_deg": raw}


# --- brief 02b: border polylines + polyline fascicles ----------------------------------------------------------------
def merge_close(pts, tol=MERGE_PX):
    """Drop every click closer than tol px to the previous KEPT click (jitter, double clicks)."""
    kept = []
    for p in pts:
        q = (float(p[0]), float(p[1]))
        if kept and _dist(q, kept[-1]) < tol:
            continue
        kept.append(q)
    return kept


def _cumlen(pts):
    cum = [0.0]
    for a, b in zip(pts, pts[1:]):
        cum.append(cum[-1] + _dist(a, b))
    return cum


def _point_at(pts, cum, s):
    """Point at arc length s (0 <= s <= total) along the polyline pts."""
    for i in range(1, len(pts)):
        if s <= cum[i] or i == len(pts) - 1:
            seg = cum[i] - cum[i - 1]
            u = 0.0 if seg <= 0 else min(1.0, max(0.0, (s - cum[i - 1]) / seg))
            a, b = pts[i - 1], pts[i]
            return (a[0] + u * (b[0] - a[0]), a[1] + u * (b[1] - a[1]))
    return pts[-1]


def _unit(v):
    n = math.hypot(v[0], v[1])
    if n <= 0:
        raise GeometryError("zero-length direction")
    return (v[0] / n, v[1] / n)


def end_chords(pts):
    """Robust end directions of a polyline: chord from the point at arc length l = max(END_CHORD_FRAC * L,
    END_CHORD_MIN_PX) (capped at L) to the end click. Returns (L, l, d_start, d_end); both unit vectors point OUT of
    the polyline (d_start away from the 2nd point, d_end away from the 2nd-to-last)."""
    cum = _cumlen(pts)
    L = cum[-1]
    lc = min(L, max(END_CHORD_FRAC * L, END_CHORD_MIN_PX))
    q0 = _point_at(pts, cum, lc)
    qn = _point_at(pts, cum, L - lc)
    d0 = _unit((pts[0][0] - q0[0], pts[0][1] - q0[1]))
    dn = _unit((pts[-1][0] - qn[0], pts[-1][1] - qn[1]))
    return L, lc, d0, dn


def eval_border(pts):
    """A border (aponeurosis) polyline: >= 2 clicks (after merging), monotone in x, no segment steeper than
    BORDER_MAX_SLOPE_DEG. Beyond its clicked span it continues straight along its end chords.
    Returns geom dict(pts (sorted by x), slope_l, slope_r, length_px, n_merged)."""
    kept = merge_close(pts)
    if len(kept) < 2:
        raise GeometryError("a border needs at least 2 clicks more than %.0f px apart" % MERGE_PX)
    if kept[-1][0] < kept[0][0]:
        kept.reverse()
    for a, b in zip(kept, kept[1:]):
        dx, dy = b[0] - a[0], b[1] - a[1]
        if dx <= 0:
            raise GeometryError("border clicks go back and forth: click along the band from one end to the other")
        if math.degrees(math.atan2(abs(dy), dx)) > BORDER_MAX_SLOPE_DEG:
            raise GeometryError("border is steeper than %.0f deg between two clicks (stray click?)" % BORDER_MAX_SLOPE_DEG)
    L, lc, d0, dn = end_chords(kept)
    return {"pts": [list(p) for p in kept], "slope_l": d0[1] / d0[0], "slope_r": dn[1] / dn[0], "length_px": L,
            "chord_px": lc, "n_merged": len(pts) - len(kept)}


def border_y(b, x):
    """y of the border at x (clicked polyline, straight end-chord extensions outside the clicked span)."""
    P = b["pts"]
    if x <= P[0][0]:
        return P[0][1] + b["slope_l"] * (x - P[0][0])
    if x >= P[-1][0]:
        return P[-1][1] + b["slope_r"] * (x - P[-1][0])
    lo, hi = 0, len(P) - 1
    while hi - lo > 1:
        m = (lo + hi) // 2
        if P[m][0] <= x:
            lo = m
        else:
            hi = m
    a, c = P[lo], P[hi]
    return a[1] + (c[1] - a[1]) * (x - a[0]) / (c[0] - a[0])


def border_slope(b, x):
    P = b["pts"]
    if x < P[0][0]:
        return b["slope_l"]
    if x > P[-1][0]:
        return b["slope_r"]
    for a, c in zip(P, P[1:]):
        if a[0] <= x <= c[0]:
            return (c[1] - a[1]) / (c[0] - a[0])
    return b["slope_r"]


def check_border_pair(top, bot):
    """The bottom border must be below the top border at every clicked x of either border."""
    for x in sorted(set(p[0] for p in top["pts"]) | set(p[0] for p in bot["pts"])):
        if border_y(bot, x) - border_y(top, x) < 1.0:
            raise GeometryError("the bottom border is not below the top border at x=%.0f (check which is which)" % x)


def _interior_pieces(path, top, bot):
    """Split the polyline `path` into pieces where the point is inside the muscle (below top border, above bottom
    border). Exact: along a path segment both side functions are piecewise linear in t with breakpoints at the border
    vertex x positions. Returns (cum, comps) with comps = [[s_start, s_end], ...] (arc length along path)."""
    cum = _cumlen(path)
    bx = sorted(set(p[0] for p in top["pts"]) | set(p[0] for p in bot["pts"]))

    def sides(p):
        return p[1] - border_y(top, p[0]), p[1] - border_y(bot, p[0])

    comps = []
    for j in range(len(path) - 1):
        A, B = path[j], path[j + 1]
        seg = cum[j + 1] - cum[j]
        if seg <= 0:
            continue
        ts = {0.0, 1.0}
        if B[0] != A[0]:
            for x in bx:
                t = (x - A[0]) / (B[0] - A[0])
                if 0.0 < t < 1.0:
                    ts.add(t)
        ts = sorted(ts)
        pt = lambda t: (A[0] + t * (B[0] - A[0]), A[1] + t * (B[1] - A[1]))   # noqa: E731
        vals = [sides(pt(t)) for t in ts]
        cuts = []
        for (t0, v0), (t1, v1) in zip(zip(ts, vals), zip(ts[1:], vals[1:])):
            cuts.append(t0)
            zs = []
            for k in (0, 1):
                if (v0[k] < 0 < v1[k]) or (v0[k] > 0 > v1[k]):
                    zs.append(t0 + (t1 - t0) * v0[k] / (v0[k] - v1[k]))
            cuts += sorted(zs)
        cuts.append(1.0)
        for u0, u1 in zip(cuts, cuts[1:]):
            if u1 <= u0:
                continue
            st, sb = sides(pt(0.5 * (u0 + u1)))
            if st > 0 and sb < 0:
                s0, s1 = cum[j] + u0 * seg, cum[j] + u1 * seg
                if comps and abs(comps[-1][1] - s0) <= 1e-9 * max(1.0, s0):
                    comps[-1][1] = s1
                else:
                    comps.append([s0, s1])
    return cum, comps


def _dir_at(path, cum, s):
    for i in range(1, len(path)):
        if s <= cum[i] or i == len(path) - 1:
            return _unit((path[i][0] - path[i - 1][0], path[i][1] - path[i - 1][1]))


def _sub_path(path, cum, a, b):
    out = [list(_point_at(path, cum, a))]
    for i in range(1, len(path) - 1):
        if a < cum[i] < b:
            out.append([path[i][0], path[i][1]])
    out.append(list(_point_at(path, cum, b)))
    return out


def eval_fl_border(fas_pts, top, bot, ppm):
    """FL of a polyline fascicle against the two border polylines (FIJI segmented line + manual linear extension):
    merged clicks, ordered superficial -> deep, each end extended straight along its END CHORD until it meets the top
    (superficial end) / bottom (deep end) border; a click beyond a border is trimmed back to it. The measured part is
    the ONE stretch of the extended path that lies inside the muscle and overlaps the clicked part.
    Returns (px, mm_or_None, warnings, geom) like eval_fl (geom adds kept, n_merged, ext_sup_px, ext_deep_px)."""
    kept = merge_close(fas_pts)
    if len(kept) < 2:
        raise GeometryError("fascicle clicks are all within %.0f px of each other: click along the fascicle" % MERGE_PX)
    ln = fit_line(kept)
    c, d = ln["c"], ln["d"]
    s = [(p[0] - c[0]) * d[0] + (p[1] - c[1]) * d[1] for p in kept]
    if not (all(q > p for p, q in zip(s, s[1:])) or all(q < p for p, q in zip(s, s[1:]))):
        raise GeometryError("fascicle clicks are not in order along the fascicle (click from one end to the other)")

    def depth(p):
        yt, yb = border_y(top, p[0]), border_y(bot, p[0])
        return (p[1] - yt) / (yb - yt) if yb - yt > 0 else p[1] - yt
    if depth(kept[0]) > depth(kept[-1]):
        kept.reverse()
    L, lc, d0, dn = end_chords(kept)
    path = [(kept[0][0] + EXT_MAX_PX * d0[0], kept[0][1] + EXT_MAX_PX * d0[1])] + kept + \
           [(kept[-1][0] + EXT_MAX_PX * dn[0], kept[-1][1] + EXT_MAX_PX * dn[1])]
    cum, comps = _interior_pieces(path, top, bot)
    t0, t1 = cum[1], cum[-2]                                  # the clicked part of the path
    ov = [cp for cp in comps if cp[1] > t0 + 1e-9 and cp[0] < t1 - 1e-9]
    if not ov:
        raise GeometryError("the fascicle clicks are not between the top and bottom borders")
    if len(ov) > 1:
        raise GeometryError("the fascicle crosses a border between its clicks (check the clicks and the borders)")
    a, b = ov[0]
    if a <= 1e-6 * EXT_MAX_PX:
        raise GeometryError("the superficial end of the fascicle never meets the top border (parallel?)")
    if b >= cum[-1] - 1e-6 * EXT_MAX_PX:
        raise GeometryError("the deep end of the fascicle never meets the bottom border (parallel?)")
    pa, pb = _point_at(path, cum, a), _point_at(path, cum, b)
    da = abs(pa[1] - border_y(top, pa[0])), abs(pa[1] - border_y(bot, pa[0]))
    db = abs(pb[1] - border_y(top, pb[0])), abs(pb[1] - border_y(bot, pb[0]))
    if not (da[0] < da[1] and db[1] < db[0]):
        raise GeometryError("the fascicle meets the borders in the wrong order (check which border is top)")
    for nm, p, s_, bd in (("superficial", pa, a, top), ("deep", pb, b, bot)):
        ang = acute_angle_deg(_dir_at(path, cum, s_), _unit((1.0, border_slope(bd, p[0]))))
        if ang < MIN_FL_ANGLE_DEG:
            raise GeometryError("the %s end of the fascicle is parallel to the %s border (%.2f deg)"
                                % (nm, "top" if bd is top else "bottom", ang))
    px = b - a
    clicked = min(b, t1) - max(a, t0)
    warn = []
    if clicked < EXTRAP_WARN_FRAC * px:
        warn.append("fascicle heavily extrapolated (clicked %.0f%% of its length)" % (100.0 * clicked / px))
    mm = px / ppm if ppm else None
    if mm is not None and not (FL_WARN_MM[0] <= mm <= FL_WARN_MM[1]):
        warn.append("FL %.1f mm outside %g-%g mm" % (mm, FL_WARN_MM[0], FL_WARN_MM[1]))
    # straight alternative: TLS line through the kept clicks, extended both ways to the borders
    line_px, lsp, ldp = None, None, None
    lpath = [(c[0] - EXT_MAX_PX * d[0], c[1] - EXT_MAX_PX * d[1]), (c[0] + EXT_MAX_PX * d[0], c[1] + EXT_MAX_PX * d[1])]
    lcum, lcomps = _interior_pieces(lpath, top, bot)
    lov = [cp for cp in lcomps if cp[1] > EXT_MAX_PX + min(s) + 1e-9 and cp[0] < EXT_MAX_PX + max(s) - 1e-9]
    if len(lov) == 1 and lov[0][0] > 1e-6 * EXT_MAX_PX and lov[0][1] < lcum[-1] - 1e-6 * EXT_MAX_PX:
        line_px = lov[0][1] - lov[0][0]
        e0, e1 = _point_at(lpath, lcum, lov[0][0]), _point_at(lpath, lcum, lov[0][1])
        lsp, ldp = (e0, e1) if e0[1] - border_y(top, e0[0]) < e1[1] - border_y(top, e1[0]) else (e1, e0)
    geom = {"style": "border", "sup_pt": [pa[0], pa[1]], "deep_pt": [pb[0], pb[1]], "path": _sub_path(path, cum, a, b),
            "line_px": line_px, "line_mm": (line_px / ppm if (ppm and line_px is not None) else None),
            "line_sup_pt": list(lsp) if lsp else None, "line_deep_pt": list(ldp) if ldp else None,
            "kept": [list(p) for p in kept], "n_merged": len(fas_pts) - len(kept),
            "ext_sup_px": max(0.0, t0 - a), "ext_deep_px": max(0.0, b - t1), "chord_px": lc}
    return px, mm, warn, geom


def pa_from_fl_deg(fl_geom, bb_pts):
    """Pennation angle of ONE border-style fascicle: acute angle between the fibre direction at its deep end and the tangent
    of the deep (bottom) border there. fl_geom = geom of a valid border-style FL item (deep_pt, sup_pt, kept); bb_pts = the
    valid BB item's geom['pts']. Fibre direction = (2nd nearest) - (nearest) of the kept clicks to deep_pt (a single kept
    click: that click and sup_pt). Tangent = the BB segment i -> i+1 with i = clamp(bisect_left(xs, deep_x) - 1, 0, n - 2)
    (points sorted by x). Returns degrees in [0, 90], or None when a direction has zero length."""
    d = fl_geom["deep_pt"]
    near = sorted(fl_geom["kept"], key=lambda q: (q[0] - d[0]) ** 2 + (q[1] - d[1]) ** 2)
    a = near[0]
    b = near[1] if len(near) > 1 else fl_geom["sup_pt"]
    u = (b[0] - a[0], b[1] - a[1])
    pts = sorted(tuple(p) for p in bb_pts)
    xs = [p[0] for p in pts]
    i = max(0, min(len(pts) - 2, bisect.bisect_left(xs, d[0]) - 1))
    v = (pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1])
    if math.hypot(*u) <= 0.0 or math.hypot(*v) <= 0.0:
        return None
    ang = math.degrees(math.atan2(abs(cross(u, v)), u[0] * v[0] + u[1] * v[1]))
    return min(ang, 180.0 - ang)


def clean_ppm(ppm):
    """px per mm as float, or None if missing / non-finite / non-positive."""
    try:
        v = float(ppm)
    except (TypeError, ValueError):
        return None
    return v if (math.isfinite(v) and v > 0) else None


# ---------------------------------------------------------------------------------------------------------------------
# 2. event replay
# ---------------------------------------------------------------------------------------------------------------------
STACK_EVENTS = ("click", "finish_fas", "finish_border", "delete_item")


def item_stages(item):
    if item["kind"] == "FL" and item.get("style") == "border":
        return STAGES_FL_BORDER
    return STAGES[item["kind"]]


def next_stage(item):
    for name, n in item_stages(item):
        if n is None:
            if name not in item["closed"]:
                return name
        elif len(item["pts"][name]) < n:
            return name
    return None


def borders_ready(state):
    """Both border items exist and are finished (their validity is judged at evaluation time)."""
    return all(any(next_stage(it) is None for it in live_items(state, k)) for k in BORDER_KINDS)


def new_state():
    return {"items": [], "next_id": 0}


def live_items(state, kind=None):
    return [it for it in state["items"] if not it["deleted"] and (kind is None or it["kind"] == kind)]


def open_item(state, kind):
    for it in reversed(live_items(state, kind)):
        if next_stage(it) is not None:
            return it
    return None


def apply_op(state, op):
    """Apply one stack event to the state. Raises GeometryError (never silently ignores)."""
    ev = op.get("ev")
    if ev == "click":
        kind = op.get("kind")
        if kind not in ALL_KINDS:
            raise GeometryError("unknown kind %r" % (kind,))
        try:
            x, y = float(op["x"]), float(op["y"])
        except (KeyError, TypeError, ValueError):
            raise GeometryError("click needs numeric x,y")
        if not (math.isfinite(x) and math.isfinite(y)):
            raise GeometryError("click coordinates not finite")
        it = open_item(state, kind)
        if it is None:
            if len(live_items(state, kind)) >= MAX_ITEMS[kind]:
                if kind in BORDER_KINDS:
                    raise GeometryError("the %s border is already drawn - delete it first to redo it"
                                        % ("top" if kind == "BT" else "bottom"))
                raise GeometryError("already %d %s items - delete one first" % (N_ITEMS, kind))
            # a fascicle started while both borders are finished is measured against them; otherwise LEGACY
            style = ("border" if borders_ready(state) else "legacy") if kind == "FL" else None
            it = {"id": state["next_id"], "kind": kind, "style": style, "closed": [], "deleted": False}
            it["pts"] = {name: [] for name, _ in item_stages(it)}
            state["next_id"] += 1
            state["items"].append(it)
        stage = next_stage(it)
        if kind == "MT" and stage == "bottom":
            x1 = it["pts"]["top"][0][0]
            if abs(x - x1) > VERT_TOL_PX:
                raise GeometryError("MT line must be vertical: x of the 2nd click must equal the 1st (dx=%.2f px)"
                                    % abs(x - x1))
        it["pts"][stage].append([x, y])
    elif ev == "finish_fas":
        it = open_item(state, "FL")
        if it is None or next_stage(it) != "fas":
            raise GeometryError("no fascicle being drawn")
        if len(it["pts"]["fas"]) < 2:
            raise GeometryError("a fascicle needs at least 2 clicks")
        it["closed"].append("fas")
    elif ev == "finish_border":
        kind = op.get("kind")
        if kind not in BORDER_KINDS:
            raise GeometryError("finish_border needs kind BT or BB")
        it = open_item(state, kind)
        if it is None:
            raise GeometryError("no border being drawn")
        if len(it["pts"]["line"]) < 2:
            raise GeometryError("a border needs at least 2 clicks")
        it["closed"].append("line")
    elif ev == "delete_item":
        tid = op.get("item_id")
        for it in state["items"]:
            if it["id"] == tid and not it["deleted"]:
                it["deleted"] = True
                break
        else:
            raise GeometryError("no such item %r" % (tid,))
    else:
        raise GeometryError("not a stack event: %r" % (ev,))


def fold(ops, extra=None):
    """Build state from effective ops (+ optionally one more op). Strict: raises on a bad op."""
    st = new_state()
    for op in ops:
        apply_op(st, op)
    if extra is not None:
        apply_op(st, extra)
    return st


def fold_lenient(ops):
    """Same as fold but skips (and counts) ops that cannot be applied - used when reading a log we did not just validate."""
    st = new_state()
    bad = 0
    for op in ops:
        try:
            apply_op(st, op)
        except GeometryError:
            bad += 1
    return st, bad


def replay_image(events):
    """Events of ONE image (file order) -> dict(ops, flags, ppm, scale_src, times, first_ts, last_ts, n_events)."""
    ops, flags, ppm, src, times = [], {"unsure": False, "skip": False, "note": ""}, None, None, []
    first_ts = last_ts = None
    for e in events:
        ev = e.get("ev")
        if "ppm" in e:
            ppm = e["ppm"]
            src = e.get("scale_src", src)
        if e.get("ts"):
            first_ts = first_ts or e["ts"]
            last_ts = e["ts"]
        if ev in STACK_EVENTS:
            ops.append(e)
            times.append(float(e.get("t", 0.0)))
        elif ev == "undo":
            if ops:
                ops.pop()
            times.append(float(e.get("t", 0.0)))
        elif ev == "flag":
            flags = {"unsure": bool(e.get("unsure")), "skip": bool(e.get("skip")),
                     "note": str(e.get("note", ""))[:500]}
    return {"ops": ops, "flags": flags, "ppm": clean_ppm(ppm), "scale_src": src, "times": times,
            "first_ts": first_ts, "last_ts": last_ts, "n_events": len(events)}


def active_seconds(times):
    ts = sorted(times)
    return sum(b - a for a, b in zip(ts, ts[1:]) if b - a <= IDLE_CAP_S)


def eval_item(item, ppm, borders=None):
    """Evaluate one item. Returns dict(id, kind, complete, valid, value, unit, reason, warnings, geom).
    borders = (top_geom, bottom_geom) of the image's valid finished borders, or None."""
    kind = item["kind"]
    out = {"id": item["id"], "kind": kind, "complete": next_stage(item) is None, "valid": False, "value": None,
           "unit": {"MT": "mm", "FL": "mm", "PA": "deg", "BT": "", "BB": ""}[kind], "reason": "", "warnings": [],
           "geom": {}, "needs_scale": False, "style": item.get("style"), "pa_fl_deg": None}
    if not out["complete"]:
        return out
    pts = item["pts"]
    try:
        if kind == "MT":
            px, mm, warn = eval_mt(pts["top"][0], pts["bottom"][0], ppm)
            out["geom"] = {"line": [pts["top"][0], [pts["top"][0][0], pts["bottom"][0][1]]]}
            out["value"], out["warnings"] = mm, warn
        elif kind in BORDER_KINDS:
            out["geom"] = eval_border(pts["line"])
        elif kind == "FL" and item.get("style") == "border":
            if borders is None:
                raise GeometryError(NEED_BORDERS_MSG)
            px, mm, warn, geom = eval_fl_border(pts["fas"], borders[0], borders[1], ppm)
            out["geom"], out["value"], out["warnings"] = geom, mm, warn
        elif kind == "FL":
            px, mm, warn, geom = eval_fl(pts["fas"], pts["sup"], pts["deep"], ppm)
            out["geom"], out["value"], out["warnings"] = geom, mm, warn
        else:
            ang, warn, geom = eval_pa(pts["apo"][0], pts["vertex"][0], pts["fas"][0])
            out["value"], out["warnings"], out["geom"] = ang, warn, geom
    except GeometryError as ex:
        out["reason"] = str(ex)
        return out
    out["valid"] = True
    out["needs_scale"] = kind in ("MT", "FL") and out["value"] is None
    return out


def _mean(v):
    return sum(v) / len(v) if v else None


def compute_image(state, ppm, flags):
    """Image-level result. status in {todo, skipped, no_scale, invalid, incomplete, valid}; numbers only when valid."""
    ppm = clean_ppm(ppm)
    items = live_items(state)
    # borders first: every border-style fascicle is measured against the CURRENT valid finished borders
    bev = {}
    for it in items:
        if it["kind"] in BORDER_KINDS:
            bev[it["id"]] = eval_item(it, ppm)
    bt = [bev[it["id"]] for it in items if it["kind"] == "BT" and bev[it["id"]]["valid"]]
    bb = [bev[it["id"]] for it in items if it["kind"] == "BB" and bev[it["id"]]["valid"]]
    borders = None
    if bt and bb:
        try:
            check_border_pair(bt[0]["geom"], bb[0]["geom"])
            borders = (bt[0]["geom"], bb[0]["geom"])
        except GeometryError as ex:
            bb[0]["valid"], bb[0]["reason"] = False, str(ex)
    ev = [bev[it["id"]] if it["id"] in bev else eval_item(it, ppm, borders) for it in items]
    if borders is not None:         # PA from the fascicles: per valid border-style FL item, against the valid deep border
        for e in ev:
            if e["kind"] == "FL" and e["valid"] and e.get("style") == "border":
                e["pa_fl_deg"] = pa_from_fl_deg(e["geom"], borders[1]["pts"])
    per = {k: [e for e in ev if e["kind"] == k] for k in ALL_KINDS}
    counts = {k: sum(1 for e in per[k] if e["complete"]) for k in ALL_KINDS}
    reasons = []
    for e in ev:
        if e["complete"] and not e["valid"]:
            reasons.append("%s #%d: %s" % (e["kind"], e["id"], e["reason"]))
    pa_fl_vals = [e["pa_fl_deg"] for e in per["FL"] if e["valid"] and e["pa_fl_deg"] is not None]
    pa_clicked = len(per["PA"]) > 0                      # clicking PA is optional: 0 PA items is fine, 1-2 is not
    pa_fl_ok = len(pa_fl_vals) == N_ITEMS                # the angle can be computed from all 3 fascicles
    mt_clicked = len(per["MT"]) > 0                      # clicking MT is optional too: 0 MT items -> MT from the borders
    for k in KINDS:
        if k == "MT" and not mt_clicked:
            continue
        if k == "PA" and not pa_clicked:
            if not pa_fl_ok and counts["FL"] == N_ITEMS and all(e["valid"] for e in per["FL"]):
                reasons.append("PA: no angle from the fascicles (draw them against the borders, or click 3 PA)")
            continue
        if counts[k] < N_ITEMS:
            reasons.append("%s: %d of %d" % (k, counts[k], N_ITEMS))
        if any(not e["complete"] for e in per[k]):
            reasons.append("%s: one item unfinished" % k)
    for k in BORDER_KINDS:
        if any(not e["complete"] for e in per[k]):
            reasons.append("%s border unfinished (press Enter)" % ("top" if k == "BT" else "bottom"))
    if flags.get("skip"):
        status = "skipped"
    elif not items and not flags.get("unsure") and not flags.get("note"):
        status = "todo"
    elif ppm is None:
        status = "no_scale"
        reasons.insert(0, "no scale for this image")
    elif any(e["complete"] and not e["valid"] for e in ev):
        status = "invalid"
    elif any(counts[k] != N_ITEMS or any(not e["complete"] for e in per[k]) for k in KINDS
               if (k != "PA" or pa_clicked) and (k != "MT" or mt_clicked)) or \
            (not pa_clicked and not pa_fl_ok) or (not mt_clicked and borders is None) or \
            any(not e["complete"] for k in BORDER_KINDS for e in per[k]):
        status = "incomplete"
    else:
        status = "valid"
    vals = {k: [e["value"] for e in per[k] if e["valid"] and e["value"] is not None] for k in KINDS}
    fl_line = [e["geom"]["line_mm"] for e in per["FL"] if e["valid"] and e["geom"].get("line_mm") is not None]
    mt_b = []
    if borders is not None and ppm:
        for e in per["MT"]:
            if e["valid"]:
                x = e["geom"]["line"][0][0]
                mt_b.append((border_y(borders[1], x) - border_y(borders[0], x)) / ppm)
    mt_auto = []                                         # no MT clicked: thickness at 25/50/75 % of the border overlap
    if not mt_clicked and borders is not None and ppm:
        x0 = max(borders[0]["pts"][0][0], borders[1]["pts"][0][0])
        x1 = min(borders[0]["pts"][-1][0], borders[1]["pts"][-1][0])
        for f in (0.25, 0.5, 0.75):
            x = x0 + f * (x1 - x0)
            mt_auto.append((border_y(borders[1], x) - border_y(borders[0], x)) / ppm)
    pa_fl = _mean(pa_fl_vals)
    partial = {"mt_mm": _mean(vals["MT"]) if mt_clicked else _mean(mt_auto),"fl_mm": _mean(vals["FL"]),
               "pa_deg": _mean(vals["PA"]) if pa_clicked else pa_fl,
               "fl_line_mm": _mean(fl_line), "mt_from_borders_mm": _mean(mt_b), "pa_fl_deg": pa_fl}
    final = dict(partial) if status == "valid" else {k: None for k in partial}
    warnings = []
    for e in ev:
        for w in e["warnings"]:
            warnings.append("%s #%d: %s" % (e["kind"], e["id"], w))
    if status == "valid" and mt_clicked:
        xs = sorted(e["geom"]["line"][0][0] for e in per["MT"])
        w_span = xs[-1] - xs[0]
        if w_span < 20.0:
            warnings.append("MT lines are not spread left/middle/right (x range %.0f px)" % w_span)
    return {"status": status, "reasons": reasons if status != "valid" else [], "warnings": warnings,
            "counts": counts, "items": ev, "partial": partial, "values": final, "borders_ok": borders is not None}


# ---------------------------------------------------------------------------------------------------------------------
# 3. measures table (derived data)
# ---------------------------------------------------------------------------------------------------------------------
MEASURE_COLUMNS = (["image_id", "status", "mt_mm", "fl_mm", "pa_deg"] +
                   ["mt_%d" % i for i in (1, 2, 3)] + ["fl_%d" % i for i in (1, 2, 3)] +
                   ["pa_%d" % i for i in (1, 2, 3)] + ["fl_line_mm", "mt_from_borders_mm"] +
                   ["px_per_mm", "scale_src", "unsure", "skipped", "note", "warnings", "active_s", "n_events",
                    "first_ts", "last_ts", "pa_fl_deg"])


def _f4(v):
    return "" if v is None or not math.isfinite(v) else "%.4f" % v


def image_result(events):
    """Events of one image -> (replay dict, state, result). Lenient fold (log may be hand-edited)."""
    rp = replay_image(events)
    state, bad = fold_lenient(rp["ops"])
    res = compute_image(state, rp["ppm"], rp["flags"])
    if bad:
        res["warnings"].append("%d unusable event(s) skipped" % bad)
    return rp, state, res


def measure_row(image_id, events):
    rp, state, res = image_result(events)
    per = {k: [e for e in res["items"] if e["kind"] == k] for k in KINDS}
    row = {"image_id": image_id, "status": res["status"],
           "mt_mm": _f4(res["values"]["mt_mm"]), "fl_mm": _f4(res["values"]["fl_mm"]),
           "pa_deg": _f4(res["values"]["pa_deg"]), "fl_line_mm": _f4(res["values"]["fl_line_mm"]),
           "mt_from_borders_mm": _f4(res["values"]["mt_from_borders_mm"]),
           "pa_fl_deg": _f4(res["values"]["pa_fl_deg"])}
    for k, pre in (("MT", "mt"), ("FL", "fl"), ("PA", "pa")):
        for i in range(3):
            v = ""
            if res["status"] == "valid" and i < len(per[k]):
                v = _f4(per[k][i]["value"])
            row["%s_%d" % (pre, i + 1)] = v
    row.update({"px_per_mm": "" if rp["ppm"] is None else repr(rp["ppm"]), "scale_src": rp["scale_src"] or "",
                "unsure": int(rp["flags"]["unsure"]), "skipped": int(rp["flags"]["skip"]),
                "note": " ".join(rp["flags"]["note"].split()),
                "warnings": " | ".join(res["reasons"] + res["warnings"]),
                "active_s": "%.1f" % active_seconds(rp["times"]), "n_events": rp["n_events"],
                "first_ts": rp["first_ts"] or "", "last_ts": rp["last_ts"] or ""})
    return row


def group_by_image(events):
    g = {}
    for e in events:
        iid = e.get("image_id")
        if iid:
            g.setdefault(iid, []).append(e)
    return g


def build_measures(events):
    g = group_by_image(events)
    return [measure_row(iid, g[iid]) for iid in sorted(g)]


def measures_bytes(rows):
    import io
    buf = io.StringIO(newline="")
    w = csv.DictWriter(buf, fieldnames=MEASURE_COLUMNS, lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow(r)
    return buf.getvalue().encode("utf-8")


def write_measures(rows, path):
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(measures_bytes(rows))
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def load_events(path):
    """Read a clicks.jsonl. Returns (events, n_bad_lines). Unparseable lines are skipped and counted, never fatal."""
    events, bad = [], 0
    if not os.path.exists(path):
        return events, bad
    with open(path, "rb") as f:
        data = f.read()
    for raw in data.split(b"\n"):
        if not raw.strip():
            continue
        try:
            obj = json.loads(raw.decode("utf-8"))
            if not isinstance(obj, dict):
                raise ValueError("not an object")
            events.append(obj)
        except (ValueError, UnicodeDecodeError):
            bad += 1
    return events, bad


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


# ---------------------------------------------------------------------------------------------------------------------
# 4. scoring and stats helpers
# ---------------------------------------------------------------------------------------------------------------------
EXPERT_DIR = os.path.join(ROOT, "data", "external", "umud_expert", "benchmark_dataset_architecture_v0.1.0")
EXPERT_XLSX = os.path.join(EXPERT_DIR, "Results_benchmark_architecture_v0.1.0.xlsx")
RATERS = ["R%d" % i for i in range(1, 8)]


def _expert_rows(path):
    import openpyxl
    wb = openpyxl.load_workbook(path, data_only=True, read_only=True)
    ws = wb["Manual_architecture"] if "Manual_architecture" in wb.sheetnames else wb[wb.sheetnames[0]]
    rows = list(ws.iter_rows(values_only=True))
    wb.close()
    head = list(rows[0])
    return [dict(zip(head, r)) for r in rows[1:] if r[0] is not None]


def read_expert_scales(path=EXPERT_XLSX):
    """ONLY ImageID + Scale_pixel_per_cm (what prep.py needs). Never touches the rater columns."""
    return {str(r["ImageID"]): float(r["Scale_pixel_per_cm"]) for r in _expert_rows(path)}


def read_expert_xlsx(path=EXPERT_XLSX):
    """Offline scoring only. -> {image_id: {"scale_px_per_cm": float, "R1": {mt_mm, fl_mm, pa_deg} or None, ...,
    "SMA": ..., "DLTrack": ...}}. A rater who did not measure an image (R5 skipped 18-35) is None."""
    out = {}
    for rec in _expert_rows(path):
        d = {"scale_px_per_cm": float(rec["Scale_pixel_per_cm"])}
        for who in RATERS + ["SMA", "DLTrack"]:
            vals = [rec[who + "_MT"], rec[who + "_FL"], rec[who + "_PA"]]
            d[who] = None if any(v is None for v in vals) else {"mt_mm": float(vals[0]), "fl_mm": float(vals[1]),
                                                                  "pa_deg": float(vals[2])}
        out[str(rec["ImageID"])] = d
    return out


def umud_score(pred, ref):
    """pred, ref: lists of {pa_deg, fl_mm, mt_mm} aligned. -> dict(score, per_target{t:{mae,bias,norm}}, n)"""
    per = {}
    for t in TARGETS:
        diffs = [p[t] - r[t] for p, r in zip(pred, ref)]
        n = len(diffs)
        mae = sum(abs(x) for x in diffs) / n
        per[t] = {"mae": mae, "bias": sum(diffs) / n, "norm": mae / UMUD_TOL[t]}
    return {"score": sum(per[t]["norm"] for t in TARGETS) / len(TARGETS), "per_target": per, "n": len(pred)}


def mean_of(recs):
    recs = [r for r in recs if r is not None]
    return {t: sum(r[t] for r in recs) / len(recs) for t in TARGETS}


def expert_reference_table(ex):
    """Each rater vs the mean of the other raters who measured that image (over the images that rater measured),
    and SMA / DL_Track vs the mean of all raters available per image."""
    ids = sorted(ex)
    rows = []
    for k in RATERS:
        use = [i for i in ids if ex[i][k] is not None]
        others = [r for r in RATERS if r != k]
        s = umud_score([ex[i][k] for i in use], [mean_of([ex[i][o] for o in others]) for i in use])
        rows.append((k, s))
    extra = []
    for w in ("DLTrack", "SMA"):
        use = [i for i in ids if ex[i][w] is not None]
        extra.append((w, umud_score([ex[i][w] for i in use], [mean_of([ex[i][r] for r in RATERS]) for i in use])))
    return rows, extra


def valid_values(rows):
    out = {}
    for r in rows:
        if r["status"] == "valid":
            out[r["image_id"]] = {"mt_mm": float(r["mt_mm"]), "fl_mm": float(r["fl_mm"]), "pa_deg": float(r["pa_deg"]),
                                  "fl_line_mm": float(r["fl_line_mm"]) if r.get("fl_line_mm") else None}
    return out


def _fmt_line(name, s):
    pt = s["per_target"]
    return ("%-9s score %.3f | MT mae %.2f mm bias %+.2f (%.3f) | FL mae %.2f mm bias %+.2f (%.3f) | "
            "PA mae %.2f deg bias %+.2f (%.3f)" % (
                name, s["score"], pt["mt_mm"]["mae"], pt["mt_mm"]["bias"], pt["mt_mm"]["norm"],
                pt["fl_mm"]["mae"], pt["fl_mm"]["bias"], pt["fl_mm"]["norm"],
                pt["pa_deg"]["mae"], pt["pa_deg"]["bias"], pt["pa_deg"]["norm"]))


SCORE_EXCLUDE_FILE = "score_exclude.txt"


def read_score_exclude(path):
    """Image ids (one per line, '#' comments) that must not count in this set's score (e.g. tutorial images whose
    expert values the user has seen)."""
    if not os.path.exists(path):
        return set()
    with open(path, encoding="utf-8") as f:
        return {ln.strip() for ln in f if ln.strip() and not ln.lstrip().startswith("#")}


def cmd_score(args):
    labels_root = os.path.abspath(args.labels_root)
    ev, bad = load_events(os.path.join(labels_root, args.set, "clicks.jsonl"))
    mine = valid_values(build_measures(ev))
    print("set %s: %d valid images (%d bad log lines)" % (args.set, len(mine), bad))
    excl = read_score_exclude(os.path.join(labels_root, args.set, SCORE_EXCLUDE_FILE))
    if excl:
        dropped = sorted(set(mine) & excl)
        mine = {k: v for k, v in mine.items() if k not in excl}
        print("excluded from this score (%s): %d listed, %d of them valid here: %s"
              % (SCORE_EXCLUDE_FILE, len(excl), len(dropped), ",".join(dropped) or "-"))
    result = {}
    if args.vs:
        ev2, _ = load_events(os.path.join(labels_root, args.vs, "clicks.jsonl"))
        ref = valid_values(build_measures(ev2))
        ids = sorted(set(mine) & set(ref))
        if not ids:
            print("no images measured in both sets")
            return 1
        s = umud_score([mine[i] for i in ids], [ref[i] for i in ids])
        print(_fmt_line("self-vs-self", s))
        print("n=%d images (retest goal: score <= 0.12) -> %s" % (len(ids), "PASS" if s["score"] <= 0.12 else "FAIL"))
        return 0
    ex = read_expert_xlsx(args.xlsx)
    rows, extra = expert_reference_table(ex)
    print("\nREFERENCE: each expert vs mean of the other experts on the images that expert measured "
          "(R5 only rated im_01-17); median single expert = %.3f" % sorted(s2["score"] for _, s2 in rows)[len(rows) // 2])
    for k, s2 in rows:
        print(_fmt_line(k, s2) + "  n=%d" % s2["n"])
    for k, s2 in extra:
        print(_fmt_line(k + "*", s2) + "  n=%d  (*vs mean of all raters)" % s2["n"])
    ids = sorted(set(mine) & set(ex))
    if not ids:
        print("\nnone of your valid images (after exclusions) are expert images yet")
        return 1
    ref = [mean_of([ex[i][r] for r in RATERS]) for i in ids]   # mean over the raters that measured the image
    s = umud_score([mine[i] for i in ids], ref)
    print("\nYOU vs expert mean (n=%d images; scale: 'norm' = MAE / tolerance, score = mean of the three norms)" % len(ids))
    print(_fmt_line("you", s))
    pt = s["per_target"]
    checks = [("overall <= 0.26", s["score"] <= 0.26), ("MT <= 0.20", pt["mt_mm"]["norm"] <= 0.20),
              ("FL <= 0.45", pt["fl_mm"]["norm"] <= 0.45), ("PA <= 0.25", pt["pa_deg"]["norm"] <= 0.25)]
    for n, ok in checks:
        print("  goal %-16s %s" % (n, "PASS" if ok else "FAIL"))
    alt_ids = [i for i in ids if mine[i]["fl_line_mm"] is not None]
    if alt_ids:
        alt = umud_score([dict(mine[i], fl_mm=mine[i]["fl_line_mm"]) for i in alt_ids],
                         [mean_of([ex[i][r] for r in RATERS]) for i in alt_ids])
        print("  (alternative FL definition, straight line through all fascicle clicks: FL mae %.2f mm bias %+.2f, "
              "score would be %.3f on n=%d)" % (alt["per_target"]["fl_mm"]["mae"], alt["per_target"]["fl_mm"]["bias"],
                                                 alt["score"], len(alt_ids)))
    missing = sorted(set(ex) - set(mine))
    if missing:
        print("  not (validly) measured yet: %d images" % len(missing))
    return 0


def cmd_regen(args):
    labels_root = os.path.abspath(args.labels_root)
    src = os.path.join(labels_root, args.set, "clicks.jsonl")
    ev, bad = load_events(src)
    out = args.out or os.path.join(labels_root, args.set, "measures.csv")
    write_measures(build_measures(ev), out)
    print("regenerated %s from %d events (%d bad lines skipped) sha256=%s" % (out, len(ev), bad, sha256_file(out)))
    return 0


def cmd_stats(args):
    labels_root = os.path.abspath(args.labels_root)
    ev, bad = load_events(os.path.join(labels_root, args.set, "clicks.jsonl"))
    rows = build_measures(ev)
    from collections import Counter
    c = Counter(r["status"] for r in rows)
    print("set %s: %d images with events, status %s, %d bad lines" % (args.set, len(rows), dict(c), bad))
    secs = sorted(float(r["active_s"]) for r in rows if r["status"] == "valid")
    if secs:
        med = secs[len(secs) // 2]
        p90 = secs[min(len(secs) - 1, int(0.9 * len(secs)))]
        print("seconds per valid image (idle gaps > %.0f s excluded): median %.1f, mean %.1f, p90 %.1f, total %.1f min"
              % (IDLE_CAP_S, med, sum(secs) / len(secs), p90, sum(secs) / 60.0))
        print("budget 60 s/image after practice -> %s" % ("OK" if med <= 60 else "slower than budget"))
        last10 = [float(r["active_s"]) for r in rows if r["status"] == "valid"][-10:]
        print("last 10 valid images (by id order): mean %.1f s" % (sum(last10) / len(last10)))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("score", cmd_score), ("stats", cmd_stats), ("regen", cmd_regen)):
        p = sub.add_parser(name)
        p.add_argument("--set", required=True)
        p.add_argument("--labels-root", default=os.path.join(ROOT, "labels"))
        if name == "score":
            p.add_argument("--xlsx", default=EXPERT_XLSX)
            p.add_argument("--vs", default=None, help="compare against another label set (test-retest) instead of experts")
        if name == "regen":
            p.add_argument("--out", default=None)
        p.set_defaults(fn=fn)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
