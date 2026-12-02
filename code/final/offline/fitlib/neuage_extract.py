"""Brief 06a: read the experts' red drawings in the NeuAge annotated set.

Pipeline per annotated image (see code/neuage/FAILURE_MODES.md):
  pair -> register (exact) -> ruler scale -> red mask (= pixels that differ from the padded clean image)
  -> two aponeurosis lines (Hough + TLS refine) -> fascicle tracks between them -> FL/PA/MT in mm.
Anything that cannot be read raises Refuse; nothing is guessed.
"""
import os
import re
import sys
import time
import glob
import csv
from collections import defaultdict

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

CLEAN_W = 800
RED = np.array([255, 0, 0])
BAND = 1.8            # px: pixels this close to an aponeurosis line belong to it
MIN_APO_SUPPORT = 150  # px of collinear red (+-0.8 px) for an aponeurosis candidate
CONTACT_PX = 8.0       # a fascicle track end counts as touching an aponeurosis if closer than this
MAX_APO_ANGLE = 25.0   # deg from horizontal
MIN_APO_SEP = 30.0     # px vertical gap at x=400
MIN_TRACK_LEN = 60     # px of x extent for a fascicle track
TRIM_D = 6.0           # px: track ends running closer than this to "their" aponeurosis are drawn along it, not fascicle
SMOOTH_SIGMA = 3.0
EXT_FLAG_PX = 60.0
COVERAGE_MIN = 0.95


class Refuse(Exception):
    """Image cannot be read reliably; reported, never guessed."""


def log(*a):
    print(*a, flush=True)


# ---------------------------------------------------------------- pairing / registration
def find_pairs(root):
    """ANON_<k>.tif (annotated) -> ANON_<k+1>.tiff (clean). Returns list of dicts (clean may be None)."""
    pairs = []
    for sub in sorted(glob.glob(os.path.join(root, "NAY_*")), key=lambda s: int(re.findall(r"NAY_(\d+)", s)[0])):
        subj = os.path.basename(sub)
        for tp in sorted(os.listdir(sub)):
            d = os.path.join(sub, tp)
            files = os.listdir(d)
            tifs = sorted([f for f in files if f.lower().endswith(".tif")], key=lambda s: int(re.findall(r"\d+", s)[0]))
            tiffs = {int(re.findall(r"\d+", f)[0]): f for f in files if f.lower().endswith(".tiff")}
            for t in tifs:
                k = int(re.findall(r"\d+", t)[0])
                c = tiffs.get(k + 1)
                pairs.append(dict(subject=subj, timepoint=tp, k=k,
                                  ann=os.path.join(d, t).replace("\\", "/"),
                                  clean=(os.path.join(d, c).replace("\\", "/") if c else None)))
    return pairs


def load_rgb(path):
    return np.array(Image.open(path).convert("RGB"))


def register(ann, clean):
    """Offset dx of the clean picture inside the annotated canvas. Exact match required (dy = 0)."""
    H, W, _ = ann.shape
    if clean.shape[0] != H or clean.shape[1] != CLEAN_W:
        raise Refuse("shape mismatch ann %s clean %s" % (ann.shape, clean.shape))
    if W < CLEAN_W:
        raise Refuse("annotated canvas narrower than clean image")
    sub_ann = ann[::8].astype(np.int16)
    sub_cl = clean[::8].astype(np.int16)
    best = None
    for dx in range(0, W - CLEAN_W + 1):
        d = int(np.count_nonzero(np.any(sub_ann[:, dx:dx + CLEAN_W] != sub_cl, axis=2)))
        if best is None or d < best[0]:
            best = (d, dx)
    dx = best[1]
    padded = np.zeros_like(ann)
    padded[:, dx:dx + CLEAN_W] = clean
    diff = np.any(ann != padded, axis=2)
    is_red = np.all(ann == RED, axis=2)
    bad = int(np.count_nonzero(diff & ~is_red))
    n_diff = int(np.count_nonzero(diff))
    out = dict(dx=dx, bad_px=bad, red_px=n_diff, red_frac=n_diff / diff.size,
               red_in_clean=int(np.count_nonzero(np.all(clean == RED, axis=2))))
    if bad > 0.002 * clean.shape[0] * CLEAN_W:
        raise Refuse("registration residual: %d non-red differing pixels (dx=%d)" % (bad, dx))
    if out["red_frac"] > 0.05:
        raise Refuse("red mask covers %.1f %% of the canvas" % (100 * out["red_frac"]))
    if n_diff < 200:
        raise Refuse("almost no annotation (%d px)" % n_diff)
    out["mask"] = diff
    return out


# ---------------------------------------------------------------- ruler scale
def _clusters(mask):
    out, s = [], None
    for i, m in enumerate(mask):
        if m and s is None:
            s = i
        if not m and s is not None:
            out.append((s, i - 1))
            s = None
    if s is not None:
        out.append((s, len(mask) - 1))
    return out


def read_scale(clean):
    """px per cm from the major ticks (7 px wide, right-aligned) of the depth ruler. No default: refuse."""
    g = clean.max(axis=2) > 90
    H = g.shape[0]
    alive = np.ones(H, bool)
    run = np.zeros(H, int)
    for j in range(1, 13):
        alive &= g[:, -j]
        run += alive
    cl = [c for c in _clusters(run >= 6) if (c[1] - c[0] + 1) <= 3 and (c[0] + c[1]) / 2 > 100]
    if len(cl) < 4:
        raise Refuse("ruler: only %d major ticks found" % len(cl))
    hts = [c[1] - c[0] + 1 for c in cl]
    full = max(set(hts), key=hts.count)
    cl = [c for c in cl if (c[1] - c[0] + 1) == full]  # drops the tick clipped by the picture top
    if len(cl) < 4:
        raise Refuse("ruler: only %d full-height ticks" % len(cl))
    ys = np.array([(a + b) / 2 for a, b in cl])
    sp = np.diff(ys)
    med = np.median(sp)
    if np.abs(sp - med).max() > 1.5:
        raise Refuse("ruler: tick spacing not regular %s" % np.round(sp, 1).tolist())
    idx = np.round((ys - ys[0]) / med)
    slope = np.polyfit(idx, ys, 1)[0]
    if not (40 < slope < 150):
        raise Refuse("ruler: implausible px/cm %.1f" % slope)
    return dict(px_per_cm=float(slope), n_ticks=len(cl), tick_spread=float(np.abs(sp - med).max()))


def field_rect(clean):
    """Rectangle of the ultrasound picture inside the clean image (x0,x1,y0,y1 inclusive)."""
    g = clean.max(axis=2).astype(float)
    colm = g[200:500, :770].mean(0) > 6
    cl = [c for c in _clusters(colm) if c[0] >= 100]
    if not cl:
        raise Refuse("field of view not found")
    x0, x1 = max(cl, key=lambda c: c[1] - c[0])
    rowm = g[:, x0:x1 + 1].mean(1) > 6
    rl = [c for c in _clusters(rowm) if c[1] > 100]
    if not rl:
        raise Refuse("field of view rows not found")
    y0, y1 = max(rl, key=lambda c: c[1] - c[0])
    if x1 - x0 < 150 or y1 - y0 < 150:
        raise Refuse("field of view implausibly small %s" % ((x0, x1, y0, y1),))
    return (int(x0), int(x1), int(y0), int(y1))


# ---------------------------------------------------------------- lines
def tls_line(P):
    c = P.mean(0)
    _, _, vt = np.linalg.svd(P - c, full_matrices=False)
    e = vt[0]
    if e[0] < 0:
        e = -e
    return c, e


def sdist(P, c, e):
    """Signed distance of points P to the line (c, e); positive = below the line (larger y) for e_x > 0."""
    n = np.array([-e[1], e[0]])
    return (np.asarray(P) - c) @ n


def line_y_at(L, x):
    return L["c"][1] + L["e"][1] * (x - L["c"][0]) / L["e"][0]


def detect_lines(P, nmax=6):
    rem = P.astype(float).copy()
    out = []
    angles = np.arange(-MAX_APO_ANGLE, MAX_APO_ANGLE + 0.05, 0.1)
    for _ in range(nmax):
        if len(rem) < MIN_APO_SUPPORT:
            break
        xs, ys = rem[:, 0], rem[:, 1]
        best = None
        for th in angles:
            t = np.deg2rad(th)
            rho = -xs * np.sin(t) + ys * np.cos(t)
            b = np.floor(rho).astype(int) + 3000
            h = np.bincount(b, minlength=6001)
            h2 = h[:-1] + h[1:]
            i = int(h2.argmax())
            if best is None or h2[i] > best[0]:
                best = (int(h2[i]), th, i - 3000 + 1.0)
        if best[0] < MIN_APO_SUPPORT * 0.8:
            break
        _, th, rc = best
        t = np.deg2rad(th)
        e = np.array([np.cos(t), np.sin(t)])
        c = np.array([0.0, rc / np.cos(t)])
        inl = np.abs(sdist(rem, c, e)) <= 1.0
        for _it in range(4):
            if inl.sum() < 20:
                break
            c, e = tls_line(rem[inl])
            inl = np.abs(sdist(rem, c, e)) <= 0.8
        sup = int(inl.sum())
        if sup < MIN_APO_SUPPORT:
            break
        ang = float(np.degrees(np.arctan2(e[1], e[0])))
        out.append(dict(c=c, e=e, support=sup, angle=ang, xmin=float(rem[inl, 0].min()), xmax=float(rem[inl, 0].max())))
        rem = rem[np.abs(sdist(rem, c, e)) > BAND]
    return out


def candidate_pairs(P, lines, xc=400.0):
    """All (sup, deep, share) pairs of line candidates that bracket the other red pixels."""
    found = []
    for i in range(len(lines)):
        for j in range(i + 1, len(lines)):
            a, b = lines[i], lines[j]
            ya, yb = line_y_at(a, xc), line_y_at(b, xc)
            sup, deep = (a, b) if ya < yb else (b, a)
            gap = abs(ya - yb)
            if gap < MIN_APO_SEP or abs(sup["angle"] - deep["angle"]) > 30:
                continue
            ds = sdist(P, sup["c"], sup["e"])
            dd = sdist(P, deep["c"], deep["e"])
            other = (np.abs(ds) > BAND) & (np.abs(dd) > BAND)
            if other.sum() == 0:
                continue
            between = (ds > BAND) & (dd < -BAND)
            share = float(between[other].mean())
            if share < 0.9:
                continue
            found.append((sup["support"] + deep["support"], sup, deep, share))
    if not found:
        raise Refuse("no consistent pair of aponeuroses among %d line candidates (supports %s)"
                     % (len(lines), [l["support"] for l in lines]))
    found.sort(key=lambda f: -f[0])
    return found


# ---------------------------------------------------------------- fascicle tracking
def _runs(ys):
    ys = np.sort(ys)
    out, s = [], 0
    for i in range(1, len(ys) + 1):
        if i == len(ys) or ys[i] - ys[i - 1] > 1:
            out.append((ys[s] + ys[i - 1]) / 2.0)
            s = i
    return out


def track_fascicles(Q):
    """Q: int array (N,2) x,y of red pixels strictly between the aponeuroses."""
    cols = defaultdict(list)
    for x, y in Q:
        cols[int(x)].append(int(y))
    xs_all = sorted(cols)
    if not xs_all:
        return []
    active, done = [], []
    for x in range(xs_all[0], xs_all[-1] + 1):
        runs = _runs(np.array(cols[x])) if x in cols else []
        preds = []
        for t in active:
            n = len(t["x"])
            k = min(n, 12)
            if n >= 5:
                sl = np.polyfit(t["x"][-k:], t["y"][-k:], 1)[0]
            else:
                sl = 0.0
            preds.append(t["y"][-1] + sl * (x - t["x"][-1]))
        claimed = set()
        match = []
        for t, p in zip(active, preds):
            gate = (1.5 if len(t["x"]) >= 5 else 2.5) + 0.3 * t["miss"]
            m = None
            if runs:
                d = [abs(r - p) for r in runs]
                mm = int(np.argmin(d))
                if d[mm] <= gate:
                    m = mm
            match.append(m)
        for t, p, m in zip(active, preds, match):
            if m is None:
                t["miss"] += 1
                continue
            shared = sum(1 for o in match if o == m) > 1
            t["x"].append(x)
            # two tracks claim one red run (they cross / overlap): keep each on its own trajectory
            t["y"].append(p if (shared and len(t["x"]) > 5) else runs[m])
            t["miss"] = 0
            claimed.add(m)
        still = []
        for t in active:
            if t["miss"] > 6:
                done.append(t)
            else:
                still.append(t)
        active = still
        for m, r in enumerate(runs):
            if m in claimed:
                continue
            near = False
            for t in active:
                n = len(t["x"])
                k = min(n, 12)
                sl = np.polyfit(t["x"][-k:], t["y"][-k:], 1)[0] if n >= 5 else 0.0
                p = t["y"][-1] + sl * (x - t["x"][-1])
                if abs(p - r) <= 2.5 + 0.3 * t["miss"]:
                    near = True
                    break
            if not near:
                active.append(dict(x=[x], y=[r], miss=0))
    done.extend(active)
    tracks = [t for t in done if (t["x"][-1] - t["x"][0]) >= MIN_TRACK_LEN]
    # dedup: near-identical tracks over their overlap
    tracks.sort(key=lambda t: -(t["x"][-1] - t["x"][0]))
    keep = []
    for t in tracks:
        dup = False
        for k in keep:
            lo, hi = max(t["x"][0], k["x"][0]), min(t["x"][-1], k["x"][-1])
            if hi - lo < 0.5 * (t["x"][-1] - t["x"][0]):
                continue
            xs = np.arange(lo, hi + 1)
            yt = np.interp(xs, t["x"], t["y"])
            yk = np.interp(xs, k["x"], k["y"])
            if np.abs(yt - yk).mean() < 1.5:
                dup = True
                break
        if not dup:
            keep.append(t)
    keep.sort(key=lambda t: np.mean(t["y"]))
    return keep


def smooth_track(t):
    x0, x1 = int(t["x"][0]), int(t["x"][-1])
    xs = np.arange(x0, x1 + 1, dtype=float)
    ys = np.interp(xs, t["x"], t["y"])
    ysm = gaussian_filter1d(ys, SMOOTH_SIGMA, mode="nearest")
    return np.column_stack([xs, ysm])


def _ray_hit(p, d, L):
    n = np.array([-L["e"][1], L["e"][0]])
    den = float(d @ n)
    if abs(den) < 1e-6:
        raise Refuse("fascicle end parallel to aponeurosis")
    t = -float(sdist(p, L["c"], L["e"])) / den
    return t, p + t * d


def _end_dir(pts, outward_first):
    k = min(20, len(pts) - 1)
    if outward_first:
        v = pts[0] - pts[k]
    else:
        v = pts[-1] - pts[-1 - k]
    return v / np.linalg.norm(v)


def _acute(v, e):
    c = abs(float(v @ e)) / (np.linalg.norm(v) * np.linalg.norm(e))
    return float(np.degrees(np.arccos(min(1.0, c))))


def measure_fascicle(t, sup, deep, ppm, rect_clean, rect_field):
    pts = smooth_track(t)
    if len(pts) < 20:
        raise Refuse("track too short")
    # which end is superficial
    d0 = float(sdist(pts[0], sup["c"], sup["e"]))
    d1 = float(sdist(pts[-1], sup["c"], sup["e"]))
    if d0 > d1:
        pts = pts[::-1].copy()      # now pts[0] is the superficial end
    dsup = np.abs(sdist(pts, sup["c"], sup["e"]))
    ddeep = np.abs(sdist(pts, deep["c"], deep["e"]))
    i0 = 0
    while i0 < len(pts) - 1 and dsup[i0] < TRIM_D:
        i0 += 1
    i1 = len(pts) - 1
    while i1 > 0 and ddeep[i1] < TRIM_D:
        i1 -= 1
    trim_sup, trim_deep = i0, len(pts) - 1 - i1
    pts = pts[i0:i1 + 1]
    if len(pts) < 40:
        raise Refuse("track too short after trimming the parts drawn along the aponeuroses")
    ds = _end_dir(pts, True)
    dd = _end_dir(pts, False)
    ts, Is = _ray_hit(pts[0], ds, sup)
    td, Id = _ray_hit(pts[-1], dd, deep)
    if ts < -3 or td < -3:
        raise Refuse("fascicle track overshoots aponeurosis (%.1f, %.1f)" % (ts, td))
    path = np.vstack([Is, pts, Id])
    seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
    L_px = float(seg.sum())
    chord = Id - Is
    chord_px = float(np.linalg.norm(chord))
    cum = np.concatenate([[0], np.cumsum(seg)])
    s85 = 0.85 * L_px
    p85 = np.array([np.interp(s85, cum, path[:, 0]), np.interp(s85, cum, path[:, 1])])
    v_end = Id - p85
    pa = _acute(v_end, deep["e"])
    pa_chord = _acute(chord, deep["e"])
    pa_sup = _acute(Is - np.array([np.interp(0.15 * L_px, cum, path[:, 0]), np.interp(0.15 * L_px, cum, path[:, 1])]), sup["e"])
    # outside fractions (sample the path at ~0.5 px)
    samp = []
    for a, b in zip(path[:-1], path[1:]):
        n = max(2, int(np.ceil(np.linalg.norm(b - a) / 0.5)))
        samp.append(a + (b - a) * np.linspace(0, 1, n, endpoint=False)[:, None])
    samp = np.vstack(samp)

    def outside(rect):
        x0, x1, y0, y1 = rect
        ins = (samp[:, 0] >= x0) & (samp[:, 0] <= x1 + 1) & (samp[:, 1] >= y0) & (samp[:, 1] <= y1 + 1)
        return float(1 - ins.mean())
    return dict(path=path, I_sup=Is, I_deep=Id,
                FL_path=L_px / ppm, FL_chord=chord_px / ppm, PA=pa, PA_chord=pa_chord, PA_sup=pa_sup,
                ext_sup=float(ts), ext_deep=float(td), n_pts=len(pts), trim_sup=trim_sup, trim_deep=trim_deep,
                outside_clean=outside(rect_clean), outside_field=outside(rect_field))


def mt_at(sup, deep, x):
    y = line_y_at(sup, x)
    p = np.array([x, y])
    return abs(float(sdist(p, deep["c"], deep["e"])))


# ---------------------------------------------------------------- one image
def process_arrays(ann, clean):
    """Core path used for real images AND synthetic controls."""
    reg = register(ann, clean)
    sc = read_scale(clean)
    rect_f = field_rect(clean)
    ppm = sc["px_per_cm"] / 10.0
    dx = reg["dx"]
    ys, xs = np.nonzero(reg["mask"])
    P = np.column_stack([xs - dx, ys])
    lines = detect_lines(P)
    if len(lines) < 2:
        raise Refuse("only %d aponeurosis candidates with >= %d px support" % (len(lines), MIN_APO_SUPPORT))
    # Every candidate pair is tried; the right pair is the one whose fascicle tracks END ON both lines.
    best = None
    for _score, sup_c, deep_c, share_c in candidate_pairs(P, lines):
        ds_c = sdist(P, sup_c["c"], sup_c["e"])
        dd_c = sdist(P, deep_c["c"], deep_c["e"])
        Q_c = P[(ds_c > BAND) & (dd_c < -BAND)]
        tr_c = track_fascicles(Q_c)
        if not tr_c:
            continue
        n_ok = 0
        for t in tr_c:
            e0 = np.array([t["x"][0], t["y"][0]], float)
            e1 = np.array([t["x"][-1], t["y"][-1]], float)
            a_sup, b_sup = abs(sdist(e0, sup_c["c"], sup_c["e"])), abs(sdist(e1, sup_c["c"], sup_c["e"]))
            a_dp, b_dp = abs(sdist(e0, deep_c["c"], deep_c["e"])), abs(sdist(e1, deep_c["c"], deep_c["e"]))
            if a_sup <= b_sup:
                n_ok += int(a_sup <= CONTACT_PX) + int(b_dp <= CONTACT_PX)
            else:
                n_ok += int(b_sup <= CONTACT_PX) + int(a_dp <= CONTACT_PX)
        key = (n_ok, _score)
        if best is None or key > best[0]:
            best = (key, sup_c, deep_c, share_c, Q_c, tr_c, ds_c, dd_c, len(tr_c))
    if best is None:
        raise Refuse("no aponeurosis pair with fascicle tracks between them")
    (n_ok, _), sup, deep, share, Q, tracks, ds, dd, n_tr = best
    if n_ok < 0.75 * 2 * n_tr:
        raise Refuse("fascicle ends do not touch the aponeurosis lines (%d of %d ends)" % (n_ok, 2 * n_tr))
    on_apo = (np.abs(ds) <= BAND) | (np.abs(dd) <= BAND)
    if len(Q):
        pts_all = np.vstack([np.column_stack([t["x"], t["y"]]) for t in tracks])
        dist, _ = cKDTree(pts_all).query(Q.astype(float))
        coverage = float((dist <= 2.0).mean())
    else:
        coverage = 0.0
    rect_c = (0, CLEAN_W - 1, 0, clean.shape[0] - 1)
    fas = []
    for t in tracks:
        try:
            fas.append(measure_fascicle(t, sup, deep, ppm, rect_c, rect_f))
        except Refuse as ex:
            fas.append(dict(error=str(ex)))
    good = [f for f in fas if "error" not in f]
    if not good:
        raise Refuse("no fascicle could be measured: %s" % [f["error"] for f in fas])
    errors = [f["error"] for f in fas if "error" in f]
    flags = []
    if coverage < COVERAGE_MIN:
        flags.append("low_coverage")
    if len(good) != len(fas):
        flags.append("bad_track")
    if any(max(f["ext_sup"], f["ext_deep"]) > EXT_FLAG_PX for f in good):
        flags.append("ext_long")
    if share < 0.97:
        flags.append("red_outside_apos")
    mt400 = mt_at(sup, deep, 400.0) / ppm
    xf = 0.5 * (rect_f[0] + rect_f[1])
    mtf = mt_at(sup, deep, xf) / ppm
    return dict(dx=dx, reg=reg, scale=sc, ppm=ppm, rect_field=rect_f, sup=sup, deep=deep, apo_share=share,
                P=P, Q=Q, on_apo=on_apo, tracks=tracks, fascicles=good, n_bad=len(fas) - len(good),
                coverage=coverage, flags=flags, errors=errors, MT=mt400, MT_field=mtf,
                apo_rel_angle=deep["angle"] - sup["angle"], n_red=len(P))


def summarize(res):
    f = res["fascicles"]
    g = lambda k: np.array([x[k] for x in f])
    return dict(n_fasc=len(f), n_bad_tracks=res["n_bad"],
                FL_path_mean=g("FL_path").mean(), FL_path_median=float(np.median(g("FL_path"))),
                FL_chord_mean=g("FL_chord").mean(), FL_chord_median=float(np.median(g("FL_chord"))),
                FL_ratio=float(np.median(g("FL_path") / g("FL_chord"))),
                PA_mean=g("PA").mean(), PA_median=float(np.median(g("PA"))),
                PA_chord_mean=g("PA_chord").mean(), PA_chord_median=float(np.median(g("PA_chord"))),
                MT=res["MT"], MT_field=res["MT_field"], ppm=res["ppm"], px_per_cm=res["scale"]["px_per_cm"],
                outside_field_mean=g("outside_field").mean(), outside_clean_mean=g("outside_clean").mean(),
                coverage=res["coverage"], apo_sup_angle=res["sup"]["angle"], apo_deep_angle=res["deep"]["angle"],
                apo_sup_support=res["sup"]["support"], apo_deep_support=res["deep"]["support"],
                dx=res["dx"], n_red=res["n_red"], flags=";".join(res["flags"]))


# ---------------------------------------------------------------- overlay
PALETTE = [(0, 255, 0), (255, 0, 255), (255, 165, 0), (0, 160, 255), (255, 255, 255), (160, 255, 160),
           (255, 120, 200), (200, 200, 0), (120, 120, 255), (0, 255, 200)]


def make_overlay(ann, clean, res, title):
    dx = res["dx"]
    H, W, _ = ann.shape
    base = np.zeros_like(ann)
    base[:, dx:dx + CLEAN_W] = (clean * 0.55).astype(np.uint8)
    base[res["reg"]["mask"]] = RED               # all red (unexplained red stays red)
    panel = 440
    im = Image.fromarray(base)
    canvas = Image.new("RGB", (W + panel, H), (0, 0, 0))
    canvas.paste(im, (0, 0))
    dr = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=13)

    def L2pts(L):
        xa, xb = -dx, W - dx
        return [(xa + dx, line_y_at(L, xa)), (xb + dx, line_y_at(L, xb))]
    dr.line(L2pts(res["sup"]), fill=(255, 255, 0), width=1)
    dr.line(L2pts(res["deep"]), fill=(0, 255, 255), width=1)
    rx0, rx1, ry0, ry1 = res["rect_field"]
    dr.rectangle([rx0 + dx, ry0, rx1 + dx, ry1], outline=(90, 90, 90))
    lines = [title,
             "ppm %.3f px/mm   MT %.1f mm (field ctr %.1f)   apo %.1f/%.1f deg" % (
                 res["ppm"], res["MT"], res["MT_field"], res["sup"]["angle"], res["deep"]["angle"]),
             "cover %.3f  flags: %s" % (res["coverage"], ",".join(res["flags"]) or "-"),
             "n  FL_path FL_chord PA  PAch out%"]
    for i, f in enumerate(res["fascicles"]):
        col = PALETTE[i % len(PALETTE)]
        pth = [(float(x) + dx, float(y)) for x, y in f["path"]]
        dr.line(pth, fill=col, width=1)
        dr.ellipse([pth[0][0] - 3, pth[0][1] - 3, pth[0][0] + 3, pth[0][1] + 3], outline=col)
        dr.ellipse([pth[-1][0] - 3, pth[-1][1] - 3, pth[-1][0] + 3, pth[-1][1] + 3], outline=col)
        mid = pth[len(pth) // 2]
        dr.text((mid[0] + 4, mid[1] - 14), "F%d" % (i + 1), fill=col, font=font)
        lines.append("F%d %5.1f %5.1f %5.1f %5.1f %3.0f" % (
            i + 1, f["FL_path"], f["FL_chord"], f["PA"], f["PA_chord"], 100 * f["outside_field"]))
    y = 8
    for i, s in enumerate(lines):
        col = (255, 255, 255) if i < 4 else PALETTE[(i - 4) % len(PALETTE)]
        dr.text((W + 8, y), s, fill=col, font=font)
        y += 17
    return canvas


# ---------------------------------------------------------------- dataset run
FASC_COLS = ["image", "subject", "k", "fasc", "FL_path_mm", "FL_chord_mm", "FL_ratio", "PA_deg", "PA_chord_deg", "PA_sup_deg",
             "ext_sup_px", "ext_deep_px", "outside_field_frac", "outside_clean_frac", "n_pts"]


def run_dataset(root, outdir, limit=None, verbose=True):
    os.makedirs(outdir, exist_ok=True)
    ovdir = os.path.join(outdir, "overlays")
    os.makedirs(ovdir, exist_ok=True)
    pairs = find_pairs(root)
    if limit:
        pairs = pairs[:limit]
    pair_rows, fasc_rows, meas_rows, unparsed = [], [], [], []
    for p in pairs:
        name = os.path.basename(p["ann"]).rsplit(".", 1)[0]
        row = dict(image=name, subject=p["subject"], timepoint=p["timepoint"], k=p["k"], ann=p["ann"], clean=p["clean"],
                   status="", reason="")
        t0 = time.time()
        try:
            if p["clean"] is None:
                raise Refuse("no ANON_%d.tiff partner" % (p["k"] + 1))
            ann, clean = load_rgb(p["ann"]), load_rgb(p["clean"])
            res = process_arrays(ann, clean)
        except Refuse as ex:
            row.update(status="REFUSED", reason=str(ex))
            pair_rows.append(row)
            unparsed.append((name, str(ex)))
            log("REFUSED %s: %s" % (name, ex))
            continue
        except Exception as ex:  # a crash is a failure, but keep going and report it
            row.update(status="ERROR", reason=repr(ex))
            pair_rows.append(row)
            unparsed.append((name, repr(ex)))
            log("ERROR %s: %r" % (name, ex))
            continue
        s = summarize(res)
        row.update(status="OK", reason="", ann_w=ann.shape[1], dx=res["dx"], reg_bad_px=res["reg"]["bad_px"],
                   red_px=res["reg"]["red_px"], ppm=res["ppm"], px_per_cm=res["scale"]["px_per_cm"],
                   n_ticks=res["scale"]["n_ticks"], tick_spread=res["scale"]["tick_spread"],
                   field_x0=res["rect_field"][0], field_x1=res["rect_field"][1],
                   field_y0=res["rect_field"][2], field_y1=res["rect_field"][3])
        pair_rows.append(row)
        for i, f in enumerate(res["fascicles"]):
            fasc_rows.append(dict(image=name, subject=p["subject"], k=p["k"], fasc=i + 1, FL_path_mm=f["FL_path"],
                                  FL_chord_mm=f["FL_chord"], FL_ratio=f["FL_path"] / f["FL_chord"], PA_deg=f["PA"],
                                  PA_chord_deg=f["PA_chord"], PA_sup_deg=f["PA_sup"], ext_sup_px=f["ext_sup"],
                                  ext_deep_px=f["ext_deep"], outside_field_frac=f["outside_field"],
                                  outside_clean_frac=f["outside_clean"], n_pts=f["n_pts"]))
        meas = dict(image=name, subject=p["subject"], k=p["k"])
        meas.update(s)
        meas_rows.append(meas)
        make_overlay(ann, clean, res, name).save(os.path.join(ovdir, name + ".png"))
        if verbose:
            log("OK %s n=%d FLp=%.1f FLc=%.1f ratio=%.3f PA=%.1f MT=%.1f ppm=%.2f cov=%.3f flags=%s (%.1fs)" % (
                name, s["n_fasc"], s["FL_path_median"], s["FL_chord_median"], s["FL_ratio"], s["PA_median"], s["MT"],
                s["ppm"], s["coverage"], s["flags"] or "-", time.time() - t0))
    return pair_rows, fasc_rows, meas_rows, unparsed


def write_csv(path, rows, cols=None):
    if not rows:
        with open(path, "w", newline="\n") as fh:
            fh.write("")
        return
    if cols is None:
        cols = []
        for r in rows:
            for k in r:
                if k not in cols:
                    cols.append(k)
    with open(path, "w", newline="\n") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, lineterminator="\n", extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (("%.5g" % v) if isinstance(v, float) else v) for k, v in r.items()})


if __name__ == "__main__":
    log("BOOT", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    root = sys.argv[1]
    out = sys.argv[2]
    lim = int(sys.argv[3]) if len(sys.argv) > 3 else None
    pr, fr, mr, un = run_dataset(root, out, lim)
    write_csv(os.path.join(out, "pairs.csv"), pr)
    write_csv(os.path.join(out, "expert_fascicles.csv"), fr, FASC_COLS)
    write_csv(os.path.join(out, "expert_measures.csv"), mr)
