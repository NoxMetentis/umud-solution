"""Stage B: per-image member outputs from raw images (painter + measure members), written as a content-addressed member cache in exactly
the layout that build_final.py reads (so Stage A and Stage B share the whole downstream path).
Recipes (copied, see each step):
  painter : apo = round-1 apo U-Net (apo_best.pt, sha e1c31246); fasc = rint((v2 + v3) / 2) of the round-2 fasc U-Nets (v2 cb222572, v3 6a61b86d);
            code/seg/infer.py predict_prob at the original size, pad to x32 ('old canvas'), hflip TTA (code/final/seg_common.py = copy of code/seg/common.py).
  members : measure40.py run_dir (copy of runs/audit40/kernel/code/measure40.py), 12 configs of runs/audit40/kernel/code/p2_measure.py CFG,
            tree T_off = rule off, tree T_F = apo_rescue for every member (audit40 variant F).
  texture : tricks.texture_pa on the measure geometry (p2_measure.py tex_unit): T_off tex = off, T_F tex = F, rescue tex = off + apo_rescue (both trees).
  rawR    : R member (T_off) + rescue texture blend a = 0.5, %.4f (tricks.write_variant_run; the stored 07i var_R_test/pred.csv).
  D1 cands + FL end reads: runs/audit35/p1_cands.py + runs/research26/p26_cands.py measure_image (BASE + local_out + apo_rescue, raw image)
            and runs/research34/r34_fl_ends.py reads() (inner / straight border intersections)."""
import os, sys, time, math, hashlib, pickle
import numpy as np
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import measure40 as M4  # noqa: E402

BASE_OPTS = dict(min_depth=0.0, tan_out="line", band_pick="fascicles", roi_clamp=True, pa_mode="insertion", ins_frac=0.6, n_pa=7)   # tricks.BASE_OPTS
TAU = 1.37
CFG = [("07d", "H0", {}), ("07d", "T1", {"tilt": "geom"}), ("07d", "T2", {"tilt": "stream"}), ("07d", "T3", {"tilt": "stream_chord"}),
       ("07f", "MB", {"mimic": "borders"}), ("07f", "V1", {"mimic": "full"}), ("07f", "V2", {"mimic": "full2"}), ("07f", "V3", {"mimic": "full3"}),
       ("07h", "H0", {"local_out": True}), ("07h", "N1", {"local_out": True, "fl_consist": "piece", "fl_consist_tau": TAU}),
       ("07i", "R", {"local_out": True, "apo_rescue": True}), ("07i", "RP", {"local_out": True, "apo_rescue": True, "ext_mode": "par"})]
VAR = {"T_off": {}, "T_F": {"apo_rescue": True}}
WEIGHTS = {"apo": "apo_best.pt", "v2": "v2_fasc_best.pt", "v3": "v3_fasc_best.pt"}
WEIGHTS_SHA = {"apo": "e1c31246", "v2": "cb222572", "v3": "6a61b86d"}
T12 = "telemed_1200x800_tif_lticks"


# ---------------------------------------------------------------- step 4 fallback: which images Stage B can measure
def measurable(rec):
    """A ruler record with a layout, a px/mm and an ROI. Other images (unreadable, unknown layout, no scale) are not painted or
    measured; build_final gives them a safety-net row. On the 309 test images every record is measurable (default output unchanged)."""
    try:
        return float(rec["px_per_mm"]) > 0 and all(str(rec[k]) != "" for k in ("roi_l", "roi_t", "roi_r", "roi_b"))
    except (TypeError, ValueError, KeyError):
        return False


# ---------------------------------------------------------------- painter
def paint(paths, weights_dir, maps_dir, log, threads=4, device="cpu", amp=False):
    """One model in memory at a time (RAM < 2 GB on the laptop): apo maps, then v2 and v3 fasc maps (uint8 kept in a temp dir), then the average.
    Per-image arithmetic is unchanged (predict_prob, rint(p * 255), rint((v2 + v3) / 2)).
    device / amp (added 2026-11-24, defaults = the CPU float32 path, unchanged): device="cuda", amp=True paints like the original
    GPU maps (code/seg/infer.py: float16 autocast via seg_common.predict_prob)."""
    _st = [os.path.splitext(os.path.basename(ip))[0] for ip in paths]
    if len(set(_st)) != len(_st):
        raise SystemExit("Stage B: two input files share a name stem (e.g. a.tif and a.png); rename one before running")
    import gc
    import torch
    import seg_common as C
    from PIL import Image
    torch.set_num_threads(threads)
    dev = torch.device(device)
    if dev.type == "cuda":
        assert torch.cuda.is_available(), "--paint-device cuda but no CUDA device"
        torch.backends.cudnn.benchmark = False      # as code/seg/infer.py:71 -> common.seed_all (audit s11 F1); cuda path only
        torch.backends.cudnn.deterministic = True
        log("paint on %s (%s), float16 autocast %s, cudnn %s, channels_last model, cudnn deterministic" % (dev, torch.cuda.get_device_name(0), bool(amp), torch.backends.cudnn.version()))
    os.makedirs(maps_dir, exist_ok=True)
    tmpd = os.path.join(maps_dir, "_parts"); os.makedirs(tmpd, exist_ok=True)
    t0 = time.time()
    for k, f in WEIGHTS.items():
        p = os.path.join(weights_dir, f)
        h = hashlib.sha256(open(p, "rb").read()).hexdigest()
        if os.environ.get("UMUD_ALLOW_NEW_WEIGHTS") == "1":   # added 2026-11-24 for path (c) of the package README: retrained weights
            if not h.startswith(WEIGHTS_SHA[k]): log("WARNING: %s sha %s is not the submitted %s weight %s (UMUD_ALLOW_NEW_WEIGHTS=1)" % (p, h[:8], k, WEIGHTS_SHA[k]))
        else:
            assert h.startswith(WEIGHTS_SHA[k]), (p, h[:8])
        ck = torch.load(p, map_location="cpu", weights_only=False)
        m = C.build_model(ck["encoder"], "none", stem_skip=bool(ck.get("stem_skip", False)))
        m.load_state_dict(ck["state_dict"]); m = m.to(dev).to(memory_format=torch.channels_last).eval() if dev.type == "cuda" else m.to(dev).eval(); sz = int(ck["size"]); del ck
        for n, ip in enumerate(paths):
            st = os.path.splitext(os.path.basename(ip))[0]
            g = C.load_gray(ip)
            with torch.inference_mode():
                pr = C.predict_prob(m, g, sz, dev, bool(amp), tta=True)
            u8 = np.clip(np.rint(np.asarray(pr, dtype=np.float32) * 255.0), 0, 255).astype(np.uint8)
            Image.fromarray(u8).save(os.path.join(maps_dir if k == "apo" else tmpd, "%s_%s.png" % (st, k)), format="PNG")
            if (n + 1) % 25 == 0 or n + 1 == len(paths):
                log("paint %s %d/%d  %.1fs elapsed" % (k, n + 1, len(paths), time.time() - t0))
        del m; gc.collect()
    for ip in paths:
        st = os.path.splitext(os.path.basename(ip))[0]
        a2 = np.array(Image.open(os.path.join(tmpd, "%s_v2.png" % st))); a3 = np.array(Image.open(os.path.join(tmpd, "%s_v3.png" % st)))
        fasc = np.rint((a2.astype(np.float32) + a3.astype(np.float32)) / 2.0).astype(np.uint8)
        Image.fromarray(fasc).save(os.path.join(maps_dir, "%s_fasc.png" % st), format="PNG")
    import shutil
    shutil.rmtree(tmpd)
    return (time.time() - t0) / max(1, len(paths))


# ---------------------------------------------------------------- texture (tricks.texture_pa, copied)
TEX_FRAC, TEX_SIGMA, TEX_MIN_PIX, TEX_MIN_COH, PA_PHYS = (0.15, 0.40), 1.5, 100, 0.15, (3.0, 45.0)


def texture_pa(Fm, sup, deep, xa, xb, frac=TEX_FRAC, sigma=TEX_SIGMA, win=40, tan_out="line", margin=2.0, min_pix=TEX_MIN_PIX, min_coh=TEX_MIN_COH):
    from scipy import ndimage as ndi
    H, W = Fm.shape
    xa_i, xb_i = max(0, int(math.ceil(xa))), min(W - 1, int(math.floor(xb)))
    if xb_i - xa_i < 20:
        return None
    xs = np.arange(xa_i, xb_i + 1, dtype=float)
    yd, ys = M4.border_ys(deep, xs), M4.border_ys(sup, xs)
    thk = yd - ys
    r_lo = np.maximum(yd - frac[1] * thk, ys + margin)
    r_hi = np.minimum(yd - frac[0] * thk, yd - margin)
    R = np.arange(H, dtype=float)[:, None]
    band = (R >= r_lo[None, :]) & (R <= r_hi[None, :])
    Fc = Fm[:, xa_i:xb_i + 1]
    npix = int(((Fc > 0.1) & band).sum())
    if npix < min_pix:
        return None
    F64 = Fm.astype(np.float64)
    gx = ndi.gaussian_filter(F64, sigma, order=(0, 1))[:, xa_i:xb_i + 1]
    gy = ndi.gaussian_filter(F64, sigma, order=(1, 0))[:, xa_i:xb_i + 1]
    s = np.array([M4.local_tangent(deep, float(x), win, tan_out) for x in xs])
    nrm = np.sqrt(1.0 + s * s)
    tx, ty = 1.0 / nrm, s / nrm
    gt = gx * tx[None, :] + gy * ty[None, :]
    gn = -gx * ty[None, :] + gy * tx[None, :]
    jtt, jnn, jtn = float((gt * gt)[band].sum()), float((gn * gn)[band].sum()), float((gt * gn)[band].sum())
    tr = jtt + jnn
    if tr <= 0:
        return None
    coh = math.hypot(jtt - jnn, 2.0 * jtn) / tr
    if coh < min_coh:
        return None
    phi = 0.5 * math.atan2(2.0 * jtn, jtt - jnn)
    psi = (math.degrees(phi) + 90.0) % 180.0
    pa = min(psi, 180.0 - psi)
    if not (PA_PHYS[0] <= pa <= PA_PHYS[1]):
        return None
    return {"pa_deg": pa, "coh": coh, "n_pix": npix}


def texture_rows(maps_dir, rul, kw):
    opts = M4.Opts(**kw)
    by_stem = {M4._stem(k): k for k in rul}
    rows = []
    for mid in M4.list_map_ids(maps_dir):
        rid = by_stem[mid]; rr = rul[rid]
        apo, fasc = M4.load_map(maps_dir, mid, "apo"), M4.load_map(maps_dir, mid, "fasc")
        out = M4.measure_image(apo, fasc, float(rr["px_per_mm"]), (rr["roi_l"], rr["roi_t"], rr["roi_r"], rr["roi_b"]), rr["layout"], opts, want_geom=True)
        g_, row = out.get("geom") or {}, {"image_id": rid, "pa_tex": np.nan, "coh": np.nan, "n_pix": 0}
        if g_ and fasc is not None:
            l, t, r, b = out["roi"]
            Fm = fasc[t:b, l:r].astype(np.float32) / 255.0
            tx = texture_pa(Fm, g_["sup"], g_["deep"], g_["xa"], g_["xb"])
            if tx is not None:
                row.update(pa_tex=round(tx["pa_deg"], 4), coh=round(tx["coh"], 4), n_pix=tx["n_pix"])
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- FL end reads (r34_fl_ends.py, copied: inner + straight only are used downstream)
TGRID_S = np.linspace(-1.5, 0.7, 22001); TGRID_D = np.linspace(0.3, 2.5, 22001)


def _root(g, grid, t0):
    v = g(grid); s = np.sign(v); k = np.nonzero(s[:-1] * s[1:] <= 0)[0]
    if not len(k): return np.nan
    tt = grid[k] - v[k] * (grid[k + 1] - grid[k]) / np.where(v[k + 1] != v[k], v[k + 1] - v[k], 1)
    return float(tt[np.argmin(np.abs(tt - t0))])


def _line_fl(e, fs, fd, ppm):
    S = np.asarray(e["sup_pt"], float); D = np.asarray(e["deep_pt"], float); V = D - S
    gs = lambda t: (S[1] + t * V[1]) - fs(S[0] + t * V[0]); gd = lambda t: (S[1] + t * V[1]) - fd(S[0] + t * V[0])
    ts, td = _root(gs, TGRID_S, 0.0), _root(gd, TGRID_D, 1.0)
    return abs(td - ts) * float(np.hypot(*V)) / ppm


def fl_reads(x):
    if x.get("sup") is None or x.get("deep") is None: return None
    used = [e for e, u in zip(x["cand"], x["used"]) if u]
    if len(used) < 3: return None
    d = x.get("dbg") or {}
    try:
        ts, td = float(d.get("sup_thick_mm")) * x["ppm"], float(d.get("deep_thick_mm")) * x["ppm"]
    except Exception:
        return None
    if not (ts == ts and td == td): return None
    r = {"stored_fl": float(np.median([float(e["fl_mm"]) for e in used]))}
    for nm in ("inner", "straight"):
        if nm == "inner":
            fs = lambda xx, b=x["sup"]: M4.border_ys(b, xx); fd = lambda xx, b=x["deep"]: M4.border_ys(b, xx)
        else:
            a1, c1 = np.polyfit(np.asarray(x["sup"]["xs"], float), np.asarray(x["sup"]["ys"], float), 1)
            a2, c2 = np.polyfit(np.asarray(x["deep"]["xs"], float), np.asarray(x["deep"]["ys"], float), 1)
            fs = lambda xx, a=a1, c=c1: a * xx + c; fd = lambda xx, a=a2, c=c2: a * xx + c
        v = [_line_fl(e, fs, fd, x["ppm"]) for e in used]; v = [q for q in v if q == q]
        r["fl_" + nm] = float(np.median(v)) if len(v) >= 3 else np.nan
    return r


# ---------------------------------------------------------------- all members -> content-addressed cache
def recsv_by_hash(src, dst, n2h):
    lines = open(src, "rb").read().decode("utf-8").split("\n")
    out = [lines[0]]
    for ln in lines[1:]:
        if not ln: out.append(ln); continue
        k, rest = ln.split(",", 1); out.append(n2h[k] + "," + rest)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    open(dst, "wb").write("\n".join(out).encode("utf-8"))


def build_cache(paths, maps_dir, ruler_csv, cache, log):
    n2h = {os.path.basename(p): hashlib.sha256(open(p, "rb").read()).hexdigest() for p in paths}
    rul = M4.read_ruler(ruler_csv)
    tmp = os.path.join(cache, "_runs")
    t0 = time.time()
    for tree, var in VAR.items():
        for g, name, kw in CFG:
            od = os.path.join(tmp, tree, g, name)
            M4.run_dir(maps_dir, ruler_csv, od, M4.Opts(**{**BASE_OPTS, **kw, **var}), log=lambda m: None)
            for f in ("pred", "debug", "fascicles", "local"):
                if os.path.exists(os.path.join(od, f + ".csv")):
                    recsv_by_hash(os.path.join(od, f + ".csv"), os.path.join(cache, tree, g, name, f + ".csv"), n2h)
            log("members %s %s/%s done %.0fs" % (tree, g, name, time.time() - t0))
    tex = {"off": texture_rows(maps_dir, rul, dict(BASE_OPTS)), "F": texture_rows(maps_dir, rul, dict(BASE_OPTS, apo_rescue=True))}
    tex["rescue"] = tex["F"]                                                           # off + apo_rescue == F for the texture (same opts)
    for tree, k in (("T_off", "off"), ("T_F", "F")):
        for nm, kk in (("tex_test.csv", k), ("tex_test_rescue.csv", "rescue")):
            p = os.path.join(tmp, tree + "_" + nm); tex[kk].to_csv(p, index=False, lineterminator="\n")
            recsv_by_hash(p, os.path.join(cache, tree, nm), n2h)
    log("texture done %.0fs" % (time.time() - t0))
    # rawR = T_off R member + rescue texture blend 0.5 (tricks.apply_tricks + write_variant_run)
    sys.path.insert(0, HERE); import lib_chain as LC
    od = os.path.join(tmp, "T_off", "07i", "R")
    f2 = LC.apply_tricks(LC.load_set(od), tex["rescue"], 0.5).set_index("image_id")
    pred = pd.read_csv(os.path.join(od, "pred.csv"), dtype={"image_id": str})
    with open(os.path.join(tmp, "rawR.csv"), "w", newline="\n", encoding="utf-8") as fh:
        fh.write("image_id,pa_deg,fl_mm,mt_mm\n")
        for r in pred.itertuples(index=False):
            pa = f2.pa.get(r.image_id, r.pa_deg); fl = f2.fl.get(r.image_id, r.fl_mm)
            fh.write("%s,%.4f,%.4f,%.4f\n" % (r.image_id, pa, fl, r.mt_mm))
    recsv_by_hash(os.path.join(tmp, "rawR.csv"), os.path.join(cache, "rawR_pred.csv"), n2h)
    # D1 candidates (T1200) + FL end reads (all)
    opts = M4.Opts(**dict(BASE_OPTS, local_out=True, apo_rescue=True))
    d1, rows = {}, []
    by_name = {os.path.basename(p): p for p in paths}
    from PIL import Image
    for rid in sorted(rul):
        r = rul[rid]; st = M4._stem(rid)
        apo, fasc = M4.load_map(maps_dir, st, "apo"), M4.load_map(maps_dir, st, "fasc")
        if apo is None and fasc is None: continue        # step 4: not painted (not measurable), no member row
        img = np.asarray(Image.open(by_name[rid]).convert("L"))
        o = M4.measure_image(apo, fasc, float(r["px_per_mm"]), (r["roi_l"], r["roi_t"], r["roi_r"], r["roi_b"]), r["layout"], opts, want_geom=True, img_u8=img, iid=rid)
        g = o.get("geom") or {}
        x = dict(cand=o["fascs"], used=[int(e.get("used", 0)) for e in o["fascs"]], dbg=o["dbg"], ppm=float(r["px_per_mm"]), sup=g.get("sup"), deep=g.get("deep"))
        if r["layout"] == T12:
            d1[n2h[rid]] = dict(cand=[dict(depth=e["depth"], fl_mm=e["fl_mm"]) for e in x["cand"]], used=x["used"])
        q = fl_reads(x)
        if q: rows.append(dict(image_id=n2h[rid], **q))
    pickle.dump(d1, open(os.path.join(cache, "d1_cands.pkl"), "wb"), protocol=4)
    pd.DataFrame(rows, columns=["image_id", "stored_fl", "fl_inner", "fl_straight"]).to_csv(os.path.join(cache, "fl_ends_test.csv"), index=False, lineterminator="\n")
    pd.DataFrame({"sha256": sorted(n2h.values())}).to_csv(os.path.join(cache, "index.csv"), index=False, lineterminator="\n")
    log("cands + FL ends done %.0fs" % (time.time() - t0))
    return time.time() - t0
