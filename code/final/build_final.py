"""PB_CLEAN from one command (step 2 of notes/PLAN-clean-rebuild.md, Stage A: from the per-image member outputs).
  python code/final/build_final.py --images <folder> --out <csv> [--work <dir>] [--cache <member cache dir>] [--ocr-template-images <test folder>]
Prediction path (no label file, no manifest, no ruler table, no test-id table is read):
  1. ruler (code/final/ruler.py, copy of code/ruler/ruler.py): layout, px/mm, ROI and SCENE GROUPS by picture content (group_mode="content")
     -> <work>/manifest.csv. Every run / pool step below uses these groups.
  2. muscle tags (code/final/tags.py): automatic on-screen text reader, word templates cut at run time from 10 test images found by sha256
     (params/ocr_proto.json) -> <work>/auto_tags.csv
  3. member outputs: Stage A looks every input image up by the sha256 of its file bytes in the content-addressed member cache
     (made by offline/make_cache.py from the audit40 trees; Stage B will run painter + measure instead) -> <work>/stage/
  4. chain (lib_chain.Tree.run) on trees T_off and T_F: frozen calibrators, N2/N3/N4/P1/P3, ens11, F1, survival add-back, G6 Siemens GM/RF shift
  5. tail (lib_chain.tail): G6C, G6CL, G6C5, D1, D1_PA (T1200 rows by layout)       = D1_PA_CLEAN
  6. bundle (lib_chain.bundle): T1088 FL = PEXT top-up, T1200 FL = scene mean          = PB_CLEAN
Output rows are sorted by file name; image_id = file name."""
import os, sys, time, json, hashlib, argparse, threading
T0 = time.time()
print("BOOT", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "build_final.py", flush=True)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
if "--weights" in sys.argv:
    import torch  # noqa: F401,E402  (Windows: torch must load its DLLs before pandas / scipy, else WinError 1114)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import ruler as RL  # noqa: E402
import tags as TG  # noqa: E402
import lib_chain as LC  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--images", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--work", default=None); ap.add_argument("--cache", default=os.path.join(HERE, "..", "..", "member_cache"), help="Stage A member cache (default: member_cache/ of this package)")
ap.add_argument("--ocr-template-images", default=None, help="folder searched (by sha256) for the 10 competition test images the muscle-tag word templates are cut from; needed only when --images does not hold them all (subset or new images). See params/ocr_proto.json")
ap.add_argument("--weights", default=None, help="Stage B: folder with apo_best.pt, v2_fasc_best.pt, v3_fasc_best.pt -> paint + measure from the raw images (ignores --cache)")
ap.add_argument("--maps", default=None, help="Stage B from existing maps (<stem>_apo.png + <stem>_fasc.png per image, e.g. the original GPU maps averaged by offline/average_v23.py): measure only, no painting (ignores --cache and --weights)")
ap.add_argument("--paint-device", choices=("cpu", "cuda"), default="cpu", help="Stage B painter device (default cpu, float32). cuda + --paint-amp fp16 = the original GPU maps' arithmetic (code/seg/infer.py)")
ap.add_argument("--paint-amp", choices=("none", "fp16"), default="none", help="Stage B painter float16 autocast (CUDA only; default none)")
ap.add_argument("--t1088-pa-undo", action="store_true", help="step 3: R50b2 T1088 PA chain undo (indicator + fl-clip), computed from this run's T_off stages, applied to layout telemed_1088x644_tif_lticks PA only")
ap.add_argument("--tel-pool", choices=("fl88", "pa", "both"), default=None, help="idea 4 (runs/rebuild/ideas): content-group (size 5) mean of T1088 FL (fl88), Telemed PA (pa) or both, applied last")
ap.add_argument("--sie-refit", action="store_true", help="idea 3 (runs/rebuild/ideas, FAILED its home bar): Siemens PA += (w-1) * (T_F g1 ens11 - N5b PA), w from params/sie_refit.json")
ap.add_argument("--frozen-anchors", nargs="?", const=os.path.join(HERE, "params", "anchors.json"), default=None, help="audit s4b: take every per-layout folder statistic of the chain from the frozen table (default params/anchors.json, made once from the full test folder, label-free); the folder's own statistic only for groups the table lacks. Scene statistics stay with the scene. Full test folder: same bytes as without the option")
ap.add_argument("--write-anchors", default=None, help="offline: run on the full test folder with --t1088-pa-undo and store every per-layout folder statistic in this JSON (the table read by --frozen-anchors)")
A = ap.parse_args()
assert not (A.frozen_anchors and A.write_anchors), "--frozen-anchors and --write-anchors exclude each other"
WORK = A.work or os.path.splitext(A.out)[0] + "_work"
os.makedirs(WORK, exist_ok=True)
LOGF = open(os.path.join(WORK, "build.log"), "w", newline="\n")
STATE = {"stage": "start"}


def P(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True); LOGF.write(s + "\n"); LOGF.flush()


def heartbeat():
    while True:
        time.sleep(60)
        try:
            import psutil; rss = psutil.Process().memory_info().rss / 2 ** 20
        except Exception:
            rss = float("nan")
        P("HEARTBEAT stage=%s elapsed=%.0fs rss=%.0fMB" % (STATE["stage"], time.time() - T0, rss))


threading.Thread(target=heartbeat, daemon=True).start()
sha = lambda b: hashlib.sha256(b).hexdigest()
P("code sha256:", {f: sha(open(os.path.join(HERE, f), "rb").read())[:16] for f in ("build_final.py", "lib_chain.py", "tags.py", "ruler.py")})
if A.frozen_anchors:
    _aj = json.load(open(A.frozen_anchors, encoding="utf-8"))
    LC.ANCH["mode"] = "frozen"; LC.ANCH["tab"] = _aj["values"]
    P("frozen anchors: %s sha %s | %d values | source %s" % (A.frozen_anchors, sha(open(A.frozen_anchors, "rb").read())[:8], len(_aj["values"]), _aj.get("source")))
elif A.write_anchors:
    LC.ANCH["mode"] = "record"

# ---------------------------------------------------------------- 1. ruler + content scene groups
STATE["stage"] = "ruler"
paths = RL.list_images([A.images])
P("images:", len(paths), "in", A.images)
if not paths: raise SystemExit("no .tif / .tiff / .png / .jpg / .jpeg images in %s" % A.images)
# step 4 fallback: two files with the same name stem (a.tif + a.png) would share one painter map name -> copy only those files to
# <work>/_inputs/<stem>__<ext><ext>; output image_id is mapped back to the original file name. No effect when stems are unique.
NAME_BACK = {}
_stl = [os.path.splitext(os.path.basename(p))[0].lower() for p in paths]
# A file name with a comma, a double quote or a line break would break the unquoted csv files written between the stages (member cache, manifest);
# such files are staged the same way under a safe name (the original name is restored in the output). No effect on the 309 test images.
_BADCH = ',"\r\n'
_unsafe = lambda b_: any(c_ in b_ for c_ in _BADCH)
if len(set(_stl)) != len(_stl) or any(_unsafe(os.path.basename(p)) for p in paths):
    import shutil
    _dup = {s_ for s_ in _stl if _stl.count(s_) > 1}; _sd = os.path.join(WORK, "_inputs"); os.makedirs(_sd, exist_ok=True); _new = []
    for p, s_ in zip(paths, _stl):
        b_ = os.path.basename(p)
        if _unsafe(b_) or s_ in _dup:
            st_, ex_ = os.path.splitext(b_)
            if _unsafe(b_): nb_ = "%s__%s%s" % ("".join("_" if c_ in _BADCH else c_ for c_ in st_), sha(b_.encode("utf-8"))[:8], ex_)
            else: nb_ = "%s__%s%s" % (st_, ex_.lstrip(".").lower(), ex_)
            shutil.copyfile(p, os.path.join(_sd, nb_)); NAME_BACK[nb_] = b_; p = os.path.join(_sd, nb_).replace("\\", "/")
        _new.append(p)
    paths = sorted(_new, key=os.path.basename)
    P("step 4 fallback: %d files share a name stem or have a comma / quote / line break in the name, staged as %s" % (len(NAME_BACK), sorted(NAME_BACK)))
recs, thumbs, extras, groups, bad = RL.analyze_many(paths, "test", group_mode="content")
RL.write_csv(recs, os.path.join(WORK, "manifest.csv"))
ru = pd.DataFrame(recs).set_index("image_id")
P("ruler: layouts %s | content groups %d (sizes %s) | status %s | %.0fs" % (ru.layout.value_counts().to_dict(), len(groups),
  pd.Series(groups).value_counts().sort_index().to_dict(), ru.status.value_counts().to_dict(), time.time() - T0))

# ---------------------------------------------------------------- 2. muscle tags
STATE["stage"] = "tags"
items = [(r["image_id"], p, r["layout"], (r["roi_l"], r["roi_t"], r["roi_r"], r["roi_b"])) for r, p in zip(recs, paths)]
_tpl = RL.list_images([A.ocr_template_images]) if A.ocr_template_images else []
if LC.ANCH["mode"] == "frozen" and isinstance(LC.ANCH["tab"].get(TG.PRESET_KEY), dict) and any(l == TG.SIE and TG.roi_ok(r_) for _, _, l, r_ in items):
    # anchors.json stores no pixels for this statistic: rebuild the frozen Siemens preset-line median from its test images (by sha256)
    _spec = LC.ANCH["tab"][TG.PRESET_KEY]
    LC.ANCH["tab"][TG.PRESET_KEY] = TG.rebuild_preset(_spec, [p for _, p, _, _ in items] + _tpl)
    P("frozen anchors: %s rebuilt from %d Siemens test images (sha256 checked)" % (TG.PRESET_KEY, _spec["n_images"]))
tags = TG.auto_tags(items, LC.a_arr, _tpl)
pd.DataFrame({"image_id": list(tags), "muscle_onscreen": list(tags.values())}).to_csv(os.path.join(WORK, "auto_tags.csv"), index=False, lineterminator="\n")
P("tags:", pd.Series(tags).value_counts().to_dict(), "| %.0fs" % (time.time() - T0))

# ---------------------------------------------------------------- 3a. Stage B: painter + measure members from the raw images -> member cache in <work>
if A.weights or A.maps:
    import members as MB
    STATE["stage"] = "paint"
    # step 4 fallback: paint + measure only measurable images (layout, px/mm, ROI), one per distinct file content. On the 309 test images
    # this is every image (bpaths == paths), so the default output is unchanged.
    _seen, bpaths = set(), []
    for p, r in zip(paths, recs):
        h_ = sha(open(p, "rb").read())
        if MB.measurable(r) and h_ not in _seen: _seen.add(h_); bpaths.append(p)
    if len(bpaths) != len(paths): P("step 4 fallback: Stage B paints %d of %d images (others: not measurable or same bytes as another file)" % (len(bpaths), len(paths)))
    if not bpaths:
        # step 4 fallback: no measurable image in this folder -> nothing to paint or measure; an empty member cache is written (a later Stage A run, e.g. blend_public --ours-build, reads it)
        P("step 4 fallback: Stage B has no measurable image in this folder (%d files): nothing to paint or measure, every image gets a safety-net row" % len(paths))
        A.cache = os.path.join(WORK, "member_cache"); os.makedirs(A.cache, exist_ok=True)
        open(os.path.join(A.cache, "index.csv"), "w", newline="\n").write("sha256\n")
    else:
        if A.maps:
            _maps, tp = A.maps, 0.0
            _miss = [p for p in bpaths if not all(os.path.exists(os.path.join(_maps, "%s_%s.png" % (os.path.splitext(os.path.basename(p))[0], k))) for k in ("apo", "fasc"))]
            if _miss: raise SystemExit("--maps: %d images have no apo / fasc map in %s: %s" % (len(_miss), _maps, _miss[:5]))
            P("Stage B from existing maps %s (no painting)" % _maps)
        else:
            _maps = os.path.join(WORK, "maps")
            tp = MB.paint(bpaths, A.weights, _maps, P, device=A.paint_device, amp=(A.paint_amp == "fp16"))
        STATE["stage"] = "members"
        A.cache = os.path.join(WORK, "member_cache")
        tm = MB.build_cache(bpaths, _maps, os.path.join(WORK, "manifest.csv"), A.cache, P)
        P("Stage B: painter %.1f s/image, members %.1f s/image | %.0fs" % (tp, tm / len(paths), time.time() - T0))

# ---------------------------------------------------------------- 3. member outputs by content hash
STATE["stage"] = "stage"
h2n = {}
for p in paths:
    h2n.setdefault(sha(open(p, "rb").read()), []).append(os.path.basename(p))   # identical-byte files share one member result
known = set(pd.read_csv(os.path.join(A.cache, "index.csv")).sha256)
miss = [n for h, ns in h2n.items() if h not in known for n in ns]
if miss and A.weights:
    P("step 4 fallback: %d images have no member outputs (not measurable), they get safety-net rows: %s" % (len(miss), miss[:10]))
elif miss:
    # Stage A on a cache made by an earlier --weights run (blend_public --ours-build, second run): images that run could not measure (the same rule as
    # Stage B: no layout / px-per-mm / ROI) are not in that cache by design and get the same safety-net rows. A MEASURABLE image missing from the cache
    # is still refused.
    import members as MB
    _meas = {}
    for p_, r_ in zip(paths, recs):
        h_ = sha(open(p_, "rb").read()); _meas[h_] = _meas.get(h_, False) or bool(MB.measurable(r_))
    _bad = [n for h, ns in h2n.items() if h not in known and _meas.get(h, False) for n in ns]
    if _bad:
        raise SystemExit("Stage A: %d input images are not in the member cache (Stage B painter + measure needed): %s" % (len(_bad), _bad[:5]))
    P("step 4 fallback (Stage A): %d images have no member outputs (not measurable, as in the --weights run), they get safety-net rows: %s" % (len(miss), miss[:10]))
STAGE = os.path.join(WORK, "stage"); os.makedirs(STAGE, exist_ok=True)


def restage(src, dst):
    lines = open(src, "rb").read().decode("utf-8").split("\n")
    body = []
    for ln in lines[1:]:
        if not ln: continue
        k, rest = ln.split(",", 1)
        for n in h2n.get(k, ()): body.append((n, rest))
    body.sort(key=lambda t: t[0])
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    open(dst, "wb").write(("\n".join([lines[0]] + [a + "," + b for a, b in body]) + "\n").encode("utf-8"))


import pickle  # noqa: E402
for dp, dn, fn in os.walk(A.cache):
    for f in fn:
        s = os.path.join(dp, f); rel = os.path.relpath(s, A.cache)
        if f.endswith(".csv") and f != "index.csv":
            restage(s, os.path.join(STAGE, rel))
        elif f.endswith(".pkl"):
            o = pickle.load(open(s, "rb"))
            pickle.dump({n: v for k, v in o.items() for n in h2n.get(k, ())}, open(os.path.join(STAGE, rel), "wb"), protocol=4)
P("stage: member outputs for %d images | %.0fs" % (sum(map(len, h2n.values())), time.time() - T0))

NOMEM = not any(h_ in known for h_ in h2n)   # no input image has member outputs (every image unmeasurable / unknown): the chain has nothing to run on; never the case on the 309 test images
if NOMEM:
    P("step 4 fallback: no input image has member outputs: chain, tail and bundle skipped, every image gets a safety-net row")
    fin, pb = b"", b"image_id,pa_deg,fl_mm,mt_mm\n"
else:
    # ---------------------------------------------------------------- 4. chain on both trees
    G6 = {}
    for tree in ("T_off", "T_F"):
        STATE["stage"] = "chain_" + tree
        G6[tree] = LC.Tree(STAGE, tree, ru, tags, P).run(os.path.join(WORK, "chain", tree))
        P("chain %s: G6 sha %s | %.0fs" % (tree, sha(open(G6[tree], "rb").read())[:8], time.time() - T0))

    # ---------------------------------------------------------------- 5. tail -> D1_PA_CLEAN
    STATE["stage"] = "tail"
    fin = LC.tail(G6["T_off"], G6["T_F"], STAGE, ru, os.path.join(WORK, "final") + os.sep, P)
    P("D1_PA_CLEAN sha256", sha(fin))

    # ---------------------------------------------------------------- 6. bundle -> PB_CLEAN
    STATE["stage"] = "bundle"
    pb = LC.bundle(fin, STAGE, ru, P)
d = pd.read_csv(__import__("io").BytesIO(pb))
VCOL = ["pa_deg", "fl_mm", "mt_mm"]
safety = None
if LC.ANCH["mode"] == "record":   # safety-net medians of the full test folder (per layout family and over all rows), for --frozen-anchors
    _fam = ru["layout"].reindex(d["image_id"]).fillna("unknown").astype(str).str.replace("_hflip", "", regex=False).to_numpy()
    for c in VCOL:
        _v = d[c].to_numpy(float); _ok = np.isfinite(_v)
        if _ok.any(): LC.a_val("safety|all|%s" % c, float(np.median(_v[_ok])))
        for u in sorted(set(_fam) - {"unknown"}):
            if (_ok & (_fam == u)).any(): LC.a_val("safety|%s|%s" % (u, c), float(np.median(_v[_ok & (_fam == u)])))
if not (len(d) == len(paths) and np.isfinite(d[VCOL].to_numpy(float)).all()):
    # step 4 safety net (never used on the 309 test images): an image with a missing or non-finite value gets, per column, the median of
    # this run's finite rows of the same layout (hflip folded), else of all finite rows, else measure40.GLOBAL_FALLBACK (declared in PARAMS.md).
    import measure40 as M4
    names = [os.path.basename(p) for p in paths]
    d = d.drop_duplicates("image_id").set_index("image_id").reindex(names)
    fam = ru["layout"].reindex(names).fillna("unknown").astype(str).str.replace("_hflip", "", regex=False).to_numpy()
    V = d[VCOL].to_numpy(float); ok = np.isfinite(V); filled = {}
    for i in np.where(~ok.all(1))[0]:
        for j, c in enumerate(VCOL):
            if ok[i, j]: continue
            src = ok[:, j] & (fam == fam[i]) & (fam[i] != "unknown")
            if LC.a_has("safety|%s|%s" % (fam[i], c)) or (not src.any() and LC.a_has("safety|all|%s" % c)):   # --frozen-anchors: test-folder median of the layout, else of all rows
                V[i, j] = LC.a_val("safety|%s|%s" % (fam[i] if LC.a_has("safety|%s|%s" % (fam[i], c)) else "all", c), float("nan")); continue
            src = src if src.any() else ok[:, j]
            V[i, j] = float(np.median(V[src, j])) if src.any() else float(M4.GLOBAL_FALLBACK[c.split("_")[0]])
        filled[names[i]] = fam[i]
    d[VCOL] = np.round(V, 4); d = d.reset_index()
    safety = dict(rows=len(filled), images=filled)
    P("step 4 safety net: %d rows filled from layout / run medians: %s" % (len(filled), filled))
d = d.sort_values("image_id", kind="stable")

# ---------------------------------------------------------------- 7. optional: T1088 PA chain undo (R50b2)
undo = None
if A.t1088_pa_undo and not NOMEM:
    STATE["stage"] = "t1088_pa_undo"
    pb_sha = sha(d.to_csv(index=False, lineterminator="\n", float_format="%.4f").encode())
    dI, dC = LC.Tree(STAGE, "T_off", ru, tags, P).t1088_pa_undo(os.path.join(WORK, "chain", "T_off"), os.path.join(WORK, "chain", "T_off", "G3_a.csv"))
    m88 = (ru["layout"].reindex(d["image_id"]) == LC.T88).to_numpy()
    dd = (dI + dC).reindex(d["image_id"]).to_numpy(float)
    nbad = int((m88 & ~np.isfinite(dd)).sum())
    if nbad: P("T1088 PA undo: %d rows with no finite undo value keep their PB_CLEAN PA" % nbad)
    dd = np.where(np.isfinite(dd), dd, 0.0)
    d.loc[m88, "pa_deg"] = d["pa_deg"].to_numpy(float)[m88] + dd[m88]
    undo = dict(pb_clean_sha256=pb_sha, rows=int(m88.sum()), mean=float(dd[m88].mean()), dI_mean=float(dI.reindex(d["image_id"])[m88].mean()), dC_mean=float(dC.reindex(d["image_id"])[m88].mean()))
    P("T1088 PA undo: PB_CLEAN sha %s | rows %d | mean dPA %+.4f (indicator %+.4f, fl clip %+.4f) | %.0fs" % (pb_sha[:8], undo["rows"], undo["mean"], undo["dI_mean"], undo["dC_mean"], time.time() - T0))
# ---------------------------------------------------------------- 8. optional idea options (off by default; default output unchanged)
ideas = {}
if A.sie_refit and not NOMEM:
    STATE["stage"] = "sie_refit"
    w = float(json.load(open(os.path.join(HERE, "params", "sie_refit.json"), encoding="utf-8"))["pa_ensw"])
    rdc = lambda f: pd.read_csv(os.path.join(WORK, "chain", "T_F", "a_g1", f), dtype={"image_id": str}).set_index("image_id")["pa_deg"]
    Dpa = (rdc("ens11.csv") - rdc("N5b.csv")).reindex(d["image_id"]).to_numpy(float)
    ms = (ru["layout"].reindex(d["image_id"]) == LC.SIE).to_numpy() & np.isfinite(Dpa)
    d.loc[ms, "pa_deg"] = np.clip(d["pa_deg"].to_numpy(float)[ms] + (w - 1.0) * Dpa[ms], 3.0, 45.0)
    ideas["sie_refit"] = dict(w=w, rows=int(ms.sum()))
    P("idea 3 sie-refit: w %.2f rows %d mean |dPA| %.4f" % (w, int(ms.sum()), float(np.abs((w - 1.0) * Dpa[ms]).mean())))
if A.tel_pool:
    STATE["stage"] = "tel_pool"
    lay_ = ru["layout"].reindex(d["image_id"]).to_numpy(); vg_ = ru["video_group"].reindex(d["image_id"])
    in5 = (vg_.map(vg_.value_counts()) == 5).to_numpy()
    jobs = []
    if A.tel_pool in ("fl88", "both"): jobs.append(("fl_mm", in5 & (lay_ == LC.T88)))
    if A.tel_pool in ("pa", "both"): jobs.append(("pa_deg", in5 & np.isin(lay_, [LC.T88, LC.T12])))
    for col, m in jobs:
        v = pd.Series(d[col].to_numpy(float), index=vg_.index)
        mean_ = v.groupby(vg_.to_numpy()).transform("mean").to_numpy()
        old = d[col].to_numpy(float).copy(); d.loc[m, col] = mean_[m]
        mv = np.abs(d[col].to_numpy(float) - old)[m]
        ideas["tel_pool_" + col] = dict(rows_in=int(m.sum()), rows_moved=int((mv > 5e-5).sum()), mean_abs=float(mv.mean()), max_abs=float(mv.max()))
        P("idea 4 tel-pool %s: rows %d moved %d mean |d| %.4f max %.4f" % (col, int(m.sum()), int((mv > 5e-5).sum()), mv.mean(), mv.max()))
if NAME_BACK:
    d["image_id"] = d["image_id"].map(lambda x: NAME_BACK.get(x, x)); d = d.sort_values("image_id", kind="stable")
out = d.to_csv(index=False, lineterminator="\n", float_format="%.4f").encode()
os.makedirs(os.path.dirname(os.path.abspath(A.out)), exist_ok=True)
open(A.out, "wb").write(out)
P("WROTE", A.out, "rows", len(d), "sha256", sha(out), "| total %.0fs" % (time.time() - T0))
anch = None
if LC.ANCH["mode"] == "frozen":
    anch = dict(file=A.frozen_anchors, sha256=sha(open(A.frozen_anchors, "rb").read()), from_table=LC.ANCH["hit"], from_folder=LC.ANCH["miss"])
    P("frozen anchors: statistics taken from the table %s | from this folder (group not in the table) %s" % (LC.ANCH["hit"], LC.ANCH["miss"] or "none"))
if LC.ANCH["mode"] == "record":
    assert A.t1088_pa_undo, "--write-anchors needs --t1088-pa-undo (the g1f0 chain anchors)"
    _doc = dict(what="per-layout folder statistics of the clean chain, read by build_final.py --frozen-anchors (audit s4b). Label-free; no leaderboard value.",
                source="full test folder: %d images, layouts %s" % (len(paths), ru.layout.value_counts().sort_index().to_dict()), out_sha256=sha(out),
                made_by="build_final.py --t1088-pa-undo --write-anchors", values=dict(sorted(LC.ANCH["tab"].items())))
    if TG.PRESET_KEY in _doc["values"]:   # no pixels in the table: sha256 of the source images + of the median (tags.preset_spec)
        _doc["values"][TG.PRESET_KEY] = TG.preset_spec([p for _, p, l, _ in items if l == TG.SIE], _doc["values"][TG.PRESET_KEY])
    os.makedirs(os.path.dirname(os.path.abspath(A.write_anchors)), exist_ok=True)
    _vals = _doc.pop("values")           # one line per value; floats are written with repr, so they read back bit-exact
    _txt = "{" + chr(10) + "".join(" %s: %s,%s" % (json.dumps(k), json.dumps(v), chr(10)) for k, v in _doc.items())
    _txt += ' "values": {' + chr(10) + ("," + chr(10)).join("  %s: %s" % (json.dumps(k), json.dumps(v)) for k, v in _vals.items()) + chr(10) + " }" + chr(10) + "}" + chr(10)
    open(A.write_anchors, "wb").write(_txt.encode("utf-8"))
    P("WROTE anchors", A.write_anchors, "values", len(LC.ANCH["tab"]), "sha256", sha(open(A.write_anchors, "rb").read()))
json.dump(dict(out=A.out, sha256=sha(out), d1_pa_clean_sha256=sha(fin), n=len(d), t1088_pa_undo=undo, **({"safety_net": safety} if safety else {}), **({"stem_staged": NAME_BACK} if NAME_BACK else {}), seconds=round(time.time() - T0, 1), **({"ideas": ideas} if ideas else {}), **({"frozen_anchors": anch} if anch else {})),
          open(os.path.join(WORK, "result.json"), "w", newline="\n"), indent=1)
