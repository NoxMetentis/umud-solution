"""Clean chain from per-image member outputs to D1_PA_CLEAN (prediction path; no label, manifest, ruler table or id table is read here).
Every function is a copy of the original with the same arithmetic; the source is named in each docstring. Differences from the originals:
  * calibrator params are frozen JSON files (code/final/params/calib/...) instead of a run-time PA refit that joined user clicks by test image id;
  * layout and scene groups ('video_group') come from the fresh content-mode ruler run of the input folder (argument `ru`);
  * muscle tags come from code/final/tags.py (automatic, rename-proof);
  * T1200 rows are selected by layout (build65 used a fixed list of 90 ids)."""
import csv, io, json, math, os, statistics as S
from decimal import Decimal
import numpy as np
import pandas as pd
from scipy.stats import theilslopes

HERE = os.path.dirname(os.path.abspath(__file__))
PARAMS = os.path.join(HERE, "params")

# ---------------------------------------------------------------- constants (sources in params/PARAMS.md)
SIE, LUM, T12, T88 = "siemens_1200x800_tif_rticks", "lumify_1200x800_png_lticks", "telemed_1200x800_tif_lticks", "telemed_1088x644_tif_lticks"
STR = (SIE, LUM, T12)
R_G1 = {SIE: 1.12, LUM: 0.84, T12: 0.907}                 # g1_07w.R_G1 (device geometry)
SUPPORT_MAX, Q_THR = 150.5972, 0.8583                     # g1_07w (stored constants)
PHYS_FL_RATIO = 1.0696                                    # physiological FL ratio constant of the chain (expert data)
SHRINK_B = 0.897                                          # indicator calibrator f1 B
LITSHIFT = {SIE + "/rf": -0.7272, SIE + "/gm": -0.6823}   # chain68 --gate literal
LUM_STRETCH = 0.933 / 0.846                               # tail68 G6CL
T1200_PA_SHIFT = Decimal("-0.54")                         # build65
PEXT_MIN_RUNS = 5                                         # new-image robustness guard (test folder: 10 T1088 scene groups, so never active there)
MEMBERS = ["H0", "T1", "T2", "T3", "MB", "V1", "V2", "V3", "N1", "R"]
ROOT_OF = {"H0": "07d", "T1": "07d", "T2": "07d", "T3": "07d", "MB": "07f", "V1": "07f", "V2": "07f", "V3": "07f", "N1": "07h", "R": "07i"}
ENS = ["T1", "T2", "T3", "MB", "V1", "V2", "V3", "N1", "N2", "N3"]

# ---------------------------------------------------------------- folder anchors (option --frozen-anchors; params/PARAMS.md)
# Every statistic that the chain takes over the layout rows (or layout/muscle rows) of the input folder passes through a_val / a_grp / a_arr.
#   mode None     (default): the folder's own statistic, unchanged arithmetic.
#   mode "record" (offline, build_final --write-anchors): the folder's own statistic, also stored in ANCH["tab"].
#   mode "frozen" (build_final --frozen-anchors): the stored value (params/anchors.json, made once from the full test folder, label-free);
#                 the folder's own statistic only for groups the table lacks (new layouts, new muscle groups).
# Scene statistics (P3 / PPOOL / run slopes: frames of one 5-frame scene) are never frozen: they belong to the scene, not to the folder.
ANCH = {"mode": None, "tab": {}, "hit": {}, "miss": {}}


def _a_cnt(which, key):
    f = key.split("|")[0]; ANCH[which][f] = ANCH[which].get(f, 0) + 1


def a_has(key):
    return ANCH["mode"] == "frozen" and key in ANCH["tab"]


def a_val(key, v):
    """scalar folder statistic v"""
    m = ANCH["mode"]
    if m is None: return v
    if m == "record":
        if np.isfinite(v): ANCH["tab"][key] = float(v)
        return v
    if key in ANCH["tab"]:
        _a_cnt("hit", key); return ANCH["tab"][key]
    _a_cnt("miss", key); return v


def a_arr(key, v):
    """array folder statistic v (the Siemens preset-line median crop of tags.py)"""
    m = ANCH["mode"]
    if m is None: return v
    if m == "record":
        ANCH["tab"][key] = np.asarray(v, float).tolist(); return v
    if key in ANCH["tab"]:
        _a_cnt("hit", key); return np.asarray(ANCH["tab"][key], float)
    _a_cnt("miss", key); return v


def a_grp(prefix, groups, vals):
    """per-group folder statistic, already broadcast to the rows (pandas transform); groups = one label per row"""
    m = ANCH["mode"]
    if m is None: return vals
    g = np.asarray(groups, dtype=object); arr = np.asarray(vals, float); new = arr.copy()
    for u in pd.unique(g):
        key = "%s|%s" % (prefix, u); rows = np.where(g == u)[0]
        if m == "record":
            if np.isfinite(arr[rows[0]]): ANCH["tab"][key] = float(arr[rows[0]])
        elif key in ANCH["tab"]:
            new[rows] = ANCH["tab"][key]; _a_cnt("hit", key)
        else:
            _a_cnt("miss", key)
    if m == "record": return vals
    return pd.Series(new, index=vals.index) if isinstance(vals, pd.Series) else new


# ---------------------------------------------------------------- calibrate.py (apply side only)
TARGETS = ("pa_deg", "fl_mm", "mt_mm")
PRED_COL = {"pa_deg": "pa", "fl_mm": "fl", "mt_mm": "mt"}
MODE = {"pa_deg": "add", "fl_mm": "log", "mt_mm": "log"}
FEATURES = ["pa", "fl", "mt", "ratio", "ext", "pa_sd", "fl_sd", "n_used", "ppm", "h_mm"]
RANGES = {"pa_deg": (3.0, 45.0), "fl_mm": (20.0, 250.0), "mt_mm": (5.0, 60.0)}


def physio_clip(vals, target):
    lo, hi = RANGES[target]
    v = np.asarray(vals, dtype=float)
    n = int(np.sum((v < lo) | (v > hi)))
    return np.clip(v, lo, hi), n


def load_set(d):
    """calibrate.load_set"""
    pred = pd.read_csv(os.path.join(d, "pred.csv"), dtype={"image_id": str})
    dbg = pd.read_csv(os.path.join(d, "debug.csv"), dtype={"image_id": str})
    fas = pd.read_csv(os.path.join(d, "fascicles.csv"), dtype={"image_id": str})
    ext = fas[fas["used"] == 1].groupby("image_id")["ext_frac"].mean().rename("ext")
    roi = dbg["roi"].astype(str).str.split(expand=True).apply(pd.to_numeric, errors="coerce")
    dbg = dbg.assign(h_mm=(roi[3] - roi[1]) / dbg["ppm"])
    df = pred.rename(columns={"pa_deg": "pa", "fl_mm": "fl", "mt_mm": "mt"})
    df = df.merge(dbg[["image_id", "ppm", "n_used", "pa_sd_deg", "fl_sd_mm", "h_mm"]], on="image_id", how="inner")
    df = df.merge(ext, left_on="image_id", right_index=True, how="left")
    df = df.rename(columns={"pa_sd_deg": "pa_sd", "fl_sd_mm": "fl_sd"})
    df["ratio"] = df["fl"] * np.sin(np.deg2rad(df["pa"])) / df["mt"]
    df = df.dropna(subset=["pa", "fl", "mt"]).reset_index(drop=True)
    return df[["image_id", *FEATURES]]


def _tree_pred(tree, cols):
    n = len(next(iter(cols.values())))
    if "v" in tree:
        return np.full(n, tree["v"])
    m = cols[tree["f"]] <= tree["t"]
    return np.where(m, _tree_pred(tree["l"], cols), _tree_pred(tree["r"], cols))


def _apply_model_orig(par, df, target):
    """calibrate.apply_model"""
    p = df[PRED_COL[target]].to_numpy(float)
    c = par["cand"]
    if c == 0:
        return p.copy()
    if c == 1:
        return p + par["offset"]
    if c == 2:
        return p * par["ratio"]
    imp = par["impute"]
    if c == 3:
        z = np.full(len(p), par["intercept"])
        for f, mu, sd, b in zip(par["feat"], par["mean"], par["std"], par["beta"]):
            v = df[f].to_numpy(float).copy()
            v[~np.isfinite(v)] = imp[f]
            z = z + b * np.clip((v - mu) / sd, -3.0, 3.0)
    else:
        cols = {}
        for f in FEATURES:
            v = df[f].to_numpy(float).copy()
            v[~np.isfinite(v)] = imp[f]
            cols[f] = v
        z = np.full(len(p), par["init"])
        for t in par["trees"]:
            z = z + _tree_pred(t, cols)
    return p + z if MODE[target] == "add" else p * np.exp(z)


def apply_model(par, df, target):
    """indicator calibrator apply_ind (test rows: is_click = 0, i.e. expert rater)"""
    if "ind_variant" not in par:
        return _apply_model_orig(par, df, target)
    p = df[PRED_COL[target]].to_numpy(float)
    ind = df["is_click"].to_numpy(float) if "is_click" in df.columns else np.zeros(len(df))
    imp = par["impute"]
    if par["cand"] == 3:
        z = np.full(len(p), par["intercept"])
        for f, mu, sd, b in zip(par["feat"], par["mean"], par["std"], par["beta"]):
            v = df[f].to_numpy(float).copy(); v[~np.isfinite(v)] = imp[f]
            z = z + b * np.clip((v - mu) / sd, -3.0, 3.0)
        z = z + par["beta_ind"][0] * ind
        if par["ind_variant"] == "b":
            v = df["fl"].to_numpy(float).copy(); v[~np.isfinite(v)] = imp["fl"]
            z = z + par["beta_ind"][1] * ind * np.clip((v - par["fl_mean"]) / par["fl_std"], -3.0, 3.0)
    else:
        cols = {}
        for f in FEATURES:
            v = df[f].to_numpy(float).copy(); v[~np.isfinite(v)] = imp[f]
            cols[f] = v
        cols["is_click"] = ind
        z = np.full(len(p), par["init"])
        for t in par["trees"]:
            z = z + _tree_pred(t, cols)
    return p + z if MODE[target] == "add" else p * np.exp(z)


def apply_params(params, feats_df, force_cands):
    """calibrate.apply_params"""
    out = pd.DataFrame({"image_id": feats_df["image_id"]})
    for t in TARGETS:
        tp = params["targets"][t]
        c = force_cands[t]
        par = tp["model"] if c == tp["chosen"] else tp["all_models"][str(c)]
        out[t] = physio_clip(apply_model(par, feats_df, t), t)[0]
    return out


def write_pred_csv(df, path):
    with open(path, "w", newline="\n", encoding="utf-8") as f:
        f.write("image_id,pa_deg,fl_mm,mt_mm\n")
        for r in df.itertuples(index=False):
            f.write(f"{r.image_id},{r.pa_deg:.4f},{r.fl_mm:.4f},{r.mt_mm:.4f}\n")


wcsv = write_pred_csv                                     # g1_07w.wcsv has the identical format


# ---------------------------------------------------------------- tricks.py
def blend_pa(pa, tex, a):
    out = pa.copy()
    m = np.isfinite(tex) & np.isfinite(pa)
    out[m] = (1.0 - a) * pa[m] + a * tex[m]
    return out


def apply_tricks(feats, tex, a):
    """tricks.apply_tricks with b = 0"""
    f = feats.copy()
    pa = f["pa"].to_numpy(float)
    if a != 0.0 and tex is not None:
        t = f["image_id"].map(dict(zip(tex["image_id"], tex["pa_tex"]))).to_numpy(float)
        pa = blend_pa(pa, t, a)
    fl = f["fl"].to_numpy(float)
    f["pa"], f["fl"] = np.round(pa, 4), np.round(fl, 4)
    f["ratio"] = f["fl"] * np.sin(np.deg2rad(f["pa"])) / f["mt"]
    return f


def mt_raw_cands(params):
    f = {t: params["targets"][t]["chosen"] for t in ("pa_deg", "fl_mm", "mt_mm")}
    f["mt_mm"] = 0
    return f


# ---------------------------------------------------------------- g1_07w.py
def tr_pa_fl(pa, fl, r):
    pa, fl, r = np.asarray(pa, float), np.asarray(fl, float), np.asarray(r, float)
    t = np.tan(np.radians(pa))
    pt = np.degrees(np.arctan(r * t))
    with np.errstate(invalid="ignore", divide="ignore"):
        ft = fl * np.sin(np.radians(pa)) / np.sin(np.radians(pt))
    same = r == 1.0
    return np.where(same, pa, pt), np.where(same, fl, ft)


def tr_feats(f, rmap):
    f = f.copy()
    r = f["image_id"].map(rmap).fillna(1.0).to_numpy(float)
    m = r != 1.0
    if not m.any():
        return f
    pa0, fl0 = f["pa"].to_numpy(float).copy(), f["fl"].to_numpy(float).copy()
    pa1, fl1 = tr_pa_fl(pa0, fl0, r)
    t = np.tan(np.radians(pa0))
    dpa = r * (1 + t * t) / (1 + r * r * t * t)
    f.loc[m, "pa"] = pa1[m]
    f.loc[m, "fl"] = fl1[m]
    f.loc[m, "pa_sd"] = (f["pa_sd"].to_numpy(float) * dpa)[m]
    sd0 = f["fl_sd"].to_numpy(float).copy()
    f.loc[m, "fl_sd"] = (sd0 * fl1 / fl0)[m]
    f.loc[m, "ratio"] = (f["fl"] * np.sin(np.deg2rad(f["pa"])) / f["mt"])[m]
    return f


def ratio_loc(pa, fl, mtl):
    pa, fl, mtl = (np.asarray(v, float) for v in (pa, fl, mtl))
    with np.errstate(invalid="ignore", divide="ignore"):
        return fl * np.sin(np.radians(pa)) / np.where(mtl > 0, mtl, np.nan)


def consist_fallback(pred, mtl, T_=1.25, k=PHYS_FL_RATIO, allow=None):
    out = pred.copy()
    ml = pred["image_id"].map(mtl).to_numpy(float)
    r = ratio_loc(pred["pa_deg"], pred["fl_mm"], ml)
    mask = np.isfinite(r) & (r > T_)
    if allow is not None:
        mask = mask & np.asarray(allow, bool)
    with np.errstate(invalid="ignore", divide="ignore"):
        new = k * ml / np.sin(np.radians(pred["pa_deg"].to_numpy(float)))
    new = physio_clip(np.where(mask, new, 100.0), "fl_mm")[0]
    out["fl_mm"] = np.where(mask, new, pred["fl_mm"].to_numpy(float))
    return out, mask


def p1_apply(pred, q, q_thr, n4mask):
    q = np.asarray(q, float)
    mask = np.isfinite(q) & (q < q_thr) & ~np.asarray(n4mask, bool)
    out = pred.copy()
    new = physio_clip(pred["fl_mm"].to_numpy(float) * np.where(np.isfinite(q), q, 1.0), "fl_mm")[0]
    out["fl_mm"] = np.where(mask, new, pred["fl_mm"].to_numpy(float))
    return out, mask


def p3_apply(pred, groups, size=5):
    out = pred.copy()
    g = pd.Series(list(groups), index=pred.index)
    for lab, idx in g.dropna().groupby(g.dropna()).groups.items():
        if len(idx) != size:
            continue
        for c in ("pa_deg", "fl_mm", "mt_mm"):
            out.loc[idx, c] = float(np.median(pred.loc[idx, c].to_numpy(float)))
    return out


def ens11(H, Pb, N5, V, r, out_csv, akey=""):
    M = list(V)
    dpa = (H.pa_deg + sum(V[k].pa_deg for k in M)) / 11 - H.pa_deg
    lfl = np.log(((H.fl_mm + sum(V[k].fl_mm for k in M)) / 11) / H.fl_mm)
    dpa = dpa.groupby(r.video_group).transform("median"); lfl = lfl.groupby(r.video_group).transform("median")
    fixed = ((N5.fl_mm / H.fl_mm - 1).abs() > 0.02)
    dpa = dpa - a_grp("ens_dpa|" + akey, r.layout, dpa.groupby(r.layout).transform("median"))
    lfl_n = lfl.copy(); lfl_n[~fixed] = lfl[~fixed] - a_grp("ens_lfl|" + akey, r.layout[~fixed], lfl[~fixed].groupby(r.layout[~fixed]).transform("median")); lfl_n[fixed] = 0.0
    out = Pb.copy(); out["pa_deg"] = np.clip(Pb.pa_deg + dpa, 3, 45); out["fl_mm"] = np.clip(Pb.fl_mm * np.exp(lfl_n), 20, 250)
    out = out.reset_index()[["image_id", "pa_deg", "fl_mm", "mt_mm"]]
    out.to_csv(out_csv, index=False, lineterminator="\n", float_format="%.4f")
    return int(fixed.sum())


# ---------------------------------------------------------------- one tree
class Tree:
    def __init__(self, stage, tree, ru, tags, log):
        self.d = os.path.join(stage, tree); self.tree = tree; self.ru = ru; self.tags = tags; self.P = log
        self.lay = ru["layout"].to_dict()

    def run_dir(self, name):
        return os.path.join(self.d, ROOT_OF[name] if name != "RP" else "07i", name)

    def tex(self, name):
        return pd.read_csv(os.path.join(self.d, "tex_test_rescue.csv" if name == "R" else "tex_test.csv"), dtype={"image_id": str})

    def local_mt(self, g, name):
        return pd.read_csv(os.path.join(self.d, g, name, "local.csv"), dtype={"image_id": str}).set_index("image_id")["mt_vis"]

    def params(self, chain, name):
        return json.load(open(os.path.join(PARAMS, "calib", self.tree, chain, name + ".json"), encoding="utf-8"))

    def calibrate_member(self, chain, name, rmap, od):
        """indicator calibrator calibrate_member, apply side, frozen params"""
        p2 = self.params(chain, name)
        raw = load_set(self.run_dir(name))
        f2 = tr_feats(apply_tricks(raw, self.tex(name), 0.5), rmap)
        out = apply_params(p2, f2, mt_raw_cands(p2))
        p = os.path.join(od, "%s.csv" % name)
        write_pred_csv(out, p)
        return p, f2.set_index("image_id")["fl"]

    def run_chain(self, chain, od):
        """g1_07w.run_chain, mode 'g1' (chain g1: R first; chain B0: R off; chain g1f0: R first, forced-0 indicator calibrators)"""
        os.makedirs(od, exist_ok=True)
        ru = self.ru
        rmap = {i: R_G1[l] for i, l in ru["layout"].items() if l in R_G1} if chain in ("g1", "g1f0") else {}
        paths, rawfl = {}, {}
        for n in MEMBERS:
            paths[n], rawfl[n] = self.calibrate_member(chain, n, rmap, od)
        mt_h, mt_n1 = self.local_mt("07h", "H0"), self.local_mt("07h", "N1")
        for v, base, mt in (("N2", "H0", mt_h), ("N3", "N1", mt_n1)):
            q, mk = consist_fallback(pd.read_csv(paths[base]), mt)
            paths[v] = os.path.join(od, v + ".csv"); wcsv(q, paths[v])
        rq = pd.read_csv(paths["R"]); ids = list(rq["image_id"])
        pr_ = pd.read_csv(os.path.join(self.run_dir("R"), "pred.csv"), dtype={"image_id": str}).set_index("image_id")["fl_mm"]
        pp_ = pd.read_csv(os.path.join(self.run_dir("RP"), "pred.csv"), dtype={"image_id": str}).set_index("image_id")["fl_mm"]
        qmap = {i: float(pp_.loc[i] / pr_.loc[i]) for i in pr_.index}
        qs = np.array([qmap[i] for i in ids])
        vg = ru["video_group"]; cnt = vg.value_counts(); g5 = set(cnt[cnt == 5].index)
        grp = np.array([vg[i] if vg[i] in g5 else None for i in ids], dtype=object)
        allow = rawfl["R"].reindex(ids).to_numpy(float) > SUPPORT_MAX
        mt_r = self.local_mt("07i", "R")
        n4, m4 = consist_fallback(rq, mt_r, allow=allow)
        n5a, m1 = p1_apply(n4, qs, Q_THR, m4)
        n5b = p3_apply(n5a, grp)
        for nm, df in (("N4", n4), ("N5b", n5b)):
            paths[nm] = os.path.join(od, nm + ".csv"); wcsv(df, paths[nm])
        r = ru.loc[pd.read_csv(paths["H0"])["image_id"]]
        H = pd.read_csv(paths["H0"]).set_index("image_id")
        Pb = pd.read_csv(paths["N5b"]).set_index("image_id").loc[H.index]
        N5 = pd.read_csv(paths["N5b"]).set_index("image_id").loc[H.index]
        V = {k: pd.read_csv(paths[k]).set_index("image_id").loc[H.index] for k in ENS}
        paths["ens"] = os.path.join(od, "ens11.csv")
        nf = ens11(H, Pb, N5, V, r, paths["ens"], "%s|%s" % (self.tree, chain))
        self.P("[%s %s] N4 rows %d, P1 rows %d, ens11 fixed rows %d" % (self.tree, chain, int(m4.sum()), int(m1.sum()), nf))
        return paths

    def frame_R(self, rmap):
        """indicator calibrator frame_R"""
        return tr_feats(apply_tricks(load_set(self.run_dir("R")), self.tex("R"), 0.5), rmap)

    def p1c_factor(self, od, frame_R, fl_model):
        """indicator calibrator p1c_factor"""
        N4 = pd.read_csv(os.path.join(od, "N4.csv")).set_index("image_id")
        N5 = pd.read_csv(os.path.join(od, "N5b.csv")).set_index("image_id")
        Rq = pd.read_csv(os.path.join(od, "R.csv")).set_index("image_id")
        pr = pd.read_csv(os.path.join(self.run_dir("R"), "pred.csv"), dtype={"image_id": str}).set_index("image_id")["fl_mm"]
        pp = pd.read_csv(os.path.join(self.run_dir("RP"), "pred.csv"), dtype={"image_id": str}).set_index("image_id")["fl_mm"]
        ids = list(Rq.index); q = (pp / pr).reindex(ids).to_numpy(float)
        n4mask = (N4.fl_mm.reindex(ids).to_numpy() != Rq.fl_mm.reindex(ids).to_numpy())
        p1 = np.isfinite(q) & (q < Q_THR) & ~n4mask
        f = frame_R.set_index("image_id").loc[ids].copy()
        f["fl"] = f["fl"] * np.where(np.isfinite(q), q, 1.0); f["ratio"] = f["ratio"] * np.where(np.isfinite(q), q, 1.0)
        v1 = physio_clip(apply_model(fl_model, f.reset_index(), "fl_mm"), "fl_mm")[0]
        new_a = N4.fl_mm.reindex(ids).to_numpy(float).copy(); new_a[p1] = v1[p1]
        new_a = pd.Series(new_a, index=ids)
        vg = self.ru["video_group"]; cnt = vg.value_counts(); g5 = set(cnt[cnt == 5].index)
        new_b = new_a.copy()
        grp = pd.Series([vg[i] if vg[i] in g5 else None for i in ids], index=ids)
        for g, idx in grp.dropna().groupby(grp.dropna()).groups.items():
            new_b.loc[idx] = float(np.median(new_a.loc[idx]))
        return new_b / N5.fl_mm.reindex(ids), int(p1.sum())

    def f1(self, base_csv, od, frame_R, fl_model, out_csv, B=SHRINK_B):
        """f1 variant (the indicator calibrator f1 with the tag dictionary as an argument); layout from the fresh ruler"""
        man = self.lay; tag = self.tags
        base = {r["image_id"]: r for r in csv.DictReader(open(base_csv))}
        Rq = pd.read_csv(os.path.join(od, "R.csv")).set_index("image_id").fl_mm
        N5 = pd.read_csv(os.path.join(od, "N5b.csv")).set_index("image_id").fl_mm
        xf, nP1 = self.p1c_factor(od, frame_R, fl_model)
        fl = {i: float(base[i]["fl_mm"]) for i in base}; nY = nX = 0
        for i in base:
            b = float(base[i]["fl_mm"])
            if man[i].startswith(("siemens", "lumify")) and abs(N5[i] / Rq[i] - 1) > 0.02:
                s_ = "%.4f" % min(250.0, max(20.0, b * Rq[i] / N5[i]))
                if s_ != base[i]["fl_mm"]: fl[i] = float(s_); nY += 1
            elif man[i].startswith("telemed") and abs(xf[i] - 1) > 1e-9:
                s_ = "%.4f" % min(250.0, max(20.0, b * xf[i]))
                if s_ != base[i]["fl_mm"]: fl[i] = float(s_); nX += 1
        key = {i: man[i] + "/" + tag.get(i, "") for i in base}
        cnt = {}
        for v in key.values(): cnt[v] = cnt.get(v, 0) + 1
        g = {}
        if ANCH["mode"] == "frozen":   # group of a row: the frozen table's (layout/muscle, else layout); folder rule only among rows the table lacks
            fk = "f1|%s|" % self.tree
            fz = {i: (key[i] if a_has(fk + key[i]) else man[i] if a_has(fk + man[i]) else None) for i in base}
            cnt = {}
            for i in base:
                if fz[i] is None: cnt[key[i]] = cnt.get(key[i], 0) + 1
            for i in base: g.setdefault(fz[i] if fz[i] is not None else (key[i] if cnt[key[i]] >= 4 else man[i]) + "|folder", []).append(i)
        else:
            for i in base: g.setdefault(key[i] if cnt[key[i]] >= 4 else man[i], []).append(i)
        for gk, ids in g.items():
            m = a_val("f1|%s|%s" % (self.tree, gk), S.median(math.log(fl[i]) for i in ids))
            for i in ids: fl[i] = math.exp(m + B * (math.log(fl[i]) - m))
        with open(out_csv, "w", newline="\n") as fh:
            w = csv.writer(fh, lineterminator="\n"); w.writerow(["image_id", "pa_deg", "fl_mm", "mt_mm"])
            for i, r in base.items(): w.writerow([i, r["pa_deg"], "%.4f" % fl[i], r["mt_mm"]])
        self.P("[%s] F1: Y rows %d, X rows %d (P1 rows %d), shrink groups %s" % (self.tree, nY, nX, nP1, {k: len(v) for k, v in sorted(g.items())}))

    def survival(self, g_csv, b0_csv):
        lay = self.lay
        g = pd.read_csv(g_csv).set_index("image_id"); b = pd.read_csv(b0_csv).set_index("image_id").loc[g.index]
        Ls = np.array([lay[i] for i in g.index]); r = np.array([R_G1.get(l, 1.0) for l in Ls])
        rend = tr_pa_fl(b.pa_deg.to_numpy(float), b.fl_mm.to_numpy(float), r)[0]
        out = {}
        for l in STR:
            m = Ls == l
            if not m.any(): continue
            num = a_val("surv_num|%s|%s" % (self.tree, l), float(np.median(g.pa_deg.to_numpy(float)[m] - b.pa_deg.to_numpy(float)[m])))
            den = a_val("surv_den|%s|%s" % (self.tree, l), float(np.median(rend[m] - b.pa_deg.to_numpy(float)[m])))
            out[l] = (num, den, num / den)
        return out

    def t1088_pa_undo(self, out, g3_csv):
        """T1088 PA chain undo (source and declaration: params/PARAMS.md), from this run's own stages. Returns dPA per image (all layouts; caller applies T1088 only).
        step A: undo the indicator calibrator is_click indicator: dI = ens11 of chain g1f0 (forced-0 calibrators) - G3_a (variant a) PA.
        step B: undo the z=+3 clip of the 'fl' term of member R (forced-0 PA model) through the P3 run median over content groups of size 5."""
        pg = self.run_chain("g1f0", os.path.join(out, "a_g1f0"))
        idx = pd.read_csv(g3_csv, dtype={"image_id": str})["image_id"]
        rdf = lambda p: pd.read_csv(p, dtype={"image_id": str}).set_index("image_id").loc[idx]
        dI = rdf(pg["ens"]).pa_deg - rdf(g3_csv).pa_deg
        par = self.params("g1f0", "R")["targets"]["pa_deg"]["model"]
        jf = par["feat"].index("fl"); bfl, mu_, sd_ = par["beta"][jf], par["mean"][jf], par["std"][jf]
        raw = load_set(self.run_dir("R")).set_index("image_id").loc[idx]
        ex = bfl * np.clip((raw.fl - mu_) / sd_ - 3, 0, None)
        R0 = rdf(pg["R"])
        vg = self.ru["video_group"].loc[idx]; cnt = vg.map(vg.value_counts())
        med5 = lambda s: s.where(cnt != 5, s.groupby(vg).transform("median"))
        dC = med5(R0.pa_deg + ex) - med5(R0.pa_deg)
        self.P("[%s] T1088 PA undo: fl-term model beta %.4f mean %.4f sd %.4f | rows with z>3 %d | ens11 g1f0 written %s" % (self.tree, bfl, mu_, sd_, int(((raw.fl - mu_) / sd_ > 3).sum()), pg["ens"]))
        return dI, dC

    def run(self, out):
        """chain68.py (variant clean: --gate literal --shrink auto --shift auto, stored sigma) on this tree -> G6 csv"""
        od_g = os.path.join(out, "a_g1"); od_b = os.path.join(out, "a_B0")
        pg = self.run_chain("g1", od_g)
        g3 = os.path.join(out, "G3_a.csv"); open(g3, "wb").write(open(pg["ens"], "rb").read())
        pb = self.run_chain("B0", od_b)
        fl_model = self.params("g1", "R")["targets"]["fl_mm"]["model"]
        rmap = {i: R_G1[l] for i, l in self.ru["layout"].items() if l in R_G1}
        g3f = os.path.join(out, "G3F_a.csv")
        self.f1(g3, od_g, self.frame_R(rmap), fl_model, g3f)
        s = self.survival(g3, pb["ens"])
        for l in s: self.P("[%s] survival %-28s %.4f" % (self.tree, l, s[l][2]))
        lay = self.lay
        rows = list(csv.DictReader(open(g3f)))
        g4p = os.path.join(out, "G4_addback.csv")
        with open(g4p, "w", newline="\n") as fh:
            w = csv.writer(fh, lineterminator="\n"); w.writerow(["image_id", "pa_deg", "fl_mm", "mt_mm"])
            for r in rows:
                i, l = r["image_id"], lay[r["image_id"]]
                pa = r["pa_deg"]
                if l in STR:
                    rr, sl = R_G1[l], s[l][2]
                    p4 = math.degrees(math.atan(math.tan(math.radians(float(pa))) * rr ** (1 - sl)))
                    pa = "%.4f" % min(45.0, max(3.0, p4))
                w.writerow([i, pa, r["fl_mm"], r["mt_mm"]])

        def lay_mus(i):
            l = lay[i]
            if l in (SIE, LUM) and self.tags.get(i) in ("gm", "rf", "vl"):
                return l + "/" + self.tags[i]
            return None
        g6p = os.path.join(out, "G6_sie_gmrf_pa.csv")
        rows_ = list(csv.DictReader(open(g4p))); nsh = 0
        with open(g6p, "w", newline="\n") as fh:
            w = csv.writer(fh, lineterminator="\n"); w.writerow(["image_id", "pa_deg", "fl_mm", "mt_mm"])
            for r in rows_:
                g = lay_mus(r["image_id"])
                pa = r["pa_deg"] if g not in LITSHIFT else "%.4f" % min(45.0, max(3.0, float(r["pa_deg"]) + LITSHIFT[g]))
                nsh += g in LITSHIFT
                w.writerow([r["image_id"], pa, r["fl_mm"], r["mt_mm"]])
        self.P("[%s] G6: Siemens GM/RF PA shift rows %d" % (self.tree, nsh))
        return g6p


# ---------------------------------------------------------------- tail (tail68.py)
def hfun(pa, fl, mt):
    return np.log(fl) + np.log(np.sin(np.radians(pa))) - np.log(mt)


def grad(pa):
    r = np.radians(pa)
    return np.column_stack([r / np.tan(r), np.ones_like(r)])


def apply_correction(pa, fl, mt, groups, Sigma, tau2):
    """s37_build_copy.correct_log + apply_correction (scale 1, mu = per-group median, recentre)"""
    h = hfun(pa, fl, mt)
    mu = a_grp("g6c_mu", groups, pd.Series(h).groupby(np.asarray(groups)).transform("median").to_numpy())
    e = h - mu
    g = grad(pa)
    Sg = g @ Sigma
    den = (Sg * g).sum(1) + tau2
    Delta = -1.0 * Sg * (e / den)[:, None]
    dmed = pd.DataFrame(Delta).groupby(np.asarray(groups)).transform("median").to_numpy()
    if ANCH["mode"] is not None:
        dmed = np.column_stack([a_grp("g6c_d%d" % j, groups, dmed[:, j]) for j in (0, 1)])
    Delta = Delta - dmed
    pa2 = np.clip(pa * np.exp(Delta[:, 0]), 3.0, 45.0)
    fl2 = np.clip(fl * np.exp(Delta[:, 1]), 20.0, 250.0)
    return pa2, fl2


def s37_write(df, path):
    with open(path, "w", newline="\n", encoding="utf-8") as fh:
        fh.write("image_id,pa_deg,fl_mm,mt_mm\n")
        for iid, r in df.iterrows():
            fh.write("%s,%.4f,%.4f,%.4f\n" % (iid, r.pa_deg, r.fl_mm, r.mt_mm))


def tail(G6p, G6Rp, stage, ru, OUT, log):
    """tail68.py: G6C -> G6CL -> G6C5 -> D1 -> D1_PA. Returns D1_PA bytes. Layout / groups from `ru`; T1200 rows by layout."""
    os.makedirs(OUT, exist_ok=True)
    lay = ru.layout; vg = ru.video_group
    rd = lambda p: pd.read_csv(p).set_index("image_id")
    G6, G6R = rd(G6p), rd(G6Rp); assert (G6.index == G6R.index).all()
    lay = lay.loc[G6.index]
    gp = json.load(open(os.path.join(PARAMS, "g6c.json")))
    Sigma, tau2 = np.array(gp["Sigma"]), float(gp["tau2"])
    pa2, fl2 = apply_correction(G6.pa_deg.to_numpy(float), G6.fl_mm.to_numpy(float), G6.mt_mm.to_numpy(float), lay.to_numpy(), Sigma, tau2)
    G6C = G6.copy(); G6C["pa_deg"] = pa2; G6C["fl_mm"] = fl2
    s37_write(G6C, OUT + "G6C.csv"); G6C = rd(OUT + "G6C.csv")
    # ---- G6CL
    clip = lambda P: P.assign(pa_deg=P.pa_deg.clip(3, 45), fl_mm=P.fl_mm.clip(20, 250))
    RC = clip(G6R + (G6C - G6)); Q = RC.copy(); lum = lay.index[lay.str.startswith("lumify")]
    if len(lum):
        med = a_val("lum_pa_med", Q.loc[lum, "pa_deg"].median())
        Q.loc[lum, "pa_deg"] = med + LUM_STRETCH * (Q.loc[lum, "pa_deg"] - med)
    G6CL = clip(Q)
    b = io.StringIO(); G6CL[["pa_deg", "fl_mm", "mt_mm"]].reset_index().to_csv(b, index=False, float_format="%.4f", lineterminator="\n")
    open(OUT + "G6CL.csv", "wb").write(b.getvalue().encode())
    # ---- G6C5 (T1200 ratio-cut guard)
    ids = list(lay.index[lay == T12])
    text = b.getvalue(); lines = text.split("\n"); hdr, body = lines[0], lines[1:-1]
    if ids:
        pj = json.load(open(os.path.join(PARAMS, "calib", "T_F", "g1", "R.json")))["targets"]["fl_mm"]; par = pj["model"]
        assert "ratio" in par["feat"], par["feat"]
        raw = pd.read_csv(os.path.join(stage, "rawR_pred.csv")).set_index("image_id").loc[ids]
        ratio = raw.fl_mm * np.sin(np.radians(raw.pa_deg)) / raw.mt_mm; i = par["feat"].index("ratio"); mu, sd, bt = par["mean"][i], par["std"][i], par["beta"][i]
        Zr = bt * np.clip((ratio - mu) / sd, -3, 3); dr = Zr - a_val("t12_zr_med", Zr.median()); m = np.exp(-np.minimum(dr, 0))
        f = pd.read_csv(io.StringIO(text)).set_index("image_id").loc[ids, "fl_mm"]
        fl = f * m; fl = fl * a_val("t12_c5_fmed", f.median()) / a_val("t12_c5_flmed", fl.median()); new = {k: "%.4f" % v for k, v in fl.items()}
    else:
        new = {}
    outl = []
    for ln in body:
        p = ln.split(",")
        if p[0] in new: p[2] = new[p[0]]
        outl.append(",".join(p))
    c5 = ("\n".join([hdr] + outl) + "\n").encode(); open(OUT + "G6C5.csv", "wb").write(c5)
    # ---- D1 (T1200 FL read at half-way depth, run Theil-Sen slope)
    import pickle
    d1 = c5
    if ids:
        o = pickle.load(open(os.path.join(stage, "d1_cands.pkl"), "rb")); R = {}; PIECES = {}
        for k in ids:
            x = o[k]
            c = [e for e, u in zip(x["cand"], x["used"]) if u]; dp = np.array([e["depth"] for e in c]); lf = np.array([e["fl_mm"] for e in c])
            n = len(c); kk = max(2, int(round(n / 3))); PIECES[k] = (dp, np.log(lf)); od = np.argsort(dp, kind="stable")
            R[k] = dict(all=np.log(np.median(lf)), dep_sh=np.median(dp[od[:kk]]), dmed=np.median(dp))
        T = pd.DataFrame(R).T.astype(float)
        S_ = set(ids)
        g5 = np.array([float(L.split(",")[2]) for L in c5.decode().split("\n")[1:-1] if L.split(",")[0] in S_])
        order = [L.split(",")[0] for L in c5.decode().split("\n")[1:-1] if L.split(",")[0] in S_]; runs = vg.loc[order].to_numpy()
        RS = {}
        for r in np.unique(runs):
            dp = np.concatenate([PIECES[k][0] for k in order if vg[k] == r]); lf = np.concatenate([PIECES[k][1] for k in order if vg[k] == r]); RS[r] = theilslopes(lf, dp)[0]
        DSH = a_val("t12_dsh", float(T.dep_sh.median()))
        dmed = T.loc[order, "dmed"].to_numpy(); slope = np.array([RS[r] for r in runs]); DSTAR = (dmed + DSH) / 2
        rawv = g5 * np.exp(slope * (DSTAR - dmed))
        N = len(order)

        def hold(v, ref):
            v = v.copy()
            for _ in range(50):
                v += ref.mean() - v.mean(); e = np.median(v) - np.median(ref)
                if abs(e) < 1e-6 and abs(v.mean() - ref.mean()) < 1e-6: break
                oo = np.argsort(v)
                mid = oo[[N // 2 - 1, N // 2]] if N % 2 == 0 else oo[[N // 2]]
                rest = np.setdiff1d(np.arange(N), mid); v[mid] -= e; v[rest] += len(mid) * e / len(rest)
            return v
        if a_has("t12_hold_map"):
            # frozen level hold: the map rawv -> held value that the full test folder applied (one shift A everywhere, piecewise linear
            # through the few rows around the folder median that the hold moved separately)
            hm = ANCH["tab"]["t12_hold_map"]; _a_cnt("hit", "t12_hold_map")
            hv = rawv + hm["A"]
            if len(hm["x"]):
                hv = np.where((rawv >= hm["x"][0]) & (rawv <= hm["x"][-1]), np.interp(rawv, hm["x"], hm["y"]), hv)
        else:
            hv = hold(rawv, g5)
            if ANCH["mode"] == "frozen": _a_cnt("miss", "t12_hold_map")
            if ANCH["mode"] == "record":
                dd = hv - rawv; A_ = float(np.median(dd)); oo = np.argsort(rawv, kind="stable"); ex = np.where(np.round(rawv + A_, 4) != np.round(hv, 4))[0]
                hm = dict(A=A_, x=[], y=[])
                if len(ex):
                    rk = np.array([int(np.where(oo == j)[0][0]) for j in ex]); lo, hi = max(rk.min() - 1, 0), min(rk.max() + 1, N - 1)
                    kn = oo[lo:hi + 1]; ends = {int(kn[0]), int(kn[-1])} - set(int(j) for j in ex)   # end knots outside the moved band keep the plain shift A
                    hm["x"] = [float(rawv[j]) for j in kn]; hm["y"] = [float(rawv[j] + A_) if int(j) in ends else float(hv[j]) for j in kn]
                    assert all(b > a for a, b in zip(hm["x"], hm["x"][1:])), "hold map knots must be strictly increasing"
                ANCH["tab"]["t12_hold_map"] = hm
        newv = np.round(hv, 4); nl = c5.decode().split("\n"); idx = {r.split(",")[0]: j for j, r in enumerate(nl) if r}
        for k, val in zip(order, newv):
            p = nl[idx[k]].split(","); p[2] = "%.4f" % val; nl[idx[k]] = ",".join(p)
        d1 = "\n".join(nl).encode()
        log("[tail] T1200 rows %d, runs %d, DSH %.6f" % (N, len(RS), DSH))
    open(OUT + "D1.csv", "wb").write(d1)
    # ---- D1_PA: -0.54 deg on every T1200 row (layout rule; build65 used a fixed 90-id list)
    S_ = set(ids); out = []; L0 = d1.decode().split("\n"); out.append(L0[0]); n = 0
    for ln in L0[1:-1]:
        f_ = ln.split(",")
        if f_[0] in S_: f_[1] = "%.4f" % (Decimal(f_[1]) + T1200_PA_SHIFT); n += 1
        out.append(",".join(f_))
    fin = ("\n".join(out) + "\n").encode(); open(OUT + "D1_PA.csv", "wb").write(fin)
    return fin


# ---------------------------------------------------------------- PB bundle (r34_topup.py PEXT for T1088 + PPOOL for T1200, r34_sizes.py, r34_bundle.py)
def bundle(d1pa_bytes, stage, ru, log):
    D1 = pd.read_csv(io.BytesIO(d1pa_bytes)).set_index("image_id")
    lay = ru.layout.loc[D1.index].to_numpy(); run = ru.video_group.loc[D1.index].to_numpy()
    kstar = float(json.load(open(os.path.join(PARAMS, "pext.json")))["kstar"])
    R = pd.read_csv(os.path.join(stage, "fl_ends_test.csv"), dtype={"image_id": str}).set_index("image_id")
    R["m"] = np.log(R.fl_straight / R.fl_inner)
    B = D1.copy()
    # ---- PEXT, T1088 rows only (= PEXT_ALL restricted to T1088, as r34_sizes.py writes PEXT_T1088)
    m88 = lay == T88
    n88 = len(set(run[m88]))
    fz88 = a_has("pext_slope")              # --frozen-anchors: the slope comes from the table, so the scene-count guard is not needed
    if m88.any() and n88 < PEXT_MIN_RUNS and not fz88:   # new-image guard: a Theil-Sen slope over < 5 scenes is noise (2 scenes gave slope -6.4, one FL -26 mm)
        log("[bundle] PEXT T1088 skipped: %d scene groups < %d (FL stays D1_PA)" % (n88, PEXT_MIN_RUNS))
    if m88.any() and (n88 >= PEXT_MIN_RUNS or fz88):
        g = R.loc[[i for i in D1.index[m88] if i in R.index]].copy()
        g["shrink"] = np.log(D1.loc[g.index, "fl_mm"] / g.stored_fl)
        g = g.assign(run=ru.video_group.loc[g.index].to_numpy()).groupby("run").agg(shrink=("shrink", "mean"), m=("m", "mean"))
        SL = a_val("pext_slope", float(theilslopes(g.shrink, g.m)[0]) if not fz88 else float("nan"))
        mt_ = R.m.reindex(D1.index).to_numpy(float)
        msk = m88 & ~np.isnan(mt_)
        mm = mt_.copy(); mm[~msk] = 0
        for u in pd.unique(run[m88]):
            r_ = msk & (run == u)
            if r_.any(): mm[r_] = mm[r_].mean()
        k = kstar - SL
        vv = k * (mm - a_val("pext_m_med", np.median(mm[msk]) if msk.any() else float("nan"))); vv[~msk] = 0
        C = D1.fl_mm * np.exp(vv)
        C[m88] = C[m88] - a_val("pext_hold", np.median(C[m88]) - np.median(D1.fl_mm[m88]))
        E = np.round(C.to_numpy(float), 4)                 # r34 wrote PEXT_ALL / PEXT_T1088 with %.4f; the bundle re-read them
        B.loc[m88, "fl_mm"] = E[m88]
        log("[bundle] PEXT T1088: absorption slope %.4f, k* %.4f, k %.4f, rows %d" % (SL, kstar, k, int(msk.sum())))
    # ---- PPOOL: T1200 FL = run mean
    m12 = lay == T12
    if m12.any():
        Pp = D1.fl_mm[m12].groupby(run[m12]).transform("mean").to_numpy()
        B.loc[m12, "fl_mm"] = np.round(Pp, 4)
        log("[bundle] PPOOL T1200: rows %d runs %d" % (int(m12.sum()), len(set(run[m12]))))
    b = io.StringIO(); B.reset_index().to_csv(b, index=False, lineterminator="\n", float_format="%.4f")
    return b.getvalue().encode()
