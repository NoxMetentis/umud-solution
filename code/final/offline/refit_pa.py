# SPDX-License-Identifier: GPL-3.0-only
"""OFFLINE (R2 refit, not on the prediction path). Refits the PA part of the 50 member calibrators of code/final/params/calib/
(T_off/g1, T_off/B0, T_F/g1, T_F/B0: calib_07ad variant a, is_click indicator; T_off/g1f0: the same with the indicator forced to 0)
from: the 10 members measured on the 35 expert benchmark images (expert35 member cache made by members.build_cache from maps painted
on this CPU), the package member results on the 28 user-clicked test images (build_final work/stage), labels/expert35_clean.v001.csv and
labels/user_test_paclick.v001.csv (shift -1.36). FL and MT parts are kept as stored (copied unchanged into the refit files).
Fitter: fitlib/calibrate.py (verbatim copy of code/measure/calibrate.py) + the block below = code/measure/calib_07ad.py lines 60-165
verbatim (sha256 of that file ee687d4f...). calibrate_member below re-writes calib_07ad.calibrate_member for in-memory frames:
same pools, same transforms (g1_07w.tr_feats / tr_pa_fl = the lib_chain copies), the var_<m>_<set> run folders replaced by
apply_tricks(load_set(run), tex, 0.5) with the %.4f write / read of tricks.write_variant_run.
Also refits the expert35 half of PEXT k* (freeze_params.py section 3) from the expert35 FL end reads.
  python refit_pa.py --stage <build_final work/stage> --manifest <build_final work/manifest.csv> --e35-cache <expert35 member cache>
                     --e35-images <dir> --labels <package labels/> --params <package params/> --out <dir>"""
import argparse, glob, hashlib, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "fitlib")); sys.path.insert(0, os.path.dirname(HERE))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import calibrate as C  # noqa: E402
import lib_chain as LC  # noqa: E402

VARIANT = "off"
FORCE0 = False
_ORIG_APPLY = C.apply_model
_ORIG_FIT = C.fit_model
# ---------------------------------------------------------------- code/measure/calib_07ad.py lines 60-165 (verbatim)
def _ind(df):
    return df["is_click"].to_numpy(float) if "is_click" in df.columns else np.zeros(len(df))


def _loo_mse_pen(A, z, pen):
    M = np.linalg.inv(A.T @ A + np.diag(pen))
    H = A @ M @ A.T
    e = z - A @ (M @ A.T @ z)
    return float(np.mean((e / (1.0 - np.diag(H))) ** 2))


def _fit_ridge_ind(df, target, imp, variant):
    F = C.FEATURES
    X = C._xmat(df, imp, F)
    z = C._zvec(df, target)
    mu, sd = X.mean(axis=0), X.std(axis=0)
    ok = sd > 1e-9
    Xs = np.zeros_like(X)
    Xs[:, ok] = np.clip((X[:, ok] - mu[ok]) / sd[ok], -3.0, 3.0)
    ind = _ind(df)
    jfl = F.index("fl")
    I = [ind] if variant == "a" else [ind, ind * Xs[:, jfl]]
    I = np.column_stack(I)
    n, ni = len(z), I.shape[1]

    def design(cols):
        A = np.hstack([np.ones((n, 1)), I, Xs[:, cols]])
        pen = np.r_[0.0, np.zeros(ni), np.full(len(cols), C.RIDGE_ALPHA)]
        return A, pen
    chosen = []
    A0, pen0 = design([])
    best = _loo_mse_pen(A0, z, pen0)
    while len(chosen) < 3:
        cand = None
        for j in range(len(F)):
            if j in chosen or not ok[j]:
                continue
            A, pen = design(chosen + [j])
            s = _loo_mse_pen(A, z, pen)
            if s < best * 0.99 and (cand is None or s < cand[0]):
                cand = (s, j)
        if cand is None:
            break
        chosen.append(cand[1]); best = cand[0]
    A, pen = design(chosen)
    beta = np.linalg.solve(A.T @ A + np.diag(pen), A.T @ z)
    return {"cand": 3, "ind_variant": variant, "feat": [F[j] for j in chosen], "mean": [float(mu[j]) for j in chosen],
            "std": [float(sd[j]) for j in chosen], "intercept": float(beta[0]), "beta_ind": [float(b) for b in beta[1:1 + ni]],
            "beta": [float(b) for b in beta[1 + ni:]], "fl_mean": float(mu[jfl]), "fl_std": float(sd[jfl]),
            "alpha": C.RIDGE_ALPHA, "impute": imp, "loo_mse": best}


def _fit_gbm_ind(df, target, variant):
    keep = C.FEATURES
    C.FEATURES = keep + ["is_click"]
    try:
        d = df if "is_click" in df.columns else df.assign(is_click=0.0)
        imp = C._impute_values(d)
        par = C._fit_gbm(d, target, imp)
    finally:
        C.FEATURES = keep
    par["ind_variant"] = variant
    return par


def fit_ind(cand, df, target):
    if VARIANT == "off" or target != "pa_deg" or cand in (0, 1, 2):
        return _ORIG_FIT(cand, df, target)
    ind = _ind(df)
    if np.ptp(ind) == 0:                      # constant indicator (C0 forced-0): calibrate.py's own fitter
        return _ORIG_FIT(cand, df, target)
    if cand == 3:
        return _fit_ridge_ind(df, target, C._impute_values(df), VARIANT)
    if cand == 4:
        return _fit_gbm_ind(df, target, VARIANT)
    raise ValueError(cand)


def apply_ind(par, df, target):
    if "ind_variant" not in par:
        return _ORIG_APPLY(par, df, target)
    p = df[C.PRED_COL[target]].to_numpy(float)
    ind = _ind(df)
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
        for f in C.FEATURES:
            v = df[f].to_numpy(float).copy(); v[~np.isfinite(v)] = imp[f]
            cols[f] = v
        cols["is_click"] = ind
        z = np.full(len(p), par["init"])
        for t in par["trees"]:
            z = z + C._tree_pred(t, cols)
    return p + z if C.MODE[target] == "add" else p * np.exp(z)


C.apply_model = apply_ind               # used by cv_pool, apply_params, calibrated_frame inside calibrate.py

# ---------------------------------------------------------------- end of the verbatim block
MEMBERS = ["H0", "T1", "T2", "T3", "MB", "V1", "V2", "V3", "N1", "R"]
RUNS = [("T_off", "g1", "a", False, True), ("T_off", "B0", "a", False, False), ("T_F", "g1", "a", False, True), ("T_F", "B0", "a", False, False),
        ("T_off", "g1f0", "a", True, True)]          # (tree, chain, variant, force0, rmap on): freeze_params.py section 1 + freeze_params_s3.py


def read_key(p):
    return pd.read_csv(p, dtype={"image_id": str, "group": str, "layout": str, "source": str}, keep_default_na=False)   # answer_keys.load_key


def restage(cache, dst, h2n):
    """sha-keyed member cache -> the same csv files keyed by name (first column), like build_final.restage"""
    for src in glob.glob(os.path.join(cache, "**", "*.csv"), recursive=True):
        if os.path.basename(src) == "index.csv": continue          # one-column sha list, not a member table
        rel = os.path.relpath(src, cache); out = os.path.join(dst, rel); os.makedirs(os.path.dirname(out), exist_ok=True)
        lines = open(src, "rb").read().decode("utf-8").split("\n"); body = [lines[0]]
        for ln in lines[1:]:
            if not ln: continue
            k, rest = ln.split(",", 1)
            if k in h2n: body.append(h2n[k] + "," + rest)
        open(out, "wb").write(("\n".join(body) + "\n").encode("utf-8"))


def roundtrip(f):
    """tricks.write_variant_run (pa / fl written with %.4f) + calibrate.load_set (read back, ratio recomputed)"""
    f = f.copy()
    f["pa"] = [float("%.4f" % v) for v in f["pa"].to_numpy(float)]
    f["fl"] = [float("%.4f" % v) for v in f["fl"].to_numpy(float)]
    f["ratio"] = f["fl"] * np.sin(np.deg2rad(f["pa"])) / f["mt"]
    return f


def var_frame(root, tree, name):
    raw = LC.load_set(os.path.join(root, tree, LC.ROOT_OF[name], name))
    tex = pd.read_csv(os.path.join(root, tree, "tex_test_rescue.csv" if name == "R" else "tex_test.csv"), dtype={"image_id": str})
    return roundtrip(LC.apply_tricks(raw, tex, 0.5))


def calibrate_member(name, tree, rmap, e35, stage, keys, stored):
    """calib_07ad.calibrate_member, fitting side, in memory"""
    fe = var_frame(e35, tree, name)
    ft = LC.tr_feats(var_frame(stage, tree, name), rmap)
    ck = keys["user_test_paclick"].copy()
    rr = ck["image_id"].map(rmap).fillna(1.0).to_numpy(float)
    ck["pa_deg"] = LC.tr_pa_fl(ck["pa_deg"].astype(float).to_numpy(), np.ones(len(ck)), rr)[0]
    pool = pd.concat([C._pool_rows(fe, keys["expert35_clean"], "pa_deg", "expert35"),
                      C._pool_rows(ft, ck, "pa_deg", "paclick", C.CLICK_SHIFT)], ignore_index=True)
    if VARIANT != "off":
        pool["is_click"] = 0.0 if FORCE0 else (pool["set"] == "paclick").astype(float)
    an = C.analyse_target(pool, "pa_deg", fitter=fit_ind)
    p2 = json.loads(json.dumps(stored))
    p2["targets"]["pa_deg"]["chosen"] = an["chosen"]
    p2["targets"]["pa_deg"]["model"] = an["models"][an["chosen"]]["__all__"]
    p2["targets"]["pa_deg"]["all_models"] = {str(c): an["models"][c]["__all__"] for c in an["models"]}
    return {"targets": {t: {k: p2["targets"][t][k] for k in ("chosen", "model", "all_models")} for t in ("pa_deg", "fl_mm", "mt_mm")}}, pool


def dumps(obj):                                   # freeze_params.dump format
    return json.dumps(obj, indent=1, sort_keys=True, default=float) + "\n"


def num_diff(a, b):
    """max |a - b| over the numbers of two models of the same structure; None if the structure differs"""
    if isinstance(a, dict) and isinstance(b, dict):
        if sorted(a) != sorted(b): return None
        v = [num_diff(a[k], b[k]) for k in a]
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b): return None
        v = [num_diff(x, y) for x, y in zip(a, b)]
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
        return abs(float(a) - float(b))
    else:
        return 0.0 if a == b else None
    return None if any(x is None for x in v) else max(v, default=0.0)


def main(argv=None):
    global VARIANT, FORCE0
    ap = argparse.ArgumentParser()
    for k in ("stage", "manifest", "e35-cache", "e35-images", "labels", "params", "out"): ap.add_argument("--" + k, required=True)
    a = ap.parse_args(argv)
    h2n = {hashlib.sha256(open(p, "rb").read()).hexdigest(): os.path.splitext(os.path.basename(p))[0]
           for p in glob.glob(os.path.join(a.e35_images, "im_*_arch.tif"))}
    assert len(h2n) == 35, len(h2n)
    e35 = os.path.join(a.out, "_e35_stage"); restage(a.e35_cache, e35, h2n)
    keys = {k: read_key(os.path.join(a.labels, f)) for k, f in (("expert35_clean", "expert35_clean.v001.csv"), ("user_test_paclick", "user_test_paclick.v001.csv"))}
    ru = pd.read_csv(a.manifest, dtype={"image_id": str}).set_index("image_id")
    rmap_full = {i: LC.R_G1[l] for i, l in ru["layout"].items() if l in LC.R_G1}
    rows = []
    for tree, chain, var, f0, rm in RUNS:
        VARIANT, FORCE0 = var, f0
        for name in MEMBERS:
            sp = os.path.join(a.params, "calib", tree, chain, name + ".json")
            stored = json.load(open(sp, encoding="utf-8"))
            new, pool = calibrate_member(name, tree, rmap_full if rm else {}, e35, a.stage, keys, stored)
            txt = dumps(new); op = os.path.join(a.out, "calib", tree, chain, name + ".json")
            os.makedirs(os.path.dirname(op), exist_ok=True); open(op, "w", newline="\n", encoding="utf-8").write(txt)
            so, no = stored["targets"]["pa_deg"], new["targets"]["pa_deg"]
            sm, nm = so["model"], no["model"]
            imp = [abs(nm["impute"][k] - sm["impute"][k]) for k in sm["impute"]] if "impute" in sm and "impute" in nm else []
            r = dict(tree=tree, chain=chain, member=name, n_pool=len(pool), n_e35=int((pool["set"] == "expert35").sum()), n_click=int((pool["set"] == "paclick").sum()),
                     bytes_equal=txt == open(sp, encoding="utf-8").read(), chosen_stored=so["chosen"], chosen_refit=no["chosen"],
                     feat_stored="|".join(sm.get("feat", [])), feat_refit="|".join(nm.get("feat", [])),
                     chosen_model_maxdiff=num_diff(nm, sm), impute_maxdiff=max(imp) if imp else None,
                     intercept_stored=sm.get("intercept"), intercept_refit=nm.get("intercept"),
                     beta_stored="|".join("%.6f" % b for b in sm.get("beta", []) + sm.get("beta_ind", [])),
                     beta_refit="|".join("%.6f" % b for b in nm.get("beta", []) + nm.get("beta_ind", [])),
                     fl_mt_unchanged=all(new["targets"][t] == stored["targets"][t] for t in ("fl_mm", "mt_mm")))
            rows.append(r)
            print("%s/%s/%s pool %d (e35 %d, clicks %d): chosen %s -> %s, feat %s -> %s, model max|d| %s, impute max|d| %s, bytes equal %s" % (
                tree, chain, name, r["n_pool"], r["n_e35"], r["n_click"], so["chosen"], no["chosen"], r["feat_stored"], r["feat_refit"],
                r["chosen_model_maxdiff"], r["impute_maxdiff"], r["bytes_equal"]), flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "pa_refit_compare.csv"), index=False, lineterminator="\n")
    # PEXT expert35 half (freeze_params.py section 3): theilslopes(log(truth_fl / stored_fl), m = ln(FL_straight / FL_inner)); truth = expert35_clean FL
    from scipy.stats import theilslopes
    R = pd.read_csv(os.path.join(e35, "fl_ends_test.csv"), dtype={"image_id": str}).set_index("image_id")
    k = keys["expert35_clean"].set_index("image_id")["fl_mm"].astype(float)
    R = R.join(k.rename("truth_fl"), how="inner").dropna()
    ks = float(theilslopes(np.log(R.truth_fl / R.stored_fl), np.log(R.fl_straight / R.fl_inner))[0])
    st = json.load(open(os.path.join(a.params, "pext.json")))["KSTAR"]["expert35"]
    json.dump(dict(KSTAR_expert35_refit=ks, KSTAR_expert35_stored=st, n_images=int(len(R))), open(os.path.join(a.out, "pext_expert35_refit.json"), "w"), indent=1)
    print("PEXT expert35 slope: refit %.6f (n %d) vs stored %.6f" % (ks, len(R), st), flush=True)


if __name__ == "__main__":
    main()
