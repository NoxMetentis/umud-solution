#!/usr/bin/env python3
"""DSB-style residual calibration of the measured PA / FL / MT (brief 06e). CPU only, numpy + pandas.

  python code/measure/calibrate.py cv    [--out runs/measure/06e_calib] [--click-shift -1.36]
  python code/measure/calibrate.py cv    ... [--extra-pa-keys user_test_hard_paclick] [--click-shift-by-key paclick=-1.36,test_hard=-2.5]   (06g)
  python code/measure/calibrate.py apply --params <params.json> --pred-dir <measure run dir> --out-csv <file> [--force-cand 0]

Candidates per target: 0 none | 1 global additive offset | 2 global ratio | 3 ridge on <= 3 features (greedy forward selection by
leave-one-out inside the training fold) | 4 depth-2 boosted trees (<= 50 trees, lr 0.05, min leaf 8).
Models 3/4 learn the residual: PA additively (y - p), FL/MT as log ratio (log(y / p)).
CV = leave-one-GROUP-out (group = image / subject / video group). Selection: start at 0; candidates in order 1..4; a candidate is
accepted only if its paired cluster-bootstrap CI of the OOF |error| difference against the currently accepted one excludes 0
(gain). Everything is pure numpy so the fitted params live in JSON (no pickles). Failure modes: FAILURE_MODES.md section G.
"""
import argparse
import datetime
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "code", "scorer"))
import umud_metric as um  # noqa: E402
import answer_keys as ak  # noqa: E402

TARGETS = ("pa_deg", "fl_mm", "mt_mm")
TOL = dict(zip(TARGETS, um.TOL))
PRED_COL = {"pa_deg": "pa", "fl_mm": "fl", "mt_mm": "mt"}
MODE = {"pa_deg": "add", "fl_mm": "log", "mt_mm": "log"}
FEATURES = ["pa", "fl", "mt", "ratio", "ext", "pa_sd", "fl_sd", "n_used", "ppm", "h_mm"]
RANGES = {"pa_deg": (3.0, 45.0), "fl_mm": (20.0, 250.0), "mt_mm": (5.0, 60.0)}
CAND_NAMES = ["none", "offset", "ratio", "ridge<=3feat", "gbm-d2"]
CLICK_SHIFT = -1.36           # user PA clicks vs 7 experts (STATUS 2026-10-14)
RIDGE_ALPHA = 10.0
GBM_TREES, GBM_LR, GBM_LEAF, GBM_DEPTH = 50, 0.05, 8, 2
BOOT_B, BOOT_SEED = 2000, 20261016
SETTING = ("--min-depth 0 --tan-out line --band-pick fascicles --roi-clamp --pa-mode insertion --ins-frac 0.6 --n-pa 7, "
           "maps v2+v3")
RUNS = {"expert35": "runs/measure/06e_expert35", "neuage": "runs/measure/06e_neuage", "test": "runs/measure/06e_test"}


# ----------------------------------------------------------------------------- helpers
def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def rel(p):
    return os.path.relpath(p, ROOT).replace("\\", "/")


def physio_clip(vals, target):
    lo, hi = RANGES[target]
    v = np.asarray(vals, dtype=float)
    n = int(np.sum((v < lo) | (v > hi)))
    return np.clip(v, lo, hi), n


# ----------------------------------------------------------------------------- features
def load_set(run_dir):
    """One row per image: predictions (pred.csv) + features from debug.csv / fascicles.csv."""
    d = os.path.join(ROOT, run_dir) if not os.path.isabs(run_dir) else run_dir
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


EXTRA_SET = {"user_test_hard_paclick": "test_hard"}      # 06g: extra clicked-PA keys (test images) -> pool set label


def split_key_spec(spec):
    """'name' or 'name@N' -> (name, version or None)."""
    name, _, ver = spec.partition("@")
    return name, (int(ver) if ver else None)


def load_keys(extra=(), target_rater=None):
    keys = {}
    for name in ("expert35_clean", "neuage", "user_test_paclick", "user_test"):
        keys[name], _ = ak.load_key(name)
    if target_rater:              # 06h: the expert35 pool/home key = ONE rater's own columns (other pools unchanged; they are not Rk-style)
        import rater as _rater
        keys["expert35_clean"] = _rater.rater_key(target_rater)
    for spec in extra:
        name, ver = split_key_spec(spec)
        keys[name], _ = ak.load_key(name, ver)
    return keys


def parse_shift_by_key(txt):
    """'paclick=-1.36,test_hard=-2.5' -> {'paclick': -1.36, 'test_hard': -2.5}."""
    out = {}
    for kv in (txt or "").split(","):
        if kv.strip():
            k, v = kv.split("=")
            out[k.strip()] = float(v)
    return out


def _pool_rows(feats, key, target, set_name, shift=0.0):
    m = key[["image_id", "group", "layout", target]].merge(feats, on="image_id", how="inner")
    m = m.rename(columns={target: "y"})
    m["y"] = m["y"].astype(float) + shift
    m["set"] = set_name
    m["pred"] = m[PRED_COL[target]]
    return m


def build_pools(feats, keys, click_shift=CLICK_SHIFT, extra=(), shift_by_key=None):
    """Per-target pools. PA: expert35 + user clicks (shifted). FL: expert35 + NeuAge. MT: expert35 + NeuAge + user_test.
    06g: `extra` = names of further clicked-PA keys on test images (set label EXTRA_SET[name]); every PA click set has its own shift:
    shift_by_key[set label] (default: `click_shift` for every set). Defaults (no extra) = the old pools."""
    sh = dict(shift_by_key or {})
    pools = {}
    pa_parts = [
        _pool_rows(feats["expert35"], keys["expert35_clean"], "pa_deg", "expert35"),
        _pool_rows(feats["test"], keys["user_test_paclick"], "pa_deg", "paclick", sh.get("paclick", click_shift))]
    for name in extra:
        lab = EXTRA_SET.get(name, name)
        pa_parts.append(_pool_rows(feats["test"], keys[name], "pa_deg", lab, sh.get(lab, click_shift)))
    pa = pd.concat(pa_parts, ignore_index=True)
    dup = pa[pa["set"] != "expert35"]["image_id"]
    if dup.duplicated().any():
        raise ValueError(f"image(s) in two PA click sets: {sorted(dup[dup.duplicated()])[:5]}")
    pools["pa_deg"] = pa
    pools["fl_mm"] = pd.concat([
        _pool_rows(feats["expert35"], keys["expert35_clean"], "fl_mm", "expert35"),
        _pool_rows(feats["neuage"], keys["neuage"], "fl_mm", "neuage")], ignore_index=True)
    pools["mt_mm"] = pd.concat([
        _pool_rows(feats["expert35"], keys["expert35_clean"], "mt_mm", "expert35"),
        _pool_rows(feats["neuage"], keys["neuage"], "mt_mm", "neuage"),
        _pool_rows(feats["test"], keys["user_test"], "mt_mm", "user_test")], ignore_index=True)
    return pools


# ----------------------------------------------------------------------------- models
def _impute_values(df):
    med = {}
    for f in FEATURES:
        v = df[f].to_numpy(dtype=float)
        v = v[np.isfinite(v)]
        med[f] = float(np.median(v)) if len(v) else 0.0
    return med


def _xmat(df, imp, feats):
    cols = []
    for f in feats:
        v = df[f].to_numpy(dtype=float).copy()
        v[~np.isfinite(v)] = imp[f]
        cols.append(v)
    return np.column_stack(cols) if cols else np.zeros((len(df), 0))


def _zvec(df, target):
    y, p = df["y"].to_numpy(float), df["pred"].to_numpy(float)
    return y - p if MODE[target] == "add" else np.log(y / p)


def _loo_mse(Xs, z, alpha):
    n = len(z)
    A = np.hstack([np.ones((n, 1)), Xs])
    P = np.eye(A.shape[1]) * alpha
    P[0, 0] = 0.0
    M = np.linalg.inv(A.T @ A + P)
    H = A @ M @ A.T
    e = z - A @ (M @ A.T @ z)
    loo = e / (1.0 - np.diag(H))
    return float(np.mean(loo ** 2))


def _fit_ridge(df, target, imp):
    X = _xmat(df, imp, FEATURES)
    z = _zvec(df, target)
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    ok = sd > 1e-9
    Xs = np.zeros_like(X)
    Xs[:, ok] = np.clip((X[:, ok] - mu[ok]) / sd[ok], -3.0, 3.0)
    chosen, best = [], _loo_mse(Xs[:, []], z, RIDGE_ALPHA)
    while len(chosen) < 3:
        cand = None
        for j in range(len(FEATURES)):
            if j in chosen or not ok[j]:
                continue
            s = _loo_mse(Xs[:, chosen + [j]], z, RIDGE_ALPHA)
            if s < best * 0.99 and (cand is None or s < cand[0]):
                cand = (s, j)
        if cand is None:
            break
        chosen.append(cand[1])
        best = cand[0]
    A = np.hstack([np.ones((len(z), 1)), Xs[:, chosen]])
    P = np.eye(A.shape[1]) * RIDGE_ALPHA
    P[0, 0] = 0.0
    beta = np.linalg.solve(A.T @ A + P, A.T @ z)
    return {"cand": 3, "feat": [FEATURES[j] for j in chosen], "mean": [float(mu[j]) for j in chosen],
            "std": [float(sd[j]) for j in chosen], "intercept": float(beta[0]), "beta": [float(b) for b in beta[1:]],
            "alpha": RIDGE_ALPHA, "impute": imp, "loo_mse": best}


def _tree_split(X, r, idx, min_leaf):
    best = None
    n = len(idx)
    k = np.arange(min_leaf, n - min_leaf + 1)
    if len(k) == 0:
        return None
    for f in range(X.shape[1]):
        x = X[idx, f]
        o = np.argsort(x, kind="stable")
        xs, rs = x[o], r[idx][o]
        cs = np.cumsum(rs)
        tot = cs[-1]
        gain = cs[k - 1] ** 2 / k + (tot - cs[k - 1]) ** 2 / (n - k) - tot ** 2 / n
        gain = np.where(xs[k - 1] < xs[k], gain, -np.inf)
        j = int(np.argmax(gain))
        if np.isfinite(gain[j]) and gain[j] > 1e-12 and (best is None or gain[j] > best[0]):
            best = (float(gain[j]), f, float((xs[k[j] - 1] + xs[k[j]]) / 2.0))
    return best


def _build_tree(X, r, idx, depth, min_leaf, lr):
    sp = _tree_split(X, r, idx, min_leaf) if depth > 0 else None
    if sp is None:
        return {"v": float(lr * r[idx].mean())}
    _, f, t = sp
    left = idx[X[idx, f] <= t]
    right = idx[X[idx, f] > t]
    return {"f": FEATURES[f], "t": t, "l": _build_tree(X, r, left, depth - 1, min_leaf, lr),
            "r": _build_tree(X, r, right, depth - 1, min_leaf, lr)}


def _tree_pred(tree, cols):
    n = len(next(iter(cols.values())))
    if "v" in tree:
        return np.full(n, tree["v"])
    m = cols[tree["f"]] <= tree["t"]
    return np.where(m, _tree_pred(tree["l"], cols), _tree_pred(tree["r"], cols))


def _fit_gbm(df, target, imp):
    X = _xmat(df, imp, FEATURES)
    z = _zvec(df, target)
    init = float(np.median(z))
    F = np.full(len(z), init)
    cols = {f: X[:, j] for j, f in enumerate(FEATURES)}
    trees = []
    idx = np.arange(len(z))
    for _ in range(GBM_TREES):
        t = _build_tree(X, z - F, idx, GBM_DEPTH, GBM_LEAF, GBM_LR)
        trees.append(t)
        F = F + _tree_pred(t, cols)
    return {"cand": 4, "init": init, "trees": trees, "lr": GBM_LR, "impute": imp}


def fit_model(cand, df, target):
    """Fit candidate `cand` on a training DataFrame (columns y, pred, FEATURES). Returns a JSON-able params dict."""
    y, p = df["y"].to_numpy(float), df["pred"].to_numpy(float)
    if cand == 0:
        return {"cand": 0}
    if cand == 1:
        return {"cand": 1, "offset": float(np.median(y - p))}
    if cand == 2:
        return {"cand": 2, "ratio": float(np.median(y / p))}
    imp = _impute_values(df)
    if cand == 3:
        return _fit_ridge(df, target, imp)
    if cand == 4:
        return _fit_gbm(df, target, imp)
    raise ValueError(cand)


def apply_model(par, df, target):
    """Corrected (unclipped) predictions for a feature DataFrame."""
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


# ----------------------------------------------------------------------------- CV
def assert_no_leak(groups, train_idx, test_idx):
    g = np.asarray(groups)
    both = set(g[train_idx]) & set(g[test_idx])
    if both:
        raise AssertionError(f"group leak: {sorted(both)[:5]} are in train and held-out")


def logo_splits(groups):
    g = np.asarray(groups)
    for grp in pd.unique(g):
        te = np.where(g == grp)[0]
        tr = np.where(g != grp)[0]
        assert_no_leak(g, tr, te)
        yield grp, tr, te


def cv_pool(pool, target, fitter=fit_model, cands=(0, 1, 2, 3, 4)):
    """Leave-one-group-out CV for every candidate. Returns oof {c: array} and models {c: {group: params, '__all__': params}}."""
    n = len(pool)
    oof = {c: np.full(n, np.nan) for c in cands}
    models = {c: {} for c in cands}
    for grp, tr, te in logo_splits(pool["group"].to_numpy()):
        for c in cands:
            par = fitter(c, pool.iloc[tr], target)
            models[c][grp] = par
            oof[c][te] = apply_model(par, pool.iloc[te], target)
    for c in cands:
        models[c]["__all__"] = fitter(c, pool, target)
    return oof, models


def paired_boot(diff, groups, B=BOOT_B, seed=BOOT_SEED):
    """Cluster bootstrap of mean(diff) (resample groups). Returns (mean, lo, hi)."""
    g = pd.factorize(np.asarray(groups))[0]
    ng = g.max() + 1
    s = np.bincount(g, weights=diff, minlength=ng)
    c = np.bincount(g, minlength=ng).astype(float)
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, ng, size=(B, ng))
    m = s[pick].sum(axis=1) / c[pick].sum(axis=1)
    return float(diff.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def select(abs_err, groups, cands=(0, 1, 2, 3, 4), sets=None):
    """abs_err {c: per-image |OOF error|}. Sequential acceptance against the currently accepted candidate.
    Accept = bootstrap CI of the pooled difference entirely below 0 AND (no-harm rule, sets given) no single set's MAE gets worse."""
    cur = cands[0]
    log = []
    for c in cands[1:]:
        d = abs_err[c] - abs_err[cur]
        mean, lo, hi = paired_boot(d, groups)
        worse = []
        if sets is not None:
            sets_a = np.asarray(sets)
            worse = [str(s) for s in pd.unique(sets_a) if d[sets_a == s].mean() > 0]
        acc = hi < 0 and not worse
        log.append({"cand": c, "vs": cur, "mean_diff": mean, "lo": lo, "hi": hi, "worse_sets": worse, "accepted": bool(acc)})
        if acc:
            cur = c
    return cur, log


def analyse_target(pool, target, fitter=fit_model):
    oof, models = cv_pool(pool, target, fitter)
    y = pool["y"].to_numpy(float)
    ae = {c: np.abs(oof[c] - y) for c in oof}
    chosen, log = select(ae, pool["group"].to_numpy(), sets=pool["set"].to_numpy())
    return {"oof": oof, "models": models, "abs_err": ae, "chosen": chosen, "select_log": log}


# ----------------------------------------------------------------------------- home scores
def model_for(models_c, group):
    return models_c.get(group, models_c["__all__"])


def calibrated_frame(feats, key, analyses, cand_by_target):
    """Predictions for the key's images; the model used for an image excludes the image's own group when it is in the pool."""
    f = key[["image_id", "group"]].merge(feats, on="image_id", how="left")
    out = pd.DataFrame({"image_id": f["image_id"]})
    nclip = {}
    for t in TARGETS:
        c = cand_by_target[t]
        vals = np.full(len(f), np.nan)
        for grp, idx in f.groupby("group").groups.items():
            par = model_for(analyses[t]["models"][c], grp)
            vals[f.index.get_indexer(idx)] = apply_model(par, f.loc[idx], t)
        out[t], nclip[t] = physio_clip(vals, t)
    return out, nclip


def score_with(key, pred):
    E = um.align_errors(key, pred)
    return um.official_score(key, pred), {t: (float(np.abs(E[k]).mean()), float(E[k].mean())) for k, t in enumerate(TARGETS)}


def uncalibrated_frame(feats, key):
    f = key[["image_id"]].merge(feats, on="image_id", how="left")
    return pd.DataFrame({"image_id": f["image_id"], "pa_deg": f["pa"], "fl_mm": f["fl"], "mt_mm": f["mt"]})


# ----------------------------------------------------------------------------- full run
def input_hashes(keys_used):                  # keys_used: names or 'name@version'
    keys_used = list(keys_used)
    h = {}
    for s, d in RUNS.items():
        for fn in ("pred.csv", "debug.csv", "fascicles.csv"):
            p = os.path.join(ROOT, d, fn)
            h[rel(p)] = sha256_file(p)
    for k in keys_used:
        kn, kv = split_key_spec(k)
        _, info = ak.load_key(kn, kv)
        h["answer_keys/" + info["file"]] = info["sha256"]
    h["code/measure/measure.py"] = sha256_file(os.path.join(HERE, "measure.py"))
    h["code/measure/calibrate.py"] = sha256_file(os.path.abspath(__file__))
    return h


def run_cv(click_shift=CLICK_SHIFT, extra=(), shift_by_key=None, target_rater=None):
    feats = {s: load_set(d) for s, d in RUNS.items()}
    keys = load_keys(extra, target_rater)
    ex = [split_key_spec(e)[0] for e in extra]
    pools = build_pools(feats, keys, click_shift, ex, shift_by_key)
    analyses = {t: analyse_target(pools[t], t) for t in TARGETS}
    return feats, keys, pools, analyses


def home_table(feats, keys, analyses):
    """Official home score per key: uncalibrated, candidate c applied to all targets, and the chosen combination."""
    keyset = {"expert35_clean": "expert35", "neuage": "neuage", "user_test_paclick": "test", "user_test": "test"}
    keyset.update({k: "test" for k in keys if k in EXTRA_SET})
    chosen = {t: analyses[t]["chosen"] for t in TARGETS}
    rows = []
    for kname, sname in keyset.items():
        key = keys[kname]
        sc0, per0 = score_with(key, uncalibrated_frame(feats[sname], key))
        row = {"key": kname, "n": len(key), "uncal": sc0, "per_uncal": per0}
        for c in range(1, 5):
            fr, _ = calibrated_frame(feats[sname], key, analyses, {t: c for t in TARGETS})
            row[f"c{c}"], row[f"per_c{c}"] = score_with(key, fr)
        fr, nclip = calibrated_frame(feats[sname], key, analyses, chosen)
        row["chosen"], row["per_chosen"] = score_with(key, fr)
        row["nclip"] = nclip
        rows.append(row)
    return rows


def make_params(pools, analyses, click_shift, hashes, extra=(), shift_by_key=None):
    out = {"created_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "setting": SETTING, "click_shift": click_shift, "features": FEATURES, "ranges": RANGES,
           "inputs_sha256": hashes, "targets": {}}
    if extra:
        out["extra_pa_keys"] = list(extra)
        out["click_shift_by_key"] = dict(shift_by_key or {})
    for t in TARGETS:
        a = analyses[t]
        out["targets"][t] = {"chosen": a["chosen"], "name": CAND_NAMES[a["chosen"]], "mode": MODE[t],
                             "n": int(len(pools[t])), "n_groups": int(pools[t]["group"].nunique()),
                             "model": a["models"][a["chosen"]]["__all__"],
                             "all_models": {str(c): a["models"][c]["__all__"] for c in a["models"]},
                             "select_log": a["select_log"]}
    return out


def apply_params(params, feats_df, force_cand=None, force_cands=None):
    """Calibrated pred DataFrame (image_id, pa_deg, fl_mm, mt_mm) + {target: n_clipped} + {target: n_outside_before_clip}."""
    out = pd.DataFrame({"image_id": feats_df["image_id"]})
    nclip = {}
    for t in TARGETS:
        tp = params["targets"][t]
        c = tp["chosen"] if force_cand is None else force_cand
        if force_cands is not None:
            c = force_cands[t]
        par = tp["model"] if c == tp["chosen"] else tp["all_models"][str(c)]
        v = apply_model(par, feats_df, t)
        out[t], nclip[t] = physio_clip(v, t)
    return out, nclip


def write_pred_csv(df, path):
    with open(path, "w", newline="\n", encoding="utf-8") as f:
        f.write("image_id,pa_deg,fl_mm,mt_mm\n")
        for r in df.itertuples(index=False):
            f.write(f"{r.image_id},{r.pa_deg:.4f},{r.fl_mm:.4f},{r.mt_mm:.4f}\n")


# ----------------------------------------------------------------------------- report
def report_text(pools, analyses, home, click_shift, feats, keys, shift_by_key=None):
    L = []
    L.append(f"# 06e calibration report (click shift {click_shift:+.2f} deg on user PA clicks)")
    if shift_by_key:
        L.append("06g per-set click shifts: " + json.dumps(shift_by_key) + "; PA pool sets: " + ", ".join(
            f"{s} n={int((pools['pa_deg']['set'] == s).sum())}" for s in pools["pa_deg"]["set"].unique()))
    L.append(f"setting: {SETTING}")
    for t in TARGETS:
        a, pool = analyses[t], pools[t]
        L.append(f"\n## {t}  pool n={len(pool)} groups={pool['group'].nunique()}  mode={MODE[t]}  tol={TOL[t]:g}")
        L.append("cand | name | " + " | ".join(f"{s} MAE (bias)" for s in pool["set"].unique()) + " | pooled MAE | MAE/tol")
        y = pool["y"].to_numpy(float)
        for c in range(5):
            cells = []
            for s in pool["set"].unique():
                m = (pool["set"] == s).to_numpy()
                cells.append(f"{np.abs(a['oof'][c][m] - y[m]).mean():.3f} ({(a['oof'][c][m] - y[m]).mean():+.3f})")
            pm = a["abs_err"][c].mean()
            L.append(f"{c} | {CAND_NAMES[c]} | " + " | ".join(cells) + f" | {pm:.3f} | {pm / TOL[t]:.4f}")
        L.append("selection (candidate vs currently accepted; paired cluster bootstrap of OOF |err| diff, negative = better):")
        for s in a["select_log"]:
            L.append(f"  cand {s['cand']} vs {s['vs']}: diff {s['mean_diff']:+.4f} CI [{s['lo']:+.4f}, {s['hi']:+.4f}] "
                     f"{'ACCEPT' if s['accepted'] else 'reject'}"
                     + (f" (CI ok but worse on {s['worse_sets']})" if s['worse_sets'] and s['hi'] < 0 else ""))
        full = a["models"][a["chosen"]]["__all__"]
        L.append(f"CHOSEN: {a['chosen']} ({CAND_NAMES[a['chosen']]})  full-pool params: "
                 + json.dumps({k: v for k, v in full.items() if k not in ('trees', 'impute')}, default=float)[:400])
        for c in (1, 2):
            L.append(f"  full fit cand {c}: {json.dumps(a['models'][c]['__all__'])}")
        full3 = a["models"][3]["__all__"]
        L.append(f"  full fit cand 3 features: {full3['feat']} beta {[round(b, 4) for b in full3['beta']]}")
    L.append("\n## home scores (lower better; official metric; candidate c applied to ALL targets; leave-group-out models)")
    L.append("key | n | uncal | c1 offset | c2 ratio | c3 ridge | c4 gbm | chosen | chosen per-target MAE (bias)")
    for r in home:
        per = r["per_chosen"]
        L.append(f"{r['key']} | {r['n']} | {r['uncal']:.4f} | {r['c1']:.4f} | {r['c2']:.4f} | {r['c3']:.4f} | {r['c4']:.4f} | "
                 f"{r['chosen']:.4f} | " + "; ".join(f"{t} {per[t][0]:.2f} ({per[t][1]:+.2f})" for t in TARGETS))
    L.append("(uncal per-target MAE (bias): " + " || ".join(
        r["key"] + ": " + "; ".join(f"{t} {r['per_uncal'][t][0]:.2f} ({r['per_uncal'][t][1]:+.2f})" for t in TARGETS) for r in home) + ")")
    L.append("\n## per-layout diagnostic on the user sets (never a feature): bias before -> after (chosen model, OOF)")
    for t, sname in (("pa_deg", "paclick"), ("mt_mm", "user_test")):
        pool, a = pools[t], analyses[t]
        m = (pool["set"] == sname).to_numpy()
        sub = pool[m]
        y = sub["y"].to_numpy(float)
        before = sub["pred"].to_numpy(float) - y
        after = a["oof"][a["chosen"]][m] - y
        L.append(f"{t} ({sname}):")
        for lay in sorted(sub["layout"].unique()):
            mm = (sub["layout"] == lay).to_numpy()
            L.append(f"  {lay:<30} n={mm.sum():<3} bias {before[mm].mean():+.2f} -> {after[mm].mean():+.2f}   "
                     f"MAE {np.abs(before[mm]).mean():.2f} -> {np.abs(after[mm]).mean():.2f}")
    return "\n".join(L) + "\n"


def cmd_cv(a):
    out = os.path.join(ROOT, a.out) if not os.path.isabs(a.out) else a.out
    os.makedirs(out, exist_ok=True)
    tag = f"shift{a.click_shift:+.2f}".replace("+", "p").replace("-", "m")
    extra = [e.strip() for e in (a.extra_pa_keys or "").split(",") if e.strip()]
    sbk = parse_shift_by_key(a.click_shift_by_key)
    if extra or sbk:                  # 06g: tag the outputs so they never overwrite a default run
        tag += "_x" + "-".join(split_key_spec(e)[0] for e in extra) + "_" + "_".join(
            f"{k}{v:+.2f}".replace("+", "p").replace("-", "m") for k, v in sorted(sbk.items()))
    if a.runs:                    # 06f: evaluate other prediction dirs (default None = unchanged behaviour)
        for kv in a.runs.split(","):
            k, v = kv.split("=")
            RUNS[k.strip()] = v.strip()
    if a.target_rater:                # 06h: tag the outputs so they never overwrite a default run
        tag += "_" + a.target_rater
    feats, keys, pools, analyses = run_cv(a.click_shift, extra, sbk, a.target_rater)
    home = home_table(feats, keys, analyses)
    txt = report_text(pools, analyses, home, a.click_shift, feats, keys, sbk if (extra or sbk) else None)
    hashes = input_hashes(("expert35_clean", "neuage", "user_test_paclick", "user_test", *extra))
    params = make_params(pools, analyses, a.click_shift, hashes, extra, sbk)
    if a.runs:
        params["runs"] = dict(RUNS)
    if a.target_rater:
        params["target_rater"] = a.target_rater
        params["inputs_sha256"][rel(ak.EXPERT_XLSX)] = sha256_file(str(ak.EXPERT_XLSX))
    with open(os.path.join(out, f"report_{tag}.md"), "w", newline="\n", encoding="utf-8") as f:
        f.write(txt)
    with open(os.path.join(out, f"params_{tag}.json"), "w", newline="\n", encoding="utf-8") as f:
        json.dump(params, f, indent=1, default=float)
        f.write("\n")
    rows = []
    for t in TARGETS:
        p, an = pools[t], analyses[t]
        d = p[["set", "image_id", "group", "layout", "y", "pred"]].copy()
        for c in range(5):
            d[f"oof{c}"] = an["oof"][c]
        d.insert(0, "target", t)
        rows.append(d)
    pd.concat(rows).to_csv(os.path.join(out, f"oof_{tag}.csv"), index=False, lineterminator="\n", float_format="%.5f")
    print(txt)
    print("wrote", rel(out), tag)
    return 0


def cmd_apply(a):
    params = json.load(open(os.path.join(ROOT, a.params) if not os.path.isabs(a.params) else a.params, encoding="utf-8"))
    feats = load_set(a.pred_dir)
    out, nclip = apply_params(params, feats, a.force_cand)
    write_pred_csv(out, a.out_csv)
    print("wrote", a.out_csv, "rows", len(out), "clipped", nclip)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cv")
    c.add_argument("--out", default="runs/measure/06e_calib")
    c.add_argument("--click-shift", type=float, default=CLICK_SHIFT)
    c.add_argument("--runs", default=None, help="override prediction dirs: expert35=DIR,neuage=DIR,test=DIR (06f)")
    c.add_argument("--extra-pa-keys", default=None, help="06g: comma list of extra clicked-PA keys on test images, e.g. user_test_hard_paclick[@N]")
    c.add_argument("--click-shift-by-key", default=None, help="06g: per-set click shifts, e.g. paclick=-1.36,test_hard=-2.5")
    c.add_argument("--target-rater", default=None, help="06h: expert35 pool target = this rater's own values (R1..R7) instead of the 7-mean")
    c.set_defaults(fn=cmd_cv)
    p = sub.add_parser("apply")
    p.add_argument("--params", required=True)
    p.add_argument("--pred-dir", required=True)
    p.add_argument("--out-csv", required=True)
    p.add_argument("--force-cand", type=int, default=None)
    p.set_defaults(fn=cmd_apply)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
