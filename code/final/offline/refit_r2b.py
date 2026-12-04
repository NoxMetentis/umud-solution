# SPDX-License-Identifier: GPL-3.0-only
"""OFFLINE (R2b refit, not on the prediction path). Refits, as close to the original fits as the surviving code allows:
  B. the FL and MT parts of the member calibrators: calibrate.py build_pools + analyse_target (cmd_cv, click shift -1.36) on
     expert35 (35) + NeuAge (all 77, as the original fit: pool n = 112 for FL, 112 + 80 user MT labels = 192 for MT) + the 80 user MT
     labels; member frames = var_<m>_<set> = apply_tricks(load_set(run), tex, 0.5) of tree T_off (raw pixel geometry, no R_G1:
     calibrate.py never applied it). The stored FL / MT parts are identical in all 50 files, so one fit per member is written to all 50;
  C. PEXT k* (freeze_params.py section 3): expert35 and NeuAge half-A Theil-Sen slopes of log(key FL / stored_fl) on ln(FL_straight / FL_inner);
  D. G6C Sigma / tau2 (the fit code s37_build_copy.py is lost; re-written from the apply side lib_chain.apply_correction):
     expert-side chain outputs = lib_chain.Tree.run (tree --g6c-tree, default T_off = the tree the apply side corrects) on the 112 expert
     images with NESTED calibrators (calibrate.calibrated_frame rule: an image's model excludes its own group when the group is in the
     pool), taken on the 75 half-A expert images (35 expert35 + 40 NeuAge half A); primary formula fixed in advance (g6c_fit, below),
     4 sensitivity variants reported, none chosen by closeness to the stored values.
Label values are never printed or written: outputs are fitted parameters, pool sizes and gaps only.
  python refit_r2b.py --stage <test stage> --manifest <test manifest.csv> --e35-cache <c> --e35-images <d> --neu-cache <c> --neu-images <d>
                      --neu-key <77-row NeuAge key csv> --split <group,half csv> --labels <package labels/> --params <package params/>
                      --pa-refit <R2a refit dir with calib/> --out <dir>"""
import argparse, copy, glob, hashlib, json, os, shutil, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import refit_pa as RP  # noqa: E402  (fitlib/calibrate.py with the indicator calibrator indicator fitter / apply installed)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import theilslopes  # noqa: E402
C, LC = RP.C, RP.LC
MEMBERS = RP.MEMBERS
CHAINS = [("T_off", "g1"), ("T_off", "B0"), ("T_F", "g1"), ("T_F", "B0"), ("T_off", "g1f0")]


def h2n_of(d, pat, strip=""):
    out = {}
    for p in glob.glob(os.path.join(d, pat)):
        out[hashlib.sha256(open(p, "rb").read()).hexdigest()] = os.path.splitext(os.path.basename(p))[0][len(strip):]
    return out


def merge_stages(a, b, dst):
    """expert stage = expert35 stage + NeuAge stage, csv by csv (same headers)"""
    for src in glob.glob(os.path.join(a, "**", "*.csv"), recursive=True):
        rel = os.path.relpath(src, a); o = os.path.join(dst, rel); os.makedirs(os.path.dirname(o), exist_ok=True)
        x = open(src, "rb").read().decode("utf-8").rstrip("\n").split("\n"); y = open(os.path.join(b, rel), "rb").read().decode("utf-8").rstrip("\n").split("\n")
        assert x[0] == y[0], rel
        open(o, "wb").write(("\n".join(x + y[1:]) + "\n").encode("utf-8"))


# ---------------------------------------------------------------- B. FL / MT
def flmt_fit(xs, stage, keys, name):
    fx = RP.var_frame(xs, "T_off", name)
    feats = {"expert35": fx[fx.image_id.isin(keys["expert35_clean"].image_id)].reset_index(drop=True),
             "neuage": fx[fx.image_id.isin(keys["neuage"].image_id)].reset_index(drop=True),
             "test": RP.var_frame(stage, "T_off", name)}
    pools = C.build_pools(feats, keys, C.CLICK_SHIFT)
    RP.VARIANT = "off"
    return {t: (C.analyse_target(pools[t], t), len(pools[t])) for t in ("fl_mm", "mt_mm")}


def put(params, t, an):
    params["targets"][t]["chosen"] = an["chosen"]
    params["targets"][t]["model"] = an["models"][an["chosen"]]["__all__"]
    params["targets"][t]["all_models"] = {str(c): an["models"][c]["__all__"] for c in an["models"]}


# ---------------------------------------------------------------- C. PEXT
def kslope(cache_stage, key, ids):
    R = pd.read_csv(os.path.join(cache_stage, "fl_ends_test.csv"), dtype={"image_id": str}).set_index("image_id")
    R = R[R.index.isin(ids)].join(key.set_index("image_id")["fl_mm"].astype(float).rename("truth_fl"), how="inner").dropna()
    return float(theilslopes(np.log(R.truth_fl / R.stored_fl), np.log(R.fl_straight / R.fl_inner))[0]), int(len(R))


# ---------------------------------------------------------------- D. G6C
class NestedTree(LC.Tree):
    """lib_chain.Tree with nested calibrators on the expert images (calibrate.calibrated_frame rule)"""
    def __init__(self, stage, tree, ru, log, an, groups):
        super().__init__(stage, tree, ru, {}, log); self.an = an; self.groups = groups

    def calibrate_member(self, chain, name, rmap, od):
        raw = LC.load_set(self.run_dir(name))
        f2 = LC.apply_tricks(raw, self.tex(name), 0.5)
        RP.VARIANT, RP.FORCE0 = "a", chain == "g1f0"
        out = pd.DataFrame({"image_id": f2["image_id"]})
        g = f2["image_id"].map(self.groups).to_numpy()
        for t in ("pa_deg", "fl_mm", "mt_mm"):
            an = self.an[(self.tree, chain, name)][t]
            c = 0 if t == "mt_mm" else an["chosen"]                         # lib_chain.mt_raw_cands: raw MT
            v = np.full(len(f2), np.nan)
            for grp in pd.unique(g):
                m = g == grp
                v[m] = C.apply_model(C.model_for(an["models"][c], grp), f2[m], t)
            out[t] = LC.physio_clip(v, t)[0]
        p = os.path.join(od, "%s.csv" % name); LC.write_pred_csv(out, p)
        return p, f2.set_index("image_id")["fl"]


def g6c_fit(pa, fl, kpa, kfl, kmt, sets, variant="primary"):
    """Primary (fixed in advance): d = (ln(pa / key_pa), ln(fl / key_fl)) minus its per-set median (the apply side removes per-group
    medians of Delta); Sigma = cov(d, ddof 1); tau2 = var(h_key - per-set median h_key, ddof 1), h = ln FL + ln sin PA - ln MT (the
    true-consistency spread the apply side divides by, den = g Sigma g' + tau2)."""
    d = np.column_stack([np.log(pa / kpa), np.log(fl / kfl)]); hk = LC.hfun(kpa, kfl, kmt)
    ddof = 0 if variant == "ddof0" else 1
    def centre(x):
        if variant == "nocentre": return x
        f = "mean" if variant == "meancentre" else "median"
        return x - pd.DataFrame(x).groupby(sets).transform(f).to_numpy().reshape(x.shape)
    dc, hc = centre(d), centre(hk.reshape(-1, 1)).ravel()
    Sigma = np.cov(dc.T, ddof=ddof)
    if variant == "resid":       # tau2 = residual variance of the measured h after the linear error part g d
        hm = LC.hfun(pa, fl, kmt); e = centre((hm - hk).reshape(-1, 1)).ravel() - (LC.grad(pa) * dc).sum(1)
        tau2 = float(np.var(e, ddof=ddof))
    else:
        tau2 = float(np.var(hc, ddof=ddof))
    return Sigma, tau2


def main(argv=None):
    ap = argparse.ArgumentParser()
    for k in ("stage", "manifest", "e35-cache", "e35-images", "neu-cache", "neu-images", "neu-key", "split", "labels", "params", "pa-refit", "out"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--g6c-tree", default="T_off")
    ap.add_argument("--expect-neu", type=int, default=77, help="NeuAge key rows (77; only the synthetic local test uses another number)")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True); P = lambda *x: print(*x, flush=True)
    keys = {k: RP.read_key(os.path.join(a.labels, f)) for k, f in (("expert35_clean", "expert35_clean.v001.csv"),
            ("user_test_paclick", "user_test_paclick.v001.csv"), ("user_test", "user_test.v002.csv"))}
    keys["neuage"] = RP.read_key(a.neu_key)
    assert len(keys["neuage"]) == a.expect_neu and len(keys["user_test"]) == 80 and len(keys["expert35_clean"]) == 35
    half = {r.group: r.half for r in pd.read_csv(a.split, dtype=str).itertuples()}
    neuA = set(keys["neuage"].image_id[keys["neuage"].group.map(half) == "A"])
    P("NeuAge key rows %d, half A images %d (values not printed)" % (len(keys["neuage"]), len(neuA)))
    e35s, neus, xs = (os.path.join(a.out, s) for s in ("_e35_stage", "_neu_stage", "_x_stage"))
    RP.restage(a.e35_cache, e35s, h2n_of(a.e35_images, "im_*_arch.tif"))
    RP.restage(a.neu_cache, neus, h2n_of(a.neu_images, "*.tif"))
    merge_stages(e35s, neus, xs)
    for f in ("pa_refit", "flmt_refit", "pext_refit", "g6c_refit", "all_refit"):
        shutil.copytree(a.params, os.path.join(a.out, f), dirs_exist_ok=True)
    for p in glob.glob(os.path.join(a.pa_refit, "calib", "*", "*", "*.json")):            # R2a PA refit into pa_refit + all_refit
        rel = os.path.relpath(p, os.path.join(a.pa_refit, "calib"))
        for f in ("pa_refit", "all_refit"): shutil.copyfile(p, os.path.join(a.out, f, "calib", rel))
    # B
    rows, AN = [], {}
    for name in MEMBERS:
        res = flmt_fit(xs, a.stage, keys, name)
        st = json.load(open(os.path.join(a.params, "calib", "T_off", "g1", name + ".json")))
        for t, (an, n) in res.items():
            # The refit keeps the STORED candidate (its coefficients refit on the new pool); the select step's own choice is reported as
            # chosen_select. Reason: lib_chain.tail (G6C5 guard, lib_chain.py l.582-585) reads the ridge terms ('feat', 'mean', 'std', 'beta')
            # of calib/T_F/g1/R.json fl_mm and cannot run with a gbm (cand 4) model; R2b run 1 stopped there (KeyError 'feat').
            an["chosen_select"] = an["chosen"]; an["chosen"] = st["targets"][t]["chosen"]
            sm, nm = st["targets"][t]["model"], an["models"][an["chosen"]]["__all__"]
            rows.append(dict(member=name, target=t, n_pool=n, chosen_stored=st["targets"][t]["chosen"], chosen_refit=an["chosen"], chosen_select=an["chosen_select"],
                             feat_stored="|".join(sm.get("feat", [])), feat_refit="|".join(nm.get("feat", [])), model_maxdiff=RP.num_diff(nm, sm),
                             beta_stored="|".join("%.6f" % b for b in sm.get("beta", [])), beta_refit="|".join("%.6f" % b for b in nm.get("beta", [])),
                             impute_maxdiff=max(abs(nm["impute"][k] - sm["impute"][k]) for k in sm["impute"]) if "impute" in sm and "impute" in nm else None,
                             impute_hmm_diff=(nm["impute"]["h_mm"] - sm["impute"]["h_mm"]) if "impute" in sm and "impute" in nm else None,
                             impute_ppm_diff=(nm["impute"]["ppm"] - sm["impute"]["ppm"]) if "impute" in sm and "impute" in nm else None))
            P("FL/MT %s %s pool %d: chosen %s -> %s (select step: %s), feat %s -> %s, model max|d| %s, impute max|d| %s (h_mm %s, ppm %s)" % (name, t, n, rows[-1]["chosen_stored"],
              an["chosen"], an["chosen_select"], rows[-1]["feat_stored"], rows[-1]["feat_refit"], rows[-1]["model_maxdiff"], rows[-1]["impute_maxdiff"],
              rows[-1]["impute_hmm_diff"], rows[-1]["impute_ppm_diff"]))
        for tree, chain in CHAINS:
            for f in ("flmt_refit", "all_refit"):
                p = os.path.join(a.out, f, "calib", tree, chain, name + ".json"); js = json.load(open(p))
                for t, (an, n) in res.items(): put(js, t, an)
                open(p, "w", newline="\n", encoding="utf-8").write(RP.dumps(js))
        AN[name] = res
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "flmt_refit_compare.csv"), index=False, lineterminator="\n")
    # C
    ke, ne = kslope(e35s, keys["expert35_clean"], set(keys["expert35_clean"].image_id))
    kn, nn = kslope(neus, keys["neuage"], neuA)
    pst = json.load(open(os.path.join(a.params, "pext.json")))
    pext = dict(kstar=0.5 * (ke + kn), KSTAR={"expert35": ke, "neuageA": kn}, source=pst["source"])
    P("PEXT k* refit %.6f (expert35 %.6f n %d, neuageA %.6f n %d) vs stored %.6f (%.6f, %.6f)" % (pext["kstar"], ke, ne, kn, nn, pst["kstar"],
      pst["KSTAR"]["expert35"], pst["KSTAR"]["neuageA"]))
    for f in ("pext_refit", "all_refit"): open(os.path.join(a.out, f, "pext.json"), "w", newline="\n").write(RP.dumps(pext))
    # D: nested analyses for every (tree, chain, member): PA pool of R2a (expert35 + clicks), FL / MT pools of B
    ru_t = pd.read_csv(a.manifest, dtype={"image_id": str}).set_index("image_id")
    rmap = {i: LC.R_G1[l] for i, l in ru_t["layout"].items() if l in LC.R_G1}
    pk = {"expert35_clean": keys["expert35_clean"], "user_test_paclick": keys["user_test_paclick"]}
    an = {}
    for tree in (a.g6c_tree,):
        for chain in ("g1", "B0"):
            for name in MEMBERS:
                RP.VARIANT, RP.FORCE0 = "a", False
                st = json.load(open(os.path.join(a.params, "calib", tree, chain, name + ".json")))
                _, pool = RP.calibrate_member(name, tree, rmap if chain == "g1" else {}, e35s, a.stage, pk, st)
                an[(tree, chain, name)] = {"pa_deg": C.analyse_target(pool, "pa_deg", fitter=RP.fit_ind),
                                           "fl_mm": AN[name]["fl_mm"][0], "mt_mm": AN[name]["mt_mm"][0]}
    ids = list(keys["expert35_clean"].image_id) + list(keys["neuage"].image_id)
    lay = ["expert_benchmark"] * 35 + ["neuage"] * len(keys["neuage"])
    ru_x = pd.DataFrame({"image_id": ids, "layout": lay, "video_group": ids}).set_index("image_id")
    groups = dict(zip(keys["expert35_clean"].image_id, keys["expert35_clean"].group)); groups.update(zip(keys["neuage"].image_id, keys["neuage"].group))
    tr = NestedTree(xs, a.g6c_tree, ru_x, P, an, groups)
    g6p = tr.run(os.path.join(a.out, "_x_chain"))
    G6 = pd.read_csv(g6p, dtype={"image_id": str}).set_index("image_id")
    use = list(keys["expert35_clean"].image_id) + sorted(neuA)
    K = pd.concat([keys["expert35_clean"], keys["neuage"]]).set_index("image_id").loc[use]
    E = G6.loc[use]
    sets = np.array(["expert35"] * 35 + ["neuageA"] * len(neuA))
    gst = json.load(open(os.path.join(a.params, "g6c.json")))
    out = []
    for v in ("primary", "ddof0", "nocentre", "meancentre", "resid"):
        S, t2 = g6c_fit(E.pa_deg.to_numpy(float), E.fl_mm.to_numpy(float), K.pa_deg.to_numpy(float), K.fl_mm.to_numpy(float), K.mt_mm.to_numpy(float), sets, v)
        out.append(dict(variant=v, s00=S[0, 0], s01=S[0, 1], s11=S[1, 1], tau2=t2))
        P("G6C %-10s Sigma [[%.6f, %.6f], [%.6f, %.6f]] tau2 %.6f | stored [[%.6f, %.6f], [%.6f, %.6f]] tau2 %.6f" % (v, S[0, 0], S[0, 1], S[1, 0], S[1, 1], t2,
          *np.ravel(gst["Sigma"]), gst["tau2"]))
        if v == "primary":
            g = dict(Sigma=S.tolist(), tau2=t2, n_expert_images=int(len(E)), source="code/final/offline/refit_r2b.py g6c_fit (re-written; original s37_build_copy.py lost)")
            for f in ("g6c_refit", "all_refit"): open(os.path.join(a.out, f, "g6c.json"), "w", newline="\n").write(RP.dumps(g))
    pd.DataFrame(out).to_csv(os.path.join(a.out, "g6c_refit_variants.csv"), index=False, lineterminator="\n")
    P("G6C on %d half-A expert images (expert35 %d, NeuAge A %d)" % (len(E), 35, len(neuA)))


if __name__ == "__main__":
    main()
