"""OFFLINE (not on the prediction path). Freezes every fitted number the clean chain uses into code/final/params/, so that
code/final/build_final.py never reads a label file, a manifest, a ruler table or a test-id table at prediction time.

What is frozen (all DECLARED in code/final/params/PARAMS.md):
  calib/<tree>/<chain>/<member>.json : per-member calibrator params = the stored FL/MT params of the audit40 tree + the PA model that
      calib_07ad.calibrate_member (variant a, is_click indicator) refits on expert35 + the 28 user PA clicks (user labels, shift -1.36).
      chain g1 = true-geometry-first (R on the test rows), chain B0 = same without R (used only for the survival factor).
  g6c.json   : Sigma, tau2 of the G6C PA-FL joint correction (75 half-A expert images, stored nested tables; s37 load_experts/fit_params).
  pext.json  : k* of the PEXT top-up = mean of the expert35 / NeuAge-A raw FL slopes (r34_topup.py KSTAR).
  ocr_proto.npz : the 10 word templates of the muscle-tag reader (runs/audit68/ocr68.py PROTO, cut once from 10 named exemplar images).
      (2026-11-27: ocr_proto.npz is no longer shipped, because it held pixel crops of competition test images. It is replaced by
      params/ocr_proto.json = image sha256 + ROI + crop box + template sha256, written by offline/ocr_proto_boxes.py; tags.py cuts
      the same templates at run time from the attached test folder. Section 4 below is kept as the record of how they were first cut.)
Run from the repo root:  python code/final/offline/freeze_params.py"""
import os, sys, json, time, hashlib
print("BOOT", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "freeze_params.py", flush=True)
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
os.chdir(ROOT)
OUTP = os.path.join(ROOT, "code", "final", "params")
sys.path.insert(0, os.path.join(ROOT, "runs", "audit31"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import s31lib as L  # noqa: E402
from s31lib import G, CA  # noqa: E402

sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
A40 = os.path.join(ROOT, "runs", "audit40", "trees")
MEMBERS = ["H0", "T1", "T2", "T3", "MB", "V1", "V2", "V3", "N1", "R"]
REF = os.path.join(ROOT, "runs", "audit68", "work", "clean")


def strip(p2):
    """keep only what the apply side reads (chosen / model / all_models per target); provenance goes to PARAMS.md"""
    return {"targets": {t: {k: p2["targets"][t][k] for k in ("chosen", "model", "all_models")} for t in ("pa_deg", "fl_mm", "mt_mm")}}


def dump(obj, p):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w", newline="\n", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=1, sort_keys=True, default=float); fh.write("\n")


# ---------------------------------------------------------------- 1. member calibrators
CA.LOG = open(os.path.join(ROOT, "runs", "rebuild", "s2", "freeze_calib.log"), "w", newline="\n")
ru, keys = CA.setup()
check = []
for tree in ("T_off", "T_F"):
    L.restore_stored()
    base = os.path.join(A40, tree)
    L.set_roots({g: os.path.join(base, g) for g in L.GROUPS}, L.STORED_CONSTS, os.path.join(base, "tex_test.csv"))
    for chain, rmap_on in (("g1", True), ("B0", False)):
        CA.VARIANT, CA.FORCE0, CA.STRICT = "a", False, False
        rmap = {i: G.R_G1[l] for i, l in ru["layout"].items() if l in G.R_G1} if rmap_on else {}
        tmp = os.path.join(ROOT, "runs", "rebuild", "s2", "freeze_tmp", tree, chain); os.makedirs(tmp, exist_ok=True)
        for name in MEMBERS:
            p, info, _ = CA.calibrate_member(name, rmap, tmp, keys)
            p2 = CA.ANS[name][1]
            dump(strip(p2), os.path.join(OUTP, "calib", tree, chain, name + ".json"))
            ref = os.path.join(REF, tree, "a_g1" if chain == "g1" else "a_B0", "g1", name + ".csv")
            same = os.path.exists(ref) and sha(ref) == sha(p)
            check.append((tree, chain, name, sha(p)[:8], same))
            print(tree, chain, name, "PA cand", info["chosen"], "out", sha(p)[:8], "== audit68 clean chain file:", same, flush=True)

# ---------------------------------------------------------------- 2. G6C Sigma / tau2
import importlib.util  # noqa: E402
spec = importlib.util.spec_from_file_location("s37", os.path.join(ROOT, "runs", "audit67", "g6c_replay", "s37_build_copy.py"))
S37 = importlib.util.module_from_spec(spec); spec.loader.exec_module(S37)
E = S37.load_experts()
Sigma, tau2 = S37.fit_params(E.pa.to_numpy(float), E.fl.to_numpy(float), E.key_pa.to_numpy(float), E.key_fl.to_numpy(float), E.key_mt.to_numpy(float), E["set"].to_numpy())
dump(dict(Sigma=Sigma.tolist(), tau2=float(tau2), n_expert_images=int(len(E)), source="runs/audit67/g6c_replay/s37_build_copy.py load_experts + fit_params"),
     os.path.join(OUTP, "g6c.json"))
print("G6C Sigma", Sigma.tolist(), "tau2", tau2, flush=True)

# ---------------------------------------------------------------- 3. PEXT k*
from scipy.stats import theilslopes  # noqa: E402
R = pd.read_csv("runs/research34/fl_ends_reads.csv").set_index("image_id")
X = pd.read_csv("runs/audit40/exp_stages_EXP_F.csv").set_index("image_id")
R["m"] = np.log(R.fl_straight / R.fl_inner)
KSTAR = {}
for L_ in ("expert35", "neuageA"):
    g = R[R.layout == L_]; KSTAR[L_] = float(theilslopes(np.log(X.loc[g.index, "truth_fl"] / g.stored_fl), g.m)[0])
kstar = 0.5 * (KSTAR["expert35"] + KSTAR["neuageA"])
dump(dict(kstar=kstar, KSTAR=KSTAR, source="runs/research34/r34_topup.py (expert35 + NeuAge half A raw FL slope on m = ln(FL_straight / FL_inner))"),
     os.path.join(OUTP, "pext.json"))
print("PEXT kstar", kstar, KSTAR, flush=True)

# ---------------------------------------------------------------- 4. OCR prototypes (ocr68.py PROTO, tokens_of copied)
from PIL import Image  # noqa: E402
from scipy import ndimage as ndi  # noqa: E402
sys.path.insert(0, os.path.join(ROOT, "code", "final"))
import tags as TG  # noqa: E402  (same tokens_of as ocr68.py, with layout/ROI passed in)
rut = pd.read_csv("runs/ruler/20261009T075203Z/ruler_test.csv").set_index("image_id")
IMG = "data/test_images_v2/test_set_v2/"
PROTO = [(TG.SIE, "RF", "IMG_00197.tif", "last"), (TG.SIE, "VL", "IMG_00205.tif", "last"), (TG.SIE, "GM", "IMG_00207.tif", "last"), (TG.SIE, "gm", "IMG_00200.tif", "last"),
         (TG.LUM, "gm", "IMG_00254.png", "first"), (TG.LUM, "vl", "IMG_00255.png", "first"), (TG.LUM, "rf", "IMG_00256.png", "first"),
         (TG.LUM, "VL", "IMG_00289.png", "first"), (TG.LUM, "GM", "IMG_00265.png", "last"), (TG.LUM, "RF", "IMG_00291.png", "last")]
arrs, meta = {}, []
for k, (lay, name, ex, which) in enumerate(PROTO):
    r = rut.loc[ex]
    lines = TG.tokens_of(IMG + ex, lay, (int(r.roi_l), int(r.roi_t), int(r.roi_r), int(r.roi_b)))
    ln = max(lines, key=lambda L2: (len(L2) >= 2, sum(t.shape[1] for t in L2)))
    arrs["p%02d" % k] = ln[0] if which == "first" else ln[-1]
    meta.append([lay, name])
np.savez(os.path.join(OUTP, "ocr_proto.npz"), **arrs)
dump(dict(order=meta, source="runs/audit68/ocr68.py PROTO (10 word crops, exemplars read by eye once)"), os.path.join(OUTP, "ocr_proto.json"))
print("OCR prototypes", [(m, arrs["p%02d" % k].shape) for k, m in enumerate(meta)], flush=True)
print("calib checks: %d / %d member outputs equal the audit68 clean-chain files" % (sum(c[4] for c in check), len(check)))
print("DONE", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
