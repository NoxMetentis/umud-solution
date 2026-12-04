# SPDX-License-Identifier: GPL-3.0-only
import sys, time
print("BOOT", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "refit (part 2a): expert35 repaint + members -> PA calibrators (50 files) + PEXT expert35 slope -> rebuilt outputs", flush=True)
"""Private Kaggle CPU kernel, internet ON for one pinned pip install (smp 0.5.0, timm 1.0.26), as the earlier verify kernels. Inputs: this package (pinned version), competition data (test images), the public solution
dataset (only its copy of the OSF UMUD expert benchmark: 35 images + the results xlsx, of which only ImageID and the scale column are
read), and our private weights dataset (the 3 painter weights shipped with the package). No NeuAge data, no answer key outside labels/.
Steps / checks:
 0. audited full sha256 of the code files used;
 1. offline/expert35_members.py: expert35 ruler (xlsx scale, whole-picture ROI), CPU float32 paint, 10 members x 2 trees -> 35 images;
 2. build_final.py (shipped member cache) --t1088-pa-undo == 95beabc6 and default == 7d36ee86 (baselines; work/stage gives the test-side frames);
 3. offline/refit_pa.py: refit of the PA part of the 50 calibrators + the expert35 PEXT slope; per-file comparison with the stored params
    (pa_refit_compare.csv); FL / MT parts must stay byte-identical;
 4. a copy of the package with the refit calibrators -> build_final --t1088-pa-undo and default; distance to 95beabc6 / 7d36ee86
    (rows differing, max |d| per target, mean score units = mean over rows of (|dPA|/6 + |dFL|/12 + |dMT|/3) / 3).
Expected: near, not exact (the expert35 maps are re-painted on another CPU; the expert35 ruler's top / bottom ROI is inferred)."""
import os, glob, subprocess, threading, hashlib, json, shutil
T0 = time.time()
def hb():
    while True:
        time.sleep(60); print("HEARTBEAT elapsed=%.0fs" % (time.time() - T0), flush=True)
threading.Thread(target=hb, daemon=True).start()
def run(cmd, check=True):
    print("RUN", " ".join(cmd), flush=True)
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    out = []
    for line in p.stdout: print(line, end="", flush=True); out.append(line)
    rc = p.wait()
    if check and rc != 0: raise SystemExit("FAILED rc=%d" % rc)
    return rc, "".join(out)
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
import numpy as np, pandas as pd
_pk = sorted(glob.glob("/kaggle/input/**/code/final/build_final.py", recursive=True)); assert len(_pk) == 1, _pk
PKG = os.path.dirname(os.path.dirname(os.path.dirname(_pk[0]))); F = PKG + "/code/final"
TEST = sorted({os.path.dirname(p) for p in glob.glob("/kaggle/input/**/IMG_00001.tif", recursive=True) if "test" in p})[0]
def one_dir(pat):
    c = sorted({os.path.dirname(p) for p in glob.glob(pat, recursive=True)}); assert len(c) == 1, (pat, c); return c[0]
E35 = one_dir("/kaggle/input/**/static/benchmark_dataset_architecture_v0.1.0/im_01_arch.tif")
XLSX = E35 + "/Results_benchmark_architecture_v0.1.0.xlsx"
W = one_dir("/kaggle/input/**/v3_fasc_best.pt")
print("PKG", PKG, "| TEST", TEST, "| E35", E35, "| W", W, flush=True)
OUT = "/kaggle/working/out"; os.makedirs(OUT, exist_ok=True); rows = []
H = dict(PB="7d36ee86c97d8960ff4d7f8d25ef5acd41abb9947e482e288c3f9830377f739c", UNDO="95beabc625195717e295fe9db0c12940eea9f03368aef380ea62a0663f64b1e0")
def check(n, ok, d=""):
    rows.append(dict(check=n, ok=bool(ok), detail=d)); print("CHECK", n, "PASS" if ok else "FAIL", d, flush=True)
    pd.DataFrame(rows).to_csv(OUT + "/results.csv", index=False, lineterminator="\n")
# pip (as verify/cpu_default_paint_check.py, gpu_rebuild_kernel.py, newimg_check_kernel.py): the painter needs smp + timm, pinned as ENVIRONMENT.md
run([sys.executable, "-m", "pip", "install", "segmentation-models-pytorch==0.5.0", "timm==1.0.26"])
import importlib.metadata as _im
_v = {m: _im.version(m) for m in ("segmentation-models-pytorch", "timm")}
# 0
AUDITED = {
    "code/final/build_final.py": "c8de07fdd7c1d4398855771788794b3d74b8a07a7cbc8e778db40f0c2440cf63",
    "code/final/members.py": "cfa383e5c0e4205377d94e366d3444c755762beeb9509f595518f3776faf79ca",
    "code/final/measure40.py": "6c0873b4260ced0999e5cb8fd3c31ef295232d2d7a4b0b64ce6fb8c89c6fc685",
    "code/final/lib_chain.py": "b054552a4aa568d3a68624c82a02255a3569862778cefae923135b292bfd7d46",
    "code/final/ruler.py": "4b13a59b7ea52926b7641f204999dbce98d96d51ec49371b25dae015896f37ff",
    "code/final/tags.py": "b8c00f80ba262e83ad57a02de9b25dcd57db11e0cf87473d22be3b42d935675b",
    "code/final/seg_common.py": "849db4c6e49819150af7ac1e91100ab4f24a2773f9e439d33302dd1345693f6b",
    "code/final/offline/expert35_ruler.py": "3ccceacac052225fd50e414fc42dbbbff527dda04ec1d839c7aa105b1d1d409e",
    "code/final/offline/expert35_members.py": "44e24e82154be670c2d66aa6404eb4cad6b80275f2ae9f3ef12f31ba309548c6",
    "code/final/offline/refit_pa.py": "136b7132e2eaf6c6c1dde43492625adfaa1f4e2f952fc1648765bcbe7ffeb8fd",
    "code/final/offline/fitlib/calibrate.py": "e85ac65565f434275c4e2c5496da7d79a7440840815de0a27d377677c24de099",
    "code/final/offline/fitlib/umud_metric.py": "41a13a3b6e663f307c02d34912bee9f58aaca28030a28b4c49d337a9f0507263",
    "code/final/offline/fitlib/answer_keys.py": "e5a52366cd9de0a541a0c777143aa789748807b5cd6da050303f25c67b7c204c",
    "labels/expert35_clean.v001.csv": "36c7b58943e3cafd54bbc0ad8b783a35477cd2f9978e949815ee02209dd7ec9d",
    "labels/user_test_paclick.v001.csv": "dc748d490feb6feb439091c1ef09ceddbd47cc8001a1922b4646b443b063718a",
    "code/final/params/pext.json": "f77cea91c2540f44210c84cc506407e5c7f9423361bfc94969b6cea63c999c6f",
}
_b = {f: sha(os.path.join(PKG, f)) for f, h in AUDITED.items() if sha(os.path.join(PKG, f)) != h}
check("audited_full_sha256", not _b and len(AUDITED) > 0, str(_b))
WSHA = {"apo_best.pt": "e1c31246", "v2_fasc_best.pt": "cb222572", "v3_fasc_best.pt": "6a61b86d"}
_w = {f: sha(os.path.join(W, f))[:8] for f in WSHA}
check("weights_sha256", _w == WSHA, str(_w))
check("pip_smp_0.5.0_timm_1.0.26", _v == {"segmentation-models-pytorch": "0.5.0", "timm": "1.0.26"}, str(_v))
# 1
py = sys.executable
run([py, F + "/offline/expert35_members.py", "--images", E35, "--xlsx", XLSX, "--weights", W, "--out", "/kaggle/working/e35"])
idx = pd.read_csv("/kaggle/working/e35/member_cache/index.csv")
check("expert35_member_cache_35_images", len(idx) == 35, "%d" % len(idx))
shutil.copyfile("/kaggle/working/e35/ruler_expert35.csv", OUT + "/ruler_expert35.csv")
# 2
BW = "/kaggle/working/base_work"
run([py, F + "/build_final.py", "--images", TEST, "--out", OUT + "/base_undo.csv", "--t1088-pa-undo", "--work", BW])
check("baseline_shipped_cache_95beabc6", sha(OUT + "/base_undo.csv") == H["UNDO"], sha(OUT + "/base_undo.csv")[:8])
run([py, F + "/build_final.py", "--images", TEST, "--out", OUT + "/base_def.csv", "--work", "/kaggle/working/base_def_work"])
check("baseline_shipped_cache_default_7d36ee86", sha(OUT + "/base_def.csv") == H["PB"], sha(OUT + "/base_def.csv")[:8])
# 3
RF = OUT + "/refit"
run([py, F + "/offline/refit_pa.py", "--stage", BW + "/stage", "--manifest", BW + "/manifest.csv", "--e35-cache", "/kaggle/working/e35/member_cache",
     "--e35-images", E35, "--labels", PKG + "/labels", "--params", F + "/params", "--out", RF])
cmp_ = pd.read_csv(RF + "/pa_refit_compare.csv")
check("refit_50_files", len(cmp_) == 50 and len(glob.glob(RF + "/calib/*/*/*.json")) == 50, "%d" % len(cmp_))
check("refit_pool_sizes_63", bool((cmp_.n_pool == 63).all()), str(cmp_.n_pool.value_counts().to_dict()))
check("fl_mt_parts_unchanged", bool(cmp_.fl_mt_unchanged.all()), "")
check("pa_parts_bytes_equal_INFO", bool(cmp_.bytes_equal.all()), "%d / 50 byte-identical, %d / 50 same chosen candidate, %d / 50 same features" % (
    cmp_.bytes_equal.sum(), (cmp_.chosen_stored == cmp_.chosen_refit).sum(), (cmp_.feat_stored.fillna("") == cmp_.feat_refit.fillna("")).sum()))
pe = json.load(open(RF + "/pext_expert35_refit.json"))
check("pext_expert35_slope_INFO", abs(pe["KSTAR_expert35_refit"] - pe["KSTAR_expert35_stored"]) < 1e-12,
      "refit %.6f vs stored %.6f (n %d); k* would move by %.6f" % (pe["KSTAR_expert35_refit"], pe["KSTAR_expert35_stored"], pe["n_images"],
                                                                  0.5 * (pe["KSTAR_expert35_refit"] - pe["KSTAR_expert35_stored"])))
# 4
PR = "/kaggle/working/pkg_refit"
shutil.copytree(PKG, PR, ignore=shutil.ignore_patterns("__pycache__"))
for p in glob.glob(RF + "/calib/*/*/*.json"):
    shutil.copyfile(p, os.path.join(PR, "code/final/params/calib", os.path.relpath(p, RF + "/calib")))
TOLS = {"pa_deg": 6.0, "fl_mm": 12.0, "mt_mm": 3.0}
def dist(a, b):
    A = pd.read_csv(a).set_index("image_id"); B = pd.read_csv(b).set_index("image_id").loc[A.index]
    d = (A[list(TOLS)] - B[list(TOLS)]).abs()
    su = sum(d[t] / TOLS[t] for t in TOLS) / 3.0
    return "rows differ %d / %d, max |dPA| %.4f, |dFL| %.4f, |dMT| %.4f, mean %.3g su, max row %.3g su" % (
        int((d.max(axis=1) > 0).sum()), len(d), d.pa_deg.max(), d.fl_mm.max(), d.mt_mm.max(), su.mean(), su.max())
for tag, extra, ref in (("undo", ["--t1088-pa-undo"], OUT + "/base_undo.csv"), ("def", [], OUT + "/base_def.csv")):
    o = OUT + "/refit_%s.csv" % tag
    run([py, PR + "/code/final/build_final.py", "--images", TEST, "--out", o, "--work", "/kaggle/working/refit_%s_work" % tag] + extra)
    hh = H["UNDO"] if tag == "undo" else H["PB"]
    check("refit_params_output_%s_INFO" % tag, sha(o) == hh, "%s vs %s: %s" % (sha(o)[:8], hh[:8], dist(o, ref)))
for f in sorted(glob.glob(OUT + "/**/*", recursive=True)):
    if os.path.isfile(f): print("SHA", f, sha(f), flush=True)
r = pd.DataFrame(rows); hard = r[~r.check.str.endswith("_INFO")]
print("SUMMARY", "ALL_PASS" if hard.ok.all() else "SOME_FAIL", "(hard checks %d / %d; INFO checks report the refit distance)" % (hard.ok.sum(), len(hard)),
      "%.0fs" % (time.time() - T0), flush=True)
