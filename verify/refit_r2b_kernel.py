# SPDX-License-Identifier: GPL-3.0-only
import sys, time
print("BOOT", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "refit (part 2b): NeuAge (77) + expert35 -> FL / MT calibrators, PEXT k*, G6C; rebuilt outputs", flush=True)
"""Private Kaggle CPU kernel, internet ON for one pinned pip install (smp 0.5.0, timm 1.0.26), as the earlier verify kernels. Reads NeuAge labels (all 77 rows, half A and half B, as the original fits did) ONLY here;
prints / writes only fitted parameters, pool sizes and distances, never a label value.
Inputs: this package (pinned version), competition test images, the public-solution dataset (its copy of the OSF expert benchmark: 35
images + xlsx scale column), our private weights dataset, our private dataset umud-ft07a-data-v1 (NeuAge clean images neuage__<id>.tif and
labels__split.csv = person -> half; the half-A trace file in it is NOT read), our private dataset umud-neuage-key-v1 (neuage.v001.csv =
answer_keys/neuage.v001.csv, the key calibrate.py load_keys('neuage') used; sha256 checked).
Steps: 0 audited sha256; 1 expert35 members (R2a); 2 NeuAge ruler (offline/neuage_ruler.py) + paint + members for the 77 key images, and a
second member run with the ROI bottom + 1 (sensitivity); 3 baselines 95beabc6 / 7d36ee86 from the shipped cache; 4 R2a refit_pa;
5 refit_r2b (primary ruler, then ROI+1); 6 package copies with each refit parameter set -> build_final --t1088-pa-undo -> distance."""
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
def one(pat):
    c = sorted(set(glob.glob(pat, recursive=True))); assert len(c) == 1, (pat, c); return c[0]
E35 = os.path.dirname(one("/kaggle/input/**/static/benchmark_dataset_architecture_v0.1.0/im_01_arch.tif"))
XLSX = E35 + "/Results_benchmark_architecture_v0.1.0.xlsx"
W = os.path.dirname(one("/kaggle/input/**/v3_fasc_best.pt"))
NKEY = one("/kaggle/input/**/neuage.v001.csv")
SPLIT = one("/kaggle/input/**/labels__split.csv")
NSRC = os.path.dirname(SPLIT)
print("PKG", PKG, "| TEST", TEST, "| E35", E35, "| W", W, "| NSRC", NSRC, flush=True)
OUT = "/kaggle/working/out"; os.makedirs(OUT, exist_ok=True); rows = []
H = dict(PB="7d36ee86c97d8960ff4d7f8d25ef5acd41abb9947e482e288c3f9830377f739c", UNDO="95beabc625195717e295fe9db0c12940eea9f03368aef380ea62a0663f64b1e0",
         NKEY="a253249b89005aac6cf0c06be2491be64d8716004514733785568b133e66a536")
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
    "code/final/offline/neuage_ruler.py": "0216263c5d9e4aa8368934300dcb9718c819a9915168b06729df62c4c6e7647e",
    "code/final/offline/refit_r2b.py": "7df223930071e0e5f45a8e61e69376c24512a9bee93aa54766a61dc52081da11",
    "code/final/offline/fitlib/neuage_extract.py": "79e44b7f22e5404b9396f85eec2a75423889acd6f16edda072b47879cdcbb157",
    "labels/user_test.v002.csv": "0b38e804bbd9399dae820aad320f58fc84bcf74e88a46399152118a791db485a",
    "code/final/params/g6c.json": "6e06073f4db6106f1cc81008ee957facc55ea21a234c1a5d794d7de35f823e66",
}
_b = {f: sha(os.path.join(PKG, f)) for f, h in AUDITED.items() if sha(os.path.join(PKG, f)) != h}
check("audited_full_sha256", not _b and len(AUDITED) > 0, str(_b))
WSHA = {"apo_best.pt": "e1c31246", "v2_fasc_best.pt": "cb222572", "v3_fasc_best.pt": "6a61b86d"}
_w = {f: sha(os.path.join(W, f))[:8] for f in WSHA}
check("weights_sha256", _w == WSHA, str(_w))
check("pip_smp_0.5.0_timm_1.0.26", _v == {"segmentation-models-pytorch": "0.5.0", "timm": "1.0.26"}, str(_v))
check("neuage_key_sha256_a253249b", sha(NKEY) == H["NKEY"], sha(NKEY)[:8])
py = sys.executable
# 1
run([py, F + "/offline/expert35_members.py", "--images", E35, "--xlsx", XLSX, "--weights", W, "--out", "/kaggle/working/e35"])
check("expert35_member_cache_35", len(pd.read_csv("/kaggle/working/e35/member_cache/index.csv")) == 35)
# 2
ids = sorted(pd.read_csv(NKEY, dtype=str, keep_default_na=False)["image_id"])          # ids only; no label value is read here
NI = "/kaggle/working/neu_imgs"; os.makedirs(NI, exist_ok=True)
miss = [i for i in ids if not os.path.exists(NSRC + "/neuage__%s.tif" % i)]
check("neuage_77_images_present", len(ids) == 77 and not miss, "%d ids, %d missing" % (len(ids), len(miss)))
for i in ids: shutil.copyfile(NSRC + "/neuage__%s.tif" % i, NI + "/%s.tif" % i)
open("/kaggle/working/neu_ids.txt", "w").write("\n".join(ids))
sys.path.insert(0, F); import members as MB
for tag, extra in (("", []), ("_tb1", ["--tb-plus1"])):
    rul = "/kaggle/working/ruler_neuage%s.csv" % tag
    run([py, F + "/offline/neuage_ruler.py", "--images", NI, "--ids", "@/kaggle/working/neu_ids.txt", "--out", rul] + extra)
    shutil.copyfile(rul, OUT + "/ruler_neuage%s.csv" % tag)
    paths = [NI + "/%s.tif" % i for i in ids]
    if not tag: MB.paint(paths, W, "/kaggle/working/neu_maps", lambda m: print(m, flush=True), threads=4)
    MB.build_cache(paths, "/kaggle/working/neu_maps", rul, "/kaggle/working/neu_cache%s" % tag, lambda m: print(m, flush=True))
    check("neuage_member_cache%s_77" % tag, len(pd.read_csv("/kaggle/working/neu_cache%s/index.csv" % tag)) == 77)
# 3
BW = "/kaggle/working/base_work"
run([py, F + "/build_final.py", "--images", TEST, "--out", OUT + "/base_undo.csv", "--t1088-pa-undo", "--work", BW])
check("baseline_95beabc6", sha(OUT + "/base_undo.csv") == H["UNDO"], sha(OUT + "/base_undo.csv")[:8])
# 4
RA = OUT + "/r2a"
run([py, F + "/offline/refit_pa.py", "--stage", BW + "/stage", "--manifest", BW + "/manifest.csv", "--e35-cache", "/kaggle/working/e35/member_cache",
     "--e35-images", E35, "--labels", PKG + "/labels", "--params", F + "/params", "--out", RA])
# 5
for tag in ("", "_tb1"):
    run([py, F + "/offline/refit_r2b.py", "--stage", BW + "/stage", "--manifest", BW + "/manifest.csv", "--e35-cache", "/kaggle/working/e35/member_cache",
         "--e35-images", E35, "--neu-cache", "/kaggle/working/neu_cache%s" % tag, "--neu-images", NI, "--neu-key", NKEY, "--split", SPLIT,
         "--labels", PKG + "/labels", "--params", F + "/params", "--pa-refit", RA, "--out", OUT + "/r2b%s" % tag])
    for d in glob.glob(OUT + "/r2b%s/_*" % tag): shutil.rmtree(d)          # restaged member tables / expert chain: not kept (label-free but not needed)
cm = pd.read_csv(OUT + "/r2b/flmt_refit_compare.csv")
check("flmt_pool_sizes_112_192", bool(((cm.target == "fl_mm") <= (cm.n_pool == 112)).all() and ((cm.target == "mt_mm") <= (cm.n_pool == 192)).all()),
      str(cm.groupby("target").n_pool.unique().to_dict()))
check("flmt_INFO", False, "select step picks the stored candidate in %d / 20 (refit keeps the stored one), %d / 20 same features" % ((cm.chosen_stored == cm.chosen_select).sum(), (cm.feat_stored.fillna("") == cm.feat_refit.fillna("")).sum()))
# 6
TOLS = {"pa_deg": 6.0, "fl_mm": 12.0, "mt_mm": 3.0}
def dist(a, b):
    A = pd.read_csv(a).set_index("image_id"); B = pd.read_csv(b).set_index("image_id").loc[A.index]
    d = (A[list(TOLS)] - B[list(TOLS)]).abs(); su = sum(d[t] / TOLS[t] for t in TOLS) / 3.0
    return "rows differ %d / %d, max |dPA| %.4f, |dFL| %.4f, |dMT| %.4f, mean %.3g su, max row %.3g su" % (
        int((d.max(axis=1) > 0).sum()), len(d), d.pa_deg.max(), d.fl_mm.max(), d.mt_mm.max(), su.mean(), su.max())
for tag in ("", "_tb1"):
    for ps in ("pa_refit", "flmt_refit", "pext_refit", "g6c_refit", "all_refit"):
        if tag and ps == "pa_refit": continue
        PR = "/kaggle/working/pkg_x"; shutil.rmtree(PR, ignore_errors=True)
        shutil.copytree(PKG, PR, ignore=shutil.ignore_patterns("__pycache__"))
        shutil.rmtree(PR + "/code/final/params"); shutil.copytree(OUT + "/r2b%s/%s" % (tag, ps), PR + "/code/final/params")
        o = OUT + "/out%s_%s.csv" % (tag, ps)
        rc, txt = run([py, PR + "/code/final/build_final.py", "--images", TEST, "--out", o, "--t1088-pa-undo", "--work", "/kaggle/working/w_x"], check=False)
        shutil.rmtree("/kaggle/working/w_x", ignore_errors=True)
        if rc != 0 or not os.path.exists(o):     # a refit parameter set the apply code cannot run (e.g. lib_chain.tail G6C5 needs 'ratio' in R's FL ridge)
            check("output%s_%s_INFO" % (tag, ps), False, "build_final failed rc %d: %s" % (rc, ([l for l in txt.splitlines() if l.strip()] or [""])[-1][:200]))
            continue
        check("output%s_%s_INFO" % (tag, ps), sha(o) == H["UNDO"], "%s vs 95beabc6: %s" % (sha(o)[:8], dist(o, OUT + "/base_undo.csv")))
for f in sorted(glob.glob(OUT + "/**/*", recursive=True)):
    if os.path.isfile(f): print("SHA", f, sha(f), flush=True)
r = pd.DataFrame(rows); hard = r[~r.check.str.endswith("_INFO")]
print("SUMMARY", "ALL_PASS" if hard.ok.all() else "SOME_FAIL", "(hard %d / %d; INFO = refit distances)" % (hard.ok.sum(), len(hard)), "%.0fs" % (time.time() - T0), flush=True)
