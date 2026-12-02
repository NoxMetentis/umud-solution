# SPDX-License-Identifier: GPL-3.0-only
import sys, time
print("BOOT", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "R2b refit: NeuAge (77) + expert35 -> FL / MT calibrators, PEXT k*, G6C; rebuilt outputs", flush=True)
"""Private Kaggle CPU kernel, internet ON for one pinned pip install (smp 0.5.0, timm 1.0.26), as the earlier verify kernels. Reads NeuAge labels (all 77 rows, half A and half B, as the original fits did) ONLY here;
prints / writes only fitted parameters, pool sizes and distances, never a label value.
Inputs: this package (pinned version), competition test images, the public partner dataset (its copy of the OSF expert benchmark: 35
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
    "code/final/build_final.py": "6b6fb6922320e651318e035f3fdc8499c7be123700c1d9191f6641bb10155711",
    "code/final/members.py": "b5a09fddd3585cd2e958cfd2eb6bf507871b3ddc12d1c9033eed50272693cbf6",
    "code/final/measure40.py": "f93a7f4350fcb04e901f7a2049d717eba46885c9722d1e307872ce1feb85a7ab",
    "code/final/lib_chain.py": "b3deec267debc7661d857644f8aa29da3d373c566ae569f05dd2f0b9565035e6",
    "code/final/ruler.py": "7a615da007ce21f12e5e5f8e55a19293621eb283767ff2e3e11fb00f33f7fc28",
    "code/final/tags.py": "fd77979c443e6fd572ba96f4f8b7a2d73fa3b8634bfec484a63a9bffd0a21613",
    "code/final/seg_common.py": "533dc7ac7aac47ccab1f817ab855a61f30ee553a771cb9e6549c497fbc3071d6",
    "code/final/offline/expert35_ruler.py": "a1d766c1d97f9e16dda92e4e9d56df8b604c93ed0395c7673bdbcccc58cbbfa0",
    "code/final/offline/expert35_members.py": "44e24e82154be670c2d66aa6404eb4cad6b80275f2ae9f3ef12f31ba309548c6",
    "code/final/offline/refit_pa.py": "ba145636597bb5bf7e0a1ea77d03c1267301eb46b69019d3bef8df1a9879a06c",
    "code/final/offline/fitlib/calibrate.py": "d486c3da766720bafb4da9bf8fff11ccf9c9e24df0903db1f7a5cbd0384008f6",
    "code/final/offline/fitlib/umud_metric.py": "5a61fa5d4c38ef64b3bc30093ed30571e369cdaf41708dab42c0be2c7849ab7d",
    "code/final/offline/fitlib/answer_keys.py": "e5a52366cd9de0a541a0c777143aa789748807b5cd6da050303f25c67b7c204c",
    "labels/expert35_clean.v001.csv": "36c7b58943e3cafd54bbc0ad8b783a35477cd2f9978e949815ee02209dd7ec9d",
    "labels/user_test_paclick.v001.csv": "dc748d490feb6feb439091c1ef09ceddbd47cc8001a1922b4646b443b063718a",
    "code/final/params/pext.json": "f77cea91c2540f44210c84cc506407e5c7f9423361bfc94969b6cea63c999c6f",
    "code/final/offline/neuage_ruler.py": "0519202aa3f51bf028b4b59c89896b5a344def0c59d94a04e463fb421180ab74",
    "code/final/offline/refit_r2b.py": "5131cbf2f46a83166fb9f1999bc2ba6ab31c967ad792d18cf7f838dd7cef16d0",
    "code/final/offline/fitlib/neuage_extract.py": "22b9e896c3df7dee9e8c80c68751ef9a366d1f7e60a2e54cca26b7b0aeb0db84",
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
