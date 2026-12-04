# SPDX-License-Identifier: GPL-3.0-only
import sys, time
print("BOOT", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "refit check (part 1): v2+v3 average of the original GPU maps -> member cache -> submitted files; anchors; index; fallbacks", flush=True)
"""Private Kaggle CPU kernel, internet off. Inputs: this package (pinned version), competition data, the public-solution dataset, and two
PRIVATE datasets with the original GPU fp16 painter maps of the 309 test images (round-1 apo maps: umud-vast-seg-real-2610150732
result/maps; round-2 v2 / v3 fascicle maps: umud-vast-seg-real-2610151159 result/maps_v2, maps_v3). The maps never enter the package.
Checks:
 0. audited full sha256 of the code files used;
 1. offline/average_v23.py: apo copy + rint((v2+v3)/2), every map checked against its job MANIFEST.csv; 309 pairs;
 2. build_final.py --maps <averaged> --t1088-pa-undo (Stage B measure only, no painting): output == 95beabc6 (submitted half);
    the same new member cache with Stage A default == 7d36ee86; blend with the public solution == 802a698b;
 3. new member cache vs the shipped member_cache/: every file equal except the timing column `ms` of debug.csv and float last-digit
    noise (<= 1e-9 absolute) in fl_ends_test.csv; reports counts and max differences;
 4. build_final.py --write-anchors on the full folder (shipped cache) == params/anchors.json byte for byte;
 5. offline/refit_index_fallbacks.py: public_test_index.csv byte-identical, LAYOUT_FALLBACK / GLOBAL_FALLBACK all values equal."""
import os, glob, subprocess, threading, hashlib, json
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
PUB = os.path.dirname(os.path.dirname(sorted(glob.glob("/kaggle/input/**/configs/final_A.yaml", recursive=True))[0]))
TEST = sorted({os.path.dirname(p) for p in glob.glob("/kaggle/input/**/IMG_00001.tif", recursive=True) if "test" in p})[0]
def one_dir(pat):
    c = sorted({os.path.dirname(p) for p in glob.glob(pat, recursive=True)}); assert len(c) == 1, (pat, c); return c[0]
APO = one_dir("/kaggle/input/**/result/maps/IMG_00001_apo.png")
V2 = one_dir("/kaggle/input/**/result/maps_v2/IMG_00001_fasc.png")
V3 = one_dir("/kaggle/input/**/result/maps_v3/IMG_00001_fasc.png")
print("PKG", PKG, "| TEST", TEST, "| APO", APO, "| V2", V2, "| V3", V3, flush=True)
OUT = "/kaggle/working/out"; os.makedirs(OUT, exist_ok=True); rows = []
H = dict(PB="7d36ee86c97d8960ff4d7f8d25ef5acd41abb9947e482e288c3f9830377f739c", UNDO="95beabc625195717e295fe9db0c12940eea9f03368aef380ea62a0663f64b1e0",
         BLEND="802a698b75b936f07920743900c74829a843e3dd9762a3bfce58465f10761aa2")
def check(n, ok, d=""):
    rows.append(dict(check=n, ok=bool(ok), detail=d)); print("CHECK", n, "PASS" if ok else "FAIL", d, flush=True)
    pd.DataFrame(rows).to_csv(OUT + "/results.csv", index=False, lineterminator="\n")
# 0
AUDITED = {
    "code/final/build_final.py": "c8de07fdd7c1d4398855771788794b3d74b8a07a7cbc8e778db40f0c2440cf63",
    "code/final/members.py": "cfa383e5c0e4205377d94e366d3444c755762beeb9509f595518f3776faf79ca",
    "code/final/measure40.py": "6c0873b4260ced0999e5cb8fd3c31ef295232d2d7a4b0b64ce6fb8c89c6fc685",
    "code/final/lib_chain.py": "b054552a4aa568d3a68624c82a02255a3569862778cefae923135b292bfd7d46",
    "code/final/ruler.py": "4b13a59b7ea52926b7641f204999dbce98d96d51ec49371b25dae015896f37ff",
    "code/final/tags.py": "b8c00f80ba262e83ad57a02de9b25dcd57db11e0cf87473d22be3b42d935675b",
    "code/final/seg_common.py": "849db4c6e49819150af7ac1e91100ab4f24a2773f9e439d33302dd1345693f6b",
    "code/final/blend_public.py": "5815f64d58bbba3f815ddc68973812adad25b580a1927c32e6b705174e1f9096",
    "code/final/offline/average_v23.py": "37f5464c0e91dfbcbdb0fe7ef4aeb7a001650755e6868db1663fcf8bb245c50a",
    "code/final/offline/refit_index_fallbacks.py": "ea18da9934d64dd77cbdbe884f4cfde08d4b8eb48b7fdf652af6398f6bf5a257",
    "code/final/params/anchors.json": "92a790e360e3e31c6bb3f209da0c9c13ed9434e1adeb227f340fb2ced0b8c9e1",
    "code/final/params/public_test_index.csv": "8c6c0433fd731a54c78ab6cf09222e01c8e2c2ad5c9c59f728faf6cb30aadc6d",
}
_b = {f: sha(os.path.join(PKG, f)) for f, h in AUDITED.items() if sha(os.path.join(PKG, f)) != h}
check("audited_full_sha256", not _b, str(_b))
# 1
MAPS = "/kaggle/working/maps_v23"
rc, txt = run([sys.executable, F + "/offline/average_v23.py", "--apo", APO, "--v2", V2, "--v3", V3, "--out", MAPS], check=False)
n_ok = rc == 0 and "wrote 309 map pairs" in txt and txt.count("maps checked: 309") >= 2
check("average_v23_309_pairs_manifest_checked", n_ok, "rc %d, manifest lines %s" % (rc, [l for l in txt.splitlines() if "maps checked" in l]))
# 2
run([sys.executable, F + "/build_final.py", "--images", TEST, "--out", OUT + "/sb_undo.csv", "--work", "/kaggle/working/sb", "--maps", MAPS, "--t1088-pa-undo"])
check("stageB_from_gpu_maps_95beabc6", sha(OUT + "/sb_undo.csv") == H["UNDO"], sha(OUT + "/sb_undo.csv")[:8])
NC = "/kaggle/working/sb/member_cache"
run([sys.executable, F + "/build_final.py", "--images", TEST, "--out", OUT + "/sb_def.csv", "--cache", NC])
check("new_cache_default_7d36ee86", sha(OUT + "/sb_def.csv") == H["PB"], sha(OUT + "/sb_def.csv")[:8])
run([sys.executable, F + "/blend_public.py", "--images", TEST, "--ours", OUT + "/sb_undo.csv", "--public-repo", PUB, "--w", "0.5", "--out", OUT + "/blend/BLEND50.csv"])
check("blend_802a698b", sha(OUT + "/blend/BLEND50.csv") == H["BLEND"], sha(OUT + "/blend/BLEND50.csv")[:8])
# 3
REF = PKG + "/member_cache"
same = ms_only = 0; other = []; flmax = 0.0
for dp, _, fs in os.walk(REF):
    for f in fs:
        r = os.path.join(dp, f); n = os.path.join(NC, os.path.relpath(r, REF))
        if not os.path.exists(n): other.append(("missing", os.path.relpath(r, REF))); continue
        if sha(r) == sha(n): same += 1; continue
        if f.endswith(".csv"):
            a = pd.read_csv(r, dtype=str); b = pd.read_csv(n, dtype=str)
            if list(a.columns) == list(b.columns) and len(a) == len(b):
                k = [c for c in a.columns if c in ("image_id", "idx")] or [a.columns[0]]
                a = a.sort_values(k).reset_index(drop=True); b = b.sort_values(k).reset_index(drop=True)
                cols = [c for c in a.columns if not a[c].equals(b[c])]
                if f == "debug.csv" and cols == ["ms"]: ms_only += 1; continue
                if f == "fl_ends_test.csv" and cols and all(pd.to_numeric(a[c], errors="coerce").notna().all() for c in cols):
                    d = max(float((a[c].astype(float) - b[c].astype(float)).abs().max()) for c in cols); flmax = max(flmax, d)
                    if d <= 1e-9: ms_only += 1; continue
                other.append((os.path.relpath(r, REF), cols[:5])); continue
        if f.endswith(".pkl"):
            import pickle
            pa_, pb_ = pickle.load(open(r, "rb")), pickle.load(open(n, "rb"))
            if set(pa_) == set(pb_) and all(repr(pa_[k]) == repr(pb_[k]) for k in pa_): ms_only += 1; print("NOTE pkl equal by content, not by bytes:", f, flush=True); continue
        other.append((os.path.relpath(r, REF), "bytes differ"))
for f in os.listdir(NC):
    if f != "_runs" and not os.path.exists(os.path.join(REF, f)): other.append(("extra", f))
check("member_cache_equal_except_timing", not other, "byte-equal %d, only ms / <=1e-9 float repr %d, fl_ends max %.3g, other %s" % (same, ms_only, flmax, other[:8]))
# 4
run([sys.executable, F + "/build_final.py", "--images", TEST, "--out", OUT + "/wa.csv", "--t1088-pa-undo", "--write-anchors", OUT + "/anchors_refit.json"])
check("anchors_json_byte_identical", sha(OUT + "/anchors_refit.json") == sha(F + "/params/anchors.json"), sha(OUT + "/anchors_refit.json")[:8])
# 5
rc, txt = run([sys.executable, F + "/offline/refit_index_fallbacks.py", "--test-images", TEST, "--manifest", "/kaggle/working/sb/manifest.csv"], check=False)
check("public_test_index_and_fallbacks_equal", rc == 0 and txt.count("PASS") == 2, "rc %d" % rc)
for f in sorted(glob.glob(OUT + "/**/*.csv", recursive=True)) + [OUT + "/anchors_refit.json"]: print("SHA", f, sha(f), flush=True)
print("ALL_PASS" if all(r["ok"] for r in rows) else "SOME_FAIL", "DONE %.0fs" % (time.time() - T0), flush=True)
