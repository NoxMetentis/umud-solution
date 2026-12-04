import sys, time
print("BOOT", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "verify_kernel.py (UMUD winner package)", flush=True)
"""End-to-end check of submission_package on a Kaggle CPU kernel, built only from the package contents.
Inputs (Kaggle): this package as a dataset, the competition data, the public-solution dataset
shivateja005/umud-solution-code-and-measurements, and (RAW=1 only) the painter weights dataset.
  RAW=0 (internet off): Stage A from the shipped member cache, blend, renamed+shuffled copy, option checks, environment dump.
  RAW=1 (internet on, pip installs smp 0.5.0 + timm 1.0.26): the same, plus Stage B from raw images with the weights, and the
        declared --new-image-fallback check on a folder with one new image.
Every check writes a row to out/results.csv; the last line is ALL_PASS or SOME_FAIL."""
import os, glob, subprocess, threading, shutil, hashlib, json, random, platform
RAW = int(os.environ.get("UMUD_RAW", "0"))
T0 = time.time(); STAGE = {"s": "find"}


def hb():
    while True:
        time.sleep(60); print("HEARTBEAT stage=%s elapsed=%.0fs" % (STAGE["s"], time.time() - T0), flush=True)


threading.Thread(target=hb, daemon=True).start()


def run(cmd, ok_codes=(0,)):
    print("RUN", " ".join(cmd), flush=True)
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout: print(line, end="", flush=True)
    rc = p.wait()
    if rc not in ok_codes: raise SystemExit("FAILED rc=%d: %s" % (rc, " ".join(cmd)))
    return rc


def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()


if RAW:
    STAGE["s"] = "pip"
    run([sys.executable, "-m", "pip", "install", "segmentation-models-pytorch==0.5.0", "timm==1.0.26"])
import numpy as np, pandas as pd  # noqa: E402

PKG = os.path.dirname(os.path.dirname(glob.glob("/kaggle/input/**/code/final/build_final.py", recursive=True)[0]))
PKG = os.path.dirname(PKG) if os.path.basename(PKG) == "code" else PKG
PUB = os.path.dirname(os.path.dirname(sorted(glob.glob("/kaggle/input/**/configs/final_A.yaml", recursive=True))[0]))
TEST = sorted({os.path.dirname(p) for p in glob.glob("/kaggle/input/**/IMG_00001.tif", recursive=True)})[0]
print("package", PKG, "| public repo", PUB, "| test", TEST, len(os.listdir(TEST)), flush=True)
OUT = "/kaggle/working/out"; os.makedirs(OUT, exist_ok=True)
rows = []


def check(name, ok, detail=""):
    rows.append(dict(check=name, ok=bool(ok), detail=detail)); print("CHECK", name, "PASS" if ok else "FAIL", detail, flush=True)
    pd.DataFrame(rows).to_csv(OUT + "/results.csv", index=False, lineterminator="\n")


# ---- 0. package integrity and environment
STAGE["s"] = "sums"
bad, n = [], 0
for ln in open(os.path.join(PKG, "SHA256SUMS.txt"), encoding="utf-8"):
    h, p = ln.rstrip("\n").split("  ", 1); n += 1
    q = os.path.join(PKG, p)
    if not os.path.exists(q) or sha(q) != h: bad.append(p)
check("package_SHA256SUMS_all_match", not bad and n > 100, "%d files, %d bad %s" % (n, len(bad), bad[:5]))
F = "/kaggle/working/final"; shutil.copytree(os.path.join(PKG, "code", "final"), F)
CACHE = os.path.join(PKG, "member_cache"); REF = os.path.join(PKG, "reference_outputs")
env = dict(python=sys.version, platform=platform.platform(), processor=platform.processor(), cpu_count=os.cpu_count())
for m in ("numpy", "pandas", "scipy", "PIL", "openpyxl", "torch", "torchvision", "segmentation_models_pytorch", "timm", "yaml", "cv2", "skimage", "sklearn"):
    try:
        mod = __import__(m); env[m] = getattr(mod, "__version__", "?")
    except Exception as e:  # noqa: BLE001
        env[m] = "not importable (%s)" % type(e).__name__
json.dump(env, open(OUT + "/environment.json", "w"), indent=1)
print("ENV", json.dumps(env), flush=True)
fr = subprocess.run([sys.executable, "-m", "pip", "freeze"], stdout=subprocess.PIPE, text=True).stdout
open(OUT + "/pip_freeze.txt", "w").write(fr)


def build(images, tag, extra=(), cache=CACHE):
    o = "%s/%s/ours.csv" % (OUT, tag); os.makedirs(os.path.dirname(o), exist_ok=True)
    run([sys.executable, F + "/build_final.py", "--images", images, "--out", o, "--work", "/kaggle/working/w_" + tag] + (["--cache", cache] if cache else []) + list(extra))
    return o


def blend(images, ours, tag, extra=(), ok_codes=(0,)):
    b = "%s/%s/BLEND50.csv" % (OUT, tag); os.makedirs(os.path.dirname(b), exist_ok=True)
    rc = run([sys.executable, F + "/blend_public.py", "--images", images, "--ours", ours, "--public-repo", PUB, "--w", "0.5", "--out", b,
              "--work", "/kaggle/working/bw_" + tag] + list(extra), ok_codes=ok_codes)
    shutil.rmtree("/kaggle/working/bw_%s/repo" % tag, ignore_errors=True); shutil.rmtree("/kaggle/working/bw_%s/public_images" % tag, ignore_errors=True)
    return b, rc


def maxdiff(a, b):
    a = pd.read_csv(a).set_index("image_id"); b = pd.read_csv(b).set_index("image_id")
    if set(a.index) != set(b.index): return float("inf")
    return float((a - b.loc[a.index]).abs().to_numpy().max())


def su(a, b):   # mean official score units between two files (|dPA|/6 + |dFL|/12 + |dMT|/3) / 3
    a = pd.read_csv(a).set_index("image_id"); b = pd.read_csv(b).set_index("image_id").loc[a.index]
    d = (a - b).abs()
    return float(((d.pa_deg / 6 + d.fl_mm / 12 + d.mt_mm / 3) / 3).mean())


# ---- 1. Stage A from the member cache: the submitted files
STAGE["s"] = "stageA"
o0 = build(TEST, "a_default")
check("stageA_default_PB_CLEAN_7d36ee86", sha(o0).startswith("7d36ee86"), sha(o0))
o1 = build(TEST, "a_undo", ["--t1088-pa-undo"])
check("stageA_undo_95beabc6", sha(o1).startswith("95beabc6"), sha(o1))
check("stageA_undo_equals_reference_file", sha(o1) == sha(REF + "/PB_CLEAN_T1088undo.csv"))
of = build(TEST, "a_undo_frozen", ["--t1088-pa-undo", "--frozen-anchors"])
check("stageA_undo_frozen_anchors_full_folder_95beabc6", sha(of).startswith("95beabc6"), sha(of))

# ---- 2. blend
STAGE["s"] = "blend"
b1, _ = blend(TEST, o1, "orig")
check("blend_802a698b", sha(b1).startswith("802a698b"), sha(b1))
check("blend_equals_reference_file", sha(b1) == sha(REF + "/BLEND50_clean.csv"))
fa = OUT + "/orig/public_final_A_input_names.csv"
d = maxdiff(fa, REF + "/final_A.csv")
check("public_final_A_within_1e-4_of_4178ed22", d <= 1e-4 + 1e-9, "sha %s maxabs %.6g" % (sha(fa)[:8], d))
bF, _ = blend(TEST, o1, "orig_fallbackflag", ["--new-image-fallback"])
check("blend_with_fallback_flag_on_test_folder_same_802a698b", sha(bF) == sha(b1), sha(bF)[:8])

# ---- 3. renamed + shuffled copy
STAGE["s"] = "rename"
R = "/kaggle/working/renamed"; os.makedirs(R)
names = sorted(os.listdir(TEST)); rng = random.Random(20261124); order = list(range(len(names))); rng.shuffle(order)
new = ["scan_%04d%s" % (k, os.path.splitext(a)[1]) for a, k in zip(names, order)]
c2o = {}
for a, nn in zip(names, new):
    shutil.copy2(os.path.join(TEST, a), os.path.join(R, nn)); c2o[nn] = a
o2 = build(R, "renamed", ["--t1088-pa-undo"])
b2, _ = blend(R, o2, "renamed")


def back(p):
    x = pd.read_csv(p); x["image_id"] = x["image_id"].map(c2o); q = p[:-4] + "_orignames.csv"; x.to_csv(q, index=False); return q


check("renamed_all_names_changed_and_order_shuffled", all(nn != a for nn, a in c2o.items()) and [c2o[nn] for nn in sorted(c2o)] != names, "%d files" % len(c2o))
check("renamed_ours_same_by_content", maxdiff(back(o2), o1) == 0.0, "maxabs %.6g" % maxdiff(back(o2), o1))
check("renamed_blend_same_by_content", maxdiff(back(b2), b1) == 0.0, "maxabs %.6g" % maxdiff(back(b2), b1))
shutil.rmtree(R, ignore_errors=True)

# ---- 4. RAW: Stage B from raw images with the weights + new-image fallback
if RAW:
    W = os.path.dirname(glob.glob("/kaggle/input/**/apo_best.pt", recursive=True)[0])
    for f, pre in (("apo_best.pt", "e1c31246"), ("v2_fasc_best.pt", "cb222572"), ("v3_fasc_best.pt", "6a61b86d")):
        check("weights_%s_%s" % (f, pre), sha(os.path.join(W, f)).startswith(pre), sha(os.path.join(W, f))[:16])
    STAGE["s"] = "stageB_raw"
    r0 = build(TEST, "b_raw", ["--weights", W], cache=None)
    check("stageB_raw_default_sha_recorded", True, "%s (s5 Kaggle CPU class: b4569bad)" % sha(r0)[:8])
    r1 = build(TEST, "b_raw_undo", ["--t1088-pa-undo"], cache="/kaggle/working/w_b_raw/member_cache")
    check("stageB_raw_undo_vs_GPU_file_small", su(r1, o1) < 0.02, "sha %s (s5: 8cdea983) | mean su vs 95beabc6 %.4f" % (sha(r1)[:8], su(r1, o1)))
    rb, _ = blend(TEST, r1, "b_raw_blend")
    check("stageB_raw_blend_vs_802a698b_small", su(rb, b1) < 0.02, "sha %s | mean su vs 802a698b %.4f" % (sha(rb)[:8], su(rb, b1)))
    shutil.make_archive(OUT + "/member_cache_cpu", "zip", "/kaggle/working/w_b_raw/member_cache")
    shutil.rmtree("/kaggle/working/w_b_raw/maps", ignore_errors=True)
    # new image: a test image with 1 changed pixel value (new bytes, same layout) next to 5 known test images
    STAGE["s"] = "new_image"
    from PIL import Image
    N = "/kaggle/working/newimg"; os.makedirs(N)
    for a in ("IMG_00001.tif", "IMG_00002.tif", "IMG_00003.tif", "IMG_00004.tif", "IMG_00005.tif"):
        shutil.copy2(os.path.join(TEST, a), os.path.join(N, a))
    im = np.array(Image.open(os.path.join(TEST, "IMG_00006.tif")))
    im.flat[0] = (int(im.flat[0]) + 1) % 256
    Image.fromarray(im).save(os.path.join(N, "NEW_scan.tif"))
    on = build(N, "newimg", ["--t1088-pa-undo", "--frozen-anchors", "--weights", W], cache=None)
    rc_refuse = subprocess.run([sys.executable, F + "/blend_public.py", "--images", N, "--ours", on, "--public-repo", PUB, "--w", "0.5",
                                "--out", OUT + "/newimg/refused.csv", "--work", "/kaggle/working/bw_refuse", "--public-test-folder", TEST], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print(rc_refuse.stdout[-2000:], flush=True)
    check("new_image_without_flag_REFUSED", rc_refuse.returncode != 0 and "REFUSED" in rc_refuse.stdout and not os.path.exists(OUT + "/newimg/refused.csv"), "rc %d" % rc_refuse.returncode)
    bn, _ = blend(N, on, "newimg", ["--new-image-fallback", "--public-test-folder", TEST])
    x = pd.read_csv(bn).set_index("image_id"); y = pd.read_csv(on).set_index("image_id")
    res = json.load(open(OUT + "/newimg/result.json"))
    check("new_image_with_flag_row_equals_ours", len(x) == 6 and np.allclose(x.loc["NEW_scan.tif"].to_numpy(float), y.loc["NEW_scan.tif"].round(4).to_numpy(float), atol=1e-9)
          and res.get("new_image_fallback_rows") == ["NEW_scan.tif"], str(x.loc["NEW_scan.tif"].to_dict()))
    known = [i for i in x.index if i != "NEW_scan.tif"]
    pb = pd.read_csv(OUT + "/newimg/public_final_A_input_names.csv").set_index("image_id")
    exp = ((0.5 * y.loc[known] + 0.5 * pb.loc[known]).round(4))
    check("new_image_with_flag_known_rows_blended", float((x.loc[known] - exp).abs().to_numpy().max()) <= 1e-9, "")

for f in sorted(glob.glob(OUT + "/**/*.csv", recursive=True) + glob.glob(OUT + "/**/*.json", recursive=True)): print("SHA", f, sha(f), flush=True)
shutil.rmtree(F, ignore_errors=True)
print("ALL_PASS" if all(r["ok"] for r in rows) else "SOME_FAIL", "DONE %.0fs" % (time.time() - T0), flush=True)
