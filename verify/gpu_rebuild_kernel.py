import sys, time
print("BOOT", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "gpu_rebuild_kernel.py (UMUD winner package)", flush=True)
"""Raw-image rebuild with the painter on a Kaggle GPU (T4) in float16 autocast, the arithmetic of the original maps
(code/seg/infer.py). Inputs: this package as a dataset, the weights dataset, the competition data. Internet on (pip).
Outputs in /kaggle/working/out: PB_CLEAN_gpu.csv, PB_CLEAN_T1088undo_gpu.csv, member_cache_gpu.zip, results.csv, compare.csv.
Compares against the cached-result files in reference_outputs/ (95beabc6) and the default run from the shipped cache (7d36ee86)."""
import os, glob, subprocess, threading, shutil, hashlib, json
T0 = time.time(); STAGE = {"s": "pip"}
LIMIT_S = 115 * 60          # time guard (audit s11 N2): any child still running after 115 min is killed and the kernel stops
EXPECT = {"members.py": "b5a09fddd3585cd2e958cfd2eb6bf507871b3ddc12d1c9033eed50272693cbf6",      # audited code (pin, audit s11 N1/N4)
          "build_final.py": "bf252c92ddc2f9bfd71a5fb0bc70cc7f9d446897ca5e01d425bb97685ea9573e",
          "seg_common.py": "533dc7ac7aac47ccab1f817ab855a61f30ee553a771cb9e6549c497fbc3071d6"}


def hb():
    while True:
        time.sleep(60); print("HEARTBEAT stage=%s elapsed=%.0fs" % (STAGE["s"], time.time() - T0), flush=True)


threading.Thread(target=hb, daemon=True).start()


def run(cmd):
    print("RUN", " ".join(cmd), flush=True)
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    left = LIMIT_S - (time.time() - T0)
    killer = threading.Timer(max(1.0, left), lambda: (print("TIME GUARD: %.0f min reached, killing child" % (LIMIT_S / 60), flush=True), p.kill()))
    killer.daemon = True; killer.start()
    for line in p.stdout: print(line, end="", flush=True)
    rc = p.wait(); killer.cancel()
    if time.time() - T0 >= LIMIT_S: raise SystemExit("STOPPED by the time guard")
    if rc != 0: raise SystemExit("FAILED: " + " ".join(cmd))


def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()


run([sys.executable, "-m", "pip", "install", "segmentation-models-pytorch==0.5.0", "timm==1.0.26"])
import numpy as np, pandas as pd, torch  # noqa: E402
print("torch", torch.__version__, "cuda", torch.version.cuda, "cudnn", torch.backends.cudnn.version(), "gpu", torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, flush=True)
assert torch.cuda.is_available(), "no GPU"
PKG = os.path.dirname(os.path.dirname(os.path.dirname(glob.glob("/kaggle/input/**/code/final/build_final.py", recursive=True)[0])))
W = os.path.dirname(glob.glob("/kaggle/input/**/apo_best.pt", recursive=True)[0])
TEST = sorted({os.path.dirname(p) for p in glob.glob("/kaggle/input/**/IMG_00001.tif", recursive=True)})[0]
print("package", PKG, "| weights", W, "| test", TEST, len(os.listdir(TEST)), flush=True)
F = "/kaggle/working/final"; shutil.copytree(os.path.join(PKG, "code", "final"), F)
for f, h in EXPECT.items():
    print("CODE sha256", f, sha(os.path.join(F, f)), flush=True)
    assert sha(os.path.join(F, f)) == h, "package code is not the audited version: %s" % f
OUT = "/kaggle/working/out"; os.makedirs(OUT, exist_ok=True)
REF = os.path.join(PKG, "reference_outputs")
rows = []


def check(name, ok, detail=""):
    rows.append(dict(check=name, ok=bool(ok), detail=detail)); print("CHECK", name, "PASS" if ok else "FAIL", detail, flush=True)
    pd.DataFrame(rows).to_csv(OUT + "/results.csv", index=False, lineterminator="\n")


def cmp(a, b, tag):
    x = pd.read_csv(a).set_index("image_id"); y = pd.read_csv(b).set_index("image_id").loc[x.index]
    d = (x - y).abs(); s = (d.pa_deg / 6 + d.fl_mm / 12 + d.mt_mm / 3) / 3
    return dict(tag=tag, a=os.path.basename(a), sha_a=sha(a)[:8], b=os.path.basename(b), sha_b=sha(b)[:8], rows=len(x),
                rows_differing=int((d.max(axis=1) > 0).sum()), mean_su=float(s.mean()), max_su=float(s.max()),
                max_dpa=float(d.pa_deg.max()), max_dfl=float(d.fl_mm.max()), max_dmt=float(d.mt_mm.max()))


STAGE["s"] = "stageB_gpu_fp16"
g0 = OUT + "/PB_CLEAN_gpu.csv"
run([sys.executable, F + "/build_final.py", "--images", TEST, "--out", g0, "--work", "/kaggle/working/w_gpu", "--weights", W,
     "--paint-device", "cuda", "--paint-amp", "fp16"])
STAGE["s"] = "undo"
g1 = OUT + "/PB_CLEAN_T1088undo_gpu.csv"
run([sys.executable, F + "/build_final.py", "--images", TEST, "--out", g1, "--work", "/kaggle/working/w_gpu_undo",
     "--cache", "/kaggle/working/w_gpu/member_cache", "--t1088-pa-undo"])
# reference from the shipped GPU member cache (default mode), for the PB_CLEAN comparison
r0 = OUT + "/PB_CLEAN_cache.csv"
run([sys.executable, F + "/build_final.py", "--images", TEST, "--out", r0, "--work", "/kaggle/working/w_ref", "--cache", os.path.join(PKG, "member_cache")])
C = [cmp(g1, REF + "/PB_CLEAN_T1088undo.csv", "undo_gpu_vs_95beabc6"), cmp(g0, r0, "default_gpu_vs_7d36ee86")]
pd.DataFrame(C).to_csv(OUT + "/compare.csv", index=False, lineterminator="\n")
for c in C: print("COMPARE", json.dumps(c), flush=True)
check("gpu_undo_sha_recorded", True, sha(g1))
check("gpu_undo_equals_95beabc6", sha(g1) == sha(REF + "/PB_CLEAN_T1088undo.csv"), "rows differing %d, mean su %.5f" % (C[0]["rows_differing"], C[0]["mean_su"]))
# member-level comparison against the shipped GPU member cache (same content keys)
STAGE["s"] = "members"
mrow = []
for p in sorted(glob.glob(os.path.join(PKG, "member_cache", "**", "pred.csv"), recursive=True)):
    rel = os.path.relpath(p, os.path.join(PKG, "member_cache")); q = os.path.join("/kaggle/working/w_gpu/member_cache", rel)
    if not os.path.exists(q): mrow.append(dict(file=rel, status="missing")); continue
    a = pd.read_csv(p).set_index("image_id"); b = pd.read_csv(q).set_index("image_id").loc[a.index]
    num = [c for c in a.columns if c != "ms" and pd.api.types.is_numeric_dtype(a[c])]
    d = (a[num] - b[num]).abs()
    mrow.append(dict(file=rel, status="ok", rows_differing=int((d.max(axis=1) > 1e-9).sum()), max_abs=float(np.nanmax(d.to_numpy())) if len(num) else 0.0))
pd.DataFrame(mrow).to_csv(OUT + "/members_compare.csv", index=False, lineterminator="\n")
print(pd.DataFrame(mrow).to_string(), flush=True)
shutil.make_archive(OUT + "/member_cache_gpu", "zip", "/kaggle/working/w_gpu/member_cache")
shutil.rmtree("/kaggle/working/w_gpu/maps", ignore_errors=True); shutil.rmtree(F, ignore_errors=True)
for f in sorted(glob.glob(OUT + "/*")): print("SHA", f, sha(f), flush=True)
print("DONE %.0fs" % (time.time() - T0), flush=True)
