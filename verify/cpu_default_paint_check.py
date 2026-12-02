import sys, time
print("BOOT", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "cpu default paint check (audit s11 F1 fix)", flush=True)
"""CPU default paint path: new package members.py (F1 fix, cuda-only changes) vs the original members.py of umud-final-code-v2
(80347514). Paints 6 test images (one per layout) with both and compares the map PNG bytes; then Stage A shas from the package."""
import os, glob, subprocess, threading, shutil, hashlib, importlib.util
T0 = time.time()
def hb():
    while True:
        time.sleep(60); print("HEARTBEAT elapsed=%.0fs" % (time.time() - T0), flush=True)
threading.Thread(target=hb, daemon=True).start()
def run(cmd):
    print("RUN", " ".join(cmd), flush=True)
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout: print(line, end="", flush=True)
    if p.wait() != 0: raise SystemExit("FAILED")
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
run([sys.executable, "-m", "pip", "install", "segmentation-models-pytorch==0.5.0", "timm==1.0.26"])
hits = glob.glob("/kaggle/input/**/final/members.py", recursive=True)
NEW = [os.path.dirname(h) for h in hits if os.path.exists(os.path.join(os.path.dirname(h), "..", "..", "SHA256SUMS.txt"))][0]
OLD = [os.path.dirname(h) for h in hits if sha(h).startswith("80347514")][0]
W = os.path.dirname(glob.glob("/kaggle/input/**/apo_best.pt", recursive=True)[0])
TEST = sorted({os.path.dirname(p) for p in glob.glob("/kaggle/input/**/IMG_00001.tif", recursive=True)})[0]
print("new", NEW, sha(NEW + "/members.py"), "| old", OLD, sha(OLD + "/members.py"), flush=True)
imgs = [os.path.join(TEST, f) for f in ("IMG_00008.tif", "IMG_00054.tif", "IMG_00056.tif", "IMG_00066.tif", "IMG_00205.tif", "IMG_00261.png") if os.path.exists(os.path.join(TEST, f))]
print("images", imgs, flush=True)
rows = []
for tag, d in (("old", OLD), ("new", NEW)):
    wd = "/kaggle/working/code_" + tag; shutil.copytree(d, wd)
    out = "/kaggle/working/maps_" + tag
    run([sys.executable, "-c", "import sys; sys.path.insert(0, sys.argv[1]); import members as M; M.paint(sys.argv[4:], sys.argv[2], sys.argv[3], lambda *a: print(*a, flush=True))", wd, W, out] + imgs)
for f in sorted(os.listdir("/kaggle/working/maps_old")):
    a, b = sha("/kaggle/working/maps_old/" + f), sha("/kaggle/working/maps_new/" + f)
    rows.append((f, a == b)); print("MAP", f, a[:16], b[:16], "EQUAL" if a == b else "DIFFERENT", flush=True)
ok_maps = len(rows) == 2 * len(imgs) and all(e for _, e in rows)
o = "/kaggle/working/out"; os.makedirs(o, exist_ok=True)
PKG = os.path.dirname(os.path.dirname(NEW))
run([sys.executable, NEW + "/build_final.py", "--images", TEST, "--out", o + "/def.csv", "--work", "/kaggle/working/w1", "--cache", PKG + "/member_cache"])
run([sys.executable, NEW + "/build_final.py", "--images", TEST, "--out", o + "/undo.csv", "--work", "/kaggle/working/w2", "--cache", PKG + "/member_cache", "--t1088-pa-undo"])
r = dict(maps_equal=ok_maps, n_maps=len(rows), stageA_default=sha(o + "/def.csv"), stageA_undo=sha(o + "/undo.csv"), members_new=sha(NEW + "/members.py"))
print("RESULT", r, flush=True)
open(o + "/result.txt", "w").write(repr(r) + "\n" + "\n".join("%s %s" % x for x in rows) + "\n")
print("ALL_PASS" if ok_maps and r["stageA_default"].startswith("7d36ee86") and r["stageA_undo"].startswith("95beabc6") else "SOME_FAIL", flush=True)
