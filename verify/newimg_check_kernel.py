import sys, time
print("BOOT", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "new-image blend check (blend_public subset fix)", flush=True)
"""Re-test of the only failed step of umud-winner-verify-raw: a folder of 5 known test images + 1 new image.
(1) blend without --new-image-fallback must be REFUSED; (2) with the flag the new row equals our row and the 5 known rows are
0.5 ours + 0.5 public; (3) full test folder blend still 802a698b with the new blend_public.py (Stage A, cache)."""
import os, glob, subprocess, threading, shutil, hashlib, json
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
run([sys.executable, "-m", "pip", "install", "segmentation-models-pytorch==0.5.0", "timm==1.0.26"])
import numpy as np, pandas as pd
from PIL import Image
PKG = os.path.dirname(os.path.dirname(os.path.dirname(glob.glob("/kaggle/input/**/code/final/build_final.py", recursive=True)[0])))
PUB = os.path.dirname(os.path.dirname(sorted(glob.glob("/kaggle/input/**/configs/final_A.yaml", recursive=True))[0]))
W = os.path.dirname(glob.glob("/kaggle/input/**/apo_best.pt", recursive=True)[0])
TEST = sorted({os.path.dirname(p) for p in glob.glob("/kaggle/input/**/IMG_00001.tif", recursive=True)})[0]
F = "/kaggle/working/final"; shutil.copytree(os.path.join(PKG, "code", "final"), F)
print("CODE sha256 blend_public.py", sha(F + "/blend_public.py"), flush=True)
OUT = "/kaggle/working/out"; os.makedirs(OUT, exist_ok=True); rows = []
def check(n, ok, d=""):
    rows.append(dict(check=n, ok=bool(ok), detail=d)); print("CHECK", n, "PASS" if ok else "FAIL", d, flush=True)
    pd.DataFrame(rows).to_csv(OUT + "/results.csv", index=False, lineterminator="\n")
# (3) full folder from cache
run([sys.executable, F + "/build_final.py", "--images", TEST, "--out", OUT + "/full_ours.csv", "--work", "/kaggle/working/wf", "--cache", PKG + "/member_cache", "--t1088-pa-undo"])
run([sys.executable, F + "/blend_public.py", "--images", TEST, "--ours", OUT + "/full_ours.csv", "--public-repo", PUB, "--w", "0.5", "--out", OUT + "/full/BLEND50.csv", "--work", "/kaggle/working/bwf"])
check("full_folder_blend_802a698b", sha(OUT + "/full/BLEND50.csv").startswith("802a698b"), sha(OUT + "/full/BLEND50.csv")[:8])
# new-image folder
N = "/kaggle/working/newimg"; os.makedirs(N)
for a in ("IMG_00001.tif", "IMG_00002.tif", "IMG_00003.tif", "IMG_00004.tif", "IMG_00005.tif"):
    shutil.copy2(os.path.join(TEST, a), os.path.join(N, a))
im = np.array(Image.open(os.path.join(TEST, "IMG_00006.tif"))); im.flat[0] = (int(im.flat[0]) + 1) % 256
Image.fromarray(im).save(os.path.join(N, "NEW_scan.tif"))
on = OUT + "/newimg_ours.csv"
run([sys.executable, F + "/build_final.py", "--images", N, "--out", on, "--work", "/kaggle/working/wn", "--weights", W, "--t1088-pa-undo", "--frozen-anchors"])
rc, txt = run([sys.executable, F + "/blend_public.py", "--images", N, "--ours", on, "--public-repo", PUB, "--w", "0.5", "--out", OUT + "/refused/BLEND50.csv",
               "--work", "/kaggle/working/bwr", "--public-test-folder", TEST], check=False)
check("new_image_without_flag_REFUSED", rc != 0 and "REFUSED" in txt and "not in the public measurement tables" in txt and not os.path.exists(OUT + "/refused/BLEND50.csv"), "rc %d" % rc)
rc, txt = run([sys.executable, F + "/blend_public.py", "--images", N, "--ours", on, "--public-repo", PUB, "--w", "0.5", "--out", OUT + "/subset_noflag/BLEND50.csv",
               "--work", "/kaggle/working/bws", "--new-image-fallback"], check=False)
check("subset_without_public_test_folder_REFUSED_clearly", rc != 0 and "--public-test-folder" in txt, "rc %d" % rc)
run([sys.executable, F + "/blend_public.py", "--images", N, "--ours", on, "--public-repo", PUB, "--w", "0.5", "--out", OUT + "/newimg/BLEND50.csv",
     "--work", "/kaggle/working/bwn", "--new-image-fallback", "--public-test-folder", TEST])
x = pd.read_csv(OUT + "/newimg/BLEND50.csv").set_index("image_id"); y = pd.read_csv(on).set_index("image_id")
res = json.load(open(OUT + "/newimg/result.json"))
check("new_image_row_equals_ours", len(x) == 6 and np.allclose(x.loc["NEW_scan.tif"].to_numpy(float), y.loc["NEW_scan.tif"].round(4).to_numpy(float), atol=1e-9)
      and res.get("new_image_fallback_rows") == ["NEW_scan.tif"], str(x.loc["NEW_scan.tif"].to_dict()))
known = [i for i in x.index if i != "NEW_scan.tif"]
fa = pd.read_csv(OUT + "/full/public_final_A_input_names.csv").set_index("image_id")
exp = (0.5 * y.loc[known] + 0.5 * fa.loc[known]).round(4)
check("known_rows_blended_with_full_folder_final_A", float((x.loc[known] - exp).abs().to_numpy().max()) <= 1e-9, "")
for f in sorted(glob.glob(OUT + "/**/*.csv", recursive=True)): print("SHA", f, sha(f), flush=True)
print("ALL_PASS" if all(r["ok"] for r in rows) else "SOME_FAIL", "DONE %.0fs" % (time.time() - T0), flush=True)
