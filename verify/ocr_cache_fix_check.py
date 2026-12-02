# SPDX-License-Identifier: GPL-3.0-only
import sys, time
print("BOOT", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "s13 check v7: OCR templates + Siemens preset median rebuilt at run time, --cache default, run_all.sh", flush=True)
"""Private Kaggle CPU kernel, internet off, inputs: this package (dataset version with ocr_proto.json v2, no ocr_proto.npz), the
competition data and the public partner dataset. No pip install, no weights, nothing downloaded.
Checks:
 0. the code / params files equal the audited full sha256 values (AUDITED below);
 1. every file of SHA256SUMS.txt matches; the package holds no ocr_proto.npz and no image file; no JSON file holds a pixel-like array
    (a 2-D numeric list with >= 64 values or a 1-D numeric list with >= 256 values);
 2. tags.load_proto on the competition test folder cuts 10 templates whose sha256 and crop boxes equal params/ocr_proto.json
    (the json was written only after each template was proven equal to the old ocr_proto.npz arrays, offline/ocr_proto_boxes.py);
 3. bash run_all.sh <TEST> <PUB> <OUT> (default --cache = package member_cache/): exit 0, 7d36ee86 / 95beabc6 / 802a698b;
 4. --t1088-pa-undo --frozen-anchors on the full test folder: 95beabc6;
 5. renamed (scan_XXXX) + shuffled copy of the 309 images: our half and the blend equal 95beabc6 / 802a698b by content (max diff 0);
 6. 3-image subset (Siemens + Lumify) without --ocr-template-images: stops with the 'OCR templates' message; with it: 4edbcb27 (= old code);
 7. 30-image subset (20 Siemens), --frozen-anchors --t1088-pa-undo --ocr-template-images: the preset median is rebuilt from the 91 Siemens
    test images; output 17c83618 (= old code with the old anchors.json pixel array, laptop)."""
import os, glob, subprocess, threading, shutil, hashlib, json, random
T0 = time.time()
def hb():
    while True:
        time.sleep(60); print("HEARTBEAT elapsed=%.0fs" % (time.time() - T0), flush=True)
threading.Thread(target=hb, daemon=True).start()
def run(cmd, check=True, env=None):
    print("RUN", " ".join(cmd), flush=True)
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
    out = []
    for line in p.stdout: print(line, end="", flush=True); out.append(line)
    rc = p.wait()
    if check and rc != 0: raise SystemExit("FAILED rc=%d" % rc)
    return rc, "".join(out)
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
import numpy as np, pandas as pd
_pk = sorted(glob.glob("/kaggle/input/**/code/final/build_final.py", recursive=True))
assert len(_pk) == 1, _pk
PKG = os.path.dirname(os.path.dirname(os.path.dirname(_pk[0])))
PUB = os.path.dirname(os.path.dirname(sorted(glob.glob("/kaggle/input/**/configs/final_A.yaml", recursive=True))[0]))
TEST = sorted({os.path.dirname(p) for p in glob.glob("/kaggle/input/**/IMG_00001.tif", recursive=True)})[0]
print("PKG", PKG, "| PUB", PUB, "| TEST", TEST, "|", len(os.listdir(TEST)), "files", flush=True)
F = PKG + "/code/final"
print("CODE sha256", {f: sha(os.path.join(F, f))[:16] for f in ("build_final.py", "tags.py", "blend_public.py", "lib_chain.py", "ruler.py")},
      "run_all.sh", sha(PKG + "/run_all.sh")[:16], "ocr_proto.json", sha(F + "/params/ocr_proto.json")[:16], flush=True)
OUT = "/kaggle/working/out"; os.makedirs(OUT, exist_ok=True); rows = []
H = dict(PB="7d36ee86c97d8960ff4d7f8d25ef5acd41abb9947e482e288c3f9830377f739c", UNDO="95beabc625195717e295fe9db0c12940eea9f03368aef380ea62a0663f64b1e0",
         BLEND="802a698b75b936f07920743900c74829a843e3dd9762a3bfce58465f10761aa2")
def check(n, ok, d=""):
    rows.append(dict(check=n, ok=bool(ok), detail=d)); print("CHECK", n, "PASS" if ok else "FAIL", d, flush=True)
    pd.DataFrame(rows).to_csv(OUT + "/results.csv", index=False, lineterminator="\n")
# 0. audited hashes
AUDITED = {
    "code/final/tags.py": "fd77979c443e6fd572ba96f4f8b7a2d73fa3b8634bfec484a63a9bffd0a21613",
    "code/final/build_final.py": "7b55ddd12b8515508cdef87eba060d23082705f38d4dc67dec48cdffe645b04f",
    "code/final/blend_public.py": "76d57ee3a0fb446d4087a726dc3c9124938354ed0692a3a37006ff1547d02d63",
    "code/final/lib_chain.py": "b3deec267debc7661d857644f8aa29da3d373c566ae569f05dd2f0b9565035e6",
    "code/final/ruler.py": "7a615da007ce21f12e5e5f8e55a19293621eb283767ff2e3e11fb00f33f7fc28",
    "code/final/members.py": "b5a09fddd3585cd2e958cfd2eb6bf507871b3ddc12d1c9033eed50272693cbf6",
    "code/final/measure40.py": "f93a7f4350fcb04e901f7a2049d717eba46885c9722d1e307872ce1feb85a7ab",
    "run_all.sh": "ad1f20abe23f0b7c48e54eabcbbf11eeb997fe4862038b28160548e834efc4d5",
    "code/final/params/ocr_proto.json": "b2b8736048f059a41750e7509b541fbb179a1029b7786f66d40313c335b0ff56",
    "code/final/params/anchors.json": "92a790e360e3e31c6bb3f209da0c9c13ed9434e1adeb227f340fb2ced0b8c9e1",
}
_bad0 = {f: sha(os.path.join(PKG, f)) for f, h in AUDITED.items() if sha(os.path.join(PKG, f)) != h}
check("audited_full_sha256", not _bad0, str(_bad0))
# 1. package integrity
bad = []
for ln in open(PKG + "/SHA256SUMS.txt", encoding="utf-8"):
    h, f = ln.rstrip("\n").split("  ", 1)
    if sha(os.path.join(PKG, f)) != h: bad.append(f)
allf = [os.path.relpath(os.path.join(d, f), PKG) for d, _, fs in os.walk(PKG) for f in fs]
img = [f for f in allf if os.path.splitext(f)[1].lower() in (".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp", ".npz", ".npy")]
check("sha256sums_match", not bad, "%d files, %d bad %s" % (sum(1 for _ in open(PKG + "/SHA256SUMS.txt")), len(bad), bad[:3]))
check("no_npz_no_image_in_package", not img and not os.path.exists(F + "/params/ocr_proto.npz"), str(img[:5]))
def walk(o, path, hits):
    if isinstance(o, dict):
        for k, v in o.items(): walk(v, path + "/" + str(k), hits)
    elif isinstance(o, list):
        num = [x for x in o if isinstance(x, (int, float)) and not isinstance(x, bool)]
        if o and all(isinstance(x, list) and x and all(isinstance(y, (int, float)) for y in x) for x in o) and len(o) * len(o[0]) >= 64:
            hits.append(path)
        elif len(num) == len(o) and len(o) >= 256: hits.append(path)
        else:
            for i, v in enumerate(o): walk(v, path + "[%d]" % i, hits)
_hits, _nj = [], 0
for f in allf:
    if f.endswith(".json"): _nj += 1; walk(json.load(open(os.path.join(PKG, f), encoding="utf-8")), f, _hits)
check("no_pixel_like_array_in_json", not _hits and _nj > 0, "%d json files, hits %s" % (_nj, _hits[:5]))
# 2. templates cut at run time
sys.path.insert(0, F)
import ruler as RL, tags as TG
J = json.load(open(F + "/params/ocr_proto.json", encoding="utf-8"))
PR = TG.load_proto(RL.list_images([TEST]))
check("templates_cut_equal_json_sha_and_box", len(PR) == 10 == len(J["templates"]) and
      all(TG.tmpl_sha(a) == t["template_sha256"] and (l, n) == (t["layout"], t["name"]) for (l, n, a), t in zip(PR, J["templates"])),
      str([(n, a.shape) for _, n, a in PR]))
# 3. run_all.sh (default cache)
env = dict(os.environ, PYTHON=sys.executable)
rc, txt = run(["bash", PKG + "/run_all.sh", TEST, PUB, OUT + "/ra"], check=False, env=env)
got = {k: sha(OUT + "/ra/" + f) if os.path.exists(OUT + "/ra/" + f) else "" for k, f in (("PB", "PB_CLEAN.csv"), ("UNDO", "PB_CLEAN_T1088undo.csv"), ("BLEND", "BLEND50.csv"))}
check("run_all_rc0", rc == 0 and txt.count("PASS ") >= 3, "rc %d" % rc)
for k in ("PB", "UNDO", "BLEND"):
    check("run_all_%s_%s" % (k, H[k][:8]), got[k] == H[k], got[k][:8])
# 4. frozen anchors, full folder
_, txt = run([sys.executable, F + "/build_final.py", "--images", TEST, "--out", OUT + "/fz.csv", "--t1088-pa-undo", "--frozen-anchors"])
check("frozen_anchors_full_95beabc6_preset_rebuilt", sha(OUT + "/fz.csv") == H["UNDO"] and "tags_sie_preset_crop rebuilt from 91 Siemens test images" in txt, sha(OUT + "/fz.csv")[:8])
# 5. renamed + shuffled
R = "/kaggle/working/renamed"; os.makedirs(R)
src = RL.list_images([TEST]); random.Random(13).shuffle(src); nm = {}
for k, p in enumerate(src):
    b = "scan_%04d%s" % (k, os.path.splitext(p)[1]); shutil.copyfile(p, os.path.join(R, b)); nm[b] = os.path.basename(p)
run([sys.executable, F + "/build_final.py", "--images", R, "--out", OUT + "/rn_ours.csv", "--t1088-pa-undo"])
run([sys.executable, F + "/blend_public.py", "--images", R, "--ours", OUT + "/rn_ours.csv", "--public-repo", PUB, "--w", "0.5", "--out", OUT + "/rn/BLEND50.csv"])
def bycontent(f, ref):
    a = pd.read_csv(f); a["image_id"] = a.image_id.map(nm); a = a.set_index("image_id").sort_index()
    b = pd.read_csv(ref).set_index("image_id").sort_index()
    return len(a) == len(b) == 309 and list(a.index) == list(b.index) and float((a - b).abs().to_numpy().max()) == 0.0
check("renamed_ours_equal_by_content", bycontent(OUT + "/rn_ours.csv", OUT + "/ra/PB_CLEAN_T1088undo.csv"), "")
check("renamed_names_all_changed", all(b != o for b, o in nm.items()) and len(nm) == 309, "")
check("renamed_blend_equal_by_content", bycontent(OUT + "/rn/BLEND50.csv", PKG + "/reference_outputs/BLEND50_clean.csv"), "")
# 6. subset needs the template folder
S = "/kaggle/working/subset"; os.makedirs(S)
for a in ("IMG_00198.tif", "IMG_00260.png", "IMG_00001.tif"): shutil.copyfile(os.path.join(TEST, a), os.path.join(S, a))
rc, txt = run([sys.executable, F + "/build_final.py", "--images", S, "--out", OUT + "/sub_noflag.csv"], check=False)
check("subset_without_template_folder_stops", rc != 0 and "OCR templates: 10 of 10 template images not found" in txt and not os.path.exists(OUT + "/sub_noflag.csv"), "rc %d" % rc)
rc, txt = run([sys.executable, F + "/build_final.py", "--images", S, "--out", OUT + "/sub_flag.csv", "--ocr-template-images", TEST], check=False)
check("subset_with_template_folder_4edbcb27", rc == 0 and os.path.exists(OUT + "/sub_flag.csv") and sha(OUT + "/sub_flag.csv") == "4edbcb27373926c0748bbe16b512c576e4d20b5d1a86dac6bf888bfe9f0e3f96",
      sha(OUT + "/sub_flag.csv")[:8] if os.path.exists(OUT + "/sub_flag.csv") else "no file")
# 7. 30-image frozen subset (selection as on the laptop: manifest of the default run, seed 5)
m = pd.read_csv(OUT + "/ra/PB_CLEAN_work/manifest.csv")
s_ = m[m.layout.str.startswith("siemens")].image_id.tolist(); o_ = m[~m.layout.str.startswith("siemens")].image_id.tolist()
r_ = random.Random(5); pick = r_.sample(s_, 20) + r_.sample(o_, 10)
S30 = "/kaggle/working/sub30"; os.makedirs(S30)
for a in pick: shutil.copyfile(os.path.join(TEST, a), os.path.join(S30, a))
rc, txt = run([sys.executable, F + "/build_final.py", "--images", S30, "--out", OUT + "/sub30.csv", "--ocr-template-images", TEST, "--frozen-anchors", "--t1088-pa-undo"], check=False)
check("sub30_frozen_preset_rebuilt_17c83618", rc == 0 and "tags_sie_preset_crop rebuilt from 91 Siemens test images" in txt and os.path.exists(OUT + "/sub30.csv")
      and sha(OUT + "/sub30.csv") == "17c83618804c021676b2b028e3f26c1c8d8adeea76d55a3a125dc3d442b7c62e", sha(OUT + "/sub30.csv")[:8] if os.path.exists(OUT + "/sub30.csv") else "no file")
for f in sorted(glob.glob(OUT + "/**/*.csv", recursive=True)): print("SHA", f, sha(f), flush=True)
print("ALL_PASS" if all(r["ok"] for r in rows) else "SOME_FAIL", "DONE %.0fs" % (time.time() - T0), flush=True)
