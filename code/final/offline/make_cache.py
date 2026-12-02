"""OFFLINE (Stage A only; Stage B replaces it by running the painter + measure members on the input images).
Copies the per-image member outputs that the clean chain starts from into a CONTENT-ADDRESSED cache: every image id is replaced by the
sha256 of the image file's bytes, so build_final.py can look rows up by picture content and never by file name or number.
Sources (all per-image outputs of code/measure/measure.py runs on the 309 test images, no labels inside):
  runs/audit40/trees/{T_off,T_F}/{07d,07f,07h,07i}/runs/<member>_test/{pred,debug,fascicles[,local]}.csv, tex_test.csv, 07i/tex_test_rescue.csv
  runs/measure/07i/20261026T071947Z/var_R_test/pred.csv        (raw R member, used by the G6C5 ratio guard)
  runs/audit35/p1_cands_test.pkl                                (fascicle candidates with depth, used by D1)
  runs/research34/fl_ends_reads.csv (test rows)                 (straight-aponeurosis FL reads, used by PEXT; per-image function of the pkls)
Writes runs/rebuild/s2/member_cache/ + index.csv (sha256 -> nothing else; the original name is NOT stored).
python code/final/offline/make_cache.py <original image folder>"""
import os, sys, glob, hashlib, pickle, shutil
import pandas as pd
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
os.chdir(ROOT)
SRC = sys.argv[1] if len(sys.argv) > 1 else "data/test_images_v2/test_set_v2"
OUT = "runs/rebuild/s2/member_cache"
h = {}
for p in sorted(glob.glob(os.path.join(SRC, "*"))):
    h[os.path.basename(p)] = hashlib.sha256(open(p, "rb").read()).hexdigest()
assert len(h) == 309 and len(set(h.values())) == 309, "content hashes must be unique"
if os.path.exists(OUT): shutil.rmtree(OUT)
os.makedirs(OUT)


def recsv(src, dst):
    """text-level rewrite of the first field (image_id) only; every other byte is kept, so floats re-read identically."""
    lines = open(src, "rb").read().decode("utf-8").split("\n")
    assert lines[0].split(",")[0] == "image_id", src
    out = [lines[0]]
    n = 0
    for ln in lines[1:]:
        if not ln: out.append(ln); continue
        k, rest = ln.split(",", 1)
        if k not in h: continue                       # expert / NeuAge rows never enter the cache
        out.append(h[k] + "," + rest); n += 1
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    open(dst, "wb").write("\n".join(out).encode("utf-8"))
    return n


MEM = {"07d": ["H0", "T1", "T2", "T3"], "07f": ["MB", "V1", "V2", "V3"], "07h": ["H0", "N1"], "07i": ["R", "RP"]}
for tree in ("T_off", "T_F"):
    b = "runs/audit40/trees/%s" % tree
    for g, ms in MEM.items():
        for m in ms:
            for f in ("pred", "debug", "fascicles", "local"):
                s = "%s/%s/runs/%s_test/%s.csv" % (b, g, m, f)
                if os.path.exists(s):
                    n = recsv(s, "%s/%s/%s/%s/%s.csv" % (OUT, tree, g, m, f))
                    if f == "pred": assert n == 309, (s, n)
    recsv(b + "/tex_test.csv", "%s/%s/tex_test.csv" % (OUT, tree))
    recsv(b + "/07i/tex_test_rescue.csv", "%s/%s/tex_test_rescue.csv" % (OUT, tree))
assert recsv("runs/measure/07i/20261026T071947Z/var_R_test/pred.csv", OUT + "/rawR_pred.csv") == 309
P = pickle.load(open("runs/audit35/p1_cands_test.pkl", "rb"))
assert set(P) <= set(h)
red = {h[k]: dict(cand=[dict(depth=e["depth"], fl_mm=e["fl_mm"]) for e in x["cand"]], used=list(x["used"])) for k, x in P.items()}
pickle.dump(red, open(OUT + "/d1_cands.pkl", "wb"), protocol=4)
R = pd.read_csv("runs/research34/fl_ends_reads.csv", dtype={"image_id": str})
R = R[R.set == "test"][["image_id", "stored_fl", "fl_inner", "fl_straight"]]
R["image_id"] = R.image_id.map(h); assert R.image_id.notna().all()
R.to_csv(OUT + "/fl_ends_test.csv", index=False, lineterminator="\n")
pd.DataFrame({"sha256": sorted(h.values())}).to_csv(OUT + "/index.csv", index=False, lineterminator="\n")
print("cache written:", OUT, "images", len(h), "fl_ends rows", len(R), "d1 pkl", len(red))
