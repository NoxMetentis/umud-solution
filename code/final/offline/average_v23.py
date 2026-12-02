# SPDX-License-Identifier: GPL-3.0-only
"""OFFLINE. Reconstruction (2026-11-27) of the lost step that made the fascicle maps of the submitted member cache ("r2_test_v23"):
the per-pixel rounded mean of the two round-2 fascicle maps v2 and v3,

    fasc = rint((v2.astype(float32) + v3.astype(float32)) / 2).astype(uint8)          (numpy rint: round half to even)

the same rule as members.paint (Stage B) and as the check Q19b of our 06l end-to-end test, which compared it with the real
r2_test_v23 maps (the floor variant was rejected there). The aponeurosis map is the round-1 map, copied byte for byte.

  python code/final/offline/average_v23.py --apo <dir with <id>_apo.png> --v2 <dir with <id>_fasc.png> --v3 <dir with <id>_fasc.png> --out <maps dir>

Writes <out>/<id>_apo.png (copy) and <out>/<id>_fasc.png for every id present in all three folders, in the layout that
members.build_cache reads (build_final.py --maps <out>). If a folder holds a MANIFEST.csv (sha256 per map), every map is checked
against it first. Refuses if the id sets differ or a map pair differs in size / mode."""
import os, csv, sys, shutil, hashlib, argparse
import numpy as np
from PIL import Image


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def ids_of(d, kind):
    return sorted(f[:-len("_%s.png" % kind)] for f in os.listdir(d) if f.endswith("_%s.png" % kind))


def check_manifest(d, kind):
    """MANIFEST.csv of the painter jobs: image_id, filename, width, height, <kind>_sha256 (+ other kinds). Checks every listed map
    that is present in d (a folder may hold a subset). Returns the number checked."""
    m = os.path.join(d, "MANIFEST.csv")
    if not os.path.exists(m):
        return 0
    n = 0
    for r in csv.DictReader(open(m, encoding="utf-8")):
        f = os.path.join(d, "%s_%s.png" % (r["image_id"], kind))
        if os.path.exists(f):
            if sha(f) != r[kind + "_sha256"]:
                raise SystemExit("MANIFEST sha256 mismatch: %s" % f)
            with Image.open(f) as im:
                if im.size != (int(r["width"]), int(r["height"])) or im.mode != "L":
                    raise SystemExit("MANIFEST size / mode mismatch: %s" % f)
            n += 1
    return n


def avg_rint(a2, a3):
    return np.rint((a2.astype(np.float32) + a3.astype(np.float32)) / 2.0).astype(np.uint8)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--apo", required=True); ap.add_argument("--v2", required=True); ap.add_argument("--v3", required=True)
    ap.add_argument("--out", required=True)
    A = ap.parse_args(argv)
    for d, k in ((A.apo, "apo"), (A.v2, "fasc"), (A.v3, "fasc")):
        print("manifest", d, "maps checked:", check_manifest(d, k), flush=True)
    ia, i2, i3 = ids_of(A.apo, "apo"), ids_of(A.v2, "fasc"), ids_of(A.v3, "fasc")
    if not (ia == i2 == i3):
        raise SystemExit("id sets differ: apo %d v2 %d v3 %d" % (len(ia), len(i2), len(i3)))
    os.makedirs(A.out, exist_ok=True)
    for i in ia:
        a2, a3 = Image.open(os.path.join(A.v2, i + "_fasc.png")), Image.open(os.path.join(A.v3, i + "_fasc.png"))
        assert a2.mode == a3.mode == "L" and a2.size == a3.size, (i, a2.mode, a3.mode, a2.size, a3.size)
        Image.fromarray(avg_rint(np.array(a2), np.array(a3))).save(os.path.join(A.out, i + "_fasc.png"), format="PNG")
        shutil.copyfile(os.path.join(A.apo, i + "_apo.png"), os.path.join(A.out, i + "_apo.png"))
    print("wrote", len(ia), "map pairs to", A.out, flush=True)


if __name__ == "__main__":
    sys.exit(main())
