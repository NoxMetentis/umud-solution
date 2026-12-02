# SPDX-License-Identifier: GPL-3.0-only
"""OFFLINE (R2 refit). Paints the 35 expert benchmark images with the package painter (members.paint, CPU float32 unless told otherwise)
and measures the 10 members on them (members.build_cache), with the reconstructed expert35 ruler (expert35_ruler.py).
The original expert35 maps were painted on the laptop CPU and are lost; this re-creates them.
  python expert35_members.py --images <dir> --xlsx <benchmark xlsx> --weights <dir with apo_best.pt, v2_fasc_best.pt, v3_fasc_best.pt> --out <dir>
-> <out>/ruler_expert35.csv, <out>/maps/, <out>/member_cache/ (keyed by image sha256, same layout as the package member_cache/)"""
import argparse, glob, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import expert35_ruler as ER  # noqa: E402
import members as MB  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    for k in ("images", "xlsx", "weights", "out"): ap.add_argument("--" + k, required=True)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    log = lambda m: print(time.strftime("%H:%M:%S"), m, flush=True)
    ruler = os.path.join(a.out, "ruler_expert35.csv")
    ER.main(["--images", a.images, "--xlsx", a.xlsx, "--out", ruler])
    paths = sorted(glob.glob(os.path.join(a.images, "im_*_arch.tif")))
    maps = os.path.join(a.out, "maps")
    tp = MB.paint(paths, a.weights, maps, log, threads=a.threads)
    tm = MB.build_cache(paths, maps, ruler, os.path.join(a.out, "member_cache"), log)
    log("expert35 members done: paint %.1f s/image, members %.0f s" % (tp, tm))


if __name__ == "__main__":
    main()
