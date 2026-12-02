# SPDX-License-Identifier: GPL-3.0-only
"""OFFLINE (R2b refit). Ruler table of the NeuAge clean images (UMUD OSF NeuAge set, CC-BY-4.0) in the measure40 ruler format, rebuilt
because runs/seg/neuage_cpu/ruler_neuage_fixroi.csv is lost. Reconstruction, each item with its source:
  px_per_mm   = extract.read_scale(clean) px/cm / 10 (code/neuage/extract.py process_arrays: ppm; the old ruler took ppm from that run's pairs.csv;
                FAILURE_MODES X21: half-A JSON ppm == fixroi ppm);
  roi_l/roi_r = code/measure/eval_06c.py fix_neuage_ruler (copied below): longest run (> 40 px, gaps <= 3) of columns with mean > 6 in rows 140-600
                of the grey image; roi_l = first, roi_r = last column of that run;
  roi_t/roi_b = rows y0 / y1 of extract.field_rect(clean) (the old ruler's top / bottom; FAILURE_MODES E6: its ROI was wrong only by a
                horizontal shift of 200 / 400 px = the annotation canvas offset, so its rows are taken from the field rectangle) -
                INFERRED, not recorded; --tb-plus1 writes y1 + 1 (exclusive end) for the sensitivity run;
  layout      = "neuage" (measure40 uses the layout only for fallback values).
  python neuage_ruler.py --images <dir with <id>.tif> --ids <comma list or @file> --out ruler.csv [--tb-plus1]"""
import argparse, csv, os, sys
import numpy as np
from PIL import Image
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "fitlib"))
import neuage_extract as X  # noqa: E402

COLS = ["image_id", "split", "layout", "px_per_mm", "roi_l", "roi_t", "roi_r", "roi_b", "status"]


def fix_lr(path):
    """code/measure/eval_06c.py fix_neuage_ruler, one image"""
    im = np.asarray(Image.open(path).convert("L")).astype(float)
    on = np.flatnonzero(im[140:600].mean(0) > 6)
    runs = [r for r in np.split(on, np.flatnonzero(np.diff(on) > 3) + 1) if len(r) > 40]
    r = max(runs, key=len)
    return int(r[0]), int(r[-1])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True); ap.add_argument("--ids", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--tb-plus1", action="store_true")
    a = ap.parse_args(argv)
    ids = open(a.ids[1:]).read().split() if a.ids.startswith("@") else a.ids.split(",")
    with open(a.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS, lineterminator="\n"); w.writeheader()
        for i in sorted(ids):
            p = os.path.join(a.images, i + ".tif")
            clean = X.load_rgb(p)
            ppm = X.read_scale(clean)["px_per_cm"] / 10.0
            x0, x1, y0, y1 = X.field_rect(clean)
            l, r = fix_lr(p)
            w.writerow(dict(image_id=i + ".tif", split="neuage", layout="neuage", px_per_mm=repr(ppm), roi_l=l, roi_t=y0, roi_r=r,
                            roi_b=y1 + (1 if a.tb_plus1 else 0), status="ok"))
    print("neuage ruler: %d images -> %s" % (len(ids), a.out))


if __name__ == "__main__":
    main()
