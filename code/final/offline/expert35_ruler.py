# SPDX-License-Identifier: GPL-3.0-only
"""OFFLINE (R2 refit). Ruler table of the 35 UMUD expert benchmark images (OSF, CC-BY-4.0) in the measure40 ruler format.
The original table (runs/seg/expert35_cpu/ruler_expert35.csv) is lost. Reconstruction, each item with its evidence:
  px_per_mm = Scale_pixel_per_cm / 10 of the benchmark xlsx (only the ImageID and scale columns are read; code/labeltool/prep.py expert_rows
              made the same numbers for the label tool);
  ROI       = the whole picture (0, 0, W, H): the surviving ROI columns of that table (umud-ft10-data-v1 labels__lines_v1.json x0 / x1, built
              from it by code/ft10/build_bundle10.py) are 0 and W on all 35 images; roi_t = 0, roi_b = H is inferred (not recorded);
  layout    = "expert_benchmark" (no test layout; measure40 uses the layout only to pick fallback values -> GLOBAL_FALLBACK).
  python expert35_ruler.py --images <dir with im_XX_arch.tif> --xlsx <Results_benchmark_architecture_v0.1.0.xlsx> --out ruler.csv"""
import argparse, csv, glob, os
from PIL import Image

COLS = ["image_id", "split", "layout", "px_per_mm", "roi_l", "roi_t", "roi_r", "roi_b", "status"]


def scales(xlsx):
    import openpyxl
    wb = openpyxl.load_workbook(xlsx, data_only=True, read_only=True)
    ws = wb["Manual_architecture"] if "Manual_architecture" in wb.sheetnames else wb[wb.sheetnames[0]]
    rows = list(ws.iter_rows(values_only=True)); wb.close()
    h = list(rows[0]); i, s = h.index("ImageID"), h.index("Scale_pixel_per_cm")
    return {str(r[i]): float(r[s]) for r in rows[1:] if r[0] is not None}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True); ap.add_argument("--xlsx", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    sc = scales(a.xlsx)
    paths = sorted(glob.glob(os.path.join(a.images, "im_*_arch.tif")))
    assert len(paths) == 35 and all(os.path.splitext(os.path.basename(p))[0] in sc for p in paths), (len(paths), sorted(sc)[:3])
    with open(a.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS, lineterminator="\n"); w.writeheader()
        for p in paths:
            W, H = Image.open(p).size
            w.writerow(dict(image_id=os.path.basename(p), split="expert35", layout="expert_benchmark", px_per_mm=repr(sc[os.path.splitext(os.path.basename(p))[0]] / 10.0),
                            roi_l=0, roi_t=0, roi_r=W, roi_b=H, status="ok"))
    print("expert35 ruler: %d images -> %s" % (len(paths), a.out))


if __name__ == "__main__":
    main()
