# SPDX-License-Identifier: GPL-3.0-only
"""OFFLINE (not on the prediction path). Writes code/final/params/ocr_proto.json: where each of the 10 word templates of the
muscle-tag reader (tags.py) is cut from, without shipping any pixel of a competition image.

The 10 source images and their token rule are the ones of offline/freeze_params.py section 4 (runs/audit68/ocr68.py PROTO; the
on-screen word of each was read by eye once). For each one this script stores: the sha256 and byte size of the image file, its layout,
the ROI from code/final/ruler.py (the same values as the 2026-10-09 ruler table used by freeze_params.py), the token rule
(first / last token of the widest line), the crop box in image pixels, and the sha256 of the cut template (dtype, shape, bytes).
tags.load_proto() finds the images by sha256 at run time, cuts the templates with the same code and checks both sha256 and box.

  python code/final/offline/ocr_proto_boxes.py --test-images <competition test folder> [--check-npz <old ocr_proto.npz>]
--check-npz: also prove that every template equals the old frozen array (dtype, shape and every value)."""
import os, sys, json, hashlib, argparse
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import ruler as RL  # noqa: E402
import tags as TG  # noqa: E402

PROTO = [(TG.SIE, "RF", "IMG_00197.tif", "last"), (TG.SIE, "VL", "IMG_00205.tif", "last"), (TG.SIE, "GM", "IMG_00207.tif", "last"), (TG.SIE, "gm", "IMG_00200.tif", "last"),
         (TG.LUM, "gm", "IMG_00254.png", "first"), (TG.LUM, "vl", "IMG_00255.png", "first"), (TG.LUM, "rf", "IMG_00256.png", "first"),
         (TG.LUM, "VL", "IMG_00289.png", "first"), (TG.LUM, "GM", "IMG_00265.png", "last"), (TG.LUM, "RF", "IMG_00291.png", "last")]
ap = argparse.ArgumentParser()
ap.add_argument("--test-images", required=True)
ap.add_argument("--check-npz", default=None)
ap.add_argument("--out", default=os.path.join(os.path.dirname(HERE), "params", "ocr_proto.json"))
A = ap.parse_args()
z = np.load(A.check_npz) if A.check_npz else None
T = []
for k, (lay, name, ex, which) in enumerate(PROTO):
    p = os.path.join(A.test_images, ex)
    r, _, _ = RL.analyze_path(p)
    assert r["layout"] == lay, (ex, r["layout"])
    t = dict(layout=lay, name=name, source_test_name=ex, image_sha256=hashlib.sha256(open(p, "rb").read()).hexdigest(),
             file_bytes=os.path.getsize(p), roi=[int(r["roi_l"]), int(r["roi_t"]), int(r["roi_r"]), int(r["roi_b"])], token=which)
    a, box = TG.cut_template(p, t)
    t.update(box_y0y1x0x1=[int(v) for v in box], shape=list(a.shape), template_sha256=TG.tmpl_sha(a))
    if z is not None:
        ref = z["p%02d" % k]
        assert a.dtype == ref.dtype and a.shape == ref.shape and np.array_equal(a, ref), ("template differs from the old npz", k, ex)
    T.append(t); print(k, lay, name, ex, t["roi"], t["box_y0y1x0x1"], t["shape"], t["template_sha256"][:16], flush=True)
json.dump(dict(templates=T, rule="line = the line with >= 2 tokens and the largest total token width (ties: first); token = first / last of that line",
               source="runs/audit68/ocr68.py PROTO (10 word crops; the word of each exemplar was read by eye once). Pixels are not shipped: "
                      "tags.py cuts them at run time from the competition test images, found by sha256."),
          open(A.out, "w", encoding="utf-8", newline="\n"), indent=1)
print("wrote", A.out, "| npz check:", "PASS (10/10 equal)" if z is not None else "not run")
