#!/usr/bin/env python
# SPDX-License-Identifier: GPL-3.0-only
"""Odd-file set for the mixed-folder check (GPL-3.0-only, own code). Made from competition TRAINING images only; written to --out, never into the package.

  python verify/make_fuzz_extras.py --plain <folder: the plain extra images> --src <folder: >= 3 more training images of an allowed layout> --out <folder>
  (one Siemens 1200x800 image must exist among the images of --src and --plain; it is found by content, wherever it is)

Files written (original names kept by `h1_mixed_folder_check.py --fuzz <folder>`), and `fuzz_expect.json` with the partner source each must get:
  rebuilt      a copy of src[0] with a comma and spaces in the name          (csv quoting between the stages)
  rebuilt      a copy of src[1] with accents, spaces and CJK characters in the name
  rebuilt      a byte-identical copy of the first plain image under another name (duplicate content: one chain row, the copy takes it by hash)
  not_rebuilt  src[2] with the scale ticks blanked: Siemens layout, ruler status no_scale, no ROI (the E4 crash class)
  not_rebuilt  a zero-byte file named .png
No image content is printed.
"""
import argparse
import json
import os
import shutil
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "code", "final"))
import ruler as RL  # noqa: E402

IMG = (".tif", ".tiff", ".png", ".jpg", ".jpeg")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plain", required=True)
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    A = ap.parse_args()
    plain = sorted(f for f in os.listdir(A.plain) if f.lower().endswith(IMG))
    src = sorted(f for f in os.listdir(A.src) if f.lower().endswith(IMG))
    if not plain or len(src) < 3:
        raise SystemExit("make_fuzz_extras: needs >= 1 plain image and >= 3 source images (found %d / %d)" % (len(plain), len(src)))
    os.makedirs(A.out, exist_ok=True)
    ext = lambda f: os.path.splitext(f)[1].lower()
    # The blanked-scale file needs a Siemens 1200x800 RGB image. It is taken from ALL picked images: the first Siemens in sorted file-name
    # order among --src, else among --plain (a base taken from --plain stays a plain extra image too: the blanked copy is a different file).
    # A mixed-layout pick therefore never fails as long as one Siemens image exists in either folder.
    is_sie = lambda d, f: RL.analyze_path(os.path.join(d, f))[0]["layout"].startswith("siemens_1200x800_tif_rticks")
    base_dir, base = None, None
    for d, fl in ((A.src, src), (A.plain, plain)):
        hit = [f for f in fl if is_sie(d, f)]
        if hit:
            base_dir, base = d, hit[0]
            break
    if base is None:
        raise SystemExit("make_fuzz_extras: no Siemens 1200x800 image among the %d picked images (--src and --plain); the blanked-scale file cannot be made" % (len(src) + len(plain)))
    rest = [f for f in src if not (base_dir == A.src and f == base)]
    if len(rest) < 2:
        raise SystemExit("make_fuzz_extras: needs 2 further images in --src for the comma-name and unicode-name files (found %d)" % len(rest))
    names = dict(comma="comma, name (copy)" + ext(rest[0]), uni="ünï cödé näme 繁體" + ext(rest[1]),
                 dup="dup of first" + ext(plain[0]), noscale="noscale_siemens.tif", zero="zero_byte.png")
    shutil.copyfile(os.path.join(A.src, rest[0]), os.path.join(A.out, names["comma"]))
    shutil.copyfile(os.path.join(A.src, rest[1]), os.path.join(A.out, names["uni"]))
    shutil.copyfile(os.path.join(A.plain, plain[0]), os.path.join(A.out, names["dup"]))
    a = np.array(Image.open(os.path.join(base_dir, base)))
    if not (a.ndim == 3 and a.shape[:2] == (800, 1200)):
        raise SystemExit("make_fuzz_extras: the Siemens source image is not RGB 1200x800")
    a[:, 1130:] = 0                       # the right-hand ruler (ticks at x 1148-1155) is gone
    a[:, :70] = 0
    Image.fromarray(a).save(os.path.join(A.out, names["noscale"]))
    open(os.path.join(A.out, names["zero"]), "wb").close()
    rec, _, _ = RL.analyze_path(os.path.join(A.out, names["noscale"]))
    if rec["status"] != "no_scale" or rec["roi_l"] != "":
        raise SystemExit("make_fuzz_extras: the blanked image is not no_scale (status %s)" % rec["status"])
    exp = dict(rebuilt=[names["comma"], names["uni"], names["dup"]], not_rebuilt=[names["noscale"], names["zero"]],
               note="made from training images by verify/make_fuzz_extras.py; the blanked image has ruler status no_scale and an empty ROI")
    with open(os.path.join(A.out, "fuzz_expect.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(exp, f, indent=1, ensure_ascii=False)
    print("fuzz files:", len(os.listdir(A.out)) - 1, "| noscale status", rec["status"], "| rebuilt", len(exp["rebuilt"]), "not_rebuilt", len(exp["not_rebuilt"]))


if __name__ == "__main__":
    main()
