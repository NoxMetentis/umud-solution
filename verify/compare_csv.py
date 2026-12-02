#!/usr/bin/env python
# SPDX-License-Identifier: GPL-3.0-only
"""Compare two prediction files by content, on Linux, macOS or Windows (no Kaggle needed).

  python verify/compare_csv.py <reference.csv> <candidate.csv> [--images <folder>] [--tol 0.00011]

  reference.csv   a submitted file, e.g. reference_outputs/BLEND50_clean.csv
  candidate.csv   a file made by run_all.sh, build_final.py or blend_public.py
  --images        the folder the candidate was made from. Use it when the files in that folder were renamed or shuffled:
                  each file is matched to its original test name by the sha256 of its bytes
                  (code/final/params/public_test_index.csv), so the rows are compared by content, not by name.

Prints the number of rows, the number of cells that differ and the largest difference, per column.
Exit code 0 if no cell differs by more than --tol (default 0.00011: the one-cell, 0.0001 floating-point effect
declared in KNOWN_LIMITS.md); exit code 1 otherwise. "identical" means every cell is equal.
Needs only numpy and pandas.
"""
import argparse
import hashlib
import os
import sys

import numpy as np
import pandas as pd

COLS = ["pa_deg", "fl_mm", "mt_mm"]
HERE = os.path.dirname(os.path.abspath(__file__))
INDEX = os.path.join(HERE, "..", "code", "final", "params", "public_test_index.csv")


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def load(p):
    d = pd.read_csv(p)
    if list(d.columns) != ["image_id"] + COLS:
        raise SystemExit("REFUSED: %s has columns %s, expected image_id + %s" % (p, list(d.columns), COLS))
    if d["image_id"].duplicated().any():
        raise SystemExit("REFUSED: duplicate image_id in %s" % p)
    return d.set_index("image_id")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("reference")
    ap.add_argument("candidate")
    ap.add_argument("--images", default=None, help="folder of the candidate's input images (renamed or shuffled copies are matched by content)")
    ap.add_argument("--index", default=INDEX, help="sha256,image_id table of the 309 test images (default: code/final/params/public_test_index.csv)")
    ap.add_argument("--tol", type=float, default=0.00011, help="largest accepted absolute difference per cell (default 0.00011)")
    a = ap.parse_args()

    ref, cand = load(a.reference), load(a.candidate)
    if a.images:
        idx = pd.read_csv(a.index)
        h2orig = dict(zip(idx["sha256"], idx["image_id"]))
        name2orig, unknown = {}, []
        for f in sorted(os.listdir(a.images)):
            p = os.path.join(a.images, f)
            if os.path.isfile(p):
                o = h2orig.get(sha_file(p))
                if o is None:
                    unknown.append(f)
                else:
                    name2orig[f] = o
        missing = sorted(set(cand.index) - set(name2orig))
        if missing:
            print("note: %d candidate rows are not test images (new images); they are left out of the comparison: %s" % (len(missing), missing[:5]))
        cand = cand.loc[[i for i in cand.index if i in name2orig]]
        cand.index = [name2orig[i] for i in cand.index]
        if cand.index.duplicated().any():
            raise SystemExit("REFUSED: two input files have the same content")
        print("matched %d input files to test images by content (%d renamed)" % (len(cand), sum(k != v for k, v in name2orig.items())))

    only_ref, only_cand = sorted(set(ref.index) - set(cand.index)), sorted(set(cand.index) - set(ref.index))
    if only_ref or only_cand:
        print("rows only in the reference: %d %s | rows only in the candidate: %d %s" % (len(only_ref), only_ref[:5], len(only_cand), only_cand[:5]))
        return 1
    cand = cand.loc[ref.index]
    d = (cand[COLS].to_numpy(float) - ref[COLS].to_numpy(float))
    ad = np.abs(d)
    print("rows compared: %d" % len(ref))
    for j, c in enumerate(COLS):
        print("  %-7s cells differing: %3d   max abs difference: %.6g" % (c, int((ad[:, j] > 0).sum()), ad[:, j].max() if len(ad) else 0.0))
    n_diff, worst = int((ad > 0).sum()), float(ad.max()) if ad.size else 0.0
    if n_diff:
        r, c = np.unravel_index(np.argsort(-ad, axis=None)[:5], ad.shape)
        for i, j in zip(r, c):
            if ad[i, j] > 0:
                print("  %s %s: reference %s candidate %s" % (ref.index[i], COLS[j], ref.iloc[i][COLS[j]], cand.iloc[i][COLS[j]]))
    ok = worst <= a.tol
    verdict = "identical" if n_diff == 0 else ("%d cell(s) differ, largest %.6g (within --tol %.6g)" % (n_diff, worst, a.tol) if ok else
                                              "%d cell(s) differ, largest %.6g (ABOVE --tol %.6g)" % (n_diff, worst, a.tol))
    print(("MATCH: " if ok else "DIFF: ") + verdict)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
