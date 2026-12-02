# SPDX-License-Identifier: GPL-3.0-only
"""OFFLINE. Re-derives two frozen tables from public / package material and compares them with the shipped values:
  1. params/public_test_index.csv  = sha256 of every competition test image -> its file name (sorted by name, LF, header sha256,image_id);
  2. measure40.LAYOUT_FALLBACK / GLOBAL_FALLBACK = per-layout (and all-row) medians of labels/user_test.v002.csv (pa, fl, mt; rounded to
     2 decimals) and the per-layout (all-row) median px/mm of the test folder's ruler records (rounded to 3 decimals).
  python code/final/offline/refit_index_fallbacks.py --test-images <test_set_v2> [--manifest <build_final work>/manifest.csv]
Without --manifest the ruler runs here (code/final/ruler.py). Prints PASS / DIFF per table; exit code 1 on any DIFF."""
import os, sys, hashlib, argparse, io
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
FINAL = os.path.dirname(HERE)
sys.path.insert(0, FINAL)
import ruler as RL  # noqa: E402
import measure40 as M4  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--test-images", required=True)
ap.add_argument("--manifest", default=None)
ap.add_argument("--labels", default=os.path.join(FINAL, "..", "..", "labels", "user_test.v002.csv"))
A = ap.parse_args()
rc = 0
paths = RL.list_images([A.test_images])
# 1. public test index
d = pd.DataFrame({"sha256": [hashlib.sha256(open(p, "rb").read()).hexdigest() for p in paths], "image_id": [os.path.basename(p) for p in paths]})
d = d.sort_values("image_id")
b = io.StringIO(); d.to_csv(b, index=False, lineterminator="\n")
ref = open(os.path.join(FINAL, "params", "public_test_index.csv"), "rb").read()
ok = b.getvalue().encode() == ref
print("public_test_index.csv:", "PASS (byte-identical)" if ok else "DIFF", len(d), "rows", flush=True); rc |= not ok
# 2. fallbacks
if A.manifest:
    m = pd.read_csv(A.manifest)
else:
    recs, _, _, _, _ = RL.analyze_many(paths, "test", group_mode="content"); m = pd.DataFrame(recs)
u = pd.read_csv(A.labels)
lay = {}
for L, g in u.groupby("layout"):
    lay[L] = {"pa": round(float(g.pa_deg.median()), 2), "fl": round(float(g.fl_mm.median()), 2), "mt": round(float(g.mt_mm.median()), 2),
              "ppm": round(float(m.loc[m.layout == L, "px_per_mm"].median()), 3)}
glob_ = {"pa": round(float(u.pa_deg.median()), 2), "fl": round(float(u.fl_mm.median()), 2), "mt": round(float(u.mt_mm.median()), 2),
         "ppm": round(float(m.px_per_mm.median()), 3)}
bad = [(L, k, lay.get(L, {}).get(k), v) for L, dd in M4.LAYOUT_FALLBACK.items() for k, v in dd.items() if lay.get(L, {}).get(k) != v]
bad += [("GLOBAL", k, glob_[k], v) for k, v in M4.GLOBAL_FALLBACK.items() if glob_[k] != v]
ok = not bad and set(lay) == set(M4.LAYOUT_FALLBACK)
print("LAYOUT_FALLBACK / GLOBAL_FALLBACK:", "PASS (all %d values equal)" % (4 * len(lay) + 4) if ok else "DIFF %s" % bad, flush=True); rc |= not ok
sys.exit(rc)
