# SPDX-License-Identifier: GPL-3.0-only
"""OFFLINE (not on the prediction path). Removes the only pixel array from params/anchors.json: the value "tags_sie_preset_crop"
(18 x 72 median grey crop of the Siemens preset line over the Siemens test images, recorded by build_final.py --write-anchors) is
replaced by tags.preset_spec: the sha256 and byte sizes of the source test images and the sha256 of the median array.
build_final.py --frozen-anchors rebuilds the median at run time from those images (tags.rebuild_preset) and checks the sha256.
Every other line of anchors.json is kept byte for byte.
  python code/final/offline/anchors_preset_spec.py --test-images <competition test folder> [--anchors code/final/params/anchors.json]
The script proves that the median rebuilt from the found images equals the stored array exactly (dtype, shape, every value)."""
import os, sys, json, argparse
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import ruler as RL  # noqa: E402
import tags as TG  # noqa: E402
ap = argparse.ArgumentParser()
ap.add_argument("--test-images", required=True)
ap.add_argument("--anchors", default=os.path.join(os.path.dirname(HERE), "params", "anchors.json"))
A = ap.parse_args()
txt = open(A.anchors, encoding="utf-8").read()
old = np.asarray(json.loads(txt)["values"][TG.PRESET_KEY], float)
assert old.ndim == 2, "anchors.json already holds no pixel array for " + TG.PRESET_KEY
sie = [p for p in RL.list_images([A.test_images]) if RL.analyze_path(p)[0]["layout"] == TG.SIE]
spec = TG.preset_spec(sie, old)          # asserts: median of these images == stored array (sha256 of dtype, shape, bytes)
reb = TG.rebuild_preset(spec, RL.list_images([A.test_images]))
assert reb.dtype == old.dtype and reb.shape == old.shape and np.array_equal(reb, old)
key = '  "%s": ' % TG.PRESET_KEY
lines = txt.split("\n"); i = [k for k, l in enumerate(lines) if l.startswith(key)]
assert len(i) == 1
lines[i[0]] = key + json.dumps(spec) + ("," if lines[i[0]].endswith(",") else "")
new = "\n".join(lines)
json.loads(new)
open(A.anchors, "wb").write(new.encode("utf-8"))
print("Siemens images", len(sie), "| median equal to the stored array: PASS | array sha256", spec["array_sha256"], "| wrote", A.anchors)
