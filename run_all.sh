#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# One command for README.md section 2: the submitted files from the cached member results, with sha256 checks.
#   bash run_all.sh <TEST> <PUB> [OUT]
#     <TEST> = folder with the 309 competition test images (test_set_v2), any file names, any order
#     <PUB>  = root folder of the public-solution dataset shivateja005/umud-solution-code-and-measurements (blend step only;
#              pass "-" to skip the blend)
#     [OUT]  = output folder (default out, in the current folder); set PYTHON=<interpreter> to choose Python (default python3)
# Linux (the blend runs the public solution's code, which imports `resource`). Packages: requirements.txt / ENVIRONMENT.md.
# Each output is checked against the submitted file: PASS if the sha256 is equal; otherwise (renamed or shuffled images,
# or another machine) PASS if verify/compare_csv.py finds the same values by image content. Exit code 0 only if all PASS.
# A subset or new images: see README section 3 (--ocr-template-images, --frozen-anchors, --new-image-fallback, --public-test-folder).
set -euo pipefail
TEST="${1:?usage: bash run_all.sh <TEST> <PUB|-> [OUT]}"; PUB="${2:?usage: bash run_all.sh <TEST> <PUB|-> [OUT]}"; OUT="${3:-out}"
D="$(cd "$(dirname "$0")" && pwd)"; mkdir -p "$OUT"; PY="${PYTHON:-python3}"   # paths are relative to the current folder
rm -f "$OUT/PB_CLEAN.csv" "$OUT/PB_CLEAN_T1088undo.csv" "$OUT/BLEND50.csv"   # no stale file from an earlier run can PASS
"$PY" "$D/code/final/build_final.py" --images "$TEST" --out "$OUT/PB_CLEAN.csv"
"$PY" "$D/code/final/build_final.py" --images "$TEST" --out "$OUT/PB_CLEAN_T1088undo.csv" --t1088-pa-undo
if [ "$PUB" != "-" ]; then
  "$PY" "$D/code/final/blend_public.py" --images "$TEST" --ours "$OUT/PB_CLEAN_T1088undo.csv" --public-repo "$PUB" --w 0.5 --out "$OUT/BLEND50.csv"
fi
rc=0
check() { if [ ! -f "$1" ]; then echo "SKIP $1 (not made in this run)"; return 0; fi; got=$(sha256sum "$1" | cut -c1-64)
  if [ "$got" = "$2" ]; then echo "PASS $1 (same file as submitted, sha256 $got)"; return 0; fi
  if cmp=$("$PY" "$D/verify/compare_csv.py" "$D/reference_outputs/$3" "$1" --images "$TEST" 2>&1); then
    echo "PASS $1 (same values as submitted ${2:0:8}, compared by image content: $(echo "$cmp" | tail -1))"
  else echo "$cmp"; echo "DIFF $1 (values differ from submitted ${2:0:8})"; rc=1; fi; }
check "$OUT/PB_CLEAN.csv"            7d36ee86c97d8960ff4d7f8d25ef5acd41abb9947e482e288c3f9830377f739c PB_CLEAN.csv
check "$OUT/PB_CLEAN_T1088undo.csv"  95beabc625195717e295fe9db0c12940eea9f03368aef380ea62a0663f64b1e0 PB_CLEAN_T1088undo.csv
check "$OUT/BLEND50.csv"             802a698b75b936f07920743900c74829a843e3dd9762a3bfce58465f10761aa2 BLEND50_clean.csv
exit $rc
