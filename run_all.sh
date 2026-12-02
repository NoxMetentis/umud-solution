#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# One command for path (a) of README.md: the submitted files from the cached member results, with sha256 checks.
#   bash run_all.sh <TEST> <PUB> [OUT]
#     <TEST> = folder with the 309 competition test images (test_set_v2), any file names, any order
#     <PUB>  = root folder of the public-solution dataset shivateja005/umud-solution-code-and-measurements (blend step only;
#              pass "-" to skip the blend)
#     [OUT]  = output folder (default out, in the current folder); set PYTHON=<interpreter> to choose Python (default python3)
# Linux (the blend runs the public solution's code, which imports `resource`). Packages: requirements.txt / ENVIRONMENT.md.
# Exit code 0 only if every sha256 equals the submitted file. A renamed / shuffled copy of the test folder gives other bytes
# (image_id = the new file names, rows sorted by them) and so exit code 1; compare such a run by content (verify/compare_csv.py).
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
  if [ "$got" = "$2" ]; then echo "PASS $1 $got"; else echo "DIFF $1 $got (submitted $2)"; rc=1; fi; }
check "$OUT/PB_CLEAN.csv"            7d36ee86c97d8960ff4d7f8d25ef5acd41abb9947e482e288c3f9830377f739c
check "$OUT/PB_CLEAN_T1088undo.csv"  95beabc625195717e295fe9db0c12940eea9f03368aef380ea62a0663f64b1e0
check "$OUT/BLEND50.csv"             802a698b75b936f07920743900c74829a843e3dd9762a3bfce58465f10761aa2
exit $rc
