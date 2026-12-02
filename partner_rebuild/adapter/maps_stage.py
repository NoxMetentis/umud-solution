#!/usr/bin/env python
"""Maps stage P2 of the partner chain, new-image form (GPL-3.0-only, own code).

Their `kaggle/infer_maskbank/pipeline.py` (read-only, sha256 e33606355968...) is copied to the work folder and
patched by exact-once text replacements, as in the retrain kernels (`make_kernels.py` patches MB_*). The patches only
move paths into environment variables and switch the benchmark / VL download off for a test-only run; the model code
is untouched. Their regex for the image names (`IMG_<5 digits>`) and their folder name `test_set_v2` are satisfied by
the staging step (stage_images.py), not patched.

  python maps_stage.py patch  --pipeline DS/kaggle/infer_maskbank/pipeline.py --out WORK/pipeline.py
  python maps_stage.py data   --pipeline WORK/pipeline.py --staged DIR --work WORK   # CPU, no weights
  python maps_stage.py avg    --in A.npz B.npz --out C.npz                             # the k-average (avg_stack)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

PIPELINE_SHA256 = "e33606355968b1c97b03ae1a2dca4c882b5d874a02409f099670e1ca1763d213"   # their file, as shipped
PATCHES = [   # (old, new); each must occur exactly once
    # same four as the retrain kernels (audited): drop the not retrained apo384 model, paths from the environment
    ('    "ours_apo384": "apo_unetpp_r34_384.pt",\n', ''),
    ('MASKBANK = WORK / "maskbank"\n', 'MASKBANK = Path(os.environ.get("MB_MASKBANK", str(WORK / "maskbank")))\n'),
    ('VL_OUT = WORK / "vl_data"\n', 'VL_OUT = Path(os.environ.get("MB_VL_OUT", str(WORK / "vl_data")))\n'),
    ('INPUT_ROOT = Path("/kaggle/input")\n', 'INPUT_ROOT = Path(os.environ.get("MB_INPUT_ROOT", "/kaggle/input"))\n'),
    # new for the new-image chain: scratch folder from the environment (their /tmp/maskbank), benchmarks off
    ('TMP = Path("/tmp/maskbank")\n', 'TMP = Path(os.environ.get("MB_TMP", "/tmp/maskbank"))\n'),
    ('        records += collect_benchmarks()\n',
     '        if os.environ.get("MB_TEST_ONLY") != "1":\n            records += collect_benchmarks()\n'),
    ('        records += collect_vl()\n',
     '        if os.environ.get("MB_TEST_ONLY") != "1":\n            records += collect_vl()\n'),
]


# apo_v2 BatchNorm-fix inference (kaggle/apo_v2_fix/test/infer_fix_test.py, read-only, sha256 cd7c584516b1...): the
# test folder and the checkpoint search root come from the environment. The training images used for the BatchNorm
# re-estimation stay on the competition mount (COMP_ROOT), as in their own run.
APO_FIX_SHA256_PREFIX = "cd7c584516b1"
APO_FIX_PATCHES = [
    ('    if PART == "test":\n        test_dir = find_dir(COMP_ROOT, "test_set_v2")\n\n        def gen_paths(paths):\n',
     '    if PART == "test":\n        test_dir = Path(os.environ["UMUD_TEST_DIR"]) if os.environ.get("UMUD_TEST_DIR") '
     'else find_dir(COMP_ROOT, "test_set_v2")\n\n        def gen_paths(paths):\n'),
    ('    hits = sorted(Path("/kaggle/input").rglob(name))\n',
     '    hits = sorted(Path(os.environ.get("UMUD_INPUT_ROOT", "/kaggle/input")).rglob(name))\n'),
    ('COMP_ROOT = Path("/kaggle/input/competitions/umud-challenge-muscle-architecture-in-ultrasound-data")\n',
     'COMP_ROOT = Path(os.environ.get("UMUD_COMP_ROOT", '
     '"/kaggle/input/competitions/umud-challenge-muscle-architecture-in-ultrasound-data"))\n'),
    ('WORK = Path("/kaggle/working")\n', 'WORK = Path(os.environ.get("UMUD_WORK", "/kaggle/working"))\n'),
]


def patch_apo_fix(src: Path, out: Path) -> dict:
    if not sha256(src).startswith(APO_FIX_SHA256_PREFIX):
        raise SystemExit(f"REFUSED: {src} is not their infer_fix_test.py")
    text = src.read_text(encoding="utf-8")
    for old, new in APO_FIX_PATCHES:
        if text.count(old) != 1:
            raise SystemExit(f"REFUSED: apo-fix patch anchor found {text.count(old)} times: {old!r}")
        text = text.replace(old, new)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8", newline="\n")
    return dict(patched=str(out), sha256=sha256(out), n_patches=len(APO_FIX_PATCHES))



def sha256(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def patch(pipeline: Path, out: Path) -> dict:
    if sha256(pipeline) != PIPELINE_SHA256:
        raise SystemExit(f"REFUSED: {pipeline} is not their pipeline.py ({PIPELINE_SHA256[:12]}...)")
    text = pipeline.read_text(encoding="utf-8")
    for old, new in PATCHES:
        if text.count(old) != 1:
            raise SystemExit(f"REFUSED: patch anchor found {text.count(old)} times: {old!r}")
        text = text.replace(old, new)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8", newline="\n")
    return dict(patched=str(out), sha256=sha256(out), n_patches=len(PATCHES))


def avg_stack(arrs: list[np.ndarray]) -> np.ndarray:
    """Copy of avg_stack of runs/rebuild/s10_partner/kernels/screen_kavg_template.py (the audited k-average rule):
    sequential float32 sum / float(k), np.rint (half to even), clip 0..255, uint8."""
    m = arrs[0].astype(np.float32)
    for x in arrs[1:]:
        m = m + x.astype(np.float32)
    return np.clip(np.rint(m / float(len(arrs))), 0, 255).astype(np.uint8)


def average_npz(inputs: list[Path], out: Path) -> dict:
    zs = [np.load(f, allow_pickle=False) for f in inputs]
    keys = sorted(zs[0].files)
    for z in zs[1:]:
        if sorted(z.files) != keys:
            raise SystemExit("REFUSED: key sets differ between the members")
    res = {}
    for k in keys:
        a = [z[k] for z in zs]
        if any(x.dtype != np.uint8 or x.shape != a[0].shape for x in a):
            raise SystemExit(f"REFUSED: {k} is not uint8 of one shape in all members")
        res[k] = avg_stack(a)
    np.savez_compressed(out, **res)
    return dict(keys=len(keys), k=len(inputs), sha256=sha256(out))


def data_stage(pipeline: Path, staged: Path, work: Path) -> dict:
    """Run THEIR data stage (patched) on the staged folder: it must list exactly the staged images."""
    pipeline, staged, work = Path(pipeline).resolve(), Path(staged).resolve(), Path(work).resolve()
    root = work / "mb_input" / "competitions" / "any-competition" / "test_images_v2" / "test_set_v2"
    if root.parent.parent.parent.parent.exists():
        shutil.rmtree(root.parent.parent.parent.parent)
    root.mkdir(parents=True)
    for f in sorted(staged.iterdir()):
        try:
            os.link(f, root / f.name)
        except OSError:
            shutil.copy2(f, root / f.name)
    env = dict(os.environ, MB_INPUT_ROOT=str(work / "mb_input"), MB_MASKBANK=str(work / "mb_out/maskbank"),
               MB_VL_OUT=str(work / "mb_out/vl_data"), MB_TMP=str(work / "mb_tmp"), MB_TEST_ONLY="1",
               PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
    p = subprocess.run([sys.executable, "-u", str(pipeline), "--stage", "data"], env=env, capture_output=True,
                       text=True, cwd=str(work))
    (work / "data_stage.log").write_text(p.stdout + "\n" + p.stderr, encoding="utf-8")
    mf = work / "mb_out/maskbank/manifest.csv"
    rows = [l.split(",") for l in mf.read_text(encoding="utf-8").splitlines()[1:]] if mf.exists() else []
    return dict(rc=p.returncode, manifest_rows=len(rows), datasets=sorted({r[0] for r in rows}),
                ids=[r[1] for r in rows][:5], staged_files=len(list(staged.iterdir())),
                equals_staged=sorted(r[2] for r in rows) == sorted(f.name for f in staged.iterdir()),
                tail=(p.stdout + p.stderr).strip().splitlines()[-3:])


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("patch"); s.add_argument("--pipeline", required=True); s.add_argument("--out", required=True)
    f = sub.add_parser("patch-apo-fix"); f.add_argument("--src", required=True); f.add_argument("--out", required=True)
    d = sub.add_parser("data"); d.add_argument("--pipeline", required=True); d.add_argument("--staged", required=True)
    d.add_argument("--work", required=True)
    v = sub.add_parser("avg"); v.add_argument("--in", dest="inp", nargs="+", required=True); v.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "patch":
        print(json.dumps(patch(Path(a.pipeline), Path(a.out)), indent=1))
    elif a.cmd == "patch-apo-fix":
        print(json.dumps(patch_apo_fix(Path(a.src), Path(a.out)), indent=1))
    elif a.cmd == "data":
        print(json.dumps(data_stage(Path(a.pipeline), Path(a.staged), Path(a.work)), indent=1))
    else:
        print(json.dumps(average_npz([Path(x) for x in a.inp], Path(a.out)), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
