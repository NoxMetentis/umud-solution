#!/usr/bin/env python
"""Build the reference-cache folder of one pick (GPL-3.0-only, own code). Run once, locally; no pixels are written.

The folder holds, for the pick's measure-stage output (its `cache/` on the 309 test images):
  test__v2.csv, v4extra/test__v2.csv      per-image measurements of OUR retrained networks on the 309 test images, rows keyed by the
                                          sha256 of the IMAGE FILE (columns image_id and okey replaced), so no file name is needed
  muscle_ref.csv                          OCR-only muscle table (muscle_table.py rule), rows keyed by sha256
  reference_frozen.csv                    the pick's final_A in published names (our own retrained output, error model fitted on the
                                          partner's PUBLISHED benchmark tables), for gate G3b and the local reproduction check
  ref_names.csv                           sha256 -> published image name (names only)
  MANIFEST.json                           sha256 of every file, pick id and member checkpoint hashes (run_chain.py checks it at every run)
The benchmark tables (static / vl / dynamic) are NOT shipped: the chain reads the partner's published ones from their dataset
(sha256-pinned), exactly as their own final_A does (error model "pubEM").
`reference_frozen_ocronly.csv` is added afterwards by `run_chain.py make-ocr-reference` (it refreshes the MANIFEST).

    python make_refcache.py --pick-cache DIR --test-images DIR --published-muscle CSV --partner-repo DS --out DIR [--python EXE]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "kernel"))
import muscle_table as mt  # noqa: E402
from make_chain_kernel import PICK  # noqa: E402


def sha(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def build_reference(ds: Path, test_cache: Path, test_images: Path, out_csv: Path, py: str) -> dict:
    """The pick's frozen build, published muscle table, benchmark tables = the partner's published ones (what `member()` of
    runs/rebuild/s10_partner/outens/run_outens.py does): test rows from `test_cache`, everything else from their dataset."""
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        repo = td / "repo"
        shutil.copytree(ds, repo, ignore=shutil.ignore_patterns("__pycache__", ".git"))
        cache = td / "cache"
        (cache / "v4extra").mkdir(parents=True)
        shutil.copy2(test_cache / "test__v2.csv", cache / "test__v2.csv")
        shutil.copy2(test_cache / "v4extra" / "test__v2.csv", cache / "v4extra" / "test__v2.csv")
        for n in ("static", "vl", "dynamic"):
            shutil.copy2(repo / "artifacts/candidates_v3/cache" / f"{n}__v2.csv", cache / f"{n}__v2.csv")
            shutil.copy2(repo / "artifacts/eval_v4/flfix/cache" / f"{n}__v2.csv", cache / "v4extra" / f"{n}__v2.csv")
        out = td / "out"
        cmd = [py, "-I", str(HERE / "umud_cli.py"), str(repo / "src"), "--config", str(repo / "configs/final_A.yaml"), "--stage", "build",
               "--out", str(out), "--set", f"paths.test_images={test_images}", "--set", f"paths.v3_cache={cache}",
               "--set", f"paths.v4_cache={cache / 'v4extra'}", "--set", "reference.file=null", "--set", "reference.sha256=null",
               "--set", "reference.expect=null", "--set", "rater_style.mode=frozen"]
        import os
        env = dict(os.environ, UMUD_REPO=str(repo), PYTHONUNBUFFERED="1", MPLBACKEND="Agg", PYTHONIOENCODING="utf-8")
        env.pop("PYTHONPATH", None)
        p = subprocess.run(cmd, cwd=str(repo), env=env, capture_output=True, text=True)
        if p.returncode != 0 or not (out / "final_A.csv").exists():
            raise SystemExit("REFUSED: the reference build failed:\n" + (p.stdout + p.stderr)[-1500:])
        rep = json.loads((out / "final_A_report.json").read_text())
        if "rater_style_reestimated" in rep or "VALIDATION FAILED" in p.stdout + p.stderr:
            raise SystemExit("REFUSED: the reference build is not a valid frozen build")
        shutil.copy2(out / "final_A.csv", out_csv)
    return dict(sha256=sha(out_csv))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pick-cache", required=True)
    ap.add_argument("--test-images", required=True)
    ap.add_argument("--published-muscle", required=True)
    ap.add_argument("--partner-repo", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--python", default=sys.executable)
    a = ap.parse_args()
    pick, out = Path(a.pick_cache), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "v4extra").mkdir(exist_ok=True)
    by_name = {p.name: sha(p) for p in sorted(Path(a.test_images).iterdir()) if p.is_file()}
    stem_to_sha = {Path(n).stem: h for n, h in by_name.items()}
    if len(by_name) != 309 or len(set(by_name.values())) != 309:
        raise SystemExit("REFUSED: expected 309 distinct test images")
    pd.DataFrame({"sha256": list(by_name.values()), "published_name": list(by_name)}).to_csv(
        out / "ref_names.csv", index=False, lineterminator="\n")
    for sub in ("", "v4extra/"):
        src = pick / sub / "test__v2.csv"
        d = pd.read_csv(src)
        d["image_id"] = d["image_id"].map(by_name)
        if "okey" in d:
            d["okey"] = d["okey"].map(stem_to_sha)
        if d["image_id"].isna().any() or len(d) != 309 or d["image_id"].duplicated().any():
            raise SystemExit("REFUSED: test cache rows do not match the 309 test images")
        d.to_csv(out / sub / "test__v2.csv", index=False, lineterminator="\n")
    P = pd.read_csv(a.published_muscle, keep_default_na=False).set_index("image_id")
    R = pd.DataFrame(index=P.index)
    R["muscle"], R["confidence"], R["method"] = P["ocr_muscle"], P["ocr_confidence"], P["method"]
    R["side"], R["raw"], R["preset"], R["ambiguous"] = P["side"], P["ocr_raw"], P["preset"], P["ambiguous"]
    R["layout"] = ["telemed" if m == "no_text_layout" else "siemens" for m in P["method"]]
    T = mt.table_from_readings(R)
    T.index = T.index.map(by_name)
    T.index.name = "image_id"
    T.to_csv(out / "muscle_ref.csv", lineterminator="\n")
    ref_info = build_reference(Path(a.partner_repo), pick, Path(a.test_images), out / "reference_frozen.csv", a.python)
    man = dict(pick=PICK["name"], origin=PICK["origin"], mode=PICK["mode"], error_model="published benchmark tables of the partner dataset (pubEM)",
               fasc_members=[dict(member=m, sha256=h) for m, h in PICK["members"]],
               apo_members=[dict(name=n, kernel=k, sha256=h) for n, k, h in PICK["apo"]],
               orient_members=[dict(name=n, kernel=k, sha256=h) for n, k, h in PICK["orient"]],
               files={str(f.relative_to(out)).replace("\\", "/"): sha(f) for f in sorted(out.rglob("*")) if f.is_file() and f.name != "MANIFEST.json"})
    (out / "MANIFEST.json").write_text(json.dumps(man, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps(dict(pick=man["pick"], files=len(man["files"]), reference_frozen=ref_info), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
