#!/usr/bin/env python
"""Spike check for stages P1 (layout), P5 (build) and P6 (rows back to the input names) of the partner chain (GPL-3.0-only).

What it does (CPU, no GPU, no network):
  1. stage the image folder under content-canonical names (stage_images.py);
  2. copy the partner repository (read-only source) to a work folder; copy the per-image caches of ONE retrained run
     (measure-stage output) and the muscle table, re-keyed from the published image names to the staged names
     (this re-keying exists only because the caches were measured on the 309 test images under their published names;
     in the real chain the measure stage runs on the staged names and nothing is re-keyed);
  3. run THEIR umud.run build stage, unmodified, on the staged folder with `--set` overrides only;
  4. map the rows back to the input names and compare with a reference file of the same rater mode.

Everything that can fail is reported: row count, byte equality, max abs difference, mean su
(su = (|dPA|/6 + |dFL|/12 + |dMT|/3)/3 per row).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import stage_images as si  # noqa: E402

TAU = np.array([6.0, 12.0, 3.0])
CLI = HERE / "umud_cli.py"          # launcher of their umud.run (sets the expected row count, stubs `resource` on Windows)


def sha(p) -> str:
    return si.file_sha256(Path(p))


def _known(v: str, name_map: dict[str, str]) -> bool:
    stem = v.rsplit(".", 1)[0] if "." in v else v
    return v in name_map or stem + ".tif" in name_map or stem + ".png" in name_map


def rekey_csv(src: Path, dst: Path, name_map: dict[str, str], cols: tuple[str, ...]) -> int:
    """Rewrite the name columns of a CSV by exact string replacement (everything else byte for byte via csv module)."""
    n = 0
    with open(src, newline="", encoding="utf-8") as f, open(dst, "w", newline="", encoding="utf-8") as g:
        r = csv.reader(f)
        w = csv.writer(g, lineterminator="\n")
        head = next(r)
        w.writerow(head)
        idx = {c: head.index(c) for c in cols if c in head}
        for row in r:
            first = row[idx[cols[0]]] if cols[0] in idx else None
            if first is not None and not _known(first, name_map):
                continue
            for c, i in idx.items():
                v = row[i]
                stem = v.rsplit(".", 1)[0] if "." in v else v
                if v in name_map:
                    row[i] = name_map[v]
                elif f"{v}.tif" in name_map or f"{v}.png" in name_map:
                    row[i] = (name_map.get(f"{v}.tif") or name_map.get(f"{v}.png")).rsplit(".", 1)[0]
                elif stem + ".tif" in name_map or stem + ".png" in name_map:
                    row[i] = (name_map.get(stem + ".tif") or name_map.get(stem + ".png"))
            w.writerow(row)
            n += 1
    return n


def su(a: pd.DataFrame, b: pd.DataFrame) -> float:
    d = (a - b.reindex(a.index)).abs().to_numpy() / TAU
    return float(d.mean(1).mean())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", required=True, help="partner repository (read-only, e.g. runs/rebuild/s10_partner/ds)")
    ap.add_argument("--work", required=True)
    ap.add_argument("--images", required=True, help="folder with the images (any names)")
    ap.add_argument("--published-images", required=True, help="the folder with the published names (for the cache re-key)")
    ap.add_argument("--v3-cache", required=True, help="dir with {test,static,vl,dynamic}__v2.csv of one retrained run")
    ap.add_argument("--v4-cache", required=True, help="dir with the v4extra csv files of the same run")
    ap.add_argument("--muscle", required=True)
    ap.add_argument("--mode", choices=["frozen", "reestimate"], default="frozen")
    ap.add_argument("--reference", required=True, help="reference csv of the same rater mode (published names)")
    ap.add_argument("--python", default=sys.executable)
    a = ap.parse_args()

    work = Path(a.work).resolve()
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    ds = Path(a.ds).resolve()
    rep: dict = {"mode": a.mode}

    # 1. staging
    stg = work / "stage"
    rep["stage"] = si.stage(Path(a.images), stg, ds / "src")
    smap = list(csv.DictReader(open(work / "stage_stage_map.csv", encoding="utf-8")))
    pub_by_sha = {si.file_sha256(p): p.name for p in Path(a.published_images).iterdir()}
    staged_of_pub = {pub_by_sha[r["sha256"]]: r["staged_name"] for r in smap}
    rep["staged_rows"] = len(smap)

    # 2. repository copy + re-keyed inputs
    repo = work / "prepo"
    shutil.copytree(ds, repo, ignore=shutil.ignore_patterns("__pycache__", ".git", "kaggle", "tests"))
    cache = work / "cache"
    v4 = cache / "v4extra"
    v4.mkdir(parents=True)
    for f in sorted(Path(a.v3_cache).glob("*.csv")):
        if f.name.startswith("test__"):
            rekey_csv(f, cache / f.name, staged_of_pub, ("image_id", "okey"))
        else:
            shutil.copy2(f, cache / f.name)
    for f in sorted(Path(a.v4_cache).glob("*.csv")):
        if f.name.startswith("test__"):
            rekey_csv(f, v4 / f.name, staged_of_pub, ("image_id",))
        else:
            shutil.copy2(f, v4 / f.name)
    rekey_csv(Path(a.muscle), work / "test_muscle.csv", staged_of_pub, ("image_id",))

    # 3. their build stage, unmodified
    out = work / "out"
    sets = [f"paths.test_images={stg}", f"paths.test_layout={work / 'test_layout.csv'}", f"paths.v3_cache={cache}",
            f"paths.v4_cache={v4}", f"paths.muscle_table={work / 'test_muscle.csv'}",
            "reference.file=null", "reference.sha256=null", "reference.expect=null"]
    sets += ["rater_style.mode=frozen"] if a.mode == "frozen" else ["rater_style.reestimate_tol=1000.0"]
    cmd = [str(Path(a.python).resolve()), str(CLI), str(repo / "src"), "--config", str(repo / "configs/final_A.yaml"),
           "--stage", "build", "--out", str(out)]
    for s in sets:
        cmd += ["--set", s]
    env = dict(os.environ, UMUD_REPO=str(repo), UMUD_N_TEST=str(len(smap)), PYTHONUNBUFFERED="1", MPLBACKEND="Agg", PYTHONIOENCODING="utf-8")
    p = subprocess.run(cmd, cwd=str(repo), env=env, capture_output=True, text=True)
    (work / "build.log").write_text(p.stdout + "\n" + p.stderr, encoding="utf-8")
    rep["build_rc"] = p.returncode
    rep["build_tail"] = (p.stdout + p.stderr).strip().splitlines()[-6:]
    f = out / "final_A.csv"
    if p.returncode != 0 or not f.exists():
        print(json.dumps(rep, indent=1))
        return 2

    # 4. rows back to the input names, compare
    back = work / "final_A_input_names.csv"
    # rows are keyed by the staged names; map them back through the SHA of the input folder
    # (stage_map orig_name = the input names of this run), then to the published names for the comparison
    n = si.unstage_csv(f, work / "stage_stage_map.csv", back)
    rep["rows_back"] = n
    pub_of_orig = {r["orig_name"]: pub_by_sha[r["sha256"]] for r in smap}
    got = pd.read_csv(back).set_index("image_id")
    got.index = got.index.map(pub_of_orig)
    got = got.sort_index()
    ref = pd.read_csv(a.reference).set_index("image_id").sort_index()
    rep["subset"] = len(got) < len(ref)
    ref = ref.loc[got.index]
    rep["same_ids"] = bool((got.index == ref.index).all())
    rep["mean_su_vs_reference"] = su(got, ref)
    rep["max_abs"] = {c: float((got[c] - ref[c]).abs().max()) for c in ref.columns}
    rep["n_rows_differ"] = int(((got - ref).abs() > 0).any(axis=1).sum())
    # byte equality in the published names, written with the reference's own line ending
    nl = b"\r\n" if b"\r\n" in Path(a.reference).read_bytes() else b"\n"
    lines = [b"image_id,pa_deg,fl_mm,mt_mm"]
    raw = {l.split(b",", 1)[0].decode(): l for l in back.read_bytes().split(b"\r\n" if b"\r\n" in back.read_bytes() else b"\n")[1:] if l}
    for k in sorted(pub_of_orig.values()):
        orig = [o for o, pn in pub_of_orig.items() if pn == k][0]
        lines.append(k.encode() + b"," + raw[orig].split(b",", 1)[1])
    pub_bytes = nl.join(lines) + nl
    (work / "final_A_published_names.csv").write_bytes(pub_bytes)
    rep["sha256_published_names"] = hashlib.sha256(pub_bytes).hexdigest()
    rep["sha256_reference"] = sha(a.reference)
    ref_bytes_ok = not rep["subset"]
    rep["byte_identical"] = ref_bytes_ok and rep["sha256_published_names"] == rep["sha256_reference"]
    (work / "build_check.json").write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")
    print(json.dumps({k: v for k, v in rep.items() if k not in ("stage",)}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
