#!/usr/bin/env python
"""Driver of the public-solution chain for any image folder (GPL-3.0-only, own code). Their code is only called, never edited.

    python run_chain.py run  --config chain.json --images DIR --out DIR [--tag T1] [--gates T1|T3] [--context reference|folder]
    python run_chain.py pick-train --comp-root DIR --partner-src DS/src --n 60 --out DIR      # run-test images
    python run_chain.py compare --a OUT_A --b OUT_B                                           # T2: byte comparison

Stages (all in one process tree, CPU except P2a/P2d which need a CUDA GPU):
  P0 stage     content-canonical names, scenes, unknown scanner groups -> fallback rows        (stage_images.py)
  P1 muscle    OCR-only muscle table for the images that need maps                             (muscle_table.py)
  P2a fasc     their maskbank `--stage torch` once per checkpoint of config.fasc_checkpoints, then the k-average
  P2c apo      their BatchNorm-fix inference on CPU, once per apo retrain of config.apo_members, then the average (maps_stage.py)
  P2d orient   orientation field from the fold checkpoints, once per orient retrain of config.orient_members, then the average (orient_infer.py)
               (averages = the audited kallao rule: float32 sequential sum / k, np.rint, uint8; probability maps by plain mean, the
               doubled-angle components cos2 / sin2 by the mean of their uint8 codes = the vector mean up to one LSB)
  P3 measure   their `--stage measure --full --datasets test`; the benchmark tables (static / vl / dynamic and their v4extra) are
               the PUBLIC SOLUTION'S PUBLISHED ones, read from the public-solution dataset (sha256-pinned): their error model is fitted on them, as in
               their own final_A (pubEM). Nothing about the benchmarks is re-measured, so a host needs no benchmark run.
  P4 build     their `--stage build`, rater mode from config (frozen / reestimate), no reference check
  P5 unstage   rows back to the input names

Context (the folder-dependence decision, flag `--context`, default `reference`):
  reference  new images are processed TOGETHER with the 309 reference images (read from `ref_images_dir`, matched by
             sha256 to the shipped cache `refcache`); only the new images get maps and measurements; the output keeps
             only the new rows. Their folder statistics then see the same 309 images as the submitted run plus the new ones.
  folder     the folder alone is the whole set; every image is measured.
Paths in the config file: every path (partner_repo, partner_pins, refcache, ref_images_dir, comp_root, the checkpoint files and folders, reference_maps)
is taken relative to the FOLDER OF THE CONFIG FILE, whatever the current folder is. Absolute paths are used as they are. The paths are made absolute
once, when the config is read, so the child processes (which run in the work folder) see the same files.
Nothing here prints image content or labels; logs contain counts, hashes and the staged file names.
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
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import stage_images as si      # noqa: E402
import maps_stage as ms        # noqa: E402

TAU = np.array([6.0, 12.0, 3.0])
BOUNDS = {"pa_deg": (5.0, 45.0), "fl_mm": (30.0, 200.0), "mt_mm": (10.0, 50.0)}
FASC_FILES = ["test__ours_fasc384.npz", "test__ours_fasc384_noflip.npz"]
APO_FILES = [f"test__apo_v2fix_{c}.npz" for c in ("band", "upper", "lower")]
ORIENT_FILES = [f"test__fasc_orient_v1_{c}.npz" for c in ("seg", "cos2", "sin2")]


def log(*a):
    print(f"[chain {time.strftime('%H:%M:%S')}]", *a, flush=True)


def _nl(raw: bytes) -> bytes:
    """Line ending of a csv file (the pick files use CRLF)."""
    return b"\r\n" if b"\r\n" in raw else b"\n"


def sha_file(p) -> str:
    return si.file_sha256(Path(p))


def stream(cmd, env=None, cwd=None, tag="") -> int:
    """Run a child process and relay its output line by line."""
    p = subprocess.Popen([str(c) for c in cmd], env=env, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, bufsize=1, encoding="utf-8", errors="replace")
    for line in p.stdout:
        print(f"  | {tag}{line}", end="", flush=True)
    return p.wait()


def must(rc: int, what: str):
    if rc != 0:
        raise SystemExit(f"STAGE FAILED: {what} (exit {rc})")


def verify_partner(ds: Path, pins_json) -> dict:
    """Every pinned file of the public-solution dataset that exists must equal our pin (hashes only); the published benchmark tables
    of the error model (pubEM) must exist and be pinned. Stops on any mismatch."""
    need = ["artifacts/candidates_v3/cache/" + n for n in ("static__v2.csv", "vl__v2.csv", "dynamic__v2.csv")] + \
           ["artifacts/eval_v4/flfix/cache/" + n for n in ("static__v2.csv", "vl__v2.csv", "dynamic__v2.csv")]
    miss = [r for r in need if not (ds / r).is_file()]
    if miss:
        raise SystemExit(f"REFUSED: the partner's published benchmark tables are missing in {ds}: {miss}")
    if pins_json is None or not Path(pins_json).is_file():
        log("WARNING: partner_pins.json not found; the partner dataset is NOT checked against pinned sha256 values")
        return dict(checked=0, pins=None)
    pins = json.loads(Path(pins_json).read_text(encoding="utf-8"))["files"]
    bad, n = [], 0
    for rel, h in pins.items():
        f = ds / rel
        if f.is_file():
            n += 1
            if sha_file(f) != h:
                bad.append(f"{rel}: {sha_file(f)[:12]} != pin {h[:12]}")
    if bad or not all(r in pins for r in need):
        raise SystemExit("REFUSED: the partner dataset does not match its pinned sha256 values (or its benchmark tables are not pinned): " + "; ".join(bad[:5]))
    log(f"partner dataset: {n} pinned files checked, all match; the benchmark tables of the error model are the pinned published ones")
    return dict(checked=n, pins=str(pins_json), pins_sha256=sha_file(pins_json))


def verify_refcache(ref: Path) -> dict:
    """The refcache must equal its MANIFEST (every file listed is hashed; no unlisted file)."""
    man = json.loads((ref / "MANIFEST.json").read_text(encoding="utf-8"))
    bad = [r for r, h in man["files"].items() if not (ref / r).is_file() or sha_file(ref / r) != h]
    rels = [str(f.relative_to(ref)).replace("\\", "/") for f in ref.rglob("*") if f.is_file() and f.name != "MANIFEST.json"]
    extra = [r for r in rels if r not in man["files"]]
    if bad or extra:
        raise SystemExit(f"REFUSED: refcache differs from its MANIFEST: changed/missing {bad[:5]}, unlisted {extra[:5]}")
    return dict(manifest_sha256=sha_file(ref / "MANIFEST.json"), files=len(man["files"]), pick=man.get("pick"))


def check_member_files(members: list, what: str):
    """Optional sha256 check of the checkpoint files of every retrain listed in the config (key `sha256`: file name -> sha256)."""
    for m in members:
        for n, h in (m.get("sha256") or {}).items():
            f = Path(m["ckpt_dir"]) / n
            if not f.is_file() or sha_file(f) != h:
                raise SystemExit(f"REFUSED: {what} checkpoint {f} missing or sha256 differs from the config")


def average_bank(dirs: list, files: list, out: Path, what: str) -> dict:
    """Average the listed npz files of several retrains into `out`; every other file must be byte-identical in all retrains
    (viewport / manifest csv: they depend on the images only) and is taken from the first."""
    out.mkdir(parents=True)
    others = sorted({f.name for d in dirs for f in d.iterdir() if f.is_file() and f.name not in files})
    for n in others:
        h = {sha_file(d / n) if (d / n).exists() else None for d in dirs}
        if len(h) != 1 or None in h:
            raise SystemExit(f"STAGE FAILED: {what}: {n} differs between the retrains")
        shutil.copy2(dirs[0] / n, out / n)
    info = {}
    for n in files:
        info[n] = ms.average_npz([d / n for d in dirs], out / n)
    return info


def content_hash(npz: Path) -> str:
    h = hashlib.sha256()
    with np.load(npz, allow_pickle=False) as z:
        for k in sorted(z.files):
            a = z[k]
            h.update(k.encode()); h.update(str(a.shape).encode()); h.update(a.tobytes())
    return h.hexdigest()


def link_dir(files: list[Path], dst: Path):
    dst.mkdir(parents=True, exist_ok=True)
    for f in files:
        t = dst / f.name
        try:
            os.link(f, t)
        except OSError:
            shutil.copy2(f, t)


def rekey(src: Path, dst: Path, sha_to_staged: dict[str, str], cols=("image_id", "okey"), keep=None):
    """Rows of a shipped cache (keyed by sha256) -> staged names; rows whose sha is not staged are dropped."""
    d = pd.read_csv(src, keep_default_na=False) if "muscle" in src.name else pd.read_csv(src)
    d = d[d["image_id"].isin(keep if keep is not None else sha_to_staged)].copy()
    for c in cols:
        if c in d:
            d[c] = d[c].map(lambda v: Path(sha_to_staged[v]).stem if c == "okey" else sha_to_staged[v])
    d.to_csv(dst, index=False, lineterminator="\n")
    return len(d)


# ------------------------------------------------------------------------------------------------ the run
_PATH_KEYS = ("partner_repo", "partner_pins", "refcache", "ref_images_dir", "comp_root", "apo_ckpt_dir", "apo_folds_csv", "orient_ckpt_dir")


def resolve_config_paths(cfg: dict, base: Path) -> dict:
    """Return a copy of the config in which every path is absolute: relative paths are taken relative to `base` (the folder of the config file)."""
    def ab(p):
        return p if p is None or os.path.isabs(p) else os.path.normpath(os.path.join(str(base), p))

    c = json.loads(json.dumps(cfg))
    for k in _PATH_KEYS:
        if c.get(k):
            c[k] = ab(c[k])
    for ck in c.get("fasc_checkpoints") or []:
        ck["file"] = ab(ck["file"])
    for am in c.get("apo_members") or []:
        am["ckpt_dir"] = ab(am["ckpt_dir"])
        if am.get("folds_csv"):
            am["folds_csv"] = ab(am["folds_csv"])
    for om in c.get("orient_members") or []:
        om["ckpt_dir"] = ab(om["ckpt_dir"])
    rm = c.get("reference_maps")
    if rm:
        for k, v in list(rm.items()):
            if isinstance(v, str):
                rm[k] = ab(v)
            elif isinstance(v, dict):
                rm[k] = {n: ab(q) for n, q in v.items()}
    return c


def run(cfg: dict, images: Path, out: Path, tag: str, gates: str | None, context: str) -> dict:
    t0 = time.time()
    out = out.resolve()
    work = out / "work"
    if out.exists():
        shutil.rmtree(out)
    work.mkdir(parents=True)
    ds = Path(cfg["partner_repo"]).resolve()
    ref = Path(cfg["refcache"]).resolve()
    mode = cfg.get("rater_style_mode", "frozen")
    py = sys.executable
    groups = [g for g in __import__("yaml").safe_load((ds / "configs/C18.yaml").read_text())["groups"]["all"]]
    res: dict = dict(tag=tag, context=context, mode=mode, fasc_checkpoints=[c["sha256"] for c in cfg["fasc_checkpoints"]])
    ref_names = pd.read_csv(ref / "ref_names.csv").set_index("sha256")["published_name"].to_dict()
    res["refcache"] = verify_refcache(ref)
    pins = cfg.get("partner_pins") or str(HERE.parent.parent / "code/final/params/partner_pins.json")
    res["partner_check"] = verify_partner(ds, Path(pins))
    apo_members = cfg.get("apo_members") or [dict(name="s0", ckpt_dir=cfg["apo_ckpt_dir"], folds_csv=cfg.get("apo_folds_csv"))]
    orient_members = cfg.get("orient_members") or [dict(name="s0", ckpt_dir=cfg["orient_ckpt_dir"])]
    check_member_files(apo_members, "apo")
    check_member_files(orient_members, "orient")
    res["apo_members"] = [m["name"] for m in apo_members]
    res["orient_members"] = [m["name"] for m in orient_members]

    # ---- P0 staging
    srcs = [images]
    if context == "reference":
        srcs.append(Path(cfg["ref_images_dir"]))
    stg = work / "stage"
    res["stage"] = si.stage(srcs, stg, ds / "src", allowed_groups=set(groups))
    smap = pd.read_csv(work / "stage_stage_map.csv")
    smap["is_ref"] = smap["sha256"].isin(ref_names) if context == "reference" else False
    new = smap[~smap["is_ref"]]
    refrows = smap[smap["is_ref"]]
    if context == "reference" and len(refrows) != len(ref_names):
        raise SystemExit(f"REFUSED: reference images found by content {len(refrows)} of {len(ref_names)} (ref_images_dir)")
    # in reference context the images of the new folder that are themselves reference images are not 'new'
    res["n_staged"], res["n_new_to_measure"], res["n_reference_rows"] = len(smap), len(new), len(refrows)
    log(f"staged {len(smap)} images: {len(new)} to measure, {len(refrows)} from the reference cache")
    if len(smap) == 0:                  # nothing usable in the folder (all files skipped, folder context): header-only rows file
        (out / "partner_rows_input_names.csv").write_bytes(b"image_id,pa_deg,fl_mm,mt_mm\n")
        res.update(n_rows_out=0, fallback_rows=res["stage"]["skipped"], elapsed_s=round(time.time() - t0))
        (out / "result.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
        log("done: no image could be staged; every input file takes the declared fallback (our row alone)")
        return res
    sha_to_staged = dict(zip(smap["sha256"], smap["staged_name"]))
    maps_in = work / "maps_in"
    link_dir([stg / n for n in new["staged_name"]], maps_in)

    # ---- P1 muscle table (OCR rule only)
    import muscle_table as mt
    parts = []
    if len(new):
        parts.append(mt.read_images(str(ds / "src"), maps_in))
        res["ocr_failed"] = list(mt.OCR_FAILED)           # images whose reading raised: muscle unknown for them (declared)
    if len(refrows):
        d = pd.read_csv(ref / "muscle_ref.csv", keep_default_na=False)
        d = d[d["image_id"].isin(set(refrows["sha256"]))].copy()
        d["image_id"] = d["image_id"].map(sha_to_staged)
        parts.append(d.set_index("image_id"))
    muscle = work / "muscle.csv"
    pd.concat(parts).sort_index().to_csv(muscle, lineterminator="\n")

    # ---- P2 maps for the new images
    banks = {}
    if len(new):
        pipe = work / "pipeline_patched.py"
        res["pipeline_patch"] = ms.patch(Path(ds / "kaggle/infer_maskbank/pipeline.py"), pipe)
        mbd = work / "mb"
        envd = dict(os.environ, MB_TEST_ONLY="1", PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
        data = ms.data_stage(pipe, maps_in, mbd)
        res["data_stage"] = {k: data[k] for k in ("rc", "manifest_rows", "equals_staged")}
        if data["rc"] != 0 or not data["equals_staged"]:
            raise SystemExit(f"STAGE FAILED: their data stage did not list exactly the staged images: {data}")
        member_maps = []
        for i, ck in enumerate(cfg["fasc_checkpoints"]):
            f = Path(ck["file"])
            if sha_file(f) != ck["sha256"]:
                raise SystemExit(f"REFUSED: checkpoint {f} sha256 differs from the config")
            root = work / f"ckroot{i}" / "ckpt"
            root.mkdir(parents=True)
            os.symlink(f.resolve(), root / "fasc_unetpp_r34_384.pt")
            mbk = work / f"mb_k{i}"
            env = dict(envd, MB_INPUT_ROOT=str(root.parent), MB_MASKBANK=str(mbk), MB_VL_OUT=str(work / "vl_data"),
                       MB_TMP=str(mbd / "mb_tmp"))
            must(stream([py, "-u", pipe, "--stage", "torch"], env=env, cwd=work, tag=f"fasc{i} "), f"torch stage checkpoint {i}")
            member_maps.append(mbk)
            for n in FASC_FILES:
                if not (mbk / n).exists():
                    raise SystemExit(f"STAGE FAILED: {n} missing for checkpoint {i}")
        fb = work / "bank_fasc"
        fb.mkdir()
        for n in FASC_FILES:
            if len(member_maps) == 1:
                shutil.copy2(member_maps[0] / n, fb / n)
            else:
                ms.average_npz([m / n for m in member_maps], fb / n)
        banks["fasc"] = fb
        res["fasc_k"] = len(member_maps)
        # apo BatchNorm fix, CPU (their script picks cuda when visible; hidden here so the maps equal the CPU kernel run), once per apo retrain
        apo_banks = []
        for i, am in enumerate(apo_members):
            apo_in = work / f"apo_in{i}"
            apo_in.mkdir()
            apo_dir = Path(am["ckpt_dir"])
            for f in [*sorted(apo_dir.glob("apo_v2_fold[0-4].pt")), Path(am.get("folds_csv") or apo_dir / "folds.csv")]:
                os.symlink(f.resolve(), apo_in / f.name)
            fix = work / "apo_fix.py"
            if i == 0:
                ms.patch_apo_fix(ds / "kaggle/apo_v2_fix/test/infer_fix_test.py", fix)
            env = dict(envd, UMUD_TEST_DIR=str(maps_in), UMUD_INPUT_ROOT=str(apo_in), UMUD_WORK=str(work / f"apo_work{i}"),
                       UMUD_COMP_ROOT=str(cfg["comp_root"]), CUDA_VISIBLE_DEVICES="")
            (work / f"apo_work{i}").mkdir()
            must(stream([py, "-u", fix], env=env, cwd=work, tag=f"apofix{i} "), f"apo BatchNorm fix inference (retrain {am['name']})")
            apo_banks.append(work / f"apo_work{i}" / "maskbank")
            for n in APO_FILES:
                if not (apo_banks[-1] / n).exists():
                    raise SystemExit(f"STAGE FAILED: {n} missing (the fix script refuses to write maps when its own reproduction check fails)")
        banks["apo"] = apo_banks[0] if len(apo_banks) == 1 else work / "bank_apo"
        if len(apo_banks) > 1:
            res["apo_average"] = {n: v["sha256"] for n, v in average_bank(apo_banks, APO_FILES, banks["apo"], "apo").items()}
        # orientation field, once per orient retrain
        ori_banks = []
        for i, om in enumerate(orient_members):
            must(stream([py, HERE / "orient_infer.py", "--train-py", ds / "kaggle/fasc_orient_v1/train.py", "--ckpt-dir",
                         om["ckpt_dir"], "--images", maps_in, "--out", work / f"orient{i}"], env=envd, cwd=work, tag=f"orient{i} "),
                 f"orientation inference (retrain {om['name']})")
            ori_banks.append(work / f"orient{i}" / "maskbank")
        banks["orient"] = ori_banks[0] if len(ori_banks) == 1 else work / "bank_orient"
        if len(ori_banks) > 1:
            res["orient_average"] = {n: v["sha256"] for n, v in average_bank(ori_banks, ORIENT_FILES, banks["orient"], "orient").items()}
        res["map_hashes"] = {n: content_hash(b / n) for b, ns in ((banks["fasc"], FASC_FILES), (banks["apo"], APO_FILES),
                                                                   (banks["orient"], ORIENT_FILES)) for n in ns}

    # ---- P3 measure (their code)
    repo = work / "prepo"
    shutil.copytree(ds, repo, ignore=shutil.ignore_patterns("__pycache__", ".git", "kaggle", "tests"))
    mcache = work / "measure" / "cache"
    (mcache / "v4extra").mkdir(parents=True)
    PUB3, PUB4 = ds / "artifacts/candidates_v3/cache", ds / "artifacts/eval_v4/flfix/cache"   # the public solution's published benchmark tables (pubEM)
    if len(refrows):
        rekey(ref / "test__v2.csv", mcache / "test__v2.csv", sha_to_staged, keep=set(refrows["sha256"]))
        rekey(ref / "v4extra/test__v2.csv", mcache / "v4extra/test__v2.csv", sha_to_staged, cols=("image_id",), keep=set(refrows["sha256"]))
    env = dict(os.environ, UMUD_REPO=str(repo), UMUD_N_TEST=str(len(smap)), PYTHONUNBUFFERED="1", MPLBACKEND="Agg",
               PYTHONIOENCODING="utf-8")
    base = ["--set", f"paths.test_images={stg}", "--set", f"paths.test_layout={work / 'test_layout.csv'}",
            "--set", f"paths.muscle_table={muscle}", "--set", "reference.file=null", "--set", "reference.sha256=null",
            "--set", "reference.expect=null"]
    bank_sets = []
    if len(new):
        bank_sets = ["--set", f"maps.sources.apo_primary.bank={banks['apo']}", "--set", f"maps.sources.fasc_fragments.bank={banks['fasc']}",
                     "--set", f"maps.sources.fasc_field.bank={banks['orient']}"]
    cli = [py, HERE / "umud_cli.py", repo / "src", "--config", repo / "configs/final_A.yaml"]
    if len(new):
        must(stream([*cli, "--stage", "measure", "--full", "--datasets", "test", "--out", work / "measure",
                     *base, *bank_sets],      # paths.v3_cache / v4_cache stay at the public solution's published tables: static / vl / dynamic are copied from them
                    env=env, cwd=repo, tag="measure "), "measure")
    else:
        for n in ("static", "vl", "dynamic"):
            shutil.copy2(PUB3 / f"{n}__v2.csv", mcache / f"{n}__v2.csv")
            shutil.copy2(PUB4 / f"{n}__v2.csv", mcache / f"v4extra/{n}__v2.csv")

    # ---- P4 build
    rater = ["--set", "rater_style.mode=frozen"] if mode == "frozen" else ["--set", "rater_style.reestimate_tol=1000.0"]
    must(stream([*cli, "--stage", "build", "--out", work / "build", *base, "--set", f"paths.v3_cache={mcache}",
                 "--set", f"paths.v4_cache={mcache / 'v4extra'}", *rater], env=env, cwd=repo, tag="build "), "build")
    final = work / "build" / "final_A.csv"
    shutil.copy2(final, out / "final_staged.csv")
    rep = json.loads((work / "build" / "final_A_report.json").read_text())
    res["rater_style_reestimated_key_present"] = "rater_style_reestimated" in rep
    res["final_staged_sha256"] = sha_file(out / "final_staged.csv")

    # ---- P5 rows back to the input names (new rows only)
    keep_staged = set(new["staged_name"])
    m_new = new.set_index("staged_name")["orig_name"].to_dict()
    raw = final.read_bytes()
    nl = b"\r\n" if b"\r\n" in raw else b"\n"
    lines = raw.split(nl)
    body = [x for x in lines[1:] if x]
    rows = sorted((m_new[x.split(b",", 1)[0].decode()], x.split(b",", 1)[1]) for x in body if x.split(b",", 1)[0].decode() in keep_staged)
    def _finite(rest: bytes) -> bool:     # pa, fl, mt all finite numbers
        try:
            v = [float(t) for t in rest.split(b",")]
        except ValueError:
            return False
        return len(v) == 3 and all(np.isfinite(v))
    bad = [a for a, b in rows if not _finite(b)]
    rows = [(a, b) for a, b in rows if _finite(b)]    # a non-finite row is no row: that image takes the declared fallback in the blend
    (out / "partner_rows_input_names.csv").write_bytes(nl.join([lines[0]] + [si.csv_field(a).encode() + b"," + b for a, b in rows]) + nl)
    res["n_rows_out"] = len(rows)
    res["nonfinite_rows_dropped"] = bad
    res["fallback_rows"] = res["stage"]["skipped"]
    res["elapsed_s"] = round(time.time() - t0)
    df = pd.read_csv(final).set_index("image_id")
    if gates:
        res["gates"] = run_gates(gates, cfg, work, smap, df, ref, ref_names, res)
    (out / "result.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    log("done", json.dumps({k: v for k, v in res.items() if k in ("n_staged", "n_new_to_measure", "n_rows_out", "elapsed_s")}))
    return res


# ------------------------------------------------------------------------------------------------ gates
def npz_compare(a: Path, b: Path, key_map: dict[str, str]) -> dict:
    """Compare maps a (chain, staged keys) with b (reference, published keys); key_map: staged key -> reference key."""
    n = same = 0
    mx, sm = 0, 0.0
    with np.load(a, allow_pickle=False) as za, np.load(b, allow_pickle=False) as zb:
        for ka, kb in key_map.items():
            if ka not in za.files or kb not in zb.files:
                continue
            x, y = za[ka].astype(np.int16), zb[kb].astype(np.int16)
            n += 1
            if x.shape != y.shape:
                continue
            d = np.abs(x - y)
            same += int((d == 0).all())
            mx = max(mx, int(d.max()))
            sm += float(d.mean())
    return dict(keys=n, identical=same, max_abs=mx, mean_abs=round(sm / max(n, 1), 6))


def run_gates(kind: str, cfg: dict, work: Path, smap: pd.DataFrame, df: pd.DataFrame, ref: Path, ref_names: dict, res: dict) -> dict:
    g: dict = {}
    smap = smap.copy()
    if kind == "T1":
        stem_map = {Path(r.staged_name).stem: Path(r.orig_name).stem for r in smap.itertuples()}
        rm = cfg.get("reference_maps")
        if rm:
            def cmp(chain_file, ref_file):
                return npz_compare(chain_file, Path(ref_file), stem_map)
            g["G1_fasc_average"] = {n: cmp(work / "bank_fasc" / n, Path(rm["fasc_average"]) / n) for n in FASC_FILES}
            abank = work / "bank_apo" if (work / "bank_apo").exists() else work / "apo_work0" / "maskbank"
            obank = work / "bank_orient" if (work / "bank_orient").exists() else work / "orient0" / "maskbank"
            g["G1_apo_fix"] = {n: cmp(abank / n, Path(rm["apo_fix"]) / n) for n in APO_FILES}
            g["G1_orient"] = {n: cmp(obank / n, Path(rm["orient"]) / n) for n in ORIENT_FILES}
            for i, am in enumerate(cfg.get("apo_members") or []):       # per retrain, against the same-stack CPU reference
                if am["name"] in (rm.get("apo_fix_members") or {}):
                    g[f"G1_apo_fix_{am['name']}"] = {n: cmp(work / f"apo_work{i}" / "maskbank" / n, Path(rm["apo_fix_members"][am["name"]]) / n) for n in APO_FILES}
            for i, om in enumerate(cfg.get("orient_members") or []):
                if om["name"] in (rm.get("orient_members") or {}):
                    g[f"G1_orient_{om['name']}"] = {n: cmp(work / f"orient{i}" / "maskbank" / n, Path(rm["orient_members"][om["name"]]) / n) for n in ORIENT_FILES}
            for i, ck in enumerate(cfg["fasc_checkpoints"]):
                if ck.get("member") is not None:
                    g[f"G1_member_{ck['member']}"] = {n: cmp(work / f"mb_k{i}" / n, Path(rm["fasc_member_dir"]) / f"s{ck['member']}" / n) for n in FASC_FILES}
        # G2 cache vs shipped cache (the k5 measure output) by content key
        s2sha = dict(zip(smap["staged_name"], smap["sha256"]))
        got = pd.read_csv(work / "measure/cache/test__v2.csv")
        got["image_id"] = got["image_id"].map(s2sha)
        want = pd.read_csv(ref / "test__v2.csv").set_index("image_id")
        got = got.set_index("image_id").reindex(want.index)
        num = [c for c in want.columns if pd.api.types.is_numeric_dtype(want[c]) and c in got and c not in ("clip",)]
        d = (got[num].astype(float) - want[num].astype(float)).abs()
        g["G2_cache"] = dict(rows=len(want), max_abs=float(np.nanmax(d.to_numpy())),
                             rows_over_1e9=int((d.fillna(0) > 1e-9).any(axis=1).sum()),
                             nan_mismatch=int((got[num].isna() ^ want[num].isna()).to_numpy().sum()))
        # G3 final csv vs the references, published names. Primary: the same pick built with the OCR-only muscle table
        # (reference_<mode>_ocronly.csv, made by `make-ocr-reference` from the stored caches of the pick); secondary: the pick
        # with the published table (block rule rows included), band written beforehand: mean su <= 3e-4.
        s2pub = {r.staged_name: ref_names[r.sha256] for r in smap.itertuples() if r.sha256 in ref_names}
        f = df.copy()
        f.index = f.index.map(s2pub)
        f = f.sort_index()
        raw = (work / "build/final_A.csv").read_bytes()
        body = {x.split(b",", 1)[0].decode(): x.split(b",", 1)[1] for x in raw.split(_nl(raw))[1:] if x}

        def g3(name: str) -> dict:
            rp = ref / name
            r = pd.read_csv(rp).set_index("image_id").sort_index()
            dd = (f - r.reindex(f.index)).abs()
            o = dict(file=name, rows=len(f), mean_su=float((dd.to_numpy() / TAU).mean(1).mean()),
                     max_abs={c: float(dd[c].max()) for c in dd}, rows_differ=int((dd > 0).any(axis=1).sum()))
            nl = _nl(rp.read_bytes())
            pub = nl.join([b"image_id,pa_deg,fl_mm,mt_mm"] + [s2pub[k].encode() + b"," + body[k] for k in sorted(s2pub, key=lambda k: s2pub[k])]) + nl
            o["byte_identical"] = hashlib.sha256(pub).hexdigest() == sha_file(rp)
            return o

        m_ = res["mode"]
        p = g3(f"reference_{m_}_ocronly.csv")
        p["pass"] = bool(p["byte_identical"] or (p["mean_su"] <= 1e-6 and p["max_abs"]["pa_deg"] == 0 and p["max_abs"]["fl_mm"] <= 2e-4
                                                 and p["max_abs"]["mt_mm"] == 0 and p["rows_differ"] <= 0.05 * len(f)))
        g["G3_final_vs_ocronly_reference"] = p
        q = g3(f"reference_{m_}.csv")
        q["pass"] = bool(q["mean_su"] <= 3e-4)
        g["G3b_final_vs_pick_published_table"] = q
        # OCR rows equal to the shipped table (only meaningful when OCR ran on the reference images)
        m = pd.read_csv(work / "muscle.csv", keep_default_na=False)
        m["image_id"] = m["image_id"].map(s2sha)
        mr = pd.read_csv(ref / "muscle_ref.csv", keep_default_na=False).set_index("image_id")
        m = m.set_index("image_id").reindex(mr.index)
        okm = mr["method"].astype(str).str.startswith("ocr")
        g["G_ocr"] = dict(ocr_rows_ref=int(okm.sum()), same_muscle=int((m.loc[okm, "muscle"] == mr.loc[okm, "muscle"]).sum()))
        g["verdict"] = verdict_t1(g)
    elif kind == "T3":
        pb = {c: bool(np.isfinite(df[c]).all() and (df[c] >= BOUNDS[c][0]).all() and (df[c] <= BOUNDS[c][1]).all()) for c in df}
        g["finite_in_bounds"] = pb
        refrows = smap[smap["sha256"].isin(ref_names)]
        if len(refrows):
            r = pd.read_csv(ref / f"reference_{res['mode']}.csv").set_index("image_id")
            s2pub = {x.staged_name: ref_names[x.sha256] for x in refrows.itertuples()}
            f = df.loc[list(s2pub)].copy()
            f.index = f.index.map(s2pub)
            dd = (f - r.reindex(f.index)).abs().to_numpy() / TAU
            g["reference_rows_vs_pick"] = dict(rows=len(f), mean_su=float(dd.mean(1).mean()), band=0.01, pass_=bool(dd.mean(1).mean() <= 0.01))
        g["n_rows_new"] = res["n_rows_out"]
    return g


def verdict_t1(g: dict) -> dict:
    """Preregistered pass rules of the T1 gates (AUDIT_chain_REQUEST.md section 4); written before any run."""
    v: dict = {}
    def level(d):          # EXACT: every key identical; NEAR: mean abs diff <= 1 grey level; else FAIL
        ds = list(d.values())
        if all(x["keys"] > 0 and x["identical"] == x["keys"] for x in ds):
            return "EXACT"
        return "NEAR" if all(x["keys"] > 0 and x["mean_abs"] <= 1.0 for x in ds) else "FAIL"
    for k in [k for k in g if k.startswith("G1_")]:
        v[k] = level(g[k])
    for k in [k for k in g if k.startswith("G1_apo_fix")]:    # CPU path of the same code, same-stack CPU reference: must be exact
        v[k] = "EXACT" if v[k] == "EXACT" else "FAIL"
    v["G1"] = "PASS" if v and all(x in ("EXACT", "NEAR") for x in v.values()) else ("NOT_RUN" if not v else "FAIL")
    v["G2"] = "PASS" if g["G2_cache"]["max_abs"] <= 1e-5 and g["G2_cache"]["nan_mismatch"] == 0 else "FAIL"
    v["G3"] = "PASS" if g["G3_final_vs_ocronly_reference"]["pass"] else "FAIL"
    v["G3b"] = "PASS" if g["G3b_final_vs_pick_published_table"]["pass"] else "FAIL"
    v["G_ocr"] = "PASS" if g["G_ocr"]["same_muscle"] == g["G_ocr"]["ocr_rows_ref"] else "FAIL"
    return v


# ------------------------------------------------------------------------------------------------ helpers
def pick_train(comp_root: Path, partner_src: str, n: int, out: Path, only: str = "all") -> dict:
    """only = all (round robin over every group found), allowed (only the scanner groups of the public solution's config: the chain gives
    these a row) or unknown (only images of a layout outside those groups: the chain skips them, `unknown_group`)."""
    cand = sorted(p for p in comp_root.rglob("apo_images_new_model_v1") if p.is_dir())
    if not cand:
        raise SystemExit("REFUSED: apo_images_new_model_v1 not found")
    ok, skipped = si.scan(cand[0], partner_src)
    by: dict[str, list] = {}
    allowed = set(__import__("yaml").safe_load((Path(partner_src).parent / "configs/C18.yaml").read_text())["groups"]["all"])
    for it in sorted(ok, key=lambda i: i["sha256"]):
        if only == "allowed" and it["group"] not in allowed:
            continue
        if only == "unknown" and it["group"] in allowed:
            continue
        by.setdefault(it["group"], []).append(it)
    chosen, k = [], 0
    while len(chosen) < n and any(by.values()):          # round robin over groups, smallest sha256 first
        for g in sorted(by):
            if by[g] and len(chosen) < n:
                chosen.append(by[g].pop(0))
    link_dir([c["path"] for c in chosen], out)
    return dict(n=len(chosen), groups={g: sum(1 for c in chosen if c["group"] == g) for g in sorted({c["group"] for c in chosen})})


def make_ocr_reference(run_out: Path, refcache: Path, mode: str) -> str:
    """Write reference_<mode>_ocronly.csv into the refcache from a finished run on the 309 images with n_new = 0 (their build
    on the stored caches of the pick and the OCR-only muscle table), in published names, CRLF like the pick files."""
    smap = pd.read_csv(run_out / "work/stage_stage_map.csv")
    names = pd.read_csv(refcache / "ref_names.csv").set_index("sha256")["published_name"].to_dict()
    s2pub = {r.staged_name: names[r.sha256] for r in smap.itertuples()}
    raw = (run_out / "work/build/final_A.csv").read_bytes()
    nl = _nl(raw)
    body = {x.split(b",", 1)[0].decode(): x.split(b",", 1)[1] for x in raw.split(nl)[1:] if x}
    out = nl.join([b"image_id,pa_deg,fl_mm,mt_mm"] + [s2pub[k].encode() + b"," + body[k] for k in sorted(s2pub, key=lambda k: s2pub[k])]) + nl
    p = refcache / f"reference_{mode}_ocronly.csv"
    p.write_bytes(out)
    mp = refcache / "MANIFEST.json"                       # the manifest lists this file too (refreshed here)
    man = json.loads(mp.read_text(encoding="utf-8"))
    man["files"][p.name] = sha_file(p)
    mp.write_text(json.dumps(man, indent=1), encoding="utf-8", newline="\n")
    return sha_file(p)


def compare(a: Path, b: Path) -> dict:
    ra, rb = json.loads((a / "result.json").read_text()), json.loads((b / "result.json").read_text())
    return dict(final_staged_identical=sha_file(a / "final_staged.csv") == sha_file(b / "final_staged.csv"),
                map_content_identical={k: ra.get("map_hashes", {}).get(k) == rb.get("map_hashes", {}).get(k) for k in ra.get("map_hashes", {})},
                staged_name_to_sha_identical=sha_file(a / "work/stage_stage_map.csv") != "" and
                pd.read_csv(a / "work/stage_stage_map.csv")[["staged_name", "sha256"]].equals(pd.read_csv(b / "work/stage_stage_map.csv")[["staged_name", "sha256"]]))


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run"); r.add_argument("--config", required=True); r.add_argument("--images", required=True)
    r.add_argument("--out", required=True); r.add_argument("--tag", default="run"); r.add_argument("--gates", choices=["T1", "T3"])
    r.add_argument("--context", choices=["reference", "folder"], default=None)
    p = sub.add_parser("pick-train"); p.add_argument("--comp-root", required=True); p.add_argument("--partner-src", required=True)
    p.add_argument("--n", type=int, default=60); p.add_argument("--out", required=True)
    p.add_argument("--only", choices=["all", "allowed", "unknown"], default="all")
    o = sub.add_parser("make-ocr-reference"); o.add_argument("--run", required=True); o.add_argument("--refcache", required=True)
    o.add_argument("--mode", default="frozen")
    c = sub.add_parser("compare"); c.add_argument("--a", required=True); c.add_argument("--b", required=True)
    a = ap.parse_args()
    if a.cmd == "run":
        cfg = resolve_config_paths(json.loads(Path(a.config).read_text()), Path(a.config).resolve().parent)
        run(cfg, Path(a.images), Path(a.out), a.tag, a.gates, a.context or cfg.get("context", "reference"))
    elif a.cmd == "pick-train":
        print(json.dumps(pick_train(Path(a.comp_root), a.partner_src, a.n, Path(a.out), a.only)))
    elif a.cmd == "make-ocr-reference":
        print(make_ocr_reference(Path(a.run), Path(a.refcache), a.mode))
    else:
        print(json.dumps(compare(Path(a.a), Path(a.b)), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
