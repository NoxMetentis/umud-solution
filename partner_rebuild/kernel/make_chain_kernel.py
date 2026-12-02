#!/usr/bin/env python
"""Generate the private Kaggle kernels of the partner chain and the private code dataset staging folder
(GPL-3.0-only, own code). Nothing is pushed or uploaded by this script.

  python make_chain_kernel.py --refcache DIR --out DIR [--h1-mixed PACKAGE_DIR] [--cpu-linux PACKAGE_DIR]

Writes  OUT/umud-chain-proof/{run.py,kernel-metadata.json}   (GPU kernel: chain proof T1-T3 for the final pick; every adapter file pinned by sha256)
        OUT/umud-chain-h1/...                                 (GPU kernel E5b, with --h1-mixed: blend_public.py on a mixed folder with the real chain)
        OUT/umud-cpu-linux-check/...                          (CPU kernel, with --cpu-linux: the Linux check of the final package, no GPU)
        OUT/umud-chain-code-v1/                               (private dataset: adapter/*.py + refcache/ + pins/, no images, no labels)
        OUT/PINS.json                                         (sha256 of every file above, for AUDIT_final_REQUEST.md)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
ADAPTER = HERE.parent / "adapter"
PARAMS = HERE.parents[1] / "code" / "final" / "params"
USER = "avasgaire"
PARTNER_DS = "shivateja005/umud-solution-code-and-measurements"
COMP = "umud-challenge-muscle-architecture-in-ultrasound-data"
CODE_DS = f"{USER}/umud-chain-code-v1"
PKG_DS = f"{USER}/umud-winner-package-v1"     # the final package dataset version is attached to the E5b and CPU kernels
WEIGHTS_DS = f"{USER}/umud-final-weights-v1"  # our painter weights (private dataset), for our half on new images in E5b
FILES = ["stage_images.py", "umud_cli.py", "maps_stage.py", "orient_infer.py", "muscle_table.py", "run_chain.py", "make_refcache.py"]

# the final partner-rebuild pick (STATUS 2026-11-30T16:40:50Z): fasc k5 + apo avg(s0,s1) + orient avg(s0,s1,s2), frozen offsets, pubEM.
PICK = dict(
    name="k5ao", mode="frozen", error_model="pubEM",
    origin="fasc k5 {1042,50,54,60,42} + apo avg(s0,s1) + orient avg(s0,s1,s2), frozen offsets, error model fitted on the partner's published benchmark tables",
    members=[  # (member key, sha256 of the fascicle checkpoint file)
        (1042, "902db14bccd21057e9cfe57feb510b47df4a495c43ebef5fc539e3c540b2206c"),
        (50, "50a6456e749a3639fa90add547d37dd42d99422c7ce7472a96e110f4f6e974f0"),
        (54, "9ff2421d1ae6a6f2ec6baa4a7fd1b56c5cf00f973ab38deab326d70c778833fc"),
        (60, "afd9195c999e7f6a048886d6df33a9e2b52616644c84964f57bc220a72b3592a"),
        (42, "e21cc055b3530a3b882959cb38cab686f1b96f2e01f79c3935e53c613554c23c"),
    ],
    # apo / orient retrains: (name, kernel that holds the checkpoints, {file name: sha256})
    apo=[
        ("s0", "umud-partner-apo-v2", {"apo_v2_fold0.pt": "ddeb9de27b0b57ff1b717b38f4daf6de23aec0caca03ab62f0077e24cc2a8afc", "apo_v2_fold1.pt": "935f50a27efe59e088876a62d614a86e1f77f1b024c3933030c26fb5fc6eb848", "apo_v2_fold2.pt": "04efcce6b0848e29bb0b6533e039163e54b929cf29532cd3f9904e7266ca0eb0", "apo_v2_fold3.pt": "f9185cb9f4d715ecbec85e70be71b389802d0a7728f10a05397ed8efc3a457da", "apo_v2_fold4.pt": "7f1d92ad15fd61906487539d1f3e7ece66510632fc80c4a47eefab219f2cf90c"}),
        ("s1", "umud-partner-apo-v2-s1", {"apo_v2_fold0.pt": "8521df96bcb7fa802407fd692c5af01f9d7982b6eee0096a37b7ebf9ea05bfe7", "apo_v2_fold1.pt": "443ad7990940558fd62e920665bd314edfbe599a0ea3112aedf396d1986249e4", "apo_v2_fold2.pt": "1df4b2106ff177272cc4fc9888e87978bbd22304423ed79e33d18507efc25495", "apo_v2_fold3.pt": "89955fb0ea5611494ea888b568d888af1450375348f47c25fb4e26f4e5ace281", "apo_v2_fold4.pt": "348fdfccb6cc378dfa51708af3698f0e2bc350fcd2a99f24eab35c60b0e5c47e"}),
    ],
    orient=[
        ("s0", "umud-partner-fasc-orient-v1", {"fold0.pt": "8fcae14ce3942ef3f38b48e47d87c91bda6f1eecab6d0e50125c0bb15a3f887c", "fold1.pt": "d0b603171b8fc03b15b5b5f3b9752e8a8f76a6670223ddad50ac2725c920e78f", "fold2.pt": "5ad8b91366f542e6983cf3799912405de82fbf244e9b0d89f81b14117be5adb0", "fold3.pt": "7d30b4f04e1f5ce1475cd24220b612eb1338324ec3c1634221854224a32643c8", "fold4.pt": "d68e91763c1f28df5764331ae16a85a5008deae79ecc8196a79e24df0095f709"}),
        ("s1", "umud-partner-fasc-orient-v1-s1", {"fold0.pt": "934eb417bac32f94e027ae58b66df072abc4d6846405a4f2f416a6993037ec8a", "fold1.pt": "47190bb58b1f1bf4f9aaee3ad51c064bdfd369e61c5e160f48e272f160eb4868", "fold2.pt": "8cdb77ea2111a08cc6a1b26485d209c172d57e5b5176cb310ddab40497eb1aae", "fold3.pt": "dd73a26e6f56a84eb52857dc2e1794139f1f6f1b4562d5f333fb6978d5e966df", "fold4.pt": "8eaa33f2ae432b60e402fa4f82412a1756c674d3033087956054b35571d58527"}),
        ("s2", "umud-partner-fasc-orient-v1-s2", {"fold0.pt": "312cb9cf509adce037ad9a14e33eae9843a9cf6c20bc5366131f9a8c2aeb7929", "fold1.pt": "32ad796c1d04cf3e9cecc3dad498630f0040567627eb70df6e4ddd9e566b710f", "fold2.pt": "267777fc8e6ef0fada6cc992128a42db5a02f431422e09bc803fa15c1d846811", "fold3.pt": "d98dcdc4d7aecabd7bbb750ada8135b422f4cc4db8041a53e372dab922127f30", "fold4.pt": "16e722114985eb1955625d6d52cd605b65e7459395f96d8a15db8b878418e528"}),
    ],
    fasc_avg_dir="k5",
    reference_kernel="umud-partner-kallao",     # maps/k5, maps/s<member>, ao/orient_o012: GPU-made reference maps of the pick (kallao run 1c4ffc04)
)
KERNEL_SOURCES = sorted({k for _, k, _ in PICK["apo"]} | {k for _, k, _ in PICK["orient"]} | {PICK["reference_kernel"]})
DATASET_SOURCES = [PARTNER_DS, CODE_DS, f"{USER}/umud-partner-fasc-unetpp-384-vast-s42",
                   f"{USER}/umud-vast-pu384dp-real-2611271653", f"{USER}/umud-vast-pu384-real-2611290655"]

RUN = r'''# Chain proof kernel (generated by submission_package/partner_rebuild/kernel/make_chain_kernel.py). Private. GPL-3.0-only.
# Runs the partner chain (stage, OCR muscle table, fasc U-Net++ k-average, apo fix per retrain + average, orientation per retrain +
# average, measure with the partner's published benchmark tables (pubEM), build) from raw images with our retrained weights and
# checks gates G1-G3 on the 309 test images (T1), renamed+shuffled copy (T2) and 60 training images (T3). Before T1 it makes the
# apo-fix REFERENCE on this same Kaggle CPU stack (their script, original test folder, per retrain, then the average). Prints counts, hashes and gate verdicts only; no image, label or per-image value is printed or
# written to /kaggle/working (maps stay in /tmp).
import sys, time
print("BOOT " + time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + " umud-chain-proof", flush=True)
import hashlib, json, os, random, shutil, subprocess, threading
from pathlib import Path

T0 = time.time()
ST = {"stage": "setup", "n": 0, "last": ""}
PINS = __PINS__
PICK = __PICK__
COMP = "__COMP__"
WORK = Path("/kaggle/working")
TMP = Path("/tmp/chain")


def hb():
    while True:
        time.sleep(60)
        print(f"HEARTBEAT stage={ST['stage']} lines={ST['n']} elapsed={time.time() - T0:.0f}s last={ST['last'][:140]!r}", flush=True)


threading.Thread(target=hb, daemon=True).start()


def sha(p, chunk=1 << 22):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def P(*a):
    print(f"[chain-kernel {time.time() - T0:7.0f}s]", *a, flush=True)


def sh(cmd, tag, env=None):
    ST["stage"] = tag
    p = subprocess.Popen([str(c) for c in cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                         env=env if env is not None else dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8"))
    for line in p.stdout:
        ST["n"] += 1
        ST["last"] = line.strip()
        print(line, end="", flush=True)
    return p.wait()


inp = Path("/kaggle/input")
# ---- code dataset, pinned
code = next(iter(sorted(p for pat in ("*/adapter/run_chain.py", "*/*/adapter/run_chain.py", "*/*/*/adapter/run_chain.py") for p in inp.glob(pat))), None)
if code is None:
    raise SystemExit("REFUSED: code dataset (adapter/) not found")
adapter = code.parent
for name, h in PINS["adapter"].items():
    if sha(adapter / name) != h:
        raise SystemExit(f"REFUSED: {name} differs from the audited pin")
refcache = adapter.parent / "refcache"
for name, h in PINS["refcache"].items():
    if sha(refcache / name) != h:
        raise SystemExit(f"REFUSED: refcache/{name} differs from the audited pin")
pins_json = adapter.parent / "pins" / "partner_pins.json"
if sha(pins_json) != PINS["partner_pins_json"]:
    raise SystemExit("REFUSED: pins/partner_pins.json differs from the audited pin")
partner = next(p.parents[1] for pat in ("*/configs/final_A.yaml", "*/*/configs/final_A.yaml", "*/*/*/configs/final_A.yaml") for p in sorted(inp.glob(pat)))
comp = next(p for p in (inp / "competitions" / COMP, inp / COMP) if p.exists())
test_dir = sorted(comp.rglob("test_set_v2"))[0]
P("code", adapter, "| partner", partner, "| test dir found, files:", len(list(test_dir.iterdir())))

# ---- retrained weights, found by name and checked by sha256
by_name = {}
for f in inp.rglob("partner_run.json"):
    try:
        by_name[json.loads(f.read_text())["name"]] = f.parent
    except Exception:
        pass
cands = {}
for f in inp.rglob("fasc_unetpp_r34_384.pt"):
    cands[sha(f)] = f
ck = []
for member, h in PICK["members"]:
    if h not in cands:
        raise SystemExit(f"REFUSED: checkpoint of member {member} ({h[:8]}) not found")
    ck.append(dict(member=member, file=str(cands[h]), sha256=h))
apo_members, orient_members = [], []
for name, kern, hs in PICK["apo"]:
    d = by_name[kern] / "apo_v2" / "ckpt"
    apo_members.append(dict(name=name, ckpt_dir=str(d), folds_csv=str(by_name[kern] / "apo_v2" / "folds.csv"), sha256=hs))
for name, kern, hs in PICK["orient"]:
    orient_members.append(dict(name=name, ckpt_dir=str(by_name[kern] / "checkpoints"), sha256=hs))
for m in apo_members + orient_members:           # the chain checks these again; fail here, before any GPU time is spent
    for n, h in m["sha256"].items():
        if sha(Path(m["ckpt_dir"]) / n) != h:
            raise SystemExit(f"REFUSED: {m['ckpt_dir']}/{n} differs from the pinned sha256")
TMP = Path("/tmp/chain")
TMP.mkdir(parents=True, exist_ok=True)

# ---- apo-fix REFERENCE on this same CPU stack: their script (patched only to read paths from the environment), original test folder
# and original names, once per retrain, then the audited average. The chain's own run (staged names) is compared with it in gate G1.
APO_REF = __APO_REF__
ref_apo_members, ref_maps = {}, None
if APO_REF:
    fixsrc = partner / "kaggle" / "apo_v2_fix" / "test" / "infer_fix_test.py"
    fixpy = TMP / "apo_ref" / "infer_fix_test_ref.py"
    fixpy.parent.mkdir(parents=True, exist_ok=True)
    if sh([sys.executable, adapter / "maps_stage.py", "patch-apo-fix", "--src", fixsrc, "--out", fixpy], "apo-ref-patch") != 0:
        raise SystemExit("REFUSED: could not patch their apo fix script")
    for am in apo_members:
        d = TMP / "apo_ref" / am["name"]
        (d / "in").mkdir(parents=True)
        for f in [*sorted(Path(am["ckpt_dir"]).glob("apo_v2_fold[0-4].pt")), Path(am["folds_csv"])]:
            os.symlink(f.resolve(), d / "in" / f.name)
        (d / "work").mkdir()
        env = {k: v for k, v in os.environ.items() if k != "UMUD_TEST_DIR"}
        env.update(UMUD_INPUT_ROOT=str(d / "in"), UMUD_WORK=str(d / "work"), UMUD_COMP_ROOT=str(comp), CUDA_VISIBLE_DEVICES="",
                   PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
        rc0 = sh([sys.executable, "-u", fixpy], "apo-ref-" + am["name"], env=env)
        if rc0 != 0 or not (d / "work" / "maskbank" / "test__apo_v2fix_band.npz").exists():
            raise SystemExit(f"REFUSED: apo-fix reference for {am['name']} failed (rc {rc0})")
        ref_apo_members[am["name"]] = str(d / "work" / "maskbank")
    avg_ref = TMP / "apo_ref" / "avg"
    avg_ref.mkdir()
    for n in ("test__apo_v2fix_band.npz", "test__apo_v2fix_upper.npz", "test__apo_v2fix_lower.npz"):
        if sh([sys.executable, adapter / "maps_stage.py", "avg", "--in", *[Path(v) / n for v in ref_apo_members.values()], "--out", avg_ref / n], "apo-ref-avg") != 0:
            raise SystemExit("REFUSED: apo reference average failed")
    P("apo-fix reference made on this stack:", {k: v for k, v in ref_apo_members.items()}, "average", avg_ref)

    kal = sorted(inp.rglob("maps/" + PICK["fasc_avg_dir"] + "/test__ours_fasc384.npz"))
    ref_maps = None
    if kal:
        root = kal[0].parents[1]
        kroot = root.parent
        ref_maps = dict(fasc_average=str(root / PICK["fasc_avg_dir"]), fasc_member_dir=str(root), apo_fix=str(avg_ref),
                        apo_fix_members=ref_apo_members, orient=str(kroot / "ao" / "orient_o012"),
                        orient_members={name: str(by_name[kern] / "maskbank") for name, kern, _ in PICK["orient"]})
    P("reference maps for G1:", "found" if ref_maps else "NOT FOUND (G1 will be NOT_RUN)")
cfg = dict(partner_repo=str(partner), refcache=str(refcache), ref_images_dir=str(test_dir), comp_root=str(comp), partner_pins=str(pins_json),
           rater_style_mode=PICK["mode"], context="reference", fasc_checkpoints=ck, apo_members=apo_members, orient_members=orient_members,
           reference_maps=ref_maps)
cfgp = TMP / "chain.json"
cfgp.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
RC = [sys.executable, "-u", adapter / "run_chain.py"]
res = dict(pick=PICK["name"], mode=PICK["mode"], error_model=PICK["error_model"], adapter_pins=PINS["adapter"], refcache_pins=PINS["refcache"],
           apo_ref_members=ref_apo_members)


def rc_run(tag, images, context, gates):
    rc = sh([*RC, "run", "--config", cfgp, "--images", images, "--out", TMP / tag, "--tag", tag, "--context", context,
             *(["--gates", gates] if gates else [])], tag)
    r = json.loads((TMP / tag / "result.json").read_text()) if (TMP / tag / "result.json").exists() else {}
    res[tag] = dict(rc=rc, **{k: r.get(k) for k in ("n_staged", "n_new_to_measure", "n_rows_out", "elapsed_s", "final_staged_sha256",
                                                    "rater_style_reestimated_key_present", "gates", "fallback_rows")})
    out = WORK / tag
    out.mkdir(parents=True, exist_ok=True)
    for n in ("result.json", "final_staged.csv", "partner_rows_input_names.csv"):
        if (TMP / tag / n).exists():
            shutil.copy2(TMP / tag / n, out / n)
    (WORK / "results.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    P(tag, "rc", rc, json.dumps({k: v for k, v in res[tag].items() if k != "gates"}, default=str)[:600])
    if "gates" in res[tag] and res[tag]["gates"]:
        P(tag, "gate verdicts", json.dumps(res[tag]["gates"].get("verdict", res[tag]["gates"].get("finite_in_bounds"))))
    return rc


# ---- T1: the 309 test images, original names, folder alone (every image gets maps and measurements)
rc_run("T1", str(test_dir), "folder", "T1")
# ---- T3: 60 training images in reference context (only these get maps; the 309 reference rows come from the shipped cache)
tr = TMP / "train60"
ST["stage"] = "pick-train"
sh([*RC, "pick-train", "--comp-root", comp, "--partner-src", partner / "src", "--n", "60", "--only", "allowed", "--out", tr], "pick-train")
res["train_set"] = dict(n=len(list(tr.iterdir())) if tr.exists() else 0)
rc_run("T3", str(tr), "reference", "T3")
# ---- T2: the 309 test images renamed (scan_<random>, mixed extension case) and shuffled, folder alone
rn = TMP / "renamed"
rn.mkdir(exist_ok=True)
files = sorted(test_dir.iterdir())
rnd = random.Random(20261130)
rnd.shuffle(files)
for k, f in enumerate(files):
    t = rn / f"scan_{rnd.randrange(10**6):06d}_{k}{f.suffix.upper() if k % 2 else f.suffix.lower()}"
    try:
        os.link(f, t)
    except OSError:
        shutil.copy2(f, t)
rc_run("T2", str(rn), "folder", None)
cmp = subprocess.run([sys.executable, str(adapter / "run_chain.py"), "compare", "--a", str(TMP / "T1"), "--b", str(TMP / "T2")],
                     capture_output=True, text=True)
try:
    res["T2_vs_T1"] = json.loads(cmp.stdout)
except Exception:
    res["T2_vs_T1"] = dict(error=cmp.stdout[-400:] + cmp.stderr[-400:])
t2 = res["T2_vs_T1"]
res["T2_pass"] = bool(t2.get("final_staged_identical") and t2.get("staged_name_to_sha_identical") and
                      all(t2.get("map_content_identical", {"x": False}).values()))
res["elapsed_s"] = round(time.time() - T0)
(WORK / "results.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
P("RESULTS", json.dumps({"T1_verdict": (res["T1"].get("gates") or {}).get("verdict"), "T2_pass": res["T2_pass"],
                         "T3": (res["T3"].get("gates") or {}).get("finite_in_bounds")}, default=str))
P("DONE")
'''

# ---- E5b: blend_public.py on a MIXED folder with the real chain (condition C5 of audit/AUDIT_H1_exactmode.md). Flag --h1-mixed, OFF by default.
RUN_H1_TAIL = r"""
# ======== E5b mixed-folder check (blend_public.py --partner-source auto with the REAL rebuilt chain, our half in two runs) ========
# The 309 test images (renamed + shuffled) are mixed with non-test images (competition TRAINING images, never on a leaderboard):
# N images of the six scanner layouts the partner pipeline accepts, and U images of a layout outside them. Expected:
#   K4   the 309 rows equal K0 of this machine byte for byte; the N extra images are `rebuilt`.
#   K4b  without --new-image-fallback the U unknown-layout images stop the run (REFUSED); with it they are `not_rebuilt` (our row alone).
#   K9   our half from the weights for the new images (two runs: cache for the known images, --weights --frozen-anchors for the new).
# NOT demanded here: --expect-exact (a T4 host can differ by 1e-4 in one value of their build; exactness is the CPU check of the package).
H1 = __H1PINS__
pkg = next(iter(sorted(p for pat in ("*/verify/h1_mixed_folder_check.py", "*/*/verify/h1_mixed_folder_check.py", "*/*/*/verify/h1_mixed_folder_check.py") for p in inp.glob(pat))), None)
if pkg is None:
    raise SystemExit("REFUSED: package dataset (verify/h1_mixed_folder_check.py) not found")
pkg = pkg.parents[1]
if sha(pkg / "SHA256SUMS.txt") != H1["sums_sha256"]:
    raise SystemExit("REFUSED: SHA256SUMS.txt of the package differs from the audited pin")
bad = [r for r, h in (ln.rstrip("\n").split("  ", 1)[::-1] for ln in open(pkg / "SHA256SUMS.txt", encoding="utf-8")) if not (pkg / r).is_file() or sha(pkg / r) != h]
if bad:
    raise SystemExit(f"REFUSED: package files differ from SHA256SUMS.txt: {bad[:5]}")
RC = [sys.executable, "-u", adapter / "run_chain.py"]
tr, tu = TMP / "extra_allowed", TMP / "extra_unknown"
sh([*RC, "pick-train", "--comp-root", comp, "--partner-src", partner / "src", "--n", str(H1["n_extra"]), "--only", "allowed", "--out", tr], "pick-train")
sh([*RC, "pick-train", "--comp-root", comp, "--partner-src", partner / "src", "--n", str(H1["n_unknown"]), "--only", "unknown", "--out", tu], "pick-train-unknown")
wfile = next(iter(sorted(inp.rglob("apo_best.pt"))), None)
extra_args = []
if wfile is not None:
    sh([sys.executable, "-m", "pip", "install", "segmentation-models-pytorch==0.5.0", "timm==1.0.26"], "pip")
    extra_args = ["--weights-dir", wfile.parent]
res = dict(kind="e5b-h1-mixed", pick=PICK["name"], mode=PICK["mode"], sums_sha256=H1["sums_sha256"], adapter_pins=PINS["adapter"], refcache_pins=PINS["refcache"],
           n_extra=len(list(tr.iterdir())) if tr.exists() else 0, n_unknown=len(list(tu.iterdir())) if tu.exists() else 0, weights_found=wfile is not None)
rc = sh([sys.executable, "-u", pkg / "verify" / "h1_mixed_folder_check.py", "--test", test_dir, "--extra", tr, "--n-extra", H1["n_extra"],
         "--extra-unknown", tu, "--n-extra-unknown", H1["n_unknown"], "--pub", partner, "--out", TMP / "h1", "--chain-config", cfgp, *extra_args], "h1-check")
res["rc"] = rc
if (TMP / "h1" / "results.json").exists():
    res["checks"] = json.loads((TMP / "h1" / "results.json").read_text())
    shutil.copy2(TMP / "h1" / "results.json", WORK / "h1_checks.json")
(WORK / "results.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
P("E5b RESULT rc", rc, "checks", len(res.get("checks", {})), "failed", [k for k, v in res.get("checks", {}).items() if isinstance(v, dict) and not v.get("ok")])
P("DONE")
"""

# ---- E5b on the Kaggle CPU image (GPU quota exhausted): the same gates plus K4c / K9b and the fuzz files. Flag --h1-cpu, OFF by default.
RUN_H1CPU_TAIL = r'''
# ======== E5b mixed-folder check on the Kaggle CPU image (umud-chain-h1-cpu): the same gates K0-K9 as the GPU kernel, plus K4c / K9b and the post-gates V1-V7 ========
# GPU stages fall back to CPU: the fascicle stage (their pipeline picks cuda only if available), the aponeurosis fix (CPU by design), the orientation stage
# (UMUD_ORIENT_CPU=1: declared float32 CPU variant of their inference, adapter/orient_infer.py) and our painter (build_final --weights paints on CPU, float32).
# The 309 test images take the published tables, so they do not depend on any of this (K0 / K4 / K9 compare them byte for byte with 802a698b).
# Mixed folder: 309 renamed + 3 plain training images + 3 fuzz files that get a rebuilt row (comma name, unicode name, duplicate content: 2 more chain images)
# + 1 unknown-layout training image + 2 fuzz files that get no partner row (a Siemens image with the scale blanked = ruler status no_scale, a zero-byte file).
H1 = __H1PINS__
SHIM_SRC = __SHIM_SRC__
SHIM_SHA = "__SHIM_SHA__"
os.environ["UMUD_ORIENT_CPU"] = "1"
BUDGET_S = 11.0 * 3600           # Kaggle stops a kernel after 12 h; at 11 h this job writes a partial summary and exits 3
WORKS = WORK


def _guard():
    while True:
        time.sleep(20)
        if time.time() - T0 > BUDGET_S:
            print(f"TIME GUARD: {BUDGET_S:.0f}s reached at stage={ST['stage']}", flush=True)
            try:
                (WORKS / "cpu_summary.json").write_text(json.dumps(dict(state="TIME_GUARD", stage=ST["stage"], elapsed_s=round(time.time() - T0))), encoding="utf-8")
            except Exception:
                pass
            os._exit(3)


threading.Thread(target=_guard, daemon=True).start()
pkg = next(iter(sorted(p for pat in ("*/verify/h1_mixed_folder_check.py", "*/*/verify/h1_mixed_folder_check.py", "*/*/*/verify/h1_mixed_folder_check.py") for p in inp.glob(pat))), None)
if pkg is None:
    raise SystemExit("REFUSED: package dataset (verify/h1_mixed_folder_check.py) not found")
pkg = pkg.parents[1]
if sha(pkg / "SHA256SUMS.txt") != H1["sums_sha256"]:
    raise SystemExit("REFUSED: SHA256SUMS.txt of the package differs from the audited pin")
bad = [r for r, h in (ln.rstrip("\n").split("  ", 1)[::-1] for ln in open(pkg / "SHA256SUMS.txt", encoding="utf-8")) if not (pkg / r).is_file() or sha(pkg / r) != h]
if bad:
    raise SystemExit(f"REFUSED: package files differ from SHA256SUMS.txt: {bad[:5]}")
sh([sys.executable, "-m", "pip", "install", "segmentation-models-pytorch==0.5.0", "timm==1.0.26"], "pip")
import torch
P("torch", torch.__version__, "cuda available", torch.cuda.is_available(), "| python", sys.version.split()[0], "| cpu_count", os.cpu_count(), "| threads", torch.get_num_threads())
_tess = subprocess.run(["tesseract", "--version"], capture_output=True, text=True)
P("tesseract:", ((_tess.stdout or _tess.stderr).splitlines() or ["NOT FOUND"])[0])
if _tess.returncode != 0:
    raise SystemExit("REFUSED: tesseract not available")
# ---- runnable copy of the package whose partner_rebuild/adapter/run_chain.py is a memo shim (identical chain inputs -> the audited chain runs once)
import hashlib as _hl
if _hl.sha256(SHIM_SRC.encode("utf-8")).hexdigest() != SHIM_SHA:
    raise SystemExit("REFUSED: embedded shim differs from its pin")
RUNPKG = TMP / "pkg_run"
shutil.rmtree(RUNPKG, ignore_errors=True)
shutil.copytree(pkg, RUNPKG)
_ad = RUNPKG / "partner_rebuild" / "adapter"
for _n, _h in PINS["adapter"].items():
    if sha(_ad / _n) != _h:
        raise SystemExit(f"REFUSED: the package copy of adapter/{_n} differs from the audited pin")
shutil.move(str(_ad / "run_chain.py"), str(_ad / "run_chain_orig.py"))
(_ad / "run_chain.py").write_text(SHIM_SRC, encoding="utf-8", newline="\n")
CHAIN_CACHE = TMP / "chain_cache"
CHAIN_CACHE.mkdir(parents=True, exist_ok=True)
os.environ["E5B_CHAIN_CACHE"] = str(CHAIN_CACHE)
pkg = RUNPKG
RC = [sys.executable, "-u", adapter / "run_chain.py"]
# ---- extras: a sample of the training folder (the audited pick-train scans every image, 55 min; same command and same rule on an evenly spaced sample)
tr6, tr, fzsrc, tu, fz = TMP / "extra_allowed6", TMP / "extra_allowed", TMP / "fuzz_src", TMP / "extra_unknown", TMP / "fuzz"
pick_root = TMP / "pick_root"
_src = next(p for p in sorted(comp.rglob("apo_images_new_model_v1")) if p.is_dir())
_files = sorted(f for f in _src.iterdir() if f.is_file())
_stride = max(1, len(_files) // int(os.environ.get("E5B_PICK_N", "100")))
(pick_root / "apo_images_new_model_v1").mkdir(parents=True, exist_ok=True)
for _f in _files[::_stride]:
    shutil.copy2(_f, pick_root / "apo_images_new_model_v1" / _f.name)
P("pick sample: every %d-th of %d training images -> %d" % (_stride, len(_files), len(list((pick_root / "apo_images_new_model_v1").iterdir()))))


def _pick(root):
    for d in (tr6, tr, fzsrc, tu, fz):
        shutil.rmtree(d, ignore_errors=True)
    sh([*RC, "pick-train", "--comp-root", root, "--partner-src", partner / "src", "--n", str(H1["n_extra"] + 3), "--only", "allowed", "--out", tr6], "pick-train")
    sh([*RC, "pick-train", "--comp-root", root, "--partner-src", partner / "src", "--n", str(H1["n_unknown"]), "--only", "unknown", "--out", tu], "pick-train-unknown")


_pick(pick_root)
if len(list(tr6.iterdir())) < H1["n_extra"] + 3 or len(list(tu.iterdir())) < H1["n_unknown"]:
    P("the sample is too small (allowed %d, unknown %d); scanning the whole training folder" % (len(list(tr6.iterdir())), len(list(tu.iterdir()))))
    _pick(comp)
tr.mkdir()
fzsrc.mkdir()
for _k, _f in enumerate(sorted(tr6.iterdir())):
    shutil.copy2(_f, (tr if _k < H1["n_extra"] else fzsrc) / _f.name)
rcf = sh([sys.executable, pkg / "verify" / "make_fuzz_extras.py", "--plain", tr, "--src", fzsrc, "--out", fz], "make-fuzz")
if rcf != 0:
    raise SystemExit("REFUSED: could not make the fuzz files")
wfile = next(iter(sorted(inp.rglob("apo_best.pt"))), None)
extra_args = ["--weights-dir", wfile.parent] if wfile is not None else []
res = dict(kind="e5b-h1-cpu", pick=PICK["name"], mode=PICK["mode"], sums_sha256=H1["sums_sha256"], adapter_pins=PINS["adapter"], refcache_pins=PINS["refcache"],
           n_extra=len(list(tr.iterdir())), n_fuzz_src=len(list(fzsrc.iterdir())), n_unknown=len(list(tu.iterdir())), weights_found=wfile is not None,
           torch=torch.__version__, cuda_available=torch.cuda.is_available(), cpu_count=os.cpu_count(), shim_sha256=SHIM_SHA,
           fuzz=json.loads((fz / "fuzz_expect.json").read_text(encoding="utf-8")))
rows_csv = pkg / "partner_rebuild" / "kernel" / "generated" / "umud-chain-code-v1" / "refcache" / "reference_frozen.csv"
rc = sh([sys.executable, "-u", pkg / "verify" / "h1_mixed_folder_check.py", "--test", test_dir, "--extra", tr, "--n-extra", H1["n_extra"],
         "--extra-unknown", tu, "--n-extra-unknown", H1["n_unknown"], "--fuzz", fz, "--pub", partner, "--out", TMP / "h1", "--chain-config", cfgp,
         "--expect-exact", "--rebuilt-rows", rows_csv, *extra_args], "h1-check")
res["rc"] = rc
(WORK / "h1_logs").mkdir(exist_ok=True)
if (TMP / "h1" / "results.json").exists():
    res["checks"] = json.loads((TMP / "h1" / "results.json").read_text())
    shutil.copy2(TMP / "h1" / "results.json", WORK / "h1_checks.json")
(WORK / "results.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
P("E5b-CPU RESULT rc", rc, "checks", len(res.get("checks", {})), "failed", [k for k, v in res.get("checks", {}).items() if isinstance(v, dict) and not v.get("ok")])

# ---- post-gates (preregistered in AUDIT_combined_regen_REQUEST.md)
import csv
_checks = res.get("checks", {})
_failed = [k for k, v in _checks.items() if isinstance(v, dict) and not v.get("ok")]
_stats = json.loads((CHAIN_CACHE / "stats.json").read_text()) if (CHAIN_CACHE / "stats.json").exists() else dict(hits=0, misses=0, calls=[])
_ok_miss = sum(1 for c in _stats["calls"] if c.get("result") == "miss" and c.get("rc") == 0)
_k0, _ref = TMP / "h1" / "K0" / "BLEND50.csv", pkg / "reference_outputs" / "BLEND50_clean.csv"
_k0_exact = _k0.is_file() and sha(_k0) == sha(_ref)
_need = ("K0 ", "K2 ", "K4 ", "K4b ", "K4c ", "K6 ", "K8 ", "K9 ", "K9b ")
_cover = {n: any(k.startswith(n) for k in _checks) for n in _need}
_k4log = (TMP / "h1" / "K4" / "log.txt").read_text(encoding="utf-8", errors="replace") if (TMP / "h1" / "K4" / "log.txt").exists() else ""
VG = [
    ("V1 the check script ran to its end and every K check passed (rc 0, no failed check)", rc == 0 and not _failed and bool(_checks), "rc %s, %d checks, failed %s" % (rc, len(_checks), _failed[:6])),
    ("V2 K0, K2, K4, K4b, K4c, K6, K8, K9 and K9b all ran (none skipped)", all(_cover.values()), _cover),
    ("V3 the 309 published-table rows of K0 equal the submitted file 802a698b byte for byte", _k0_exact, "exact" if _k0_exact else "K0 differs from the reference"),
    ("V4 the real chain ran exactly twice (the mix of K4 and the mix with unknown-layout files of K4b); the other calls were served by the shim", _ok_miss == 2 and _stats["hits"] >= 2, "ok misses %d hits %d calls %s" % (_ok_miss, _stats["hits"], [(c["result"], c.get("rc")) for c in _stats["calls"]])),
    ("V5 the extras: %d plain, 3 fuzz files that get a rebuilt row, >= 1 unknown-layout image, 2 fuzz files that get none" % H1["n_extra"], res.get("n_extra") == H1["n_extra"] and res.get("n_unknown", 0) >= 1 and len(res["fuzz"]["rebuilt"]) == 3 and len(res["fuzz"]["not_rebuilt"]) == 2, "n_extra %s n_unknown %s fuzz %s" % (res.get("n_extra"), res.get("n_unknown"), res.get("fuzz"))),
    ("V6 weights found (K9 and K9b ran) and the wall-clock guard did not trip", bool(res.get("weights_found")) and (time.time() - T0) < BUDGET_S, "elapsed %.0fs of %.0fs" % (time.time() - T0, BUDGET_S)),
    ("V7 the orientation stage ran as the declared CPU float32 variant (no CUDA device in this kernel)", ("CPU float32 variant" in _k4log) and not torch.cuda.is_available(), "cuda %s" % torch.cuda.is_available()),
]
for _n, _ok, _d in VG:
    P(("PASS " if _ok else "FAIL ") + _n, "|", _d)
_all = all(ok for _, ok, _ in VG)
_verdict = "PASS" if _all else "FAIL"
with open(WORK / "results.csv", "w", newline="", encoding="utf-8") as _f:
    _w = csv.writer(_f, lineterminator="\n")
    _w.writerow(["check", "ok", "detail"])
    for _k, _v in _checks.items():
        if isinstance(_v, dict):
            _w.writerow([_k, bool(_v.get("ok")), str(_v.get("detail", ""))[:300]])
    for _n, _ok, _d in VG:
        _w.writerow([_n, bool(_ok), str(_d)[:300]])
(WORK / "cpu_summary.json").write_text(json.dumps(dict(verdict=_verdict, gates=[dict(name=n, ok=bool(ok), detail=str(d)[:300]) for n, ok, d in VG], chain_cache=_stats,
                                                      n_checks=len(_checks), failed=_failed, elapsed_s=round(time.time() - T0), budget_s=BUDGET_S), indent=1, default=str), encoding="utf-8")
for _kd in sorted((TMP / "h1").glob("K*")):          # logs and per-run result.json of every mixed run; no prediction csv, no image
    for _n in ("result.json", "log.txt", "partner_source_per_row.csv"):
        if (_kd / _n).is_file():
            (WORK / "h1_logs" / _kd.name).mkdir(parents=True, exist_ok=True)
            shutil.copy2(_kd / _n, WORK / "h1_logs" / _kd.name / _n)
for _cd in sorted(CHAIN_CACHE.glob("*/result.json")):
    (WORK / "h1_logs" / "chain_runs" / _cd.parent.name).mkdir(parents=True, exist_ok=True)
    shutil.copy2(_cd, WORK / "h1_logs" / "chain_runs" / _cd.parent.name / "result.json")
print("E5B_CPU_VERDICT", _verdict, flush=True)
P("DONE")
sys.exit(0 if _verdict == "PASS" else 2)
'''

# ---- CPU Linux check of the final package (fix 4 of AUDIT_H1_impl.md): no GPU, internet off. Flag --cpu-linux, OFF by default.
RUN_CPU = r"""# CPU Linux check of the final package (generated by partner_rebuild/kernel/make_chain_kernel.py). Private. GPL-3.0-only.
# Runs on the Kaggle CPU image, internet off, attached to the final package dataset version, the competition data and the partner dataset:
#   1. every file of SHA256SUMS.txt matches (and SHA256SUMS.txt itself equals the audited pin);
#   2. `bash run_all.sh TEST PUB out/runall`: PASS 7d36ee86, 95beabc6, 802a698b;
#   3. verify/h1_mixed_folder_check.py --expect-exact (K0 and the 309 rows of every mixed run equal 802a698b byte for byte, K1/K6 REFUSED,
#      K5 forced rebuild with the stored pick rows, K8 our half in two runs);
#   4. the built partner final_A: its sha256 and the child return code are logged (rc 3 is the normal result against their stored reference).
import sys, time
print("BOOT " + time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + " umud-cpu-linux-check", flush=True)
import hashlib, json, os, platform, shutil, subprocess, threading
from pathlib import Path

T0 = time.time()
ST = {"stage": "setup", "n": 0, "last": ""}
PINS = __PINS__
os.environ["PYTHON"] = sys.executable          # run_all.sh uses $PYTHON
WORK = Path("/kaggle/working")
TMP = Path("/tmp/cpucheck")
TMP.mkdir(parents=True, exist_ok=True)


def hb():
    while True:
        time.sleep(60)
        print(f"HEARTBEAT stage={ST['stage']} lines={ST['n']} elapsed={time.time() - T0:.0f}s last={ST['last'][:140]!r}", flush=True)


threading.Thread(target=hb, daemon=True).start()


def sha(p, chunk=1 << 22):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def P(*a):
    print(f"[cpu-check {time.time() - T0:7.0f}s]", *a, flush=True)


def sh(cmd, tag, cwd=None):
    ST["stage"] = tag
    p = subprocess.Popen([str(c) for c in cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, cwd=cwd,
                         env=dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8"))
    for line in p.stdout:
        ST["n"] += 1
        ST["last"] = line.strip()
        print(line, end="", flush=True)
    return p.wait()


inp = Path("/kaggle/input")
pkgf = next(iter(sorted(p for pat in ("*/verify/h1_mixed_folder_check.py", "*/*/verify/h1_mixed_folder_check.py", "*/*/*/verify/h1_mixed_folder_check.py") for p in inp.glob(pat))), None)
if pkgf is None:
    raise SystemExit("REFUSED: package dataset not found")
pkg = pkgf.parents[1]
partner = next(p.parents[1] for pat in ("*/configs/final_A.yaml", "*/*/configs/final_A.yaml", "*/*/*/configs/final_A.yaml") for p in sorted(inp.glob(pat)))
comp = next(p for p in (inp / "competitions" / "__COMP__", inp / "__COMP__") if p.exists())
test_dir = sorted(comp.rglob("test_set_v2"))[0]
res = dict(kind="cpu-linux-check", platform=platform.platform(), python=sys.version.split()[0], cpu_count=os.cpu_count(), pins=PINS)
P("package", pkg, "| partner", partner, "| test files", len(list(test_dir.iterdir())), "|", platform.platform())

# 1. package integrity
res["sums_sha256"] = sha(pkg / "SHA256SUMS.txt")
if res["sums_sha256"] != PINS["sums_sha256"]:
    raise SystemExit("REFUSED: SHA256SUMS.txt differs from the audited pin")
rows = [ln.rstrip("\n").split("  ", 1) for ln in open(pkg / "SHA256SUMS.txt", encoding="utf-8")]
bad = [r for h, r in rows if not (pkg / r).is_file() or sha(pkg / r) != h]
res["sums_check"] = dict(files=len(rows), bad=bad[:10])
P("SHA256SUMS:", len(rows), "files,", len(bad), "differ")

# 2. run_all.sh
out = WORK / "runall"
out.mkdir(exist_ok=True)
rc = sh(["bash", pkg / "run_all.sh", test_dir, partner, out], "run_all")
txt = []
for n in ("PB_CLEAN.csv", "PB_CLEAN_T1088undo.csv", "BLEND50.csv"):
    txt.append((n, sha(out / n) if (out / n).exists() else None))
res["run_all"] = dict(rc=rc, shas=dict(txt))
P("run_all rc", rc, {k: (v or "")[:8] for k, v in txt})

# 3. the mixed-folder check with --expect-exact and the stored pick rows (forced rebuild K5)
sh([sys.executable, pkg / "partner_rebuild" / "adapter" / "run_chain.py", "pick-train", "--comp-root", comp, "--partner-src", partner / "src",
    "--n", str(PINS["n_extra"]), "--only", "allowed", "--out", TMP / "extra"], "pick-train")
rows_csv = pkg / "partner_rebuild" / "kernel" / "generated" / "umud-chain-code-v1" / "refcache" / "reference_frozen.csv"
rc3 = sh([sys.executable, "-u", pkg / "verify" / "h1_mixed_folder_check.py", "--test", test_dir, "--extra", TMP / "extra", "--n-extra", PINS["n_extra"],
          "--pub", partner, "--out", WORK / "h1", "--expect-exact", "--rebuilt-rows", rows_csv], "h1-check")
res["h1_check"] = dict(rc=rc3)
if (WORK / "h1" / "results.json").exists():
    res["h1_check"]["checks"] = json.loads((WORK / "h1" / "results.json").read_text())

# 4. the built partner final_A and the child return code
k0 = WORK / "h1" / "K0" / "result.json"
if k0.exists():
    r0 = json.loads(k0.read_text())
    pf = r0.get("public_final_A") or {}
    res["partner_final_A"] = dict(sha256=pf.get("sha256"), child_return_code=pf.get("child_return_code"), vs_their_reference=pf.get("vs_their_reference"),
                                  blend_sha256=(r0.get("output") or {}).get("sha256"))
    P("built final_A sha256", (pf.get("sha256") or "")[:8], "child rc", pf.get("child_return_code"), "blend", ((r0.get("output") or {}).get("sha256") or "")[:8])
ok = (not bad and rc == 0 and rc3 == 0 and (res.get("partner_final_A") or {}).get("sha256", "").startswith("4178ed22")
      and ((res.get("partner_final_A") or {}).get("blend_sha256") or "").startswith("802a698b"))
res["verdict"] = "ALL_PASS" if ok else "SOME_FAIL"
res["elapsed_s"] = round(time.time() - T0)
(WORK / "results.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
P("RESULT", res["verdict"])
P("DONE")
"""


def sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def meta_for(name: str, gpu: bool, internet: bool, datasets: list, kernels: list, comp: bool = True) -> dict:
    return dict(id=f"{USER}/{name}", title=name, code_file="run.py", language="python", kernel_type="script", is_private="true",
                enable_gpu="true" if gpu else "false", enable_tpu="false", enable_internet="true" if internet else "false",
                dataset_sources=datasets, competition_sources=[COMP] if comp else [],
                kernel_sources=[f"{USER}/{k}" for k in kernels], model_sources=[])


def write_kernel(out: Path, name: str, text: str, meta: dict) -> dict:
    kd = out / name
    kd.mkdir(parents=True, exist_ok=True)
    (kd / "run.py").write_text(text, encoding="utf-8", newline="\n")
    (kd / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8", newline="\n")
    return dict(run_py=sha(kd / "run.py"), metadata=sha(kd / "kernel-metadata.json"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--refcache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--h1-mixed", default=None, metavar="PACKAGE_DIR",
                    help="also write OUT/umud-chain-h1 (E5b kernel: blend_public.py --partner-source auto with the real chain on a mixed folder); PACKAGE_DIR = submission_package/ (its SHA256SUMS.txt is pinned). Default off")
    ap.add_argument("--h1-n-extra", type=int, default=4)
    ap.add_argument("--h1-n-unknown", type=int, default=2)
    ap.add_argument("--h1-cpu", default=None, metavar="PACKAGE_DIR",
                    help="also write OUT/umud-chain-h1-cpu (E5b on the Kaggle CPU image: same gates K0-K9 plus K4c / K9b, fuzz files, chain memo shim; PACKAGE_DIR = submission_package/). Default off")
    ap.add_argument("--h1-cpu-n-extra", type=int, default=3)
    ap.add_argument("--h1-cpu-n-unknown", type=int, default=1)
    ap.add_argument("--shim", default=str(HERE.parent / "vast_e5b" / "bundle" / "chain_shim.py"), help="chain memo shim embedded in the CPU E5b kernel")
    ap.add_argument("--cpu-linux", default=None, metavar="PACKAGE_DIR", help="also write OUT/umud-cpu-linux-check (CPU kernel, no GPU, internet off). Default off")
    ap.add_argument("--cpu-n-extra", type=int, default=3)
    a = ap.parse_args()
    out = Path(a.out)
    code = out / "umud-chain-code-v1"
    if code.exists():
        shutil.rmtree(code)
    (code / "adapter").mkdir(parents=True)
    (code / "pins").mkdir()
    for f in FILES:
        shutil.copy2(ADAPTER / f, code / "adapter" / f)
    shutil.copy2(PARAMS / "partner_pins.json", code / "pins" / "partner_pins.json")
    shutil.copytree(a.refcache, code / "refcache")
    pins = dict(adapter={f: sha(code / "adapter" / f) for f in FILES if f != "make_refcache.py"},
                refcache={str(f.relative_to(code / "refcache")).replace("\\", "/"): sha(f)
                          for f in sorted((code / "refcache").rglob("*")) if f.is_file()},
                partner_pins_json=sha(code / "pins" / "partner_pins.json"))
    (code / "dataset-metadata.json").write_text(json.dumps(dict(title="umud-chain-code-v1", id=CODE_DS, licenses=[dict(name="GPL-3.0-only")]), indent=1) + "\n", encoding="utf-8", newline="\n")
    text = RUN.replace("__PINS__", repr(pins)).replace("__PICK__", repr(PICK)).replace("__COMP__", COMP).replace("__APO_REF__", "True")
    meta = meta_for("umud-chain-proof", True, True, DATASET_SOURCES, KERNEL_SOURCES)
    allp = dict(proof=write_kernel(out, "umud-chain-proof", text, meta), **pins)
    summary = dict(proof_run_py=allp["proof"]["run_py"], proof_metadata=allp["proof"]["metadata"], adapter=len(pins["adapter"]), refcache=len(pins["refcache"]))

    if a.h1_mixed:
        pk = Path(a.h1_mixed)
        h1pins = dict(sums_sha256=sha(pk / "SHA256SUMS.txt"), n_extra=a.h1_n_extra, n_unknown=a.h1_n_unknown)
        head = RUN[:RUN.index("RC = [sys.executable")].replace("# Chain proof kernel", "# Chain E5b mixed-folder kernel", 1)
        head = head.replace("umud-chain-proof", "umud-chain-h1").replace("__APO_REF__", "False")
        head = head.replace("__PINS__", repr(pins)).replace("__PICK__", repr(PICK)).replace("__COMP__", COMP)
        tail = RUN_H1_TAIL.replace("__H1PINS__", repr(h1pins))
        mh = meta_for("umud-chain-h1", True, True, DATASET_SOURCES + [PKG_DS, WEIGHTS_DS], KERNEL_SOURCES)
        allp["h1"] = dict(**write_kernel(out, "umud-chain-h1", head + tail, mh), **h1pins)
        summary.update(h1_run_py=allp["h1"]["run_py"], h1_metadata=allp["h1"]["metadata"])

    if a.h1_cpu:
        pk = Path(a.h1_cpu)
        cpins = dict(sums_sha256=sha(pk / "SHA256SUMS.txt"), n_extra=a.h1_cpu_n_extra, n_unknown=a.h1_cpu_n_unknown)
        shim_text = Path(a.shim).read_bytes().decode("utf-8").replace("\r\n", "\n")
        head = RUN[:RUN.index("RC = [sys.executable")].replace("# Chain proof kernel", "# Chain E5b CPU mixed-folder kernel", 1)
        head = head.replace("umud-chain-proof", "umud-chain-h1-cpu").replace("__APO_REF__", "False")
        head = head.replace("__PINS__", repr(pins)).replace("__PICK__", repr(PICK)).replace("__COMP__", COMP)
        tailc = RUN_H1CPU_TAIL.replace("__H1PINS__", repr(cpins)).replace("__SHIM_SRC__", repr(shim_text)).replace("__SHIM_SHA__", hashlib.sha256(shim_text.encode("utf-8")).hexdigest())
        mh = meta_for("umud-chain-h1-cpu", False, True, DATASET_SOURCES + [PKG_DS, WEIGHTS_DS], KERNEL_SOURCES)
        allp["h1_cpu"] = dict(**write_kernel(out, "umud-chain-h1-cpu", head + tailc, mh), **cpins, shim_sha256=hashlib.sha256(shim_text.encode("utf-8")).hexdigest())
        summary.update(h1_cpu_run_py=allp["h1_cpu"]["run_py"], h1_cpu_metadata=allp["h1_cpu"]["metadata"])

    if a.cpu_linux:
        pk = Path(a.cpu_linux)
        cpins = dict(sums_sha256=sha(pk / "SHA256SUMS.txt"), n_extra=a.cpu_n_extra)
        mc = meta_for("umud-cpu-linux-check", False, False, [PARTNER_DS, PKG_DS], [])
        allp["cpu"] = dict(**write_kernel(out, "umud-cpu-linux-check", RUN_CPU.replace("__PINS__", repr(cpins)).replace("__COMP__", COMP), mc), **cpins)
        summary.update(cpu_run_py=allp["cpu"]["run_py"], cpu_metadata=allp["cpu"]["metadata"])

    (out / "PINS.json").write_text(json.dumps(allp, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
