#!/usr/bin/env python
# SPDX-License-Identifier: GPL-3.0-only
"""Check of the public-solution-half source switch (condition C5; GPL-3.0-only, own code).

Question: with `blend_public.py --partner-source auto` (default), do the 309 competition test images get the published public solution
rows (and so the submitted file) when the folder is renamed, shuffled and mixed with images that are NOT test images?

  python verify/h1_mixed_folder_check.py --test <309 test images> --extra <folder with >= 3 other images> \
      --pub <public-solution dataset root> --out <work dir> [--chain-config chain.json] [--rebuilt-rows <csv>] [--expect-exact]

What it does (nothing is printed per image value; images are only linked or copied inside --out, never into the package):
  K0  control: the 309 test images alone, original names, default options  -> blend CSV; with --expect-exact it must equal
      reference_outputs/BLEND50_clean.csv byte for byte (802a698b; Linux, as on Kaggle). Without it, differences are reported
      (a laptop may differ in 1e-4 FL cells of their build; spike result).
  K1  MIX = the 309 images renamed (scan_<random>.<ext>) + shuffled + N extra images. Without a chain: REFUSED (a check that can fail).
  K2  MIX with --new-image-fallback: the 309 rows, mapped back to the original names, equal K0 row for row (byte for byte);
      per-row source = 309 published_table + N not_rebuilt; counts line printed.
  K3  MIX with --partner-rows (synthetic rows for the extra images, labelled as such): extras = rebuilt, the 309 rows still equal K0.
  K4  (only with --chain-config) MIX with the real rebuilt chain: extras = rebuilt, the 309 rows still equal K0.
  K4b (only with --chain-config and --extra-unknown <folder>) the same mix plus images of a scanner layout outside the six the public solution
      pipeline accepts: without --new-image-fallback the run is REFUSED (a check that can fail); with it the unknown-layout images are
      exactly the `not_rebuilt` rows, the allowed extras are `rebuilt`, the 309 rows still equal K0.
  K5  (only with --rebuilt-rows <csv in original names, e.g. a stored rebuilt final_A>) --partner-source rebuilt on the 309 originals:
      all rows = rebuilt, output differs from K0 by a mean distance that is printed (expected about 0.052 su for the chain shipped
      here: its stored final_A is 0.104 su from the published one; the earlier k=2 retrain was 0.054).
  K8  our half on the mixed folder in TWO RUNS (`blend_public.py --ours-build`): the known test images through the member cache (the
      real build_final.py), the new images from a rows file (synthetic here); the combined half for the 309 files equals 95beabc6
      by content, and the 309 blended rows equal K0 byte for byte. Also: new images without --ours-weights / --ours-new-rows are REFUSED.
  K9  (only with --chain-config and --weights-dir <painter weights>) the complete mixed run: our half for the new images from the
      weights (two runs), the public-solution half from the real chain; the 309 rows equal K0 byte for byte, the new rows are finite.
  K6  pin check: a copy of the public-solution dataset with one byte of its published table changed -> REFUSED (a check that can fail).
  K7  every output row of K2/K3 carries a source; result.json["partner_source"] has the counts and the per-row column.
Our half for this check = reference_outputs/PB_CLEAN_T1088undo.csv (95beabc6) for the 309 rows, renamed; for the extra images a synthetic row
(median of the 309 rows). Only the public-solution half and the blend are tested here, not our own chain.
Exit code 0 only if every check passes.
"""
import argparse
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
BLEND = os.path.join(PKG, "code", "final", "blend_public.py")
COLS = ["pa_deg", "fl_mm", "mt_mm"]
TAU = np.array([6.0, 12.0, 3.0])


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def link(src, dst):
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


RES, FAILS = {}, []


def check(name, ok, detail=""):
    RES[name] = dict(ok=bool(ok), detail=str(detail))
    print(("PASS " if ok else "FAIL ") + name + ((" | " + str(detail)) if detail else ""), flush=True)
    if not ok:
        FAILS.append(name)


def run_blend(tag, images, ours, out_dir, extra, pub, env=None):
    """ours = path of our half csv, or None when `extra` carries --ours-build."""
    os.makedirs(out_dir, exist_ok=True)
    cmd = [sys.executable, BLEND, "--images", images] + (["--ours", ours] if ours else []) + ["--public-repo", pub, "--w", "0.5",
           "--out", os.path.join(out_dir, "BLEND50.csv"), "--work", os.path.join(out_dir, "work")] + extra
    p = subprocess.run(cmd, capture_output=True, text=True, env=env, encoding="utf-8", errors="replace")
    open(os.path.join(out_dir, "log.txt"), "w", encoding="utf-8", newline="\n").write(p.stdout + "\n--- stderr ---\n" + p.stderr)
    return p.returncode, p.stdout + p.stderr


def read_blend(p):
    return pd.read_csv(p).set_index("image_id")


def csv_bytes(df):
    return df.reset_index().to_csv(index=False, lineterminator="\r\n").encode()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", required=True)
    ap.add_argument("--extra", required=True)
    ap.add_argument("--n-extra", type=int, default=3)
    ap.add_argument("--extra-unknown", default=None, help="folder with images of a scanner layout outside the partner's six (K4b, needs --chain-config)")
    ap.add_argument("--n-extra-unknown", type=int, default=2)
    ap.add_argument("--fuzz", default=None, help="folder made by verify/make_fuzz_extras.py (odd files made from training images, original names kept, fuzz_expect.json): its `rebuilt` files join the extra images of every run, its `not_rebuilt` files join the unknown-layout images of K4b / K9b")
    ap.add_argument("--weights-dir", default=None, help="our painter weights (apo_best.pt, v2_fasc_best.pt, v3_fasc_best.pt): K9, needs --chain-config")
    ap.add_argument("--pub", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--chain-config", default=None)
    ap.add_argument("--rebuilt-rows", default=None)
    ap.add_argument("--expect-exact", action="store_true", help="K0 must equal reference_outputs/BLEND50_clean.csv byte for byte (Linux)")
    ap.add_argument("--env-pythonpath", default=None, help="folder prepended to PYTHONPATH of the child processes (laptop: a stub of the POSIX module `resource`)")
    A = ap.parse_args()
    out = os.path.abspath(A.out)
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out)
    env = dict(os.environ)
    if A.env_pythonpath:
        env["PYTHONPATH"] = A.env_pythonpath + os.pathsep + env.get("PYTHONPATH", "")
    ref_our = os.path.join(PKG, "reference_outputs", "PB_CLEAN_T1088undo.csv")
    ref_blend = os.path.join(PKG, "reference_outputs", "BLEND50_clean.csv")
    check("R0 our half reference is 95beabc6", sha(ref_our).startswith("95beabc6"), sha(ref_our)[:8])
    check("R0 submitted blend reference is 802a698b", sha(ref_blend).startswith("802a698b"), sha(ref_blend)[:8])
    ours0 = pd.read_csv(ref_our).set_index("image_id")
    test_files = sorted(f for f in os.listdir(A.test) if os.path.isfile(os.path.join(A.test, f)))
    check("R0 309 test files, names equal the rows of our half", len(test_files) == 309 and set(test_files) == set(ours0.index), len(test_files))
    extras = sorted(f for f in os.listdir(A.extra) if os.path.isfile(os.path.join(A.extra, f)))[:A.n_extra]
    check("R0 enough extra images", len(extras) == A.n_extra, len(extras))

    # ---- K0 control: 309 images alone, original names, default options
    k0 = os.path.join(out, "K0")
    rc, txt = run_blend("K0", os.path.abspath(A.test), ref_our, k0, [], A.pub, env)
    check("K0 control run rc 0", rc == 0, txt[-300:] if rc else "")
    if rc:
        print(txt[-2000:])
        return 1
    b0 = read_blend(os.path.join(k0, "BLEND50.csv"))
    exact = open(os.path.join(k0, "BLEND50.csv"), "rb").read() == open(ref_blend, "rb").read()
    ref = read_blend(ref_blend)
    d0 = (b0[COLS] - ref.loc[b0.index, COLS]).abs()
    detail = "sha %s; cells differing %d, max abs %.6f" % (sha(os.path.join(k0, "BLEND50.csv"))[:8], int((d0 > 0).to_numpy().sum()), float(d0.to_numpy().max()))
    check("K0 control equals the submitted file 802a698b byte for byte" if A.expect_exact else "K0 control vs submitted file (info; exact needed on Linux only)",
          exact if A.expect_exact else True, detail)
    k0res = json.load(open(os.path.join(k0, "result.json")))
    check("K0 all 309 rows from published tables", k0res["partner_source"]["counts"] == {"published_table": 309, "rebuilt": 0, "not_rebuilt": 0}, k0res["partner_source"]["counts"])

    # ---- the mixed folder: renamed + shuffled test images + extra images
    mix = os.path.join(out, "mix_images")
    os.makedirs(mix)
    rnd = random.Random(20261201)
    order = list(test_files)
    rnd.shuffle(order)
    new_name = {}
    for k, f in enumerate(order):
        ext = os.path.splitext(f)[1]
        n = "scan_%06d_%d%s" % (rnd.randrange(10 ** 6), k, ext.upper() if k % 2 else ext.lower())
        new_name[n] = f
        link(os.path.join(A.test, f), os.path.join(mix, n))
    ex_name = {}
    for k, f in enumerate(extras):
        n = "new_%d%s" % (k, os.path.splitext(f)[1].lower())
        ex_name[n] = f
        link(os.path.join(A.extra, f), os.path.join(mix, n))
    fz = json.load(open(os.path.join(A.fuzz, "fuzz_expect.json"), encoding="utf-8")) if A.fuzz else dict(rebuilt=[], not_rebuilt=[])
    for n in fz["rebuilt"]:       # fuzz files that must get a rebuilt public-solution row (comma name, unicode name, duplicate content): original names kept
        ex_name[n] = n
        link(os.path.join(A.fuzz, n), os.path.join(mix, n))
    mix_files = sorted(os.listdir(mix))
    check("K1 mixed folder built: 309 renamed + extras, no original name kept", len(mix_files) == 309 + len(ex_name) and not (set(mix_files) & set(test_files)), len(mix_files))
    med = ours0[COLS].median()
    om = {n: ours0.loc[o, COLS].astype(float) for n, o in new_name.items()}
    for n in ex_name:
        om[n] = med        # synthetic row for an extra image (this check tests the public-solution half and the blend, not our half)
    ours_mix = pd.DataFrame(om).T.loc[mix_files][COLS]
    ours_mix.index.name = "image_id"
    ours_mix_p = os.path.join(out, "ours_mix.csv")
    ours_mix.reset_index().to_csv(ours_mix_p, index=False, lineterminator="\r\n")

    def back(blend_csv):
        """The 309 rows of a mixed-folder blend, mapped back to the original test names, in the byte format of the submitted file."""
        b = read_blend(blend_csv)
        t = b.loc[list(new_name)].copy()
        t.index = [new_name[n] for n in t.index]
        t.index.name = "image_id"
        return t.sort_index()

    # ---- K1 no chain, no fallback: must refuse
    k1 = os.path.join(out, "K1")
    rc, txt = run_blend("K1", mix, ours_mix_p, k1, [], A.pub, env)
    check("K1 mixed folder without chain or fallback is REFUSED, no blend written", rc != 0 and "REFUSED" in txt and not os.path.exists(os.path.join(k1, "BLEND50.csv")), txt.strip().splitlines()[-1][:160] if txt.strip() else "")

    # ---- K2 fallback
    k2 = os.path.join(out, "K2")
    rc, txt = run_blend("K2", mix, ours_mix_p, k2, ["--new-image-fallback"], A.pub, env)
    check("K2 mixed folder with --new-image-fallback rc 0", rc == 0, txt[-300:] if rc else "")
    if rc == 0:
        t2 = back(os.path.join(k2, "BLEND50.csv"))
        same = csv_bytes(t2) == open(os.path.join(k0, "BLEND50.csv"), "rb").read()
        check("K2 the 309 rows (renamed, shuffled, mixed with extras) equal K0 byte for byte", same, "sha %s vs K0 %s" % (hashlib.sha256(csv_bytes(t2)).hexdigest()[:8], sha(os.path.join(k0, "BLEND50.csv"))[:8]))
        if A.expect_exact:
            check("K2 the 309 rows equal the submitted file 802a698b byte for byte", csv_bytes(t2) == open(ref_blend, "rb").read())
        r2 = json.load(open(os.path.join(k2, "result.json")))
        ps = r2["partner_source"]
        check("K7 K2 per-row source: 309 published_table + %d not_rebuilt" % len(ex_name), ps["counts"] == {"published_table": 309, "rebuilt": 0, "not_rebuilt": len(ex_name)}
              and all(ps["per_row"][n] == "published_table" for n in new_name) and all(ps["per_row"][n] == "not_rebuilt" for n in ex_name), ps["counts"])
        side = pd.read_csv(os.path.join(k2, "partner_source_per_row.csv"))
        check("K7 K2 sidecar csv has one row per output row", len(side) == len(mix_files) and set(side["image_id"]) == set(mix_files), len(side))
        check("K2 log prints the partner-half line", "partner half: 309 rows from published tables" in txt and "%d rows not rebuilt" % len(ex_name) in txt, "")
        bm = read_blend(os.path.join(k2, "BLEND50.csv"))
        om_ = ours_mix.loc[list(ex_name)]
        check("K2 not_rebuilt rows equal our row alone", bool(np.allclose(bm.loc[list(ex_name), COLS].to_numpy(float), om_.to_numpy(float), atol=5e-5)))

    # ---- K3 synthetic rebuilt rows for the extras
    k3 = os.path.join(out, "K3")
    syn = pd.DataFrame({c: [float(ours_mix.loc[n, c]) + d for n in ex_name] for c, d in zip(COLS, (1.0, 2.0, 0.5))}, index=list(ex_name))
    syn.index.name = "image_id"
    syn_p = os.path.join(out, "synthetic_partner_rows.csv")
    syn.reset_index().to_csv(syn_p, index=False, lineterminator="\r\n")
    rc, txt = run_blend("K3", mix, ours_mix_p, k3, ["--partner-rows", syn_p], A.pub, env)
    check("K3 mixed folder with --partner-rows rc 0", rc == 0, txt[-300:] if rc else "")
    if rc == 0:
        t3 = back(os.path.join(k3, "BLEND50.csv"))
        check("K3 the 309 rows equal K0 byte for byte", csv_bytes(t3) == open(os.path.join(k0, "BLEND50.csv"), "rb").read())
        ps = json.load(open(os.path.join(k3, "result.json")))["partner_source"]
        check("K7 K3 per-row source: 309 published_table + %d rebuilt" % len(ex_name), ps["counts"] == {"published_table": 309, "rebuilt": len(ex_name), "not_rebuilt": 0}
              and all(ps["per_row"][n] == "rebuilt" for n in ex_name), ps["counts"])
        bm = read_blend(os.path.join(k3, "BLEND50.csv"))
        want = ((ours_mix.loc[list(ex_name)] + syn.loc[list(ex_name)]) / 2).round(4)
        check("K3 rebuilt rows are 0.5 x ours + 0.5 x the rows file", bool(np.allclose(bm.loc[list(ex_name), COLS].to_numpy(float), want.to_numpy(float), atol=1e-9)))
        check("K3 the rebuilt note (distance to the submitted file) is printed", "REBUILT from pixels" in txt and "0.052" in txt and "0.104" in txt)

    # ---- K4 real chain (GPU), optional
    if A.chain_config:
        k4 = os.path.join(out, "K4")
        rc, txt = run_blend("K4", mix, ours_mix_p, k4, ["--chain-config", os.path.abspath(A.chain_config)], A.pub, env)
        check("K4 mixed folder with the real rebuilt chain rc 0", rc == 0, txt[-300:] if rc else "")
        if rc == 0:
            t4 = back(os.path.join(k4, "BLEND50.csv"))
            check("K4 the 309 rows equal K0 byte for byte (extra images do not change them)", csv_bytes(t4) == open(os.path.join(k0, "BLEND50.csv"), "rb").read())
            ps = json.load(open(os.path.join(k4, "result.json")))["partner_source"]
            check("K4 per-row source: 309 published_table + %d rebuilt" % len(ex_name), ps["counts"]["published_table"] == 309 and ps["counts"]["rebuilt"] == len(ex_name), ps["counts"])
    else:
        print("SKIP K4 (no --chain-config: the real chain needs a GPU kernel; plan in partner_rebuild/kernel/make_chain_kernel.py --h1-mixed)")

    # ---- K4b unknown-layout images with the real chain
    if A.chain_config and A.extra_unknown:
        unk = sorted(f for f in os.listdir(A.extra_unknown) if os.path.isfile(os.path.join(A.extra_unknown, f)))[:A.n_extra_unknown]
        check("K4b enough unknown-layout extra images (the check needs at least one)", len(unk) >= 1, len(unk))
        unk_name = {}
        mix2 = os.path.join(out, "mix_images_unknown")
        shutil.copytree(mix, mix2, copy_function=link)
        for k, f in enumerate(unk):
            n = "odd_%d%s" % (k, os.path.splitext(f)[1].lower())
            unk_name[n] = f
            link(os.path.join(A.extra_unknown, f), os.path.join(mix2, n))
        for n in fz["not_rebuilt"]:       # fuzz files with no public-solution row (no_scale Siemens, zero-byte file): original names kept
            unk_name[n] = n
            link(os.path.join(A.fuzz, n), os.path.join(mix2, n))
        mix2_files = sorted(os.listdir(mix2))
        o2 = pd.concat([ours_mix, pd.DataFrame({n: med for n in unk_name}).T[COLS]]).loc[mix2_files]
        o2.index.name = "image_id"
        o2_p = os.path.join(out, "ours_mix_unknown.csv")
        o2.reset_index().to_csv(o2_p, index=False, lineterminator="\r\n")
        k4b = os.path.join(out, "K4b")
        rc, txt = run_blend("K4b-nofallback", mix2, o2_p, k4b + "_nofb", ["--chain-config", os.path.abspath(A.chain_config)], A.pub, env)
        check("K4b unknown-layout images without --new-image-fallback: REFUSED, no blend written",
              rc != 0 and "REFUSED" in txt and not os.path.exists(os.path.join(k4b + "_nofb", "BLEND50.csv")), txt.strip().splitlines()[-1][:200] if txt.strip() else "")
        rc, txt = run_blend("K4b", mix2, o2_p, k4b, ["--chain-config", os.path.abspath(A.chain_config), "--new-image-fallback"], A.pub, env)
        check("K4b mixed folder with unknown-layout images and --new-image-fallback rc 0", rc == 0, txt[-300:] if rc else "")
        if rc == 0:
            t4b = back(os.path.join(k4b, "BLEND50.csv"))
            check("K4b the 309 rows equal K0 byte for byte", csv_bytes(t4b) == open(os.path.join(k0, "BLEND50.csv"), "rb").read())
            ps = json.load(open(os.path.join(k4b, "result.json")))["partner_source"]
            nb = sorted(n for n, v in ps["per_row"].items() if v == "not_rebuilt")
            check("K4b not_rebuilt rows are exactly the %d unknown-layout images; the %d allowed extras are rebuilt" % (len(unk_name), len(ex_name)),
                  nb == sorted(unk_name) and all(ps["per_row"][n] == "rebuilt" for n in ex_name) and ps["counts"]["published_table"] == 309, ps["counts"])

    # ---- K4c WHOLE-chain failure (a chain config that cannot run): without --new-image-fallback REFUSED; with it the new images get our row alone, declared in
    #      result.json (chain_failure) and in the sidecar (column note); the 309 known rows still come from the published tables. Needs no real chain.
    bogus = os.path.join(out, "chain_bogus.json")
    json.dump(dict(partner_repo=os.path.join(out, "no_such_partner_repo"), refcache=os.path.join(out, "no_such_refcache"), context="reference",
                   fasc_checkpoints=[], apo_members=[], orient_members=[]), open(bogus, "w"))
    k4c = os.path.join(out, "K4c")
    rc, txt = run_blend("K4c-nofallback", mix, ours_mix_p, k4c + "_nofb", ["--chain-config", bogus], A.pub, env)
    check("K4c whole chain fails, no --new-image-fallback: REFUSED, no blend written", rc != 0 and "REFUSED" in txt and not os.path.exists(os.path.join(k4c + "_nofb", "BLEND50.csv")), txt.strip().splitlines()[-1][:200] if txt.strip() else "")
    rc, txt = run_blend("K4c", mix, ours_mix_p, k4c, ["--chain-config", bogus, "--new-image-fallback"], A.pub, env)
    check("K4c whole chain fails, with --new-image-fallback: rc 0", rc == 0, txt[-300:] if rc else "")
    if rc == 0:
        t4c = back(os.path.join(k4c, "BLEND50.csv"))
        check("K4c the 309 rows equal K0 byte for byte (known images keep the published tables)", csv_bytes(t4c) == open(os.path.join(k0, "BLEND50.csv"), "rb").read())
        r4c = json.load(open(os.path.join(k4c, "result.json")))
        ps = r4c["partner_source"]
        check("K4c all new images are not_rebuilt (our row alone), 309 published_table", ps["counts"] == {"published_table": 309, "rebuilt": 0, "not_rebuilt": len(ex_name)} and all(ps["per_row"][n] == "not_rebuilt" for n in ex_name), ps["counts"])
        cf = r4c.get("chain_failure") or {}
        check("K4c result.json records chain_failure (reason + the new files) and new_image_fallback_rows", bool(cf.get("reason")) and sorted(cf.get("files", [])) == sorted(ex_name) and sorted(r4c.get("new_image_fallback_rows", [])) == sorted(ex_name), str(cf.get("reason"))[:120])
        sd = pd.read_csv(os.path.join(k4c, "partner_source_per_row.csv"), keep_default_na=False)
        check("K4c sidecar column note = chain_failed for exactly the new images", "note" in sd.columns and sorted(sd.loc[sd["note"] == "chain_failed", "image_id"]) == sorted(ex_name), "")
        check("K4c the log says loudly that the whole chain failed", "WHOLE REBUILT CHAIN FAILED" in txt)
        bm = read_blend(os.path.join(k4c, "BLEND50.csv"))
        check("K4c new rows equal our row alone", bool(np.allclose(bm.loc[list(ex_name), COLS].to_numpy(float), ours_mix.loc[list(ex_name)].to_numpy(float), atol=5e-5)))
    k4cf = os.path.join(out, "K4c_forced")
    rc, txt = run_blend("K4c-forced", os.path.abspath(A.test), ref_our, k4cf, ["--partner-source", "rebuilt", "--chain-config", bogus, "--new-image-fallback"], A.pub, env)
    check("K4c --partner-source rebuilt with a failing chain stays REFUSED even with --new-image-fallback (the published rows are never replaced by our row alone)",
          rc != 0 and "REFUSED" in txt and not os.path.exists(os.path.join(k4cf, "BLEND50.csv")), txt.strip().splitlines()[-1][:200] if txt.strip() else "")

    # ---- K8 our half in two runs (member cache for the known images, a rows file for the new ones)
    ours_new = ours_mix.loc[list(ex_name)].copy()
    ours_new_p = os.path.join(out, "ours_new_rows.csv")
    ours_new.reset_index().to_csv(ours_new_p, index=False, lineterminator="\r\n")
    k8n = os.path.join(out, "K8_norows")
    rc, txt = run_blend("K8-norows", mix, None, k8n, ["--ours-build", "--new-image-fallback"], A.pub, env)
    check("K8 --ours-build with new images but no --ours-weights / --ours-new-rows: REFUSED, no blend written",
          rc != 0 and "REFUSED" in txt and not os.path.exists(os.path.join(k8n, "BLEND50.csv")), txt.strip().splitlines()[-1][:200] if txt.strip() else "")
    k8 = os.path.join(out, "K8")
    rc, txt = run_blend("K8", mix, None, k8, ["--ours-build", "--ours-new-rows", ours_new_p, "--new-image-fallback"], A.pub, env)
    check("K8 mixed folder, our half in two runs (--ours-build) rc 0", rc == 0, txt[-300:] if rc else "")
    if rc == 0:
        oc = pd.read_csv(os.path.join(k8, "ours_combined.csv")).set_index("image_id")
        t = oc.loc[list(new_name)].copy()
        t.index = [new_name[n] for n in t.index]
        d = (t[COLS] - ours0.loc[t.index, COLS]).abs().to_numpy().max()
        check("K8 our half of the 309 files (renamed, shuffled, mixed with new images) equals 95beabc6 by content", float(d) == 0.0, "max abs diff %.6g" % d)
        t8 = back(os.path.join(k8, "BLEND50.csv"))
        check("K8 the 309 blended rows equal K0 byte for byte", csv_bytes(t8) == open(os.path.join(k0, "BLEND50.csv"), "rb").read())
        bi = json.load(open(os.path.join(k8, "result.json")))["ours"]["built_here"]
        check("K8 result.json records the two runs", bool(bi) and bi["known_files"] == 309 and bi["new_files"] == len(ex_name) and len(bi["runs"]) == 2, str(bi["runs"])[:200] if bi else "")
        check("K8 the new images' rows of our half are the rows file", bool(np.allclose(oc.loc[list(ex_name), COLS].to_numpy(float), ours_new[COLS].to_numpy(float), atol=1e-9)))

    # ---- K9 complete mixed run (weights + chain), optional
    if A.chain_config and A.weights_dir:
        k9 = os.path.join(out, "K9")
        rc, txt = run_blend("K9", mix, None, k9, ["--ours-build", "--ours-weights", os.path.abspath(A.weights_dir), "--chain-config", os.path.abspath(A.chain_config)], A.pub, env)
        check("K9 complete mixed run (our half from the weights, partner half from the chain) rc 0", rc == 0, txt[-300:] if rc else "")
        if rc == 0:
            t9 = back(os.path.join(k9, "BLEND50.csv"))
            check("K9 the 309 rows equal K0 byte for byte", csv_bytes(t9) == open(os.path.join(k0, "BLEND50.csv"), "rb").read())
            b9 = read_blend(os.path.join(k9, "BLEND50.csv"))
            ps = json.load(open(os.path.join(k9, "result.json")))["partner_source"]
            check("K9 the new rows are finite and rebuilt", bool(np.isfinite(b9.loc[list(ex_name), COLS].to_numpy(float)).all()) and all(ps["per_row"][n] == "rebuilt" for n in ex_name), ps["counts"])
        # K9b: the same with the unknown-layout images and the fuzz files that get no public-solution row (no_scale Siemens, zero-byte file)
        if A.extra_unknown:
            k9b = os.path.join(out, "K9b")
            rc, txt = run_blend("K9b", mix2, None, k9b, ["--ours-build", "--ours-weights", os.path.abspath(A.weights_dir), "--chain-config", os.path.abspath(A.chain_config), "--new-image-fallback"], A.pub, env)
            check("K9b complete mixed run with unknown-layout / no_scale / zero-byte files (our half from the weights, partner half from the chain, fallback) rc 0", rc == 0, txt[-300:] if rc else "")
            if rc == 0:
                b9b = read_blend(os.path.join(k9b, "BLEND50.csv"))
                ps = json.load(open(os.path.join(k9b, "result.json")))["partner_source"]
                allnew = sorted(set(ex_name) | set(unk_name))
                check("K9b every new file has a finite row; 309 rows equal K0; not_rebuilt = the unknown / fuzz files, the rest rebuilt",
                      len(b9b) == len(mix2_files) and bool(np.isfinite(b9b.loc[allnew, COLS].to_numpy(float)).all()) and csv_bytes(back(os.path.join(k9b, "BLEND50.csv"))) == open(os.path.join(k0, "BLEND50.csv"), "rb").read()
                      and sorted(n for n, v in ps["per_row"].items() if v == "not_rebuilt") == sorted(unk_name) and all(ps["per_row"][n] == "rebuilt" for n in ex_name), ps["counts"])
                oc9 = pd.read_csv(os.path.join(k9b, "ours_combined.csv"), keep_default_na=False).set_index("image_id")
                check("K9b not_rebuilt rows of the blend equal our own row alone (from the weights, or the declared safety net)", bool(np.allclose(b9b.loc[sorted(unk_name), COLS].to_numpy(float), oc9.loc[sorted(unk_name), COLS].astype(float).to_numpy(), atol=5e-5)))
    else:
        print("SKIP K9 (needs --chain-config and --weights-dir)")

    # ---- K5 forced rebuild on the 309 originals from a stored rebuilt final_A (rows in original names)
    if A.rebuilt_rows:
        k5 = os.path.join(out, "K5")
        rc, txt = run_blend("K5", os.path.abspath(A.test), ref_our, k5, ["--partner-source", "rebuilt", "--partner-rows", os.path.abspath(A.rebuilt_rows)], A.pub, env)
        check("K5 --partner-source rebuilt rc 0", rc == 0, txt[-300:] if rc else "")
        if rc == 0:
            b5 = read_blend(os.path.join(k5, "BLEND50.csv"))
            su = float(((b5[COLS] - ref.loc[b5.index, COLS]).abs().to_numpy() / TAU).mean(1).mean())
            ps = json.load(open(os.path.join(k5, "result.json")))["partner_source"]
            check("K5 all 309 rows rebuilt, none published", ps["counts"] == {"published_table": 0, "rebuilt": 309, "not_rebuilt": 0}, ps["counts"])
            check("K5 the output is NOT the submitted file; mean distance %.5f su (rows file of the shipped chain: about 0.052)" % su, not (open(os.path.join(k5, "BLEND50.csv"), "rb").read() == open(ref_blend, "rb").read()) and 0.01 < su < 0.12, "mean su %.5f" % su)
            check("K5 log prints the forced-rebuild note", "will NOT equal the submitted file" in txt and "0.104" in txt and "0.052" in txt)
            RES["K5_blend_sha256"] = sha(os.path.join(k5, "BLEND50.csv"))
    else:
        print("SKIP K5 (no --rebuilt-rows)")

    # ---- K6 pin mismatch
    bad = os.path.join(out, "partner_tampered")
    shutil.copytree(A.pub, bad, ignore=shutil.ignore_patterns(".git", "__pycache__"))
    tp = os.path.join(bad, "artifacts", "candidates_v3", "cache", "test__v2.csv")
    raw = bytearray(open(tp, "rb").read())
    i = raw.index(b"\n") + 5
    raw[i] = (raw[i] + 1) % 256        # one byte of the published table
    open(tp, "wb").write(bytes(raw))
    k6 = os.path.join(out, "K6")
    rc, txt = run_blend("K6", os.path.abspath(A.test), ref_our, k6, [], bad, env)
    check("K6 one changed byte in the published table: REFUSED, no blend written", rc != 0 and "does not match its pinned sha256" in txt and not os.path.exists(os.path.join(k6, "BLEND50.csv")),
          txt.strip().splitlines()[-1][:200] if txt.strip() else "")
    shutil.rmtree(bad, ignore_errors=True)

    json.dump(RES, open(os.path.join(out, "results.json"), "w", newline="\n"), indent=1)
    print("SUMMARY %s (%d checks, %d failed)" % ("ALL_PASS" if not FAILS else "SOME_FAIL: " + ", ".join(FAILS), len(RES), len(FAILS)), flush=True)
    return 1 if FAILS else 0


if __name__ == "__main__":
    raise SystemExit(main())
