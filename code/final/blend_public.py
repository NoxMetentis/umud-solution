"""Fixed-weight blend of our file with the public clean file final_A (GPL-3.0, Gaddam Shivateja), rebuilt by code.

  python code/final/blend_public.py --images <test folder> --ours <our csv> --public-repo <their repo dir>       [--w 0.5] --out <blend csv> [--work <dir>] [--index <sha256,image_id csv>]       [--partner-source auto|rebuilt] [--chain-config <chain.json> | --partner-rows <rows csv>] [--new-image-fallback]
  (our half of a MIXED folder in two runs, made here: replace --ours by  --ours-build [--ours-weights <WEIGHTS_DIR> | --ours-new-rows <csv>] [--public-test-folder <TEST>]  )

  How the public-solution half is produced (declared in README.md and KNOWN_LIMITS.md; the run prints it and writes it to result.json
  and partner_source_per_row.csv):
  --partner-source auto (DEFAULT)
      Every input file is looked up by the sha256 of its bytes in --index. A file that is one of the 309 competition test images
      takes the public solution's PUBLISHED per-image measurement tables (their public dataset, read from --public-repo, sha256-checked
      against params/partner_pins.json and the pins in their configs/C18.yaml; any mismatch stops the run) and their build stage,
      run unchanged: this is how the submitted file was made and the public solution's own documented route to their final_A. Every
      other file (a new image) takes the REBUILT chain (partner_rebuild/, networks retrained by us from their published scripts),
      called with --chain-config, or read from --partner-rows (the output of an earlier chain run). Without either, new images stop
      the script (REFUSED), or with --new-image-fallback get our row alone.
  --partner-source rebuilt
      Forces the rebuilt chain on ALL files, the 309 test images included (published tables are not used). Needs --chain-config or
      --partner-rows. Chain shipped: fascicle network = average of 5 retrained checkpoints, averaged aponeurosis (2) and orientation (3)
      networks, the public solution's published constants, error model fitted on the public solution's published benchmark tables. Expected distance,
      measured on the 309 test images for this chain (verify/RESULTS.md): rebuilt final_A is 0.104 score units per row from the
      published one (4178ed22), the 50/50 blend 0.052 from the submitted file (802a698b). A leaderboard score exists only for an EARLIER
      retrain (k = 2, 0.108 / 0.054): as a late submission it scored public 0.19934 / private 0.23275, against 0.19632 / 0.23036 for
      the submitted file. The networks shipped here were not scored.

  1. Every file in --images is looked up by the sha256 of its bytes in --index (default params/public_test_index.csv:
     sha256 -> original test file name, made once from the 309 competition test images; no label value). The public
     measurement tables are keyed by the original file name, so a renamed / shuffled copy of the test folder is staged
     under the original names (<work>/public_images, symlinks or copies). Files with no entry are new images (see above).
  2. The public repo is copied to <work>/repo (their build writes next to its inputs) and their build stage runs in a
     child process, exactly as in their notebook (shivateja005/umud-geometry-first-solution-lb-0-215, cell 7):
       umud.run --config configs/final_A.yaml --stage build --out <d> --set paths.out_dir=<d>
                --set paths.test_layout=<out>/test_layout.csv --set paths.test_images=<staged folder> --set output.validate=false
     Only the known test images are staged for it (new images never enter this build, so the 309 published rows do not depend on
     which other images are in the folder). Return code 0 (byte-identical to their reference) or 3 (their reference check: not
     byte-identical, e.g. the 1 of 927 values that rounds differently on Kaggle's CPU) are accepted; anything else stops.
  3. final_A rows are mapped back to the input file names, matched to --ours by image_id, blended
     (1 - w) * ours + w * public-solution half, rounded to 4 decimals and written in the format of reference_outputs/BLEND50_clean.csv
     (pandas, CRLF). Refuses if any row is missing, duplicated or non-finite.
  4. <out dir>/result.json: sha256 of both inputs, the public final_A (as built and as mapped), the output, the weight and the
     child return code; "partner_source": mode, counts and the source of every row (published_table / rebuilt / not_rebuilt);
     the same per-row column is written to <out dir>/partner_source_per_row.csv.
  5. Option --new-image-fallback (OFF by default; in no submitted file): input files for which
     no public-solution row exists (new images without a chain, or files the chain could not take) get our row alone (weight 0 on the public solution side).
     The rows that used the fallback are listed in result.json ("new_image_fallback_rows") and marked not_rebuilt. Without the option
     such files stop the script (REFUSED). A folder of ONLY new images with no chain gives our half alone (every row not_rebuilt; the output
     equals --ours). The same option also covers a WHOLE-chain failure (the chain stops or writes no usable rows):
     every new image then gets our row alone, with a loud log banner, result.json "chain_failure" and a sidecar column `note` =
     chain_failed; the known test images keep the published tables. With --partner-source rebuilt a failing chain always stops the run.
  6. Our half on a mixed folder (--ours-build, instead of --ours): the known test images (by sha256) take build_final.py with the member
     cache (the submitted rows, by content); the new images are built ALONE with `--weights <WEIGHTS_DIR> --frozen-anchors
     --ocr-template-images <folder>` (two runs as in the README) or read from --ours-new-rows; then both are concatenated (overlap or a
     missing file stops the run). So the 309 rows of our half do not move with the new images (a single --weights run over the whole
     mixed folder would re-paint them on CPU and re-centre them on the new images, KNOWN_LIMITS.md).
The weight 0.5 is fixed in advance (plain equal weights); no leaderboard value chooses it. Their 5 LB-tuned group constants
(final_A_lb / A_plus_v2) are not applied here. Third-party code runs only in a child process inside <work>.
Run it inside a Kaggle kernel (internet off), not on the laptop: the public code is third-party and needs Linux (`resource`).
Exactness: the submitted file (802a698b) is reproduced byte for byte in a Kaggle CPU notebook, where it was made; on other machines one value may
differ by 0.0001 (floating-point order in the public solution's build; seen on a Windows laptop and on a Kaggle GPU machine)."""
import os, re, sys, json, time, shutil, hashlib, argparse, subprocess
import numpy as np
import pandas as pd

for _st in (sys.stdout, sys.stderr):   # a file name the console encoding cannot show (e.g. cp932) must never stop the run before result.json is written
    try: _st.reconfigure(errors="replace")
    except Exception: pass
HERE = os.path.dirname(os.path.abspath(__file__))
COLS = ["pa_deg", "fl_mm", "mt_mm"]


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def P(*a):
    print("[blend_public %s]" % time.strftime("%H:%M:%S"), *a, flush=True)


def refuse(msg):
    raise SystemExit("REFUSED: " + msg)


SRC_PUB, SRC_REB, SRC_NONE = "published_table", "rebuilt", "not_rebuilt"
PIN_RE = re.compile(r'\{path:\s*"\$\{repo\}/([^"]+)"[^}]*?sha256:\s*"([0-9a-f]{64})"')   # the pin lines of the public solution's configs/C18.yaml
REBUILT_NOTE = ("the partner half of these rows is REBUILT from pixels with networks we retrained from the partner's published scripts "
                "(their weights are not public): fascicle network = average of 5 retrained checkpoints, averaged aponeurosis and orientation networks, "
                "their published constants, and their published benchmark tables for the error model. Measured on the 309 test images for this chain "
                "(verify/RESULTS.md): rebuilt final_A is 0.104 score units per row from the published final_A 4178ed22, the 50/50 blend is 0.052 "
                "from the submitted file 802a698b. A leaderboard score exists only for an earlier retrain (k = 2: 0.108 / 0.054; as a late submission "
                "public 0.19934 / private 0.23275 against 0.19632 / 0.23036 for the submitted file); the networks shipped here were not scored. "
                "Expect results on rebuilt rows at about the rebuilt level, not the submitted level.")


def check_partner_pins(repo, pins_path, need_tables):
    """Condition C1: the public solution's published tables are used only if their sha256 equals BOTH our pin (params/partner_pins.json,
    hashes only) and the pin inside the public solution's own configs/C18.yaml. Every pinned file that exists is checked; with
    need_tables the files that carry the published values must exist. Any mismatch stops the run."""
    pins = json.load(open(pins_path, encoding="utf-8"))
    ours = pins["files"]
    c18 = os.path.join(repo, "configs", "C18.yaml")
    theirs = dict(PIN_RE.findall(open(c18, encoding="utf-8").read())) if os.path.isfile(c18) else {}
    checked, bad = {}, []
    for rel in sorted(set(ours) | set(theirs)):
        f = os.path.join(repo, *rel.split("/"))
        if not os.path.isfile(f):
            continue
        h = sha_file(f)
        checked[rel] = h
        if rel in ours and ours[rel] != h:
            bad.append("%s: sha256 %s differs from our pin %s" % (rel, h[:12], ours[rel][:12]))
        if rel in theirs and theirs[rel] != h:
            bad.append("%s: sha256 %s differs from the pin %s in the partner's configs/C18.yaml" % (rel, h[:12], theirs[rel][:12]))
    if need_tables:
        miss = [r for r in pins["required_for_published_tables"] if r not in checked]
        if miss:
            bad.append("files needed for the published tables are missing in --public-repo: %s" % miss)
    if bad:
        refuse("the partner dataset does not match its pinned sha256 (published tables are not used): " + "; ".join(bad[:6]))
    return dict(pins_file=os.path.abspath(pins_path), pins_file_sha256=sha_file(pins_path), n_files_checked=len(checked),
                n_in_c18=sum(1 for r in checked if r in theirs), files=checked)


ap = argparse.ArgumentParser()
ap.add_argument("--images", required=True)
ap.add_argument("--ours", default=None, help="csv of our half (image_id = input file name, pa_deg, fl_mm, mt_mm) for ALL input files; or use --ours-build")
ap.add_argument("--ours-build", action="store_true", help="make our half here for a mixed folder, in two runs: the known test images with the member cache (the submitted rows by content), the new images alone with --ours-weights (or from --ours-new-rows); then concatenate")
ap.add_argument("--ours-weights", default=None, help="with --ours-build: folder with apo_best.pt, v2_fasc_best.pt, v3_fasc_best.pt (build_final.py --weights) for the new images")
ap.add_argument("--ours-new-rows", default=None, help="with --ours-build: csv (image_id = file name, pa_deg, fl_mm, mt_mm) of our rows for the NEW images, made earlier by build_final.py --weights ...; used instead of --ours-weights")
ap.add_argument("--ours-cache", default=os.path.join(HERE, "..", "..", "member_cache"), help="with --ours-build: member cache for the known test images (default member_cache/ of this package)")
ap.add_argument("--public-repo", required=True)
ap.add_argument("--w", type=float, default=0.5, help="weight of the partner half (fixed in advance at 0.5)")
ap.add_argument("--out", required=True)
ap.add_argument("--work", default=None)
ap.add_argument("--index", default=os.path.join(HERE, "params", "public_test_index.csv"))
ap.add_argument("--public-test-folder", default=None, help="folder with the 309 competition test images; needed only when --images holds a subset of them (the public build stage indexes all 309 test images)")
ap.add_argument("--new-image-fallback", action="store_true", help="OFF by default, in no submitted file: files with no partner row (new images without a chain, or files the chain cannot take) get our row alone (declared fallback) instead of stopping")
ap.add_argument("--partner-source", choices=("auto", "rebuilt"), default="auto",
                help="auto (DEFAULT): the 309 test images (found by file content) take the partner's published tables + their build stage, every other image the rebuilt chain. "
                     "rebuilt: the rebuilt chain on ALL images, the 309 test images too (needs --chain-config or --partner-rows); on the 309 test images the rebuilt final_A is "
                     "0.104 score units per row from the published one and the blend 0.052 from the submitted file 802a698b (verify/RESULTS.md; a late score exists only for an earlier retrain, k = 2: private 0.23275 vs 0.23036)")
ap.add_argument("--chain-config", default=None, help="chain.json of partner_rebuild/adapter/run_chain.py (retrained networks, GPU): runs the rebuilt chain here for the files that need it")
ap.add_argument("--partner-rows", default=None, help="csv (image_id = input file name, pa_deg, fl_mm, mt_mm) written by an earlier run of the chain (partner_rows_input_names.csv); used instead of running the chain")
ap.add_argument("--pins", default=os.path.join(HERE, "params", "partner_pins.json"), help="sha256 pins of the partner's public dataset (hashes only)")
A = ap.parse_args()
if not 0.0 <= A.w <= 1.0:
    refuse("--w must be in [0, 1]")
if bool(A.ours) == bool(A.ours_build):
    refuse("give exactly one of --ours <csv> and --ours-build")
if (A.ours_weights or A.ours_new_rows) and not A.ours_build:
    refuse("--ours-weights / --ours-new-rows need --ours-build")
if A.ours_weights and A.ours_new_rows:
    refuse("--ours-weights and --ours-new-rows exclude each other")
out_dir = os.path.dirname(os.path.abspath(A.out))
os.makedirs(out_dir, exist_ok=True)
WORK = os.path.abspath(A.work or os.path.join(out_dir, "blend_work"))
os.makedirs(WORK, exist_ok=True)

# ---------------------------------------------------------------- 1. content lookup
idx = pd.read_csv(A.index)
h2orig = dict(zip(idx["sha256"], idx["image_id"]))
files = sorted(f for f in os.listdir(A.images) if os.path.isfile(os.path.join(A.images, f)))
if not files:
    refuse("no files in %s" % A.images)
_odd = [f for f in files if os.path.splitext(f)[1].lower() not in (".tif", ".tiff", ".png", ".jpg", ".jpeg")]
if _odd:   # the same extensions as ruler.list_images; a file of any other kind gets no row from our half, so the run would stop later with a less clear message
    refuse("%d files in %s are not .tif / .tiff / .png / .jpg / .jpeg (e.g. Thumbs.db, .DS_Store, .bmp); remove or convert them: %s" % (len(_odd), A.images, _odd[:10]))
name2orig, unknown, hash_of = {}, [], {}
for f in files:
    h = sha_file(os.path.join(A.images, f))
    hash_of[f] = h
    if h in h2orig:
        name2orig[f] = h2orig[h]
    else:
        unknown.append(f)
if A.partner_source == "rebuilt":
    pub_map = {}                       # published tables are not used at all
    need_rebuilt = list(files)         # the rebuilt chain takes every file, the known test images too
else:
    pub_map = dict(name2orig)          # known test images: published tables
    need_rebuilt = list(unknown)       # new images: rebuilt chain
if A.partner_source == "rebuilt" and not (A.chain_config or A.partner_rows):
    refuse("--partner-source rebuilt needs --chain-config <chain.json> (runs the rebuilt chain here) or --partner-rows <csv> (chain output of an earlier run)")
if A.chain_config and A.partner_rows:
    refuse("--chain-config and --partner-rows exclude each other")
rebuilt_possible = bool(A.chain_config or A.partner_rows)
fallback_files = []
if need_rebuilt and not rebuilt_possible:
    if A.new_image_fallback:
        fallback_files = list(need_rebuilt)
        need_rebuilt = []
        P("NEW-IMAGE FALLBACK (declared, off by default): %d input files are not in the public tables and no rebuilt chain was given; they get our row alone: %s" % (len(fallback_files), fallback_files[:10]))
    else:
        refuse("%d input files are not in the public measurement tables (new images need the rebuilt partner chain: pass --chain-config <chain.json> "
               "or --partner-rows <csv>, README; or --new-image-fallback for our row alone): %s" % (len(need_rebuilt), need_rebuilt[:10]))

# C1: the public solution's public dataset must be the pinned one before any of it is used
pins_report = check_partner_pins(A.public_repo, A.pins, need_tables=bool(pub_map))
P("partner dataset: %d pinned files checked (our pins + %d pins of their configs/C18.yaml): all match" % (pins_report["n_files_checked"], pins_report["n_in_c18"]))

STAGED = os.path.join(WORK, "public_images")
shutil.rmtree(STAGED, ignore_errors=True)
os.makedirs(STAGED)
src_of = {}
for f, o in pub_map.items():
    src_of.setdefault(o, os.path.join(os.path.abspath(A.images), f))   # identical bytes -> one staged file
for o, s_ in src_of.items():
    d = os.path.join(STAGED, o)
    try:
        os.symlink(s_, d)
    except (OSError, NotImplementedError):
        shutil.copy2(s_, d)
if pub_map:
    P("inputs %d files -> %d distinct test images staged under their original names (%d renamed); %d other files are not staged for the published build"
      % (len(files), len(src_of), sum(f != o for f, o in pub_map.items()), len(files) - len(pub_map)))
# The public build stage indexes all 309 test images and raises KeyError on a 5-image subset.
# A subset of the test images is completed from --public-test-folder (files matched by sha256, so names there do not matter);
# only the input files' rows are used afterwards. A full test folder never enters this branch (default output unchanged).
_all = set(h2orig.values())
if src_of and set(src_of) != _all:
    _need = _all - set(src_of)
    if not A.public_test_folder:
        refuse("--images holds %d of the %d test images; the public build stage needs all of them: pass --public-test-folder <competition test folder>"
               % (len(src_of), len(_all)))
    _add = {}
    for f in sorted(os.listdir(A.public_test_folder)):
        q = os.path.join(os.path.abspath(A.public_test_folder), f)
        if os.path.isfile(q):
            o = h2orig.get(sha_file(q))
            if o in _need: _add.setdefault(o, q)
    if set(_add) != _need:
        refuse("--public-test-folder lacks %d of the %d missing test images" % (len(_need - set(_add)), len(_need)))
    for o, q in _add.items():
        d = os.path.join(STAGED, o)
        try:
            os.symlink(q, d)
        except (OSError, NotImplementedError):
            shutil.copy2(q, d)
    P("subset input: %d further test images staged from --public-test-folder for the public build (their rows are not output)" % len(_add))
if not src_of and not need_rebuilt and not fallback_files:
    refuse("no input file has a partner row: none is a known test image and none can be rebuilt (use --new-image-fallback to get our row alone)")
if fallback_files and not src_of and not need_rebuilt:
    P("ALL-NEW FOLDER, no chain: every input file gets our row alone (declared --new-image-fallback); the output equals our half, nothing is blended")

# ---------------------------------------------------------------- 2a. published tables: public build stage (child process, inside WORK)
t, rc, FA, D = None, None, None, None
if src_of:
    REPO = os.path.join(WORK, "repo")
    shutil.rmtree(REPO, ignore_errors=True)
    shutil.copytree(A.public_repo, REPO)
    OUTP = os.path.join(WORK, "out")
    shutil.rmtree(OUTP, ignore_errors=True)
    os.makedirs(OUTP)
    D = os.path.join(OUTP, "final_A")
    LAY = os.path.join(OUTP, "test_layout.csv")
    args = ["--config", os.path.join(REPO, "configs", "final_A.yaml"), "--stage", "build", "--out", D,
            "--set", "paths.out_dir=" + json.dumps(D),
            "--set", "paths.test_layout=" + json.dumps(LAY),
            "--set", "paths.test_images=" + json.dumps(STAGED),
            "--set", "output.validate=false"]
    cmd = [sys.executable, "-c", "import sys; sys.path.insert(0, sys.argv[1]); from umud import run; raise SystemExit(run.main(sys.argv[2:]))",
           os.path.join(REPO, "src")] + args
    env = dict(os.environ, UMUD_REPO=REPO)
    P("RUN public build:", " ".join(args))
    p = subprocess.Popen(cmd, cwd=WORK, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        print("  | " + line, end="", flush=True)
    rc = p.wait()
    if rc not in (0, 3):
        refuse("public build failed with return code %d" % rc)
    FA = os.path.join(D, "final_A.csv")
    if not os.path.exists(FA):
        refuse("public build wrote no final_A.csv")
    P("public build return code %d (%s); final_A sha256 %s" % (rc, "byte-identical to their reference" if rc == 0 else "not byte-identical to their reference", sha_file(FA)))
    t = pd.read_csv(FA)
    if t["image_id"].duplicated().any():
        refuse("duplicate image_id in public final_A")
    t = t.set_index("image_id")
    miss = sorted(set(src_of) - set(t.index))
    if miss:
        refuse("public final_A lacks %d staged images: %s" % (len(miss), miss[:10]))

# ---------------------------------------------------------------- 2b. rebuilt rows (new images, or all images with --partner-source rebuilt)
rb, rebuilt_info = None, None
chain_err, chain_failure = None, None
if need_rebuilt:
    if A.partner_rows:
        rows_path = os.path.abspath(A.partner_rows)
        rebuilt_info = dict(how="partner-rows file", rows_file=rows_path, rows_file_sha256=sha_file(rows_path))
    else:
        cin = os.path.join(WORK, "chain_in")
        shutil.rmtree(cin, ignore_errors=True)
        os.makedirs(cin)
        for f in need_rebuilt:
            s_, d = os.path.abspath(os.path.join(A.images, f)), os.path.join(cin, f)
            try:
                os.symlink(s_, d)
            except (OSError, NotImplementedError):
                shutil.copy2(s_, d)
        cout = os.path.join(WORK, "chain_out")
        chain = os.path.normpath(os.path.join(HERE, "..", "..", "partner_rebuild", "adapter", "run_chain.py"))
        if not os.path.isfile(chain):
            refuse("rebuilt chain driver not found: %s" % chain)
        ctx = ["--context", "folder"] if A.partner_source == "rebuilt" else []   # forced rebuild of the test images: the folder alone is the set
        cmd = [sys.executable, "-u", chain, "run", "--config", os.path.abspath(A.chain_config), "--images", cin, "--out", cout, "--tag", "blend"] + ctx
        P("RUN rebuilt chain for %d files (context %s): %s" % (len(need_rebuilt), ctx[1] if ctx else "from the chain config", " ".join(cmd[3:])))
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, encoding="utf-8", errors="replace")
        for line in p.stdout:
            print("  | " + line, end="", flush=True)
        crc = p.wait()
        rows_path = os.path.join(cout, "partner_rows_input_names.csv")
        if crc != 0:
            chain_err = "rebuilt chain failed with return code %d" % crc
        elif not os.path.isfile(rows_path):
            chain_err = "rebuilt chain wrote no partner_rows_input_names.csv"
        else:
            try:
                cres = json.load(open(os.path.join(cout, "result.json"), encoding="utf-8"))
                _cfg = json.load(open(A.chain_config, encoding="utf-8"))
                _man = os.path.join(os.path.dirname(os.path.abspath(A.chain_config)), _cfg["refcache"], "MANIFEST.json") if _cfg.get("refcache") else None   # relative paths: relative to the config file
                rebuilt_info = dict(how="chain run here", chain_config=os.path.abspath(A.chain_config), chain_config_sha256=sha_file(A.chain_config),
                                    run_chain_sha256=sha_file(chain), refcache_manifest_sha256=sha_file(_man) if _man and os.path.isfile(_man) else None,
                                    context=cres.get("context"), rater_mode=cres.get("mode"), fasc_checkpoints=cres.get("fasc_checkpoints"),
                                    n_staged=cres.get("n_staged"), n_new_to_measure=cres.get("n_new_to_measure"), n_rows_out=cres.get("n_rows_out"),
                                    chain_skipped=cres.get("fallback_rows"), rows_file=rows_path, rows_file_sha256=sha_file(rows_path))
            except Exception as e:  # noqa: BLE001
                chain_err = "rebuilt chain output unreadable: %s: %s" % (type(e).__name__, e)
        if chain_err:
            # WHOLE-chain failure. Only the new images (the files that need the chain) are affected; the known test images keep the published tables.
            # With --new-image-fallback (and not --partner-source rebuilt, where the chain would stand in for the published rows) the new images get
            # our row alone, declared loudly, in result.json (chain_failure) and in the per-row sidecar (column note). Without the flag: REFUSED.
            if not (A.new_image_fallback and A.partner_source == "auto"):
                refuse(chain_err)
            P("!" * 100)
            P("NEW-IMAGE FALLBACK (declared): WHOLE REBUILT CHAIN FAILED (%s). All %d new images get OUR ROW ALONE (partner half not rebuilt). "
              "The known test images still come from the published tables. See the chain log above." % (chain_err, len(need_rebuilt)))
            P("!" * 100)
            fallback_files += need_rebuilt
            chain_failure = dict(reason=chain_err, files=sorted(need_rebuilt))
            need_rebuilt = []
            rebuilt_info = dict(how="chain FAILED, declared fallback", reason=chain_err)
    if not chain_failure:
        rb = pd.read_csv(rows_path)
        if list(rb.columns) != ["image_id"] + COLS:
            refuse("partner rows file columns %s != %s" % (list(rb.columns), ["image_id"] + COLS))
        if rb["image_id"].duplicated().any():
            refuse("duplicate image_id in the partner rows file")
        rb = rb.set_index("image_id")
        # files with identical bytes share one row (the chain lists the second copy as skipped)
        by_hash = {hash_of[f]: f for f in rb.index if f in hash_of}
        uncovered = []
        for f in need_rebuilt:
            if f in rb.index:
                continue
            g = by_hash.get(hash_of[f])
            if g is not None:
                rb.loc[f] = rb.loc[g]
            else:
                uncovered.append(f)
        if uncovered:
            if A.new_image_fallback:
                P("NEW-IMAGE FALLBACK (declared): the rebuilt chain gave no row for %d files; they get our row alone: %s" % (len(uncovered), uncovered[:10]))
                fallback_files += uncovered
                need_rebuilt = [f for f in need_rebuilt if f not in set(uncovered)]
            else:
                refuse("the rebuilt chain gave no partner row for %d input files (unsupported file, unknown device or missing row): %s "
                       "(--new-image-fallback gives such files our row alone)" % (len(uncovered), uncovered[:10]))
        if need_rebuilt and rb.loc[need_rebuilt, COLS].isna().any().any():
            refuse("missing value in the rebuilt partner rows")

# ---------------------------------------------------------------- 2c. our half of a mixed folder in two runs (--ours-build)
ours_info = None
if A.ours_build:
    BF = os.path.join(HERE, "build_final.py")
    tpl = os.path.abspath(A.public_test_folder or A.images)          # folder searched by sha256 for the 10 OCR word-template images
    known = [f for f in files if f in name2orig]
    new = [f for f in files if f not in name2orig]
    ours_dir = os.path.join(WORK, "ours")
    shutil.rmtree(ours_dir, ignore_errors=True)
    os.makedirs(ours_dir)

    def stage_dir(name, fl):
        d = os.path.join(ours_dir, name)
        os.makedirs(d)
        for f in fl:
            s_ = os.path.abspath(os.path.join(A.images, f))
            try:
                os.symlink(s_, os.path.join(d, f))
            except (OSError, NotImplementedError):
                shutil.copy2(s_, os.path.join(d, f))
        return d

    def run_bf(tag, args):
        cmd = [sys.executable, "-u", BF] + args
        P("RUN our half (%s): %s" % (tag, " ".join(os.path.basename(c) if c == BF else c for c in cmd[2:])))
        pr = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, encoding="utf-8", errors="replace")
        for line in pr.stdout:
            print("  | " + line, end="", flush=True)
        if pr.wait() != 0:
            refuse("our half (%s) failed: build_final.py returned a non-zero code" % tag)

    parts, ours_info = [], dict(mode="two runs", known_files=len(known), new_files=len(new), runs=[])
    if known:
        kd = stage_dir("known", known)
        full = len(set(name2orig[f] for f in known)) == len(set(h2orig.values()))
        kout = os.path.join(ours_dir, "ours_known.csv")
        a_ = ["--images", kd, "--out", kout, "--work", os.path.join(ours_dir, "known_work"), "--cache", os.path.abspath(A.ours_cache), "--t1088-pa-undo"]
        if not full:      # a subset of the test images: the folder statistics would move; frozen table + templates from the full folder (approximation, KNOWN_LIMITS.md)
            a_ += ["--frozen-anchors", "--ocr-template-images", tpl]
        run_bf("known test images, member cache" + ("" if full else ", subset: frozen anchors"), a_)
        parts.append(pd.read_csv(kout))
        ours_info["runs"].append(dict(tag="known", full_test_folder=bool(full), out_sha256=sha_file(kout)))
    if new:
        if A.ours_new_rows:
            nr = pd.read_csv(A.ours_new_rows)
            ours_info["runs"].append(dict(tag="new from --ours-new-rows", rows_file_sha256=sha_file(A.ours_new_rows)))
        elif A.ours_weights:
            nd = stage_dir("new", new)
            raw = os.path.join(ours_dir, "new_raw.csv")
            nout = os.path.join(ours_dir, "ours_new.csv")
            nw = os.path.join(ours_dir, "new_work")
            fz = ["--frozen-anchors", "--ocr-template-images", tpl]
            run_bf("new images, painter + measurer", ["--images", nd, "--out", raw, "--weights", os.path.abspath(A.ours_weights), "--work", nw, *fz])
            run_bf("new images, chain from the new member cache", ["--images", nd, "--out", nout, "--cache", os.path.join(nw, "member_cache"), "--t1088-pa-undo", *fz])
            nr = pd.read_csv(nout)
            ours_info["runs"].append(dict(tag="new --weights --frozen-anchors", out_sha256=sha_file(nout)))
        else:
            refuse("--ours-build: %d new images need --ours-weights <WEIGHTS_DIR> or --ours-new-rows <csv> (our own half cannot be made for them from the cache): %s" % (len(new), new[:10]))
        if list(nr.columns) != ["image_id"] + COLS:
            refuse("our rows for the new images: columns %s != %s" % (list(nr.columns), ["image_id"] + COLS))
        if set(nr["image_id"]) != set(new) or nr["image_id"].duplicated().any():
            refuse("our rows for the new images do not match the new files (%d rows for %d files)" % (len(nr), len(new)))
        parts.append(nr)
    comb = pd.concat(parts)
    if comb["image_id"].duplicated().any() or set(comb["image_id"]) != set(files):
        refuse("our half: the two runs overlap or miss files (%d rows for %d files)" % (len(comb), len(files)))
    A.ours = os.path.join(out_dir, "ours_combined.csv")
    comb.set_index("image_id").loc[sorted(files)].reset_index().to_csv(A.ours, index=False, lineterminator="\r\n")
    ours_info.update(combined=dict(path=A.ours, sha256=sha_file(A.ours)))
    P("our half: %d known rows (member cache) + %d new rows, concatenated -> %s sha256 %s" % (len(known), len(new), A.ours, ours_info["combined"]["sha256"][:8]))

# ---------------------------------------------------------------- 3. match by image_id, blend, round, write
o = pd.read_csv(A.ours)
if o["image_id"].duplicated().any():
    refuse("duplicate image_id in --ours")
o = o.set_index("image_id")
if list(o.columns) != COLS:
    refuse("--ours columns %s != %s" % (list(o.columns), COLS))
if set(o.index) != set(files):
    refuse("--ours rows do not match the input files: %d missing, %d extra"
           % (len(set(files) - set(o.index)), len(set(o.index) - set(files))))
rebuilt_set, fb_set = set(need_rebuilt), set(fallback_files)
source = {f: (SRC_PUB if f in pub_map else SRC_REB if f in rebuilt_set else SRC_NONE) for f in files}
assert all(f in pub_map or f in rebuilt_set or f in fb_set for f in files)
pub = pd.DataFrame({c: [float(t.loc[pub_map[f], c]) if source[f] == SRC_PUB else float(rb.loc[f, c]) if source[f] == SRC_REB else float(o.loc[f, c]) for f in files]
                    for c in COLS}, index=pd.Index(files, name="image_id"))   # not_rebuilt rows: our row alone (declared fallback)
pub = pub.loc[o.index]
for nm, X in (("ours", o), ("partner half", pub)):
    if not np.isfinite(X[COLS].to_numpy(float)).all():
        refuse("non-finite value in " + nm)
w = A.w
b = ((1.0 - w) * o + w * pub).round(4)
if len(b) != len(files) or not np.isfinite(b.to_numpy(float)).all():
    refuse("blend has missing or non-finite rows")
b.reset_index().to_csv(A.out, index=False, lineterminator="\r\n")   # same bytes layout as reference_outputs/BLEND50_clean.csv
PUBM = os.path.join(out_dir, "public_final_A_input_names.csv")
pub.reset_index().to_csv(PUBM, index=False, lineterminator="\r\n")
SIDE = os.path.join(out_dir, "partner_source_per_row.csv")
_side = pd.DataFrame({"image_id": list(o.index), "partner_source": [source[f] for f in o.index]})
if chain_failure:   # only in a run whose whole chain failed (declared fallback): one extra column names the reason for those rows
    _cf = set(chain_failure["files"]); _side["note"] = ["chain_failed" if f in _cf else "" for f in o.index]
_side.to_csv(SIDE, index=False, lineterminator="\n")
counts = {k: sum(1 for v in source.values() if v == k) for k in (SRC_PUB, SRC_REB, SRC_NONE)}
tab_sha = pins_report["files"].get("artifacts/candidates_v3/cache/test__v2.csv", "") if counts[SRC_PUB] else ""
P("partner half: %d rows from published tables%s, %d rows rebuilt, %d rows not rebuilt (our row alone) | mode %s | per row: %s"
  % (counts[SRC_PUB], (" (test__v2.csv sha256 %s, pinned)" % tab_sha[:12]) if tab_sha else "", counts[SRC_REB], counts[SRC_NONE], A.partner_source, SIDE))
if counts[SRC_REB] or counts[SRC_NONE] or A.partner_source == "rebuilt":   # C3: a mixed or forced-rebuild folder is listed row by row
    for f in o.index:
        if source[f] != SRC_PUB:
            P("  row %s: %s" % (f, source[f]))
if counts[SRC_REB]:
    P("NOTE: " + REBUILT_NOTE)
if A.partner_source == "rebuilt" and name2orig:
    P("NOTE: --partner-source rebuilt replaces the published partner rows of %d known test images by the rebuilt ones; this output will NOT equal the submitted file 802a698b." % len(name2orig))
REP = os.path.join(D, "final_A_report.json") if D else ""          # their own build report (difference to their scored reference file)
pub_ref = None
if REP and os.path.exists(REP):
    shutil.copy2(REP, os.path.join(out_dir, "public_final_A_report.json"))
    try:
        pub_ref = json.load(open(REP)).get("reference")
    except Exception as e:  # noqa: BLE001
        pub_ref = dict(error=str(e))

res = dict(w_public=w, w_ours=1.0 - w, rows=len(b), renamed_rows=int(sum(f != o_ for f, o_ in name2orig.items())),
           ours=dict(path=os.path.abspath(A.ours), sha256=sha_file(A.ours), built_here=ours_info),
           public_final_A=(dict(path=FA, sha256=sha_file(FA), child_return_code=rc, vs_their_reference=pub_ref) if FA else None),
           public_final_A_input_names=dict(path=PUBM, sha256=sha_file(PUBM)),
           output=dict(path=os.path.abspath(A.out), sha256=sha_file(A.out)),
           index=dict(path=os.path.abspath(A.index), sha256=sha_file(A.index)),
           public_repo_files={k: sha_file(os.path.join(A.public_repo, k)) for k in
                              ("configs/final_A.yaml", "configs/K25b.yaml", "configs/C18.yaml", "src/umud/run.py", "LICENSE")
                              if os.path.exists(os.path.join(A.public_repo, k))},
           partner_source=dict(mode=A.partner_source, counts=counts,
                               per_row={f: source[f] for f in o.index},
                               per_row_file=dict(path=SIDE, sha256=sha_file(SIDE)),
                               published_table_sha256=tab_sha or None,
                               partner_dataset_pins=pins_report,
                               rebuilt=rebuilt_info,
                               note_rebuilt=REBUILT_NOTE if (counts[SRC_REB] or A.partner_source == "rebuilt") else None),
           script_sha256=sha_file(os.path.abspath(__file__)))
if A.new_image_fallback:
    res["new_image_fallback_rows"] = sorted(fb_set)
if chain_failure:
    res["chain_failure"] = chain_failure
json.dump(res, open(os.path.join(out_dir, "result.json"), "w", newline="\n"), indent=1)
P("blend written %s sha256 %s | ours %s | partner half %s" % (A.out, res["output"]["sha256"], res["ours"]["sha256"][:8],
                                                              res["public_final_A"]["sha256"][:8] if res["public_final_A"] else ("none (our row alone)" if not counts[SRC_REB] else "rebuilt only")))
