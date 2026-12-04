# Verification results

What was checked, on which code, with which result. Every number names the private Kaggle kernel that produced it (kernel name, output folder in brackets where the same kernel ran several times). All kernels ran on CPU with internet off unless stated.
Short names are in [../GLOSSARY.md](../GLOSSARY.md); declarations are in [../KNOWN_LIMITS.md](../KNOWN_LIMITS.md).

**Which code version.** Sections 1-8 ran on earlier states of this repository. The final Kaggle runs (section 10, last table) ran on state `c0ff695d`; the published tree differs from it only in `.md` files, their lines in `SHA256SUMS.txt` and one `.gitignore` line. Since the first runs of section 10 (state `4e0b1032`) the code files changed only in comments, docstrings, one log message (the `ENCODER_WEIGHTS` line, section 10), help, print and error texts that no code reads, and the sha256 pins of code files inside `verify/*.py`; `CITATION.cff` and `codemeta.json` also changed. One change in behaviour: `run_all.sh` now compares an output by image content (`verify/compare_csv.py`) when its sha256 differs from the submitted file, so a renamed or shuffled test folder gives PASS and exit code 0; `reference_outputs/PB_CLEAN.csv` was added for that comparison. The `.py` files were compared with `ast.dump` after removing docstrings, the `.sh` files and `requirements.txt` line by line.

## 1. Submitted files, byte for byte, and renamed copies
| Check | Result | Kaggle run |
|---|---|---|
| every file of `SHA256SUMS.txt` matches | PASS | `umud-winner-verify`; final state: `umud-cpu-linux-check` [cpu-check-v3], 256 files, 0 bad |
| Stage A from `member_cache/`: PB_CLEAN | PASS, sha 7d36ee86 | same |
| Stage A with `--t1088-pa-undo` (our half) | PASS, sha 95beabc6, equal to `reference_outputs/PB_CLEAN_T1088undo.csv` | same |
| same with `--frozen-anchors`, full test folder | PASS, 95beabc6 (same bytes) | `umud-winner-verify` |
| blend 0.5 / 0.5 with the public solution's `final_A` (their build stage run in the kernel) | PASS, **802a698b**, equal to `reference_outputs/BLEND50_clean.csv` | `umud-cpu-linux-check` [cpu-check-v3] |
| public-solution `final_A` as built there | sha 4178ed22 (their published file); their build returns code 3 (their stored reference differs in one FL cell by 1e-4; distance 9.0e-9 su) | same |
| blend with `--new-image-fallback` on the test folder | same bytes 802a698b (the flag changes nothing on known images) | `umud-winner-verify` |
| renamed and shuffled copy of the 309 images: our half and blend equal by content | PASS, max difference 0 | `umud-winner-verify`, `umud-winner-ocr-cache-check` |
| `run_all.sh` with the default `--cache`, templates and Siemens median rebuilt at run time | PASS: 7d36ee86, 95beabc6, 802a698b; 17 of 17 checks (3-image subset stops without `--ocr-template-images`; 30-image subset with `--frozen-anchors` equals the old code) | `umud-winner-ocr-cache-check` (265 s) |
| the GPU option leaves the CPU default painting unchanged: 12 map PNGs of 6 images byte-equal | PASS | `umud-winner-cpu-default-check` |

## 2. From raw images with the weights
| Check | Result | Kaggle run |
|---|---|---|
| Stage B, CPU float32 paint + measure of 309 images (9479 s) | sha b4569bad (PB_CLEAN) | `umud-winner-verify-raw`; again in `umud-e2-raw-renamed` [e2-v2] |
| our half from that cache (`--t1088-pa-undo`) | **8cdea983**, 0.0055 su from 95beabc6 (public score 0.21214 against 0.21202) | same |
| blend from CPU maps against 802a698b | sha 233da0fd, 0.0027 su | same |
| `--paint-device cuda --paint-amp fp16` on a Tesla T4 | our half 06bf3e72: 0.00197 su from 95beabc6 (max 0.0227, 21 rows above 0.005); blend 0.00099 su from 802a698b (max 0.01135); not byte-exact | `umud-winner-gpu-rebuild` (5617 s) |
| 20-image subset of all six layouts, renamed and shuffled, equals the run under original names | PASS, max difference 0; equals the full-folder run with the same frozen anchors (max difference 0) | `umud-e2-raw-renamed` [e2-v2] |
| the same subset against a full CPU run with its own folder statistics (information only) | mean 0.00215 su, max row 0.0058 | same |
Member drift of the GPU repaint (largest per-image change in one member): V3 47.7 mm, V2 12.2 mm, N1 6.7 mm, H0 and R 2.38 mm. A few fragile frames have two stable fibre readings, and scene medians then move the whole 5-frame scene. Byte-exact output needs the shipped `member_cache/`.

## 3. Refits of the frozen parameters
| Check | Result | Kaggle run |
|---|---|---|
| member cache rebuilt from the original GPU maps (`--maps`), anchors, index, fallbacks | anchors and index byte-identical; our half 5467cfac: 3 of 309 rows differ (max 0.0007 deg, 0.0015 mm, MT equal; mean 5.6e-7 su); blend mean 2.6e-7 su | `umud-refit-r1` (5517 s; needs private GPU maps) |
| expert PA refit | 9 of 9 checks; refit file 87ea68b6 is 0.00215 su from 95beabc6 | `umud-refit-r2a` |
| NeuAge refit | 10 of 10 checks; all refits together 0.0152 su from 95beabc6 (G6C 0.0145, PA 0.00215, FL/MT 0.000278, PEXT 0.0000299) | `umud-refit-r2b` |
Mechanism of the 3-row difference: from the same averaged GPU maps the Windows laptop reproduces the shipped member values exactly; the Kaggle machine moves 6 images at float level. Likely cause (not proven): AVX-512 dispatch in numpy on the Kaggle CPU.
The calibrators can thus be refitted from the label tables to within 0.015 su, not byte for byte. The refit kernels need private inputs and are provenance only.

## 4. The public-solution half rebuilt with our retrained networks
Why: the public solution's weights are not public, so for new images the pipeline needs retrained networks (`KNOWN_LIMITS.md` section 2). This part is not in the submitted file. Distance = mean su per row between two files over the 309 rows.
| Item | Result |
|---|---|
| Trained | 24 fascicle U-Net++ checkpoints (rented RTX 3090); apo v2 and orientation networks on Kaggle T4 x2 (apo seeds s0-s2, orient s0-s2; the apo s2 run failed the public solution's own fold gate, Dice 0.655 / 0.660 against 0.7, and was not used). Patches to their scripts: float32 checkpoint copy (their fp16 checkpoints overflow the BatchNorm variance), skip of the unused apo-v2 maps, 4 workers for 1 GPU, `cudnn.benchmark` off, paths from environment variables. Their measure and build stages run unchanged |
| Single retrain / 17 batch checkpoints (mean, min) | 0.11779 / 0.1295, 0.11516 |
| First pick, fascicle k = 2 average (superseded), `final_A` sha 632a3459 | 0.10768 su; its blend 542a7942 is 0.05384 su from 802a698b; **late submission: public 0.19934, private 0.23275** (submitted file 0.19632 / 0.23036) |
| Shipped pick, fascicle k = 5 {1042, 50, 54, 60, 42}: frozen offsets; k = 1 / 2 / 3 / 5 / 24 | 0.10964 / 0.10837 / 0.11280 / **0.10692** / 0.12616 |
| + apo average (s0, s1) + orient average (s0, s1, s2) | 0.10493 |
| same, error model fitted on the public solution's published benchmark tables (**shipped**) | **0.10412** (PA 0.0212, FL 0.0789, MT 0.0040 per column); blend with our half **0.05206** su from 802a698b. No leaderboard score exists for this pick |
| Preregistered 24-checkpoint output ensemble (not adopted) | 0.102449 against 0.104125 for the pick under the same settings |
| Control that could have failed | blending the published `final_A` with our half gives 802a698b again (true) |
Environment sweep (their script, seed 42, Kaggle T4 x2): torch 2.11 with `cudnn.benchmark` off is deterministic (two runs bit-identical) but 0.14674 su from the published file; torch 2.10 and 2.9.1 with `benchmark` on are not bit-identical (0.13220-0.14855). All T4 runs sit at 0.13-0.15 su, RTX 3090 runs at 0.11-0.12; two runs of one setup differ by about 0.08 su. Retraining cannot recover their weights.
Pick rule: closest to the published `final_A` on the 309 rows, written before the results, amended once after seeing results (to the frozen-offset mode), optimistic by design (`KNOWN_LIMITS.md` section 2).

## 5. Public-solution-source switch and the real chain
| Check | Result | Run |
|---|---|---|
| mixed folder (309 renamed and shuffled + 3 new), local, Windows, 32 of 32 checks: K0 equals 802a698b except 1 cell by 0.0001; no chain: REFUSED; with fallback the 309 rows equal K0 byte for byte; forced rebuild 0.05206 su from 802a698b; one changed byte of the public-solution table: REFUSED; our half in two runs equals 95beabc6 by content | PASS | `verify/h1_mixed_folder_check.py` (laptop; `resource` stubbed) |
| first chain proof on 309 images, T4 + CPU, for an earlier pick (k = 5 only) | fascicle and orientation maps exact; apo-fix maps within 1 grey level (strict gate failed); strict file gate failed at 1e-4 (mean 8.8e-8 su); renamed and shuffled run byte-identical; 40 new training images gave finite rows inside bounds; 20 of 60 sampled images were of a layout outside the public solution's six and got fallback rows. Probable cause: 1-grey-level differences of the CPU apo fix between two Kaggle machines | `umud-chain-proof` (11440 s) |
| 60 competition training images, mixed folder through `--ours-build --ours-weights --new-image-fallback` | 20 of 20 checks: 48 of the six layouts, 8 of another layout, 4 unmeasurable (3809 files scanned, 0 identical to a test image); the 309 blended rows equal 802a698b (max 0); our half equals 95beabc6 by content; 4 fallback rows as planned; twice renamed and shuffled, equal by content | `umud-e4-newimg` [e4-v3] (4441 s) |
| real chain on a mixed folder (CPU) | 56 of 56 checks, gates V1-V7 pass: the 309 rows equal 802a698b byte for byte in every mixed run; 6 new images rebuilt by the real chain; 3 unknown-layout or fuzz files got our row alone; a whole-chain failure is REFUSED without the flag. The real chain ran twice; the other mixed runs reused its stored result (a memo shim: 5 cache misses, of which 2 were the real runs and 3 the deliberate K4c failures; 3 cache hits). Orientation ran as the declared CPU float32 variant (`UMUD_ORIENT_CPU=1`; torch 2.11.0+cpu, 4 CPUs) | `umud-chain-h1-cpu` [h1cpu-v1] (7912 s of 39600 s) |

## 6. Final CPU check of the whole repository state c923e4c2 (Kaggle Linux, internet off)
`umud-cpu-linux-check` [cpu-check-v3], ALL_PASS in 3509 s: 256 files, 0 bad; `run_all.sh` rc 0 with 7d36ee86 / 95beabc6 / 802a698b; 41 checks of `h1_mixed_folder_check.py`, 0 failed; K0 control equals 802a698b (0 cells differ); K5 forced rebuild 0.05206 su from the submitted file; the public solution's `final_A` built there has sha 4178ed22.

## 7. Scripts
Public inputs only: `compare_csv.py`, `verify_kernel.py`, `h1_mixed_folder_check.py`, `cpu_default_paint_check.py`, `gpu_rebuild_kernel.py`, `newimg_check_kernel.py`, `ocr_cache_fix_check.py` (the kernel scripts read `/kaggle/input`). `refit_r1_kernel.py`, `refit_r2_kernel.py`, `refit_r2b_kernel.py` need private inputs.
`ocr_cache_fix_check.py` is the script of one run on an earlier state, kept as the record of that run.

## 8. Summary of the last Kaggle runs (state c923e4c2)
| Kernel (folder) | Verdict | Time |
|---|---|---|
| `umud-cpu-linux-check` (cpu-check-v3) | ALL_PASS, 802a698b / 95beabc6 / 7d36ee86 | 3509 s |
| `umud-e4-newimg` (e4-v3) | ALL_PASS, 20 checks | 4441 s |
| `umud-chain-h1-cpu` (h1cpu-v1) | PASS, 56 checks | 7912 s |
| `umud-e2-raw-renamed` (e2-v2) | ALL_PASS, 10 rows | 11707 s |

## 9. This version (1.0.0), local checks (Windows 11, CPU, Python 3.13.3; not Kaggle runs)
The blend step needs Linux. Here the POSIX module `resource` was replaced by a 6-line stub on `PYTHONPATH` (test harness only), so the blend result below can show the known one-cell, 0.0001 effect. The Kaggle runs of this version are in section 10.
| Check | Result |
|---|---|
| `sha256sum -c SHA256SUMS.txt`; `py_compile` of all 54 `.py` files; `bash -n` of `run_all.sh` and both `run_remote.sh` | 0 failures |
| clean virtual environment built only from `requirements.txt` (CPU torch index), then `bash run_all.sh <TEST> <PUB> out` | PB_CLEAN 7d36ee86 PASS; PB_CLEAN_T1088undo 95beabc6 PASS; blend 571c144d = 802a698b except one cell: IMG_00294.png FL 76.8832 against 76.8833 (the declared effect). |
| `verify/compare_csv.py` on that blend | `MATCH: 1 cell(s) differ, largest 0.0001`; with `--tol 0` it prints `DIFF` and exits 1; on our half `MATCH: identical` |
| renamed, shuffled copy of the 309 images (`scan_NNNN.TIF`): `compare_csv.py --images` maps files back by content (`run_all.sh` does this itself since the final version) | our half `identical`; blend 1 cell by 0.0001 (the same cell) |
| folder of only new images (3 training images), `--new-image-fallback`, no chain: before the fix `REFUSED ... nothing to blend`; after the fix rc 0 and the output equals our rows (sha equal to `--ours`); without the flag still REFUSED | PASS |
| the same with `--ours-build --ours-weights` pointing at the public weights folder (3 images painted on CPU) | rc 0; output equals `ours_combined.csv`; 3 rows `not_rebuilt` |
| fuzz folder (35 files: odd layouts, grey and 16-bit files, zero-byte and random-byte files, comma, accent and CJK names, renamed test images), our half with `--weights --frozen-anchors`, and `blend_public.py --ours-build --ours-weights --new-image-fallback --public-test-folder` | rc 0 for both; 35 rows each; both outputs byte-identical to the outputs of the previous version (942ebc68, 186d6a8b) |
| `verify/h1_mixed_folder_check.py` (309 renamed + shuffled + 3 new images, stored rows for K5) | `ALL_PASS`, 41 checks, 0 failed; K0 equals 802a698b except the one 0.0001 cell; K4 (real chain) and K9 (weights through the chain) skipped: they need the chain config and a GPU or the CPU variant |
| the real chain on 2 new images (the laptop had no Tesseract installed, so the public-solution OCR step of this run is not a reference; the Kaggle run with Tesseract 5.3.4 is in section 10), run from the repository root with `partner_rebuild/adapter/chain.public.json` as shipped (its relative paths are taken relative to the config file; the data and weights folders are the public layout of README section 1; `UMUD_ORIENT_CPU=1`; nothing replaced) | rc 0 in 1301 s; 311 staged, 2 measured, 2 rows out, no fallback row; fascicle stage 5 checkpoints; apo fix of both retrains `reproduction ok=True`; orientation stage of 3 retrains ran as the CPU float32 variant |

## 10. This version, Kaggle CPU runs (state `4e0b1032`, Linux, 4 cores, Python 3.13.18, no GPU)
The log line `ENCODER_WEIGHTS ... NONE (no pretrained encoder weights; parameters come from the checkpoint loaded next, if any)` is printed when a network is built, before the trained checkpoint is loaded (`code/final/members.py` lines 71-73). In the runs of the earlier states the text read `NONE (random init, smoke only)`.
| Check | Result | Kaggle run |
|---|---|---|
| every file of `SHA256SUMS.txt` matches | PASS, 248 files, 0 bad | `umud-cpu-linux-check` [cpu-check-v5] |
| `bash run_all.sh <TEST> <PUB>` | rc 0; PB_CLEAN 7d36ee86, PB_CLEAN_T1088undo 95beabc6, blend 802a698b (all equal to the submitted files) | same |
| mixed-folder check `verify/h1_mixed_folder_check.py` (309 renamed and shuffled test images + 3 extra training images; 41 checks, 0 failed). The fuzz files and the unknown-layout image ran in `umud-chain-h1-cpu` [h1cpu-v1], on an earlier state (sections 5 and 8) | 0 failed checks | same |
| README section 3 (new images) as a host would run it: `pip install -r requirements.txt`, weights from the public dataset, `chain.public.json` as shipped, 309 renamed and shuffled test images + 5 renamed training images, `blend_public.py --ours-build --ours-weights --chain-config --new-image-fallback`; 3260 s | PASS for: pip install; Tesseract 5.3.4; folder of 314 files; rc 0; the 309 test rows equal 802a698b (`compare_csv.py --tol 0`: identical); the 5 new rows `rebuilt`, none from the fallback, finite and inside bounds; chain called with the relative config path; apo reproduction ok for both retrains and the orientation stage ran (CPU variant) for the 3 retrains; time limit not reached | `umud-host-iii` [host-iii-v1] |
| the weights check of the README at that time, `cd weights && sha256sum -c ../partner_rebuild/weights_SHA256SUMS.txt` | failed (0 OK) because `weights/` was a symbolic link and `..` resolved to the real parent folder; the files are fine. The README now has `(cd weights && sha256sum -c SHA256SUMS.txt)` (rc 0, 35 OK in both final runs below) | same |
| `--partner-source rebuilt` on the 309 renamed test images, real chain on CPU (4 cores, torch 2.11.0+cpu, Tesseract 5.3.4; 25988 s) | rc 0; all 309 rows rebuilt (0 from the published tables, 0 from the fallback); the rebuilt blend is **0.05212 su** from the submitted file 802a698b over 309 rows. Its weights-check step failed for the same symlink reason as above; the chain's own sha256 checks of every checkpoint passed | `umud-host-iii-rebuilt` [host-iii-rebuilt-v1] |

### Final runs on state `c0ff695d` (the final Kaggle runs; the published tree differs from it only in `.md` files, their lines in `SHA256SUMS.txt` and one `.gitignore` line; Kaggle CPU, Linux, 4 cores, Python 3.13.18, Tesseract 5.3.4; run_seed = the seed of the random file names, order and training images)
| Kaggle run | Verdict | Seconds | What it checked |
|---|---|---|---|
| `umud-cpu-linux-check-r1` (seed 1) | ALL_PASS | 1025 | 249 files, 0 bad; `run_all.sh` rc 0 with 7d36ee86 / 95beabc6 / 802a698b; `run_all.sh` on a renamed, shuffled copy with seeded random names: rc 0, three PASS lines, `compare_csv.py --tol 0` reports `MATCH: identical` for PB_CLEAN, PB_CLEAN_T1088undo and the blend; mixed-folder check 41 checks, 0 failed (3 extra training images: image_0347, image_0677, image_0680) |
| `umud-cpu-linux-check-r2` (seed 2) | ALL_PASS | 850 | the same, other names and other extra training images (image_0114, image_0510, image_1019) |
| `umud-host-literal` (seed 1) | PASS, every gate | 4238 | README.md followed command by command from a shell: `sha256sum -c SHA256SUMS.txt` 249 OK; Tesseract 5.3.4; the pip line; the kaggle downloads; weights check rc 0, 35 OK; `bash run_all.sh <TEST> <PUB>` rc 0, three PASS lines; the same on the renamed, shuffled folder: rc 0, three PASS lines; the section 3 command on the mixed folder: rc 0, the 309 test rows identical to 802a698b, the 5 new rows from the rebuilt chain |
| `umud-host-iii-r1` (seed 1) | PASS, every gate | 4000 | README sections 1 to 3 as a host: pip install; Tesseract 5.3.4; weights check `(cd weights && sha256sum -c SHA256SUMS.txt)` rc 0, 35 OK, list identical to `partner_rebuild/weights_SHA256SUMS.txt`; 309 renamed test images + 5 renamed training images; rc 0; the 309 rows equal 802a698b (`compare_csv.py --tol 0`: identical); the public half of the 5 new rows rebuilt by the chain (none from the fallback), finite and inside bounds; our half measured 2 of the 5, and 3 are from a scanner layout not in the ruler table and got the declared fallback row (`KNOWN_LIMITS.md` section 6); chain called with the relative config path; apo reproduction ok for both retrains and the orientation stage ran as the CPU variant for 3 retrains |
| `umud-host-iii-r2` (seed 2) | PASS, every gate | 3813 | the same, with other random names, other order and 5 other training images |
| `umud-host-fresh-env-r1`, `-r2` (seed 1) | PASS, every gate | 3038, 4021 | the host scenario in a new virtualenv that holds only pip: `pip install -r requirements.txt` rc 0, all 12 pins at the pinned version, `pip check` clean; then as `umud-host-iii-r1`: the 309 rows identical to 802a698b, the 5 new rows from the rebuilt chain |
| host GPU run (Vast.ai, 1 RTX 3090, Python 3.12.3, 8 CPU threads) (seed 1) | PASS, every gate | 3513 | README sections 1 to 3: the pip line, then the CUDA example of section 3 (torch 2.11.0+cu126); weights check 35 OK; `bash run_all.sh` rc 0, three PASS lines; scenario (iii) on the GPU and again with the CPU pip line: on both, the 309 renamed test rows identical to 802a698b and the 5 new rows from the rebuilt chain; the orientation stage ran on the GPU (0 CPU-variant lines); new rows GPU against CPU: largest difference 0.008 mm (FL), mean 0.0001 su |
| `umud-host-iii-rebuilt-r2` (seed 2, state `da8dae05`, same chain code) | PASS, every gate | 24060 | `--partner-source rebuilt` on the 309 renamed test images with other random names and order: rc 0; all 309 rows rebuilt (0 from the published tables, 0 from the fallback); 0.05212 su from 802a698b; weights check rc 0, 35 OK |

