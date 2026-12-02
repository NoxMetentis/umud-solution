# UMUD Challenge: method description (team NoxMetenis)

Version 1.0.0; the method is unchanged since the final submission of 14 Nov 2026. Competition: Kaggle
"UMUD Challenge: Muscle Architecture in Ultrasound Data". Licence: GPL-3.0-only. All paths are relative to the repository root.
Short names (PA, FL, MT, su, G6C, PEXT, T1200, ...) are defined in [GLOSSARY.md](GLOSSARY.md); every declaration is in [KNOWN_LIMITS.md](KNOWN_LIMITS.md).

## 1. Summary
- Input: one B-mode ultrasound image of a skeletal muscle. Output: pennation angle (PA, deg), fascicle length (FL, mm), muscle thickness (MT, mm).
- Method: two segmentation U-Nets paint aponeurosis and fascicle probability maps. A geometric measurer reads PA / FL / MT from the maps
  in true millimetres (scale from the on-screen ruler). Ten measurer variants ("members") are calibrated, gated and averaged by a fixed chain,
  then a few per-device rules are applied. No model is trained on PA / FL / MT labels of the competition (there are none in train).
- The final files are made by one command: `python code/final/build_final.py --images <folder> --out <csv> [--weights <dir>] [--t1088-pa-undo]`
  (all three submitted files with sha256 checks: `bash run_all.sh <TEST> <PUB>`; see the README).
- Public leaderboard: PB_CLEAN 0.21402 (sha 7d36ee86), PB_CLEAN + T1088 PA undo 0.21202 (sha 95beabc6),
  the same file rebuilt from raw images on a Kaggle CPU kernel 0.21214 (sha 8cdea983).
- **Final file: fixed 50/50 blend with the public clean solution final_A (GPL-3.0), LB 0.19632 (sha 802a698b).**
  Declaration, credit and reproduction: section 9.

## 2. Pipeline (code/final)
1. **Ruler** (`ruler.py`): the image layout is recognised by exact size, colour mode and file extension (`.tif` = `.tiff`).
   Six test layouts: Siemens 1200x800 tif, Telemed 1200x800 tif ("T1200"), Telemed 1088x644 tif ("T1088"), Philips Lumify 1200x800 png,
   and two small bottom-tick layouts. Pixels per mm are read from the ruler ticks, and the picture area (ROI) from the screen.
   **Scene groups** are found from picture content only (thumbnail difference, same layout and scale), never from file names or order:
   the 309 test images form 197 groups (28 Telemed scenes of 5 near-identical frames, 169 single images).
2. **Muscle tag** (`tags.py`): the on-screen word (VL / RF / GM) on Siemens and Lumify screens is read by template matching
   (10 word templates, cut at run time from 10 competition test images found by the sha256 of their bytes; `params/ocr_proto.json`
   holds only the sha256, ROI, crop box and template sha256, no pixels). No file name is used.
3. **Painter** (`members.py paint`, Stage B): apo map = round-1 U-Net (`apo_best.pt`, tu-convnext_small, size 768);
   fasc map = rounded mean of two round-2 U-Nets (`v2_fasc_best.pt`, tu-convnext_small + stem skip, 1024; `v3_fasc_best.pt`,
   tu-efficientnetv2_rw_s + stem skip, 1024); prediction at the original size, padded to a multiple of 32, horizontal-flip TTA.
4. **Members** (`measure40.py`, `members.py build_cache`): 12 measurer configurations x 2 trees (T_off, T_F = aponeurosis rescue),
   plus a texture PA (structure tensor), the R member blend, fibre candidate lists for T1200 and FL end reads.
   The outputs form a content-addressed **member cache** (keyed by the sha256 of each image file).
5. **Chain** (`lib_chain.py Tree.run`): frozen per-member calibrators, physical consistency fallbacks (N2/N3), support gate (N4),
   quality gate (P1), scene median (P3), 11-member level-neutral ensemble, F1 shrink fixes, survival add-back, Siemens GM/RF PA shift.
6. **Tail** (`lib_chain.tail`): G6C joint PA-FL correction, Lumify PA stretch (G6CL), T1200 ratio-cut guard (G6C5),
   T1200 FL read at half-way depth (D1), T1200 PA shift (D1_PA).
7. **Bundle** (`lib_chain.bundle`): T1088 FL straight-aponeurosis top-up (PEXT), T1200 FL scene mean (PPOOL) -> **PB_CLEAN**.
8. Option `--t1088-pa-undo`: on T1088 rows only, PA += undo of two chain steps (calibrator click indicator and the FL-term clip),
   computed from this run's own chain stages -> **PB_CLEAN_T1088undo**.

Stage A (default) reads step 3-4 results from the shipped member cache; Stage B (`--weights <dir>`) paints and measures from the raw
images and writes its own member cache. Both share steps 5-8 byte for byte.

## 3. Data used
| Data | Use | Licence / status | In repo |
|---|---|---|---|
| Competition training masks (aponeurosis 1048, fascicle 2761 with duplicates) | train the 3 painter U-Nets | CC BY-NC-SA (competition) | no (not redistributed) |
| UMUD Expert Analysed Benchmark (OSF), 35 images x 7 experts ("expert35") | calibrators (PA, FL, MT), G6C Sigma/tau2, PEXT k*, F1 shrink b, PHYS_FL_RATIO, gate constants | CC-BY-4.0 | `labels/expert35_clean.v001.csv` (derived table) |
| NeuAge Young/Old annotated set (UMUD OSF) | FL and MT calibrators; half A for G6C and PEXT | CC-BY-4.0 | not shipped (derived key, sha a253249b; the source is public on OSF) |
| **Our own manual labels of test images** (declared external data) | see 3.1 | own work, released with the package | `labels/user_test.v002.csv`, `labels/user_test_paclick.v001.csv` |
| Public Kaggle notebooks (eason374, anat399, vera451) and Ritsche et al. 2022 (literature) | size gate behind the Siemens GM / RF PA shift (literal constants only) | public | constants in `lib_chain.py` |
| ImageNet-pretrained encoders from timm (`convnext_small.in12k_ft_in1k`, `efficientnetv2_rw_s.ra2_in1k`) | painter initialisation | Apache-2.0 (timm pretrained configs) | downloaded by timm at training time |

### 3.1 Hand labels of test images (declared)
One team member labelled test images by hand with our label tool (not shipped; it only writes click tables). These labels are **never copied to an output row**.
They enter the prediction only as fitted coefficients:
- `labels/user_test_paclick.v001.csv` (sha dc748d49): 28 PA clicks on test images, inside the PA calibrators (`params/calib/*/g1/*.json`,
  `params/calib/T_off/g1f0/*.json`), with a fitted labeller-vs-expert shift of -1.36 deg; test rows use indicator 0 (expert rater).
- `labels/user_test.v002.csv` (sha 0b38e804): 80 MT labels inside the MT calibrators; per-layout medians in
  `measure40.LAYOUT_FALLBACK` (used only when a measurement is impossible; in the test set only 5 frames of one T1200 scene in tree T_off,
  which reach PB_CLEAN only through the G6C delta) and in the step-4 safety net (`GLOBAL_FALLBACK`, never used on the test set).
- The raw clicks behind these tables (clicks.jsonl, measures.csv per labelling session) are kept by the team and are not in this package.
- Some leaderboard-informed selections below were also checked against these labels (stated per item).
- Measured effect of removing these labels (label-free refit; our half 0.155 su per row, the blend 0.077 su; MT labels and OCR templates 0; LAYOUT_FALLBACK 0.0006 su; G6C 0.0055 su; Lumify at most 0.0034 su) and the benchmark comparison: `KNOWN_LIMITS.md` section 4.

## 4. Hand-set constants and their sources
All files are in `code/final/params/` (made by `code/final/offline/freeze_params*.py`, not on the prediction path); declaration in
`code/final/params/PARAMS.md` (lineage table in an internal run folder, not shipped).

| Constant | Value | Source |
|---|---|---|
| Per-member calibrators (40 + 10 JSON files) | fitted | PA: expert35 + 28 PA clicks; FL: expert35 + NeuAge; MT: expert35 + NeuAge + 80 MT labels |
| G6C Sigma (2x2), tau2 | `g6c.json` | 75 expert images (expert35 + NeuAge half A) |
| PEXT k* | 0.8846 | mean of expert35 (0.7470) and NeuAge-A (1.0222) raw slopes |
| OCR word templates | 10 crops | from 10 test images whose on-screen word was read by eye (pictures of screen words, no label value); cut at run time, see section 2 |
| R_G1 anisotropy | Siemens 1.12, Lumify 0.84, T1200 0.907 | physics (icon aspect, probe footprint) |
| SUPPORT_MAX, Q_THR | 150.5972, 0.8583 | stored chain constants (expert data) |
| PHYS_FL_RATIO | 1.0696 | expert data |
| F1 shrink b | 0.897 | expert keys |
| Siemens RF / GM PA shift | -0.7272 / -0.6823 deg | literal size gate (public notebooks + literature) |
| Lumify PA stretch | 0.933 / 0.846 | calibrator sd ratios (label-free) |
| T1200 FL depth factor | 0.5 | **leaderboard-informed** (below) |
| T1200 PA shift | -0.54 deg | slope-excess mechanism at the LB-informed depth (**leaderboard-informed**) |
| LAYOUT_FALLBACK / GLOBAL_FALLBACK | per-layout medians | 80 hand labels (declared, fallback only) |
| Ruler width priors (`width_mm`) | per layout | self-calibrated consistency priors measured on the 309 test images (no label) |
| Scene grouping thresholds | 14.0 / 16.0 | test neighbours <= 6.74, unrelated >= 18.17 (picture statistics, no label) |

### 4.1 Leaderboard-informed choices
All are **global per-device or per-layout** choices; none is a per-image or per-scene value. They were confirmed or selected after seeing
public leaderboard scores. No value is fitted automatically to
leaderboard scores.
- **K1 / R_G1 anisotropy** (Siemens 1.12, Lumify 0.84, T1200 0.907). Values from physics; adopting the stretch was confirmed on the board (0.288 vs 0.306).
- **PB bundle** (PEXT T1088 top-up, PPOOL T1200 scene mean). Label-free rules, adopted after a pre-registered leaderboard band.
- **G6CL** (Lumify PA stretch 0.933 / 0.846). Label-free factor, selected after hand labels and a leaderboard score.
- **T1200 FL depth factor 0.5**: chosen after a full-shallow-depth probe on the board (a constant for the whole layout: 18 scenes of 5 frames, 90 of the 309 test images).
- **T1200 PA -0.54 deg**: the size comes from a slope-excess mechanism, evaluated at the LB-informed depth; the lever was first found by
  leaderboard probes (same layout: 18 scenes, 90 images; T1088 is 10 scenes, 50 images).
- **`--t1088-pa-undo`**: the search for a T1088 PA defect was prompted by T1088 PA bracket probes on the board. The size is not a board value:
  it is the chain's own two undone steps (mean +1.09 deg on the test folder), with no tuning. A leave-one-scene-out check held (+0.92..+1.14).
- Options `--tel-pool` and `--sie-refit` exist in the code but are OFF and in no submitted file (`--sie-refit` failed its pre-registered bar).

## 5. Painter weights and public code credits
| Item | sha256 (prefix) | Notes |
|---|---|---|
| `apo_best.pt` (214 MB) | e1c31246 | round-1 aponeurosis U-Net, tu-convnext_small, size 768 |
| `v2_fasc_best.pt` (215 MB) | cb222572 | round-2 fascicle U-Net, tu-convnext_small + stem skip, size 1024 |
| `v3_fasc_best.pt` (97 MB) | 6a61b86d | round-2 fascicle U-Net, tu-efficientnetv2_rw_s + stem skip, size 1024 |

Trained on the competition training masks from ImageNet encoders on a rented RTX 3090 (`painter_training/round1_apo`, `painter_training/round2_fasc`,
`run_remote.sh`, MODE=round2 for v2/v3; provenance in `painter_training/TRACE.md`).
Libraries: PyTorch (BSD-3-Clause), segmentation-models-pytorch 0.5.0 (MIT), timm 1.0.26 (Apache-2.0), NumPy, SciPy, pandas (BSD),
Pillow (HPND). Public notebooks named in section 3 are credited for the Siemens GM/RF size gate; the Siemens nominal picture width
(57.5 mm) was cross-checked against a public notebook (AmbrosM). Our code is released under GPL-3.0-only.

## 5b. The public-solution half on new images: retrained networks (not part of the submitted file)
The submitted file reads the public solution's published tables for the 309 test images; their networks are not public. For other images we run their
published pipeline with networks we retrained from their published training scripts (`kaggle/fascicle_unetpp_384`, `kaggle/apo_v2`, `kaggle/fasc_orient_v1`).
- Recipe: fascicle U-Net++ (resnet34, 384) checkpoints trained on rented RTX 3090 GPUs (24 in the final pool); aponeurosis (apo) and orientation networks trained on
  Kaggle T4 GPUs from several seeds. Training is not bit-deterministic; retrains differ from their weights by about 0.08 su, which retraining cannot close (`verify/RESULTS.md`).
- Pick: map average of the 5 fascicle checkpoints with the smallest mean distance to the published `final_A` on the 309 test rows (rule written before the results, **amended once, after seeing results**;
  the pick is therefore optimistic; `KNOWN_LIMITS.md` section 2), average of 2 apo and 3 orient retrains, rater offsets frozen, error model fitted on the public solution's published benchmark tables (`verify/RESULTS.md`).
- Result on the 309 test rows: 0.104 su per row from the published `final_A`, 0.052 su from the submitted blend. The earlier k = 2 retrain scored private 0.23275 as a late submission
  (submitted file 0.23036); the pick we ship was not scored. Checks of the chain on new images: `verify/RESULTS.md`.

## 6. How to reproduce
Python 3.13, `pip install -r requirements.txt` (torch 2.11 CPU is enough; `ENVIRONMENT.md`). Full commands: `README.md` and section 6b.
```
# A. exact submitted files from the shipped member cache (seconds; byte-exact on Windows and Linux)
python code/final/build_final.py --images <test_set_v2> --out PB_CLEAN.csv --cache member_cache                      # sha 7d36ee86
python code/final/build_final.py --images <test_set_v2> --out PB_CLEAN_T1088undo.csv --cache member_cache --t1088-pa-undo  # sha 95beabc6
# B. from raw images (any folder, new images, renamed files): paint + measure on CPU (about 25 s per image), then the same chain
python code/final/build_final.py --images <folder> --out out.csv --weights <dir with the 3 .pt files> [--t1088-pa-undo]
# subset or new images: add --ocr-template-images <test_set_v2> (template source images) and --frozen-anchors (section 7)
# checks of A and B on Kaggle CPU kernels: verify/RESULTS.md
```
Training the painter: `painter_training/TRACE.md` (run_remote.sh on a GPU box; round-1 apo, round-2 fasc).
Calibrators and frozen params: `code/final/offline/freeze_params.py`, `freeze_params_s3.py` (provenance; they cannot be re-run from this
package because their intermediate inputs were not kept, `KNOWN_LIMITS.md` section 6).

### 6b. Other ways to run (moved from the README)
**Our half alone from raw pixels** (CPU, about 25-30 s per image; any folder):
```
python code/final/build_final.py --images <FOLDER> --out out/ours.csv --weights weights/painter --work out/work [--t1088-pa-undo] [--frozen-anchors --ocr-template-images <TEST>]
```
For test images this gives the CPU class of file (0.0055 su from the submitted half; `KNOWN_LIMITS.md` section 3), not the exact bytes. Use `--frozen-anchors` for small batches.
Without `--weights` the code reads `member_cache/` (the submitted run's per-image results, keyed by file content): that is the exact reproduction of `run_all.sh`.
A folder of only new images and no chain: the `blend_public.py` command of the README without `--chain-config` returns our half alone for every row. The README command needs a GPU for the orientation stage, or `UMUD_ORIENT_CPU=1`; an image from a scanner layout outside the six of the test set gets our row alone (`not_rebuilt`); expect results at the rebuild level, not at the submitted level (`KNOWN_LIMITS.md` section 2).

**Training from scratch** (rented GPU, Docker image `pytorch/pytorch:2.11.0-cuda12.8-cudnn9-runtime`, Kaggle token for the competition download):
```
cd painter_training/round1_apo  && OUT_DIR=/workspace/out1 MAX_MINUTES=113 bash run_remote.sh
cd painter_training/round2_fasc && OUT_DIR=/workspace/out2 MAX_MINUTES=188 MODE=round2 bash run_remote.sh
```
Then run the command above with `UMUD_ALLOW_NEW_WEIGHTS=1`. Training is not bit-deterministic: new weights differ from ours (`painter_training/TRACE.md`). The public-solution networks were retrained from the public solution's own published scripts; the recipe and numbers are in `verify/RESULTS.md`.

**Local verification:** `sha256sum -c SHA256SUMS.txt`, then `bash run_all.sh <TEST> <PUB>`. Every number in `verify/RESULTS.md` names the Kaggle run that produced it (private kernels built from this code).

**Method in brief.** Two U-Nets paint aponeurosis and fascicle maps. A geometric measurer reads PA, FL, MT in true millimetres (scale from the on-screen ruler, section 7c). Ten measurer variants are calibrated, gated and averaged by a fixed chain, then a few per-device rules apply. No model is trained on PA, FL or MT labels. The final file is blended 50/50 with the public solution's `final_A`.

### 6.1 Reproducibility note
- The submitted files were made from maps painted on a **GPU with float16 autocast**. Command B paints on **CPU in float32**. The maps
  differ by at most 1-2 grey levels on about 0.3 % of pixels. Most frames move by about 0.01 mm, but a few frames sit between two
  stable fibre readings, and a 1-2 grey-level change picks the other one (FL jumps of 3-48 mm in single members). Scene medians and
  scene means then carry that to the whole 5-frame scene.
- On the test folder, the CPU rebuild (8cdea983) differs from the GPU file (95beabc6) by a mean of 0.0055 score units, mostly two
  T1200 scenes; its public score was 0.21214 vs 0.21202. Two CPU machines (laptop, Kaggle) agree to about 1e-4 in member values,
  but this is not proven to be bit-identical across all CPUs.
- From a given member cache the chain is byte-exact on Windows and Linux. **We ship the member cache** (`member_cache/`, from the
  GPU maps) so that the submitted files can be checked byte for byte.
- Option `--paint-device cuda --paint-amp fp16` repaints in float16 on a GPU. On a Kaggle T4 our half is a mean of 0.00197 score units
  from 95beabc6 (blend 0.00099 from 802a698b): closer than the CPU path, but not byte-exact (`verify/RESULTS.md`).
- About ten steps use statistics over the whole input folder as anchors (per-layout medians of ensemble deltas, survival ratio,
  shrink groups, G6C anchors, Lumify stretch centre, scene medians and means, Theil-Sen slopes). The output for an image therefore
  depends on which other images are in the folder. A 30-image subset of the test set run alone moves by a mean of 0.085 score units (Kaggle CPU; 0.083 from the GPU cache)
  against the full-folder file (Siemens PA about -0.5 deg on every row, partial Telemed scenes up to 6 mm FL), with identical member
  values. Only the full 309-image folder reproduces the submitted files.

## 7. Robustness to new and odd inputs
Unreadable files, unknown layouts (other sizes, grey-scale copies, JPEG), images with no scale, and files that share a name stem or bytes
get a finite row: unmeasurable images are not painted and get the median of this run's rows of the same layout (else of all rows,
else the declared global fallback). The T1088 PEXT top-up needs at least 5 T1088 scenes (with 2 the slope was noise).
This covers a Siemens or Lumify image whose scale cannot be read (no ROI: it is not tagged, not measured, and does not enter the folder statistics),
a folder in which no image can be measured, a file name with a comma, double quote or line break (the file is staged under a safe name and the output keeps the original name),
and a folder where no measurable image gives a fibre-length reading. `blend_public.py` stops with a clear message on files that are not `.tif` / `.tiff` / `.png` / `.jpg` / `.jpeg`.
These fallbacks are never used on the 309 test images (default shas unchanged). The checks are in `verify/RESULTS.md`.

### 7b. Folder statistics
Some chain steps re-centre on the median of the input folder's rows of the same layout:
- ens11 recentring;
- the F1 shrink centre;
- the G6C layout median;
- the T1200 depth and level hold;
- the T1088 PEXT.

They are label-free. The submitted files are full-folder runs of the 309 test images. A run on a small subset moves by about 0.08 score units, because in a tiny folder these level-neutral steps switch themselves off.

`--frozen-anchors` takes every such statistic from `params/anchors.json`, recorded once from the full test folder (label-free, no LB):
- On the full folder it gives the same bytes as the submitted files.
- On a 30-image subset it reduces the change to 0.003; only the partial 5-frame scenes still move.

For new test-like images in small batches we recommend `--frozen-anchors`; for a full new test folder, either mode. Expert benchmark layouts are not in the table, so both modes give the same home scores there. Details: `KNOWN_LIMITS.md` section 5.

## 7c. Scaling for a new device (pixels per mm)
- For the six known layouts the ruler (`ruler.py`) recognises the layout from the exact image size, colour mode and extension, reads pixels per mm from the tick marks of that
  image (some layouts use a fixed value), and takes the picture area from the screen; each layout also has a width prior (`width_mm`, measured on the test images) as a consistency value.
- A new device or screen layout is not in that table: the image gets status `unknown_layout`, no px/mm is guessed and no measurement is made. It gets a declared fallback row
  (median of the run's rows of that layout, else of all rows, else medians of the hand labels) and the public half gives our row alone (`not_rebuilt`).
- To support a new layout one adds one entry to the layout table in `ruler.py` (size, mode, extension, tick geometry and picture area, and a width prior or a fixed px/mm from the
  scanner's depth setting) and measures a few images of it; nothing else changes. New images of the six known devices need nothing; depth and zoom changes are read from the ticks per image.

## 8. Known limits
See [KNOWN_LIMITS.md](KNOWN_LIMITS.md). It covers the public-solution half and its rebuild for new images, the CPU and GPU maps, the folder statistics,
the hand labels of test images, the leaderboard-informed choices, and layouts that are not in the ruler table.
Training code: the three painters are covered by `painter_training/`; the offline freeze scripts cannot be re-run, but the refit kernels reproduce the frozen parameters nearly exactly (`verify/RESULTS.md`).

## 9. The blend with the public solution `final_A`
- **File:** `reference_outputs/BLEND50_clean.csv`, sha 802a698b, public 0.19632, private 0.23036.
- **Formula:** `0.5 x ours + 0.5 x public`, rounded to 4 decimals, rows matched by image_id.
  - ours: `build_final.py --t1088-pa-undo` (sha 95beabc6, public 0.21202);
  - public: `final_A` (sha 4178ed22, their public 0.23041) of the public GPL-3.0 solution by Gaddam Shivateja (notebook `shivateja005/umud-geometry-first-solution-lb-0-215`, dataset `shivateja005/umud-solution-code-and-measurements`).
- **Weight:** 0.5, fixed in advance as plain equal weights; no leaderboard value chose it. Our leaderboard score was used once, to confirm the file (prediction 0.199 +- 0.008, written down before the submission).
- **Home check of the weight** (their code run on the public OSF benchmark, no leaderboard): the 50/50 blend beats ours on expert35, 0.1241 against 0.1447 (difference -0.021, interval [-0.035, -0.005]), and in direction on NeuAge half A (0.3087 against 0.3115). Per-target weights 0.25 or 0.75 did not win on both sets (the two sets disagree on FL), so under the rule written beforehand we kept 0.5.
- **One leaderboard-chosen value inside `final_A`** (an earlier text of ours said there was none; that was wrong): J4, the Telemed MT constant -0.5 mm, a hand-picked point of the pre-declared grid {0, -0.25, -0.5, -0.8} chosen after one leaderboard score, "no offline justification" in their words (their `configs/final_A.yaml`). Their file without it is Final B (`configs/final_B.yaml`); in our blend it is -0.25 mm on the MT of the 140 Telemed images. Their other leaderboard-guided choices are binary method choices (`KNOWN_LIMITS.md` section 5).
- **Not used:** their five leaderboard-tuned group constants (`final_A_lb.csv`, `A_plus_v2.csv`: Telemed PA/MT, T1088 PA, Siemens PA, Lumify PA); no other public notebook.
- **Their history is theirs to declare:** their step choices were developed with their own leaderboard history (their notebook, section 7), their rater offsets and heads on the public OSF benchmarks (their sections 5 and 6). We take `final_A` as published.
- **Reproduce:** `code/final/blend_public.py --images <test folder> --ours <our csv> --public-repo <their dataset> --w 0.5 --out <csv>`. Their build stage runs in a child process exactly as in their notebook (cell 7). Renamed or shuffled files are mapped to the test names by sha256 (`code/final/params/public_test_index.csv`: 309 rows, no label value). A Kaggle CPU notebook gave 802a698b byte for byte; their `final_A` built there has sha 4178ed22 (`verify/RESULTS.md`).
- **New images:** the public solution's networks are not public. `blend_public.py` runs their published pipeline with networks we retrained (section 5b, `KNOWN_LIMITS.md` section 2).
- **Credit and licence:** code and measurement tables by Gaddam Shivateja, GPL-3.0-only (their `LICENSE`, `THIRD_PARTY_NOTICES.md`, `LICENSES/Apache-2.0.txt`); they credit AmbrosM's public notebook for their scale reader. Our repository is GPL-3.0-only too, so the combined work stays GPL-3.0-only. Thanks to the host, Paul Ritsche, and the organisers.
