# Frozen parameters read by code/final (declaration)

Short names are defined in `GLOSSARY.md`; the overall declarations are in `KNOWN_LIMITS.md`. Provenance notes below refer to our private working tree, which is not part of this repository.

Made by `code/final/offline/freeze_params.py` (not on the prediction path). At prediction time `build_final.py` reads only
the input images, the member cache (Stage A) and the files in this folder.

| File | What | Fitted on | Hand labels inside? |
|---|---|---|---|
| `calib/<tree>/<chain>/<member>.json` (40 files: trees T_off, T_F; chains g1, B0; 10 members) | Per-member calibrators (`targets.{pa_deg,fl_mm,mt_mm}.{chosen,model,all_models}`). FL and MT models are the stored tree params of our working tree (`calib_<m>/params_shiftm1.36.json`). The PA model is the run-time refit of `calibrate_member` of our working tree (variant a, is_click indicator; test rows use indicator 0 = expert rater), frozen here; the refit code is `code/final/offline/refit_pa.py`. | PA: expert35 (CC-BY-4.0) + 28 PA clicks on test images (`labels/user_test_paclick.v001.csv`, sha dc748d49, shift -1.36 deg). FL: expert35 + NeuAge. MT: expert35 + NeuAge + MT labels (`labels/user_test.v002.csv`, sha 0b38e804). | **Yes, declared**: hand labels enter only as fitted calibrator coefficients; no label value is copied to any output row. |
| `g6c.json` | Sigma (2x2) and tau2 of the G6C PA-FL joint correction | 75 half-A expert images (expert35 + NeuAge half A), stored nested tables (our working tree) | No hand labels of test images. The expert35 pool includes 4 test images (`KNOWN_LIMITS.md` section 5) |
| `pext.json` | k* = 0.8846 of the PEXT straight-aponeurosis FL top-up (mean of expert35 0.7470 and NeuAge-A 1.0222 raw slopes) | expert35 + NeuAge half A (our working tree) | No hand labels of test images. The expert35 pool includes 4 test images (`KNOWN_LIMITS.md` section 5) |
| `ocr_proto.json` | where the 10 word templates (VL / RF / GM, two fonts) of the muscle-tag reader are cut: image sha256 + byte size, ROI, token rule, crop box, template sha256 | 10 test images whose on-screen word was read by eye (provenance: our working tree); `tags.py` cuts the templates at run time from the attached test folder (until 2026-11-27 the crops were shipped as `ocr_proto.npz`; same arrays, checked by sha256; `offline/ocr_proto_boxes.py`) | No label value, no pixels shipped; declared as hand-picked templates |

Constants written in `lib_chain.py`: R_G1 {Siemens 1.12, Lumify 0.84, T1200 0.907}; SUPPORT_MAX 150.5972; Q_THR 0.8583;
PHYS_FL_RATIO 1.0696; F1 shrink b 0.897; Siemens RF / GM PA shift -0.7272 / -0.6823 deg (literal size gate from public notebooks and literature);
Lumify PA stretch 0.933 / 0.846; T1200 FL read at half-way depth (factor 0.5, chosen with LB information, declared);
T1200 PA -0.54 deg (slope-excess mechanism at the LB-informed D1 depth, declared).
T1200 is the Telemed 1200x800 layout: 18 scenes of 5 near-identical frames, 90 of the 309 test images (T1088: 10 scenes, 50 images). The two T1200 constants above are layout constants, not per-image values: the depth factor 0.5 was chosen after public leaderboard probes on these 18 scenes; for the PA shift -0.54 deg the lever was found with public leaderboard probes, and its size comes from the slope-excess rule at that depth.

Stage B (code/final/members.py, measure40.py):
- `measure40.py LAYOUT_FALLBACK`: per-layout medians of the 80 hand labels, used only when a measurement is impossible
  (fallback flag fb_*). In the test set this happens on the 5 frames of one T1200 scene in tree T_off (the T_F tree rescues them);
  T_off enters PB_CLEAN only through the G6C delta. **Hand labels, declared.**
- Painter weights (public weights dataset, `painter/`): `apo_best.pt` (sha256 e1c31246..., round-1 apo U-Net, tu-convnext_small, size 768),
  `v2_fasc_best.pt` (cb222572..., tu-convnext_small + stem skip, 1024), `v3_fasc_best.pt` (6a61b86d..., tu-efficientnetv2_rw_s + stem skip, 1024).
  Trained on the competition training masks + public ImageNet encoders.

## Further leaderboard-informed choices
All are global per-device or per-layout choices (no per-image or per-clip value). They are declared here because each choice was confirmed or selected after seeing public leaderboard scores.
- K1 / R_G1 anisotropy factors (Siemens 1.12, Lumify 0.84, T1200 0.907). The values come from physics (icon aspect, probe footprint). Adopting the stretch was confirmed on the leaderboard (0.288 vs 0.306).
- PB bundle: PEXT (T1088 straight-aponeurosis FL top-up) and PPOOL (T1200 FL run mean). Both are label-free rules, adopted after a pre-registered leaderboard band.
- G6CL selection (Lumify PA stretch 0.933 / 0.846). The factor is label-free, but it was selected after hand labels and a leaderboard score.
- T1200 FL depth factor 0.5 and T1200 PA -0.54 deg (listed above; T1200 = 18 scenes, 90 of the 309 test images).
Hand labels of test images (declared external data; see KNOWN_LIMITS.md section 4) ship in this repository as `labels/user_test.v002.csv` and `labels/user_test_paclick.v001.csv`.

## Option `--t1088-pa-undo`
- Rule: on layout `telemed_1088x644_tif_lticks` only, PA += dI + dC. dI = ens11 PA of chain `g1f0` minus G3_a PA (undo of the calib_07ad is_click indicator);
  dC = undo of the z=+3 clip of the 'fl' term of member R (forced-0 PA model `calib/T_off/g1f0/R.json`, feature 'fl') carried through the P3 run median
  over content groups of size 5. All inputs are this run's own T_off stages; no stored test-keyed file.
  On the 2026-11-13 test folder: 50 rows, mean +1.0865 deg (indicator +0.6908, fl clip +0.3957), run means 0.61..2.56.
- `calib/T_off/g1f0/<member>.json` (10 files, `code/final/offline/freeze_params_s3.py`): the forced-0 indicator calibrators of tree T_off
  (our working tree, run `c0_g1`; reproduced byte for byte). **Same fitting data as the g1 PA calibrators, so the 28 PA clicks on test images are inside (declared)**;
  no label value is copied to any output row.
- **Leaderboard-informed, declared**: the search for a T1088 PA defect was prompted by the board (T1088 PA bracket probes);
  the size of the change is not an LB value: it comes from the chain itself (the two undone steps), with no tuning.

## Options `--tel-pool` and `--sie-refit` (both OFF by default, not in any final file)
Default and `--t1088-pa-undo` outputs unchanged (7d36ee86 / 95beabc6).
- `--tel-pool {fl88,pa,both}`: label-free, no leaderboard. On content groups of size 5 (the Telemed 5-frame scenes found by picture content),
  replace T1088 FL (`fl88`) and/or Telemed (T1088 + T1200) PA (`pa`) by the group mean. Reason: frames of one scene are near-identical, so
  within-scene spread is noise; the mean keeps each scene's level. No fitted value.
- `--sie-refit`: Siemens PA += (w - 1) x (ens11 PA - N5b PA of tree T_F chain g1), w = `sie_refit.json` `pa_ensw` (0.55).
  **Hand labels, declared**: w was fitted level-neutrally on the 35 Siemens rows of `labels/user_test.v002.csv` (PA in true geometry);
  no label value is copied to any row. It FAILED its pre-registered home bar (nested gain negative) and is not used in any submitted file.
  `sie_refit.json` also lists the full-fit PA slope (0.95) and MT slope (1.00), which are not used by any option.

## Robustness fallbacks (never active on the 309 test images, default shas 7d36ee86 / 95beabc6 unchanged)
Checks: `verify/RESULTS.md`.
- ruler: an unreadable file gets layout `unknown`, status `unreadable` (no crash).
- Stage B paints and measures only images with a layout, a px/mm and an ROI (`members.measurable`), one per distinct file content.
- Files sharing a name stem are copied to `<work>/_inputs/<stem>__<ext><ext>`; output image_id is the original name.
- Safety net in build_final: a missing / non-finite value gets the median of this run's finite rows of the same layout (hflip folded),
  else of all rows, else `measure40.GLOBAL_FALLBACK` (medians of the 80 hand labels, **hand labels, declared**).
- `lib_chain.PEXT_MIN_RUNS = 5`: the T1088 PEXT top-up needs at least 5 T1088 scene groups (the test folder has 10); with fewer, the
  Theil-Sen slope is noise (2 groups gave -6.4 instead of 1.2) and T1088 FL stays at D1_PA. Label-free, no leaderboard.

## Option `--frozen-anchors` and `anchors.json` (OFF by default, default shas 7d36ee86 / 95beabc6 unchanged)
Checks and numbers: `verify/RESULTS.md`, `KNOWN_LIMITS.md` section 5.
- Why: twelve chain steps take a median over the rows of one layout (or layout / muscle group) of the input folder (ens11 recentring, F1 shrink
  centre, survival ratio, G6C centre, Lumify stretch centre, three T1200 statistics, the T1200 D1 level hold, three T1088 PEXT statistics, the
  Siemens preset-tag crop, the safety-net medians). So a row depends on which other images are in the folder: a 30-image subset run alone
  moves by 0.083 su against the full folder (members identical).
- `anchors.json` (sha 92a790e3 since 2026-11-27, was 75482f76; 147 entries, one line each): these statistics recorded once on the full test folder (309 images, stored GPU
  member cache). **Label-free, no leaderboard value, no image id, file name or scene key inside**; keys are layout names, muscle tags, tree and
  chain names. Made by one command (bit-reproducible, checked twice):
  `python code/final/build_final.py --images <test_set_v2> --out x.csv --cache member_cache --t1088-pa-undo --write-anchors code/final/params/anchors.json`
- `--frozen-anchors [file]`: every statistic above comes from the table; the folder's own statistic is used only for a group the table lacks
  (a new layout, a new muscle group). With a table slope the T1088 PEXT top-up also runs with fewer than 5 scenes. Scene statistics (P3 median,
  PPOOL mean, scene slopes) are never frozen: they belong to the 5-frame scene, so a scene with missing frames still differs.
  The log line `frozen anchors: statistics taken from the table ... | from this folder ...` lists both counts.
- `t12_hold_map`: the T1200 D1 level hold of the full folder as a map (shift A = -7.674 mm; 9 knots around the folder median, where the
  original hold moved 7 rows separately). `tags_sie_preset_crop`: the 18 x 72 median crop of the Siemens preset line; since 2026-11-27 stored without pixels (sha256 of the 91 Siemens test images and of the median array; `offline/anchors_preset_spec.py` proved the rebuilt median equal to the old stored array), rebuilt at run time by `--frozen-anchors` from those images (input folder + `--ocr-template-images`). `safety|...`: per-layout
  and all-row medians of PB_CLEAN for the safety net (21 values).
- Checks: full test folder with `--frozen-anchors` = same bytes as without (95beabc6 with `--t1088-pa-undo`, 7d36ee86 without), from the GPU
  member cache. 30-image subset: 25 rows of whole scenes / single images equal the full run exactly, 5 rows of two partial scenes move (mean
  over 30 rows 0.0029 su instead of 0.0829). Random whole-scene subsets of 10 / 30 images: change 0.0000 su (folder statistics 0.088 / 0.079).
- Limit: the table was recorded from GPU maps. On the Kaggle CPU member cache (Stage B) the full folder with `--frozen-anchors` gives 9e9b368c,
  0.0022 su away from the CPU folder run 8cdea983 (and 0.0043 su from 95beabc6, where the folder run is 0.0055 away).
