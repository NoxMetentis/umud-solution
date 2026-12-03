# Glossary

Every short name used in this repository, defined once.

## Measurements and scores
| Term | Meaning |
|---|---|
| PA, FL, MT | Pennation angle (degrees), fascicle length (mm), muscle thickness (mm): the three values predicted per image. |
| su | Score unit: the competition's per-row error, (abs(dPA)/6 + abs(dFL)/12 + abs(dMT)/3) / 3, averaged over rows. It is on the same scale as the leaderboard score. "0.052 su" means "mean distance of 0.052 per row between two files". |
| public / private score | Kaggle leaderboard scores of the public part (about a third of the test images) and of the private part. Lower is better. |

## Data
| Term | Meaning |
|---|---|
| test set / 309 test images | The competition's `test_set_v2`. |
| expert35 | The public UMUD benchmark: 35 images, each measured by 7 experts (OSF node xbawc). |
| NeuAge | The public NeuAge Young and Old annotated images (same OSF node). "Half A" (40 images) and "half B" (37 images) are the two halves we used for fitting and for checking. |
| hand labels | Our own manual labels of test images: 80 images (PA, FL, MT) and 28 PA clicks (files `labels/user_test*.csv`: "user" in a file name means this team member). Declared in `KNOWN_LIMITS.md` section 4. |
| layout | One screen format of a scanner, recognised from image size, colour mode and file extension. Six occur in the test set: Siemens, Lumify (Philips), T1200 (Telemed, 1200x800), T1088 (Telemed, 1088x644) and two small bottom-tick layouts. |
| scene | A group of 5 near-identical frames of one Telemed recording, found from picture content only. The test set has 28 such scenes (18 of T1200, 10 of T1088). |

## Our pipeline (`code/final`)
| Term | Meaning |
|---|---|
| painter | A U-Net that paints a probability map of the aponeuroses (`apo_best.pt`) or of the fascicles (`v2_fasc_best.pt`, `v3_fasc_best.pt`). |
| measurer, member | The geometric code that reads PA, FL, MT from the painted maps. A "member" is one of ten measurer variants. |
| member cache | `member_cache/`: the stored per-image member results of the submitted run, keyed by the sha256 of each image file. |
| chain | The fixed sequence of calibration, gating and averaging steps after the members (`lib_chain.py`). |
| Stage A / Stage B | Stage A reads the member cache. Stage B (`--weights`) paints and measures from raw images and writes its own member cache. Both then run the same chain. |
| calibrator | A per-member linear correction, fitted on expert35 and NeuAge (and, for PA, on the 28 PA clicks). |
| N2, N3, N4, P1, P3 | Chain steps: N2/N3 physical-consistency fallbacks, N4 support gate, P1 quality gate, P3 scene median. |
| F1 shrink | A fixed fascicle-length shrink (factor b = 0.897) towards a per-layout centre. |
| G6C | A joint correction of PA and FL using a 2x2 covariance fitted on 75 expert images. G6CL is its Lumify PA stretch (0.933 / 0.846). |
| PEXT | T1088 fascicle-length top-up from a straight-aponeurosis rule (slope k* = 0.8846). |
| `apo_rescue` | A retry inside the measurement code. When the normal search finds fewer than two long aponeurosis bands, it searches once more and joins collinear fragments across gaps up to 0.40 of the region width (normal search: 0.20) before the layout-median fallback is used. Rows where it was used carry the flag `apo_rescue`. It was kept after seeing leaderboard scores (KNOWN_LIMITS.md section 5). |
| PPOOL | T1200 fascicle length replaced by the mean over its 5-frame scene. |
| D1, D1_PA | T1200 fascicle-length read at half-way depth (factor 0.5) and the matching T1200 PA shift (-0.54 deg). |
| K1, R_G1 | Anisotropy (stretch) correction of the picture, per device. |
| PB_CLEAN | Our half before the T1088 PA undo (sha 7d36ee86). "PB_CLEAN_T1088undo" adds `--t1088-pa-undo` (sha 95beabc6); that is our half of the final blend. |
| `--frozen-anchors` | Take the folder statistics from `params/anchors.json` instead of from the input folder. |

## The blend and the public-solution half
| Term | Meaning |
|---|---|
| public solution | The public GPL-3.0 solution used for the second half of the blend (Kaggle user shivateja005, dataset `shivateja005/umud-solution-code-and-measurements`; credited as Gaddam Shivateja). Its authors are not members of our team. The folder `partner_rebuild/`, the flags `--partner-source` and `--partner-rows`, file and log names, older code comments, help texts and config notes say "partner" for historical reasons; they all mean the public solution, not a member of our team. |
| `final_A` | The public solution's published clean prediction file (sha 4178ed22). "Final B" is the same file without their constant J4. |
| J4 | The public solution's one leaderboard-chosen constant inside `final_A`: Telemed MT -0.5 mm. |
| blend | The final file: 0.5 x our half + 0.5 x `final_A`, rounded to 4 decimals (sha 802a698b). |
| exact mode (H1) | The default of `blend_public.py` (`--partner-source auto`): test images are found by file content and take the public solution's published tables. "H1" is the name used in some script and log names. |
| rebuild, chain, retrain | The public solution's pipeline run with networks that we retrained from their published training scripts. Used for new images, or for all images with `--partner-source rebuilt`. |
| k = 2, k = 5 | Number of fascicle checkpoints averaged. The shipped retrain is k = 5, plus 2 averaged aponeurosis and 3 averaged orientation retrains. A late leaderboard score exists only for the earlier k = 2 retrain. |
| reference cache | `partner_rebuild/kernel/generated/umud-chain-code-v1/refcache/`: fixed context of the 309 test images for the rebuilt chain. It never gives an output row for a test image. |
| `not_rebuilt` | A row for which the public-solution half is missing, so the row is our half alone (`--new-image-fallback`). |

Code comments name internal work steps ("brief NN", "researchNN"); they are labels of our working log and carry no meaning for running the code.
