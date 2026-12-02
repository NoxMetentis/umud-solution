# UMUD Challenge: solution of team NoxMetenis

Code for our solution to the Kaggle competition [UMUD Challenge: Muscle Architecture in Ultrasound Data](https://www.kaggle.com/competitions/umud-challenge-muscle-architecture-in-ultrasound-data).
It reads pennation angle (PA), fascicle length (FL) and muscle thickness (MT) from a B-mode ultrasound image of a skeletal muscle.
Our final file is a fixed 50/50 blend of our own pipeline and a public GPL-3.0 solution by other authors (the "partner").
Private leaderboard rank 2. Licence GPL-3.0-only. Repository: https://github.com/NoxMetentis/umud-solution

## Results
| File (in `reference_outputs/`) | sha256 (first 8) | Public score | Private score | What it is |
|---|---|---|---|---|
| `BLEND50_clean.csv` (**final pick**) | 802a698b | 0.19632 | 0.23036 | 0.5 x our half + 0.5 x the partner's `final_A` |
| `PB_CLEAN_T1088undo.csv` | 95beabc6 | 0.21202 | | our half alone (`build_final.py --t1088-pa-undo`) |
| `final_A.csv` | 4178ed22 | 0.23041 (theirs) | | the partner's published file |

Half of the final file is third-party work, and for the 309 test images that half is read from the partner's published tables (their network weights are not public).
A rebuild of that half with networks we retrained scored private 0.23275 as a late submission. Please read [KNOWN_LIMITS.md](KNOWN_LIMITS.md) before judging the result; terms are in [GLOSSARY.md](GLOSSARY.md).

## 1. Install
Python 3.13, Linux for the blend step (the partner's code imports `resource`). Our own half also runs on Windows 11 (tested).
```
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```
The partner chain on new images also needs Tesseract OCR 5 (`apt-get install tesseract-ocr`). Versions and verified environments: [ENVIRONMENT.md](ENVIRONMENT.md).
All commands run from the repository root. Folders below are examples; `<TEST>` is the folder with the 309 test images (`test_set_v2`).

## 2. Data and weights
| What | How to get it | Needed for |
|---|---|---|
| Competition data (CC BY-NC-SA, not included) | `kaggle competitions download -c umud-challenge-muscle-architecture-in-ultrasound-data -p data/competition`, then unzip | every scenario (test images); scenario iii also the training images |
| Partner dataset `<PUB>` (public, GPL-3.0) | `kaggle datasets download shivateja005/umud-solution-code-and-measurements -p data/umud-solution-code-and-measurements --unzip` | the blend. `<PUB>` is the folder that holds `configs/final_A.yaml` |
| Our weights (public, GPL-3.0): 3 painters + 32 retrained partner files, 3.7 GB | `kaggle datasets download avasgaire/umud-noxmetenis-weights -p weights --unzip` | scenarios iii and iv |

Check the weights: `(cd weights && sha256sum -c ../partner_rebuild/weights_SHA256SUMS.txt)`. Layout after download:
```
weights/painter/{apo_best.pt, v2_fasc_best.pt, v3_fasc_best.pt}
weights/partner/fasc_unetpp_r34_384_member{1042,50,54,60,42}.pt
weights/partner/apo_v2_s{0,1}/ckpt/apo_v2_fold{0..4}.pt         + folds.csv in each apo_v2_s*/
weights/partner/fasc_orient_v1_s{0,1,2}/checkpoints/fold{0..4}.pt
```
Our half's weights are the ones that made the submitted file. The partner files are our retrains of the partner's training scripts (they are not the partner's weights). Sources and licences: [EXTERNAL_MATERIAL.md](EXTERNAL_MATERIAL.md).

## 3. Quick start by scenario
**(i) Reproduce the submitted files** (about a minute on a CPU; needs `<TEST>` and `<PUB>`):
```
bash run_all.sh <TEST> <PUB>          # prints PASS or DIFF per file: 7d36ee86, 95beabc6, 802a698b
```
Use `bash run_all.sh <TEST> -` to skip the blend (no Linux or partner dataset needed). The partner's build prints return code 3; that is their normal result.
Off the Kaggle CPU image one cell of the blend may differ by 0.0001 (floating-point order in their code; seen on Windows). Check with the script below.

**(ii) Renamed and shuffled test images.** Same command. Rows are found by file content, but `image_id` is your new file name, so `run_all.sh` prints DIFF by design.
Compare by content, on any OS:
```
python verify/compare_csv.py reference_outputs/BLEND50_clean.csv out/BLEND50.csv --images <RENAMED_FOLDER>
```
It prints `MATCH` when no cell differs by more than 0.00011 (and says `identical` when none differs at all).

**(iii) New images, or test images mixed with new ones** (needs the weights and the competition data; Linux, Tesseract; a GPU for the orientation stage, or set `UMUD_ORIENT_CPU=1`):
```
python code/final/blend_public.py --images <FOLDER> --ours-build --ours-weights weights/painter \
    --public-repo <PUB> --w 0.5 --out out/BLEND50_new.csv --chain-config partner_rebuild/adapter/chain.public.json \
    --new-image-fallback --public-test-folder <TEST>
```
- `chain.public.json` is filled in for the layout of section 2. Its relative paths are taken relative to the folder of the config file (`partner_rebuild/adapter`), not to the current folder, so it works from any folder; absolute paths also work. The `../../data` and `../../weights` paths expect the downloads in the repository root; edit the four folder paths at its top if yours differ. `ref_images_dir` must hold all 309 test images.
- Test images in the folder take the partner's published tables; every other image goes through the rebuilt chain. The log and `partner_source_per_row.csv` name the source of each row.
- An image from a scanner layout outside the six of the test set gets our row alone (`not_rebuilt`). Expect results at the rebuild level, not at the submitted level ([KNOWN_LIMITS.md](KNOWN_LIMITS.md) section 2).
- A folder of only new images without a chain: the same command without `--chain-config` returns our half alone for every row. `--partner-source rebuilt` forces the rebuilt chain on the test images too.

**(iv) Our half from raw pixels** (CPU, about 25-30 s per image; any folder):
```
python code/final/build_final.py --images <FOLDER> --out out/ours.csv --weights weights/painter --work out/work [--t1088-pa-undo] [--frozen-anchors --ocr-template-images <TEST>]
```
For test images this gives the CPU class of file (0.0055 su from the submitted half; see KNOWN_LIMITS section 3), not the exact bytes. Use `--frozen-anchors` for small batches.
Without `--weights` the code reads `member_cache/` (the submitted run's per-image results, keyed by file content): that is scenario (i).

**(v) Training from scratch** (rented GPU, Docker image `pytorch/pytorch:2.11.0-cuda12.8-cudnn9-runtime`, Kaggle token for the competition download):
```
cd painter_training/round1_apo  && OUT_DIR=/workspace/out1 MAX_MINUTES=113 bash run_remote.sh
cd painter_training/round2_fasc && OUT_DIR=/workspace/out2 MAX_MINUTES=188 MODE=round2 bash run_remote.sh
```
Then run scenario (iv) with `UMUD_ALLOW_NEW_WEIGHTS=1`. Training is not bit-deterministic: new weights differ from ours ([painter_training/TRACE.md](painter_training/TRACE.md)).
The partner networks were retrained from the partner's own published scripts; the recipe and numbers are in [verify/RESULTS.md](verify/RESULTS.md).

## 4. Method in brief
Two U-Nets paint aponeurosis and fascicle maps. A geometric measurer reads PA, FL, MT in true millimetres (scale from the on-screen ruler). Ten measurer variants are calibrated, gated and averaged by a fixed chain,
then a few per-device rules apply. No model is trained on PA, FL or MT labels. The final file is blended 50/50 with the partner's `final_A`. Full description: [WRITEUP.md](WRITEUP.md).
Scaling: pixels per millimetre are read from the ruler ticks of each image (`ruler.py`; WRITEUP section 7c).

## 5. Repository layout
| Path | Content |
|---|---|
| `code/final/` | prediction code; `params/` frozen numbers (with `PARAMS.md`); `offline/` scripts that froze them (provenance) |
| `member_cache/` | per-image results of the submitted run (painted on a GPU in float16), keyed by file sha256 |
| `painter_training/` | training code of the 3 painter weights, with `TRACE.md` |
| `partner_rebuild/` | chain for new images: `adapter/` (driver and `chain.public.json`), reference cache, `weights_SHA256SUMS.txt` |
| `labels/` | label tables behind the calibrators (our hand labels of test images, declared; `expert35_clean.v001.csv`, CC-BY-4.0, from the UMUD Expert Analysed Benchmark, OSF node [xbawc](https://osf.io/xbawc/), Ritsche et al.) |
| `reference_outputs/` | the submitted files, for comparison only |
| `verify/` | check scripts and results. Public inputs only: `compare_csv.py`, `verify_kernel.py`, `h1_mixed_folder_check.py`, `cpu_default_paint_check.py`, `gpu_rebuild_kernel.py`, `newimg_check_kernel.py`, `ocr_cache_fix_check.py` (the kernel scripts read `/kaggle/input`). `refit_r*_kernel.py` need private inputs and are provenance |
| `run_all.sh`, `SHA256SUMS.txt` | scenario (i) in one command; sha256 of every shipped file (`sha256sum -c SHA256SUMS.txt`) |

## 6. Limits and declarations
Everything is in [KNOWN_LIMITS.md](KNOWN_LIMITS.md); the main points:
- The partner half of the 309 test rows comes from the partner's published tables (found by file content); their weights are not public. A rebuild with our retrained networks is 0.104 su per row from their file (blend 0.052 su); an earlier rebuild (k = 2) scored private 0.23275 against 0.23036 for the submitted file.
- Our hand labels of test images (28 PA clicks, 80 labels) are inside fitted calibrators; removing the PA clicks moves our half by 0.155 su and the blend by 0.077 su, the other labels have no or a small effect (measured: [KNOWN_LIMITS.md](KNOWN_LIMITS.md) section 4). The host decides whether this is allowed.
- Seven global constants (anisotropy factors, PEXT, PPOOL, Lumify PA stretch, T1200 depth factor and PA shift, T1088 PA undo) were chosen or confirmed after seeing public leaderboard scores.
- We picked the blend as final after seeing its public score; the partner's `final_A` holds one leaderboard-chosen constant (J4).
- The member cache comes from GPU float16 maps; a CPU repaint is 0.0055 su away from the submitted half.
- The retrained partner networks were chosen by closeness to the published file on the test rows (optimistic), by a rule amended once after seeing results.
- The offline freeze scripts cannot be re-run from this repository (intermediate files were lost).

## 7. Verification
Every number in [verify/RESULTS.md](verify/RESULTS.md) names the Kaggle run that produced it (private kernels built from this code): the submitted files byte for byte, renamed and shuffled copies equal by content, raw-image rebuilds, mixed folders and the real chain on new images.
Locally: `sha256sum -c SHA256SUMS.txt`, then scenario (i).

## 8. Licence, credits, citation
- Our code and weights: GPL-3.0-only (`LICENSE`). Competition masks used for training are CC BY-NC-SA 4.0; we add no restriction of our own.
- Partner solution (blend half): Gaddam ShivaTeja and team, GPL-3.0-only; they credit AmbrosM's public notebook "UMUD Quick and Dirty" for their scale reader.
- Expert benchmark and NeuAge images: UMUD Data Repository (Ritsche et al.), CC-BY-4.0. Host and organisers: Paul Ritsche, Gerardo Romeny and the UMUD team.
- Libraries: PyTorch, segmentation-models-pytorch, timm, NumPy, SciPy, pandas, Pillow, openpyxl, PyYAML, OpenCV, scikit-image.
- Cite this software with `CITATION.cff` (metadata also in `codemeta.json`).
