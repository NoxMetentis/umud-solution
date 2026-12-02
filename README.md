# UMUD Challenge: solution of team NoxMetenis

Our solution to the Kaggle competition [UMUD Challenge: Muscle Architecture in Ultrasound Data](https://www.kaggle.com/competitions/umud-challenge-muscle-architecture-in-ultrasound-data): pennation angle, fascicle length and muscle thickness from a B-mode ultrasound image.
We finished **rank 2 on the private leaderboard**. Our final file is 50 % our own pipeline and 50 % the published predictions and code of a public solution by other authors (GPL-3.0, Kaggle user shivateja005, dataset `shivateja005/umud-solution-code-and-measurements`; not members of our team), used under its licence and credited. From here on it is called "the public solution". Please read [KNOWN_LIMITS.md](KNOWN_LIMITS.md) before judging the result; terms are in [GLOSSARY.md](GLOSSARY.md).

## 1. What you need
- **Software:** Python 3.13, Linux with bash (the blend step imports `resource`), CPU is enough, Tesseract OCR 5 for new images (`apt-get install tesseract-ocr`).
  Install with `pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu` (versions: [ENVIRONMENT.md](ENVIRONMENT.md)). All commands run from the repository root.
- **Competition data** (not included): `kaggle competitions download -c umud-challenge-muscle-architecture-in-ultrasound-data -p data/competition`, then `unzip -q data/competition/umud-challenge-muscle-architecture-in-ultrasound-data.zip -d data/competition` (this puts `test_images_v2/test_set_v2` where `chain.public.json` expects it). `<TEST>` below is the folder with the 309 test images (`test_set_v2`).
- **Public-solution dataset** `<PUB>` (public, GPL-3.0; the folder that holds `configs/final_A.yaml`): `kaggle datasets download shivateja005/umud-solution-code-and-measurements -p data/umud-solution-code-and-measurements --unzip`. The code pins the sha256 of every file it reads from this dataset and stops if one differs (a later update by the authors would trigger that).
- **Our weights** (public, 3.7 GB; only for new images): `kaggle datasets download avasgaire/umud-noxmetenis-weights -p weights --unzip`, then check them with `(cd weights && sha256sum -c SHA256SUMS.txt)` (the same list is in `partner_rebuild/weights_SHA256SUMS.txt`).
  Layout: `weights/painter/` (our 3 painters) and `weights/partner/` (32 files: our retrains of the public solution's networks, not their weights). Sources and licences: [EXTERNAL_MATERIAL.md](EXTERNAL_MATERIAL.md).

## 2. Reproduce the submitted file
```
bash run_all.sh <TEST> <PUB>          # about 2 minutes on a CPU; prints PASS or DIFF per file: 7d36ee86, 95beabc6, 802a698b
```
`802a698b` is the final file (`reference_outputs/BLEND50_clean.csv`). The public solution's build prints return code 3; that is their normal result. `bash run_all.sh <TEST> -` skips the blend (no public-solution dataset needed).
Outside the Kaggle CPU image one cell of the blend may differ by 0.0001 (floating-point order in their code; seen on Windows). Compare by content, on any OS:
```
python3 verify/compare_csv.py reference_outputs/BLEND50_clean.csv out/BLEND50.csv --images <RENAMED_FOLDER>      # --images only for renamed or shuffled copies
```
It prints `MATCH` when no cell differs by more than 0.00011 (`identical` when none differs). `--images` also maps renamed or shuffled copies back to the test names by file content.

## 3. Renamed, shuffled or new images
Renamed or shuffled test images: the same command as in section 2 (rows are found by file content; `image_id` is your new name, so `run_all.sh` prints DIFF by design; use `compare_csv.py --images`).
New images, or test images mixed with new ones (needs the weights and the competition data; set `UMUD_ORIENT_CPU=1` if you have no GPU):
```
python3 code/final/blend_public.py --images <FOLDER> --ours-build --ours-weights weights/painter \
    --public-repo <PUB> --w 0.5 --out out/BLEND50_new.csv --chain-config partner_rebuild/adapter/chain.public.json \
    --new-image-fallback --public-test-folder <TEST>
```
- Test images in the folder get the submitted rows (the public solution's published tables, found by file content). Every other image gets our own half plus the public-solution half rebuilt from pixels with our retrained networks; `partner_source_per_row.csv` names the source of each row.
- `--new-image-fallback`: an image the chain cannot handle (unknown scanner layout) gets our row alone, declared as `not_rebuilt`; without the flag the run stops.
- `--partner-source rebuilt`: forces the rebuilt chain on the test images too (0.052 su from the submitted blend; su = score units of the competition metric, mean over rows of (|dPA|/6 + |dFL|/12 + |dMT|/3)/3).
- `chain.public.json` expects the downloads of section 1 in the repository root. Its relative paths are taken relative to its own folder, not to the current folder; absolute paths also work. Edit the four folder paths at its top if yours differ; `ref_images_dir` must hold all 309 test images.
- Our half alone, from raw pixels, and training from scratch: [WRITEUP.md](WRITEUP.md) section 6b.

## 4. Results
| File (in `reference_outputs/`) | sha256 (first 8) | Public | Private | What it is |
|---|---|---|---|---|
| `BLEND50_clean.csv` (**final pick**) | 802a698b | 0.19632 | **0.23036** | 0.5 x our half + 0.5 x the public solution's `final_A` |
| `PB_CLEAN_T1088undo.csv` | 95beabc6 | 0.21202 | | our half alone |
| `final_A.csv` | 4178ed22 | 0.23041 (theirs) | | the public solution's published file |

Every check, with the Kaggle run that made it: [verify/RESULTS.md](verify/RESULTS.md).

## 5. Important limits ([KNOWN_LIMITS.md](KNOWN_LIMITS.md))
- The public solution's weights are private: new images use a retrained copy, 0.104 su per row from their file (blend 0.052 su); an earlier retrain scored private 0.23275 as a late submission.
- For the 309 test images the public-solution half is read from their published tables, so the host can only check a retrain of it.
- Our 28 hand-labelled test PA clicks are inside the PA calibration (moves our half by 0.155 su, the blend by 0.077 su); declared in KNOWN_LIMITS section 4.
- Seven global constants were chosen or confirmed after seeing public leaderboard scores; we picked the blend after seeing its public score.
- Outside the Kaggle CPU image one blend cell can differ by 0.0001; a CPU repaint of our half is 0.0055 su from the submitted half.

## 6. Repository layout
| Path | Content |
|---|---|
| `code/final/` | prediction code; `params/` frozen numbers (`PARAMS.md`); `offline/` scripts that froze them (provenance) |
| `member_cache/` | per-image results of the submitted run (GPU float16), keyed by file sha256 |
| `painter_training/` | training code of the 3 painter weights, with `TRACE.md` |
| `partner_rebuild/` | chain for new images: `adapter/` (driver, `chain.public.json`), reference cache, weights checksums |
| `labels/` | label tables behind the calibrators (our hand labels of test images, declared; `expert35_clean.v001.csv`, CC-BY-4.0, UMUD Expert Analysed Benchmark, OSF [xbawc](https://osf.io/xbawc/), Ritsche et al.) |
| `reference_outputs/` | the submitted files, for comparison only |
| `verify/` | check scripts and [RESULTS.md](verify/RESULTS.md) (kernel scripts read `/kaggle/input`; `refit_r*_kernel.py` need private inputs and are provenance) |
| `run_all.sh`, `SHA256SUMS.txt` | scenario of section 2 in one command; sha256 of every shipped file (`sha256sum -c SHA256SUMS.txt`) |

## 7. Licence, credits, citation
Our code and weights: GPL-3.0-only (`LICENSE`); competition masks used for training are CC BY-NC-SA 4.0, we add no restriction of our own. Public solution: Gaddam Shivateja, GPL-3.0-only (they credit AmbrosM's public notebook "UMUD Quick and Dirty" for their scale reader). Expert benchmark and NeuAge images: UMUD Data Repository (Ritsche et al.), CC-BY-4.0; host and organisers: Paul Ritsche, Gerardo Romeny and the UMUD team. Libraries: PyTorch, segmentation-models-pytorch, timm, NumPy, SciPy, pandas, Pillow, openpyxl, PyYAML, OpenCV, scikit-image.
Cite with `CITATION.cff` (metadata also in `codemeta.json`). Repository: https://github.com/NoxMetentis/umud-solution
