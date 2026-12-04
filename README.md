# UMUD Challenge: solution of team NoxMetenis

Our solution to the Kaggle competition [UMUD Challenge: Muscle Architecture in Ultrasound Data](https://www.kaggle.com/competitions/umud-challenge-muscle-architecture-in-ultrasound-data): pennation angle, fascicle length and muscle thickness from a B-mode ultrasound image.
We finished rank 2 on the private leaderboard (private 0.23036). Our final file is 50 % our own pipeline and 50 % the published predictions and code of a public solution by other authors (GPL-3.0, Kaggle user shivateja005, dataset `shivateja005/umud-solution-code-and-measurements`; not members of our team), used under its licence ("the public solution" below) and credited.
Declarations and limits: [KNOWN_LIMITS.md](KNOWN_LIMITS.md); terms: [GLOSSARY.md](GLOSSARY.md). Paths and flags named `partner` (`partner_rebuild/`, `--partner-source`) refer to the public solution, not to a team member.

## 1. What you need
- Software: Linux with bash (the blend step imports `resource`; on Windows use WSL2 Ubuntu), Python 3.12 or 3.13 (tested 3.12.3 and 3.13.18), CPU is enough.
  System tools: `sudo apt-get install -y tesseract-ocr unzip python3-venv`. Tesseract 5 is needed for new images: check that `tesseract --version` prints 5.x (Ubuntu 24.04 gives Tesseract 5.3.4 and Python 3.12.3; older releases need Tesseract 5 and Python 3.12+ installed separately).
  Install in a virtual environment: `python3 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt kaggle --extra-index-url https://download.pytorch.org/whl/cpu` (versions: [ENVIRONMENT.md](ENVIRONMENT.md)). All commands run from the repository root, with internet access.
- The `kaggle` commands below need a Kaggle API token in `~/.kaggle/kaggle.json` (`chmod 600`); the competition download also needs the competition rules accepted on the Kaggle site.
- Competition data (not included): `kaggle competitions download -c umud-challenge-muscle-architecture-in-ultrasound-data -p data/competition`, then `unzip -q data/competition/umud-challenge-muscle-architecture-in-ultrasound-data.zip -d data/competition` (this puts `test_images_v2/test_set_v2` where `chain.public.json` expects it). `<TEST>` below is the folder with the 309 test images (`test_set_v2`).
- Public-solution dataset `<PUB>` (GPL-3.0; the folder that holds `configs/final_A.yaml`): `kaggle datasets download shivateja005/umud-solution-code-and-measurements -p data/umud-solution-code-and-measurements --unzip`. The code checks the sha256 of every file it reads from this dataset and stops if one differs (tested with its version of 13 Nov 2026).
- Our weights (3.7 GB; only for new images): `kaggle datasets download avasgaire/umud-noxmetenis-weights -p weights --unzip`, then check them with `(cd weights && sha256sum -c SHA256SUMS.txt)` (the same list is in `partner_rebuild/weights_SHA256SUMS.txt`).
  Layout: `weights/painter/` (our 3 painters) and `weights/partner/` (32 files: our retrains of the public solution's networks, not their weights). Sources and licences: [EXTERNAL_MATERIAL.md](EXTERNAL_MATERIAL.md).

## 2. Reproduce the submitted file
```
bash run_all.sh <TEST> <PUB>          # about 2 minutes on a CPU; expected: 3 PASS lines (7d36ee86, 95beabc6, 802a698b), exit code 0
```
`802a698b` is the final file (`reference_outputs/BLEND50_clean.csv`). The public solution's build prints return code 3; that is their normal result.
Each output is checked against the submitted file by sha256. If the sha256 differs (renamed or shuffled images, or one blend cell off by 0.0001 on another machine), `run_all.sh` compares the values by image content with `verify/compare_csv.py` and prints PASS when they match.

## 3. Renamed, shuffled or new images
Renamed or shuffled test images: the section 2 command as it is.
New images, or test images mixed with new ones (needs the weights and the competition data). `<FOLDER>` is any folder of images, for example the test images (renamed or not) plus new images:
```
mkdir -p mixed && cp <TEST>/* mixed/
cp /path/to/new_images/* mixed/                     # <FOLDER> = mixed; new file names must differ from the test file names
```
```
UMUD_ORIENT_CPU=1 python3 code/final/blend_public.py --images <FOLDER> --ours-build --ours-weights weights/painter \
    --public-repo <PUB> --w 0.5 --out out/BLEND50_new.csv --chain-config partner_rebuild/adapter/chain.public.json \
    --new-image-fallback --public-test-folder <TEST>
```
About 55 minutes on 4 CPU cores for 309 test images plus 5 new images (mostly a fixed cost of the rebuilt chain).
`UMUD_ORIENT_CPU=1` runs the orientation stage on the CPU in float32 when torch finds no GPU, so the command works on any machine; with a CUDA build of torch the GPU is used and the variable has no effect (the pip line of section 1 installs the CPU build; for CUDA, e.g. `pip uninstall -y torch torchvision && pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu126`, or the wheel that matches your driver). The rows of the 309 test images are identical on both paths; rows of new images differ slightly (measured on 5 new images, RTX 3090 against CPU: largest difference 0.008 mm (FL), mean 0.0001 su).
- Test images in the folder get the submitted rows (the public solution's published tables, found by file content). Every other image gets our own half plus the public-solution half rebuilt from pixels with our retrained networks; `partner_source_per_row.csv` names the source of each row.
- `--new-image-fallback`: an image the chain cannot handle (unknown scanner layout) gets our row alone, listed as `not_rebuilt`; without the flag the run stops.
- `--partner-source rebuilt`: forces the rebuilt chain on the test images too (0.052 su from the submitted blend; su = mean per-row distance in the competition metric's units, see GLOSSARY).
- `chain.public.json` expects the section 1 downloads in the repository root (paths are relative to the config file). If yours differ, edit the four folder paths at its top; `ref_images_dir` must hold all 309 test images.
- Our half alone from raw pixels, and training from scratch: [WRITEUP.md](WRITEUP.md) section 6b.

## 4. Results
| File (in `reference_outputs/`) | sha256 (first 8) | Public | Private | What it is |
|---|---|---|---|---|
| `BLEND50_clean.csv` (final pick) | 802a698b | 0.19632 | 0.23036 | 0.5 x our half + 0.5 x the public solution's `final_A` |
| `PB_CLEAN_T1088undo.csv` | 95beabc6 | 0.21202 | | our half alone |
| `final_A.csv` | 4178ed22 | 0.23041 (theirs) | | the public solution's published file |

Every check, with the Kaggle run that made it: [verify/RESULTS.md](verify/RESULTS.md).

## 5. Limits
The public solution's weights are not public, so new images use our retrain of their networks (0.052 su from the submitted blend on the test set). Our 28 hand-labelled test PA clicks are inside the PA calibration. Seven global choices were made or confirmed on the public leaderboard, and several chain steps named in KNOWN_LIMITS.md section 5 were kept after seeing scores. Files with hand values were scored during the competition; none is in the final file. Full list with measured effects: [KNOWN_LIMITS.md](KNOWN_LIMITS.md).

## 6. Repository layout
| Path | Content |
|---|---|
| `code/final/` | prediction code; `params/` frozen numbers (`PARAMS.md`); `offline/` scripts that froze them (provenance) |
| `member_cache/` | per-image results of the submitted run (GPU float16), keyed by file sha256 |
| `verify/` | check scripts and [RESULTS.md](verify/RESULTS.md) |

Also: `partner_rebuild/` (chain for new images), `painter_training/` (training code with `TRACE.md`), `labels/` (label tables behind the calibrators), `reference_outputs/` (the submitted files), `run_all.sh` and `SHA256SUMS.txt` (`sha256sum -c SHA256SUMS.txt`).

## 7. Licence, credits, citation
Our code and weights: GPL-3.0-only (`LICENSE`); competition masks used for training are CC BY-NC-SA 4.0. Public solution: Gaddam Shivateja, GPL-3.0-only (they credit AmbrosM's public notebook "UMUD Quick and Dirty" for their scale reader). Expert benchmark (`labels/expert35_clean.v001.csv`) and NeuAge images: UMUD Data Repository, OSF [xbawc](https://osf.io/xbawc/) (Ritsche et al.), CC-BY-4.0; host and organisers: Paul Ritsche, Gerardo Romeny and the UMUD team. Libraries: PyTorch, segmentation-models-pytorch, timm, NumPy, SciPy, pandas, Pillow, openpyxl, PyYAML, OpenCV, scikit-image.
Cite with `CITATION.cff` (metadata also in `codemeta.json`). Repository: https://github.com/NoxMetentis/umud-solution (GitHub account NoxMetentis, team NoxMetenis).
