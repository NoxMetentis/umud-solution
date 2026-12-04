# Environment

Install: `pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu` (Python 3.12 or 3.13, tested 3.12.3 and 3.13.18; the extra index gives CPU-only torch wheels).
`requirements.txt` pins every package the code imports. Which part needs what:

| Step | Packages / tools |
|---|---|
| our half from the member cache (`build_final.py`, README section 2) | numpy, pandas, scipy, pillow; any OS with Python 3.13 (Linux and Windows 11 give the same bytes); no system tool |
| our half from raw images (`--weights`) | as above + torch, torchvision, segmentation-models-pytorch 0.5.0, timm 1.0.26; `--paint-device cuda` needs an NVIDIA GPU and a CUDA build of torch 2.11.0 |
| blend (`blend_public.py`, `run_all.sh`) | **Linux** (the public solution's build stage imports the Unix-only module `resource`), bash, `sha256sum`; PyYAML, opencv-python-headless, scikit-image and openpyxl for the public solution's code |
| public-solution chain on new images (`partner_rebuild/`) | everything above + **Tesseract OCR 5** on the PATH (Apache-2.0; `sudo apt-get install -y tesseract-ocr`), the public solution's public dataset, the competition data, a CUDA GPU for the orientation stage unless `UMUD_ORIENT_CPU=1`. Without Tesseract the chain still runs but cannot read the muscle tags of new images and prints one WARNING with the number of images it could not read (also listed as `ocr_failed` in the chain's `result.json`); check `tesseract --version` (5.x) before running. The public solution's build stage for the 309 test images does not call Tesseract |

Our own muscle-tag reader (`code/final/tags.py`) does not use Tesseract: it matches 10 word templates by normalised cross-correlation.
Our chain runs used a machine with internet access for the pip installs and downloads; the chain itself does not download encoder weights. A run with internet off was tested only for the cached path and the blend, not for the chain.

## Verified environments
Kaggle Python image, CPU notebook, internet off (private Kaggle kernels built from this code; `verify/RESULTS.md`):
| Item | Version |
|---|---|
| Docker image | `gcr.io/kaggle-images/python@sha256:7de5e1496c568335455c8bb1f86f5c36f0591e87e92e9aa9f0eefcd07f227c66` (the competition kernels of November 2026 ran on `...@sha256:0717e81990be591f8c5f98f033d29ab23e9ffde057e5b3a6bd4371f93969e962` and gave the same output bytes) |
| OS / CPU | Linux 6.18 x86_64, glibc 2.39, 4 CPUs |
| Python | 3.13.18 |
| numpy / pandas / scipy / Pillow | 2.1.3 / 2.3.3 / 1.16.3 / 13.0.0 |
| PyYAML / opencv / scikit-image / openpyxl | 6.0.3 / 4.14.0 / 0.25.2 / 3.1.5 (preinstalled in that image) |
| torch / torchvision | 2.11.0+cpu / 0.26.0+cpu (raw-image runs only) |
| segmentation-models-pytorch / timm | **0.5.0** / **1.0.26** (pip-installed over the image's 1.0.30; raw-image runs only) |

Full `pip freeze` of that kernel (before those installs): `verify/pip_freeze_kaggle_cpu.txt`.
A clean virtual environment built from `requirements.txt` alone was used to run the reproduction of README section 2 on Windows 11 (with a stub for the Unix module `resource`, so only the blend step differs: one cell by 0.0001; `verify/RESULTS.md` section 9). On the Kaggle image the extra packages were already installed, which is why earlier runs did not need them.
Our code also ran on Windows 11 with Python 3.13.3; from the same member cache the output bytes are identical on Windows and Linux.

## Painter training
Docker image `pytorch/pytorch:2.11.0-cuda12.8-cudnn9-runtime` on an RTX 3090: Python 3.12.3, torch 2.11.0+cu128, CUDA 12.8, torchvision 0.26.0, segmentation-models-pytorch 0.5.0, timm 1.0.26, numpy 2.3.1, Pillow 12.2.0
(printed by every training stage; pins in `painter_training/round*/requirements.txt`).
