# Which script and settings made each painter weight

All three weights were trained from ImageNet encoders on the competition training masks only, on rented RTX 3090 GPUs (Vast.ai),
inside Docker image `pytorch/pytorch:2.11.0-cuda12.8-cudnn9-runtime` (Python 3.12.3, torch 2.11.0+cu128, CUDA 12.8,
segmentation-models-pytorch 0.5.0, timm 1.0.26, numpy 2.3.1, Pillow 12.2.0: the `VERSIONS` line printed by every stage of both job logs).
The job script downloads the competition data itself (`kaggle competitions download`), cleans it, trains, and paints the test maps.
No PA / FL / MT label and no test image label was used in training.

| Weight file (weights dataset, `painter/`) | sha256 | Made by | Job folder here | Run |
|---|---|---|---|---|
| `apo_best.pt` (214 MB) | e1c3124622fb3149edfaa7ce32d2e56cc79273fbf1fc4fa4f6a9bf0805191d80 | round 1, task apo: `run_remote.sh` (default MODE round1) -> `clean.py` -> `train.py --task apo` | `round1_apo/` | Vast instance 56061857, 2026-10-15 07:34-08:32 UTC, run id seg-real-2610150732 |
| `v2_fasc_best.pt` (215 MB) | cb222572aecd60530d9ef99a3cada0be382c05ffc60d074eba04177ef6656f1e | round 2, variant v2: `MODE=round2 run_remote.sh` -> `clean.py --size 1024 --dup-mode mean` -> `train.py --task fasc` | `round2_fasc/` | Vast instance 56091153, 2026-10-15 12:01-14:34 UTC, run id seg-real-2610151159 |
| `v3_fasc_best.pt` (97 MB) | 6a61b86dc2a3c71cbb7e276105063b7b84fd0743b8920663f890f8de14faa702 | round 2, variant v3 (same job) | `round2_fasc/` | same run |

Each weight file in the weights dataset is byte-identical to the file of the same run (`provenance/round*/weights_sha256.txt`, copied from the
run's own `SHA256SUMS.txt`; v2 is `weights/v2/fasc_best.pt`, v3 is `weights/v3/fasc_best.pt`). The two job folders are the job bundles the two runs used.
After the runs, comments, docstrings, one log message (the `ENCODER_WEIGHTS` line of `common.py`), help and print texts, and one echo text in
each `run_remote.sh` were edited; the code is otherwise identical (compared with `ast.dump`, docstrings removed). Each folder's `HASHES.txt` lists the hashes of the files as they were run; the hashes of the
published files are in `SHA256SUMS.txt` at the repository root.
The job bundles also held `vast_run.py`, the on-box runner of our private GPU-rental launcher (sha256 8d85751e..., identical in both rounds; it starts
`run_remote.sh`, watches it and uploads the results). It is not published because it is not needed to train; `HASHES.txt` still lists its hash.

## Settings (from the job logs and the run's own json reports in `provenance/`)
### apo_best.pt (round 1)
- Job line: `OUT_DIR=/workspace/out MAX_MINUTES=113 SIZE=768 APO=tu-convnext_small/40 FASC=tu-convnext_small/30 BS=8 WEIGHTS=imagenet`
- `clean.py`: apo pairs 1048 -> 874 train / 154 val after polarity fix and duplicate drop, group split (seed 0).
- `train.py --task apo`: U-Net, encoder `tu-convnext_small` (timm ImageNet weights), size 768 square canvas, BCE + Dice, fp16 autocast,
  batch 8, 40 epochs (4400 steps), seed 0. Best epoch 37, val Dice 0.8315 (`provenance/round1/train_apo.json`). `apo_best.pt` = best-val checkpoint.
- The same job also trained a fascicle model (`fasc_best.pt`, f895ed17); it is **not** used by the final pipeline.

### v2_fasc_best.pt and v3_fasc_best.pt (round 2)
- Job line: `MAX_MINUTES=188`, `ROUND2 variants=[v1 v2 v3] SIZE1=768 SIZE2=1024 enc=tu-convnext_small/tu-convnext_small/tu-efficientnetv2_rw_s
  epochs=30/30/30 bs=8/4/4 min=40/70/70 sigma=1.5/2.0/2.0 dice_w=0.2 ema=0.999 dup=mean (dup-union)`.
- Fascicle pairs: 2761 -> 1726 train / 318 val (exact duplicates dropped; differing duplicate paintings merged as a union, see the job folder README text in `run_remote.sh`).
- v2: `tu-convnext_small` + stem skip, size 1024, gaussian line target sigma 2.0, BCE + 0.2 Dice, EMA 0.999, batch 4, 26 epochs
  (the 70-minute budget re-planned 30 -> 26 after epoch 1), best epoch 17, val Dice 0.4733 (hard target), 0.6302 (soft target).
- v3: `tu-efficientnetv2_rw_s` (`efficientnetv2_rw_s.ra2_in1k`) + stem skip, same settings, 30 epochs, best epoch 21, val Dice 0.4734 / 0.6270.
- Saved weights are the EMA weights of the best-val epoch; the checkpoint stores encoder, size, stem_skip, target, sigma.
- Variant v1 (2867cbfd) of the same job is not used by the final pipeline.

### How the weights are used
`code/final/members.py paint`: apo map = `apo_best.pt`; fascicle map = `rint((v2 + v3) / 2)` of the two uint8 maps; each model predicts at the
original size padded to a multiple of 32, with horizontal-flip TTA. The submitted member cache was made from the maps these two jobs painted
on their GPUs (`infer.py`, fp16 autocast), then measured (`measure40.py` members) and stored by `code/final/offline/make_cache.py`.

## What cannot be traced exactly
- **The v2 + v3 average of the GPU maps.** The submitted member cache was measured from averaged maps (`r2_test_v23` in our working tree). The rule is the
  one in `members.py` (`rint((v2 + v3) / 2)`), but the exact script that wrote those averaged GPU maps was not kept; the averaged
  maps were checked only indirectly (CPU repaint vs stored maps: at most 1-2 grey levels on about 0.3 % of pixels).
- **Bit-exact retraining is not possible**: GPU training with fp16 autocast and cuDNN is not deterministic, and the epoch plan is fitted to
  the measured speed of the GPU (`MAX_MINUTES`, `V*_MIN`). On another GPU set `V2_EPOCHS=26` and a large `V2_MIN` to follow the same plan.
- The member measurement step for the GPU maps (`measure40.py` member configs, our working-tree member trees) ran in our working tree; its run folders are
  not kept (see `KNOWN_LIMITS.md` section 6). The member cache it produced is shipped, and Stage B (`--weights`) re-runs the same measurement code.
