#!/usr/bin/env python
"""Stand-alone orientation-field inference for the public-solution chain (GPL-3.0-only, own code; GPU needed to run).

Their `kaggle/fasc_orient_v1/train.py` writes the orientation maps only at the end of `main()`, after it has trained
five folds. For new images this adapter imports THEIR file as a module (read-only; its `main()` is not called) and
repeats the inference loop of `main()` (train.py lines 1209-1250: load `fold*.pt`, 5-fold + hflip TTA through
`predict_native`, write `<dataset>__fasc_orient_v1_{seg,cos2,sin2}.npz` through `NpzZip`) on the staged images.

The weights are the checkpoints their loop globs, i.e. `checkpoints/fold*.pt` as SAVED BY THE TRAINING RUN (float16
tensors, converted to float32 at load). The `checkpoints_fp32/` copies of our retrain are NOT what produced the maps
of the k = 2 pick; do not use them here unless the whole pick is rebuilt with them.

    python orient_infer.py --train-py DS/kaggle/fasc_orient_v1/train.py --ckpt-dir DIR_WITH_fold*.pt \
        --images STAGED_DIR --out OUT_DIR            # OUT_DIR/maskbank/test__fasc_orient_v1_*.npz
    python orient_infer.py --train-py ... --self-check --images STAGED_DIR   # CPU: import + viewport + input prep only
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np


def load_train(train_py: Path):
    spec = importlib.util.spec_from_file_location("partner_fasc_orient_v1", str(train_py))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)           # constants and functions only: main() is under `if __name__ == "__main__"`
    return mod


def self_check(mod, images: Path) -> dict:
    """CPU: their reader, viewport finder and input preparation on every staged image (no weights, no torch)."""
    files = sorted(p for p in images.iterdir() if p.suffix.lower() in mod.IMAGE_SUFFIXES)
    rows = []
    for p in files:
        g = mod.read_gray(p)
        box, kind = mod.viewport(g, p.suffix.lower())
        x1, y1, x2, y2 = box
        inp, m = mod.make_input(g[y1:y2, x1:x2])
        rows.append(dict(key=p.stem, shape=list(g.shape), layout=kind, box=list(box), input_shape=list(inp.shape)))
    return dict(n=len(rows), rows=rows[:5], model=mod.MODEL_NAME, channels=list(mod.CHANNELS), size=mod.SIZE)


def run(mod, ckpt_dir: Path, images: Path, out: Path, dataset: str = "test") -> dict:
    import torch
    cpu = not torch.cuda.is_available()
    if cpu and os.environ.get("UMUD_ORIENT_CPU") != "1":
        raise SystemExit("REFUSED: their predict_native uses .cuda(); run this on a GPU host (or set UMUD_ORIENT_CPU=1 for the declared CPU float32 variant)")
    if cpu:
        # Declared CPU variant (opt-in by the environment, never used by the GPU kernels or by the submitted file): the same two functions of their
        # file, without `.cuda()` and without the float16 autocast. Their module on disk is not edited; the maps differ from the GPU maps by float rounding only.
        def _forward_maps(model, x, torch_, tta):
            b = x.shape[0]
            xin = torch_.cat([x, torch_.flip(x, dims=[3])], 0) if tta else x
            out = model(xin).float()
            p, c, s = torch_.sigmoid(out[:b, 0]), torch_.tanh(out[:b, 1]), torch_.tanh(out[:b, 2])
            if tta:
                of = torch_.flip(out[b:], dims=[3])
                p = 0.5 * (p + torch_.sigmoid(of[:, 0]))
                c = 0.5 * (c + torch_.tanh(of[:, 1]))
                s = 0.5 * (s - torch_.tanh(of[:, 2]))
            return p, c, s

        def _predict_native(models, gray, box, torch_):
            x1, y1, x2, y2 = box
            inp, m = mod.make_input(gray[y1:y2, x1:x2])
            x = mod.to_input(torch_.from_numpy(inp[None]), torch_)
            acc = None
            with torch_.no_grad():
                for model in models:
                    p, c, s = _forward_maps(model, x, torch_, True)
                    cur = torch_.stack([p[0], c[0], s[0]], -1)
                    acc = cur if acc is None else acc + cur
            maps = (acc / len(models)).cpu().numpy().astype(np.float32)
            back = mod.unletterbox(maps, m, x2 - x1, y2 - y1)
            full = np.zeros((gray.shape[0], gray.shape[1], 3), np.float32)
            full[y1:y2, x1:x2] = back
            return mod.encode_channels(full[..., 0], full[..., 1], full[..., 2]), maps
        mod.predict_native = _predict_native
        print("orient_infer: CPU float32 variant (UMUD_ORIENT_CPU=1)", flush=True)
    ckpts = sorted(ckpt_dir.glob("fold*.pt"))
    if len(ckpts) != 5:
        raise SystemExit(f"REFUSED: expected 5 fold checkpoints in {ckpt_dir}, found {[c.name for c in ckpts]}")
    mb = out / "maskbank"
    mb.mkdir(parents=True, exist_ok=True)
    models = []
    for cp in ckpts:
        m = mod.build_model(pretrained=False)
        st = torch.load(cp, map_location="cpu", weights_only=False)
        m.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in st["state_dict"].items()})
        models.append((m.eval().to(memory_format=torch.channels_last)) if cpu else m.cuda().eval().to(memory_format=torch.channels_last))
    files = sorted(p for p in images.iterdir() if p.suffix.lower() in mod.IMAGE_SUFFIXES)
    writers = {ch: mod.NpzZip(mb / f"{dataset}__{mod.MODEL_NAME}_{ch}.npz") for ch in mod.CHANNELS}
    manifest, vps, failed = [], [], []
    for p in files:                                     # images are independent: order and names do not matter
        try:
            gray = mod.read_gray(p)
            box, kind = mod.viewport(gray, p.suffix.lower())
            enc, _ = mod.predict_native(models, gray, box, torch)
            for ch in mod.CHANNELS:
                writers[ch].add(p.stem, enc[ch])
            manifest.append([dataset, p.stem, p.name, gray.shape[0], gray.shape[1]])
            vps.append([dataset, p.stem, kind, *box])
        except Exception as e:                          # noqa: BLE001
            failed.append(dict(file=p.name, error=repr(e)[:200]))
    for w in writers.values():
        w.close()
    with open(mb / "manifest.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["dataset", "image_id", "source_filename", "height", "width"])
        w.writerows(manifest)
    with open(mb / f"{mod.MODEL_NAME}_viewports.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["dataset", "image_id", "layout", "x1", "y1", "x2", "y2"])
        w.writerows(vps)
    return dict(n_ok=len(manifest), failed=failed, checkpoints=[c.name for c in ckpts])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-py", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--ckpt-dir")
    ap.add_argument("--out")
    ap.add_argument("--self-check", action="store_true")
    a = ap.parse_args()
    mod = load_train(Path(a.train_py))
    if a.self_check:
        print(json.dumps(self_check(mod, Path(a.images)), indent=1))
    else:
        print(json.dumps(run(mod, Path(a.ckpt_dir), Path(a.images), Path(a.out)), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
