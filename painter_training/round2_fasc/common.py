"""Shared helpers for the segmentation scripts. Imported AFTER the entry script has printed BOOT.

Pixel-centre convention (documented, tested by pixel-centre checks of the original job bundle):
  every resize is F.interpolate(mode="bilinear", align_corners=False): pixel i of an N-pixel axis has its centre at i + 0.5,
  and a resize N -> M maps centre (i + 0.5) to (i + 0.5) * M / N. Padding is only added at the right/bottom, so no
  coordinate offset is introduced. Prediction maps are cropped to the valid area and resized back to the ORIGINAL size
  with the same rule.
"""
import csv
import hashlib
import os
import random
import sys
import threading
import time
from datetime import datetime, timezone

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

IMG_EXT = (".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp")
IMAGENET_MEAN = 0.449  # mean of the ImageNet RGB means, used for the replicated gray channel
IMAGENET_STD = 0.226
_T0 = time.time()


def utc():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log(*a):
    print(*a, flush=True)


def elapsed():
    return time.time() - _T0


# --------------------------------------------------------------------------- heartbeat
class Heartbeat:
    """Background thread: prints a HEARTBEAT line at least every `interval` s even when the main thread is busy."""

    def __init__(self, interval=30.0):
        self.interval = float(interval)
        self.stage = "init"
        self.step = 0
        self.n = 0
        self.loss = float("nan")
        self.dice = float("nan")
        self._t_stage = time.time()
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._th = None
        self.count = 0

    def update(self, stage=None, step=None, n=None, loss=None, dice=None):
        with self._lock:
            if stage is not None and stage != self.stage:
                self.stage = stage
                self._t_stage = time.time()
                self.step = 0
                self.n = 0
            if step is not None:
                self.step = int(step)
            if n is not None:
                self.n = int(n)
            if loss is not None:
                self.loss = float(loss)
            if dice is not None:
                self.dice = float(dice)

    def line(self):
        with self._lock:
            el = time.time() - self._t_stage
            if self.step > 0 and self.n > 0 and el > 0:
                eta = "%ds" % int(el / self.step * max(self.n - self.step, 0))
            else:
                eta = "?"
            return "HEARTBEAT stage=%s step=%d/%d loss=%.5f dice=%.4f elapsed=%ds eta=%s" % (
                self.stage, self.step, self.n, self.loss, self.dice, int(elapsed()), eta)

    def beat(self):
        self.count += 1
        print(self.line(), flush=True)

    def _run(self):
        while not self._stop.wait(self.interval):
            self.beat()

    def start(self):
        self.beat()
        self._th = threading.Thread(target=self._run, name="heartbeat", daemon=True)
        self._th.start()
        return self

    def stop(self):
        self._stop.set()


# --------------------------------------------------------------------------- misc
def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def versions():
    out = {"python": sys.version.split()[0], "torch": torch.__version__, "cuda": str(torch.version.cuda),
           "cuda_available": str(torch.cuda.is_available())}
    for mod in ("segmentation_models_pytorch", "timm", "numpy", "PIL"):
        try:
            m = __import__(mod)
            out[mod] = getattr(m, "__version__", "?")
        except Exception as e:  # noqa: BLE001
            out[mod] = "MISSING(%s)" % type(e).__name__
    try:
        if torch.cuda.is_available():
            out["gpu"] = torch.cuda.get_device_name(0)
    except Exception as e:  # noqa: BLE001
        out["gpu"] = "unavailable(%s)" % type(e).__name__
    return out


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_array(a):
    h = hashlib.sha256()
    h.update(str(a.shape).encode())
    h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def write_csv(path, header, rows):
    with open(path, "w", newline="\n", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fwd(p):
    return str(p).replace("\\", "/")


def list_images(folder):
    out = []
    for root, _dirs, files in os.walk(folder):
        for fn in files:
            if fn.lower().endswith(IMG_EXT):
                out.append(os.path.join(root, fn))
    return sorted(out)


# --------------------------------------------------------------------------- image / mask loading
def load_gray(path):
    """One loader for train AND infer: uint8 2-D array (H, W). 16-bit images are scaled /256."""
    im = Image.open(path)
    if im.mode in ("I;16", "I;16B", "I;16L"):
        a = np.array(im).astype(np.float32) / 256.0
        return np.clip(np.rint(a), 0, 255).astype(np.uint8)
    if im.mode in ("I", "F"):
        a = np.array(im).astype(np.float32)
        a = a / 256.0 if a.max() > 255 else a
        return np.clip(np.rint(a), 0, 255).astype(np.uint8)
    return np.array(im.convert("L"))


# --------------------------------------------------------------------------- geometry
def resize_t(x, h, w, align_corners=False):
    """x: (N, C, H, W) float. Bilinear with antialias, pixel-centre convention (align_corners=False)."""
    if tuple(x.shape[-2:]) == (h, w):
        return x
    return F.interpolate(x, size=(h, w), mode="bilinear", align_corners=align_corners, antialias=True)


def scaled_hw(H, W, size):
    s = float(size) / float(max(H, W))
    return max(1, int(round(H * s))), max(1, int(round(W * s)))


def to_canvas(arr, size, square, align_corners=False):
    """arr: (H, W) uint8 or float 0..255. Long side -> `size`, aspect kept, pad right/bottom with 0.
    square=True: canvas size x size (training). square=False: pad to a multiple of 32 only (inference).
    Returns float tensor (1, 1, ch, cw) in 0..255 and the valid (h, w)."""
    assert size % 32 == 0, "size must be a multiple of 32"
    H, W = arr.shape
    h, w = scaled_hw(H, W, size)
    x = torch.from_numpy(np.ascontiguousarray(arr)).float()[None, None]
    x = resize_t(x, h, w, align_corners)
    if square:
        ch, cw = size, size
    else:
        ch, cw = ((h + 31) // 32) * 32, ((w + 31) // 32) * 32
    canvas = torch.zeros((1, 1, ch, cw), dtype=torch.float32)
    canvas[..., :h, :w] = x
    return canvas, (h, w)


def from_canvas(p, valid_hw, H, W, align_corners=False):
    """p: (1, 1, ch, cw) float map on the canvas -> (H, W) float32 numpy at the ORIGINAL size."""
    h, w = valid_hw
    q = p[..., :h, :w]
    q = resize_t(q, H, W, align_corners)
    return q[0, 0].float().cpu().numpy()


def model_input(x255):
    """(N, 1, h, w) in 0..255 -> (N, 3, h, w) normalised, gray replicated to 3 channels."""
    x = (x255 / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    return x.repeat(1, 3, 1, 1)


# --------------------------------------------------------------------------- model
class PretrainedError(RuntimeError):
    pass


def _conv_bn_relu(cin, cout, stride=1):
    return torch.nn.Sequential(torch.nn.Conv2d(cin, cout, 3, stride, 1, bias=False), torch.nn.BatchNorm2d(cout),
                               torch.nn.ReLU(inplace=True))


class StemSkipUnet(torch.nn.Module):
    """V2: smp U-Net + a small full-resolution conv stem. The stem's 1/1 features (C1 ch) and 1/2 features (C2 ch) are
    concatenated into the skip of the last two decoder blocks (1/4 -> 1/2 and 1/2 -> 1/1). Works whether the encoder's own 1/2
    feature has 0 channels (ConvNeXt: first feature at 1/4) or not (EfficientNet). The last two decoder blocks are rebuilt with
    the wider skip (random init); everything else is the stock smp U-Net."""

    def __init__(self, unet, c1=16, c2=32):
        super().__init__()
        from segmentation_models_pytorch.decoders.unet.decoder import UnetDecoderBlock
        self.unet = unet
        self.stem1 = torch.nn.Sequential(_conv_bn_relu(3, c1), _conv_bn_relu(c1, c1))
        self.stem2 = torch.nn.Sequential(_conv_bn_relu(c1, c2, 2), _conv_bn_relu(c2, c2))
        blocks = unet.decoder.blocks
        n = len(blocks)
        assert n >= 3, "stem skip needs a >= 3-block decoder"
        for bi, extra in ((n - 2, c2), (n - 1, c1)):
            old = blocks[bi]
            in_ch = blocks[bi - 1].conv2[0].out_channels
            skip_old = old.conv1[0].in_channels - in_ch
            out_ch = old.conv1[0].out_channels
            blocks[bi] = UnetDecoderBlock(in_ch, skip_old + extra, out_ch, interpolation_mode=old.interpolation_mode)

    def forward(self, x):
        feats = self.unet.encoder(x)
        s1 = self.stem1(x)
        s2 = self.stem2(s1)
        dec = self.unet.decoder
        shapes = [f.shape[2:] for f in feats][::-1]
        fs = feats[1:][::-1]
        skips = list(fs[1:])
        skips[-1] = torch.cat([skips[-1], s2.to(skips[-1].dtype)], 1)  # encoder 1/2 feature (maybe 0 ch) + stem 1/2
        skips.append(s1)
        y = dec.center(fs[0])
        for i, blk in enumerate(dec.blocks):
            h, w = shapes[i + 1]
            y = blk(y, h, w, skip_connection=skips[i] if i < len(skips) else None)
        return self.unet.segmentation_head(y)


def build_model(encoder, weights, stem_skip=False):
    import segmentation_models_pytorch as smp
    w = None if weights in ("none", "", None) else weights
    try:
        m = smp.Unet(encoder_name=encoder, encoder_weights=w, in_channels=3, classes=1)
    except Exception as e:  # noqa: BLE001
        if w is not None:
            raise PretrainedError("could not build %s with weights=%s: %s: %s" % (encoder, w, type(e).__name__, e))
        raise
    log("ENCODER_WEIGHTS %s %s" % (encoder, ("%s loaded" % w) if w else "NONE (no pretrained encoder weights; parameters come from the checkpoint loaded next, if any)"))
    if stem_skip:
        m = StemSkipUnet(m)
        log("STEM_SKIP on: full-res + 1/2 conv stem concatenated into the last two decoder blocks")
    return m


def dice_binary(pred, target, eps=1e-6):
    """pred/target bool tensors (N, ...). Per-image Dice; empty-vs-empty = 1. Returns tensor (N,)."""
    p = pred.flatten(1).float()
    t = target.flatten(1).float()
    inter = (p * t).sum(1)
    den = p.sum(1) + t.sum(1)
    return torch.where(den > 0, (2 * inter + eps) / (den + eps), torch.ones_like(den))


@torch.no_grad()
def predict_prob(model, gray, size, device, amp, tta=True):
    """gray: (H, W) uint8. Returns float32 probability map (H, W) at the original size. hflip TTA = mean of plain and
    un-flipped flipped prediction (flip applied to the whole padded canvas, so it is an exact symmetry)."""
    H, W = gray.shape
    canvas, valid = to_canvas(gray, size, square=False)
    x = model_input(canvas.to(device))
    use_amp = bool(amp) and device.type == "cuda"
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
        p = torch.sigmoid(model(x).float())
        if tta:
            p2 = torch.sigmoid(model(torch.flip(x, dims=[3])).float())
            p = 0.5 * (p + torch.flip(p2, dims=[3]))
    return from_canvas(p.float(), valid, H, W)


# --------------------------------------------------------------------------- maps + manifest
def write_map(path, prob, expect_hw):
    """prob float (H, W) in 0..1 -> uint8 PNG 0..255; asserts the size equals the original image size."""
    arr = np.clip(np.rint(np.asarray(prob, dtype=np.float32) * 255.0), 0, 255).astype(np.uint8)
    if tuple(arr.shape) != tuple(expect_hw):
        raise ValueError("map shape %s != original size %s for %s" % (arr.shape, tuple(expect_hw), path))
    Image.fromarray(arr).save(path, format="PNG")
    return sha256_file(path)


class ManifestError(RuntimeError):
    pass


def verify_manifest(manifest_csv, maps_dir, kinds, expected_rows=None):
    """Re-reads every PNG named in the manifest: exists, sha256 matches, size == (width, height), mode L uint8."""
    rows = read_csv(manifest_csv)
    errs = []
    if expected_rows is not None and len(rows) != expected_rows:
        errs.append("manifest has %d rows, expected %d" % (len(rows), expected_rows))
    any_range = False
    for r in rows:
        for k in kinds:
            p = os.path.join(maps_dir, "%s_%s.png" % (r["image_id"], k))
            if not os.path.exists(p):
                errs.append("missing " + fwd(p))
                continue
            if sha256_file(p) != r[k + "_sha256"]:
                errs.append("sha256 mismatch " + fwd(p))
            im = Image.open(p)
            if im.mode != "L" or im.size != (int(r["width"]), int(r["height"])):
                errs.append("bad mode/size %s %s %s (manifest %sx%s)" % (fwd(p), im.mode, im.size, r["width"], r["height"]))
            a = np.array(im)
            if a.dtype != np.uint8:
                errs.append("dtype " + fwd(p))
            if a.min() < a.max():
                any_range = True
    if rows and not any_range:
        errs.append("all maps are constant (no dynamic range)")
    if errs:
        raise ManifestError("; ".join(errs[:10]) + (" ... (%d errors)" % len(errs) if len(errs) > 10 else ""))
    return len(rows)
