import sys, time  # noqa: E401
if __name__ == "__main__":
    print("BOOT", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "train.py", flush=True)

"""train.py (brief 05a): one binary U-Net (apo or fasc) on the cache written by clean.py.

BCE + soft Dice, AdamW + warmup + per-step cosine, fp16 autocast (never bf16: T4 has none), on-device augmentation
(affine incl. hflip, brightness/contrast/gamma, speckle-like noise), best checkpoint by val Dice, `--max-minutes` budget:
after the first epoch the planned epoch count is rescaled to fit the budget (cosine over the effective count) and a hard
stop between steps keeps the best checkpoint. Only the best weights are written (no per-epoch checkpoints).

Round 2 (brief 06b) flags, all OFF by default so the defaults reproduce round 1 exactly (run_smoke.py S30 proves it):
  --target gauss --sigma S   soft Gaussian-profile line target (peak 1.0 on the painted line, sigma in train-scale px)
  --dice-w W                 loss = BCE + W * soft Dice (default 1.0 = round 1)
  --ema D                    EMA of the weights (decay D, warm-up min(D, (1+n)/(10+n))); val + checkpoint use the EMA copy
  --stem-skip                full-resolution conv stem skip (common.StemSkipUnet)
  --variant NAME             weights/NAME/<task>_best.pt, logs/train_<task>_NAME.json, logs/train_<task>_NAME_log.csv
Validation Dice is always computed against the HARD round-1 target (dilate(y, fasc_dilate) > 0.5) and selects the checkpoint;
Dice against the training target > 0.5 is logged next to it (identical in dilate mode).
"""
import argparse
import copy
import json
import math
import os

import numpy as np
import torch
import torch.nn.functional as F

import common as C


def augment(x, y, gen, dev):
    """x: (B,1,S,S) float 0..255, y: (B,1,S,S) float 0..1 (soft). Same geometry for both."""
    B, _, S, _ = x.shape

    def u(lo, hi, shape=(B,)):
        return lo + (hi - lo) * torch.rand(shape, generator=gen, device=dev)

    ang = u(-7.0, 7.0) * math.pi / 180.0
    sc = u(0.9, 1.1)
    flip = torch.where(torch.rand((B,), generator=gen, device=dev) < 0.5, -1.0, 1.0)
    tx, ty = u(-0.05, 0.05), u(-0.05, 0.05)
    cos, sin = torch.cos(ang), torch.sin(ang)
    theta = torch.zeros((B, 2, 3), device=dev)
    theta[:, 0, 0] = cos * flip / sc
    theta[:, 0, 1] = -sin / sc
    theta[:, 1, 0] = sin * flip / sc
    theta[:, 1, 1] = cos / sc
    theta[:, 0, 2] = tx
    theta[:, 1, 2] = ty
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    y = F.grid_sample(y, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    # photometric
    g = u(0.7, 1.5).view(B, 1, 1, 1)
    c = u(0.8, 1.25).view(B, 1, 1, 1)
    b = u(-20.0, 20.0).view(B, 1, 1, 1)
    x = 255.0 * (x / 255.0).clamp(0, 1) ** g
    x = (x - 128.0) * c + 128.0 + b
    sig = u(0.0, 0.12).view(B, 1, 1, 1)
    n = torch.randn((B, 1, S // 2, S // 2), generator=gen, device=dev)
    n = F.interpolate(n, size=(S, S), mode="bilinear", align_corners=False)
    x = (x * (1.0 + sig * n)).clamp(0, 255)
    return x, y


def dilate(y, d):
    return F.max_pool2d(y, 2 * d + 1, 1, d) if d > 0 else y


def gauss_target(y, sigma):
    """06b V1 soft line target. y (B,1,H,W) coverage 0..1. w = clamp(2y, 0, 1) (a pixel at least half covered by paint is ON
    the line, the same 0.5 cut as the hard target), then a separable weighted max-dilation with exp(-d^2 / 2 sigma^2):
    G(x) = max_p w(p) * exp(-|x - p|^2 / (2 sigma^2)) over a (2r+1)^2 window, r = ceil(3 sigma). For a binary line this is the
    exact Gaussian of the Euclidean distance: 1.0 on the line, exp(-2) at 2 sigma, < 0.012 at 3 sigma, 0 beyond r."""
    w = (2.0 * y).clamp(0.0, 1.0)
    r = int(math.ceil(3.0 * sigma))
    if r <= 0:
        return w
    k = [math.exp(-0.5 * (d / sigma) ** 2) for d in range(-r, r + 1)]
    out = w
    for dim in (3, 2):
        n = out.shape[dim]
        pad = F.pad(out, (r, r, 0, 0) if dim == 3 else (0, 0, r, r))
        acc = None
        for i, kv in enumerate(k):
            sl = pad.narrow(dim, i, n) * kv
            acc = sl if acc is None else torch.maximum(acc, sl)
        out = acc
    return out


def make_target(y, mode, dil, sigma):
    return gauss_target(y, sigma) if mode == "gauss" else dilate(y, dil)


def loss_fn(logits, y, dice_w=1.0):
    bce = F.binary_cross_entropy_with_logits(logits, y)
    p = torch.sigmoid(logits)
    inter = (p * y).flatten(1).sum(1)
    den = p.flatten(1).sum(1) + y.flatten(1).sum(1)
    dice = 1.0 - (2.0 * inter + 1.0) / (den + 1.0)
    return bce + dice_w * dice.mean()


class EMA:
    """EMA copy of every floating tensor of the state dict (params + BN buffers); integer buffers are copied."""

    def __init__(self, model, decay):
        self.m = copy.deepcopy(model).eval()
        for q in self.m.parameters():
            q.requires_grad_(False)
        self.decay = float(decay)
        self.n = 0

    @torch.no_grad()
    def update(self, model):
        self.n += 1
        d = min(self.decay, (1.0 + self.n) / (10.0 + self.n))
        src = model.state_dict()
        for k, v in self.m.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(src[k].detach(), alpha=1.0 - d)
            else:
                v.copy_(src[k])


@torch.no_grad()
def validate(model, X, Y, dev, amp, bs, dil, tmode="dilate", sigma=1.5, dice_w=1.0):
    """Returns (Dice vs the HARD round-1 target, val loss vs the training target, per-image hard Dice, Dice vs target > 0.5)."""
    model.eval()
    dices, losses, dtg = [], [], []
    for i in range(0, len(X), bs):
        x = torch.from_numpy(X[i:i + bs]).to(dev).float()[:, None]
        y0 = torch.from_numpy(Y[i:i + bs]).to(dev).float()[:, None] / 255.0
        y = dilate(y0, dil)
        t = y if tmode == "dilate" else make_target(y0, tmode, dil, sigma)
        with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=amp):
            lg = model(C.model_input(x).contiguous(memory_format=torch.channels_last))
        lg = lg.float()
        losses.append(float(loss_fn(lg, t, dice_w)))
        pred = torch.sigmoid(lg) > 0.5
        dices.append(C.dice_binary(pred, y > 0.5).cpu())
        dtg.append(C.dice_binary(pred, t > 0.5).cpu())
    model.train()
    d = torch.cat(dices)
    return float(d.mean()), float(np.mean(losses)), d, float(torch.cat(dtg).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean-dir", required=True)
    ap.add_argument("--task", choices=["apo", "fasc"], required=True)
    ap.add_argument("--encoder", default="tu-convnext_small")
    ap.add_argument("--weights", default="imagenet", help="imagenet | none (smoke only)")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--fasc-dilate", type=int, default=1, help="px (train scale) added to fascicle targets; apo uses 0")
    ap.add_argument("--max-minutes", type=float, default=0.0, help="training budget for this model; 0 = none")
    ap.add_argument("--out", required=True, help="output dir (weights/ and logs/ are created inside)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hb-interval", type=float, default=30.0)
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--limit-train", type=int, default=0)
    ap.add_argument("--target", choices=["dilate", "gauss"], default="dilate", help="06b: dilate = round 1")
    ap.add_argument("--sigma", type=float, default=1.5, help="gauss target sigma, px at the training scale")
    ap.add_argument("--dice-w", type=float, default=1.0, help="loss = BCE + dice_w * Dice (1.0 = round 1)")
    ap.add_argument("--ema", type=float, default=0.0, help="EMA decay (0 = off = round 1)")
    ap.add_argument("--stem-skip", action="store_true", help="full-resolution conv stem skip (06b V2)")
    ap.add_argument("--variant", default="", help="06b: weights/<variant>/, logs/train_<task>_<variant>.json")
    a = ap.parse_args()
    assert a.ema == 0.0 or 0.0 < a.ema < 1.0, "--ema must be 0 (off) or in (0, 1)"
    assert a.variant == "" or all(ch.isalnum() or ch in "_-" for ch in a.variant), "bad --variant"

    hb = C.Heartbeat(a.hb_interval)
    hb.update(stage="train_" + a.task)
    hb.start()
    C.log("VERSIONS", json.dumps(C.versions(), sort_keys=True))
    C.seed_all(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = (dev.type == "cuda") and not a.no_amp
    dil = a.fasc_dilate if a.task == "fasc" else 0
    cdir = os.path.join(a.clean_dir, a.task)
    rows = C.read_csv(os.path.join(cdir, "index.csv"))
    Xall = np.load(os.path.join(cdir, "images.npy"), mmap_mode="r")
    Yall = np.load(os.path.join(cdir, "masks.npy"), mmap_mode="r")
    tr = [int(r["idx"]) for r in rows if r["split"] == "train"]
    va = [int(r["idx"]) for r in rows if r["split"] == "val"]
    if a.limit_train:
        tr = tr[:a.limit_train]
    assert tr and va, "need non-empty train and val"
    Xtr, Ytr = np.ascontiguousarray(Xall[tr]), np.ascontiguousarray(Yall[tr])
    Xva, Yva = np.ascontiguousarray(Xall[va]), np.ascontiguousarray(Yall[va])
    size = Xtr.shape[-1]
    C.log("[train:%s] n_train=%d n_val=%d size=%d dilate=%d encoder=%s weights=%s amp=%s device=%s" % (
        a.task, len(tr), len(va), size, dil, a.encoder, a.weights, amp, dev))
    C.log("[train:%s] round2 config: variant=%s target=%s sigma=%.2f dice_w=%.3f ema=%.4f stem_skip=%s" % (
        a.task, a.variant or "(none)", a.target, a.sigma, a.dice_w, a.ema, a.stem_skip))

    model = C.build_model(a.encoder, a.weights, stem_skip=a.stem_skip).to(dev).to(memory_format=torch.channels_last)
    ema = EMA(model, a.ema) if a.ema > 0 else None
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    gen = torch.Generator(device=dev)
    gen.manual_seed(a.seed)
    cgen = torch.Generator()
    cgen.manual_seed(a.seed)

    spe = len(tr) // a.bs if len(tr) % a.bs < 2 and len(tr) >= a.bs else math.ceil(len(tr) / a.bs)
    planned = a.epochs
    total_steps = planned * spe
    warm = min(100, max(1, spe // 2))
    budget_s = a.max_minutes * 60.0
    wdir = os.path.join(a.out, "weights", a.variant) if a.variant else os.path.join(a.out, "weights")
    sfx = "_" + a.variant if a.variant else ""
    os.makedirs(wdir, exist_ok=True)
    os.makedirs(os.path.join(a.out, "logs"), exist_ok=True)
    wpath = os.path.join(wdir, "%s_best.pt" % a.task)
    logrows = []
    best, best_ep, skipped, gstep, ep, last_dice = -1.0, -1, 0, 0, 0, float("nan")
    best_tgt = float("nan")
    stopped_budget = False
    t0 = time.time()
    hb.update(step=0, n=total_steps)
    model.train()
    while ep < planned and not stopped_budget:
        te = time.time()
        perm = torch.randperm(len(tr), generator=cgen).numpy()
        run, nrun = 0.0, 0
        for s in range(spe):
            if budget_s and time.time() - t0 > budget_s:
                stopped_budget = True
                C.log("[train:%s] BUDGET reached (%.1f min) at epoch %d step %d: stopping cleanly" % (a.task, a.max_minutes, ep + 1, s))
                break
            idx = np.sort(perm[s * a.bs:(s + 1) * a.bs])
            x = torch.from_numpy(Xtr[idx]).to(dev).float()[:, None]
            y = torch.from_numpy(Ytr[idx]).to(dev).float()[:, None] / 255.0
            x, y = augment(x, y, gen, dev)
            y = make_target(y, a.target, dil, a.sigma)
            lr = a.lr * min(1.0, (gstep + 1) / warm) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, gstep / max(1, total_steps))))
            for g_ in opt.param_groups:
                g_["lr"] = lr
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=amp):
                lg = model(C.model_input(x).contiguous(memory_format=torch.channels_last))
            loss = loss_fn(lg.float(), y, a.dice_w)
            if not torch.isfinite(loss):
                skipped += 1
                opt.zero_grad(set_to_none=True)
                if skipped > 20:
                    raise RuntimeError("more than 20 non-finite losses")
                continue
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            if ema is not None:
                ema.update(model)
            gstep += 1
            if gstep % 5 == 0 or s == spe - 1:
                lv = float(loss.detach())
                run += lv
                nrun += 1
                hb.update(step=gstep, n=total_steps, loss=lv, dice=last_dice)
        vmodel = ema.m if ema is not None else model
        vd, vl, per_img, vdt = validate(vmodel, Xva, Yva, dev, amp, max(1, a.bs), dil, a.target, a.sigma, a.dice_w)
        last_dice = vd
        ep += 1
        trl = run / max(1, nrun)
        improved = vd > best
        if improved:
            best, best_ep, best_tgt = vd, ep, vdt
            torch.save({"state_dict": vmodel.state_dict(), "encoder": a.encoder, "task": a.task, "size": size,
                        "val_dice": vd, "epoch": ep, "dilate": dil, "stem_skip": bool(a.stem_skip), "target": a.target,
                        "sigma": a.sigma, "dice_w": a.dice_w, "ema": a.ema, "variant": a.variant, "val_dice_tgt": vdt}, wpath)
        el = time.time() - te
        C.log("EPOCH task=%s ep=%d/%d train_loss=%.4f val_loss=%.4f val_dice=%.4f best=%.4f(ep%d)%s lr=%.2e epoch_s=%.1f" % (
            a.task, ep, planned, trl, vl, vd, best, best_ep, " *" if improved else "", lr, el) + " val_dice_tgt=%.4f" % vdt)
        logrows.append([ep, "%.5f" % trl, "%.5f" % vl, "%.5f" % vd, "%.3e" % lr, "%.1f" % el, "%.5f" % vdt])
        hb.update(step=gstep, n=total_steps, dice=vd)
        if ep == 1 and budget_s and planned > 1:
            fit = max(1, int(budget_s * 0.97 / max(1e-6, time.time() - t0)))
            if fit < planned:
                C.log("[train:%s] budget %.1f min fits ~%d epochs (epoch=%.0fs): replanning %d -> %d" % (
                    a.task, a.max_minutes, fit, time.time() - t0, planned, fit))
                planned = fit
                total_steps = planned * spe
                hb.update(n=total_steps)
    train_s = time.time() - t0
    C.write_csv(os.path.join(a.out, "logs", "train_%s%s_log.csv" % (a.task, sfx)),
                ["epoch", "train_loss", "val_loss", "val_dice", "lr", "epoch_s", "val_dice_tgt"], logrows)
    goal = 0.90 if a.task == "apo" else 0.60
    summary = {"task": a.task, "encoder": a.encoder, "epochs_done": ep, "epochs_planned": planned, "epochs_requested": a.epochs,
               "best_val_dice": best, "best_epoch": best_ep, "train_s": round(train_s, 1), "skipped_nonfinite": skipped,
               "n_train": len(tr), "n_val": len(va), "size": size, "dilate": dil, "stopped_by_budget": stopped_budget,
               "goal_dice": goal, "goal_met": bool(best >= goal), "steps": gstep, "steps_per_s": round(gstep / max(1e-6, train_s), 3),
               "bs": a.bs, "variant": a.variant, "target": a.target, "sigma": a.sigma, "dice_w": a.dice_w, "ema": a.ema,
               "stem_skip": bool(a.stem_skip), "best_val_dice_tgt": best_tgt,
               "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if dev.type == "cuda" else 0.0}
    with open(os.path.join(a.out, "logs", "train_%s%s.json" % (a.task, sfx)), "w", newline="\n") as f:
        json.dump(summary, f, indent=1, sort_keys=True)
    C.log("TRAIN_DONE", json.dumps(summary, sort_keys=True))
    C.log("[train:%s] GOAL val_dice>=%.2f: %s (best %.4f) - reported only, goal not loosened" % (
        a.task, goal, "PASS" if best >= goal else "FAIL", best))
    hb.stop()


if __name__ == "__main__":
    main()
