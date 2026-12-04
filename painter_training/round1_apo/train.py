import sys, time  # noqa: E401
if __name__ == "__main__":
    print("BOOT", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "train.py", flush=True)

"""train.py: one binary U-Net (apo or fasc) on the cache written by clean.py.

BCE + soft Dice, AdamW + warmup + per-step cosine, fp16 autocast (never bf16: T4 has none), on-device augmentation
(affine incl. hflip, brightness/contrast/gamma, speckle-like noise), best checkpoint by val Dice, `--max-minutes` budget:
after the first epoch the planned epoch count is rescaled to fit the budget (cosine over the effective count) and a hard
stop between steps keeps the best checkpoint. Only the best weights are written (no per-epoch checkpoints).
"""
import argparse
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


def loss_fn(logits, y):
    bce = F.binary_cross_entropy_with_logits(logits, y)
    p = torch.sigmoid(logits)
    inter = (p * y).flatten(1).sum(1)
    den = p.flatten(1).sum(1) + y.flatten(1).sum(1)
    dice = 1.0 - (2.0 * inter + 1.0) / (den + 1.0)
    return bce + dice.mean()


@torch.no_grad()
def validate(model, X, Y, dev, amp, bs, dil):
    model.eval()
    dices, losses = [], []
    for i in range(0, len(X), bs):
        x = torch.from_numpy(X[i:i + bs]).to(dev).float()[:, None]
        y = dilate(torch.from_numpy(Y[i:i + bs]).to(dev).float()[:, None] / 255.0, dil)
        with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=amp):
            lg = model(C.model_input(x).contiguous(memory_format=torch.channels_last))
        lg = lg.float()
        losses.append(float(loss_fn(lg, y)))
        dices.append(C.dice_binary(torch.sigmoid(lg) > 0.5, y > 0.5).cpu())
    model.train()
    d = torch.cat(dices)
    return float(d.mean()), float(np.mean(losses)), d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean-dir", required=True)
    ap.add_argument("--task", choices=["apo", "fasc"], required=True)
    ap.add_argument("--encoder", default="tu-convnext_small")
    ap.add_argument("--weights", default="imagenet", help="imagenet | none (no pretrained encoder weights)")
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
    a = ap.parse_args()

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

    model = C.build_model(a.encoder, a.weights).to(dev).to(memory_format=torch.channels_last)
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
    os.makedirs(os.path.join(a.out, "weights"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "logs"), exist_ok=True)
    wpath = os.path.join(a.out, "weights", "%s_best.pt" % a.task)
    logrows = []
    best, best_ep, skipped, gstep, ep, last_dice = -1.0, -1, 0, 0, 0, float("nan")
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
            y = dilate(y, dil)
            lr = a.lr * min(1.0, (gstep + 1) / warm) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, gstep / max(1, total_steps))))
            for g_ in opt.param_groups:
                g_["lr"] = lr
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=amp):
                lg = model(C.model_input(x).contiguous(memory_format=torch.channels_last))
            loss = loss_fn(lg.float(), y)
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
            gstep += 1
            if gstep % 5 == 0 or s == spe - 1:
                lv = float(loss.detach())
                run += lv
                nrun += 1
                hb.update(step=gstep, n=total_steps, loss=lv, dice=last_dice)
        vd, vl, per_img = validate(model, Xva, Yva, dev, amp, max(1, a.bs), dil)
        last_dice = vd
        ep += 1
        trl = run / max(1, nrun)
        improved = vd > best
        if improved:
            best, best_ep = vd, ep
            torch.save({"state_dict": model.state_dict(), "encoder": a.encoder, "task": a.task, "size": size,
                        "val_dice": vd, "epoch": ep, "dilate": dil}, wpath)
        el = time.time() - te
        C.log("EPOCH task=%s ep=%d/%d train_loss=%.4f val_loss=%.4f val_dice=%.4f best=%.4f(ep%d)%s lr=%.2e epoch_s=%.1f" % (
            a.task, ep, planned, trl, vl, vd, best, best_ep, " *" if improved else "", lr, el))
        logrows.append([ep, "%.5f" % trl, "%.5f" % vl, "%.5f" % vd, "%.3e" % lr, "%.1f" % el])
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
    C.write_csv(os.path.join(a.out, "logs", "train_%s_log.csv" % a.task),
                ["epoch", "train_loss", "val_loss", "val_dice", "lr", "epoch_s"], logrows)
    goal = 0.90 if a.task == "apo" else 0.60
    summary = {"task": a.task, "encoder": a.encoder, "epochs_done": ep, "epochs_planned": planned, "epochs_requested": a.epochs,
               "best_val_dice": best, "best_epoch": best_ep, "train_s": round(train_s, 1), "skipped_nonfinite": skipped,
               "n_train": len(tr), "n_val": len(va), "size": size, "dilate": dil, "stopped_by_budget": stopped_budget,
               "goal_dice": goal, "goal_met": bool(best >= goal), "steps": gstep, "steps_per_s": round(gstep / max(1e-6, train_s), 3)}
    with open(os.path.join(a.out, "logs", "train_%s.json" % a.task), "w", newline="\n") as f:
        json.dump(summary, f, indent=1, sort_keys=True)
    C.log("TRAIN_DONE", json.dumps(summary, sort_keys=True))
    C.log("[train:%s] GOAL val_dice>=%.2f: %s (best %.4f) - reported only, goal not loosened" % (
        a.task, goal, "PASS" if best >= goal else "FAIL", best))
    hb.stop()


if __name__ == "__main__":
    main()
