import sys, time  # noqa: E401
if __name__ == "__main__":
    print("BOOT", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "infer.py", flush=True)

"""infer.py (brief 05a): paint the test set with the trained apo/fasc U-Nets (hflip TTA) at the ORIGINAL image size.

Outputs under --out:
  maps/<image_id>_apo.png, maps/<image_id>_fasc.png   uint8 = round(probability * 255), original W x H, mode L
  maps/MANIFEST.csv   image_id (file stem, e.g. IMG_00001), filename (with extension, = submission image_id),
                      width, height, apo_sha256, fasc_sha256 (sha256 of the PNG file bytes)
  maps_val/<stem>_<task>.png (+ _gt.png, 0/255 original-size ground truth) for a sample of val images, MANIFEST.csv (long
  format), val_dice.csv (Dice at original resolution, threshold 0.5)
  results.csv   model, epochs, val_dice, train_s, infer_s  (val_dice = best val Dice from training, train-scale)

Round 2 (brief 06b): `--weights-subdir V` reads <weights-dir>/V/<task>_best.pt and train_<task>_V.json and writes maps_V/,
maps_val_V/, results_V.csv instead. The model (encoder, stem skip) and the input size come ONLY from the checkpoint (an
explicit --size still overrides the size). The val sample is skipped cleanly when --n-val 0 or no <clean-dir>/<task>/index.csv
exists; a missing train json gives a nan row instead of a crash.
"""
import argparse
import json
import os

import numpy as np
import torch
from PIL import Image

import common as C
import clean as CL


def load_task_model(weights_dir, task, dev):
    ck = torch.load(os.path.join(weights_dir, "%s_best.pt" % task), map_location="cpu", weights_only=False)
    m = C.build_model(ck["encoder"], "none", stem_skip=bool(ck.get("stem_skip", False)))
    m.load_state_dict(ck["state_dict"])
    m = m.to(dev).to(memory_format=torch.channels_last).eval()
    return m, ck


def sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean-dir", default="", help="clean cache (only for the val sample; optional)")
    ap.add_argument("--test-dir", required=True)
    ap.add_argument("--weights-dir", required=True, help="dir with apo_best.pt / fasc_best.pt")
    ap.add_argument("--train-json-dir", required=True, help="dir with train_<task>.json (for results.csv)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tasks", default="apo,fasc")
    ap.add_argument("--size", type=int, default=0, help="0 = use the size stored in the checkpoint")
    ap.add_argument("--n-val", type=int, default=20)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no-tta", action="store_true")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--hb-interval", type=float, default=30.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--weights-subdir", default="", help="06b variant name: weights/<v>/, maps_<v>/, results_<v>.csv")
    a = ap.parse_args()
    v = a.weights_subdir
    assert v == "" or all(ch.isalnum() or ch in "_-" for ch in v), "bad --weights-subdir"
    sfx = "_" + v if v else ""
    wdir = os.path.join(a.weights_dir, v) if v else a.weights_dir

    hb = C.Heartbeat(a.hb_interval)
    hb.update(stage="infer")
    hb.start()
    C.log("VERSIONS", json.dumps(C.versions(), sort_keys=True))
    C.seed_all(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = (dev.type == "cuda") and not a.no_amp
    tasks = a.tasks.split(",")
    models, sizes = {}, {}
    for t in tasks:
        models[t], ck = load_task_model(wdir, t, dev)
        sizes[t] = a.size or int(ck["size"])
        C.log("[infer] loaded %s encoder=%s size=%d ckpt_val_dice=%.4f epoch=%d" % (t, ck["encoder"], sizes[t], ck["val_dice"], ck["epoch"]))
        if v or ck.get("stem_skip"):
            C.log("[infer] %s checkpoint config: variant=%s stem_skip=%s target=%s ema=%s" % (
                t, ck.get("variant", ""), ck.get("stem_skip", False), ck.get("target", "dilate"), ck.get("ema", 0.0)))
    infer_t = {t: 0.0 for t in tasks}
    maps_dir = os.path.join(a.out, "maps" + sfx)
    val_dir = os.path.join(a.out, "maps_val" + sfx)
    os.makedirs(maps_dir, exist_ok=True)
    os.makedirs(val_dir, exist_ok=True)
    val_idx = {}
    for t in tasks:
        ip = os.path.join(a.clean_dir, t, "index.csv") if a.clean_dir else ""
        if a.n_val > 0 and ip and os.path.exists(ip):
            idx = [r for r in C.read_csv(ip) if r["split"] == "val"]
            val_idx[t] = sorted(idx, key=lambda r: r["sha256"])[:a.n_val]
        else:
            val_idx[t] = []
            C.log("[infer] val sample for %s SKIPPED (n_val=%d, index=%s)" % (t, a.n_val, C.fwd(ip) if ip else "(no --clean-dir)"))

    files = C.list_images(a.test_dir)
    if a.limit:
        files = files[:a.limit]
    if not files:
        raise RuntimeError("no test images in %s" % a.test_dir)
    n_total = len(files) + sum(len(x) for x in val_idx.values())
    done = 0
    hb.update(step=0, n=n_total)
    man = []
    for p in files:
        fn = os.path.basename(p)
        stem = os.path.splitext(fn)[0]
        gray = C.load_gray(p)
        H, W = gray.shape
        row = {"image_id": stem, "filename": fn, "width": W, "height": H}
        for t in tasks:
            t1 = time.time()
            prob = C.predict_prob(models[t], gray, sizes[t], dev, amp, tta=not a.no_tta)
            sync(dev)
            infer_t[t] += time.time() - t1
            row[t + "_sha256"] = C.write_map(os.path.join(maps_dir, "%s_%s.png" % (stem, t)), prob, (H, W))
        man.append(row)
        done += 1
        hb.update(step=done)
    hdr = ["image_id", "filename", "width", "height"] + [t + "_sha256" for t in tasks]
    C.write_csv(os.path.join(maps_dir, "MANIFEST.csv"), hdr, [[r[h] for h in hdr] for r in man])
    nrows = C.verify_manifest(os.path.join(maps_dir, "MANIFEST.csv"), maps_dir, tasks, expected_rows=len(files))
    C.log("MANIFEST_OK test rows=%d maps=%d" % (nrows, nrows * len(tasks)))

    # validation sample (original resolution Dice = positive control independent of the train-scale Dice)
    vrows, vdice = [], []
    for t in tasks:
        for r in val_idx[t]:
            gray = C.load_gray(r["img_path"])
            H, W = gray.shape
            struct, _ = CL.load_mask(r["mask_path"])
            gt = np.array(Image.fromarray(struct.astype(np.uint8) * 255).resize((W, H), Image.NEAREST)) > 127
            t1 = time.time()
            prob = C.predict_prob(models[t], gray, sizes[t], dev, amp, tta=not a.no_tta)
            sync(dev)
            infer_t[t] += time.time() - t1
            pth = os.path.join(val_dir, "%s_%s.png" % (r["stem"], t))
            sha = C.write_map(pth, prob, (H, W))
            gpth = os.path.join(val_dir, "%s_%s_gt.png" % (r["stem"], t))
            Image.fromarray(gt.astype(np.uint8) * 255).save(gpth, format="PNG")
            pred = prob > 0.5
            den = pred.sum() + gt.sum()
            d = 1.0 if den == 0 else 2.0 * float((pred & gt).sum()) / float(den)
            vdice.append((t, d))
            vrows.append([r["stem"], t, "%s_%s.png" % (r["stem"], t), W, H, sha, C.sha256_file(gpth), "%.5f" % d])
            done += 1
            hb.update(step=done)
    C.write_csv(os.path.join(val_dir, "MANIFEST.csv"), ["image_id", "task", "filename", "width", "height", "sha256", "gt_sha256", "dice_orig_res"], vrows)
    for r in vrows:  # re-read + verify val maps
        im = Image.open(os.path.join(val_dir, r[2]))
        assert im.size == (int(r[3]), int(r[4])) and im.mode == "L", "val map size/mode mismatch " + r[2]
        assert C.sha256_file(os.path.join(val_dir, r[2])) == r[5], "val map sha mismatch " + r[2]
    for t in tasks:
        ds = [d for tt, d in vdice if tt == t]
        if ds:
            C.log("VAL_ORIG_RES_DICE task=%s mean=%.4f n=%d" % (t, float(np.mean(ds)), len(ds)))

    res = []
    for t in tasks:
        jp = os.path.join(a.train_json_dir, "train_%s%s.json" % (t, sfx))
        if os.path.exists(jp):
            with open(jp) as f:
                tj = json.load(f)
            res.append(["%s:%s" % (t, tj["encoder"]), tj["epochs_done"], "%.5f" % tj["best_val_dice"], tj["train_s"], "%.1f" % infer_t[t]])
        else:
            C.log("[infer] no train json %s: results row with nan" % C.fwd(jp))
            res.append(["%s:%s" % (t, "?"), "nan", "nan", "nan", "%.1f" % infer_t[t]])
    C.write_csv(os.path.join(a.out, "results%s.csv" % sfx), ["model", "epochs", "val_dice", "train_s", "infer_s"], res)
    C.log("INFER_DONE", json.dumps({t: round(v, 1) for t, v in infer_t.items()}))
    hb.stop()


if __name__ == "__main__":
    main()
