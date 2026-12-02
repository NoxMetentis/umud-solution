import sys, time  # noqa: E401
if __name__ == "__main__":
    print("BOOT", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "clean.py", flush=True)

"""clean.py (brief 05a): pair images/masks, fix mask polarity, dedupe, group + split, write fixed-size training caches.

For each set (apo, fasc) writes, into <out>/<set>/:
  images.npy  (N, S, S) uint8   gray image, long side -> S, aspect kept, padded right/bottom with 0
  masks.npy   (N, S, S) uint8   structure coverage 0..255 (mask resized to the IMAGE size with nearest first, then to the
                                canvas with the same antialiased bilinear as the image => soft labels)
  index.csv                      one row per array row (first `n_kept` rows of the arrays are valid)
  stats.json                     every count the brief asks for
Split rule (documented in README.md): groups = connected components of (a) identical gray-pixel hash,
(b) near-duplicate thumbnails anywhere (32x32 correlation >= t_all) and (c) neighbours in the numeric part of the file
name (|diff| <= 3) with thumbnail correlation >= t_near. Whole groups go to train or val (seeded), val ~ 15%.
"""
import argparse
import json
import os
import re

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

import common as C

SETS = {"apo": ("apo_imgs_v1", "apo_masks_v1"), "fasc": ("fasc_imgs_v1", "fasc_masks_v1")}
THRESHOLDS = [(0.995, 0.985), (0.998, 0.990), (0.9995, 0.995)]
SHIFTS = [(0, 12), (0, -12), (12, 0), (-12, 0), (0, 25), (0, -25), (25, 0), (-25, 0)]


class PolarityError(RuntimeError):
    pass


class EmptyMaskError(PolarityError):
    pass


class SplitError(RuntimeError):
    pass


MAX_EMPTY_FRAC = 0.05  # D8: more empty masks than this in one set = systematic problem -> fail
MAX_GROUP_FRAC_HARD = 0.50  # D9: largest group above this at the strictest thresholds -> no meaningful val split -> fail


def empty_guard(name, n_empty, n_total):
    """D8: skipped empty masks are fine in small numbers; > MAX_EMPTY_FRAC of the set raises."""
    if n_total and n_empty > MAX_EMPTY_FRAC * n_total:
        raise PolarityError("[clean:%s] %d of %d masks are empty (> %.0f%%)" % (name, n_empty, n_total, 100 * MAX_EMPTY_FRAC))
    return n_empty


class AlignmentError(RuntimeError):
    pass


# --------------------------------------------------------------------------- masks
def check_polarity(struct, name="mask"):
    """struct: bool array, True = structure. Structure must be non-empty and < 50% of the pixels."""
    frac = float(struct.mean())
    if struct.sum() == 0:
        raise EmptyMaskError("%s: empty mask" % name)
    if frac >= 0.5:
        raise PolarityError("%s: structure fraction %.3f >= 0.5 (inverted polarity?)" % (name, frac))
    return frac


def naive_structure(path):
    """What a careless reader gets: raw stored values > 127 (palette INDEX for P-mode masks). Smoke negative control only."""
    return np.array(Image.open(path)) > 127


def load_mask(path):
    """Returns (struct bool (H, W), info dict). Rules: P-mode -> apply the palette (convert L), then binarise (>127, or >0 if
    max <= 1); if the structure fraction is still >= 0.5 the mask is inverted by the fraction fallback (counted, printed)."""
    im = Image.open(path)
    mode = im.mode
    raw = np.array(im)
    raw_frac = float((raw > 127).mean()) if raw.max() > 1 else float((raw > 0).mean())
    if mode in ("I;16", "I;16B", "I;16L", "I", "F"):
        a = raw.astype(np.float32)
    else:
        a = np.array(im.convert("L"))
    s = (a > 0) if a.max() <= 1 else (a > 127)
    other = int(len(set(np.unique(raw).tolist()) - {0, 1, 255}) > 0)
    action = "palette_to_L" if mode == "P" else "as_is"
    if s.mean() >= 0.5:
        s = ~s
        action += "+invert_fallback"
    frac = check_polarity(s, os.path.basename(path))
    return s, {"mode": mode, "raw_frac": raw_frac, "action": action, "frac": frac, "other_values": other,
               "raw_inverted": int(raw_frac >= 0.5)}


# --------------------------------------------------------------------------- alignment
def align_scores(gray, struct, shifts=SHIFTS):
    """mean gray inside the (1-px dilated) mask minus mean gray in a surrounding ring, at shift 0 and at shifted masks."""
    g = gray.astype(np.float32)
    out = {}

    def dil(t, k):  # separable max filter, k x k
        t = F.max_pool2d(t, (k, 1), 1, (k // 2, 0))
        return F.max_pool2d(t, (1, k), 1, (0, k // 2))

    for dx, dy in [(0, 0)] + list(shifts):
        m = np.roll(struct, (dy, dx), (0, 1))
        t = torch.from_numpy(m.astype(np.float32))[None, None]
        d1 = dil(t, 3)[0, 0].numpy() > 0
        d2 = dil(t, 15)[0, 0].numpy() > 0
        ring = d2 & ~d1
        out[(dx, dy)] = float(g[d1].mean() - g[ring].mean()) if d1.any() and ring.any() else float("nan")
    return out


def alignment_ok(mean_scores):
    """Aligned iff the unshifted score beats every shifted score (mean over samples)."""
    s0 = mean_scores[(0, 0)]
    return all(s0 > v for k, v in mean_scores.items() if k != (0, 0))


# --------------------------------------------------------------------------- grouping
def numkey(stem):
    m = re.findall(r"\d+", stem)
    return int(m[-1]) if m else -1


def thumb(gray):
    t = np.array(Image.fromarray(gray).resize((32, 32), Image.BOX), dtype=np.float32).ravel()
    t = t - t.mean()
    n = np.linalg.norm(t)
    return t / n if n > 0 else t


def build_groups(stems, hashes, thumbs, t_all, t_near):
    n = len(stems)
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    seen = {}
    for i, h in enumerate(hashes):
        if h in seen:
            union(seen[h], i)
        else:
            seen[h] = i
    if n > 1:
        T = np.stack(thumbs)
        corr = T @ T.T
        keys = [numkey(s) for s in stems]
        for i in range(n):
            for j in range(i + 1, n):
                if corr[i, j] >= t_all or (keys[i] >= 0 and abs(keys[i] - keys[j]) <= 3 and corr[i, j] >= t_near):
                    union(i, j)
    roots = {}
    gid = []
    for i in range(n):
        gid.append(roots.setdefault(find(i), len(roots)))
    return gid


def choose_groups(name, stems, hashes, thumbs, thresholds=THRESHOLDS):
    """Over-merge guard: the loosest thresholds whose largest group is <= 10% of the set (sets < 200 skip the guard). D9: if every
    threshold over-merges, keep the STRICTEST grouping with a WARN (whole groups still go to one side, so no leak); raise only if
    its largest group is > MAX_GROUP_FRAC_HARD of the set. Returns (gid, thresholds, sizes, biggest)."""
    n = len(stems)
    for t_all, t_near in thresholds:
        gid = build_groups(stems, hashes, thumbs, t_all, t_near)
        sizes = np.bincount(gid)
        biggest = int(sizes.max())
        if n < 200 or biggest <= 0.10 * n:
            return gid, (t_all, t_near), sizes, biggest
        C.log("[clean:%s] WARN largest group %d > 10%% of %d at thresholds %s: tightening" % (name, biggest, n, (t_all, t_near)))
    if biggest > MAX_GROUP_FRAC_HARD * n:
        raise SplitError("[clean:%s] groups over-merge at every threshold (largest %d of %d > %.0f%%)" % (
            name, biggest, n, 100 * MAX_GROUP_FRAC_HARD))
    C.log("[clean:%s] WARN groups over-merge at every threshold: keeping the strictest %s (largest %d of %d); split stays leak-free" % (
        name, (t_all, t_near), biggest, n))
    return gid, (t_all, t_near), sizes, biggest


def split_groups(gid, val_frac, seed):
    n = len(gid)
    groups = {}
    for i, g in enumerate(gid):
        groups.setdefault(g, []).append(i)
    order = sorted(groups)
    rng = np.random.RandomState(seed)
    rng.shuffle(order)
    target = max(1, int(round(val_frac * n))) if n >= 2 else 0
    val = set()
    for g in order:
        if len(val) >= target:
            break
        # never take everything into val
        if len(val) + len(groups[g]) >= n:
            continue
        val.update(groups[g])
    return ["val" if i in val else "train" for i in range(n)]


def check_split(gid, split, hashes):
    """Raises if one group (or one image hash) appears on both sides."""
    side = {}
    for g, s in zip(gid, split):
        if side.setdefault(("g", g), s) != s:
            raise SplitError("group %s spans train and val" % g)
    for h, s in zip(hashes, split):
        if side.setdefault(("h", h), s) != s:
            raise SplitError("image hash %s... in both train and val" % h[:12])
    return True


# --------------------------------------------------------------------------- pairing
def find_dir(root, name):
    for r, dirs, _files in os.walk(root):
        if os.path.basename(r) == name:
            return r
    raise FileNotFoundError("directory %s not found under %s" % (name, root))


def pair_files(img_dir, mask_dir):
    imgs = C.list_images(img_dir)
    masks = C.list_images(mask_dir)
    mk = {os.path.splitext(os.path.basename(p))[0]: p for p in masks}
    pairs, un_i = [], []
    used = set()
    for p in imgs:
        stem = os.path.splitext(os.path.basename(p))[0]
        if stem in mk:
            pairs.append((stem, p, mk[stem]))
            used.add(stem)
        else:
            un_i.append(p)
    if not pairs:  # fall back to the trailing integer of the name
        nk = {numkey(s): p for s, p in mk.items()}
        for p in un_i[:]:
            stem = os.path.splitext(os.path.basename(p))[0]
            if numkey(stem) in nk:
                pairs.append((stem, p, nk[numkey(stem)]))
                used.add(os.path.splitext(os.path.basename(nk[numkey(stem)]))[0])
                un_i.remove(p)
    un_m = [p for s, p in mk.items() if s not in used]
    if not pairs:
        raise RuntimeError("no image/mask pairs between %s and %s" % (img_dir, mask_dir))
    return pairs, un_i, un_m


# --------------------------------------------------------------------------- main per set
def mask_full(struct, W, H):
    """struct (mask-size bool) -> (H, W) bool at the IMAGE size (nearest, PIL pixel-centre)."""
    mimg = Image.fromarray(struct.astype(np.uint8) * 255)
    if mimg.size != (W, H):
        mimg = mimg.resize((W, H), Image.NEAREST)
    return np.array(mimg) > 127


def mean_target_row(mask_paths, W, H, size):
    """06b dup-mode mean: canvas (size x size, 0..255 uint8) of the per-pixel MEAN of the given paintings at image size."""
    acc = np.zeros((H, W), np.float32)
    for mp in mask_paths:
        acc += mask_full(load_mask(mp)[0], W, H).astype(np.float32)
    acc /= float(len(mask_paths))
    mcanvas, _ = C.to_canvas(acc * 255.0, size, square=True)
    return np.clip(np.rint(mcanvas[0, 0].numpy()), 0, 255).astype(np.uint8)


def clean_set(name, data_root, out_dir, size, seed, val_frac, limit, hb, dup_mode="drop"):
    img_dir = find_dir(data_root, SETS[name][0])
    mask_dir = find_dir(data_root, SETS[name][1])
    pairs, un_i, un_m = pair_files(img_dir, mask_dir)
    if limit:
        pairs = pairs[:limit]
    N = len(pairs)
    sdir = os.path.join(out_dir, name)
    os.makedirs(sdir, exist_ok=True)
    C.log("[clean:%s] pairs=%d unpaired_images=%d unpaired_masks=%d" % (name, N, len(un_i), len(un_m)))
    X = np.lib.format.open_memmap(os.path.join(sdir, "images.npy"), mode="w+", dtype=np.uint8, shape=(N, size, size))
    Y = np.lib.format.open_memmap(os.path.join(sdir, "masks.npy"), mode="w+", dtype=np.uint8, shape=(N, size, size))
    st = {"set": name, "pairs": N, "unpaired_images": len(un_i), "unpaired_masks": len(un_m), "dup_dropped": 0,
          "dup_mask_differs": 0, "empty_masks": 0, "invert_fallback": 0, "raw_inverted": 0, "other_values_masks": 0,
          "mask_modes": {}, "size_pairs": {}, "n_rows": 0}
    rows, hashes, thumbs, stems = [], [], [], []
    seen = {}
    paint = {}  # image hash -> {mask hash: mask path} (distinct paintings; the first one is the kept row's own mask)
    dropped = []
    align_acc = {}
    n_align = 0
    n_overlay = 0
    ov_dir = os.path.join(out_dir, "overlays")
    os.makedirs(ov_dir, exist_ok=True)
    align_every = max(1, N // 24)
    for k, (stem, ip, mp) in enumerate(pairs):
        hb.update(stage="clean", step=k + 1, n=N)
        gray = C.load_gray(ip)
        H, W = gray.shape
        h = C.sha256_array(gray)
        try:
            struct, info = load_mask(mp)
        except EmptyMaskError:
            st["empty_masks"] += 1  # D8: skipped and counted; empty_guard() below fails the set if there are too many
            C.log("[clean:%s] EMPTY mask skipped: %s" % (name, stem))
            continue
        st["mask_modes"][info["mode"]] = st["mask_modes"].get(info["mode"], 0) + 1
        st["raw_inverted"] += info["raw_inverted"]
        st["invert_fallback"] += int("invert_fallback" in info["action"])
        st["other_values_masks"] += info["other_values"]
        key = "mask%dx%d->img%dx%d" % (struct.shape[1], struct.shape[0], W, H)
        st["size_pairs"][key] = st["size_pairs"].get(key, 0) + 1
        mfull = mask_full(struct, W, H)
        mh = C.sha256_array(np.packbits(mfull))
        if h in seen:
            st["dup_dropped"] += 1
            if seen[h] != mh:
                st["dup_mask_differs"] += 1
            dropped.append((stem, ip, h))
            if mh not in paint[h]:  # a DISTINCT painting of an already kept image
                paint[h][mh] = mp
            continue
        seen[h] = mh
        paint[h] = {mh: mp}
        if k % align_every == 0 and n_align < 24:
            for kk, v in align_scores(gray, mfull).items():
                align_acc.setdefault(kk, []).append(v)
            n_align += 1
        if n_overlay < 4:
            ov = np.stack([gray] * 3, -1).copy()
            ov[mfull] = (0.4 * ov[mfull] + 0.6 * np.array([255, 0, 0])).astype(np.uint8)
            both = np.concatenate([np.stack([gray] * 3, -1), ov], 1)
            Image.fromarray(both).resize((both.shape[1] // 2, both.shape[0] // 2)).save(
                os.path.join(ov_dir, "%s_%s.png" % (name, stem)))
            n_overlay += 1
        row = len(rows)
        canvas, valid = C.to_canvas(gray, size, square=True)
        mcanvas, _ = C.to_canvas(mfull.astype(np.float32) * 255.0, size, square=True)
        X[row] = np.clip(np.rint(canvas[0, 0].numpy()), 0, 255).astype(np.uint8)
        Y[row] = np.clip(np.rint(mcanvas[0, 0].numpy()), 0, 255).astype(np.uint8)
        hashes.append(h)
        thumbs.append(thumb(gray))
        stems.append(stem)
        rows.append({"set": name, "idx": row, "stem": stem, "img_path": C.fwd(ip), "mask_path": C.fwd(mp), "W": W, "H": H,
                     "vw": valid[1], "vh": valid[0], "sha256": h, "mask_mode": info["mode"], "mask_action": info["action"],
                     "struct_frac_raw": "%.5f" % info["raw_frac"], "struct_frac_final": "%.5f" % info["frac"]})
    dup_mean = []
    if dup_mode == "mean":
        row_of = {r["sha256"]: r for r in rows}
        for h, pm in paint.items():
            if len(pm) > 1:
                r = row_of[h]
                Y[r["idx"]] = mean_target_row(list(pm.values()), r["W"], r["H"], size)
                dup_mean.append([r["stem"], r["idx"], len(pm), ";".join(C.fwd(q) for q in pm.values())])
        st["dup_mode"] = "mean"
        st["dup_mean_merged"] = len(dup_mean)
        C.log("[clean:%s] DUP_MEAN merged=%d kept samples now carry the mean of their %d distinct paintings" % (
            name, len(dup_mean), sum(x[2] for x in dup_mean)))
    X.flush()
    Y.flush()
    n = len(rows)
    st["n_rows"] = n
    st["n_kept"] = n
    C.log("[clean:%s] duplicates dropped=%d (masks differed in %d) | palette/raw-inverted masks=%d | fraction fallback=%d | "
          "masks with values outside {0,1,255}=%d" % (name, st["dup_dropped"], st["dup_mask_differs"], st["raw_inverted"],
                                                      st["invert_fallback"], st["other_values_masks"]))
    C.log("[clean:%s] mask modes=%s size pairs=%s" % (name, st["mask_modes"], st["size_pairs"]))
    C.log("[clean:%s] empty masks skipped=%d of %d" % (name, st["empty_masks"], N))
    empty_guard(name, st["empty_masks"], N)
    dcount = {}
    for _s, _p, hh in dropped:
        dcount[hh] = dcount.get(hh, 0) + 1
    C.log("[clean:%s] DUP_DETAIL dropped=%d distinct_dup_hashes=%d hashes_with_2plus_dropped_copies=%d "
          "images_with_distinct_paintings=%d" % (name, len(dropped), len(dcount), sum(1 for v in dcount.values() if v >= 2),
                                                 sum(1 for pm in paint.values() if len(pm) > 1)))
    if N == 2761 and name == "fasc":
        C.log("[clean:fasc] EXPECT dup_dropped=670 (host) got=%d %s" % (st["dup_dropped"], "OK" if st["dup_dropped"] == 670 else "MISMATCH"))
    if n < 2:
        raise RuntimeError("[clean:%s] fewer than 2 usable pairs" % name)
    # alignment
    means = {k: float(np.nanmean(v)) for k, v in align_acc.items()}
    st["align_mean"] = {"%d,%d" % k: round(v, 2) for k, v in means.items()}
    ok = alignment_ok(means)
    C.log("[clean:%s] ALIGN samples=%d score(0,0)=%.1f best_shifted=%.1f -> %s" % (
        name, n_align, means[(0, 0)], max(v for k, v in means.items() if k != (0, 0)), "ALIGNED" if ok else "MISALIGNED"))
    st["alignment_ok"] = bool(ok)
    if not ok:
        raise AlignmentError("[clean:%s] mask/image alignment check failed: %s" % (name, st["align_mean"]))
    # groups + split with over-merge guard
    gid, chosen, sizes, biggest = choose_groups(name, stems, hashes, thumbs)
    split = split_groups(gid, val_frac, seed)
    check_split(gid, split, hashes)
    n_val = sum(1 for s in split if s == "val")
    st.update({"group_thresholds": list(chosen), "n_groups": int(sizes.size), "largest_group": biggest,
               "n_train": n - n_val, "n_val": n_val})
    C.log("[clean:%s] groups=%d largest=%d thresholds=%s | train=%d val=%d | split check OK" % (
        name, sizes.size, biggest, chosen, n - n_val, n_val))
    for r, g, s in zip(rows, gid, split):
        r["group"] = g
        r["split"] = s
    hdr = list(rows[0].keys())
    C.write_csv(os.path.join(sdir, "index.csv"), hdr, [[r[h] for h in hdr] for r in rows])
    C.write_csv(os.path.join(sdir, "dropped_duplicates.csv"), ["stem", "img_path", "sha256"], [(a, C.fwd(b), c) for a, b, c in dropped])
    if dup_mode == "mean":
        C.write_csv(os.path.join(sdir, "dup_mean.csv"), ["stem", "idx", "n_paintings", "mask_paths"], dup_mean)
    with open(os.path.join(sdir, "stats.json"), "w", newline="\n") as f:
        json.dump(st, f, indent=1, sort_keys=True)
    return st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--out", required=True, help="clean cache dir (<out>/apo, <out>/fasc)")
    ap.add_argument("--sets", default="apo,fasc")
    ap.add_argument("--size", type=int, default=768)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--limit", type=int, default=0, help="max pairs per set (smoke)")
    ap.add_argument("--hb-interval", type=float, default=30.0)
    ap.add_argument("--dup-mode", choices=["drop", "mean"], default="drop",
                    help="drop = round 1 (first painting kept); mean = the kept row's target is the mean of its distinct paintings")
    a = ap.parse_args()
    assert a.size % 32 == 0
    hb = C.Heartbeat(a.hb_interval)
    hb.update(stage="clean")
    hb.start()
    C.log("VERSIONS", json.dumps(C.versions(), sort_keys=True))
    C.seed_all(a.seed)
    os.makedirs(a.out, exist_ok=True)
    allst = {}
    for name in a.sets.split(","):
        allst[name] = clean_set(name, a.data_root, a.out, a.size, a.seed, a.val_frac, a.limit, hb, a.dup_mode)
    C.log("CLEAN_DONE", json.dumps({k: {"kept": v["n_kept"], "train": v["n_train"], "val": v["n_val"]} for k, v in allst.items()}))
    hb.stop()


if __name__ == "__main__":
    main()
