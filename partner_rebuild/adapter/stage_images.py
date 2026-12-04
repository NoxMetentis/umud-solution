#!/usr/bin/env python
"""Content-canonical staging of an image folder for the public-solution chain (GPL-3.0-only, own code).

The public-solution stages assume their own file names: `IMG_<5 digits>` stems, a `test_set_v2` folder, clips found by the
correlation of NEIGHBOURS IN FILE-NAME ORDER (umud.clips), and a muscle table keyed by those names. Instead of
editing their code, every input folder is first copied (hard-linked when possible) into a staging folder under
canonical names `IMG_00001.<ext>`, `IMG_00002.<ext>`, ... that depend on the image CONTENT only:

  1. images of the same size whose viewport thumbnails correlate >= THRESHOLD (their own umud.clips rule, applied to
     ALL pairs instead of file-name neighbours) form one scene;
  2. scenes are ordered by the smallest sha256 of their files; inside a scene the images are chained from the
     smallest sha256 by the highest correlation to the previous one (ties: sha256), so that the neighbour rule of
     their clip detector re-finds exactly these scenes (checked on every run, the run is refused otherwise);
  3. the original file extension is kept (their layout decoder reads it).

The mapping staged name -> sha256 -> original name is written to <dst>_stage_map.csv (kept in the work folder, never
shipped: it holds the host's file names). Rows of the public-solution CSV are mapped back by `unstage`.

Usage:
  python stage_images.py stage   --src DIR --dst DIR --partner-src DS/src [--threshold 0.8]
  python stage_images.py unstage --csv partner.csv --map DST_stage_map.csv --out final.csv
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

SUFFIXES = {".tif", ".tiff", ".png"}          # what their layout / measure stages read (umud.layout.IMAGE_SUFFIXES)
DEFAULT_THRESHOLD = 0.8                        # umud.clips.DEFAULT_THRESHOLD


def csv_field(name: str) -> str:
    """A file name as one csv field (quoted when it holds a comma, quote or line break; such names are legal on disk)."""
    return '"' + name.replace('"', '""') + '"' if any(c in name for c in ',"\r\n') else name


def file_sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def _load_partner(partner_src: str | Path):
    if str(partner_src) not in sys.path:
        sys.path.insert(0, str(partner_src))
    from umud import clips as clipmod              # noqa: E402
    from umud.geometry import ultrasound_metadata  # noqa: E402
    return clipmod, ultrasound_metadata


def scan(srcs, partner_src, allowed_groups=None) -> tuple[list[dict], list[dict]]:
    """(usable images, skipped) with sha256, size, scanner group and the z-normalised viewport thumbnail (their own
    functions). `srcs`: one folder or a list of folders; files with the same content (sha256) are kept once (first
    folder wins). Images of a scanner group outside `allowed_groups` are skipped with reason unknown_group."""
    clipmod, meta = _load_partner(partner_src)
    if isinstance(srcs, (str, Path)):
        srcs = [srcs]
    ok, skipped, seen = [], [], set()
    for src in srcs:
        for p in sorted(Path(src).iterdir()):         # iteration order only; every later order is by content
            if not p.is_file():
                continue
            if p.suffix.lower() not in SUFFIXES:
                skipped.append(dict(orig_name=p.name, reason="suffix"))
                continue
            try:
                h = file_sha256(p)
                if h in seen:
                    skipped.append(dict(orig_name=p.name, reason="same_content_as_earlier_file"))
                    continue
                with Image.open(p) as im:
                    w, hh = im.size
                    g = np.asarray(im.convert("L"))
                vp, fam = None, "unknown"
                try:
                    md = meta(g, p)
                    vp, fam = tuple(int(v) for v in md.viewport), md.scanner_family
                except Exception:                    # noqa: BLE001  unknown layout: whole image
                    pass
                grp = f"{fam}_{w}x{hh}" if fam in ("telemed_artus",) else fam
                if allowed_groups is not None and grp not in allowed_groups:
                    skipped.append(dict(orig_name=p.name, reason="unknown_group"))
                    continue
                seen.add(h)
                ok.append(dict(path=p, orig_name=p.name, sha256=h, size=(w, hh), group=grp,
                               thumb=clipmod.thumbnail(g, vp)))
            except Exception as e:                   # noqa: BLE001
                skipped.append(dict(orig_name=p.name, reason=f"unreadable:{type(e).__name__}"))
    return ok, skipped


def canonical_order(items: list[dict], threshold: float) -> tuple[list[dict], list[list[int]]]:
    """Content-only order (see module doc). Returns (items in staged order, scenes as lists of staged positions)."""
    n = len(items)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    by_size: dict[tuple, list[int]] = {}
    for i, it in enumerate(items):
        by_size.setdefault(it["size"], []).append(i)
    ncc: dict[tuple[int, int], float] = {}
    for idx in by_size.values():
        if len(idx) < 2:
            continue
        A = np.stack([items[i]["thumb"].ravel() for i in idx]).astype(np.float32)
        M = A @ A.T / A.shape[1]                      # mean of the product of z-normalised thumbnails = their NCC
        for a in range(len(idx)):
            for b in range(a + 1, len(idx)):
                ncc[(idx[a], idx[b])] = ncc[(idx[b], idx[a])] = float(M[a, b])
                if M[a, b] >= threshold:
                    ra, rb = find(idx[a]), find(idx[b])
                    if ra != rb:
                        parent[max(ra, rb)] = min(ra, rb)
    comps: dict[int, list[int]] = {}
    for i in range(n):
        comps.setdefault(find(i), []).append(i)
    scenes = sorted(comps.values(), key=lambda m: min(items[i]["sha256"] for i in m))
    order: list[int] = []
    segments: list[list[int]] = []
    for m in scenes:
        rest = sorted(m, key=lambda i: items[i]["sha256"])
        chain = [rest.pop(0)]
        while rest:
            last = chain[-1]
            # highest correlation to the previous frame; first of `rest` (= smallest sha256) wins ties
            best = max(rest, key=lambda i: (round(ncc.get((last, i), -1.0), 6), -rest.index(i)))
            rest.remove(best)
            chain.append(best)
        order += chain
        # A connected scene need not be a path: three images A-B, A-C linked but B-C below the threshold (new images only; the
        # 309 test scenes are cliques) can not be laid out so that every neighbour pair links, and their neighbour rule would
        # then split the scene. Cut the chain wherever their own rule (mean of the product of the two thumbnails >= threshold)
        # does not link neighbours, so that the segments are exactly what detect_clips re-finds. A clique stays one segment.
        seg = [chain[0]]
        for a, b in zip(chain, chain[1:]):
            if float(np.mean(items[a]["thumb"] * items[b]["thumb"])) >= threshold:
                seg.append(b)
            else:
                segments.append(seg)
                seg = [b]
        segments.append(seg)
    pos = {i: k for k, i in enumerate(order)}
    return [items[i] for i in order], [[pos[i] for i in m] for m in segments]


def check_with_partner_clips(staged: list[dict], scenes: list[list[int]], partner_src, threshold: float) -> dict:
    """Their neighbour rule on the staged order must re-find the scenes (a check that can fail)."""
    clipmod, _ = _load_partner(partner_src)
    frames = [clipmod.FrameInfo(f"IMG_{k + 1:05d}", it["size"], it["thumb"]) for k, it in enumerate(staged)]
    res = clipmod.detect_clips(frames, threshold=threshold, min_frames=2)
    got: dict[int, list[int]] = {}
    for k, c in enumerate(res.clip):
        if c >= 0:
            got.setdefault(c, []).append(k)
    want = sorted(sorted(s) for s in scenes if len(s) >= 2)
    have = sorted(sorted(v) for v in got.values())
    return dict(agree=want == have, n_scenes_ge2=len(want), n_clips_theirs=len(have),
                singles=int(sum(1 for c in res.clip if c < 0)), **res.margins())


def stage(src, dst: Path, partner_src, threshold: float = DEFAULT_THRESHOLD, allowed_groups=None) -> dict:
    if dst.exists() and any(dst.iterdir()):
        raise SystemExit(f"REFUSED: staging folder {dst} is not empty")
    ok, skipped = scan(src, partner_src, allowed_groups)
    staged, scenes = canonical_order(ok, threshold)
    chk = check_with_partner_clips(staged, scenes, partner_src, threshold)
    if not chk["agree"]:
        raise SystemExit(f"REFUSED: their clip rule does not re-find the content scenes: {chk}")
    dst.mkdir(parents=True, exist_ok=True)
    rows = []
    for k, it in enumerate(staged):
        name = f"IMG_{k + 1:05d}{it['path'].suffix.lower()}"
        tgt = dst / name
        try:
            os.link(it["path"], tgt)
        except OSError:
            shutil.copy2(it["path"], tgt)
        rows.append([name, it["sha256"], it["orig_name"], f"{it['size'][0]}x{it['size'][1]}", it["group"]])
    with open(dst.parent / (dst.name + "_stage_map.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["staged_name", "sha256", "orig_name", "size", "group"])
        w.writerows(rows)
    rep = dict(n_staged=len(rows), n_skipped=len(skipped), skipped=skipped, threshold=threshold, clip_check=chk)
    (dst.parent / (dst.name + "_stage_report.json")).write_text(json.dumps(rep, indent=1), encoding="utf-8")
    return rep


def unstage_csv(partner_csv: Path, map_csv: Path, out_csv: Path) -> int:
    """Rewrite the first field of each row from the staged name to the original name; rows sorted by original name
    (the order of the competition file); the rest of each line (and the line ending) is kept byte for byte."""
    m = {r["staged_name"]: r["orig_name"] for r in csv.DictReader(open(map_csv, encoding="utf-8"))}
    raw = Path(partner_csv).read_bytes()
    nl = b"\r\n" if b"\r\n" in raw else b"\n"
    lines = raw.split(nl)
    head, body = lines[0], [x for x in lines[1:] if x]
    out = []
    for x in body:
        first, rest = x.split(b",", 1)
        out.append((m[first.decode()], rest))
    out.sort(key=lambda t: t[0])
    Path(out_csv).write_bytes(nl.join([head] + [csv_field(a).encode() + b"," + b for a, b in out]) + nl)
    return len(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("stage")
    s.add_argument("--src", required=True)
    s.add_argument("--dst", required=True)
    s.add_argument("--partner-src", required=True)
    s.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    u = sub.add_parser("unstage")
    u.add_argument("--csv", required=True)
    u.add_argument("--map", required=True)
    u.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "stage":
        print(json.dumps(stage(Path(a.src), Path(a.dst), a.partner_src, a.threshold), indent=1))
    else:
        print(unstage_csv(Path(a.csv), Path(a.map), Path(a.out)), "rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
