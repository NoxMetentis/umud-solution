"""Automatic Siemens / Lumify muscle tags from the on-screen text (port of runs/audit68/ocr68.py, the D1_PA_CLEAN route).
Changes vs ocr68.py, all for rename-proofness (no file name or file number is read):
  - word prototypes: the 10 word templates are cut AT RUN TIME from 10 competition test images, found by the sha256 of their file bytes
    (params/ocr_proto.json: image sha256, ROI, token rule, crop box, template sha256; no pixels are shipped). The images are searched in
    the input folder and in --ocr-template-images (build_final.py). The cut is the same code as offline/freeze_params.py, so the templates
    are byte-identical to the old ocr_proto.npz (each template's sha256 is checked). No file name is read;
  - layout and ROI come from the fresh ruler records of the input folder (not a stored ruler table);
  - the Siemens 'block' rule of ocr68.py (an unlabelled image inherits the muscle of its neighbours in FILE-NUMBER order) is DROPPED:
    it needs the file numbering, which a renamed folder does not have. Unlabelled images stay 'unk'.
  - the preset-line rule (Siemens 'unk' image whose preset line differs from the folder median -> 'unk_preset') is kept (content only).
Everything else (thresholds, token rules, NCC, size gate, margin) is copied unchanged."""
import os
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

SIE, LUM = "siemens_1200x800_tif_rticks", "lumify_1200x800_png_lticks"
GAP = 5
THR = {SIE: 70, LUM: 235}
MATCH_THR = 0.60
MARGIN = 0.15
MUSCLE = {"RF": "rf", "VL": "vl", "GM": "gm", "gm": "gm", "vl": "vl", "rf": "rf"}
HERE = os.path.dirname(os.path.abspath(__file__))


def roi_ok(roi):
    """True when the ruler gave a usable picture ROI (four finite numbers). An image whose scale could not be read (status no_scale, or
    flagged without an ROI) has an empty ROI: it is not measured, so it is not tagged (tag 'unk') and does not enter the folder statistics."""
    try:
        return all(np.isfinite(float(v)) for v in roi)
    except (TypeError, ValueError):
        return False


def region(layout, roi):
    roi_l, roi_t, roi_r, roi_b = roi
    if layout == SIE:
        return (330, 760, 0, max(8, int(roi_l) - 3))
    return (int(roi_t), int(roi_b), int(roi_l), int(roi_r))


def tokens_of(path, lay, roi, with_box=False):
    a = np.asarray(Image.open(path).convert("L")).astype(float)
    y0, y1, x0, x1 = region(lay, roi)
    sub = a[y0:y1, x0:x1]; m = sub >= THR[lay]
    md = (ndi.binary_dilation(m, structure=np.ones((3, 3)), iterations=1) & (sub >= THR[lay] - 60)) if lay == LUM else m
    lab, n = ndi.label(md, structure=np.ones((3, 3)))
    comps = []
    for k, sl in enumerate(ndi.find_objects(lab)):
        h, w = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
        area = int((lab[sl] == k + 1).sum())
        if lay == LUM and not (4 <= h <= 22 and w <= 22 and area >= 5): continue
        if lay == SIE and (area < 6 or w < 2): continue
        comps.append([sl[0].start, sl[0].stop, sl[1].start, sl[1].stop, k + 1])
    if not comps: return []
    comps.sort(key=lambda c: (c[0] + c[1]) / 2)
    lines = []
    for c in comps:
        cy = (c[0] + c[1]) / 2
        for ln in lines:
            if abs(cy - np.mean([(q[0] + q[1]) / 2 for q in ln])) <= 7: ln.append(c); break
        else:
            lines.append([c])
    out = []
    for ln in lines:
        ln = sorted(ln, key=lambda c: c[2]); toks = [[ln[0][2], ln[0][3], [ln[0]]]]
        gap = GAP if lay == SIE else max(GAP, int(round(0.5 * float(np.median([c[1] - c[0] for c in ln])))))
        for c in ln[1:]:
            if c[2] - toks[-1][1] >= gap: toks.append([c[2], c[3], [c]])
            else: toks[-1][1] = max(toks[-1][1], c[3]); toks[-1][2].append(c)
        L = []
        for a_, b_, cs in toks:
            ya, yb = min(c[0] for c in cs), max(c[1] for c in cs)
            keep = np.isin(lab[ya:yb, a_:b_], [c[4] for c in cs])
            L.append((sub[ya:yb, a_:b_] * keep, (y0 + ya, y0 + yb, x0 + a_, x0 + b_)) if with_box else sub[ya:yb, a_:b_] * keep)
        out.append(L)
    return out


def canvas(p, H=16, W=44):
    h, w = p.shape; nw = max(1, int(round(w * H / h)))
    q = np.asarray(Image.fromarray(np.clip(p, 0, 255).astype(np.uint8)).resize((nw, H), Image.BILINEAR)).astype(float)
    c = np.zeros((H, W)); nw2 = min(nw, W); c[:, :nw2] = q[:, :nw2]
    c = c - c.mean(); return c / (np.linalg.norm(c) + 1e-9)


def ncc(p, q):
    best = -1.0
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            pp = np.roll(np.roll(canvas(p), dy, 0), dx, 1)
            best = max(best, float((pp * canvas(q)).sum()))
    return best


def tmpl_sha(a):
    """sha256 of a template array (dtype, shape and bytes)."""
    import hashlib
    return hashlib.sha256(("%s|%s|" % (a.dtype.str, a.shape)).encode() + np.ascontiguousarray(a).tobytes()).hexdigest()


def cut_template(path, t):
    """cut one word template from its source image, exactly as offline/freeze_params.py did (same tokens_of, same line / token rule)."""
    lines = tokens_of(path, t["layout"], tuple(t["roi"]), with_box=True)
    ln = max(lines, key=lambda L2: (len(L2) >= 2, sum(a.shape[1] for a, _ in L2)))
    a, box = ln[0] if t["token"] == "first" else ln[-1]
    return a, box


def load_proto(paths):
    """paths: image files to search (input folder + --ocr-template-images). Returns [(layout, name, template)] in the frozen order."""
    import json, hashlib
    J = json.load(open(os.path.join(HERE, "params", "ocr_proto.json"), encoding="utf-8"))
    need = {t["image_sha256"]: t["file_bytes"] for t in J["templates"]}
    sizes = set(need.values()); found = {}
    for p in paths:
        if p in found.values() or os.path.getsize(p) not in sizes: continue
        h = hashlib.sha256(open(p, "rb").read()).hexdigest()
        if h in need and h not in found: found[h] = p
    miss = [t["source_test_name"] for t in J["templates"] if t["image_sha256"] not in found]
    if miss:
        raise SystemExit("OCR templates: %d of %d template images not found by sha256 (competition test images %s). "
                         "Pass the competition test folder with --ocr-template-images <folder>." % (len(miss), len(J["templates"]), miss))
    out = []
    for t in J["templates"]:
        a, box = cut_template(found[t["image_sha256"]], t)
        if tmpl_sha(a) != t["template_sha256"] or list(box) != t["box_y0y1x0x1"]:
            raise SystemExit("OCR template %s/%s: cut from %s does not match the frozen sha256 / box" % (t["layout"], t["name"], found[t["image_sha256"]]))
        out.append((t["layout"], t["name"], a))
    return out


PRESET_KEY = "tags_sie_preset_crop"


def preset_crop(path):
    """the Siemens preset-line crop of auto_tags (same expression)."""
    return np.asarray(Image.open(path).convert("L")).astype(float)[108:126, 0:72]


def preset_spec(sie_paths, med):
    """anchors.json entry for the Siemens preset-line median crop WITHOUT pixels: the sha256 / byte size of the source images and the
    sha256 of the median array. --frozen-anchors rebuilds the median at run time (rebuild_preset)."""
    import hashlib
    shas = sorted({hashlib.sha256(open(p, "rb").read()).hexdigest() for p in sie_paths})
    reb = np.median(np.array([preset_crop(p) for p in sie_paths]), axis=0)
    assert tmpl_sha(reb) == tmpl_sha(np.asarray(med, float)), "preset median of these images differs from the recorded one"
    return dict(rebuild="median over the images below of the grey crop rows 108:126, cols 0:72 (tags.preset_crop); no pixels stored",
                n_images=len(shas), file_bytes=sorted({os.path.getsize(p) for p in sie_paths}), image_sha256=shas, array_sha256=tmpl_sha(reb))


def rebuild_preset(spec, paths):
    """rebuild the frozen median crop from the images of spec, found by sha256 in paths; stops if any is missing or the hash differs."""
    import hashlib
    need, sizes, found = set(spec["image_sha256"]), set(spec["file_bytes"]), {}
    for p in paths:
        if os.path.getsize(p) not in sizes: continue
        h = hashlib.sha256(open(p, "rb").read()).hexdigest()
        if h in need and h not in found: found[h] = p
    if len(found) != len(need):
        raise SystemExit("--frozen-anchors: %d of %d Siemens test images of the frozen preset-line median not found by sha256. "
                         "Pass the competition test folder with --ocr-template-images <folder>." % (len(need) - len(found), len(need)))
    med = np.median(np.array([preset_crop(found[h]) for h in sorted(found)]), axis=0)
    if tmpl_sha(med) != spec["array_sha256"]:
        raise SystemExit("--frozen-anchors: rebuilt Siemens preset-line median does not match its frozen sha256")
    return med


def nc(a, b):
    a = a - a.mean(); b = b - b.mean(); return float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def auto_tags(items, anchor=None, template_paths=()):
    """items: list of (key, path, layout, roi) for every input image. Returns {key: tag} for Siemens / Lumify images.
    anchor: optional lib_chain.a_arr (option --frozen-anchors: the folder-median preset crop comes from the frozen table).
    template_paths: extra image files searched for the 10 template images (after the input images)."""
    PR = load_proto([p for _, p, _, _ in items] + list(template_paths)) if any(l in (SIE, LUM) and roi_ok(r) for _, _, l, r in items) else []
    tags, sie = {}, []
    for key, path, lay, roi in items:
        if lay not in (SIE, LUM): continue
        if not roi_ok(roi): tags[key] = "unk"; continue   # no ROI (scale unreadable): not measured, no OCR; never occurs on the 309 test images
        found = []
        for ln in tokens_of(path, lay, roi):
            for tk in ln:
                if tk.shape[1] < 8 or tk.shape[0] < 7: continue
                sc = [(ncc(tk, p) if (abs(tk.shape[1] - p.shape[1]) <= 0.25 * p.shape[1] and abs(tk.shape[0] - p.shape[0]) <= 0.25 * p.shape[0]) else -1.0, nm)
                      for (l2, nm, p) in PR if l2 == lay]
                best = max(sc)
                second = max([c for c in sc if MUSCLE[c[1]] != MUSCLE[best[1]]] or [(-1, '')])[0]
                if best[0] >= MATCH_THR and best[0] - second >= MARGIN: found.append(MUSCLE[best[1]])
        cls = sorted(set(found))
        tags[key] = cls[0] if len(cls) == 1 else "unk"
        if lay == SIE: sie.append((key, path))
    if sie:
        crops = np.array([np.asarray(Image.open(p).convert("L")).astype(float)[108:126, 0:72] for _, p in sie])
        med = np.median(crops, axis=0)
        if anchor is not None: med = anchor("tags_sie_preset_crop", med)
        for (k, _), c in zip(sie, crops):
            if tags[k] == "unk" and nc(c, med) < 0.9: tags[k] = "unk_preset"
    return tags
