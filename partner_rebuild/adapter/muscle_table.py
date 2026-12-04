#!/usr/bin/env python
"""Muscle table for the public-solution chain, OCR rule only (GPL-3.0-only, own code; needs Tesseract 5 to read images).

Their table (`scripts/read_muscle_labels.py`, `cmd_infer`) fills images without a confident OCR read by three more rules:
  2. `block_unanimous`: a run of consecutive FILE NUMBERS of one scanner whose OCR labels agree (>= 95 %, n >= 10),
  3. a within-scanner naive-Bayes guess (`gnb_*`) from the per-image estimates of the research table of published ids.
Rule 2 keys on file order and rule 3 on published ids: both are removed here (competition rule 2.9.b risk). Rule 3 rows
are never trusted by the pipeline (`shrink.cells.use_inferred: false`), so removing them changes nothing; rule 2 reaches
2 of the 309 test images (IMG_00003, IMG_00005, Siemens, both VL): measured effect of dropping them, mean su 0.000128
(`SPIKE.md` 3.3). Declare: "the muscle table uses the OCR read only".

    python muscle_table.py read  --partner-src DS/src --images STAGED_DIR --out test_muscle.csv    # Tesseract
    python muscle_table.py check --partner-src DS/src --published DS/artifacts/candidates_v5/muscle/test_muscle.csv

`check` needs no OCR: it rebuilds the table from the published table's own OCR columns with rule 1 only and shows that
the trusted muscle of every row equals the published one except the block rows.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

OCR_MIN = 0.5            # read_muscle_labels.OCR_MIN
OCR_FAILED: list = []     # images whose reading raised in the last read_images call (file, error); run_chain writes it to result.json
MUSCLES = ("VL", "GM", "RF")


def table_from_readings(R: pd.DataFrame) -> pd.DataFrame:
    """R: one row per image (index image_id) with muscle, confidence, method, side, raw, preset, ambiguous, layout and
    support_VL/GM/RF (as `cmd_read` writes). Returns the table the pipeline reads (rule 1 only)."""
    R = R.copy()
    for c in ("confidence",) + tuple(f"support_{m}" for m in MUSCLES):
        if c in R:
            R[c] = pd.to_numeric(R[c], errors="coerce")
    ok = (R["muscle"] != "unknown") & (R["confidence"] >= OCR_MIN)
    out = pd.DataFrame(index=R.index)
    out["muscle"] = np.where(ok, R["muscle"], "unknown")
    out["side"] = R["side"].replace("", "unknown")
    out["confidence"] = np.where(ok, R["confidence"], 0.0)
    out["method"] = np.where(ok, R["method"].astype(str), "none")
    sup_cols = [f"support_{m}" for m in MUSCLES]
    for m in MUSCLES:
        out[f"p_{m}"] = np.nan
    if all(c in R for c in sup_cols):
        sup = R[sup_cols].to_numpy(float)
        tot = sup.sum(1, keepdims=True)
        for j, m in enumerate(MUSCLES):
            v = np.round((sup[:, j] / np.where(tot[:, 0] > 0, tot[:, 0], np.nan)) * R["confidence"].to_numpy(float)
                         + (1 - R["confidence"].to_numpy(float)) / 3, 3)
            out.loc[ok, f"p_{m}"] = v[ok.to_numpy()]
    out["muscle_group"] = np.select([out["muscle"] == "GM", out["muscle"].isin(["VL", "RF"])], ["GM", "QF"], "unknown")
    lay = R["layout"] if "layout" in R else pd.Series("", index=R.index)
    none = out["method"] == "none"
    out.loc[none, "method"] = np.where(lay[none].isin(["telemed", "legacy"]), "no_text_layout", "no_label_found")
    out["ocr_muscle"], out["ocr_confidence"] = R["muscle"], R["confidence"]
    out["ocr_raw"] = R["raw"] if "raw" in R else ""
    out["preset"] = R["preset"] if "preset" in R else ""
    amb = (R["ambiguous"] if "ambiguous" in R else pd.Series(False, index=R.index)).astype(str).str.lower().eq("true")
    out["ambiguous"] = amb & out["method"].astype(str).str.startswith("ocr")
    out.index.name = "image_id"
    return out


def read_images(partner_src: str, images: Path) -> pd.DataFrame:
    """Their OCR pipeline (cmd_ocr + cmd_read of read_muscle_labels.py) on a folder, then rule 1 only."""
    sys.path.insert(0, partner_src)
    from umud import muscle_label as ml
    rows = []
    OCR_FAILED.clear()
    for p in sorted(images.iterdir()):
        if p.suffix.lower() not in {".tif", ".tiff", ".png"}:
            continue
        try:
            g = ml.load_gray(p)
            H, W = g.shape
            words = ml.ocr_image(g)
            lay = ml.layout_of(p.name, W, H, words, g)
            _, line = ml.read_words(g, words, layout=lay)
            r, _ = ml.read_words(None, words, layout=lay, line_words=line)
            r.update(layout=lay, **ml.panel_metadata(words, lay))
        except Exception as e:          # noqa: BLE001  one unreadable / un-OCR-able image must not stop the chain
            # no reading = the same row as an image whose label is not found (muscle unknown, method "no_label_found"; the
            # public-solution pipeline never trusts such a row and uses its scanner-group default): declared in result.json "ocr_failed"
            OCR_FAILED.append(dict(file=p.name, error=f"{type(e).__name__}: {str(e)[:120]}"))
            r = dict(muscle="unknown", side="unknown", confidence=0.0, method="ocr:none", raw="", preset="", ambiguous=False,
                     layout="", support_VL=0.0, support_GM=0.0, support_RF=0.0)
        r["image_id"] = p.name
        rows.append(r)
    if OCR_FAILED:
        print(f"WARNING: OCR / reading failed for {len(OCR_FAILED)} of {len(rows)} images (muscle unknown for them): {OCR_FAILED[:3]}",
              flush=True)
    R = pd.DataFrame(rows).set_index("image_id")
    return table_from_readings(R)


def check(partner_src: str, published: Path) -> dict:
    sys.path.insert(0, partner_src)
    from umud import muscle_label as ml
    P = pd.read_csv(published, keep_default_na=False).set_index("image_id")
    R = pd.DataFrame(index=P.index)
    R["muscle"], R["confidence"] = P["ocr_muscle"], P["ocr_confidence"]
    R["method"] = P["method"]
    R["side"], R["raw"], R["preset"], R["ambiguous"] = P["side"], P["ocr_raw"], P["preset"], P["ambiguous"]
    R["layout"] = np.where(P["method"] == "no_text_layout", "telemed", "siemens")
    # published OCR rows carry method "ocr:..."; block / gnb rows carry their own method and have an unknown OCR read
    T = table_from_readings(R)
    mP, _ = ml._trusted(P, 0.9, False, drop_ambiguous=True)
    mT, _ = ml._trusted(T, 0.9, False, drop_ambiguous=True)
    diff = mP.index[mP != mT]
    block = P.index[P["method"] == "block_unanimous"]
    return dict(rows=len(P), trusted_equal=int((mP == mT).sum()), differ=list(diff), published_block_rows=list(block),
                differ_equals_block_rows=sorted(diff) == sorted(block),
                ocr_rows=int(T["method"].astype(str).str.startswith("ocr").sum()))


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("read"); r.add_argument("--partner-src", required=True); r.add_argument("--images", required=True)
    r.add_argument("--out", required=True)
    c = sub.add_parser("check"); c.add_argument("--partner-src", required=True); c.add_argument("--published", required=True)
    a = ap.parse_args()
    if a.cmd == "read":
        T = read_images(a.partner_src, Path(a.images))
        T.to_csv(a.out, lineterminator="\n")
        print(json.dumps(dict(rows=len(T), methods=T["method"].str.split(":").str[0].value_counts().to_dict())))
    else:
        print(json.dumps(check(a.partner_src, Path(a.published)), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
