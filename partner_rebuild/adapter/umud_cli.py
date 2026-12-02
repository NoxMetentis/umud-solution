#!/usr/bin/env python
"""Thin launcher for THEIR `umud.run` CLI (GPL-3.0-only, own code). Their files are not edited.

    python umud_cli.py PARTNER_REPO/src  <their umud-run arguments>

Two things are set before their code starts, both by environment / module attributes, never by editing a file:

  * UMUD_N_TEST=<n>  their per-image cache loader refuses a test cache with fewer rows than the competition test set
    (`build_candidates_v3.EXPECTED["test"] = 309`, also in build_candidates.py). For a folder of n images the
    wrapper sets that number to n, so a new-image folder is accepted and a cache with missing rows is still refused.
  * UMUD_TELEMED_SINGLE_CLIPS=1 (default 1)  their Final A Telemed PA head stops with "telemed_head groups must consist
    of detected clips" when a Telemed image is not one of >= 2 near-identical frames (single new Telemed images do
    exist). The wrapper wraps `umud.layout.build_layout` so that every Telemed image outside a detected clip gets a clip
    of its own (id after the last detected clip, in image-name order of the staged, content-canonical names). The
    clip median over one frame is the frame itself, so such images are treated as they would be by their rule for a
    clip of one. On the 309 test images every Telemed image is in a clip: nothing changes.
  * On Windows only (laptop spike), the POSIX module `resource` that their run.py imports for a memory report is
    stubbed. On Linux nothing is stubbed.
"""
from __future__ import annotations

import os
import sys
import types
from pathlib import Path

try:
    import resource  # noqa: F401
except ImportError:                                   # Windows laptop only
    m = types.ModuleType("resource")
    m.RUSAGE_SELF = 0
    m.getrusage = lambda who: types.SimpleNamespace(ru_maxrss=0)
    sys.modules["resource"] = m

src = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(src))
sys.path.insert(0, str(src.parent / "scripts"))
n = os.environ.get("UMUD_N_TEST")
if n:
    import build_candidates as bc          # noqa: E402
    import build_candidates_v3 as b3       # noqa: E402
    bc.EXPECTED["test"] = int(n)
    b3.EXPECTED["test"] = int(n)

from umud import layout as _layout         # noqa: E402

if os.environ.get("UMUD_TELEMED_SINGLE_CLIPS", "1") == "1":
    _orig_build_layout = _layout.build_layout

    def _build_layout_single_clips(*a, **k):
        lay, summary = _orig_build_layout(*a, **k)
        single = lay.index[lay["group"].astype(str).str.startswith("telemed") & (lay["clip"] < 0)]
        nxt = int(lay["clip"].max()) + 1 if (lay["clip"] >= 0).any() else 0
        for i, iid in enumerate(sorted(single)):
            lay.loc[iid, "clip"] = nxt + i
        summary["telemed_single_clips_added"] = int(len(single))
        return lay, summary

    _layout.build_layout = _build_layout_single_clips

from umud import run                       # noqa: E402

raise SystemExit(run.main(sys.argv[2:]))
