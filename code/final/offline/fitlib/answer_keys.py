# SPDX-License-Identifier: GPL-3.0-only
"""Stub for the working repo's code/scorer/answer_keys.py, imported (but not used) by the verbatim copy fitlib/calibrate.py.
The offline refits read the label tables of this package's labels/ folder directly; calling load_key here is an error."""


def load_key(*a, **k):
    raise RuntimeError("fitlib/answer_keys.py is a stub: read the label table from the package labels/ folder instead")
