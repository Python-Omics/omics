#!/usr/bin/env python3
# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Show that the block models need the initialisation of mixOmics.

The block engine of mixOmics initialises the loadings of every block with an
approximate singular value decomposition whose sign is randomised, and the
iteration is not convex: the sign of the initialisation decides which
solution is found.  The script fits the model with and without the
initialisation of R and measures the difference.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
COMPARISON_DIR = ROOT / "tests" / "comparison"
for _path in (ROOT, COMPARISON_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from block_reference import build_models  # noqa: E402

ANALYSIS = COMPARISON_DIR / "r_reference" / "analyse_block_initialisation.R"


def main() -> int:
    """Run the analysis and print the differences."""
    with tempfile.TemporaryDirectory(prefix="block_initialisation_") as temporary:
        subprocess.run(
            ["Rscript", "--vanilla", str(ANALYSIS), temporary],
            check=True,
            cwd=ROOT,
        )
        initialisation = json.loads(
            (Path(temporary) / "block_initialisation.json").read_text(
                encoding="utf-8"
            )
        )
    values = [
        [np.asarray(item, dtype=float) for item in block]
        for block in initialisation.values()
    ]

    fixture = json.loads(
        (COMPARISON_DIR / "r_reference" / "block_nutrimouse.json").read_text(
            encoding="utf-8"
        )
    )
    reference = fixture["pls"]

    without = build_models("nutrimouse")["pls"]
    with_initialisation = build_models("nutrimouse", fixture)["pls"]

    print("The maximum difference of the variates of the gene block:")
    expected = np.asarray(reference["variates"]["gene"], dtype=float)
    for label, model in (
        ("without the initialisation of R", without),
        ("with the initialisation of R", with_initialisation),
    ):
        actual = model.variates["gene"].to_numpy()
        flipped = np.allclose(expected, -actual, atol=1e-3)
        print(
            f"  {label}: {np.max(np.abs(expected - actual)):.3e} "
            f"(the sign is flipped: {flipped})"
        )
    print(f"  the initialisation has {len(values)} components.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
