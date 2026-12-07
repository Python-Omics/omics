# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Verify that the packaged example datasets match the mixOmics originals.

The payloads under ``pythomics/datasets/data`` are exported from the upstream
``.rda`` files by ``scripts/export_mixomics_datasets.R``. These tests check
that the export is lossless, which is what allows the rest of the suite to run
without R.
"""

import numpy as np
import pandas as pd
import pytest

from pythomics.datasets import (
    load_diverse_16S,
    load_linnerud,
    load_liver_toxicity,
    load_multidrug,
    load_nutrimouse,
    load_srbct,
)

MISSING = "<NA>"


def _r_runtime():
    robjects = pytest.importorskip("rpy2.robjects")
    R = robjects.r
    R("suppressPackageStartupMessages(library(mixOmics))")
    for name in (
        "linnerud",
        "nutrimouse",
        "multidrug",
        "liver.toxicity",
        "diverse.16S",
        "srbct",
    ):
        R(f"data(list='{name}', package='mixOmics')")
    return robjects, R


def _r_matrix(R, expression):
    values = np.asarray(R(f"as.matrix({expression})"), dtype=float)
    if values.ndim == 1:
        shape = np.asarray(R(f"dim({expression})"), dtype=int)
        values = values.reshape(int(shape[0]), int(shape[1]), order="F")
    return values


def _r_strings(R, expression):
    values = np.asarray(R(f"as.matrix({expression})"), dtype=str)
    shape = np.asarray(R(f"dim({expression})"), dtype=int)
    values = values.reshape(int(shape[0]), int(shape[1]), order="F")
    return np.where(np.isin(values, ("NA", "NA_character_")), MISSING, values)


def _python_strings(frame):
    values = frame.astype(object).where(frame.notna(), MISSING)
    return values.to_numpy(dtype=str)


@pytest.mark.r_oracle
@pytest.mark.parametrize(
    ("expression", "python_values"),
    (
        ("linnerud$exercise", lambda: load_linnerud().exercise.to_numpy()),
        ("linnerud$physiological", lambda: load_linnerud().physiological.to_numpy()),
        ("nutrimouse$gene", lambda: load_nutrimouse().gene.to_numpy()),
        ("nutrimouse$lipid", lambda: load_nutrimouse().lipid.to_numpy()),
        ("multidrug$ABC.trans", lambda: load_multidrug().ABC_trans.to_numpy()),
        ("multidrug$compound", lambda: load_multidrug().compound.to_numpy()),
        ("liver.toxicity$gene", lambda: load_liver_toxicity().gene.to_numpy()),
        ("liver.toxicity$clinic", lambda: load_liver_toxicity().clinic.to_numpy()),
        ("diverse.16S$data.TSS", lambda: load_diverse_16S().data_TSS.to_numpy()),
        ("diverse.16S$data.raw", lambda: load_diverse_16S().data_raw.to_numpy()),
        ("srbct$gene", lambda: load_srbct().gene.to_numpy()),
    ),
)
def test_packaged_matrices_match_r_exactly(expression, python_values):
    """The exported numeric matrices are bit-identical to the R originals."""
    _, R = _r_runtime()
    reference = _r_matrix(R, expression)
    values = python_values()

    assert values.shape == reference.shape
    np.testing.assert_array_equal(np.isnan(values), np.isnan(reference))
    observed = ~np.isnan(reference)
    np.testing.assert_array_equal(values[observed], reference[observed])


@pytest.mark.r_oracle
@pytest.mark.parametrize(
    ("expression", "frame"),
    (
        ("diverse.16S$taxonomy", lambda: load_diverse_16S().taxonomy),
    ),
)
def test_packaged_string_matrices_match_r_exactly(expression, frame):
    """The exported character matrices keep every value, missing ones included."""
    _, R = _r_runtime()
    reference = _r_strings(R, expression)
    values = _python_strings(frame())

    assert values.shape == reference.shape
    np.testing.assert_array_equal(values, reference)


@pytest.mark.r_oracle
@pytest.mark.parametrize(
    ("expression", "columns"),
    (
        (
            "liver.toxicity$treatment",
            lambda: load_liver_toxicity().treatment,
        ),
        ("diverse.16S$indiv", lambda: load_diverse_16S().indiv),
    ),
)
def test_packaged_data_frames_match_r_exactly(expression, columns):
    """The exported data frames keep their values, codes and factor levels."""
    _, R = _r_runtime()
    frame = columns()
    reference_names = [
        str(value) for value in R(f"rownames({expression})")
    ]
    assert list(frame.index) == reference_names
    for column in frame.columns:
        reference = list(R(f"{expression}[['{column}']]"))
        values = frame[column]
        if isinstance(values.dtype, pd.CategoricalDtype):
            np.testing.assert_array_equal(
                values.cat.codes + 1, np.asarray(reference, dtype=int)
            )
        else:
            np.testing.assert_array_equal(
                values.to_numpy(dtype=float), np.asarray(reference, dtype=float)
            )


@pytest.mark.r_oracle
@pytest.mark.parametrize(
    ("expression", "series"),
    (
        ("nutrimouse$diet", lambda: load_nutrimouse().diet),
        ("nutrimouse$genotype", lambda: load_nutrimouse().genotype),
        ("srbct$class", lambda: load_srbct().class_),
        ("diverse.16S$bodysite", lambda: load_diverse_16S().bodysite),
    ),
)
def test_packaged_factors_match_r_exactly(expression, series):
    """The exported factors keep their codes and their level order."""
    _, R = _r_runtime()
    values = series()

    np.testing.assert_array_equal(
        values.cat.codes + 1, np.asarray(R(f"as.integer({expression})"), dtype=int)
    )
    np.testing.assert_array_equal(
        list(values.cat.categories),
        np.asarray(R(f"levels({expression})"), dtype=str),
    )


@pytest.mark.r_oracle
def test_packaged_named_list_matches_r_exactly():
    """The exported named list keeps the names of its elements."""
    _, R = _r_runtime()
    frame = load_multidrug().cell_line

    for column in frame.columns:
        np.testing.assert_array_equal(
            frame[column].to_numpy(dtype=str),
            np.asarray(R(f"multidrug$cell.line[['{column}']]"), dtype=str),
        )


def test_packaged_datasets_keep_their_shapes_and_names():
    """The loaders expose the documented shapes and R names."""
    linnerud = load_linnerud()
    assert linnerud.exercise.shape == (20, 3)
    assert list(linnerud.exercise.columns) == ["Chins", "Situps", "Jumps"]
    assert list(linnerud.exercise.index) == [str(index) for index in range(1, 21)]

    nutrimouse = load_nutrimouse()
    assert nutrimouse.gene.shape == (40, 120)
    assert nutrimouse.lipid.shape == (40, 21)
    assert list(nutrimouse.diet.cat.categories) == ["coc", "fish", "lin", "ref", "sun"]
    assert list(nutrimouse.genotype.cat.categories) == ["wt", "ppar"]

    multidrug = load_multidrug()
    assert multidrug.ABC_trans.shape == (60, 48)
    assert multidrug.compound.shape == (60, 1429)
    assert list(multidrug.cell_line.columns) == ["Sample", "Class"]

    liver = load_liver_toxicity()
    assert liver.gene.shape == (64, 3116)
    assert liver.clinic.shape == (64, 10)
    assert list(liver.treatment.columns) == [
        "Animal.Number",
        "Treatment.Group",
        "Dose.Group",
        "Time.Group",
    ]
    assert list(liver.gene.index)[:2] == ["ID202", "ID203"]

    diverse = load_diverse_16S()
    assert diverse.data_TSS.shape == (162, 1674)
    assert diverse.data_raw.shape == (162, 1674)
    assert diverse.taxonomy.shape == (1674, 6)
    assert diverse.indiv.shape == (162, 5)
    assert diverse.sample.shape == (162,)
    assert list(diverse.bodysite.cat.categories) == [
        "Antecubital_fossa",
        "Stool",
        "Subgingival_plaque",
    ]
    assert list(diverse.indiv.index)[:2] == ["700015293", "700015227"]

    srbct = load_srbct()
    assert srbct.gene.shape == (63, 2308)
    assert list(srbct.class_.cat.categories) == ["EWS", "BL", "NB", "RMS"]
    assert list(srbct.gene.index)[:2] == ["EWS.T1", "EWS.T2"]


def test_packaged_missing_value_is_preserved():
    """The single missing value of the ABC transgene matrix survives the export."""
    values = load_multidrug().ABC_trans.to_numpy(dtype=float)
    assert int(np.isnan(values).sum()) == 1
