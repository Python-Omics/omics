# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Example datasets shipped with mixOmics, packaged for pythomics.

The datasets are the ones distributed with the R package ``mixOmics`` and are
redistributed here under the same AGPL-3.0-only terms. Every loader returns
named containers holding :class:`pandas.DataFrame` or :class:`pandas.Series`
objects that keep the row and column names used in R.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

__all__ = [
    "Dataset",
    "Diverse16S",
    "Linnerud",
    "LiverToxicity",
    "Multidrug",
    "Nutrimouse",
    "Srbct",
    "load_breast_tcga",
    "load_diverse_16S",
    "load_linnerud",
    "load_liver_toxicity",
    "load_breast_tcga",
    "load_multidrug",
    "load_nutrimouse",
    "load_srbct",
]

DATA_DIR = Path(__file__).parent / "data"


@dataclass
class Dataset:
    """Base container for a mixOmics example dataset."""

    def __repr__(self) -> str:
        """Return a short representation listing the available elements."""
        elements = ", ".join(
            name for name in self.__dataclass_fields__ if name != "name"
        )
        return f"{type(self).__name__}({elements})"


@dataclass
class Linnerud(Dataset):
    """Physical exercise and physiological data for 20 subjects.

    Attributes
    ----------
    exercise : pandas.DataFrame
        Chins, situps and jumps measurements, shape ``(20, 3)``.
    physiological : pandas.DataFrame
        Weight, waist and pulse measurements, shape ``(20, 3)``.
    """

    exercise: pd.DataFrame
    physiological: pd.DataFrame


@dataclass
class Nutrimouse(Dataset):
    """Liver gene and lipid profiles of 20 mice on five diets.

    Attributes
    ----------
    gene : pandas.DataFrame
        Gene expression matrix, shape ``(40, 120)``.
    lipid : pandas.DataFrame
        Lipid abundances, shape ``(40, 21)``.
    diet : pandas.Series
        Diet factor with levels ``coc``, ``fish``, ``lin``, ``ref`` and ``sun``.
    genotype : pandas.Series
        Genotype factor with levels ``wt`` and ``ppar``.
    """

    gene: pd.DataFrame
    lipid: pd.DataFrame
    diet: pd.Series
    genotype: pd.Series


@dataclass
class Multidrug(Dataset):
    """ABC transgene and compound profiling of 60 cancer cell lines.

    Attributes
    ----------
    ABC_trans : pandas.DataFrame
        ABC transporter expression, shape ``(60, 48)``, with one missing value.
    compound : pandas.DataFrame
        Compound activity matrix, shape ``(60, 1429)``.
    cell_line : pandas.DataFrame
        Cell line names and class labels, shape ``(60, 2)``.
    comp_name : pandas.Series
        Compound identifiers with their R factor levels.
    """

    ABC_trans: pd.DataFrame
    compound: pd.DataFrame
    cell_line: pd.DataFrame
    comp_name: pd.Series


@dataclass
class LiverToxicity(Dataset):
    """Transcriptomic and clinical data from a rat liver toxicity study.

    Attributes
    ----------
    gene : pandas.DataFrame
        Gene expression matrix, shape ``(64, 3116)``.
    clinic : pandas.DataFrame
        Clinical chemistry measurements, shape ``(64, 10)``.
    treatment : pandas.DataFrame
        Animal number, treatment group and dose group, shape ``(64, 4)``.
    """

    gene: pd.DataFrame
    clinic: pd.DataFrame
    treatment: pd.DataFrame


@dataclass
class Diverse16S(Dataset):
    """16S rRNA survey of 162 human samples.

    Attributes
    ----------
    data_TSS : pandas.DataFrame
        Total-sum-scaled abundances, shape ``(162, 1674)``.
    data_raw : pandas.DataFrame
        Raw abundances, shape ``(162, 1674)``.
    taxonomy : pandas.DataFrame
        Taxonomic ranks per OTU, shape ``(1674, 6)``.
    indiv : pandas.DataFrame
        Sample metadata, shape ``(162, 5)``.
    bodysite : pandas.Series
        Body site factor with three levels.
    sample : pandas.Series
        Subject identifiers used as the multilevel design.
    """

    data_TSS: pd.DataFrame
    data_raw: pd.DataFrame
    taxonomy: pd.DataFrame
    indiv: pd.DataFrame
    bodysite: pd.Series
    sample: pd.Series


@dataclass
class BreastTCGA(Dataset):
    """Multi-omics breast cancer data, the example of DIABLO in mixOmics.

    The training data hold the three blocks of the example, the mRNA, the
    miRNA and the proteomics, with the subtype of every sample; the test data
    hold the mRNA and the miRNA blocks.

    Attributes
    ----------
    train_mrna : pandas.DataFrame
        mRNA expression matrix, shape ``(150, 200)``.
    train_mirna : pandas.DataFrame
        miRNA expression matrix, shape ``(150, 184)``.
    train_protein : pandas.DataFrame
        Proteomics matrix, shape ``(150, 142)``.
    train_subtype : pandas.Series
        Subtype factor with levels ``basal``, ``her2``, ``lumA`` and ``lumB``.
    test_mrna : pandas.DataFrame
        mRNA expression matrix of the test data, shape ``(70, 200)``.
    test_mirna : pandas.DataFrame
        miRNA expression matrix of the test data, shape ``(70, 184)``.
    test_subtype : pandas.Series
        Subtype factor of the test data.
    """

    train_mrna: pd.DataFrame
    train_mirna: pd.DataFrame
    train_protein: pd.DataFrame
    train_subtype: pd.Series
    test_mrna: pd.DataFrame
    test_mirna: pd.DataFrame
    test_subtype: pd.Series

    @property
    def train_blocks(self) -> dict:
        """Return the blocks of the training data, keyed by their name."""
        return {
            "mrna": self.train_mrna,
            "mirna": self.train_mirna,
            "protein": self.train_protein,
        }

    @property
    def test_blocks(self) -> dict:
        """Return the blocks of the test data, keyed by their name."""
        return {
            "mrna": self.test_mrna,
            "mirna": self.test_mirna,
        }


@dataclass
class Srbct(Dataset):
    """Small round blue cell tumour gene expression data.

    Attributes
    ----------
    gene : pandas.DataFrame
        Gene expression matrix, shape ``(63, 2308)``.
    class : pandas.Series
        Tumour class factor with levels ``EWS``, ``BL``, ``NB`` and ``RMS``.
    """

    gene: pd.DataFrame
    class_: pd.Series = field(default=None)

    @property
    def label(self) -> pd.Series:
        """Alias for the tumour class factor."""
        return self.class_


def _read_csv(path: Path, **kwargs) -> pd.DataFrame:
    """Read an exported CSV keeping empty strings distinct from missing values.

    The exporter writes R's ``NA`` as the ``NA`` token and empty strings as
    empty fields, so only the former is treated as missing.
    """
    return pd.read_csv(
        path,
        keep_default_na=False,
        na_values=["NA"],
        **kwargs,
    )


def _read_matrix(path: Path) -> pd.DataFrame:
    """Read a matrix exported by ``scripts/export_mixomics_datasets.R``."""
    frame = _read_csv(path, index_col=0)
    frame.index = frame.index.astype(str)
    frame.columns = frame.columns.astype(str)
    return frame


def _read_factor(path: Path) -> pd.Series:
    """Read a factor exported as integer codes plus a ``.levels.json`` sidecar."""
    codes = pd.read_csv(path)["value"].to_numpy(dtype=int)
    payload = json.loads(Path(f"{path}.levels.json").read_text(encoding="utf-8"))
    series = pd.Categorical.from_codes(codes - 1, categories=payload["value"])
    return pd.Series(series, name="value")


def _read_data_frame(path: Path) -> pd.DataFrame:
    """Read a data frame, restoring the factor columns of its sidecar."""
    frame = _read_csv(path, index_col=0)
    frame.index = frame.index.astype(str)
    frame.columns = frame.columns.astype(str)
    sidecar = Path(f"{path}.levels.json")
    if sidecar.exists():
        payload = json.loads(sidecar.read_text(encoding="utf-8"))
        for column, levels in payload.items():
            codes = frame[column].to_numpy(dtype=int)
            frame[column] = pd.Categorical.from_codes(
                codes - 1, categories=levels
            )
    return frame


def _read_numeric_vector(path: Path) -> pd.Series:
    """Read a numeric vector exported as a single-column CSV file."""
    values = pd.read_csv(path)["value"].to_numpy(dtype=float)
    return pd.Series(values, name="value")


def _read_list(path: Path) -> pd.DataFrame:
    """Read a named list exported as a CSV frame plus a ``.names.json`` sidecar."""
    frame = pd.read_csv(path)
    payload = json.loads(Path(f"{path}.names.json").read_text(encoding="utf-8"))
    frame.columns = payload["elements"]
    return frame


def load_linnerud() -> Linnerud:
    """Load the ``linnerud`` dataset.

    Returns
    -------
    Linnerud
        Exercise and physiological measurements for 20 subjects.
    """
    return Linnerud(
        exercise=_read_matrix(DATA_DIR / "linnerud_exercise.csv.gz"),
        physiological=_read_matrix(DATA_DIR / "linnerud_physiological.csv.gz"),
    )


def load_nutrimouse() -> Nutrimouse:
    """Load the ``nutrimouse`` dataset.

    Returns
    -------
    Nutrimouse
        Gene and lipid profiles with diet and genotype factors.
    """
    return Nutrimouse(
        gene=_read_matrix(DATA_DIR / "nutrimouse_gene.csv.gz"),
        lipid=_read_matrix(DATA_DIR / "nutrimouse_lipid.csv.gz"),
        diet=_read_factor(DATA_DIR / "nutrimouse_diet.csv.gz"),
        genotype=_read_factor(DATA_DIR / "nutrimouse_genotype.csv.gz"),
    )


def load_multidrug() -> Multidrug:
    """Load the ``multidrug`` dataset.

    Returns
    -------
    Multidrug
        ABC transgene expression, compound activities and cell line metadata.
    """
    return Multidrug(
        ABC_trans=_read_matrix(DATA_DIR / "multidrug_ABC.trans.csv.gz"),
        compound=_read_matrix(DATA_DIR / "multidrug_compound.csv.gz"),
        cell_line=_read_list(DATA_DIR / "multidrug_cell.line.csv.gz"),
        comp_name=_read_factor(DATA_DIR / "multidrug_comp.name.csv.gz"),
    )


def load_liver_toxicity() -> LiverToxicity:
    """Load the ``liver.toxicity`` dataset.

    Returns
    -------
    LiverToxicity
        Rat liver transcriptomics with clinical chemistry and treatment data.
    """
    return LiverToxicity(
        gene=_read_matrix(DATA_DIR / "liver.toxicity_gene.csv.gz"),
        clinic=_read_matrix(DATA_DIR / "liver.toxicity_clinic.csv.gz"),
        treatment=_read_data_frame(
            DATA_DIR / "liver.toxicity_treatment.csv.gz"
        ),
    )


def load_diverse_16S() -> Diverse16S:
    """Load the ``diverse.16S`` dataset.

    Returns
    -------
    Diverse16S
        16S rRNA abundances with taxonomy, sample metadata and body sites.
    """
    return Diverse16S(
        data_TSS=_read_matrix(DATA_DIR / "diverse.16S_data.TSS.csv.gz"),
        data_raw=_read_matrix(DATA_DIR / "diverse.16S_data.raw.csv.gz"),
        taxonomy=_read_matrix(DATA_DIR / "diverse.16S_taxonomy.csv.gz"),
        indiv=_read_data_frame(DATA_DIR / "diverse.16S_indiv.csv.gz"),
        bodysite=_read_factor(DATA_DIR / "diverse.16S_bodysite.csv.gz"),
        sample=_read_numeric_vector(DATA_DIR / "diverse.16S_sample.csv.gz"),
    )


def load_breast_tcga() -> BreastTCGA:
    """Load the ``breast.TCGA`` dataset, the example of DIABLO.

    Returns
    -------
    BreastTCGA
        The mRNA, miRNA and proteomics blocks of the training data, with the
        subtype of every sample, and the mRNA and miRNA blocks of the test
        data.
    """
    return BreastTCGA(
        train_mrna=_read_matrix(DATA_DIR / "breast.TCGA_data.train_mrna.csv.gz"),
        train_mirna=_read_matrix(DATA_DIR / "breast.TCGA_data.train_mirna.csv.gz"),
        train_protein=_read_matrix(
            DATA_DIR / "breast.TCGA_data.train_protein.csv.gz"
        ),
        train_subtype=_read_factor(
            DATA_DIR / "breast.TCGA_data.train_subtype.csv.gz"
        ),
        test_mrna=_read_matrix(DATA_DIR / "breast.TCGA_data.test_mrna.csv.gz"),
        test_mirna=_read_matrix(DATA_DIR / "breast.TCGA_data.test_mirna.csv.gz"),
        test_subtype=_read_factor(DATA_DIR / "breast.TCGA_data.test_subtype.csv.gz"),
    )


def load_srbct() -> Srbct:
    """Load the ``srbct`` dataset.

    Returns
    -------
    Srbct
        Small round blue cell tumour expression matrix and class labels.
    """
    return Srbct(
        gene=_read_matrix(DATA_DIR / "srbct_gene.csv.gz"),
        class_=_read_factor(DATA_DIR / "srbct_class.csv.gz"),
    )
