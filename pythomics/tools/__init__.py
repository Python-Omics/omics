# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

from .pca import NipalsPCA, impute_nipals, nipals, pca
from .perf import PerfPLSResult, PerfPLSDAResult, perf_pls, perf_plsda
from .tune_pls import TunePLSResult, tune_pls, tune_plsda, tune_spls, tune_splsda
from .tune_rcc import TuneRCCResult, tune, tune_rcc

# define the functions exposed when importing the package
__all__ = [
    'NipalsPCA',
    'PerfPLSResult',
    'PerfPLSDAResult',
    'TunePLSResult',
    'TuneRCCResult',
    'impute_nipals',
    'nipals',
    'pca',
    'perf_pls',
    'perf_plsda',
    'tune',
    'tune_pls',
    'tune_plsda',
    'tune_rcc',
    'tune_spls',
    'tune_splsda',
]
