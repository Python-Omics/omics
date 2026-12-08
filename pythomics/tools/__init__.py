# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

from .ipca import IPCAResult, SIPCAResult, ipca, sipca
from .metrics import AUROCResult, AUROCRoc, auroc, get_BER, get_confusion_matrix
from .pca import NipalsPCA, PCAResult, impute_nipals, nipals, pca
from .perf import PerfPLSResult, PerfPLSDAResult, perf_pls, perf_plsda
from .spca import SPCAResult, spca
from .tune_pca import TunePCAResult, TuneSPCAResult, tune_pca, tune_spca
from .tune_pls import TunePLSResult, tune_pls, tune_plsda, tune_spls, tune_splsda
from .tune_rcc import TuneRCCResult, tune, tune_rcc

# define the functions exposed when importing the package
__all__ = [
    'AUROCResult',
    'AUROCRoc',
    'IPCAResult',
    'NipalsPCA',
    'PCAResult',
    'PerfPLSResult',
    'PerfPLSDAResult',
    'SPCAResult',
    'SIPCAResult',
    'TunePCAResult',
    'TunePLSResult',
    'TuneRCCResult',
    'TuneSPCAResult',
    'auroc',
    'get_BER',
    'get_confusion_matrix',
    'impute_nipals',
    'ipca',
    'nipals',
    'pca',
    'perf_pls',
    'perf_plsda',
    'sipca',
    'spca',
    'tune',
    'tune_pca',
    'tune_pls',
    'tune_plsda',
    'tune_rcc',
    'tune_spca',
    'tune_spls',
    'tune_splsda',
]
