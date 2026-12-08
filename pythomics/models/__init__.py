# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

from .block import (
    BlockResult,
    block_pls,
    block_plsda,
    block_spls,
    block_splsda,
)
from .block_assess import (
    BlockPerfResult,
    BlockTuneResult,
    perf_block,
    tune_block_plsda,
    tune_block_splsda,
)
from .diablo_wrapper import DIABLOWrapper
from .rcc import RCCResult, rcc
from .rcc_utilities import explained_variance
from .mint import MINT
from .mint_r_wrapper import MINTRWrapper
from .pls import PLSResult, pls, plsda, spls, splsda
from .pls_utilities import (
    ClassIndicator,
    NearZeroVarResult,
    logratio_transfo,
    map_classes,
    near_zero_var,
    unmap,
)

# define the functions exposed when importing the package
__all__ = [
    'BlockPerfResult',
    'BlockResult',
    'BlockTuneResult',
    'DIABLOWrapper',
    'RCCResult',
    'rcc',
    'explained_variance',
    'MINT',
    'MINTRWrapper',
    'PLSResult',
    'pls',
    'spls',
    'plsda',
    'splsda',
    'block_pls',
    'block_spls',
    'block_plsda',
    'block_splsda',
    'perf_block',
    'tune_block_plsda',
    'tune_block_splsda',
    'ClassIndicator',
    'NearZeroVarResult',
    'logratio_transfo',
    'map_classes',
    'near_zero_var',
    'unmap',
]
