# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""
pythomics:

"""
import logging
from importlib.metadata import PackageNotFoundError, version

logging.getLogger(__name__).addHandler(logging.NullHandler())

try:
    __version__ = version("pythomics")
except PackageNotFoundError:
    __version__ = "0.1.0a1"
