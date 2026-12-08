# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Palettes of mixOmics.

The module ports the colour ramps that the network of mixOmics uses:
``color.GreenRed`` and the ``Paired`` palette of ``RColorBrewer``.
"""

from __future__ import annotations

import numpy as np

# The matrix that R uses to convert the sRGB values into the CIE XYZ space.
_SRGB_TO_XYZ = np.array(
    [
        [0.41239079926595948, 0.357584339383878, 0.18048078840183429],
        [0.21263900587151027, 0.715168678767756, 0.072192315360733715],
        [0.019330818715591851, 0.11919477979462599, 0.95053215224966058],
    ]
)
# The reference white of the D65 illuminant.
_WHITE = np.array([0.95047, 1.0, 1.08883])
# The names of the colours of the ``Paired`` palette of RColorBrewer.
BREWER_PAIRED = (
    "#A6CEE3",
    "#1F78B4",
    "#B2DF8A",
    "#33A02C",
    "#FB9A99",
    "#E31A1C",
    "#FDBF6F",
    "#FF7F00",
    "#CAB2D6",
    "#6A3D9A",
    "#FFFF99",
    "#B15928",
)
# The hexadecimal values of the named colours that R knows.
NAMED_COLORS = {
    "green": "#00FF00",
    "darkgreen": "#006400",
    "black": "#000000",
    "darkred": "#8B0000",
    "red": "#FF0000",
    "white": "#FFFFFF",
}


def _srgb_to_xyz(values: np.ndarray) -> np.ndarray:
    """Convert the sRGB values into the CIE XYZ space."""
    return values @ _SRGB_TO_XYZ.T


def _xyz_to_srgb(values: np.ndarray) -> np.ndarray:
    """Convert the CIE XYZ values into the sRGB space."""
    inverse = np.linalg.inv(_SRGB_TO_XYZ)
    return values @ inverse.T


def _f(value: np.ndarray) -> np.ndarray:
    """Return the helper of the conversion to the CIE Lab space."""
    delta = 6.0 / 29.0
    cube = value > delta ** 3
    return np.where(cube, np.cbrt(value), value / (3 * delta ** 2) + 4.0 / 29.0)


def _f_inverse(value: np.ndarray) -> np.ndarray:
    """Return the inverse of the helper of the CIE Lab space."""
    delta = 6.0 / 29.0
    cube = value > delta
    return np.where(cube, value ** 3, 3 * delta ** 2 * (value - 4.0 / 29.0))


def rgb_to_lab(values: np.ndarray) -> np.ndarray:
    """Convert the sRGB values into the CIE Lab space, as R does."""
    xyz = _srgb_to_xyz(np.asarray(values, dtype=float))
    scaled = xyz / _WHITE
    helper = _f(scaled)
    lightness = 116.0 * helper[:, 1] - 16.0
    a = 500.0 * (helper[:, 0] - helper[:, 1])
    b = 200.0 * (helper[:, 1] - helper[:, 2])
    return np.column_stack([lightness, a, b])


def lab_to_rgb(values: np.ndarray) -> np.ndarray:
    """Convert the CIE Lab values into the sRGB space, as R does."""
    lab = np.asarray(values, dtype=float)
    helper = (lab[:, 0] + 16.0) / 116.0
    a = lab[:, 1] / 500.0
    b = lab[:, 2] / 200.0
    scaled = np.column_stack([helper + a, helper, helper - b])
    xyz = _f_inverse(scaled) * _WHITE
    return np.clip(_xyz_to_srgb(xyz), 0.0, 1.0)


def _hex_to_rgb(values) -> np.ndarray:
    """Return the sRGB values of a list of hexadecimal colours."""
    codes = [
        NAMED_COLORS.get(value.lower(), value).lstrip("#") for value in values
    ]
    return np.array(
        [[int(code[index : index + 2], 16) / 255.0 for index in (0, 2, 4)] for code in codes]
    )


def _rgb_to_hex(values: np.ndarray, alpha: int = 255) -> list[str]:
    """Return the hexadecimal colours of a matrix of sRGB values."""
    codes = np.clip(np.round(np.asarray(values, dtype=float) * 255.0), 0, 255)
    return [
        "#%02X%02X%02X%02X" % (int(row[0]), int(row[1]), int(row[2]), alpha)
        for row in codes
    ]


def _ramp_palette(colors, n: int) -> np.ndarray:
    """Return the palette of ``colorRampPalette`` of R.

    The colours are interpolated linearly in the sRGB space, as the function
    of R does.
    """
    values = _hex_to_rgb(colors)
    positions = np.linspace(0.0, 1.0, len(values))
    targets = np.linspace(0.0, 1.0, n)
    out = np.zeros((n, 3))
    for index, target in enumerate(targets):
        right = int(np.searchsorted(positions, target, side="right")) - 1
        right = min(max(right, 0), len(values) - 2)
        span = positions[right + 1] - positions[right]
        weight = 0.0 if span == 0 else (target - positions[right]) / span
        out[index] = values[right] + weight * (values[right + 1] - values[right])
    return np.round(out * 255.0) / 255.0


def green_red(n: int = 100) -> list[str]:
    """Return the palette of ``color.GreenRed`` of mixOmics.

    The palette goes from green to red, with black in the middle, and the
    interpolation is done in the CIE Lab space, as the function of R does.

    Parameters
    ----------
    n : int, default=100
        The number of colours of the palette.

    Returns
    -------
    list of str
        The hexadecimal colours of the palette.
    """
    ramp = _ramp_palette(
        ("green", "darkgreen", "black", "darkred", "red"), 101
    )
    green = ramp[:43]
    red = ramp[58:]
    columns = np.vstack([green, np.zeros((1, 3)), red])
    lab = rgb_to_lab(columns)
    positions = np.linspace(0.0, 1.0, len(columns))
    targets = np.linspace(0.0, 1.0, int(n))
    out = np.zeros((len(targets), 3))
    for index, target in enumerate(targets):
        right = int(np.searchsorted(positions, target, side="right")) - 1
        right = min(max(right, 0), len(columns) - 2)
        span = positions[right + 1] - positions[right]
        weight = 0.0 if span == 0 else (target - positions[right]) / span
        out[index] = lab[right] + weight * (lab[right + 1] - lab[right])
    return _rgb_to_hex(lab_to_rgb(out))


def brewer_paired(n: int = 12) -> list[str]:
    """Return the ``Paired`` palette of ``RColorBrewer``."""
    return list(BREWER_PAIRED[:n])


def adjust_color(color: str, alpha: float) -> str:
    """Return the colour with its alpha, as ``adjustcolor`` of R does."""
    code = color.lstrip("#")
    if len(code) == 6:
        code += "FF"
    red = int(code[0:2], 16)
    green = int(code[2:4], 16)
    blue = int(code[4:6], 16)
    alpha_code = int(round(255 * float(alpha)))
    return "#%02X%02X%02X%02X" % (red, green, blue, alpha_code)
