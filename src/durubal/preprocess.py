"""Confocal microscopy preprocessing utilities (preserving raw intensity integrity)."""

from __future__ import annotations

from typing import Literal

import numpy as np
from scipy import ndimage
from skimage import morphology

from durubal.io import ConfocalImage

ProjectionMethod = Literal["max", "mean", "sum"]


def get_channel(image: ConfocalImage, channel: int | str) -> np.ndarray:
    """Extract a single channel `(Z, Y, X)` by integer index or channel name."""
    if isinstance(channel, int):
        return image.data[channel]
    try:
        idx = image.channel_names.index(channel)
    except ValueError as exc:
        raise KeyError(
            f"Channel '{channel}' not found. Available channels: {image.channel_names}"
        ) from exc
    return image.data[idx]


def z_project(
    stack: np.ndarray,
    method: ProjectionMethod = "max",
    z_range: tuple[int, int] | None = None,
) -> np.ndarray:
    """Project a `(C, Z, Y, X)` or `(Z, Y, X)` stack along the Z axis.

    Args:
        stack: 3D `(Z, Y, X)` or 4D `(C, Z, Y, X)` array.
        method: One of `'max'` (MIP), `'mean'`, or `'sum'`.
        z_range: Optional `(start, end)` half-open slice along Z.
    """
    if stack.ndim not in (3, 4):
        raise ValueError(f"Expected 3D (Z,Y,X) or 4D (C,Z,Y,X) array, got shape {stack.shape}")

    z_axis = 1 if stack.ndim == 4 else 0
    if z_range is not None:
        slicer = [slice(None)] * stack.ndim
        slicer[z_axis] = slice(z_range[0], z_range[1])
        stack = stack[tuple(slicer)]

    if method == "max":
        return np.max(stack, axis=z_axis)
    if method == "mean":
        return np.mean(stack, axis=z_axis, dtype=np.float64)
    if method == "sum":
        return np.sum(stack, axis=z_axis, dtype=np.float64)
    raise ValueError(f"Unknown Z-projection method: {method!r}")


def subtract_background(
    plane: np.ndarray,
    method: Literal["white_tophat", "gaussian", "percentile"] = "gaussian",
    radius: float = 25.0,
    percentile: float = 5.0,
) -> np.ndarray:
    """Estimate and subtract smooth illumination/autofluorescence background from a 2D image.

    Returns a non-negative `float32` array clipped at 0.
    """
    if plane.ndim != 2:
        raise ValueError(f"subtract_background expects a 2D (Y, X) array, got {plane.shape}")

    arr = plane.astype(np.float32, copy=False)
    if method == "gaussian":
        bg = ndimage.gaussian_filter(arr, sigma=radius)
        return np.clip(arr - bg, 0.0, None)
    if method == "white_tophat":
        footprint = morphology.disk(max(1, int(round(radius))))
        return morphology.white_tophat(arr, footprint=footprint).astype(np.float32)
    if method == "percentile":
        bg_val = float(np.percentile(arr, percentile))
        return np.clip(arr - bg_val, 0.0, None)
    raise ValueError(f"Unknown background subtraction method: {method!r}")


def normalize_for_display(
    plane: np.ndarray,
    p_low: float = 1.0,
    p_high: float = 99.5,
) -> np.ndarray:
    """Stretch contrast to `[0, 1]` strictly for visual QC display (never for quantification)."""
    arr = plane.astype(np.float32, copy=False)
    lo, hi = np.percentile(arr, [p_low, p_high])
    if hi <= lo:
        return np.zeros_like(arr, dtype=np.float32)
    return np.clip((arr - lo) / (hi - lo), 0.0, 1.0)
