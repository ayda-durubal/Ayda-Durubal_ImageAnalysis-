"""Modular thresholding, morphological cleanup, and instance labeling."""

from __future__ import annotations

from typing import Literal

import numpy as np
from scipy import ndimage
from skimage import feature, filters, measure, morphology, segmentation

from durubal.io import PixelSizeUm

ThresholdMethod = Literal["otsu", "li", "yen", "triangle", "manual"]


def um_to_px(length_um: float, pixel_size_um: PixelSizeUm) -> float:
    """Convert a physical distance (µm) into lateral pixels using image XY calibration."""
    if pixel_size_um.x is None or pixel_size_um.y is None:
        raise ValueError("XY pixel_size_um calibration is required to convert µm to pixels.")
    mean_xy = 0.5 * (pixel_size_um.x + pixel_size_um.y)
    return float(length_um / mean_xy)


def um2_to_px(area_um2: float, pixel_size_um: PixelSizeUm) -> int:
    """Convert a physical area threshold (µm²) into an integer pixel count."""
    px_area = pixel_size_um.pixel_area_um2
    if px_area is None:
        raise ValueError("XY pixel_size_um calibration is required to convert µm² to pixels.")
    return max(1, int(round(area_um2 / px_area)))


def threshold_channel(
    image: np.ndarray,
    method: ThresholdMethod = "otsu",
    manual_threshold: float | None = None,
    gaussian_sigma: float = 0.0,
) -> tuple[np.ndarray, float]:
    """Compute a binary foreground mask from a 2D or 3D fluorescence channel.

    Returns:
        `(mask, threshold_value)` where `mask` is a boolean array.
    """
    working = (
        ndimage.gaussian_filter(image.astype(np.float32), sigma=gaussian_sigma)
        if gaussian_sigma > 0
        else image
    )

    if method == "manual":
        if manual_threshold is None:
            raise ValueError("manual_threshold must be provided when method='manual'")
        thr = float(manual_threshold)
    elif method == "otsu":
        thr = float(filters.threshold_otsu(working))
    elif method == "li":
        thr = float(filters.threshold_li(working))
    elif method == "yen":
        thr = float(filters.threshold_yen(working))
    elif method == "triangle":
        thr = float(filters.threshold_triangle(working))
    else:
        raise ValueError(f"Unknown threshold method: {method!r}")

    return (working > thr), thr


def clean_binary_mask(
    mask: np.ndarray,
    min_size_px: int = 20,
    hole_area_px: int = 0,
    opening_radius: int = 0,
    closing_radius: int = 0,
) -> np.ndarray:
    """Clean a 2D or 3D binary mask by removing speckles, filling holes, and optional morphology."""
    cleaned = np.asarray(mask, dtype=bool)

    if opening_radius > 0:
        footprint = (
            morphology.disk(opening_radius)
            if cleaned.ndim == 2
            else morphology.ball(opening_radius)
        )
        cleaned = morphology.binary_opening(cleaned, footprint=footprint)

    if closing_radius > 0:
        footprint = (
            morphology.disk(closing_radius)
            if cleaned.ndim == 2
            else morphology.ball(closing_radius)
        )
        cleaned = morphology.binary_closing(cleaned, footprint=footprint)

    if hole_area_px > 0:
        cleaned = morphology.remove_small_holes(cleaned, area_threshold=hole_area_px)

    if min_size_px > 0:
        # scikit-image >= 0.26 deprecated `min_size` in favor of `max_size` (<= max_size removed)
        try:
            cleaned = morphology.remove_small_objects(cleaned, max_size=max(0, min_size_px - 1))
        except TypeError:
            cleaned = morphology.remove_small_objects(cleaned, min_size=min_size_px)

    return cleaned


def label_instances(
    mask: np.ndarray,
    clear_border: bool = False,
    connectivity: int | None = None,
) -> np.ndarray:
    """Label connected objects in a binary mask, optionally excluding border-touching objects."""
    binary = np.asarray(mask, dtype=bool)
    if clear_border:
        binary = segmentation.clear_border(binary)
    return measure.label(binary, connectivity=connectivity)


def compare_thresholds(
    image: np.ndarray,
    methods: tuple[ThresholdMethod, ...] = ("otsu", "li", "triangle", "yen"),
    gaussian_sigma: float = 0.0,
) -> dict[str, tuple[np.ndarray, float]]:
    """Evaluate multiple automatic thresholding algorithms on the same channel for QC comparison."""
    results: dict[str, tuple[np.ndarray, float]] = {}
    for method in methods:
        mask, thr = threshold_channel(image, method=method, gaussian_sigma=gaussian_sigma)
        results[method] = (mask, thr)
    return results


def segment_nuclei_watershed(
    plane_2d: np.ndarray,
    pixel_size_um: PixelSizeUm,
    threshold_method: ThresholdMethod = "otsu",
    gaussian_sigma_um: float = 0.25,
    min_area_um2: float = 12.0,
    hole_area_um2: float = 15.0,
    min_peak_distance_um: float = 3.0,
    clear_border: bool = False,
) -> tuple[np.ndarray, float]:
    """Segment 2D nuclei and split touching instances via distance-transform Watershed.

    All spatial parameters are specified in physical units (µm / µm²) so images acquired at
    different magnifications (e.g. Td012 vs Td016) are processed identically in biological scale.

    Returns:
        `(labels, threshold_value)` where `labels` is an integer instance mask (`0 = background`).
    """
    sigma_px = max(0.5, um_to_px(gaussian_sigma_um, pixel_size_um))
    min_area_px = um2_to_px(min_area_um2, pixel_size_um)
    hole_area_px = um2_to_px(hole_area_um2, pixel_size_um)
    min_dist_px = max(3, int(round(um_to_px(min_peak_distance_um, pixel_size_um))))

    raw_mask, thr = threshold_channel(
        plane_2d,
        method=threshold_method,
        gaussian_sigma=sigma_px,
    )
    cleaned = clean_binary_mask(
        raw_mask,
        min_size_px=min_area_px,
        hole_area_px=hole_area_px,
    )
    if not np.any(cleaned):
        return np.zeros(plane_2d.shape, dtype=np.int32), thr

    # Distance transform finds the center of each nucleus; smooth slightly to avoid over-splitting
    distance = ndimage.distance_transform_edt(cleaned)
    distance_smooth = ndimage.gaussian_filter(distance, sigma=max(1.0, min_dist_px / 4.0))

    coords = feature.peak_local_max(
        distance_smooth,
        min_distance=min_dist_px,
        labels=cleaned.astype(np.int32),
    )
    marker_mask = np.zeros(cleaned.shape, dtype=bool)
    if len(coords) > 0:
        marker_mask[tuple(coords.T)] = True
    markers = measure.label(marker_mask)

    if int(markers.max()) == 0:
        labels = label_instances(cleaned, clear_border=clear_border)
    else:
        labels = segmentation.watershed(-distance_smooth, markers, mask=cleaned)
        if clear_border:
            labels = segmentation.clear_border(labels)
            labels = measure.label(labels > 0) if False else segmentation.relabel_sequential(labels)[0]

    # Filter out any tiny split fragments below min_area_px
    if min_area_px > 0 and int(labels.max()) > 0:
        props = measure.regionprops(labels)
        keep_ids = {p.label for p in props if p.area >= min_area_px}
        filtered = np.where(np.isin(labels, list(keep_ids)), labels, 0)
        labels, _, _ = segmentation.relabel_sequential(filtered)

    return labels.astype(np.int32), thr
