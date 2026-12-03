"""Quantitative feature extraction in physical units and standardized tabular export."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from skimage import measure

from durubal.io import PixelSizeUm


def extract_region_features(
    labels: np.ndarray,
    intensity_channels: dict[str, np.ndarray],
    pixel_size_um: PixelSizeUm,
    sample_metadata: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Extract per-object morphological and multichannel intensity features in physical units.

    Supports 2D `(Y, X)` labeled masks. Raw (un-stretched) intensity images should be passed in
    `intensity_channels` so intensity quantification remains physically faithful.
    """
    if labels.ndim != 2:
        raise ValueError(f"extract_region_features currently expects 2D labels, got {labels.shape}")

    base_props = measure.regionprops_table(
        labels,
        properties=(
            "label",
            "area",
            "perimeter",
            "eccentricity",
            "solidity",
            "centroid",
        ),
    )
    df = pd.DataFrame(base_props).rename(
        columns={
            "label": "object_id",
            "area": "area_px",
            "perimeter": "perimeter_px",
            "centroid-0": "centroid_y_px",
            "centroid-1": "centroid_x_px",
        }
    )

    area_um2_factor = pixel_size_um.pixel_area_um2
    if area_um2_factor is not None:
        df["area_um2"] = df["area_px"] * area_um2_factor
    if pixel_size_um.x is not None and pixel_size_um.y is not None:
        mean_xy = 0.5 * (pixel_size_um.x + pixel_size_um.y)
        df["perimeter_um"] = df["perimeter_px"] * mean_xy
        df["centroid_x_um"] = df["centroid_x_px"] * pixel_size_um.x
        df["centroid_y_um"] = df["centroid_y_px"] * pixel_size_um.y

    for ch_name, ch_img in intensity_channels.items():
        if ch_img.shape != labels.shape:
            raise ValueError(
                f"Channel '{ch_name}' shape {ch_img.shape} does not match labels shape {labels.shape}"
            )
        ch_props = measure.regionprops_table(
            labels,
            intensity_image=ch_img,
            properties=("intensity_mean", "intensity_max", "intensity_min", "intensity_std"),
        )
        safe_name = ch_name.strip().lower().replace(" ", "_")
        df[f"{safe_name}_mean_intensity"] = ch_props["intensity_mean"]
        df[f"{safe_name}_max_intensity"] = ch_props["intensity_max"]
        df[f"{safe_name}_min_intensity"] = ch_props["intensity_min"]
        df[f"{safe_name}_std_intensity"] = ch_props["intensity_std"]
        df[f"{safe_name}_integrated_intensity"] = ch_props["intensity_mean"] * df["area_px"]

    if sample_metadata:
        for key, value in reversed(list(sample_metadata.items())):
            df.insert(0, key, value)

    return df


def export_table(
    df: pd.DataFrame,
    tables_dir: str | Path,
    stem: str,
    formats: tuple[str, ...] = ("parquet", "csv"),
) -> dict[str, Path]:
    """Export a tidy table in standardized formats (`.parquet` and/or `.csv`) for Repo 2."""
    out_dir = Path(tables_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}

    if "parquet" in formats:
        parquet_path = out_dir / f"{stem}.parquet"
        df.to_parquet(parquet_path, index=False)
        written["parquet"] = parquet_path

    if "csv" in formats:
        csv_path = out_dir / f"{stem}.csv"
        df.to_csv(csv_path, index=False)
        written["csv"] = csv_path

    return written
