"""Calibrated multichannel confocal image I/O (.czi, .tif, .ome.tif)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class PixelSizeUm:
    """Physical voxel spacing in micrometers (µm)."""

    z: float | None
    y: float | None
    x: float | None

    @property
    def pixel_area_um2(self) -> float | None:
        """2D pixel area in µm², or None if XY calibration is unavailable."""
        if self.x is None or self.y is None:
            return None
        return float(self.x * self.y)

    @property
    def voxel_volume_um3(self) -> float | None:
        """3D voxel volume in µm³, or None if XYZ calibration is unavailable."""
        if self.x is None or self.y is None or self.z is None:
            return None
        return float(self.x * self.y * self.z)


@dataclass
class ConfocalImage:
    """Canonical multichannel confocal image container.

    Attributes:
        data: NumPy array with explicit axis order `(C, Z, Y, X)`.
        channel_names: Ordered list of channel/fluorophore labels of length `C`.
        pixel_size_um: Physical voxel spacing in micrometers `(z, y, x)`.
        source_path: Original file path (read-only).
        scene_id: Selected scene identifier (useful for multi-scene `.czi` files).
        extra_metadata: Additional reader metadata (e.g., dtype, dims, scenes).
    """

    data: np.ndarray
    channel_names: list[str]
    pixel_size_um: PixelSizeUm
    source_path: Path
    scene_id: str | None = None
    extra_metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.data.ndim != 4:
            raise ValueError(
                f"ConfocalImage.data must have 4 dimensions (C, Z, Y, X); got shape {self.data.shape}"
            )
        if len(self.channel_names) != self.data.shape[0]:
            raise ValueError(
                f"channel_names length ({len(self.channel_names)}) "
                f"does not match C dimension ({self.data.shape[0]})."
            )

    @property
    def shape_czyx(self) -> tuple[int, int, int, int]:
        c, z, y, x = self.data.shape
        return (int(c), int(z), int(y), int(x))

    @property
    def num_channels(self) -> int:
        return int(self.data.shape[0])

    @property
    def num_z_slices(self) -> int:
        return int(self.data.shape[1])


def _open_bioimage(path: Path, scene_index: int = 0):
    """Open a microscopy file via `bioio` with the appropriate reader."""
    from bioio import BioImage

    img = BioImage(path)
    if scene_index != 0 and len(img.scenes) > scene_index:
        img.set_scene(scene_index)
    return img


def inspect_image_metadata(path: str | Path, scene_index: int = 0) -> dict[str, Any]:
    """Read image dimensions, channel names, and physical pixel sizes without loading full pixel data."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Image file not found: {file_path}")

    suffix = file_path.suffix.lower()
    if suffix in {".czi", ".tif", ".tiff", ".lif", ".nd2", ".oib"}:
        img = _open_bioimage(file_path, scene_index=scene_index)
        pps = img.physical_pixel_sizes
        return {
            "filename": file_path.name,
            "path": str(file_path),
            "size_mb": round(file_path.stat().st_size / (1024 * 1024), 2),
            "scenes": list(img.scenes),
            "current_scene": img.current_scene,
            "dims": dict(img.dims.items()),
            "dtype": str(img.dtype),
            "channel_names": list(img.channel_names),
            "pixel_size_um": {"z": pps.Z, "y": pps.Y, "x": pps.X},
        }

    raise ValueError(f"Unsupported image extension: {file_path.suffix}")


def load_confocal_image(
    path: str | Path,
    scene_index: int = 0,
    time_index: int = 0,
    channel_names_override: list[str] | None = None,
) -> ConfocalImage:
    """Load a confocal image into canonical `(C, Z, Y, X)` order with physical calibration."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Image file not found: {file_path}")

    img = _open_bioimage(file_path, scene_index=scene_index)
    data = np.asarray(img.get_image_data("CZYX", T=time_index))
    pps = img.physical_pixel_sizes
    channel_names = (
        list(channel_names_override)
        if channel_names_override is not None
        else [str(ch) for ch in img.channel_names]
    )

    return ConfocalImage(
        data=data,
        channel_names=channel_names,
        pixel_size_um=PixelSizeUm(z=pps.Z, y=pps.Y, x=pps.X),
        source_path=file_path,
        scene_id=str(img.current_scene),
        extra_metadata={
            "dtype": str(data.dtype),
            "scenes": list(img.scenes),
            "dims_original": dict(img.dims.items()),
        },
    )
