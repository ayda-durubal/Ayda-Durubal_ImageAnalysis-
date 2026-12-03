"""Unit tests for the reusable `durubal` package using synthetic multichannel arrays."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from durubal import (
    ConfocalImage,
    PixelSizeUm,
    clean_binary_mask,
    export_table,
    extract_region_features,
    label_instances,
    normalize_for_display,
    parse_filename_metadata,
    segment_nuclei_watershed,
    subtract_background,
    threshold_channel,
    um2_to_px,
    um_to_px,
    write_run_metadata,
    z_project,
)


def _synthetic_confocal() -> ConfocalImage:
    rng = np.random.default_rng(42)
    data = rng.normal(loc=10.0, scale=2.0, size=(2, 5, 64, 64)).clip(0).astype(np.float32)
    # Add two bright synthetic objects in channel 0 and colocalized signal in channel 1
    data[0, 2, 12:24, 14:26] = 200.0
    data[0, 2, 40:50, 38:52] = 180.0
    data[1, 2, 12:24, 14:26] = 120.0
    return ConfocalImage(
        data=data,
        channel_names=["DAPI", "MarkerA"],
        pixel_size_um=PixelSizeUm(z=1.0, y=0.5, x=0.5),
        source_path=Path("Td012_7D_MCAO_L1_Peri.czi"),
    )


def test_parse_filename_metadata() -> None:
    pattern = (
        r"^(?P<animal_id>[^_]+)_(?P<timepoint>[^_]+)_(?P<model>[^_]+)"
        r"_(?P<level>[^_]+)_(?P<region>[^_.]+)$"
    )
    meta = parse_filename_metadata("Td012_7D_MCAO_L1_Peri.czi", pattern=pattern)
    assert meta["animal_id"] == "Td012"
    assert meta["timepoint"] == "7D"
    assert meta["model"] == "MCAO"
    assert meta["level"] == "L1"
    assert meta["region"] == "Peri"


def test_end_to_end_synthetic_extraction(tmp_path: Path) -> None:
    img = _synthetic_confocal()
    proj = z_project(img.data, method="max")
    assert proj.shape == (2, 64, 64)

    bg_sub = subtract_background(proj[0], method="percentile", percentile=10.0)
    mask, thr = threshold_channel(bg_sub, method="otsu")
    assert thr > 0
    cleaned = clean_binary_mask(mask, min_size_px=20)
    labels = label_instances(cleaned, clear_border=True)
    assert int(labels.max()) == 2

    df = extract_region_features(
        labels=labels,
        intensity_channels={"DAPI": proj[0], "MarkerA": proj[1]},
        pixel_size_um=img.pixel_size_um,
        sample_metadata={"image_id": "Td012_7D_MCAO_L1_Peri"},
    )
    assert len(df) == 2
    assert "area_um2" in df.columns
    assert "dapi_mean_intensity" in df.columns
    assert "markera_mean_intensity" in df.columns
    # Pixel area = 0.5 * 0.5 = 0.25 um^2
    assert np.allclose(df["area_um2"], df["area_px"] * 0.25)

    written = export_table(df, tmp_path / "tables", stem="test_features", formats=("csv",))
    assert written["csv"].is_file()

    meta_path = write_run_metadata(
        metadata_dir=tmp_path / "metadata",
        pipeline_id="test_pipe",
        config_dict={"demo": True},
        input_files=[],
        repo_root=tmp_path,
    )
    assert meta_path.is_file()


def test_normalize_for_display_bounds() -> None:
    arr = np.linspace(0, 500, 100, dtype=np.float32).reshape(10, 10)
    norm = normalize_for_display(arr)
    assert norm.min() >= 0.0
    assert norm.max() <= 1.0


def test_physical_unit_conversions_and_watershed() -> None:
    px = PixelSizeUm(z=2.0, y=0.5, x=0.5)
    assert um_to_px(5.0, px) == 10.0
    assert um2_to_px(2.5, px) == 10  # 2.5 / (0.5 * 0.5) = 10 px

    # Two overlapping circular synthetic nuclei
    yy, xx = np.ogrid[:80, :80]
    n1 = (yy - 40) ** 2 + (xx - 30) ** 2 <= 10**2
    n2 = (yy - 40) ** 2 + (xx - 47) ** 2 <= 10**2
    plane = np.zeros((80, 80), dtype=np.float32)
    plane[n1 | n2] = 200.0

    labels, thr = segment_nuclei_watershed(
        plane,
        pixel_size_um=px,
        threshold_method="otsu",
        gaussian_sigma_um=0.5,
        min_area_um2=10.0,
        hole_area_um2=5.0,
        min_peak_distance_um=4.0,
    )
    assert thr > 0
    assert int(labels.max()) == 2
