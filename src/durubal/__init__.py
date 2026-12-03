"""Reusable confocal microscopy image analysis and data extraction package."""

from durubal.config import PipelineConfig, load_config, parse_filename_metadata
from durubal.extract import export_table, extract_region_features
from durubal.io import ConfocalImage, PixelSizeUm, inspect_image_metadata, load_confocal_image
from durubal.preprocess import (
    get_channel,
    normalize_for_display,
    subtract_background,
    z_project,
)
from durubal.provenance import write_column_dictionary, write_run_metadata
from durubal.qc import (
    plot_channel_histograms,
    plot_multichannel_qc,
    plot_multichannel_segmentation_qc,
    plot_preprocessing_comparison,
    plot_segmentation_overlay,
    plot_threshold_comparison,
    plot_z_projection_comparison,
)
from durubal.segmentation import (
    clean_binary_mask,
    compare_thresholds,
    label_instances,
    segment_nuclei_watershed,
    threshold_channel,
    um2_to_px,
    um_to_px,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "ConfocalImage",
    "PixelSizeUm",
    "PipelineConfig",
    "load_config",
    "parse_filename_metadata",
    "inspect_image_metadata",
    "load_confocal_image",
    "get_channel",
    "z_project",
    "subtract_background",
    "normalize_for_display",
    "um_to_px",
    "um2_to_px",
    "threshold_channel",
    "compare_thresholds",
    "clean_binary_mask",
    "label_instances",
    "segment_nuclei_watershed",
    "extract_region_features",
    "export_table",
    "plot_multichannel_qc",
    "plot_multichannel_segmentation_qc",
    "plot_preprocessing_comparison",
    "plot_segmentation_overlay",
    "plot_threshold_comparison",
    "plot_z_projection_comparison",
    "plot_channel_histograms",
    "write_run_metadata",
    "write_column_dictionary",
]
