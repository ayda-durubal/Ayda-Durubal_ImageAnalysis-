"""Publication-grade visual Quality Control (QC) figures for confocal microscopy."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from skimage import segmentation

from durubal.preprocess import normalize_for_display

# Colorblind-safe fluorescence display colors (RGB tuples in [0, 1])
DEFAULT_FLUOR_COLORS: list[tuple[float, float, float]] = [
    (0.0, 0.9, 1.0),  # Cyan
    (1.0, 0.2, 0.8),  # Magenta
    (1.0, 0.9, 0.1),  # Yellow
    (0.95, 0.95, 0.95),  # Gray/White
]


def add_scale_bar(
    ax: Axes,
    pixel_size_x_um: float | None,
    length_um: float = 50.0,
    color: str = "white",
    location: str = "lower right",
) -> None:
    """Draw a physical scale bar in µm on a matplotlib image axis."""
    if pixel_size_x_um is None or pixel_size_x_um <= 0:
        return

    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    width_px = abs(xlim[1] - xlim[0])
    height_px = abs(ylim[0] - ylim[1])

    bar_px = length_um / pixel_size_x_um
    margin_x = width_px * 0.04
    margin_y = height_px * 0.05
    bar_h = max(2.0, height_px * 0.015)

    if location == "lower right":
        x0 = max(xlim) - margin_x - bar_px
    else:
        x0 = min(xlim) + margin_x
    y0 = max(ylim) - margin_y - bar_h

    ax.add_patch(Rectangle((x0, y0), bar_px, bar_h, facecolor=color, edgecolor="none"))
    ax.text(
        x0 + bar_px / 2.0,
        y0 - bar_h * 0.8,
        f"{length_um:g} µm",
        color=color,
        fontsize=8,
        fontweight="bold",
        ha="center",
        va="bottom",
    )


def make_composite_rgb(
    channels_2d: list[np.ndarray],
    colors: list[tuple[float, float, float]] | None = None,
) -> np.ndarray:
    """Build a display-only composite RGB image from a list of 2D fluorescence planes."""
    palette = colors or DEFAULT_FLUOR_COLORS
    h, w = channels_2d[0].shape
    composite = np.zeros((h, w, 3), dtype=np.float32)

    for idx, plane in enumerate(channels_2d):
        norm = normalize_for_display(plane)
        rgb = palette[idx % len(palette)]
        for c in range(3):
            composite[..., c] += norm * rgb[c]

    return np.clip(composite, 0.0, 1.0)


def plot_multichannel_qc(
    channels_2d: dict[str, np.ndarray],
    pixel_size_x_um: float | None = None,
    scale_bar_um: float = 50.0,
    title: str | None = None,
    save_path: str | Path | None = None,
) -> Figure:
    """Plot each fluorescence channel individually plus a colorblind-safe composite merge."""
    names = list(channels_2d.keys())
    planes = list(channels_2d.values())
    n_panels = len(planes) + 1

    fig, axes = plt.subplots(1, n_panels, figsize=(4.0 * n_panels, 4.2), constrained_layout=True)
    if n_panels == 1:
        axes = [axes]

    for ax, name, plane in zip(axes[:-1], names, planes, strict=True):
        ax.imshow(normalize_for_display(plane), cmap="gray")
        ax.set_title(name, fontsize=10)
        ax.axis("off")

    composite = make_composite_rgb(planes)
    axes[-1].imshow(composite)
    axes[-1].set_title("Merge", fontsize=10)
    axes[-1].axis("off")
    add_scale_bar(axes[-1], pixel_size_x_um=pixel_size_x_um, length_um=scale_bar_um)

    if title:
        fig.suptitle(title, fontsize=12, fontweight="bold")

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=300, bbox_inches="tight")

    return fig


def plot_segmentation_overlay(
    plane_2d: np.ndarray,
    labels: np.ndarray,
    pixel_size_x_um: float | None = None,
    scale_bar_um: float = 50.0,
    title: str = "Segmentation QC Overlay",
    save_path: str | Path | None = None,
) -> Figure:
    """Overlay segmentation boundaries on top of a fluorescence channel for visual verification."""
    norm = normalize_for_display(plane_2d)
    boundaries = segmentation.find_boundaries(labels, mode="outer")

    rgb = np.stack([norm, norm, norm], axis=-1)
    rgb[boundaries] = np.array([1.0, 0.25, 0.55], dtype=np.float32)

    fig, ax = plt.subplots(figsize=(5.5, 5.5), constrained_layout=True)
    ax.imshow(rgb)
    ax.set_title(title, fontsize=11)
    ax.axis("off")
    add_scale_bar(ax, pixel_size_x_um=pixel_size_x_um, length_um=scale_bar_um)

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=300, bbox_inches="tight")

    return fig


def plot_z_projection_comparison(
    channel_zyx: np.ndarray,
    channel_name: str,
    pixel_size_x_um: float | None = None,
    scale_bar_um: float = 20.0,
    title: str | None = None,
    save_path: str | Path | None = None,
) -> Figure:
    """Compare a single mid-Z optical section against Max (MIP) and Mean Z-projections."""
    mid_idx = channel_zyx.shape[0] // 2
    panels = [
        (f"Single Mid-Z (slice {mid_idx + 1}/{channel_zyx.shape[0]})", channel_zyx[mid_idx]),
        ("Max Intensity Projection (MIP)", np.max(channel_zyx, axis=0)),
        ("Mean Intensity Projection", np.mean(channel_zyx, axis=0)),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.3), constrained_layout=True)
    for ax, (label, plane) in zip(axes, panels, strict=True):
        ax.imshow(normalize_for_display(plane), cmap="gray")
        ax.set_title(label, fontsize=10)
        ax.axis("off")
        add_scale_bar(ax, pixel_size_x_um=pixel_size_x_um, length_um=scale_bar_um)

    fig.suptitle(
        title or f"{channel_name} — Z-Projection Comparison",
        fontsize=12,
        fontweight="bold",
    )

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=300, bbox_inches="tight")

    return fig


def plot_channel_histograms(
    channels_zyx: dict[str, np.ndarray],
    dtype_max: float = 255.0,
    title: str = "Raw Intensity Distributions & Saturation Audit",
    save_path: str | Path | None = None,
) -> Figure:
    """Plot log-scale intensity histograms per channel to inspect dynamic range and saturation."""
    n = len(channels_zyx)
    fig, axes = plt.subplots(1, n, figsize=(3.6 * n, 3.2), constrained_layout=True)
    if n == 1:
        axes = [axes]

    for ax, (name, vol) in zip(axes, channels_zyx.items(), strict=True):
        flat = vol.ravel()
        sat_pct = float(np.mean(flat >= dtype_max) * 100.0)
        p99 = float(np.percentile(flat, 99.0))
        ax.hist(flat, bins=64, range=(0, dtype_max), color="#2c7fb8", alpha=0.85, log=True)
        ax.axvline(p99, color="#e34a33", linestyle="--", linewidth=1.2, label=f"P99 = {p99:.0f}")
        ax.set_title(f"{name}\n(sat={sat_pct:.3f}%)", fontsize=9.5)
        ax.set_xlabel("Raw intensity (a.u.)", fontsize=8.5)
        ax.set_ylabel("Voxel count (log)" if ax is axes[0] else "", fontsize=8.5)
        ax.legend(fontsize=8, frameon=False)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle(title, fontsize=11.5, fontweight="bold")

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=300, bbox_inches="tight")

    return fig


def plot_preprocessing_comparison(
    raw_2d: np.ndarray,
    processed_2d: np.ndarray,
    channel_name: str,
    pixel_size_x_um: float | None = None,
    scale_bar_um: float = 20.0,
    title: str | None = None,
    save_path: str | Path | None = None,
) -> Figure:
    """Show raw vs. background-subtracted 2D fluorescence channel side by side."""
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.4), constrained_layout=True)

    for ax, plane, subtitle in zip(
        axes,
        (raw_2d, processed_2d),
        (f"{channel_name} — Raw MIP", f"{channel_name} — Background Subtracted"),
        strict=True,
    ):
        ax.imshow(normalize_for_display(plane), cmap="gray")
        ax.set_title(subtitle, fontsize=10)
        ax.axis("off")
        add_scale_bar(ax, pixel_size_x_um=pixel_size_x_um, length_um=scale_bar_um)

    if title:
        fig.suptitle(title, fontsize=11.5, fontweight="bold")

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=300, bbox_inches="tight")

    return fig


def plot_threshold_comparison(
    plane_2d: np.ndarray,
    threshold_results: dict[str, tuple[np.ndarray, float]],
    pixel_size_x_um: float | None = None,
    scale_bar_um: float = 20.0,
    title: str = "Thresholding Algorithm Comparison",
    save_path: str | Path | None = None,
) -> Figure:
    """Overlay contours from candidate thresholding methods side by side on a fluorescence plane."""
    norm = normalize_for_display(plane_2d)
    n = len(threshold_results)
    fig, axes = plt.subplots(1, n, figsize=(3.8 * n, 4.0), constrained_layout=True)
    if n == 1:
        axes = [axes]

    for ax, (method, (mask, thr)) in zip(axes, threshold_results.items(), strict=True):
        area_pct = float(np.mean(mask > 0) * 100.0)
        boundaries = segmentation.find_boundaries(mask > 0, mode="outer")
        rgb = np.stack([norm, norm, norm], axis=-1)
        rgb[boundaries] = np.array([0.0, 0.95, 0.95], dtype=np.float32)

        ax.imshow(rgb)
        ax.set_title(f"{method.upper()}\nthr={thr:.2f} | area={area_pct:.1f}%", fontsize=9.5)
        ax.axis("off")
        add_scale_bar(ax, pixel_size_x_um=pixel_size_x_um, length_um=scale_bar_um)

    fig.suptitle(title, fontsize=11.5, fontweight="bold")

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=300, bbox_inches="tight")

    return fig


def plot_multichannel_segmentation_qc(
    channels_2d: dict[str, np.ndarray],
    masks_2d: dict[str, np.ndarray],
    pixel_size_x_um: float | None = None,
    scale_bar_um: float = 20.0,
    title: str | None = None,
    save_path: str | Path | None = None,
) -> Figure:
    """Render a multi-panel QC figure overlaying each channel's segmentation contours."""
    names = list(channels_2d.keys())
    n = len(names)
    fig, axes = plt.subplots(1, n, figsize=(4.0 * n, 4.2), constrained_layout=True)
    if n == 1:
        axes = [axes]

    for idx, (ax, name) in enumerate(zip(axes, names, strict=True)):
        plane = channels_2d[name]
        mask_or_labels = masks_2d[name]
        norm = normalize_for_display(plane)
        boundaries = segmentation.find_boundaries(mask_or_labels, mode="outer")

        rgb = np.stack([norm, norm, norm], axis=-1)
        color = np.array(DEFAULT_FLUOR_COLORS[idx % len(DEFAULT_FLUOR_COLORS)], dtype=np.float32)
        rgb[boundaries] = color

        area_pct = float(np.mean(mask_or_labels > 0) * 100.0)
        if mask_or_labels.dtype.kind in {"i", "u"} and int(mask_or_labels.max()) > 1:
            stat_label = f"n={int(mask_or_labels.max())} | {area_pct:.1f}%"
        else:
            stat_label = f"area={area_pct:.1f}%"

        ax.imshow(rgb)
        ax.set_title(f"{name}\n({stat_label})", fontsize=9.5)
        ax.axis("off")
        add_scale_bar(ax, pixel_size_x_um=pixel_size_x_um, length_um=scale_bar_um)

    if title:
        fig.suptitle(title, fontsize=12, fontweight="bold")

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=300, bbox_inches="tight")

    return fig
