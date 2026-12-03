"""Configuration loading, repository path resolution, and filename metadata parsing."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


def find_repo_root(start: Path | None = None) -> Path:
    """Locate the repository root by walking upwards until `pyproject.toml` is found."""
    current = (start or Path.cwd()).resolve()
    for candidate in (current, *current.parents):
        if (candidate / "pyproject.toml").is_file():
            return candidate
    raise FileNotFoundError(
        f"Could not find pyproject.toml starting from {current}. "
        "Run from inside the repository or pass repo_root explicitly."
    )


@dataclass(frozen=True)
class PipelinePaths:
    """Standardized input/output directories for a single pipeline."""

    repo_root: Path
    images_dir: Path
    output_dir: Path
    tables_dir: Path
    qc_dir: Path
    metadata_dir: Path
    masks_dir: Path

    def ensure_output_dirs(self) -> None:
        """Create standardized output subdirectories if they do not exist."""
        for directory in (
            self.output_dir,
            self.tables_dir,
            self.qc_dir,
            self.metadata_dir,
            self.masks_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class PipelineConfig:
    """Parsed configuration for a scientific image analysis pipeline."""

    pipeline_id: str
    title: str
    input_glob: str
    paths: PipelinePaths
    filename_pattern: str | None = None
    channels: dict[str, Any] = field(default_factory=dict)
    preprocess: dict[str, Any] = field(default_factory=dict)
    segmentation: dict[str, Any] = field(default_factory=dict)
    extraction: dict[str, Any] = field(default_factory=dict)
    qc: dict[str, Any] = field(default_factory=dict)
    raw: dict[str, Any] = field(default_factory=dict)

    def discover_inputs(self) -> list[Path]:
        """Return sorted input files matching `input_glob` inside `images_dir`."""
        return sorted(self.paths.images_dir.glob(self.input_glob))


def load_config(config_path: str | Path, repo_root: str | Path | None = None) -> PipelineConfig:
    """Load a pipeline `config.yaml` and resolve its standard repository paths."""
    cfg_path = Path(config_path).resolve()
    with cfg_path.open("r", encoding="utf-8") as fh:
        data: dict[str, Any] = yaml.safe_load(fh) or {}

    root = Path(repo_root).resolve() if repo_root else find_repo_root(cfg_path.parent)
    pipeline_id = str(data.get("pipeline_id") or cfg_path.parent.name)
    images_rel = data.get("input", {}).get("images_dir", "Images")
    input_glob = data.get("input", {}).get("glob", "*.czi")
    output_root_rel = data.get("output", {}).get("root_dir", "outputs")

    output_dir = root / output_root_rel / pipeline_id
    paths = PipelinePaths(
        repo_root=root,
        images_dir=(root / images_rel).resolve(),
        output_dir=output_dir,
        tables_dir=output_dir / "tables",
        qc_dir=output_dir / "qc",
        metadata_dir=output_dir / "metadata",
        masks_dir=output_dir / "masks",
    )

    return PipelineConfig(
        pipeline_id=pipeline_id,
        title=str(data.get("title", pipeline_id)),
        input_glob=str(input_glob),
        paths=paths,
        filename_pattern=data.get("input", {}).get("filename_pattern"),
        channels=dict(data.get("channels", {})),
        preprocess=dict(data.get("preprocess", {})),
        segmentation=dict(data.get("segmentation", {})),
        extraction=dict(data.get("extraction", {})),
        qc=dict(data.get("qc", {})),
        raw=data,
    )


def parse_filename_metadata(
    path: str | Path,
    pattern: str | None = None,
) -> dict[str, str]:
    """Extract structured experimental metadata from a filename using named regex groups.

    Example pattern for `Td012_7D_MCAO_L1_Peri.czi`:
        `(?P<animal_id>[^_]+)_(?P<timepoint>[^_]+)_(?P<model>[^_]+)_(?P<level>[^_]+)_(?P<region>[^_.]+)`
    """
    file_path = Path(path)
    meta: dict[str, str] = {"image_id": file_path.stem, "filename": file_path.name}
    if not pattern:
        return meta

    match = re.match(pattern, file_path.stem)
    if match:
        meta.update({k: v for k, v in match.groupdict().items() if v is not None})
    return meta
