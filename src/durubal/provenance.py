"""Provenance & data-contract metadata writers for downstream statistical reproducibility."""

from __future__ import annotations

import importlib.metadata
import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

TRACKED_PACKAGES = (
    "durubal-image-analysis",
    "bioio",
    "bioio-czi",
    "numpy",
    "scipy",
    "scikit-image",
    "pandas",
    "pyarrow",
    "tifffile",
)


def _git_commit_hash(repo_root: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout.strip()
    except Exception:
        return None


def _installed_versions() -> dict[str, str]:
    versions: dict[str, str] = {}
    for pkg in TRACKED_PACKAGES:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            continue
    return versions


def write_run_metadata(
    metadata_dir: str | Path,
    pipeline_id: str,
    config_dict: dict[str, Any],
    input_files: list[Path],
    repo_root: Path,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Write `run_metadata.json` capturing exact parameters, input inventory, and environment."""
    out_dir = Path(metadata_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "run_metadata.json"

    payload: dict[str, Any] = {
        "pipeline_id": pipeline_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_commit_hash(repo_root),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "package_versions": _installed_versions(),
        "config": config_dict,
        "inputs": [
            {
                "filename": p.name,
                "size_bytes": p.stat().st_size if p.exists() else None,
            }
            for p in input_files
        ],
    }
    if extra:
        payload["extra"] = extra

    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return out_path


def write_column_dictionary(
    metadata_dir: str | Path,
    columns: dict[str, dict[str, str]],
) -> Path:
    """Write `column_dictionary.json` documenting column units and definitions for Repo 2."""
    out_dir = Path(metadata_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "column_dictionary.json"
    out_path.write_text(json.dumps(columns, indent=2, ensure_ascii=False), encoding="utf-8")
    return out_path
