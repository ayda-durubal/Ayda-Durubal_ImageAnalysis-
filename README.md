# Ayda Durubal — Image Analysis Pipelines

Reproducible Python + Quarto repository for multichannel confocal microscopy analysis (Zeiss `.czi`, `.ome.tif`) and scientific data extraction, designed to be developed and rendered in **Positron**.

## Repository Structure

```text
Ayda-Durubal_ImageAnalysis/
├── _quarto.yml                 # Quarto website config (freeze: auto, code-fold: true)
├── index.qmd                   # Catalog landing page
├── pyproject.toml              # Python environment & local `durubal` package (managed with uv)
├── .gitignore                  # Excludes Images/, raw data, .venv/, _site/, heavy masks
│
├── Images/                     # Raw confocal microscopy files (READ-ONLY, not tracked in Git)
├── data/raw/                   # Optional non-image raw scientific data (READ-ONLY)
│
├── src/durubal/                # Reusable Python package
│   ├── config.py               # YAML config loader, repo paths, filename metadata parser
│   ├── io.py                   # Calibrated CZYX loader (.czi via bioio-czi, .tif via tifffile)
│   ├── preprocess.py           # Z-projections, background subtraction, visualization scaling
│   ├── segmentation.py         # Thresholding, morphological cleanup, instance labeling
│   ├── extract.py              # Physical-unit feature extraction + Parquet/CSV export
│   ├── qc.py                   # Colorblind-safe multichannel panels, overlays, µm scale bars
│   └── provenance.py           # run_metadata.json & column_dictionary.json data contract
│
├── pipelines/
│   └── _template/              # Copy this folder to start any new exercise
│       ├── config.yaml
│       └── index.qmd
│
├── outputs/                    # Generated tables, QC figures, and provenance metadata
└── tests/                      # Unit tests on synthetic multichannel arrays
```

## Quick Start (Positron + Python)

### Option A: With `uv` (recommended if installed)
```powershell
uv sync
uv run pytest
quarto preview
```

### Option B: With standard Python `venv` + `pip`
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pytest
quarto preview
```

Positron automatically detects `.venv/` as the workspace Python interpreter.

## Adding a New Pipeline

1. Copy `pipelines/_template/` to `pipelines/01_<pipeline_name>/`.
2. Update `config.yaml` with the target input pattern, channel names, and processing parameters.
3. Implement any reusable logic in `src/durubal/` and keep `index.qmd` focused on scientific context, execution, and visual QC.
4. Register the new pipeline in `_quarto.yml` and `index.qmd`.
