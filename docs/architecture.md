# Architecture and contributor guide

## Runtime

```mermaid
flowchart LR
    JSON[JSON / CSV / XLSX / Parquet] --> L[telemetry.load_flight]
    NOAA[NOAA HDOB adapter] --> F[Flight]
    L --> F
    F --> X[features.flight_features]
    X --> M[models.analyze]
    F --> S[history.summarize_flight]
    M --> S
    M --> R[reporting.analyze_flight]
    S --> R
    R --> UI[Standalone HTML / CSV / JSON]
    S --> DB[SQLite catalog]
    F --> PQ[Immutable Parquet archive]
    DB --> C[Within-cohort comparisons]
    PQ --> C
```

The original `flight-analyzer` command still loads the strict nine-field JSON format through `loader.py` and `validator.py`. Its two Plotly figure builders are reusable, and the CLI can write standalone files with `--html-dir`. The research command `flight-intel` accepts partial measurements. Both commands install from the original package, `flight-path-analyzer`.

## Ingestion and processing

A `Flight` carries one ordered frame, identifier, source, units, metadata, field provenance, quality counts and optional source annotations. Ingestion checks the clock before deriving differences or aligning channels. A missing airspeed channel remains missing even when positions are available. Source byte digests survive normalized archive round trips. Resampling, synchronization and smoothing are explicit views. Archive writes preserve raw measurements. The per-flight summary reports the time supporting a distance or fuel estimate. [Telemetry contract](telemetry.md) · [Collection semantics](history.md)

## Training, inference and evaluation

```mermaid
flowchart TD
    S[Seeded scenarios or labeled manifest] --> Split[Split by whole flight]
    Split --> Train[Normal training flights]
    Split --> Val[Validation flights]
    Split --> Test[Held-out test flights]
    Train --> Fit[Causal features, phase classifier and reference models]
    Fit --> Sel[Select detector and forecast methods]
    Val --> Sel
    Sel --> Bundle[Versioned local model bundle]
    Bundle --> Eval[Metrics, grouped events and curves]
    Test --> Eval
```

`features.py` computes elapsed-time derivatives and trailing windows for one flight at a time. It treats heading as circular. `models.py` stores training medians, phase-conditioned references, fitted estimators, forecast interval widths and validation thresholds. An inference row carries a score, flag, phase and target-aligned forecasts. `evaluation.py` runs every candidate and records numerical outputs for the performance views. Source labels are available for scoring through a separate structure. [Experiment methodology](models.md)

## Local library workflow

```python
from pathlib import Path
from flight_analyzer.models import load_model
from flight_analyzer.reporting import analyze_flight, export_report
from flight_analyzer.telemetry import load_flight, save_parquet

flight = load_flight(Path("work/flight.json"))
save_parquet(flight, Path("work/flight.parquet"))
model = load_model(Path("work/study/model.joblib"))
report, inference = analyze_flight(flight, model)
export_report(flight, report, inference, Path("work/report.html"))
```

For new channels, define an explicit unit and supported conversions before using them in features or reports. Add a fixture covering absent or incomplete observations. New models should reuse the same per-flight feature calculations for training and inference. Register the baseline, validation selection method, horizon and measurement availability in the experiment record. Trigger the gallery only after the actual exports work.

## Engineering checks

```bash
python -m pip install -e ".[dev]"
ruff check src tests scripts
ruff format --check src tests scripts
mypy src/flight_analyzer
python -m pytest -q --cov=flight_analyzer --cov-report=term-missing
python -m build
```

CI runs on Linux with Python 3.11 and 3.14. It installs the built wheel outside the checkout, runs both entry points, checks report assets and enforces 85% coverage for ingestion, simulation, features, models and history. The interactive browser capture is a separate reproducible local check. [Workflow](../.github/workflows/quality.yml)

## Regenerate the gallery

```bash
python scripts/prepare_demo.py work/gallery
python -m pip install playwright pillow
python -m playwright install chromium
python scripts/capture_gallery.py work/gallery docs/screenshots
```

Pass `--experiment work/study` to reuse a locally trained bundle. Use `--channel chrome` or `--channel msedge` to capture with an installed Chromium browser. The gallery renders local files, blocks HTTP/S requests, checks playback and filters, selects a detected event and captures the actual report views. Generated HTML includes Plotly inline and can be opened directly from disk.

### Excel worksheets

Use `flight-intel import recording.xlsx recording.parquet --sheet Flight1 --source measured`. Each sheet contains one flight with canonical column headers. Multi-sheet files require a sheet name. Supply elapsed seconds or ISO timestamps with UTC offsets. Save spreadsheet formulas as recorded values before importing. The archive records the worksheet name and SHA-256 of the entire source workbook.
