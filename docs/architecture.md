# Architecture and contributor guide

## Runtime

```mermaid
flowchart LR
    JSON[JSON / CSV / XLSX / Parquet] --> L[telemetry.load_flight]
    NOAA[NOAA / Cessna / ALFA adapters] --> F[Flight]
    L --> F
    F --> X[features.flight_features]
    X --> M[models.analyze]
    F --> S[history.summarize_flight]
    M --> S
    M --> R[reporting.analyze_flight]
    S --> R
    R --> UI[Standalone HTML / PDF / CSV / JSON]
    TK[Native flight library] --> R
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

CI runs on Linux with Python 3.11 and 3.14. It installs the built wheel outside the checkout, runs both entry points, checks report assets and enforces 85% aggregate coverage across ingestion, simulation, modeling, fuel, trajectory, fleet and independent-source analytical logic. The interactive browser capture is a separate reproducible local check. [Workflow](../.github/workflows/quality.yml)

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


### Desktop, dashboards and export

`flight-intel desktop work/library` opens a native Tk collection browser. Import one or more source files, choose a trusted local model and double-click a flight to inspect it. Compare a selection to overlay flights. Selecting one flight uses the visible collection as candidate peers for its baseline. The historical view applies its documented aircraft, route, source and measurement constraints. The phase selector restricts comparisons to supported intervals assigned to that phase. A report opened from the desktop gets a distinct path beneath the library's reports directory. The benchmark chooser opens a recorded model evaluation.

The flight report shares one phase selection across trajectory, summary, telemetry, detector and event views. Its time-window fields and plot zoom carry between telemetry and anomaly charts. Selecting a telemetry observation sets the playback position. The expected trajectory uses two previous measured fixes and constant spherical ground track and speed. The aligned altitude forecast comes from the model. Data gaps, invalid fixes and horizons without matching clock times leave the corresponding estimates unavailable. Historical baselines use other recordings and report contributor counts at each progress point.

For printable flight, fleet or performance reports, install the browser extra and a local Chromium. Use the same report command with a `.pdf` destination. Printing renders actual Plotly figures, telemetry statistics, phase fuel figures, event details, source quality and model settings offline. The JSON and CSV exports preserve numerical precision for further analysis.

```bash
python -m pip install -e ".[browser]"
python -m playwright install chromium
flight-intel report work/gallery/example.json work/flight.pdf --model work/study/model.joblib
flight-intel performance experiments/benchmark.json work/evaluation.pdf
flight-intel benchmark work/gallery/example.json --model work/study/model.joblib --output work/timing.json
```

## Independent studies and review

A recording can move from raw bytes to a reference-labeled training dataset through `annotations.py` and `review_cohort.py`. The former binds observations, clocks and review decisions. The latter reserves whole parent missions before inspection and materializes a training manifest only after verifying the completed archives. The standalone browser editor and Tk recording picker use the same CLI and validation functions. [Interval contract](annotations.md) · [Cohort protocol](review-cohorts.md)

`measured_forecasts.py` aligns measured origin–target pairs by cadence and evaluates coverage with whole field dates withheld from recalibration. `phase_transfer_study.py` fits experimental forests using only synthetic training observations. `measured_fuel.py` reads recorder units and compares indicated flow and tank channels on matched intervals. `interval_fuel.py` independently fits and evaluates interval fuel mass from recorded transport-aircraft fuel-on-board differences. [Forecasts](research/measured-forecasts.md) · [Phase transfer](research/measured-phases.md) · [Fuel studies](research/measured-fuel.md)
