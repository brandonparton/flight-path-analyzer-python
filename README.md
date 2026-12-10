# Flight Path Analyzer

**3.0 development candidate · Offline flight intelligence and machine learning**

Flight Path Analyzer turns recorded flight telemetry into an interactive trajectory, phase timeline, anomaly investigation and historical comparison. It accepts incomplete measurements and shows which observations support each result. Everything runs locally on a CPU. Its intended uses are post-flight research, education and simulator analysis.

![Interactive 3D trajectory, playback controls and seven inferred phases for a synthetic trainer flight](docs/screenshots/trajectory.png)

## Try the development branch

Python 3.11 or newer is required. Install in a virtual environment.

```bash
git clone --branch feature/flight-intelligence https://github.com/brandonparton/flight-path-analyzer-python.git
cd flight-path-analyzer-python
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
# macOS or Linux
# source .venv/bin/activate
python -m pip install -e ".[dev]"
```

For the original interactive viewer, run `flight-analyzer flight_data.json`. To build the research gallery, run the following command and open `work/gallery/flight-report.html`, `collection.html` or `evaluation.html` directly in your browser. The script prepares the data, trains the reference models and writes all three offline reports.

```bash
python scripts/prepare_demo.py work/gallery
```

## Research commands

| Goal | Example |
| --- | --- |
| Generate labeled telemetry | `flight-intel generate work/flight.json --seed 108 --profile trainer --events 8` |
| Inspect completeness, timing and range flags | `flight-intel validate work/flight.json` |
| Import a normalized archive | `flight-intel import work/flight.json work/flight.parquet` |
| Train and benchmark on disjoint synthetic flights | `flight-intel train work/study --config configs/experiment.json` |
| Re-score the saved model | `flight-intel evaluate work/study` |
| Analyze an individual flight | `flight-intel analyze work/flight.parquet --model work/study/model.joblib` |
| Inspect grouped events | `flight-intel detect work/flight.json --model work/study/model.joblib` |
| Export and open an interactive report | `flight-intel report work/flight.json work/report.html --model work/study/model.joblib --open` |
| Add a flight to local history | `flight-intel archive work/flight.json work/library --model work/study/model.joblib` |
| Find comparable flights | `flight-intel search work/library --route valley --aircraft-type trainer` |
| Visualize a selection | `flight-intel compare work/library --source synthetic --output work/comparison.html` |
| Explore a recorded benchmark | `flight-intel performance experiments/benchmark.json work/models.html` |
| Benchmark local storage | `python scripts/benchmark_storage.py --rows 100000 --output work/storage.json` |
| Benchmark a collection | `python scripts/benchmark_collection.py work/scale --flights 1000 --output work/scale.json` |

Use `--manifest` with `train` and `evaluate` to work with your own labeled whole-flight splits. HTML reports are portable. CSV exports include aligned source and inference columns. JSON includes provenance, settings, summary statistics, events and predictions. The rules-based viewer works before model training. [Labeled-flight walkthrough and model training](docs/models.md) · [Python library example](docs/architecture.md)

## Data and measurement semantics

| Input | Support |
| --- | --- |
| Original JSON array | The strict viewer takes nine required numeric channels. The research importer also accepts partial arrays. See [original contract](docs/legacy-viewer.md). |
| JSON envelope | A flight ID, source, metadata, records and optional labeled event intervals. |
| CSV | One flight per file. Use canonical units and an elapsed-seconds or offset-aware ISO timestamp column. |
| Parquet | Columnar input and normalized archives carrying source hashes, units, field provenance and annotations. |
| NOAA HDOB | A provider adapter converts a historical research bulletin to a local normalized archive. |

The original simulated example contains 17 rows over 23 minutes. The seeded generator adds two fictional aircraft profiles, three routes, variable durations, cruise heights, along-track winds and fuel-flow settings. It records the locations, magnitudes and durations of twelve types of injected telemetry disturbance. Positions, ground speed, airspeed, fuel mass and fuel percentage have separate meanings. Missing channels remain available for quality inspection. [Telemetry specification](docs/telemetry.md) · [Generator](docs/simulation.md) · [Sources, access and licenses](docs/research/data-sources.md)

A measured 20-observation NOAA bulletin exercised import, archive round-trip and partial-data inference. At its 30-second cadence it supplied no matched five-second forecast targets, and all phase estimates were unknown. The bulletin has no independent phase or anomaly labels. [Measured-data experiment](docs/research/external-validation.md)

## What the reports show

| Flight analysis | Historical and model analysis |
| --- | --- |
| ![Observed altitude, forecast interval, residual and synchronized airspeed](docs/screenshots/telemetry.png) | ![Historical flight distributions, efficiency, average profiles and similarity](docs/screenshots/collection.png) |
| ![Detector score, validation threshold and grouped events](docs/screenshots/anomalies.png) | ![Phase model comparison and confusion matrix](docs/screenshots/evaluation.png) |

Select a phase or scrub through the 3D trajectory, compare telemetry by phase, or jump from an event to its peak observation. The data view exposes quality flags, measurement correlations and model settings. Collection reports compare individual paths and phase time as well as like-for-like cohorts. The evaluation view draws its tables, precision–recall curves, ROC curves, confusion matrices and forecast residual distributions from the saved experiment. [Recorded walkthrough](docs/screenshots/walkthrough.gif) · [Detection curves](docs/screenshots/detection-curves.png) · [Historical methods](docs/history.md)

## Reference results

The reference experiment used **32 training, 12 validation and 18 held-out synthetic flights**. The splits contain 20,958 observations in total. Ten test flights used a route absent from training. The test set contains 42 injected events across 7.93 flight hours.

| Question | Held-out result | Baseline or limitation |
| --- | --- | --- |
| Which phase is active? | Random forest macro-F1 **0.986** | Rules 0.735; logistic regression 0.970. |
| Which events were detected? | Phase-conditioned Z-score found **28/42** events, average precision **0.525** | Isolation Forest found 9/42. The selected detector raised 29 false events and missed all four pitch excursions. |
| What is altitude five seconds later? | Ridge MAE **5.85 ft** | Persistence 46.75 ft. |
| What is fuel flow five seconds later? | Persistence MAE **5.76 kg/h** | Ridge 6.95 kg/h. The selected baseline is used in the report. |

The simulator controls both flight dynamics and labels. Its classification accuracy does not establish reliability on measured aircraft data. A detector score describes unusual telemetry relative to a learned reference. Operational fault diagnosis and real-time flight control are outside the evaluated scope. [Technical research report](docs/models.md) · [Model card](MODEL_CARD.md) · [Machine-readable evidence](experiments/benchmark.json)

On the same frozen split, ridge altitude MAE increased from 5.85 ft at five seconds to 116.45 ft at 60 seconds. Persistence remained the most accurate fuel-flow method by MAE at all four tested horizons. This follow-up measures sensitivity to horizon on previously examined flights. [Four-horizon study](experiments/horizons.json)

On the documented Windows CPU environment, median import of a 100,000-row three-column throughput fixture took **160 ms from CSV** and **8.6 ms from Parquet**, across five reads with OS caching permitted. The Parquet file occupied 2.09 MB and CSV 4.25 MB. These timings include reading, hashing, normalization and quality checks. [Benchmark settings and individual timings](experiments/storage.json)

A separate collection benchmark archived **1,000 synthetic flights and 140,580 observations**. It retrieved 167 matching flights in a median 6.56 ms and found the three named flight records in 0.46 ms. The full library occupied 35.24 MB. The archive benchmark used generator phase labels and excluded model inference. [Collection benchmark and query plan](experiments/collection.json)

## Architecture

```mermaid
flowchart LR
    A[Local files or simulator] --> B[Ingestion and unit normalization]
    B --> C[Single-flight frame and quality metadata]
    C --> D[Trailing features]
    D --> E[Phase, anomaly and forecast inference]
    E --> F[Plotly reports and exports]
    C --> G[Parquet archive and SQLite catalog]
    G --> H[Historical comparisons and clustering]
```

```mermaid
flowchart LR
    F[Whole flights] --> T[Clean training split]
    F --> V[Validation split]
    F --> H[Held-out split]
    T --> M[Fit transforms and estimators]
    M --> C[Calibrate and select on validation]
    V --> C
    C --> B[Persist model and settings]
    B --> E[Evaluate baseline and learned predictions]
    H --> E
```

Python, NumPy and pandas handle telemetry, PyArrow writes Parquet, SQLite indexes collections, scikit-learn fits CPU models, joblib stores trusted model bundles and Plotly renders the views. Tests, Ruff, mypy and package builds run in GitHub Actions. The legacy entry point uses its original plotting architecture. [Architecture and development guide](docs/architecture.md)

## Development and review

```bash
python -m pytest -q --cov=flight_analyzer
ruff check src tests scripts
ruff format --check src tests scripts
mypy src/flight_analyzer
python -m build
```

The next research priorities are independent event labels, better attitude-event sensitivity, aircraft-specific false-alarm calibration and longer forecast horizons. [Roadmap](ROADMAP.md) · [Review decisions](REVIEW.md) · [Overnight handoff](OVERNIGHT_REPORT.md) · [Development log](DEVELOPMENT_LOG.md) · [Changelog](CHANGELOG.md) · [MIT license](LICENSE)
