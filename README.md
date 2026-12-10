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

For the desktop flight library, run `flight-intel desktop work/library`. Import recordings, choose a trusted model and open an individual or historical report. Select one flight and **Compare phase models** to inspect candidate disagreements alongside measured signals. **Annotate recording** starts an independent review from a source file. Install `python -m pip install -e ".[browser]"` and run `python -m playwright install chromium` for offline PDF rendering.

For the original interactive viewer, run `flight-analyzer flight_data.json`. To build the research gallery, run the following command and open `work/gallery/flight-report.html`, `collection.html` or `evaluation.html` directly in your browser. The script prepares the data, trains the reference models and writes all three offline reports.

```bash
python scripts/prepare_demo.py work/gallery
```

## Research commands

| Goal | Example |
| --- | --- |
| Open the native collection browser | `flight-intel desktop work/library --model work/study/model.joblib` |
| Generate labeled telemetry | `flight-intel generate work/flight.json --seed 108 --profile trainer --events 8` |
| Inspect completeness, timing and range flags | `flight-intel validate work/flight.json` |
| Import a normalized archive | `flight-intel import work/flight.json work/flight.parquet` |
| Import a native Garmin fuel log | `flight-intel import-garmin recorder.csv work/log.parquet --source measured` |
| Estimate interval fuel from aircraft type and elapsed time | `flight-intel estimate-fuel --cache work/fuel-research --aircraft-type A320 --elapsed-min 60 --horizon-min 10` |
| Reserve an evaluation cohort by parent mission | `flight-intel review reserve candidates.json reservation.json --seed 710 --validation-parents 2 --test-parents 2` |
| Annotate a recording offline | `flight-intel review start work/flight.json work/review.html --reviewer A --parent sortie-001 --open` |
| Compare two independent reviews | `flight-intel review compare work/flight.json a.json b.json --output agreement.json` |
| Reconcile reviewer differences | `flight-intel review reconcile work/flight.json a.json b.json work/decision.html --reviewer C --open` |
| Train and benchmark on disjoint synthetic flights | `flight-intel train work/study --config configs/experiment.json` |
| Re-score the saved model | `flight-intel evaluate work/study` |
| Analyze an individual flight | `flight-intel analyze work/flight.parquet --model work/study/model.joblib` |
| Compare phase candidates on your recording | `flight-intel compare-phases work/flight.parquet work/phase-comparison.html --model work/study/model.joblib` |
| Inspect grouped events | `flight-intel detect work/flight.json --model work/study/model.joblib` |
| Evaluate a phase-aware rolling detector | `python scripts/benchmark_rolling.py work/study --output work/rolling.json` |
| Inspect locally standardized events | `flight-intel detect work/flight.json --model work/study/model.joblib --rolling-calibration work/rolling.json` |
| Export and open an interactive report | `flight-intel report work/flight.json work/report.html --model work/study/model.joblib --open` |
| Add a flight to local history | `flight-intel archive work/flight.json work/library --model work/study/model.joblib` |
| Find comparable flights | `flight-intel search work/library --route valley --aircraft-type trainer` |
| Visualize a selection | `flight-intel compare work/library --source synthetic --output work/comparison.html` |
| Explore a recorded benchmark | `flight-intel performance experiments/benchmark.json work/models.html` |
| Export a printable analysis | `flight-intel report work/flight.json work/report.pdf --model work/study/model.joblib` |
| Compare a flight with matched peers | `flight-intel compare work/library --baseline FLIGHT_ID --output work/peers.html` |
| Measure your own file | `flight-intel benchmark work/flight.json --repeat 5 --model work/study/model.joblib` |
| Benchmark local storage | `python scripts/benchmark_storage.py --rows 100000 --output work/storage.json` |
| Compare the same phase across recordings | `flight-intel compare work/library --phase climb --output work/climbs.html` |
| Benchmark a collection | `python scripts/benchmark_collection.py work/scale --flights 1000 --output work/scale.json` |

![Native flight library showing eight synthetic recordings](docs/screenshots/desktop.png)

Use `--manifest` with `train` and `evaluate` to work with your own labeled whole-flight splits. HTML reports are portable. CSV exports include aligned source and inference columns. JSON includes provenance, settings, summary statistics, events and predictions. The rules-based viewer works before model training. [Labeled-flight walkthrough and model training](docs/models.md) · [Python library example](docs/architecture.md)

### Independent reference labels

Choose **Annotate recording** in the desktop library or use the review commands above. Each analyst receives an offline editor with the observed channels. Reviewers mark phase, event coverage, uncertainty and evidence independently. A designated analyst reconciles their differences. A complete adjudicated review exports to Parquet and can enter a mission-reserved training manifest. This capture shows scripted annotations on a seeded synthetic recording. [Review and cohort guide](docs/annotations.md)

![Working offline editor with synchronized altitude and airspeed, selected intervals and the review ledger](docs/screenshots/reference-review.png)

## Data and measurement semantics

| Input | Support |
| --- | --- |
| Original JSON array | The strict viewer takes nine required numeric channels. The research importer also accepts partial arrays. See [original contract](docs/legacy-viewer.md). |
| JSON envelope | A flight ID, source, metadata, records and optional labeled event intervals. |
| CSV | One flight per file. Use canonical units and an elapsed-seconds or offset-aware ISO timestamp column. |
| Excel (.xlsx) | One flight per worksheet. Choose a named worksheet with `--sheet` when the workbook contains several. |
| Parquet | Columnar input and normalized archives carrying source hashes, units, field provenance and annotations. |
| Garmin fuel log | Native recorder CSV with date/time/UTC offset, a units row and fuel flow or tank channels. Reports integrate recorder gallons and show the time covered by each instrument. |
| NOAA HDOB | A provider adapter converts a historical research bulletin to a local normalized archive. |

The original simulated example contains 17 rows over 23 minutes. The seeded generator adds two fictional aircraft profiles, three routes, variable durations, cruise heights, along-track winds and fuel-flow settings. It records the locations, magnitudes and durations of twelve types of injected telemetry disturbance. Positions, ground speed, airspeed, fuel mass and fuel percentage have separate meanings. Missing channels remain available for quality inspection. [Telemetry specification](docs/telemetry.md) · [Generator](docs/simulation.md) · [Sources, access and licenses](docs/research/data-sources.md)

Measured benchmarks use an independently phase-labeled Cessna flight and 46 Carnegie Mellon ALFA UAV sequences with known fault or control status. An additional NOAA hurricane-reconnaissance bulletin exercises sparse instruments. Acquisition scripts verify source checksums and preserve attribution. [Independent measured evaluation](docs/research/independent-transfer.md) · [NOAA import](docs/research/external-validation.md)

## What the reports show

| Flight analysis | Historical and model analysis |
| --- | --- |
| ![Observed altitude, forecast interval, residual and synchronized airspeed](docs/screenshots/telemetry.png) | ![Historical flight distributions, efficiency, average profiles and similarity](docs/screenshots/collection.png) |
| ![Detector score, validation threshold and grouped events](docs/screenshots/anomalies.png) | ![Phase model comparison and confusion matrix](docs/screenshots/evaluation.png) |

Select a phase or scrub through the 3D trajectory, compare telemetry by phase, or jump from an event to its peak observation. The data view exposes quality flags, measurement correlations and model settings. Collection reports compare individual paths and phase time as well as like-for-like cohorts. The evaluation view draws its tables, precision–recall curves, ROC curves, confusion matrices and forecast residual distributions from the saved experiment. [Recorded walkthrough](docs/screenshots/walkthrough.gif) · [Detection curves](docs/screenshots/detection-curves.png) · [Historical methods](docs/history.md)

## Reference results

The synthetic reference run used 32 training flights, 12 validation flights and 18 fresh held-out flights. The 6,146 test observations span 8.51 hours and 42 injected events. Every split uses complete flight identifiers.

| Research question | Synthetic holdout | Independent measured evidence |
| --- | --- | --- |
| Which phase is active? | Random forest macro-F1 **0.996**, rules **0.728** | On 3,060 comparable observations from one Cessna 172S, rules achieved **0.464** macro-F1 and the forest **0.241**. |
| Which events were detected? | Phase-conditioned Z-score found **27/42**, with **2.58 false events/hour**. It missed all four sensor drifts. | On ALFA, the frozen detector flagged **93.7% of normal observations**. Nineteen of 36 fault sequences had a newly starting alert after onset. |
| What is altitude five seconds later? | Tree MAE **5.12 ft**, persistence **45.38 ft** | On the Cessna, altitude AGL MAE was **13.75 ft**, persistence **18.02 ft**. The nominal 90% interval covered **57.9%**. |
| Which other channels can be forecast? | Separate five-second forecasts for airspeed, ground speed, vertical speed, pitch and fuel flow. Fuel-flow MAE was **5.53 kg/h**, persistence **5.60 kg/h**. | Channel availability and instrumentation determine which forecasts can be evaluated. |

Measured transfer results identify substantial limits on operational interpretation. The report records training provenance and flags differences from the incoming data source. [Technical research report](docs/models.md) · [Model card](MODEL_CARD.md) · [Synthetic experiment](experiments/benchmark.json) · [Measured experiment](experiments/external-transfer.json)

![Measured Cessna and ALFA model transfer experiment](docs/research/external-transfer.png)

The forecast sensitivity study compares five candidates for each of six targets at 5, 15, 30 and 60 seconds on common available origin–target pairs. Median end-to-end inference in the reference benchmark took 63.7 ms per held-out flight. [Four-horizon study](experiments/horizons.json)

On the documented Windows CPU environment, median import of a 100,000-row three-column throughput fixture took **160 ms from CSV** and **8.6 ms from Parquet**, across five reads with OS caching permitted. The Parquet file occupied 2.09 MB and CSV 4.25 MB. These timings include reading, hashing, normalization and quality checks. [Benchmark settings and individual timings](experiments/storage.json)

A full-inference benchmark generated, scored and archived **1,000 synthetic flights (526,830 observations)** and ran fleet queries, clustering and a 166-peer comparison in **126.76 seconds**, with a **273.78 MB** peak process working set. Historical comparisons preserve measurement provenance and separate aircraft, route and altitude conventions. The collection supports K-means, Ward and DBSCAN comparisons, distributions, calendar trends, correlation and coverage. [Timed workload](experiments/history_inference.json) · [Fleet methods and screenshots](docs/history.md)

## Follow-up studies on measured flights

Requiring half a second of continuous excess on the ALFA UAV clips reduced the phase z-score detector’s control alarms from 11 to 1 over 9.2 minutes of controls. It also reduced the number of fault clips with a new post-onset alarm from **20/36 to 0/36**. Simple confirmation would hide these labeled events. [Measured alert study](docs/research/alfa-confirmation.md)

On one Cirrus SR22T flight, integrated engine flow was **14.46 recorder gallons** and the signed decrease across both tank gauges was **12.43 gallons** over 4,219 shared seconds. Gauge resolution, instrument calibration and gallon convention limit the interpretation. In a separate transport-aircraft study, the expected-fuel model achieved **112.61 kg MAE** on 20,034 held-out intervals from 2,703 flights. The aircraft-specific historical baseline had **127.31 kg MAE**. These targets are provider-derived ACARS fuel-mass differences. [Measured fuel study](docs/research/measured-fuel.md)

On one previously examined Cessna flight, an experimental motion-feature forest recognized **77.97%** of the 3,060 comparable phase labels. The existing forest recognized **28.17%** and the rules **64.44%**. Only **21 of the motion forest’s 214 proposed transitions** matched a labeled transition. Compare five candidate timelines with the recorded signals in the offline HTML view, or use a `.csv` destination for sample-level analysis. [Missing-channel study](docs/research/measured-phases.md) · [Working comparison on the measured Cirrus flight](docs/screenshots/phase-model-comparison.png)

At a five-second horizon, altitude MAE on the Cirrus was **11.98 ft**, compared with **21.68 ft** using persistence. The nominal 90% interval covered **67.2%** of observations. On ALFA UAV dates, calibrating interval width using controls from the other dates raised observed coverage from **63.6% to 88.3%** and widened the interval from **20.07 to 49.09 ft**. [Measured forecast study](docs/research/measured-forecasts.md)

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

At the verified implementation checkpoint, Ubuntu Python 3.11 and 3.14 each passed 401 tests and the expanded core measured 98% statement coverage. [Verified matrix run](https://github.com/brandonparton/flight-path-analyzer-python/actions/runs/48567418879)

The next research priorities are recording-day validation on additional airframes, independent human annotations, attitude and drift sensitivity, and interval calibration on measured flights. [Roadmap](ROADMAP.md) · [Review decisions](REVIEW.md) · [Overnight handoff](OVERNIGHT_REPORT.md) · [Development log](DEVELOPMENT_LOG.md) · [Changelog](CHANGELOG.md) · [MIT license](LICENSE)
