# Flight Path Analyzer 3.0 development report

## Executive summary

The original public Flight Path Analyzer repository now contains an offline research application with a native flight library, telemetry ingestion, phase and anomaly models, forecasts, historical comparisons and reproducible reports. The original viewer and its history are preserved. The development version is `3.0.0.dev0`. [Development branch](https://github.com/brandonparton/flight-path-analyzer-python/tree/feature/flight-intelligence) · [Draft PR #12](https://github.com/brandonparton/flight-path-analyzer-python/pull/12)

Measured data materially changed the interpretation of the synthetic benchmark. On an expert-labeled Cessna flight, phase rules outperformed the synthetic-trained forest. On measured UAV clips, the synthetic detector exceeded its threshold through most normal observations. Holding out an entire collection date while calibrating on controls from other dates reduced false positives, but the false-alarm rate still limits use to exploratory research. [Measured results and protocol](docs/research/independent-transfer.md)

## Run the product

```bash
python -m pip install -e ".[dev,browser]"
python -m playwright install chromium
python scripts/prepare_demo.py work/gallery
flight-intel desktop work/gallery/library --model work/gallery/experiment/model.joblib
flight-intel report work/gallery/example.json work/gallery/flight.pdf --model work/gallery/experiment/model.joblib
```

The session checkout has prepared HTML, CSV, JSON and PDF files under `work/full-product/` and its trusted model under `.runs/full-product/`. These generated files stay local. Screenshots in Git come from running software. The legacy entry point remains `flight-analyzer flight_data.json`.

## Milestones

| Milestone | Implemented and verified |
| --- | --- |
| 1 · Foundation | Reviewed repository identity, architecture, dependencies, data, history and license. Ran both original plots and 130 original tests. Added normalized JSON, CSV, Excel and Parquet ingestion, UTC normalization, field provenance, immutable storage, validation and optional processing views. |
| 2 · Flight analytics | Two fictional aircraft profiles, three routes, seed-controlled dynamics, independent climb/descent controls, twelve injection categories, causal features, curvature and seven phase labels. Compared rules, linear and tree classifiers on disjoint flights. |
| 3 · Anomaly detection | Statistical and ML detector comparisons, grouped events, phase-aware thresholds, profile calibration, peak explanations, rolling baselines and an experiment with forecast residuals. Verified synthetic and measured performance, missing coverage and the distinction between overlap and a new alarm. |
| 4 · Predictive and fuel analytics | Six forecast channels, empirical intervals and residuals, spherical constant-track projections, supported fuel depletion, flow, fuel by phase, efficiency and simulated remaining mass. Compared candidates at four horizons. |
| 5 · Historical analytics | Search, speed/altitude distributions, matched route and aircraft comparisons, quality, correlations, UTC trends, phase comparisons, leave-one-flight-out references, K-means, Ward and DBSCAN. Timed the model-scored workflow on 1,000 heterogeneous recordings. |
| 6 · Analyst interface | Native Tk library, legacy viewer, phase-linked trajectory and telemetry, playback, shared time windows, event navigation and model/fleet dashboards. Exercised actual widgets and browser plots and printed flight, fleet and model reports. |
| 7 · Engineering and handoff | Automated unit, integration, browser and desktop checks, CI, wheel installation, model card, technical paper, experiment manifests, screenshots, walkthrough and maintainer decisions. |

## Executed model studies

The reference split contains **32 training flights (11,233 rows)**, **12 validation flights (3,919 rows)** and **18 independent synthetic test flights (6,146 rows)**. Clean training flights supply dynamics and phase targets. Validation determines cutoffs, confirmation, forecast selection and intervals. Test flights use different seeds. The run records IDs, configuration, software versions and model digest. [Research report](docs/models.md) · [Selection protocol](docs/model-selection.md) · [Synthetic benchmark](experiments/benchmark.json)

| Task | Executed result | Interpretation |
| --- | --- | --- |
| Phase classification | Forest accuracy **0.9964**, macro-F1 **0.9961**. Rules macro-F1 **0.7278**. | Five-second confirmation improved transition precision from 0.922 to 0.973 and lowered macro-F1 to 0.963. Validation selected immediate output. |
| Anomaly detection | Phase z-score found **27/42** injections over **8.51 hours**, with **22 false events (2.58/h)**. Point precision **0.808**, recall **0.360**, average precision **0.634**. | A pooled cutoff found 30 events with 28 false events. The selected detector found 1/4 pitch excursions and 0/4 sensor drifts. |
| Five-second forecasts | MAE was **5.12 ft** altitude, **1.02 kt** airspeed, **1.04 kt** ground speed, **54.81 ft/min** vertical speed, **0.517°** pitch and **5.53 kg/h** fuel flow. | Persistence MAEs were 45.38 ft, 1.61 kt, 1.61 kt, 67.90 ft/min, 0.593° and 5.60 kg/h. Independent decision trees won validation at five seconds. Fuel improvement was small. |
| Rolling statistical baseline | On a separate mixed holdout it found 22/42 events versus 30/42 for the phase z-score. In the targeted 16-flight challenge it produced new alarms for 8/16 drifts and 5/16 pitch excursions versus 7/16 and 2/16. | The rolling score needs contiguous historical observations within a phase. Coverage, false alarms and detection latency accompany each result. [Rolling study](docs/rolling-detector.md) |
| Residual fusion | On 18 additional synthetic flights, the default detector found 29/42 events. Adding forecast residuals found 21/42. | Fusion also increased false alarms from 3.22 to 3.93/hour. Retained the simpler default. |
| Measured Cessna | On **3,060** comparable rows of **3,781**, forest accuracy **28.2%**, rules **64.4%**. Altitude AGL MAE **13.75 ft**, persistence **18.02 ft**. | One recording. The broader en-route label has no exact crosswalk. The nominal 90% altitude interval covered **57.9%**. |
| Measured UAV | On **46 ALFA sequences** (36 fault, 10 control), the selected detector flagged **93.7%** of normal observations. **19/36** faults had a newly starting post-onset alarm. | A secondary leave-one-field-date-out study reduced control-only FPR from 95.36% to 1.05% and found 20/36 post-onset alarms. The remaining 71.7 control alarm starts/hour uses only 9 min 12 s of controls. |

Saved-model evaluation reproduced classification, anomaly, forecast and subgroup results exactly. Independent training reproduced the reference model bytes in the recorded environment. Reference training/calibration took 7.32 seconds, test evaluation 4.75 seconds and median inference 63.7 ms per held-out flight. [Horizon study](experiments/horizons.json) · [Residual study](experiments/residual-fusion.json) · [Measured calibration](experiments/external-calibration.json)

## Data engineering and performance

The importer retains source digests, fields, provenance, units, quality flags and annotations. Ground speed and airspeed remain separate. Immutable Parquet holds normalized observations. SQLite indexes metadata and summaries. Time-weighted comparisons preserve measurement provenance and matched cohorts. Historical references exclude the selected flight. Fuel mass, percentage and integrated flow have different coverage requirements. [Telemetry contract](docs/telemetry.md) · [Sources and licenses](docs/research/data-sources.md) · [Fleet methods](docs/history.md)

The final full-inference workload completed in **126.76 seconds**, with a **273.78 MB** peak process working set. It spent 68.31 seconds on model inference and 43.00 seconds on summaries and archival. It compared 1,000 cruise recordings in 42 matched metric groups in 0.18 seconds. The workload scores and archives **526,830 observations across 1,000 synthetic flights**, including 333 with gaps and 500 with explicit synthetic UTC. It records peak process memory and separate generation, inference, archive and comparison timings. Flights span roughly 20 minutes to four hours. An earlier 100,000-row throughput fixture imported in median 160 ms from CSV and 8.6 ms from Parquet with OS caching permitted. [Full workload](experiments/history_inference.json) · [Storage timings](experiments/storage.json)

## Quality and visual evidence

The earlier candidate passed 265 tests on Ubuntu Python 3.11 and 3.14. The final local Windows suite passed **315 tests** with two file-symlink privilege skips and zero failures. Statement coverage was **96% across the package and 98% across the expanded core analytical modules**. Ruff lint and format checks and mypy on all 32 package modules passed. A source distribution and wheel built successfully. Ubuntu Python 3.11 and 3.14 each passed **all 317 tests** at implementation commit `3115927`. Both passed the 98% core coverage check, lint, format, type checking, package build and installed-wheel smoke tests. [Verified hosted run](https://github.com/brandonparton/flight-path-analyzer-python/actions/runs/48558144364) Regression tests exercise workbook identity, interrupted or competing writes, source integrity, desktop batch imports, phase filtering, sparse data, unscored phases, forecast gaps and PDF graphics. Three offline PDF exports were rendered and inspected: the individual flight report, a phase-filtered historical comparison and the model evaluation report. A fresh noneditable wheel installation outside the checkout ran both original plots, exported a model report and scored a new recording with the optional rolling detector. [Quality workflow](.github/workflows/quality.yml) · [PR checks](https://github.com/brandonparton/flight-path-analyzer-python/pull/12/checks)

| Desktop library | Phase-colored trajectory |
| --- | --- |
| ![Actual native flight library](docs/screenshots/desktop.png) | ![Actual trajectory and playback](docs/screenshots/trajectory.png) |
| ![Observed and predicted signals](docs/screenshots/telemetry.png) | ![Anomaly events and scores](docs/screenshots/anomalies.png) |
| ![Matched fleet distributions](docs/screenshots/fleet-distributions.png) | ![Flight compared with peers](docs/screenshots/fleet-baseline.png) |

[Model comparison screenshot](docs/screenshots/evaluation.png) · [Walkthrough GIF](docs/screenshots/walkthrough.gif) · [Measured results chart](docs/research/external-transfer.png)

## GitHub activity

Development started at `d7ca43d` on the original public repository. Implementation commits use OpenAI Codex attribution. The PR remains a draft. [Repository](https://github.com/brandonparton/flight-path-analyzer-python) · [Branch](https://github.com/brandonparton/flight-path-analyzer-python/tree/feature/flight-intelligence) · [PR and commit history](https://github.com/brandonparton/flight-path-analyzer-python/pull/12/commits) · [Earlier development report](https://github.com/brandonparton/flight-path-analyzer-python/blob/97ca594b82f9caf3dbca0c022866871866d30979/OVERNIGHT_REPORT.md)

| Commit | Delivery |
| --- | --- |
| `c076687` | Named Excel worksheets and archival provenance |
| `ed04e24` | Six-target forecasts, model selection and fresh benchmark |
| `b6f24d1`, `c999c45` | Matched fleet statistics, clustering, timed inference and calibration metadata |
| `2c445ae`, `1561583` | Residual-fusion, independently measured transfer and control calibration studies |
| `b379093`, `b42a3ae` | Causal forecast and transition edge cases, user-controlled disturbances |
| `410077b`, `37de889` | Linked plots, local desktop, multi-format export, native and PDF verification |
| `e6cde9f`, `4baaa0c` | Phase-specific fleet statistics, optional rolling detector and challenge evaluation |

## Learning and technical handoff

* **Ingestion.** Start in `telemetry.py`. A valid clock is required before computing differences or aligning channels. The source hash follows the recording into the archive. Resampling and smoothing produce separate views.
* **Models.** `features.py` builds trailing histories using elapsed time. `models.py` applies the same transformations during training and inference. `evaluation.py` records splits, candidate performance and test results. `external_validation.py` maps independently supplied reference labels.
* **History.** `history.py` attributes supported intervals to their starting phase. `fuel.py` measures coverage before dividing mass by time or distance. `fleet_statistics.py` checks source and measurement method before comparison. `partitions.py` retains clustering noise counts.
* **Presentation.** `desktop.py` calls the commands exposed in `cli.py`. `reporting.py` separates inference and recorded fields. `assets/report.js` links phase, position, time, events and signals. `trajectory.py` projects ground track from two historical fixes. `pdf_export.py` renders actual offline charts.

## Decisions and next five priorities

1. Reserve fresh parent missions for blind measured evaluation using independently reviewed labels.
2. Agree on missed-event and false-alarm costs before changing defaults. Address synthetic drift/attitude failures and the measured phase errors.
3. Evaluate forecast interval coverage across sensor conventions, airframes and sampling cadences.
4. Validate fuel flow and remaining-mass comparisons on independent instrumented aircraft.
5. Observe analysts using the desktop and event workflow and decide between annotation editing and packaged desktop distribution.

The provisional choices are Tk plus portable Plotly reports, CPU estimators, local model bundles and SQLite/Parquet storage. Desktop operation needs Tk and a display. PDF rendering needs local Chromium. Deep sequence models and a production release require further review. [Decisions and alternatives](REVIEW.md) · [Roadmap](ROADMAP.md)

## Portfolio evidence and résumé material

* Built an offline Python telemetry platform supporting four input formats, field-level provenance, interactive 3D playback and reproducible analytical reports.
* Evaluated flight phase classification, anomaly detection and six-channel forecasts using complete-flight holdouts, then measured transfer errors on independently labeled aviation recordings.
* Benchmarked a historical analysis engine on 1,000 synthetic flights and 526,830 observations, including matched comparisons, leave-one-flight-out references and three clustering methods.
