# Overnight development report

## Full-product follow-up

The previous candidate and benchmark are recorded below. The follow-up started at `97ca594` with 263 tests passing locally and two Windows symlink skips. Independent validation, multi-target modeling, collection analytics and report interaction are in development.

**Flight Path Analyzer 3.0 · December 9–10, 2026 · development candidate 3.0.0.dev0**

## Executive summary

The original public repository now has a working offline research platform on `feature/flight-intelligence`. The v2 viewer still runs. The new command imports partial telemetry, trains and evaluates models, explains grouped anomaly events, compares historical flights and writes portable reports. The development branch is available for review in [draft PR #12](https://github.com/brandonparton/flight-path-analyzer-python/pull/12).

The strongest result is the phase classifier on held-out synthetic flights. The most important limitation is the detector's uneven sensitivity. It found two-thirds of injected events, missed all four pitch disturbances and produced markedly more false events on the commuter profile. Measured data has been imported successfully. Its lack of reference labels leaves real-world accuracy unverified. [Technical report](docs/models.md) · [Measured-data assessment](docs/research/external-validation.md)

To inspect the software locally, install the branch and run `python scripts/prepare_demo.py work/gallery`. Open `work/gallery/flight-report.html` for the interactive trajectory, `collection.html` for eight comparable flights, or `evaluation.html` for the model results. The session's prepared copies are under `work/review/` in the working checkout.

## Milestone progress

| Milestone | Status | Verified delivery |
| --- | --- | --- |
| 1. Foundation | Complete for the MVP | Confirmed repository, license, history and public visibility. Ran the v2 application and all 130 original tests. Added source-aware JSON, CSV and Parquet processing. |
| 2. Flight analytics | Complete for the MVP | Seeded aircraft scenarios, causal features, seven phase labels, rules and supervised classifiers, and phase-colored paths. |
| 3. Anomaly detection | Complete for the MVP | Twelve injection types, seven detector comparisons, calibrated thresholds, grouped events, peak-feature inspection and event navigation. |
| 4. Predictive analytics | Complete for the MVP | Fixed-horizon altitude and fuel-flow forecasts, persistence comparisons, empirical intervals and residuals. Synthetic remaining-fuel projection uses origin mass and forecast flow. |
| 5. Historical analytics | Complete for the MVP | Indexed SQLite catalog, immutable Parquet archives, search by aircraft/route/source/duration/phase, aligned cohort profiles, individual path comparisons, PCA and clustering. |
| 6. Interface and reporting | Complete for the MVP | Local Plotly playback, event and data-quality views, observed/expected telemetry, comparison and evaluation dashboards, HTML/CSV/JSON export. |
| 7. Engineering quality | Review candidate | Tests, cross-version CI, wheel and source builds, recorded benchmarks, browser captures, acquisition notes, technical report and handoff. |

Excel ingestion, native PDF export, a dedicated desktop shell and deep sequence models remain outside this candidate. These choices keep the review centered on the tested offline workflow. [Decision record and alternatives](REVIEW.md)

## Machine learning results

The reference experiment contains 62 synthetic flights and 20,958 observations. It fits transformations and models on 32 normal flights, selects thresholds and forecast methods on 12 validation flights and measures performance on 18 held-out flights. Ten test flights use the plateau route, absent from training. A curated-manifest workflow also accepts independently labeled recordings. It enforces source consistency, parent-mission separation and known-aircraft UTC overlap checks. [Training methodology and independent reproduction](docs/models.md)

| Task | Result | Interpretation |
| --- | --- | --- |
| Phase classification | RF accuracy 0.9885 and macro-F1 0.9858. Rules 0.7353, logistic regression 0.9699, tree 0.9699 macro-F1. | Within 15 seconds of an annotated boundary, transition recall was 0.963 and precision was 0.839. |
| Detection | Validation-selected phase Z-score found 28/42 events. Average precision 0.525, point precision 0.728, point recall 0.333, point F1 0.457. | At the chosen threshold, 29 false events across 7.93 flight hours (3.66/hour). Isolation Forest found 9/42 and PCA reconstruction found 25/42. |
| Five-second altitude | Ridge MAE 5.85 ft and RMSE 14.68 ft. Persistence MAE 46.75 ft. | The nominal 90% validation interval covered 87.7% of held-out targets. |
| Five-second fuel flow | Persistence MAE 5.76 kg/h. Ridge MAE 6.95 kg/h. | Validation MAE selected persistence. Interval coverage on test flights was 89.3%. |

The detector found all six missing-telemetry events and all five trajectory offsets. It found zero of four pitch excursions. False events per hour were 6.65 on commuter flights and 0.52 on trainers. The event-level hit rate gives credit for any overlap with a labeled interval. The median delay applies only to detected events. Use the per-category counts and precision–recall curve when discussing the result. [Machine-readable metrics, manifests and error histograms](experiments/benchmark.json) · [Model card](MODEL_CARD.md)

The local reference run took 1.30 s for preparation, 1.66 s for training and calibration, and 1.32 s for evaluation. Median end-to-end inference on one held-out flight was 43.4 ms. Raw dataframes occupied 2.99 MB by pandas accounting. Peak process memory was not measured. Locally persisted models can be reproduced in seconds. Git contains the experiment record and training configuration. [Reference environment](experiments/reference-constraints.txt)

A sensitivity experiment reused the frozen reference splits and varied the horizon. Ridge altitude MAE was 5.85, 18.24, 45.20 and 116.45 ft at 5, 15, 30 and 60 seconds. Persistence gave 46.75, 137.84, 275.18 and 554.69 ft. Fuel-flow persistence had the lowest MAE at all four horizons. The recorded valid-pair counts decline from 5,711 to 5,513. [Horizon study](experiments/horizons.json)

## Data engineering and scale

- **Raw inputs and quality.** The loader retains original source hashes, unknown channels, missing observations and anomalous values. It normalizes declared units and absolute timestamps, flags physical-range violations and rejects ambiguous duplicate or decreasing timestamps. Resampling and trailing smoothing operate on explicit derived views. [Data contract](docs/telemetry.md)
- **Measured-data check.** A historical NOAA research bulletin contributed 20 observations covering 570 seconds. The adapter retained source quality flags, converted units and reproduced 43.74 NM of observed track. All phase estimates were unknown. The five-second forecast had no matching target timestamps at the recorded 30-second cadence. [Evidence and reproduction](docs/research/external-validation.md)
- **Storage.** One 100,000-row fixture took a median 160.4 ms to import from CSV and 8.57 ms from Parquet on the recorded system. Its respective file sizes were 4.25 MB and 2.09 MB. [Storage benchmark](experiments/storage.json)
- **Historical workload.** A separate run archived 1,000 synthetic flights, 140,580 observations and 35.24 MB of catalog and archives. Summary calculation and archival took 41.18 s with supplied phase labels. An indexed query returned 167 comparable flights in 6.56 ms. K-means suggested two groups within that cohort, with silhouette 0.465. This describes feature-space separation for that workload. [Query plan and full benchmark](experiments/collection.json)
- **Fuel accounting.** Summaries distinguish percentage-point changes, remaining mass and integrated mass flow. Distances and fuel efficiency use supported observation intervals, with coverage reported per phase. Trajectory-only input has no verified fuel mass or flow. [Historical calculations](docs/history.md)

## Software quality and review findings

The original suite passed before implementation. The expanded suite covers input boundaries, numerical units, independent splits, sparse measurements, causality, saved model checksums, event grouping, archive concurrency, historical comparisons, report exports and CLI behavior. Cross-version CI runs Ruff, format checks, mypy, coverage, builds and installed-wheel commands. Local browser verification exercises offline rendering, navigation, phase filtering, playback and actual/expected chart controls. [CI workflow](.github/workflows/quality.yml) · [Branch checks](https://github.com/brandonparton/flight-path-analyzer-python/pull/12/checks)

The final local Windows suite completed with **263 passed, two skipped and zero failures**. The two skipped file-symlink checks require Windows symlink creation privilege. The Windows directory-junction case passed. Statement coverage was **95% across the package** and **97% across ingestion, simulation, features, models and history**. Ruff lint and formatting checks passed. Mypy passed for all 18 package source files. The package built as both a wheel and a source distribution. The saved reference model reproduced the classification, anomaly, forecast and subgroup results in the checked-in benchmark.

**Hosted CI passed on both supported test versions.** Ubuntu ran all **265 tests on each of Python 3.11 and 3.14**, including the browser regression and both file-symlink cases. Both jobs passed lint, format validation, type checking, package builds and the installed-wheel smoke test at implementation commit `b637cae`. [Verified GitHub Actions run](https://github.com/brandonparton/flight-path-analyzer-python/actions/runs/48486706511)

A fresh noneditable install from a built wheel ran the bundled legacy sample from outside the repository. It generated both original figures, trained a reduced 6/4/4 split, verified the model digest and scored 181 rows in a new standalone report. The development pass also fixed long-gap timeline attribution, lines crossing the antimeridian, rearchival of inconsistent inference results, same-file CSV column collisions, Windows newline handling and competing generated-file publication.

## Visual evidence

![Flight trajectory, phases and playback](docs/screenshots/trajectory.png)

| Observed and expected telemetry | Detection and event list |
| --- | --- |
| ![Observed and predicted altitude plus residuals](docs/screenshots/telemetry.png) | ![Anomaly detector scores and event list](docs/screenshots/anomalies.png) |

| Historical cohort | Held-out model comparison |
| --- | --- |
| ![Historical flight comparison and cohort chart](docs/screenshots/collection.png) | ![Confusion matrix and model metrics](docs/screenshots/evaluation.png) |

The gallery uses actual generated HTML opened in Chromium with outbound HTTP/S blocked. [Walkthrough GIF](docs/screenshots/walkthrough.gif) · [Held-out detector curves](docs/screenshots/detection-curves.png) · [Reproduction commands](docs/architecture.md)

## GitHub activity

The public repository remains under `brandonparton/flight-path-analyzer-python`. Development started at `d7ca43d` on main, followed its existing history, and targets maintainer review on a dedicated branch. New implementation commits identify OpenAI Codex as the author. The original package author and license remain intact. [Repository](https://github.com/brandonparton/flight-path-analyzer-python) · [Development branch](https://github.com/brandonparton/flight-path-analyzer-python/tree/feature/flight-intelligence) · [Draft PR #12](https://github.com/brandonparton/flight-path-analyzer-python/pull/12)

| Commit | Checkpoint |
| --- | --- |
| `573ef33` | Original test and application baseline |
| `7282573`, `9945161` | Normalized ingestion and seeded disturbance generation |
| `3a734ce`, `4c79c0b` | Executed model benchmark and historical cohort engine |
| `38cf7ad`, `c2f5e65` | Measured NOAA adapter and interactive offline reports |
| `77be145`, `855ba15` | CI, wheel validation and curated dataset training |
| `357b64f`, `f1846d0` | Gap handling, attribution, output integrity and 1,000-flight benchmark |
| `561e435` | Screenshot gallery, contributor guide and model card |
| `61060ec`, `ad31c60` | Four-horizon study, angular summaries and model-table display |
| `b637cae` | Recovery and integrity of concurrent model/benchmark publication |

The PR commit list includes subsequent experiment and review fixes. [Current commit list](https://github.com/brandonparton/flight-path-analyzer-python/pull/12/commits)

## Learning and technical handoff

1. **Start at a single observation.** Follow `load_flight` into `normalize_flight`. Distinguish units, source identity and measurement provenance. An absent airspeed should yield a missing input even when ground speed is known. [Ingestion](src/flight_analyzer/telemetry.py)
2. **Trace one prediction.** `flight_features` computes rolling values from trailing observations using elapsed seconds. `future_rows` pairs an origin with a target at the requested horizon. The model estimates an increment from origin features and adds it to the origin value. [Features](src/flight_analyzer/features.py) · [Training and inference](src/flight_analyzer/models.py)
3. **Explain one event.** Identify the inferred phase, phase reference, standardized feature deviation and score threshold. Consecutive flagged observations become a single event. Changes in the number of events and changes in the number of flagged observations answer different questions. [Evaluation](src/flight_analyzer/evaluation.py)
4. **Inspect an efficiency number.** Check which intervals contain both usable distance and fuel, which source provided the fuel quantity and how much elapsed time those intervals cover. Group comparable aircraft, routes and sources before standardization and PCA. [Collection engine](src/flight_analyzer/history.py)
5. **Reproduce an export.** Inspect the raw-file hash, phase/detector settings, artifact digest and aligned inference rows. Change one report view in the bundled assets, then rerun the browser capture to confirm the result. [Reporting](src/flight_analyzer/reporting.py) · [Browser capture](scripts/capture_gallery.py)

## Portfolio and résumé drafting

These project-level bullets describe tested deliverables. For a résumé or interview, identify your own contributions and the role of AI-assisted development accurately.

- Extended a Python flight telemetry project into a CPU-based time-series research platform with source-aware ingestion, causal feature extraction and reproducible whole-flight evaluation.
- Benchmarked seven anomaly detectors on 42 labeled synthetic events and quantified event recall, false alerts per flight hour, detection delays and aircraft-profile differences.
- Built a local historical analysis workflow benchmarked on 1,000 synthetic flights and 140,580 observations, with indexed filtering, cohort profiles, clustering and offline interactive comparisons.

## Maintainer decisions and next session

The provisional choices are standalone Plotly reports, a SQLite/Parquet library, trusted local model bundles and a synthetic accuracy benchmark with a separate measured-data smoke test. The trade-offs and alternatives are itemized in [REVIEW.md](REVIEW.md).

1. Obtain reviewed phase and event annotations from an independent source and reserve a fresh blind test set.
2. Investigate missed pitch excursions and profile-specific false alarms with additional normal flights.
3. Evaluate interval calibration across new sampling cadences and aircraft profiles.
4. Extend the scale benchmark to long and sparse recordings with full detector inference enabled.
5. Review the gallery with a prospective analyst and select the next workflow, such as event annotation or collection navigation.
