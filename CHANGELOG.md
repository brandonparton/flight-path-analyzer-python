# Changelog

## 3.0.0.dev0 · development candidate

- Added partial-telemetry import and validation for JSON, CSV and Parquet, optional aligned processing views, source metadata and immutable archives.
- Added deterministic synthetic flights, labeled observation disturbances, causal feature extraction, phase classification, event scoring and short-horizon forecasts.
- Added observed-interval fuel measurements, historical filtering, cohort profiles, comparisons, PCA and exploratory clustering.
- Added standalone interactive flight, collection and model reports, JSON/CSV export, command-line training and reproducible evaluation.
- Added a measured NOAA research-bulletin adapter, CPU benchmark results, a model card, browser captures and CI checks.

- Extended ingestion to named Excel worksheets, linked phase and time selection across local plots, and added a native flight-library browser and paginated PDF output.
- Compared five forecast candidates for six channels at four horizons, added causal track projections, compared phase confirmation and calibrated anomaly thresholds by aircraft profile.
- Added K-means, Ward and DBSCAN comparisons, leave-one-flight-out references, monthly trends and source-aware distributions, and timed full inference on 1,000 recordings.
- Evaluated a frozen synthetic-trained bundle on an expert-labeled Cessna flight and independent measured ALFA fault/control sequences.

## 2.0 baseline

The installable Python package introduced the strict JSON viewer, 3D trajectory, telemetry charts, tests and validation. The main-branch baseline for this development cycle was `d7ca43d`. [Legacy documentation](docs/legacy-viewer.md)

### Independent review and measured instrumentation

- Added an offline reference-label editor, reviewer agreement, adjudication and source-bound Parquet exports. Seeded parent-mission reservations feed curated training and validation.
- Added native Garmin fuel import, coverage-aware flow and tank comparisons, phase and fleet volume efficiency and a transport-aircraft interval fuel estimator.
- Evaluated measured forecast error and interval coverage across three sources, two cadences and two horizons.
- Compared four fixed alarm confirmation durations for three detectors on 46 recorded ALFA UAV sequences, retaining event-level sensitivity and false-alarm exposure.
