# Development log

## Independent reference and instrument validation

Resumed on `feature/flight-intelligence` from `bf71f74`. The baseline suite passed 315 tests locally with two Windows symlink skips. This cycle connects offline independent review and adjudication to curated training and measures calibration and fuel behavior on additional instrumentation.

- Pushed source-bound reviews at `ff5c760` and deterministic parent-mission reservations at `ee6afee`. Test archives preserve the recorded split and content digests after training.
- Pushed the measured fuel study at `ec0e728` and the forecast-interval study at `d62b38d`. Repeated acquisitions and cached runs reproduced the recorded result files. One A320 estimate for minutes 60–70 returned 360.86 kg with a 258.76–462.96 kg empirical band.
- Pushed the fixed missing-channel phase comparison at `c48a3a3`. Eighteen new test flights and one retrospective measured recording expose different trade-offs in row accuracy and transition errors.
- A complete scripted review of three synthetic recordings (363 observations) reached curated training and saved-model reevaluation from the installed CLI. The native workbook workflow was tested with both a study-assigned flight ID and its file-based default.

- Published the native editor and CLI at `5dbc906` and report, phase and fleet volume comparisons at `9783b94`. Browser inspection confirmed 14.455 versus 12.430 recorder gallons on the Cirrus, and the fuel table rendered on page four of its eight-page PDF.

- Added the opt-in sample-aligned phase comparison at `53fd5a1`. On the unlabeled Cirrus, the motion and reference forests disagreed on 1,802 of 4,063 supported samples. Disagreement counts measure model differences. The free-text source blinding fix at `49a104a` also supports previously saved reviews.
- The GitHub `ubuntu-latest` rollout ran a job on 26.04 where the browser setup could not find font packages. Pinned the workflow image to Ubuntu 24.04 and retained full Chromium and Tk tests on both Python versions.

- Published gap-aware navigation of uncovered review observations at `b8133a0`. Repeated the measured alert-confirmation benchmark at `d467005`. All twelve policies use disjoint field-date control calibration. Suppressing isolated z-score exceedances removed every new post-onset alert in these 36 fault clips.

- Published the offline five-model comparison at `5b2eb5b` and native access at `9583eba`. The chart and eight-button desktop captures show working software. Tested synchronized hover and zoom with network access disabled; the native action uses the selected archived flight and matching model benchmark.
- Final local checks passed 399 tests with two Windows permission skips. Statement coverage was 96% package-wide and 98% across core analytics. Ruff, mypy, isolated builds, installed-wheel use outside the checkout and measured PDF output all passed.

- Fresh training from the checked-in configuration reproduced model SHA-256 `698831f889b47f00c0e3c30ea3e31ada4ec88ab2ef4ba2f018e7de33411d650b`, the complete synthetic split manifest and all registered held-out model metrics. Re-evaluating the newly saved model reproduced them a second time.

- GitHub Actions on Ubuntu 24.04, Python 3.11 and 3.14, each passed 401 tests with 98% core coverage, lint, formatting, mypy, builds and installed-wheel checks at `9583eba`. [Verified matrix run](https://github.com/brandonparton/flight-path-analyzer-python/actions/runs/48567418879)

## Full-product implementation

Resumed from `97ca594`. Re-ran the legacy viewer and baseline suite on Windows (263 passed, two platform skips). Work in this pass covers independent labeled flight data, six forecast targets, matched historical cohorts, linked phase analysis, workbook import and offline PDF export.

- Published named-sheet ingestion with digest-preserving archive checks at `c076687`.
- Published six-target predictive modeling, causal turn curvature, profile thresholds, independent validation selection and the fresh test benchmark at `ed04e24`.
- Published matched fleet distributions, calendar trends, Ward/DBSCAN/K-means comparison, leave-one-out references and measured full-inference scalability at `b6f24d1`.
- Evaluated forecast-residual fusion independently. On 18 additional synthetic flights the deployed detector recovered 29/42 events and fusion recovered 21/42. Retained the simpler detector. Published at `2c445ae`.
- Executed independent measured Cessna and ALFA transfer benchmarks. The Cessna phase rules beat the trained forest. The synthetic detector's thresholds produced 93.7% false-positive normal samples on ALFA. A separate evaluation excludes each held-out field date from control calibration.
- Exercised local PDF export and inspected rasterized pages, checked new phase/time linking in an actual browser, and generated the updated gallery from a trusted matching model. The full-inference collection workload covered 526,830 observations.


- Published measured transfer, field-date calibration and externally sourced recordings at `1561583`. Frozen transfer and retrospective calibration retain their own denominators and reports.
- Added a native flight library, HTML/PDF/JSON/CSV workflows and linked plot controls at `410077b`. Verified all six native controls and fixed partial batch handling at `37de889`. Preserved model-scored history on a subsequent rules-only import.
- Compared a separately calibrated, past-only rolling detector on independent synthetic challenge flights and added same-phase, per-flight historical comparisons. The desktop and CLI now share a phase filter. Published at `e6cde9f` and `4baaa0c`.
- Final local suite passed 315 tests with two Windows symlink skips. Package statement coverage was 96%, expanded core coverage 98%. Ruff lint and formatting, mypy on 32 modules and the isolated wheel and source build passed.
- GitHub Actions exposed a Python 3.11 NumPy typing discrepancy in unscored rolling diagnostics. Fixed it in `3115927`, re-ran the rolling study byte-for-byte and repeated the full Windows suite. Both Ubuntu Python 3.11 and 3.14 passed all 317 tests and the complete CI workflow, including 98% core coverage. [Verified run](https://github.com/brandonparton/flight-path-analyzer-python/actions/runs/48558144364)

## Foundation baseline

- Confirmed GitHub repository ID 1089266602, public visibility, default branch `main`, and 15 commits through `d7ca43d`. Created the development branch from that commit.
- Inspected all tracked code, README, license, sample and tests. The strict viewer requires nine numeric fields, accepts irregular sampling and preserves extra columns. The included example adds yaw.
- Installed the existing editable package into a local Python 3.14 environment. All 130 baseline tests passed in 2.34 s.
- Executed the original application on the sample. The notebook JSON renderer required IPython, so the headless baseline used a Plotly external renderer that writes each real figure to standalone HTML. Both 3D path and telemetry view completed.
- Keep the original package and entry point. Build the analytics API alongside it and keep raw files read-only. See [roadmap](ROADMAP.md).

## Ingestion and dataset preparation

- Added partial-flight JSON, CSV and Parquet ingestion, explicit units and source provenance, clock validation, optional processing views and Parquet round trips. All 35 targeted ingestion tests passed with 95% module coverage.
- Reviewed first-party data catalogs, access conditions, documented channel units and redistribution terms. The evaluation begins with generated labeled flights. [Data sources](docs/research/data-sources.md)

## Model and collection checkpoints

- Pushed normalized ingestion (`7282573`) and the deterministic simulator (`9945161`). The simulator has two aircraft profiles, three routes, seven scripted phases and twelve selectable-by-seed disturbance categories.
- Compared rules, supervised phase classifiers and seven anomaly scoring approaches. A preliminary run exposed poor anomaly recall. After developing consistency features, froze the configuration and changed the final test seed stream. Counts, thresholds, split manifests, timings and error curves are in [the executed benchmark](experiments/benchmark.json).
- The final phase forest scored 0.986 macro-F1 against 0.735 for rules. The selected phase-conditioned Z detector found 28 of 42 labeled events. Five-second altitude regression beat persistence. Persistence had the lowest validation error for fuel rate.
- Verified the fitted artifact reproduces its held-out metrics. The 17 modeling tests cover causality, independent splits, abstention, serialization, grouping and evaluation.
- Added local historical summaries, comparable-flight profiles, PCA and clustering. Confirmed search and chart generation on six synthetic flights. [Historical analysis](docs/history.md)

## Integration and independent checks

- Imported a publicly archived historical NOAA bulletin and validated its 20 measured observations. The model abstained from phase classification across the sparse recording. Only the adapter, original test fixtures and derived measurements are published.
- Added HTML/JSON/CSV reports, phase-filtered playback, event inspection, five-second forecast residuals, fuel mass projections for synthetic flights and an interactive evaluation dashboard.
- Built the reference demo, captured the actual local pages in Chromium and exercised their controls with outbound HTTP/S blocked. Installed-wheel tests also exercised the original viewer with its bundled sample, training, validation and trained HTML export outside the checkout.
- Reviewed sparse trajectories and caught incorrect lines across outages and the date line. Corrected phase timeline durations, isolated observations and inferred tracks. A real-browser regression test reproduces the case.
- Hardened experiment identity against accidentally shared parent missions, overlapping UTC intervals and changing generated measurements. Re-evaluation of the version 2 experiment record reproduced all held-out scientific metrics. The elapsed timings were remeasured.
- Preserved coherent model attribution when refreshing archive summaries. Added phase filtering, atomic synthetic-file publication, collision-safe CSV headers and a regression for Windows CSV round trips.
- Benchmarked 1,000 flights, 140,580 observations and a 167-flight cohort. Verified both historical figures rendered in a disconnected browser. [Executed scale run](experiments/collection.json)
- Opened [draft PR #12](https://github.com/brandonparton/flight-path-analyzer-python/pull/12). Code and documentation commits use the OpenAI Codex author identity. The project's existing author and license information are retained.

## Final review

- Reproduced all held-out scientific metrics using the persisted reference bundle. A separate, deterministic sensitivity study compared 5-, 15-, 30- and 60-second horizons with common valid observation pairs. [Horizon results](experiments/horizons.json)
- Verified circular means, model table rendering and matching publication of the benchmark and saved artifact, including recovery after an interrupted writer.
- Final local suite passed 263 tests with two Windows file-symlink privilege skips and zero failures. Package coverage was 95%, core coverage 97%. The wheel and source distribution built, and clean installed-wheel entry points ran outside the checkout.
- GitHub Actions ran all 265 tests on each of Ubuntu Python 3.11 and 3.14. Both jobs passed at `b637cae`. [Verified CI run](https://github.com/brandonparton/flight-path-analyzer-python/actions/runs/48486706511)
