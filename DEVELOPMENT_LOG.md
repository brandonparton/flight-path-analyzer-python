# Development log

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
