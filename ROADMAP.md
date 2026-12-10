# Flight intelligence development roadmap

## Starting point

Version 2.0 at `d7ca43d` is an installable Python package with a strict JSON validator, Pandas tables and two local Plotly views. The repository has one simulated example, 17 observations spanning 1,380 seconds. It lacks labeled flights, an absolute clock, independent train/test data, and a fuel mass measurement.

## Delivery order

1. Preserve the legacy input contract and CLI. Add partial, unit-aware research inputs, provenance, diagnostics and a reproducible preparation workflow.
2. Generate seeded, labeled synthetic flights and engineer causal features. Compare a supervised phase classifier against explicit rules.
3. Group abnormal observations into events and compare a phase-aware statistical detector with Isolation Forest on held-out flights.
4. Compare forecast models to persistence and quantify fuel use only for available measurements.
5. Build a local, searchable collection with comparable flight summaries, clustering and collection figures.
6. Ship standalone offline Plotly reports and CLI exports. Exercise the actual views in a browser.
7. Run compatibility, analytical, packaging and quality checks. Publish the experiment evidence and handoff on the development branch.

The priorities are a reviewable CPU-based MVP and empirical model comparisons. Bring independent real-world validation and more expensive models into scope after the synthetic benchmark and data access conditions have been reviewed.
