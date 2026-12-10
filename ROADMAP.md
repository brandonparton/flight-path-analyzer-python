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

## Delivered on the review branch

The original viewer and offline research CLI coexist with a native collection browser. The branch adds workbook import, source-preserving Parquet, seven-phase classification, statistical and ML detector comparisons, 5–60 s six-channel forecast experiments, projected trajectories, fuel summaries, matched cohorts and four report formats. An independent Cessna recording and 46 measured UAV sequences quantify transfer limitations. Historical inference has been timed on 1,000 heterogeneous recordings. [Development report](OVERNIGHT_REPORT.md) · [Draft PR](https://github.com/brandonparton/flight-path-analyzer-python/pull/12)

## Follow-up delivery

Analysts can reserve parent missions before labeling, annotate observations independently in the desktop editor, measure agreement, adjudicate and export a digest-bound training manifest. Measured studies now span three sources for forecasts, onboard Cirrus tank and engine instruments, and historical interval fuel masses from transport aircraft. [Annotation guide](docs/annotations.md) · [Measured forecasts](docs/research/measured-forecasts.md) · [Fuel study](docs/research/measured-fuel.md)

## Next research cycle

1. Enroll fresh missions across distinct airframes and reserve parent-mission splits before examination. Obtain two independent human reviews for each recording.
2. Evaluate phase transfer, transition precision and detector false alarms against those locked labels. Keep generalization claims specific to the aircraft and exposure tested.
3. Collect longer normal UAV runs and evaluate forecast coverage by independent mission, altitude convention and acquisition cadence.
4. Test interval fuel prediction in a later independent period and compare onboard flow with calibrated reference measurements on more than one airframe.
5. Observe analysts completing blind annotation and adjudication, measure review times and uncertainty, and assess desktop packaging requirements.
