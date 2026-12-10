# Decisions for maintainer review

| Decision | Current behavior | What changing it would entail |
| --- | --- | --- |
| Measured-data defaults | Independent transfer results accompany the synthetic benchmark. Reports show source provenance. Rules work without a model. | Promoting any model for a particular aircraft needs independently labeled recordings, a chosen false-alarm budget and interval calibration for its instruments. The Cessna rules beat the synthetic forest on compatible labels. |
| Alerts | Phase-conditioned scores use validation-normal cutoffs by aircraft profile when supported, with a pooled fallback. Forecast residual fusion remains an experiment. | Looser thresholds recover more events and increase review workload. Agree on missed-event and false-alarm costs before retuning. |
| Phase transitions | The experiment compares immediate phase predictions with causal confirmation. Validation selected immediate predictions. | A confirmation delay can improve precision of transition boundaries while delaying short phases. Choose according to whether per-row labels or transition counts matter most. |
| Analyst interface | A native Tk collection navigator imports and opens local Plotly views. Flight, collection and benchmark pages also open directly from disk. PDF uses local Chromium. | A packaged Qt application could embed every plot in one window. Packaging, update distribution and accessibility testing would become a larger maintenance commitment. |
| Storage | SQLite indexes immutable normalized Parquet and current summaries. Measured and synthetic provenance are preserved. | A columnar query engine could improve more complex collection joins. Benchmark it against the recorded 1,000-flight workload before changing storage. |
| Model complexity | CPU-based statistical, linear and tree candidates, including gradient boosting. Four-horizon studies report measured performance. | Deep sequence models need independent training and validation missions large enough to test for improvement over simpler baselines. |
| Fuel and reference labels | Mass, percentage and integrated flow have separate methods and coverage. Analysts provide reference annotations with flight and parent mission identity. | Independently calibrated fuel instrumentation and reviewed annotations would extend the research evidence for measured aircraft. |

## Next five priorities

1. Reserve fresh parent missions for blind measured validation, with independently reviewed phase and event definitions.
2. Address the measured Cessna phase errors and the synthetic detector's attitude/drift misses. Compare holdout sensitivity and false events per hour before changing defaults.
3. Test measured forecast intervals by cadence, sensor definition, airframe and altitude convention.
4. Validate fuel rates and efficiency comparisons on an independently licensed collection with fuel instrumentation.
5. Observe analysts using the local library and event-inspection workflow, then decide whether annotation editing or packaged desktop distribution comes first.

[Recorded measured transfer](docs/research/independent-transfer.md) · [Model selection](docs/model-selection.md) · [Fleet methods](docs/history.md)
