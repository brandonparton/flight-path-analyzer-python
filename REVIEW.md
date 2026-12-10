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

## Decisions after the measured follow-up

| Decision | Provisional choice | Evidence that would change it |
| --- | --- | --- |
| Source of reference labels | Keep anonymous reviewer IDs and immutable sidecars local. Require two independent reviews and explicit event coverage before exporting training data. | A research partner's attribution, privacy and workflow requirements could justify an alternate store while retaining source hashes and audit records. |
| Recalibration across airframes | Keep original models and label the measured calibration experiments separately. | Blind held-out missions with consistent sensor definitions and sufficient normal exposure to estimate false alarms. |
| Fuel instrumentation | Compare each recorder's volume indicators in their recorded units. Group across flights only with supported coverage and a matching documented gallon standard. | Recorder calibration, fuel density and independent reference measurements would support finer instrument comparisons. |
| Transport interval estimator | Expose the validation-selected model with a historical baseline, training ranges and empirical band. | Independent years, types and blinded benchmark labels could support a wider scope. |

Follow the five next-session priorities in the [development roadmap](ROADMAP.md). The [cohort protocol](docs/review-cohorts.md) records which missions were reserved and how archives enter an experiment.
