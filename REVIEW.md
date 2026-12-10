# Decisions for maintainer review

| Decision | Provisional implementation | Alternative and consequence |
| --- | --- | --- |
| Public interface | Separate `flight-intel` command for flexible analytics. `flight-analyzer` retains the v2 contract. | A single command with a migration period could improve discoverability, but scripts depending on positional filenames would need regression coverage. |
| First independent validation | NOAA HDOB provides a measured partial-telemetry smoke test. The reference accuracy benchmark uses synthetic labels. | NASA ATom spans larger atmospheric campaigns, and a licensed external simulator offers known conditions. Either requires an adapter and a defensible labeling protocol. |
| Alert operating point | Compare seven detectors. Set thresholds on normal validation observations. Select with validation average precision. | Optimize event utility, allowed false alerts per hour or thresholds by aircraft type after agreeing on the analyst's costs and collecting more validation flights. |
| Historical storage | Local SQLite catalog plus immutable Parquet files, with raw-source hashes. | An analytical database over partitioned Parquet may improve large cohort queries. Benchmark against a representative collection before migration. |
| Desktop experience | Portable self-contained HTML uses the existing Plotly stack. | A PySide6 shell could manage library navigation and dataset selection at the cost of another runtime and packaging path. |
| Research scope | Five-second altitude and fuel-flow forecasts with validation-calibrated residual intervals. | Longer horizons and other targets need time-aware availability checks and independent calibration. Deep sequence models need stronger baselines and more diverse data. |

## Next five tasks

1. Assemble independently labeled validation flights and document an interval annotation protocol.
2. Address missed attitude excursions and profile-specific false alarms, then test on a new locked flight set.
3. Evaluate longer forecast horizons and calibration across sampling intervals and aircraft types.
4. Extend the 1,000-flight scale experiment to heterogeneous long recordings, detector inference and repeated imports from independent sources.
5. Choose the next user workflow after trying the local gallery, such as a desktop collection browser or annotation editor.
