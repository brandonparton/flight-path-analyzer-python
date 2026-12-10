# Flight intelligence model card

**Release line:** Flight Path Analyzer 3.0 development branch. **Bundle format:** 2. **Use:** offline post-flight research, simulation analysis and education.

## Data and selection

The reference model trained on 32 undisturbed generated flights (11,233 rows). Twelve separate flights (3,919 rows) supplied model selection, alert cutoffs and empirical interval widths. Final evaluation used 18 new flights (6,146 rows, 8.51 hours, 42 labeled injections), including an unseen route. Seven phase labels, telemetry noise and disturbances come from two fictional aircraft profiles. Ground speed, airspeed and fuel-flow units retain their individual definitions. [Manifest, models and metrics](experiments/benchmark.json) · [Validation protocol](docs/model-selection.md)

| Component | Validation choice | Held-out synthetic result |
| --- | --- | --- |
| Phase | Random forest, 80 trees, leaf size 3, zero-second transition delay | Accuracy 0.996, macro F1 0.996. Fixed rules scored 0.728 macro F1. Five-second confirmation increased boundary precision to 0.973 from 0.922 and reduced row macro F1 to 0.962. |
| Anomaly events | Maximum absolute phase-specific z-score, cutoff per aircraft type when enough normal validation data is available | AP 0.634, point precision 0.808, recall 0.360. Found 27/42 events with 22 false events. On the same flights, one pooled cutoff found 30/42 with 28 false events. |
| Five-second expected telemetry | A decision tree for each target, selected from two baselines, ridge, a tree and boosted trees | MAE 5.12 ft altitude, 1.02 kt airspeed, 1.04 kt ground speed, 54.81 ft/min vertical speed, 0.517° pitch and 5.53 kg/h fuel flow. |

Synthetic 90% empirical intervals covered 89.3–90.7% of available test target values. New forecasts require a matching timestamp exactly one horizon after a measured target origin. Training mean, persistence and each trained comparator use the same available origin–target pairs. [Method and per-target results](docs/models.md) · [Four forecast horizons](experiments/horizons.json)

## Measured transfer and limitations

* On one measured Cessna 172S flight, the fixed synthetic-trained forest scored **0.241 macro F1**, compared with **0.464 for rules** on 3,060 rows in five comparable phases. The nominal 90% altitude interval covered 57.9%.
* On the independent ALFA UAV corpus the selected synthetic phase z-score produced a 93.73% false-positive rate. Differences in airframes, sample rates, phase definitions and measured channels substantially affect performance. [External data, methods and scores](docs/research/independent-transfer.md)
* Synthetic event detection varied by aircraft. The detector recovered 19/21 injections on trainer flights and 8/21 on commuter flights. It missed three of four pitch excursions and all four sensor drifts. An event score ranks unusual observations. Contributing features identify associated measurements at the peak. Root cause and probability of failure are outside the model's inferential scope.
* Model training uses true labeled phases as supervised targets. Inference computes its own phase estimate and uses training-only fallback values for missing predictors. An unsupported phase or forecast stays unavailable. An undeclared, unseen or sparsely represented aircraft type uses the pooled alert cutoff. A high cutoff trades false alarms for missed events.
* The interval calibration uses validation timestamps within correlated flights. It offers an empirical range for a comparable population. A different profile, cadence, sensor convention or flight regime can invalidate that range.

## Reproduction and compatibility

Run `flight-intel train work/reference --config configs/experiment.json`, then `flight-intel evaluate work/reference`. The benchmark contains split hashes, method comparisons, calibration values, software versions and a SHA-256 digest of the local model. Only load trusted local joblib files. Format-1 bundles retain the original 18-feature detector and two-target forecast interfaces on the matching scikit-learn version. Their original metrics were replayed against the saved reference. [Training and reproduction](docs/models.md#reproduction-and-handoff) · [Reference versions](experiments/reference-constraints.txt) · [Format-1 benchmark](experiments/benchmark-v2.json)

## Additional measured studies

On a Cirrus SR22T, the frozen five-second altitude model achieved 11.98 ft MAE against 21.68 ft for persistence. The interval covered 67.2% of 3,873 scorable pairs. On the ALFA clips, persistence achieved 9.83 ft against 11.76 ft for the learned model. Interval recalibration on controls from other dates increased ALFA altitude coverage to 88.3%. [Cadence, source and horizon study](docs/research/measured-forecasts.md)

The separate transport-aircraft interval fuel model trains on disjoint historical missions, selects the algorithm and calibrates empirical errors on validation flights, then evaluates on a later period. It estimates provider-derived interval fuel mass for an in-range aircraft type, elapsed time and requested horizon. October test MAE was 112.61 kg. The telemetry bundle and its fuel-rate target remain separate from this study. [Interval fuel model](docs/research/measured-fuel.md)

A separate motion-feature phase forest scored 0.974 macro-F1 when throttle was removed from 18 fresh synthetic test flights. The reference forest scored 0.383 on that projection and 0.993 on full telemetry. On the previously examined Cessna flight, the motion forest matched 21 of 27 labeled transitions and proposed 214. One retrospective mission supplies the measured evidence. [Missing-channel study](docs/research/measured-phases.md)

On 46 ALFA sequences, a 0.5-second confirmation reduced phase z-score control starts from 11 to 1 and fresh fault detections from 20 of 36 to zero. All 36 fault clips were long enough to support the confirmation. Control exposure totals 9.2 minutes. [Causal alert confirmation](docs/research/alfa-confirmation.md)
