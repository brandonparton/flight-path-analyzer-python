# Flight intelligence model card

**Reference implementation** Flight Path Analyzer 3.0 development candidate, model bundle format 1. **Intended use** Offline study of recorded telemetry and reproducible simulation experiments.

## Training data and selection

The reference run uses two fictional aircraft profiles and whole-flight splits. It fit on 32 undisturbed synthetic flights (10,607 rows), calibrated on 12 flights (4,622 rows) and scored 18 held-out flights (5,729 rows). Ten test flights use the plateau route, excluded from development training. Fuel rate is kg/h, both speed channels have distinct definitions and altitude is ft relative to the stated datum. The generator supplies scripted phase labels and timestamped disturbances. [Data and experiment manifest](experiments/benchmark.json)

| Component | Reference method | Evaluation |
| --- | --- | --- |
| Phase | Random forest, seven labels | Accuracy 0.989, macro-F1 0.986. Rules scored 0.735 macro-F1. |
| Events | Maximum absolute phase-standardized feature Z-score with validation cutoff | Point precision 0.728, recall 0.333, average precision 0.525. Found 28/42 events with 29 false events in 7.93 hours. |
| Five-second altitude | Ridge regression of change from origin | 5.85 ft MAE. Persistence scored 46.75 ft. |
| Five-second fuel flow | Persistence selected on validation MAE | 5.76 kg/h MAE. Ridge scored 6.95 kg/h. |

The 90% validation-residual intervals covered 87.7% and 89.3% of test altitude and fuel-flow targets, respectively. All timing uses the actual seconds separating observations. A five-second target requires an exact matching observation time. [Comparison tables, metrics and limitations](docs/models.md)

## Interpretation

- Event scores rank departures from learned reference behavior. Event details identify associated channels and standardized features at the peak. The code does not estimate malfunction probabilities or causes.
- Test false-alert rates differed by aircraft profile (6.65 per hour for the commuter, 0.52 for the trainer). Four of four pitch excursions were missed. Subgroup counts are small.
- Sparse channels can produce unknown phases and unavailable forecasts. An unlabeled measured NOAA bulletin exercised this path. It supplies no accuracy estimate for measured flight phases, forecasts or anomaly events. [External validation](docs/research/external-validation.md)
- The scripted simulator uses shared kinematic relationships throughout the benchmark. Field conditions, sensor dependencies and the sampling process can differ materially.
- Trusted local joblib bundles require a compatible scikit-learn version. The benchmark records the artifact digest and package versions. Reproduce the reference run using the training commands in the README. [Reference environment](experiments/reference-constraints.txt)

This project is for post-flight research, simulation analysis and education. Aviation safety decisions, real-time control and operational fault diagnosis are outside its validated scope.
