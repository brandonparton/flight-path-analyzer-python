# Multivariate Time-Series Machine Learning for Flight Telemetry Anomaly Detection and Flight Performance Analytics

**Technical research report · Flight Path Analyzer 3.0 development branch · synthetic evaluation**

## Abstract

Across 18 held-out simulated flights, a random forest classified seven flight phases with macro-F1 of 0.986. Fixed rules scored 0.735. A phase-specific statistical detector identified 28 of 42 injected events across 7.93 flight hours, with 29 false alerts. A five-second altitude forecast achieved mean absolute error of 5.85 ft against 46.75 ft for persistence. Fuel-flow persistence achieved lower mean absolute error than fitted regression. These experiments evaluate the implementation and the specified simulation scenarios. Operational generalization requires independently collected and labeled telemetry. [Executed benchmark and flight manifest](../experiments/benchmark.json)

## Problem and research objectives

A climb changes altitude, pitch, vertical speed and fuel flow together. A high vertical speed can be typical in one phase and unusual in another. A post-flight analyst needs the phase, the time span of an unusual observation, and evidence from the measurements themselves. This study asks three questions.

1. How accurately can a supervised classifier reproduce simulator phase boundaries on new flights?
2. At a common validation false-positive target, do phase-specific deviations or multivariate novelty models identify more injected events?
3. Does regression improve on the most recent observation at a fixed physical forecast horizon?

## Data and experimental design

The generator produces two aircraft profiles, three invented routes, variable mission duration, correlated measurement noise and labeled sensor disturbances. Each phase is a scripted label. An injection modifies recorded telemetry over a known interval. Its category describes the controlled disturbance. It gives no evidence of an underlying aircraft failure. [Simulator and event definitions](simulation.md)

| Partition | Seeds | Flights | Rows | Injected events | Use |
| --- | --- | ---: | ---: | ---: | --- |
| Training | 731–762 | 32 | 10,607 | 0 | Fit preprocessing, references and estimators |
| Validation | 763–774 | 12 | 4,622 | 27 | Calibrate thresholds and intervals, select methods |
| Final test | 1731–1748 | 18 | 5,729 | 42 | Measure performance after selection |

Each flight uses a distinct seed and identifier. Every fifth validation or test flight is clean. The final test contains 537 annotated positive rows (9.37%), nine flights of each aircraft profile and ten on the plateau route, whose departure elevation was absent from training. Both aircraft profiles occur in training. All splits use the same simulator and five-second nominal cadence. The 17-row original simulated example remains a compatibility fixture. Whole-flight splitting keeps adjacent observations and overlapping feature windows together. [Grouped evaluation in scikit-learn](https://scikit-learn.org/stable/modules/cross_validation.html#cross-validation-iterators-for-grouped-data)

On exploratory seeds 775–792, an initial robust-deviation detector and Isolation Forest each detected roughly one quarter of injected events. We examined normal flight transitions, used interval-average speeds for position and fuel consistency, added track-heading and trailing speed-difference features, and compared more novelty estimators on the validation flights. Seeds 1731–1748 were reserved for the final test. Future tuning that reuses these test results requires another holdout.

NASA ATom navigation and housekeeping data are candidates for measured trajectory and attitude comparisons. Public ADS-B traces require interpretation of track, speed, altitude reference and stale positions. Paired turbulence and icing simulations offer an independent source for evaluating event behavior. The benchmark contains zero external or measured flights. [Source availability, schemas, access and licenses](research/data-sources.md)

## Processing and feature engineering

Canonical channels use seconds, feet, knots, degrees and kilograms where specified. Ground speed, airspeed and source fuel percentage have separate meanings. Derivatives use the observed interval between samples. A 30-second trailing window produces means, standard deviations, extrema and deviations from a local median. Circular differences handle north crossings. Adjacent valid positions give great-circle distance and interval speed. Other features compare vertical speed with altitude change and average reported fuel flow with the change in fuel mass. A recent-availability indicator distinguishes a channel dropout from a channel absent throughout a flight. [Feature implementation](../src/flight_analyzer/features.py) · [Input contract](telemetry.md)

Phase inputs include altitude relative to the first observation, both speed channels, vertical speed, pitch, throttle, recent airspeed change, trailing vertical speed and altitude rate. Mid-flight recordings may have an unsuitable altitude reference. The classifier abstains when both speed channels are absent or both motion and pitch evidence are missing. Training medians fill other gaps for classification and regression. Raw observations stay available for inspection. Feature selection excludes flight ID, source phase, event annotations, time-to-landing and future windows.

## Models and metrics

- **Phase.** Fixed rules use speed, relative altitude, vertical motion and throttle. A standardized logistic model and depth-six decision tree provide supervised baselines. The deployed random forest uses 80 trees, maximum depth 12, balanced subsample weights and at least three samples per leaf. It can learn phase-specific interactions between altitude and vertical speed. Metrics include macro precision, recall and F1, per-phase confusion counts and accuracy. A boundary match requires the same destination phase within 15 seconds, matched once. [Breiman, *Random Forests*, 2001](https://doi.org/10.1023/A:1010933404324)
- **Novelty detection.** Normal references are conditional on inferred phase. The largest absolute standardized deviation gives a phase Z-score baseline. The robust alternative uses median and scaled median absolute deviation. Feature-specific scale floors guard constant channels. Isolation Forest uses 80 trees and at most 256 samples per tree. PCA retains 90% of training variance and scores reconstruction error. Novelty LOF and a radial one-class SVM fit at most 1,200 randomly selected normal rows. These multivariate approaches use phase-standardized inputs. A global Z-score supplies an unconditioned baseline. [Liu, Ting and Zhou, *Isolation Forest*, 2008](https://doi.org/10.1109/ICDM.2008.17) · [Novelty estimators and score conventions](https://scikit-learn.org/stable/modules/outlier_detection.html)
- **Selection.** Each threshold is the 99th percentile of normal validation scores. Choose the detector with highest validation average precision (AP). Group consecutive observations scoring strictly above threshold and split gaps longer than the feature window. An event counts as detected if any in-interval sample is flagged. A predicted event is a false alarm if all its samples fall outside all injections. Duration spans first to last flagged observation. A singleton has zero observed span. Detection delay runs from injection start to first in-interval hit. Scores measure unusualness without probability calibration. [Average precision definition](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html)
- **Forecast.** Standardized ridge regression models the change over five seconds. Inputs are the phase-model features plus current fuel rate, its backward difference and roll. Add predicted change to the origin measurement and align the forecast to the observation exactly one horizon later. A missing origin measurement or missing target timestamp leaves a gap. Compare training mean, persistence and ridge using MAE, RMSE and R². Use persistence or ridge by normal validation MAE. A symmetric empirical interval adds and subtracts the 90th percentile of absolute errors on normal validation target rows. Serial dependence and changes in aircraft mix affect coverage. [Training and inference](../src/flight_analyzer/models.py)

## Results

| Phase model | Accuracy | Macro precision | Macro recall | Macro F1 | Boundary precision / recall |
| --- | ---: | ---: | ---: | ---: | --- |
| Fixed rules | .858 | .767 | .749 | .735 | .197 / .630 |
| Logistic regression | .971 | .965 | .976 | .970 | .631 / .935 |
| Decision tree | .975 | .976 | .965 | .970 | .739 / .917 |
| Random forest | .988 | .989 | .983 | .986 | .839 / .963 |

Approach recall was .919 across 508 rows. The random forest recovered all 204 landing rows. Throttle accounted for .319 of the forest's impurity importance. Scripted throttle settings make this signal unusually informative. With correlated inputs, this importance gives limited evidence about which sensors generalize to another aircraft. [Class metrics and feature importance](../experiments/benchmark.json)

| Detector | Validation AP | Test AP | Point F1 | Events hit / 42 | False events/hour |
| --- | ---: | ---: | ---: | ---: | ---: |
| Global Z-score | .527 | .492 | .435 | 27 | 3.28 |
| Phase Z-score | .582 | .525 | .457 | 28 | 3.66 |
| Phase median absolute deviation | .196 | .196 | .064 | 9 | 4.41 |
| Isolation Forest | .191 | .168 | .045 | 9 | 6.30 |
| PCA reconstruction | .507 | .478 | .370 | 25 | 3.78 |
| Local Outlier Factor | .494 | .470 | .343 | 25 | 5.04 |
| One-class SVM | .406 | .387 | .251 | 17 | 4.92 |

The selected phase Z-score had point precision .728, recall .333, false-positive rate .0129, trapezoidal PR AUC .523 and ROC AUC .819. It raised 63 alerts, with 29 false events. Median delay among the 28 detected injections was zero seconds at five-second sampling resolution. It detected all six missing-telemetry events, five of five trajectory offsets and zero of four pitch excursions. It found 16 of 24 events on the unseen plateau route and 12 of 18 on the familiar coastal route. False alerts were 6.65/hour on commuter flights and 0.52/hour on trainer flights. [Event categories, curves and subgroups](../experiments/benchmark.json)

| Target and units | Method | MAE | RMSE | Interval coverage |
| --- | --- | ---: | ---: | ---: |
| Altitude, ft | Training mean | 4,537.81 | 5,666.47 | — |
| | Persistence | 46.75 | 65.28 | — |
| | Ridge | 5.85 | 14.68 | .877 |
| Fuel flow, kg/h | Training mean | 186.18 | 201.60 | — |
| | Persistence | 5.76 | 21.86 | .893 |
| | Ridge | 6.95 | 21.76 | — |

Validation-selected interval half-widths were 10.66 ft and 12.96 kg/h. Fuel-flow ridge had a slightly smaller test RMSE despite higher MAE. The deployed method follows the previously specified validation MAE criterion. Absolute forecast residuals alone yielded AP .184 for altitude and .103 for fuel flow. The multichannel detector better ranked this mixture of categories. Fuel percentage alone cannot supply the kg/h target. [Forecast distributions and metrics](../experiments/benchmark.json)

### Sensitivity to the forecast horizon

We repeated the forecast comparison at 5, 15, 30 and 60 seconds using the same 32 training, 12 validation and 18 previously examined test flights. The script verifies the content digest and membership of every flight before fitting. Each horizon gets its own ridge fit with the same feature set, training-only scaling, regularization and sampling policy. All three methods are evaluated on identical observed origin–target pairs. Each method's interval half-width comes from its own 90th percentile absolute residual on normal validation target rows. The test includes injected disturbances. This sensitivity study does not select a new deployment horizon. [Executed results, including all interval widths, coverages, RMSE and R²](../experiments/horizons.json)

| Horizon | Valid test pairs per target | Altitude MAE in ft, persistence / ridge / mean | Fuel flow MAE in kg/h, persistence / ridge / mean |
| ---: | ---: | --- | --- |
| 5 s | 5,711 | 46.75 / 5.85 / 4,537.81 | 5.76 / 6.95 / 186.18 |
| 15 s | 5,675 | 137.84 / 18.24 / 4,551.71 | 11.67 / 15.11 / 186.54 |
| 30 s | 5,621 | 275.18 / 45.20 / 4,572.88 | 17.91 / 24.75 / 187.07 |
| 60 s | 5,513 | 554.69 / 116.45 / 4,616.46 | 25.80 / 36.58 / 187.84 |

Ridge reduced altitude MAE at every horizon. Over 60 seconds it captured much of the altitude trend, but error grew to 116.45 ft. Fuel-flow persistence retained lower MAE at every horizon. Ridge altitude interval coverage rose from 87.7% at five seconds to 89.6% at 60 seconds. Fuel-flow persistence interval coverage stayed between 89.3% and 90.0%. A longer horizon removes pairs near the end of each flight, so counts and target distributions differ slightly across horizons.

Reproduce the compact JSON and an offline interactive comparison with the following command. The top panels use logarithmic MAE axes to show the training-mean baseline alongside both time-dependent forecasts.

```bash
python scripts/benchmark_horizons.py --output work/horizons.json --html work/horizons.html
```

## Error analysis and future research

On clean commuter flight `sim-1736-1f88ffb2a439` at 110 seconds, the classifier correctly identified climb. A rapid vertical-speed change pushed the anomaly score to 12.55 above the 8.22 threshold. The false event spanned 105–110 seconds. On `sim-1734-24b67d80d654`, a pitch excursion with signed amplitude +8.16 degrees lasted 50 seconds from 490 to 540 seconds. Its peak score was only 3.42. The feature set uses pitch change, so a smooth excursion can produce small per-sample changes even with a sizeable total offset.

Position-derived speeds and fuel mass balance are particularly regular in this generator. Both profiles follow a single phase sequence. Missingness experiments cover brief drops in one channel. Aircraft and route variation here does not establish accuracy on independent flights, holding patterns, long gaps, different instrumentation or departures absent from a recording. Small per-category sample counts give imprecise comparisons. Peak feature deviations describe the data. Determining an aircraft's physical condition requires independent evidence.

Future experiments should add independent simulator runs, blind review of event intervals and aircraft-level holdouts. Evaluate pitch versus vertical motion across phases and measure false-alert uncertainty by resampling whole flights. Compare causal transition smoothing with its added delay. Before considering deep sequence models, measure whether broader normal training coverage narrows the inter-profile false-alert gap.

## Reproduction and handoff

From an installed checkout, run the following commands in a new experiment directory.

```bash
flight-intel train runs/study --config configs/experiment.json
flight-intel evaluate runs/study
flight-intel performance runs/study/benchmark.json runs/study/performance.html
```

The JSON records seeds, flight identifiers, package versions, settings, split membership, confusion matrices, score thresholds, curves, residual distributions, event counts and a model digest. The evaluator verifies the model digest and regenerates every flight in all three partitions. Each manifest entry includes a SHA-256 digest of the complete generated envelope, including ordered measurements, phase labels, event intervals, severity and configuration. The encoding uses compact UTF-8 JSON with sorted object keys. Floating-point values are rounded to seven decimal places in the channel's native units, with integral values and signed zero written as integers. Differences within a rounding bin deliberately compare equal. Values near a bin boundary may compare differently across scientific-library implementations. The evaluator refits the two auxiliary classification comparators on the verified original training split. Version-one benchmark JSON remains readable for reporting. Train a new run to obtain content-verified re-evaluation. Use a trusted locally trained joblib since deserialization executes Python object reconstruction. [Experiment code](../src/flight_analyzer/evaluation.py) · [Model persistence](https://scikit-learn.org/stable/model_persistence.html)

The recorded local CPU run used Python 3.14.7, scikit-learn 1.10.0, NumPy 2.5.5 and pandas 3.1.2. Dataset preparation and hashing took 1.30 s, training and calibration 1.66 s, and test evaluation 1.32 s. Median full analysis of a held-out flight took 43.4 ms. Raw dataframes occupied 2,989,599 bytes by pandas deep accounting. These are single-run timings. The memory figure excludes model state, features and interpreter overhead. [Benchmark record](../experiments/benchmark.json)

## Training on other labeled flights

Use a local JSON manifest for independently labeled JSON, CSV or Parquet flights. Declare one provenance class for the experiment (`measured`, `simulated` or `synthetic`), an explicit flight ID and path for each member, one reference `flight_phase` per observation, and reviewed event intervals for every flight. The manifest's provenance declaration applies to inputs without source metadata. Existing source or field provenance that contradicts the declaration rejects the run. Provider names can stay in the input source field.

The following example creates a small, runnable **synthetic** manifest. Replace its files and labels with reviewed telemetry to run the same workflow on another source. Keep imported recordings and outputs in local storage.

```python
import json
from pathlib import Path
from flight_analyzer.simulation import generate_flight

data = Path("work/manifest-demo")
data.mkdir(parents=True, exist_ok=True)
manifest = {"dataset": "synthetic", "splits": {"train": [], "validation": [], "test": []}}
for seed, split in enumerate(("train", "train", "validation", "test"), start=4000):
    flight = generate_flight(seed, anomalies=split != "train")
    name = f"flight-{seed}.json"
    (data / name).write_text(json.dumps(flight), encoding="utf-8")
    manifest["splits"][split].append({
        "path": name, "flight_id": flight["flight_id"],
        "parent_flight_id": flight["flight_id"], "events": flight["events"]
    })
(data / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
```

```bash
flight-intel train work/labeled-run --manifest work/manifest-demo/manifest.json
flight-intel evaluate work/labeled-run --manifest work/manifest-demo/manifest.json
flight-intel performance work/labeled-run/benchmark.json work/labeled-run/performance.html
```

Paths resolve relative to the manifest. Each event needs a nonempty `category` and inclusive `start_s` and `end_s` in the normalized flight's time coordinates. Bounds must lie within the flight and cover an observation. An explicit empty list marks a flight reviewed as normal. Embedded nonempty event labels must agree. Training needs normal flights showing at least two reference phases. Validation and test each need both normal and anomalous observations to assess discrimination. Use all seven phases when a seven-class macro average is desired. A detector without enough observed validation features for calibration is excluded. A missing forecast target is omitted.

Every entry needs a stable `parent_flight_id` or `sortie_id` referring to the original mission. Supply it in the manifest, envelope, metadata or a constant input column. A single file containing one complete flight can use its flight ID. Give distinct fragments their own file-level flight IDs and the same parent ID. The loader rejects contradictory identities and parent missions spanning two partitions. When the aircraft ID and absolute timestamps are available, it also rejects intersecting UTC intervals for the same aircraft across partitions, including a shared endpoint. Relative times alone cannot establish that two fragments were collected together. Disjoint fragments with incorrect parent labels can still leak across partitions. Check the source mission logs when assigning IDs.

The optional manifest `config` object accepts `seed`, `trees`, `window_s`, `horizon_s` and `normal_quantile`. The run records identities, settings, event intervals, phase-label digest, source digest and normalized telemetry fingerprint for each flight. Repeated flight IDs, paths, raw digests or identical canonical model inputs also reject the manifest. Re-evaluation checks the model digest and the manifest-derived records before computing scores. Existing curated manifests can be migrated by adding the parent IDs and training in a new run directory. [Manifest implementation](../src/flight_analyzer/curated_experiment.py)
