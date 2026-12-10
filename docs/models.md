# Multivariate Time-Series Machine Learning for Flight Telemetry Anomaly Detection and Flight Performance Analytics

Technical research report for Flight Path Analyzer 3.0. This is an engineering study of offline post-flight analysis.

## Abstract

A seven-phase random forest achieved 0.996 macro F1 on 18 held-out synthetic flights. Fixed rules achieved 0.728. The selected phase-specific z-score detector flagged 27 of 42 injected events and raised 22 false events over 8.51 hours. A regression tree predicted altitude five seconds ahead with 5.12 ft mean absolute error, compared with 45.38 ft for persistence. On an independently collected Cessna flight the same forest reached 0.241 macro F1 across five comparable phases. Differences between simulator and measured performance limit the conclusions to the cohorts evaluated. [Synthetic benchmark](../experiments/benchmark.json) · [Independent measured-flight evaluation](research/independent-transfer.md)

## Problem and research objectives

Vertical speed, pitch, speed and fuel flow change together through a flight. A single global cutoff can flag routine transitions and miss a gradual sensor offset. An analyst needs to know when a deviation occurred, which observations contributed and how common similar observations were within the recorded phase. The experiments examine three questions.

1. How well do learned phases and transition boundaries generalize to other complete flights?
2. How do phase-aware statistical scores and multivariate novelty models compare, and how does aircraft-type calibration affect false alerts and event recall?
3. Can causal, direct forecasts improve on persistence across six physical channels, and do their residuals help distinguish labeled disturbances?

## Data, processing and experimental design

The generator supplies correlated sensor noise, seven scripted phase labels, exact inclusive anomaly windows and two fictional aircraft profiles. Durations vary by seed. The plateau route occurs only on test flights. Every fifth validation or test flight is clean. The splits and model selection protocol were fixed before the reference test evaluation. Samples from a given flight share noise, dynamics and operational settings, so every flight belongs to one partition. [Simulation](simulation.md) · [Validation protocol](model-selection.md)

| Partition | Seed range | Flights | Samples | Injected events | Role |
| --- | --- | ---: | ---: | ---: | --- |
| Training | 9841–9872 | 32 | 11,233 | 0 | Fit models, phase references and imputation |
| Validation | 9873–9884 | 12 | 3,919 | 27 | Select models and calibrate thresholds and intervals |
| Final test | 29841–29858 | 18 | 6,146 | 42 | Score locked settings, including the plateau route |

Ingestion normalizes units and timestamp origins while retaining source identity, provenance and data-quality findings. The reference experiment uses original observations at five-second cadence. A nonmonotonic clock rejects feature extraction. Missing samples stay unavailable. A missing measured vertical speed can be derived from altitude for a phase input. A vertical-speed forecast requires an observed vertical speed at its origin. Canonical hashes cover source measurements, labels, events and generation settings. [Processing and data contract](../src/flight_analyzer/telemetry.py)

## Feature engineering

Backward differences use actual elapsed time. Trailing windows supply level, variation, extrema and deviations from recent medians. Longitude wrap and angular differences respect circular geometry. Displacement uses the haversine formula. Signed curvature uses the change between incoming and outgoing geodesic courses at the shared fix, divided by the mean length of the adjacent segments in nautical miles. Stationary or missing segments have undefined curvature. Detector inputs include the difference between measured and altitude-derived vertical speed, airspeed–ground speed difference, fuel-flow consistency, previous channel availability, pitch deviation and pitch relative to an approximate airspeed-based climb angle. Relative-to-start altitude cancels a constant altitude offset but can be misleading on partial flights. [Feature implementation](../src/flight_analyzer/features.py)

## Models and metrics

* **Phase.** The rule baseline uses speed, throttle, climb rate and height relative to the first fix. Compare logistic regression, a depth-six decision tree, boosted trees and a class-weighted random forest. A six-trial grid crosses minimum leaf sizes 3 and 8 with confirmation delays of 0, 5 and 10 seconds. A delayed change needs consecutive matching predictions and resets across gaps or unsupported data. The selection objective weights validation macro F1 at 65% and boundary F1 at 35%. Boundaries match one-to-one by destination phase within 15 seconds.
* **Events.** Compare global z-score, by-phase z-score, by-phase MAD, Isolation Forest, local outlier factor in novelty mode, one-class SVM and PCA reconstruction error. Train on normal flights, condition novelty inputs on the inferred phase and rank methods by validation average precision (AP). Missing features take the neutral standardized value for multivariate estimators, subject to a minimum feature-coverage check. Calibrate each 99th percentile using normal validation scores. When an aircraft type has two qualifying validation flights and 100 normal scores, apply its own cutoff. Unknown or sparse types use the pooled cutoff. Adjacent exceedances form one event until an unflagged sample or long gap. Count an injection hit on the first overlapping flagged observation. Count a false event when every flagged observation falls outside all labeled intervals. [Isolation Forest](https://doi.org/10.1109/ICDM.2008.17) · [Novelty scoring conventions](https://scikit-learn.org/stable/modules/outlier_detection.html)
* **Forecasts.** At each exact origin–target separation compare the historical training mean, persistence, standardized ridge, a regression tree and gradient-boosted trees. Fitted regressors predict the change from the last observation of the target. Inputs are altitude relative to the start, distinct air and ground speeds, vertical speed, current pitch, throttle, trailing motion features, fuel flow and roll. Estimate each interval half-width as the 90th percentile of absolute errors on normal validation target rows. Select by validation MAE, then score the same available test pairs. Empirical intervals assume errors resembling the validation population. [Training and inference](../src/flight_analyzer/models.py) · [Ensemble methods](https://scikit-learn.org/stable/modules/ensemble.html)

## Results

### Flight phase

| Method | Accuracy | Macro F1 | Transition precision | Transition recall |
| --- | ---: | ---: | ---: | ---: |
| Rules | 0.857 | 0.728 | 0.178 | 0.630 |
| Random forest, raw | 0.996 | 0.996 | 0.922 | 0.991 |
| Random forest, 5 s confirmation | 0.980 | 0.963 | 0.973 | 0.991 |
| Logistic regression | 0.979 | 0.975 | 0.595 | 0.954 |
| Decision tree | 0.987 | 0.985 | 0.853 | 0.917 |
| Gradient boosting | 0.986 | 0.983 | 0.686 | 0.972 |

Validation selected a minimum leaf size of three and zero seconds of confirmation. Applying five seconds of confirmation improved test boundary precision from 0.922 to 0.973 and reduced row macro F1 from 0.996 to 0.962 as labels changed later. Approach had F1 0.981 over 566 observations. Scripted throttle and mission dynamics can make phase boundaries unusually distinct in this simulation. [All trials, class scores and confusion matrices](../experiments/benchmark.json)

### Anomaly detection

| Detector | Validation AP | Test AP | Point F1 | Events hit / 42 | False events per hour |
| --- | ---: | ---: | ---: | ---: | ---: |
| Global z-score | 0.488 | 0.538 | 0.463 | 26 | 2.11 |
| Phase z-score | 0.557 | 0.634 | 0.498 | 27 | 2.58 |
| Phase MAD | 0.167 | 0.272 | 0.212 | 13 | 5.17 |
| Isolation Forest | 0.140 | 0.195 | 0.031 | 9 | 4.35 |
| PCA | 0.475 | 0.555 | 0.417 | 26 | 3.41 |
| Local outlier factor | 0.433 | 0.538 | 0.422 | 27 | 4.46 |
| One-class SVM | 0.367 | 0.454 | 0.371 | 22 | 3.29 |

The phase z-score produced point precision 0.808, recall 0.360, PR AUC 0.633 and ROC AUC 0.892. Median delay on detected injections was zero sampled seconds. The profile-specific cutoffs flagged 27/42 events at 2.58 false alerts per hour. The pooled cutoff applied to the **same scores** flagged 30/42 at 3.29 false alerts per hour. These thresholds trade event sensitivity for fewer false alarms. The profile-specific detector found 19/21 trainer events and 8/21 commuter events. It detected one of four pitch excursions, zero of four drifts and all six airspeed oscillations. The largest standardized contributing features and their learned reference values are available within each event. Such associations describe evidence within a recording and do not establish the cause of a fault.

The separate rolling-threshold study tested a local phase-aware reference on two further synthetic cohorts. It overlapped 22/42 mixed injections versus 30/42 for the frozen phase z-score. On a distinct sustained-change challenge it raised fresh alerts on 8/16 airspeed drifts and 5/16 pitch excursions, compared with 7/16 and 2/16 for the frozen detector. Its false-alert frequency rose from 2.88 to 3.75 events/hour on that challenge. [Study design, coverage and event delays](rolling-detector.md)

### Expected telemetry

Validation selected the regression tree for each five-second target. Interval coverage below is the fraction of scored test observations falling inside the corresponding symmetric validation interval.

| Target | Unit | Scored rows | Tree MAE | Persistence MAE | Tree RMSE | 90% interval coverage |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Altitude | ft | 6,128 | 5.120 | 45.381 | 11.428 | 90.4% |
| Fuel Rate | kg/h | 6,128 | 5.529 | 5.604 | 18.300 | 90.7% |
| Airspeed | kt | 6,128 | 1.023 | 1.614 | 1.860 | 89.7% |
| Ground Speed | kt | 6,128 | 1.036 | 1.612 | 1.459 | 90.7% |
| Vertical Speed | ft/min | 6,128 | 54.811 | 67.898 | 98.033 | 89.3% |
| Pitch | deg | 6,048 | 0.517 | 0.593 | 0.779 | 89.5% |

On the held-out flights, AP from the six individual absolute forecast residuals ranged from 0.123 to 0.205. The selected multivariate detector scored 0.634. The benchmark records each target's residual histogram, calibration half-width, R², RMSE, MAE and coverage for all five methods. [Forecast and anomaly scores](../experiments/benchmark.json)

### Does adding forecast error improve detection?

A separate cohort of 18 previously unused synthetic flights contained 42 injections over 8.39 hours. We fixed the deployed model and its original validation calibration, then compared all methods on 6,041 jointly scorable observations. The detector margin subtracts the aircraft-type cutoff from the raw score. The residual method takes the largest absolute forecast error after scaling each channel by its empirical interval half-width. The combined score takes the larger of the two validation-scaled margins. It uses a new cutoff derived solely from clean observations in the original validation set. [Protocol](model-selection.md#separate-residual-fusion-experiment)

| Method | Average precision | Point recall | Labeled events detected | False events/hour |
| --- | ---: | ---: | ---: | ---: |
| Detector margin | 0.651 | 0.446 | 29/42 | 3.22 |
| Maximum forecast residual | 0.206 | 0.013 | 5/42 | 4.65 |
| Combined maximum | 0.565 | 0.294 | 21/42 | 3.93 |

Adding the six forecast residuals with this fixed rule reduced event recall and raised false-alert frequency. The application continues to display forecast errors alongside the selected detector's independent event score. [All metrics and fresh flight hashes](../experiments/residual-fusion.json)

### Sensitivity to the forecast horizon

At 5, 15, 30 and 60 seconds the selected altitude estimator had MAE of 5.12, 14.16, 32.38 and 80.66 ft. The corresponding fuel-flow MAEs were 5.53, 9.21, 12.88 and 15.24 kg/h. The separate horizon study refits every target and estimator at each horizon. These horizons share a test sample of flights and represent sensitivity on that cohort. [All 120 method–target–horizon results](../experiments/horizons.json)

## Independent evaluation, limitations and future research

The independently acquired NGAFID Cessna 172S recording provides expert-informed phase labels. Of 3,781 observations, 3,060 mapped to five comparable classes. The synthetic-trained forest scored 0.241 macro F1 and fixed rules scored 0.464. Five-second altitude MAE was 13.75 ft versus 18.02 ft for persistence, while the nominal 90% altitude interval covered 57.9%. The ALFA UAV corpus provides a different evaluation signal through physically flown, provider-commanded failure intervals. The selected synthetic phase z-score had a 93.73% false-positive rate there. Alert overlap can occur simply because a detector remains above threshold before a failure starts. The external evaluation reports onset and overlap separately. [Acquisition, exact label mapping and independent results](research/independent-transfer.md) · [Executed transfer metrics](../experiments/external-transfer.json)

Seven-class synthetic scores rely on scripted labels, repeated dynamical relationships and two aircraft profiles. A single measured reference sortie limits independent phase conclusions. The classifier can produce plausible labels even when input distributions have shifted. A generated fuel-flow relationship involves a simulator-specific throttle response, and synthetic intervals can under-cover measured data. The modest synthetic event count gives limited precision for category rates. Future work should reserve independent labeled missions for measured calibration, evaluate coverage at the flight and profile level, add sustained drift scenarios and compare event onset delay on higher-frequency recordings. The present CPU study prioritizes empirical reference distributions, tabular trees and measured transfer before sequence networks. This technical report describes offline research software.

## Reproduction and handoff

Install the project and reference dependencies, then run the commands below. Generated model binaries stay local. Trusted joblib loading requires the same scikit-learn version as training. The evaluator verifies the model digest and the regenerated full-flight hashes before refitting auxiliary comparators on the original training split. Precision for float-valued source digests is seven decimal places in the channel's units. [Reference versions](../experiments/reference-constraints.txt) · [Experiment implementation](../src/flight_analyzer/evaluation.py)

```bash
flight-intel train work/reference --config configs/experiment.json
flight-intel evaluate work/reference
flight-intel performance work/reference/benchmark.json work/reference/performance.html
python scripts/benchmark_horizons.py --reference work/reference/benchmark.json --output work/horizons.json --html work/horizons.html
python scripts/benchmark_residuals.py work/reference --output work/residual-fusion.json
```

The reference run used Python 3.14.7, scikit-learn 1.10.0, NumPy 2.5.5 and pandas 3.1.2. Training and calibration took 7.32 seconds, evaluation took 4.75 seconds and median analysis latency was 63.7 ms per test flight on the reference machine. Source dataframes occupied 3,037,864 bytes by pandas deep accounting. Features, model state and interpreter allocations are additional. Timings vary with hardware and load. A second independent training run reproduced all numeric metrics, split hashes, thresholds and selections. The earlier two-target study remains accessible in the archive. Compatible format-1 bundles replay their original feature sets and evaluation metrics. [Original benchmark](../experiments/benchmark-v2.json) · [Original horizon study](../experiments/horizons-v2.json)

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

## Extensions using measured recordings

The follow-up evaluates frozen forecasts across 1 s and 5 s input cadence and 5 s and 15 s horizons on fixed-wing UAV, Cessna and Cirrus recordings. A separate interval fuel study uses later, whole-flight transport-aircraft records for final evaluation. The reference-label workflow lets future studies reserve missions before annotation and audit phase, transition and event agreement before training. [Forecast intervals](research/measured-forecasts.md) · [Fuel instrumentation and interval prediction](research/measured-fuel.md) · [Independent annotation](annotations.md)
