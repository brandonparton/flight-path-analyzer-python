# Transfer to independently labeled, measured aircraft telemetry

The frozen synthetic-trained classifier scored 28.2% accuracy on comparable phases of a measured Cessna 172S circuit-training flight. The fixed rules scored 64.4%. On measured fixed-wing UAV fault experiments, the selected phase z-score detector raised 409 false events per flight-hour. These results identify substantial transfer errors that synthetic testing alone did not expose. The two studies use different aircraft, instruments, reference labels and tasks. [Executed results](../../experiments/external-transfer.json)

![Phase recall on the Cessna circuit flight and precision–recall curves on the ALFA UAV sequences](external-transfer.png)

## Reproduce

Use the reference dependency constraints and an unused output directory. The first invocation downloads the 272 MB ALFA processed archive and one 1.19 MB Cessna CSV into the specified cache without an account. Later runs verify and reuse those bytes. Both benchmarks apply an already trained bundle. The JSON includes its SHA-256, model version, seed, scikit-learn version and input checksums. The reference artifact evaluates model format 2, seed 9841 and a five-second horizon. [Reference constraints](../../experiments/reference-constraints.txt)

```bash
flight-intel train work/reference --config configs/experiment.json
python scripts/benchmark_external.py --model work/reference/model.joblib --cache work/external-cache --output work/external-transfer.json
python scripts/plot_external.py work/external-transfer.json work/external-transfer.html
```

Optional PNG capture uses the browser extra and an installed Chromium browser, for example by adding `--png work/transfer.png --channel msedge` to the plot command. A trusted, local, synthetic-trained bundle is required. The benchmark does no fitting, tuning or model selection on either external source. [Dataset readers](../../src/flight_analyzer/external_sources.py) · [Experiment](../../src/flight_analyzer/external_validation.py)

Open either source in the local analyzer by exporting an individual recording. NGAFID's original six-category labels are available in the additional `reference_phase` column. ALFA's provider fault intervals are stored with the Parquet metadata. The NGAFID file has no reviewed anomaly labels.

```bash
python scripts/import_external.py --cache work/external-cache ngafid work/cessna-53438.parquet
python scripts/import_external.py --cache work/external-cache list-alfa
python scripts/import_external.py --cache work/external-cache alfa carbonZ_2018-10-18-11-04-00_engine_failure_with_emr_traj work/alfa-example.parquet
flight-intel report work/alfa-example.parquet work/alfa-example.html --model work/reference/model.joblib
```

## Researcher-labeled Cessna phases

Lyu, Thapa and Desell describe manually labeling one-second observations, with aviation experts consulted for ambiguous cases. Their paper describes six Cessna 172S flights. The pinned repository contains one complete labeled CSV for flight 53438 and additional sparse training subsets. This study uses the complete flight once. The six distinct CSV-code counts match Table II for that flight. Its Garmin channels include recorded true airspeed, ground speed, vertical speed, heading, pitch and roll. The release contains calculated AGL altitude. Fuel fields have no documented mass-flow conversion here. [Study and definitions, Tables I–II](https://www.se.rit.edu/~travis/papers/2024_IEEE_WCCI_ms_som.pdf) · [Pinned data directory](https://github.com/zimenglyu/Minimally-Supervised-SOM/tree/b8bf3ebb52c9ecc4273fe77804f4c91831702f4a/Datasets)

| Source code and class | Samples | App comparison |
| --- | ---: | --- |
| 0 taxi | 1,333 | Ground |
| 1 takeoff | 16 | Takeoff |
| 2 initial climb | 780 | Climb |
| 3 approach | 877 | Approach |
| 4 landing | 54 | Landing |
| 5 en route | 721 | Excluded from phase scores. This broader category cannot independently identify cruise or descent. |

The phase report counts every prediction on the 3,060 comparable rows, including predictions outside those five classes. The confusion matrix keeps all possible output classes. Transition matching uses a 15-second tolerance within continuous comparable intervals. The selected model matched 10 of 27 annotated transitions and proposed 217. The rules matched 9 and proposed 207. For the trained model, ground and landing recall were both zero. The 16 takeoff samples contribute little evidence by themselves. This flight contains repeated circuits, has no reported throttle channel and supplies AGL altitude, while the training generator supplied throttle and synthetic MSL heights. These are candidate sources of error. The experiment does not isolate their effects. [Executed phase counts and confusion matrices](../../experiments/external-transfer.json)

| Model | Accuracy | Five-class macro F1 | Transition precision |
| --- | ---: | ---: | ---: |
| Rules | 64.44% | 0.464 | 4.35% |
| Selected supervised classifier | 28.17% | 0.241 | 4.61% |

## Forecasts against logged Cessna telemetry

Each row represents 3,776 origin/target pairs exactly five seconds apart on the source clock. The validation-selected decision tree used observations through the origin. Coverage is the fraction inside the model's nominal 90% synthetic-calibrated interval. AGL height comes from the data provider and depends on terrain and the aircraft's position. Ground speed and true airspeed remain separate. No fuel-rate benchmark was possible on a compatible mass basis. [Forecast residual histograms, errors and units](../../experiments/external-transfer.json)

| Target | Persistence MAE | Decision tree MAE | Interval coverage |
| --- | ---: | ---: | ---: |
| AGL height, ft | 18.02 | 13.75 | 57.9% |
| True airspeed, kt | 1.88 | 2.21 | 66.8% |
| Ground speed, kt | 2.01 | 1.92 | 72.8% |
| Vertical speed, ft/min | 121.88 | 122.85 | 64.6% |
| Pitch, degrees | 0.99 | 1.83 | 30.5% |

## ALFA fault events

Azarakhsh Keipour, Mohammadreza Mousaei and Sebastian Scherer recorded a Carbon-Z fixed-wing UAV during controlled experiments. Their processed sequences cover portions of autonomous flight. Fault status comes from independent experiment instrumentation. Some scenarios include a change in the commanded flight path after the fault. The observations therefore include the vehicle response and, in some cases, the controller response. The data support retrospective detection of documented events and provide no evidence about spontaneous mechanical failures in passenger aircraft. [ALFA dataset and sequence table](https://theairlab.org/alfa-dataset/) · [ALFA research paper](https://doi.org/10.1177/0278364920966642) · [Companion study](https://doi.org/10.1109/ICRA.2019.8794286)

The adapter retains every HUD sample. It converts registered speeds from m/s to kt, height from metres MSL to feet, vertical rate from m/s to ft/min and ROS throttle fraction to percent. Each position uses the latest preceding GNSS message within 0.5 seconds. Zero reported airspeed on these airborne clips remains visible in the raw field and becomes missing in the model input. Fault channels and sequence identities never enter the feature matrix. The first active provider status defines onset. Simultaneous channels count as one affected sequence. The positive interval ends at the last HUD observation. One sequence explicitly lacks ground truth and is excluded from every detection score. [ROS VFR HUD field definitions](https://github.com/mavlink/mavros/blob/0.28.0/mavros_msgs/msg/VFR_HUD.msg) · [Archive table and provider documentation](https://doi.org/10.1184/R1/12707963.v1)

The 46 evaluated clips contain 11,956 records, including 1,970 at or after onset. Ten clips are explicit no-fault controls. Total exposure is 1.304 hours. An overlap credits any threshold crossing during a labeled interval. A new alert requires the *start* of a contiguous alarm inside the interval. An alarm already active at onset can earn overlap credit while failing the new-alert criterion. False events/hour counts entire alarm groups with no labeled overlap divided by total observation hours. Pointwise FPR uses scorable normal rows. Precision and recall count unscored positive observations as missed. [Per-sequence outcomes and scoring rules](../../experiments/external-transfer.json)

| Frozen synthetic threshold | Average precision | Point recall | Point FPR | False events/hour | Overlaps / 36 | New alerts / 36 | Median new-alert delay |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Phase z-score, selected | 0.186 | 95.84% | 93.73% | 409.5 | 36 | 19 | 8.33 s |
| Isolation Forest | 0.180 | 5.18% | 2.83% | 144.9 | 12 | 12 | 1.42 s |
| Phase MAD | 0.161 | 48.68% | 48.98% | 1,396.3 | 36 | 35 | 0.70 s |

## Retrospective threshold recalibration

After observing poor transfer, we tested a separate intervention. We froze all feature transforms, classifiers and detector scores. For each of five provider collection dates, we took the 99th percentile of finite scores from **entire no-failure control clips on the other four dates**. Longer controls contribute more observations. This gives a separate threshold for each detector and held-out date. Every held-out clip is scored once. Four clips named July 30 have July 21 ROS timestamps. Grouping all July 30 named clips together and verifying that no observed UTC date crosses folds protects against splitting either recording clock's group. Each training fold has six to nine controls. These clips share one airframe and site. [Fold assignments, discrepancies, cutoffs and per-day metrics](../../experiments/external-calibration.json)

```bash
python scripts/calibrate_alfa.py --model work/reference/model.joblib --cache work/external-cache --output work/external-calibration.json
```

| Detector | Frozen → recalibrated held-out control FPR | Frozen → recalibrated new alarms / 36 faults | Median delay for recalibrated detections | Recalibrated control alarm starts/hour |
| --- | ---: | ---: | ---: | ---: |
| Phase z-score | 95.36% → 1.05% | 19 → 20 | 0.88 s | 71.7 |
| Isolation Forest | 2.33% → 2.04% | 12 → 11 | 1.98 s | 130.3 |
| Phase MAD | 58.23% → 1.27% | 35 → 14 | 1.60 s | 97.7 |

Control FPR here uses only the ten complete controls. The primary transfer table also uses normal observations before fault onset, producing a different FPR denominator. Total control exposure is nine minutes and 12 seconds, so a few alarm groups substantially change the hourly rate. The phase z-score improvement suggests recalibration can reduce near-continuous false alarms on this airframe. The remaining alarm rate, small control exposure, shared site and retrospective choice of study design limit deployment claims. Freeze a calibrated model before acquiring a separate campaign for prospective assessment. [Secondary experiment implementation](../../src/flight_analyzer/external_calibration.py)

## Source rights and checksums

| Input | Version | SHA-256 |
| --- | --- | --- |
| CMU KiltHub ALFA processed.zip | DOI 10.1184/R1/12707963.v1, file 24095870 | `02562756b9428aa24fbd27105f91687b38541ced8d5432766c14176573d0b4c9` |
| NGAFID flight_53438_labelled.csv, Lyu et al. | Git commit `b8bf3ebb52c9ecc4273fe77804f4c91831702f4a` | `91824a8d910b53f201644b416fcfa65c6ba9ad56e9fb28c36ec12165cf421c17` |

The KiltHub version record designates CC BY 4.0. The authors' README separately names CC0. This project credits all three creators, cites both requested publications and identifies unit conversions, channel selection and alignment as modifications. The recorded summary, validation code and chart are distributed here. Users obtain raw bytes from the provider. [Versioned license metadata](https://api.figshare.com/v2/articles/12707963/versions/1) · [Authors' README](https://ndownloader.figshare.com/files/24098639) · [CC BY 4.0 terms](https://creativecommons.org/licenses/by/4.0/)

The RIT authors explicitly release preprocessed CSVs for research. Their pinned repository carries the BSD 3-Clause license, including its copyright retention, disclaimer and non-endorsement conditions. No broader rights are assumed for other NGAFID recordings. This repository distributes the adapter and aggregate statistics. [Pinned license](https://github.com/zimenglyu/Minimally-Supervised-SOM/blob/b8bf3ebb52c9ecc4273fe77804f4c91831702f4a/LICENSE) · [Authors' data availability statement](https://www.se.rit.edu/~travis/papers/2024_IEEE_WCCI_ms_som.pdf)

## Extending the evidence

1. Select source flights and record their permissions, aircraft, altitude/speed references, clock, file digest and parent sortie identifiers. Reserve test parents before inspecting model outputs. Keep all clips from a parent together. Aircraft and field-day holdouts provide additional checks.
2. Write phase definitions and observable start/end criteria before reviewing flights. Two reviewers can label chronological telemetry independently while blinded to model predictions. Store relative seconds, label, evidence channel, reviewer ID and uncertainty for each interval. Retain both original reviews and an adjudicated version. Report inter-reviewer agreement and transition timing disagreements.
3. Preserve null/unreviewed phase intervals and uncertain events. Reviewers should explicitly affirm no observed events before assigning an empty event list. A partially labeled flight can support a masked evaluation like this study. Curated training requires complete phase labels and reviewed event coverage.
4. Build a versioned curated manifest of eligible flights, document the crosswalk and keep all transformations and threshold selection within training/validation parents. Record denominators, flight hours, per-class results and both onset and overlap metrics. A future evaluation should include independent reviewed cruise and descent and more takeoff observations. [Curated training and manifest requirements](../models.md)
