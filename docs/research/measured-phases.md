# Flight phase classification when recorder channels are missing

On 18 newly generated test flights, removing throttle reduced the reference random forest's seven-class macro F1 from 0.993 to 0.383. Retraining without throttle recovered 0.977. A second forest using physical motion features scored 0.974 with or without throttle. On the measured Cessna 172S circuit flight, the motion forest recognized 77.97% of comparable labels, against 28.17% for the reference forest and 64.44% for the existing rules. Its 214 proposed phase changes included just 21 matches to 27 labeled changes. Phase recognition and boundary timing remain separate problems. [Executed results](../../experiments/measured-phases.json)

![Recall for each of five comparable phases on the recorded Cessna flight](measured-phase-recall.png)

## Protocol

The experiment compares five fixed candidates. All fitting and missing-feature medians use the 32 original synthetic training flights (11,233 rows). The 12 original validation flights (3,919 rows) retain their original role. The production forest's settings had already been selected using those validation flights. For a fresh test, the generator uses seeds 834201–834218, with no overlap with any train, validation or previous benchmark seed. The 18 flights (5,658 rows) contain trainer and commuter profiles, controlled anomalies in a subset, and a plateau route absent from training. Every flight belongs to exactly one split. The result records IDs, content digests, seed, route, profile and row counts. [Reference experiment](../../experiments/benchmark.json) · [Generator and split implementation](../../src/flight_analyzer/evaluation.py)

Synthetic evaluation covers full telemetry, absent throttle, and absent throttle and airspeed together. Each channel is removed **before** constructing derivative and rolling features. On measured data the model sees the file's recorded channels at the native one-second cadence. Negative speed readings are excluded from the study's input copy. Inference uses the same definition of valid observations as the reference phase model. A prediction requires both a horizontal speed and evidence about vertical motion or attitude. Other rows receive an unknown phase. Reference phase labels, absolute mission time, route, aircraft identity, future values and fault annotations are excluded from model features. The train and synthetic test cadence is five seconds. [Study implementation](../../src/flight_analyzer/phase_transfer_study.py)

| Candidate | Inputs and estimation |
| --- | --- |
| Reference rules | Existing sequential threshold tests use speed, height relative to the first fix, vertical speed and throttle. Missing throttle prevents the configured takeoff and landing conditions from firing. |
| Reference forest | Existing nine-feature, synthetic-trained classifier, with its original training medians. |
| Motion rules | A fixed alternative using ground speed, height relative to a slow initial fix, climb rate and recent ground movement. For example, accelerating from below 45 kt, within 150 ft of the initial field height, is evidence considered for takeoff. These exploratory constants address simulated trainer and commuter operations. |
| No-throttle forest | Retrain on the eight reference features other than throttle. Keep the reference forest's hyperparameters. |
| Motion forest | Retrain using departure-height change, separate airspeed and ground speed, observed or altitude-derived vertical rate, trailing vertical rate, pitch, ground-speed change, trailing ground-speed minimum and maximum, and ground-referenced flight-path angle. |

Height relative to the initial fix is available to the motion candidates only when the first reported ground speed is at most 30 kt. It uses the field height at departure as a proxy throughout the recording. A flight beginning aloft, a large destination elevation difference, or terrain variation can limit that proxy. Ground-referenced flight-path angle uses vertical rate and horizontal ground speed converted to common units and requires at least 25 kt ground speed. The rolling windows cover the preceding 30 seconds. All three forests use 80 trees, maximum depth 12, minimum leaf size 3, balanced subsample weights and seed 9841. The reference experiment selected zero seconds of additional phase confirmation. The two exploratory forests inherit that setting. The fixed candidates and fresh seed range were chosen before evaluating this comparison.

## Synthetic validation and test

Values are seven-class macro F1. Each column independently evaluates all rows from the same whole-flight set with the stated channels removed.

| Candidate | Validation, full | Validation, no throttle | Validation, neither throttle nor airspeed | Fresh test, full | Fresh test, no throttle | Fresh test, neither throttle nor airspeed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Reference rules | .721 | .539 | .467 | .737 | .559 | .476 |
| Reference forest | .995 | .380 | .342 | .993 | .383 | .345 |
| Motion rules | .753 | .753 | .753 | .769 | .769 | .769 |
| No-throttle forest | .984 | .984 | .896 | .977 | .977 | .897 |
| Motion forest | .983 | .983 | .982 | .974 | .974 | .976 |

The ablation isolates the value of retraining without throttle for these simulator profiles. Simply omitting the channel at inference steers the reference model through splits learned from synthetic throttle signals, using its training median in their place. Full telemetry favored the reference forest. The motion forest retained high aggregate F1 with both channels absent, using ground movement and vertical telemetry that remained available. Its largest synthetic training impurity importances were initial-field-relative height (0.188), vertical rate (0.153), trailing vertical rate (0.140) and ground-speed change (0.126). These are training split statistics. Correlated predictors can share importance and the values do not assign causal responsibility to a feature.

## Retrospective measured evaluation

Lyu, Thapa and Desell published one complete manually labeled Cessna 172S circuit-training flight with their study. Their 3,781 one-second labels include 1,333 taxi, 16 takeoff, 780 initial climb, 877 approach, 54 landing and 721 en route observations. The first five source categories map to ground, takeoff, climb, approach and landing. En route covers a broader set of conditions, so its 721 rows receive predictions but are excluded from scoring. The confusion matrices retain all possible predictions on the 3,060 comparable rows. Transitions are matched one-to-one within 15 seconds by destination phase and within consecutive mapped intervals. This recording supplies calculated AGL height and Garmin TAS and ground speed, with no recorded throttle channel. Two negative TAS readings were masked. [Source study and taxonomy](https://www.se.rit.edu/~travis/papers/2024_IEEE_WCCI_ms_som.pdf) · [Pinned data release](https://github.com/zimenglyu/Minimally-Supervised-SOM/tree/b8bf3ebb52c9ecc4273fe77804f4c91831702f4a/Datasets) · [Release rights, schema and previous evaluation](independent-transfer.md)

| Candidate | Accuracy | Five-class macro F1 | Transitions matched / 27 | Transitions proposed |
| --- | ---: | ---: | ---: | ---: |
| Reference rules | 64.44% | .464 | 9 | 207 |
| Reference forest | 28.17% | .241 | 10 | 217 |
| Motion rules | 67.42% | .546 | 9 | 183 |
| No-throttle forest | 70.72% | .548 | 22 | 531 |
| Motion forest | 77.97% | .600 | 21 | 214 |

| Mapped phase | Labeled rows | Motion forest recall | Motion forest precision |
| --- | ---: | ---: | ---: |
| Ground | 1,333 | 83.95% | 100.00% |
| Takeoff | 16 | 81.25% | 6.22% |
| Climb | 780 | 72.69% | 92.05% |
| Approach | 877 | 73.43% | 96.26% |
| Landing | 54 | 79.63% | 20.38% |

The motion forest recognized 13 of 16 takeoff samples but also predicted takeoff on 100 ground, 79 climb and 17 approach observations. Of its 214 proposed transitions only 9.81% matched an annotated change. The no-throttle forest matched one additional change while proposing 317 more transitions than the motion forest. Many consecutive observations refer to the same maneuver. Treat each flight as the unit of new evidence when extending this study. [Full confusion matrices, transition counts and per-class metrics](../../experiments/measured-phases.json)

## Limitations and reproduction

The study builds on earlier examination of this Cessna recording, including its labels and the reference model's errors. The candidates were fixed before this execution, and the measured labels enter only at final scoring. This is a retrospective evaluation on one mission. Human/classifier disagreements may reflect source taxonomy, aircraft dynamics, pilot technique, sampling cadence, simulator limitations and sensor differences. Neither this flight nor its 721 en-route observations independently validate cruise and descent. New, separately labeled missions with multiple airframes, complete phase definitions and independent reviewers would support a prospective decision about adopting a candidate. The production classifier and phase rules continue to use the registered reference settings.

Use the reference dependencies and a trusted local model matching its companion benchmark. Choose new output paths. The first run downloads the small public CSV and verifies its SHA-256. Later runs reuse verified bytes. Two complete runs produced byte-identical JSON. [Reference dependencies](../../experiments/reference-constraints.txt) · [Study script](../../scripts/benchmark_phase_transfer.py)

```bash
flight-intel train work/reference --config configs/experiment.json
python scripts/benchmark_phase_transfer.py --model work/reference/model.joblib --reference work/reference/benchmark.json --cache work/external-cache --output work/measured-phases.json --html work/measured-phases.html
```

## Compare phases on your recording

Use the experimental local command to inspect disagreements across the same five methods on an unlabeled recording. Each CSV row follows one original observation. Filter `motion_forest_disagrees_with_reference_forest` to find timestamps to inspect in the regular flight viewer. Disagreement measures how often two methods assign different phases. Reference labels or independent human review are needed to measure accuracy.

```bash
flight-intel compare-phases my-flight.csv work/my-flight-phases.csv --model work/reference/model.joblib --flight-id recorder-001 --source measured --candidate-cache work/phase-candidates.joblib
flight-intel compare-phases my-flight.csv work/my-flight-phases.html --model work/reference/model.joblib --flight-id recorder-001 --source measured --candidate-cache work/phase-candidates.joblib
```

The command loads the synthetic benchmark next to the model. Use `--reference PATH` for another location. On the first run it regenerates only the benchmark's synthetic training flights, checks each content digest, fits both exploratory forests and optionally writes a local cache. With an existing cache, it verifies the model and benchmark hashes, scikit-learn version and feature schema before inference. Omitting the cache fits in memory. Model and cache files use joblib and require trusted local artifacts. Choose a new CSV or HTML destination to protect previous results. The command accepts the usual JSON, CSV, Parquet and Excel inputs, including `--sheet NAME` for Excel. [Command implementation](../../src/flight_analyzer/phase_compare_cli.py)

The CSV includes source time, seconds since the first observation, time since the previous sample, and UTC time when recorded. Each input channel has an availability flag and its declared provenance. Source, original recording and input file digests, model and benchmark digests, altitude/airspeed references and the feature version travel with the data. The row also identifies whether vertical rate came from a source channel or a causal altitude difference. Disagreement cells are blank wherever the two input sets lack comparable support. The existing rules and forest consume the same native features as the application. Experimental candidates exclude negative speed values, so unsupported rows may differ by method. Labels, identified events and arbitrary extra recorder columns are excluded from the predictor inputs and CSV. A separate annotation pass can supply an independent reference.

Open the standalone HTML file locally. The five candidate tracks and physical signal panels share a clock. Drag anywhere in the plots to zoom. Hover over one observation to read the five assignments and its available altitude, ground speed, airspeed, vertical speed, pitch and throttle. The signal panels retain source observations in canonical units, including negative readings that a candidate may exclude. Equal adjacent predictions form bands. Isolated observations remain visible, crosses identify unsupported inputs, and shaded intervals indicate gaps exceeding three times the median sample interval. Missing values break the signal lines. The report shows the comparable-sample denominator and the forest disagreement count. Expand the provenance section for full input, raw recording, model and benchmark hashes. The HTML identifies the recording by digest and displays its standard source class. Private notes, custom source names, labels and arbitrary identifiers are omitted.

![Five phase candidates and synchronized telemetry on a recorded Cirrus flight](../screenshots/phase-model-comparison.png)

The screenshot uses the Captain Flight Dataset by Kuangwei Hwang, released under MIT. The two forests disagreed on 1,802 of 4,063 comparable observations on this flight. This is a comparison of estimates on a recording without independent reference phases. To reproduce it, use the normalized Cirrus Parquet produced by the fuel study and the same reference bundle used above. [Source dataset](https://github.com/captainkw/captain-dataset/tree/fbc8303d6ce15a0006b87be1928a59f6b1e376a7), [Source notice](https://github.com/captainkw/captain-dataset/blob/fbc8303d6ce15a0006b87be1928a59f6b1e376a7/LICENSE), [Cirrus archive preparation](measured-fuel.md)

```bash
flight-intel compare-phases work/cirrus.parquet work/cirrus-phases.html --model work/reference/model.joblib --candidate-cache work/phase-candidates.joblib
```
