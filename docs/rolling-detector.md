# Phase-aware rolling anomaly baseline

The rolling baseline compares each observation to earlier measurements from the same contiguous inferred phase. A phase change, unknown phase or a recording gap greater than 30 seconds starts a new history. At time *t*, the reference window is *(t−210 s, t−30 s]*. The recent window is *(t−30 s, t]*. At least six historical measurements are required for a channel. A point score uses the absolute distance to its historical median, divided by the historical interquartile range / 1.349 with a channel-specific resolution floor. A sustained-change score uses the recent median of at least three readings, with the same scaling and a fixed √3 multiplier. The maximum available component across channels is the row score. Missing current measurements abstain. The output includes the number of scorable channels and the winning reference, feature, component and scale.

Raw pitch and airspeed can change normally in a climb. The feature set also measures airspeed–ground speed disagreement and pitch relative to the approximate climb angle. A local reference can detect sensor drift while the recent and reference windows differ. It can adapt to persistent offsets or run out of history during short phases. Event summaries include the largest score, its observed and expected feature values and supporting raw channels. A score describes a local departure and has no calibrated probability interpretation.

## Fixed evaluation protocol

Keep the standard serialized model and its original thresholds fixed. Infer phases from that same model for both references. Estimate the rolling threshold as the 99th percentile of scorable observations on complete reviewed normal validation flights. Exclude every injected validation flight, including its apparently normal portions. Record the contributing flight IDs and matched phase-model SHA-256. Apply a single locked threshold to two new synthetic cohorts.

* Seeds 69841–69858 comprise 18 mixed test flights from the standard generator. The test-only plateau route, variable duration and clean controls follow the existing reference protocol.
* Seeds 69871–69886 comprise 16 additional 30-minute flights across two profiles and two routes. Every flight has a ramp in measured airspeed starting at 450 s and a smooth pitch excursion starting at 1,150 s. Durations are 40, 90, 150 or 220 s. Severity multipliers and signed direction vary by flight. Treat this as a targeted challenge with a deliberate event mix.

Compare detected intervals, false event frequency, point metrics and coverage for each method. Also compare scores on the intersection of available rows. An overlapping alert can start before the injection. Report freshly started alerts and their delays separately by category. All metrics use generated labels exclusively for evaluation. [Implementation](../src/flight_analyzer/rolling_detector.py) · [Study script](../scripts/benchmark_rolling.py)

## Executed results

The three complete normal validation flights supplied 1,094 scorable observations and a 99th-percentile cutoff of **10.4562**. The rolling baseline scored 75.2% of mixed-flight observations and 78.6% on the targeted challenge. The frozen phase z-score scored every observation in both cohorts. Warm-up after phase transitions restricts the rolling method's coverage.

| Synthetic cohort | Method | Scored rows | AP on jointly available rows | Events overlapped | False events/hour |
| --- | --- | ---: | ---: | ---: | ---: |
| 18 mixed flights | Phase z-score | 5,396 | 0.805 | 30/42 | 3.35 |
| 18 mixed flights | Rolling IQR | 4,058 | 0.494 | 22/42 | 2.41 |
| 16 sustained-challenge flights | Phase z-score | 5,776 | 0.268 | 10/32 | 2.88 |
| 16 sustained-challenge flights | Rolling IQR | 4,539 | 0.296 | 13/32 | 3.75 |

| Sustained challenge | Method | Events with a score | Newly starting alerts | Median delay among onset hits |
| --- | --- | ---: | ---: | ---: |
| Airspeed sensor drift | Phase z-score | 16/16 | 7/16 | 45 s |
| Airspeed sensor drift | Rolling IQR | 16/16 | 8/16 | 37.5 s |
| Pitch excursion | Phase z-score | 16/16 | 2/16 | 35 s |
| Pitch excursion | Rolling IQR | 15/16 | 5/16 | 45 s |

The rolling baseline recovered more sustained challenges while raising more false alarms on that cohort. On mixed flights, it was unavailable throughout one of three drift injections and one of three pitch injections. It produced new alerts on one mixed drift and zero mixed pitch events. Small event counts and the deliberately constructed challenge limit generalization. The shipped default remains the validation-selected phase z-score. [Exact category counts, thresholds and flight hashes](../experiments/rolling-detector.json)

## Reproduction and use

```bash
python scripts/benchmark_rolling.py work/reference --output work/rolling-detector.json
flight-intel analyze work/flight.json --model work/reference/model.joblib --rolling-calibration work/rolling-detector.json
```

The reference calibration is bound to a specific phase-model digest. Running the study with a locally reproduced model creates a corresponding local calibration. For other reviewed flight collections, call `calibrate_rolling(validation, inferred_phases, source=..., phase_model_sha256=...)` and serialize its `as_dict()` output as JSON. Pass each flight's inference-time phase predictions in sample order. For rules-only inference, compute the validation phases with the same rules and leave the phase-model digest empty. `analyze_rolling` returns the aligned scores and grouped events, with missing-channel and insufficient-history abstentions preserved.
