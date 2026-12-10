# Forecast error and interval coverage on measured flights

At a five-second horizon, the synthetic-trained decision tree reduced altitude mean absolute error (MAE) from 21.68 to 11.98 ft on a Cirrus SR22T and from 18.02 to 13.75 ft on a Cessna 172S circuit flight. Persistence had lower error on the fixed-wing ALFA UAV clips, 9.83 versus 11.76 ft. With one-second inputs the tree's nominal 90% synthetic intervals contained 67.2%, 57.9% and 63.6% of these respective aircraft's scorable altitude observations. The Cessna and Cirrus use different altitude references. Each comparison uses only observations from its recorded source. [Executed results and denominators](../../experiments/measured-forecasts.json)

![ALFA altitude forecast errors, observed coverage and full interval widths across four combinations of forecast horizon and input cadence](measured-forecast-intervals.png)

## Evaluation design

The reference pipeline used 32 whole synthetic training flights, 12 validation flights and 18 test flights, sampled every five seconds. The model uses origin-time observations and a 30-second trailing feature window. For both forecast horizons, the method for each target was the one with the lowest synthetic validation MAE. The selected method for every measured target was a decision tree predicting the change from its observed value. Persistence predicts the last observed value. Method-specific absolute validation errors supplied the original interval radii. The study verifies the five-second bundle checksum and the synthetic flight manifest, and reconstructs the 15-second estimator from the original synthetic training split. The measured data supply observations for scoring and, in one retrospective experiment, interval calibration. [Reference experiment](../../experiments/benchmark.json) · [Synthetic horizon comparison and calibration](../../experiments/horizons.json) · [Implementation](../../src/flight_analyzer/measured_forecasts.py)

Each recording is evaluated on two grids starting at its first observation. Grid times are one or five seconds apart. At each grid time the latest sample at or before that time can contribute if its age is at most 0.5 seconds. Forecast origin and target grid times are exactly 5 or 15 seconds apart. On irregular recordings, their backing observations can differ from the nominal elapsed time by up to 0.5 seconds. On ALFA the actual five-second altitude pairs spanned 4.52–5.49 seconds at one-second cadence. Both crewed recordings yielded exactly five seconds on retained pairs. This comparison changes the information available to the model by decimating each recording. It does not reproduce different instrument hardware or acquisition settings.

The JSON records scheduled pairs, available origin and target observations, common scorable pairs and elapsed-time range for every supported channel. Each point-error comparison and its two sets of intervals share the same pairs. Inputs follow the registered model's feature transformations, including training-median fills for missing predictors. Scoring requires observed target values at both ends. Negative speed readings are excluded from the forecasting copy. Raw files remain available in the local cache. When a target is wholly unavailable the artifact records its unit and availability. Altitude and vertical speed retain independent observation masks.

### Sources and instruments

| Source | Observations used | Field conventions and exclusions |
| --- | --- | --- |
| ALFA Carbon-Z fixed-wing UAV | 11,956 HUD observations from 46 autonomous clips on five provider field dates. Ten entire clips are designated controls, 36 contain documented faults. One additional clip has unknown fault status and was excluded. | MAVLink HUD altitude is MSL and HUD airspeed type depends on the airframe. Speed and climb use the documented SI conversions. In these airborne clips, zero HUD airspeed is carried in the adapter's raw field and excluded from model inputs. Pitch and compatible mass fuel flow are unavailable. |
| NGAFID Cessna 172S, flight 53438 | 3,781 samples on a one-second clock | Calculated AGL height, Garmin true airspeed, ground speed, vertical speed and pitch. Two negative true-airspeed readings are excluded in this protocol. The five-second study in the earlier independent-transfer report retained those two readings. |
| Captain Flight Dataset, Cirrus SR22T | 4,065 input records, 4,064 normalized samples, one KSMO–KSMX flight | Garmin `AltMSL` in ft MSL, TAS and ground speed in knots, vertical speed in ft/min and pitch in degrees. One duplicate full record was removed, one truncated record was retained with missing fields and one negative TAS reading was excluded from forecasting. Onboard volumetric fuel flow has no compatible mass conversion for the existing forecasting target. |

Keipour, Mousaei and Scherer released the ALFA sequences. Its version record designates CC BY 4.0. The source modifications here are channel selection, unit conversions, timing alignment and the scoring exclusions above. Lyu, Thapa and Desell released the preprocessed NGAFID research data in a BSD-3-Clause repository. The Captain Flight Dataset, Kuangwei Hwang, releases the Cirrus data under MIT. The downloads are pinned and SHA-256 verified. This repository includes aggregate results and the rendered chart. [ALFA release](https://doi.org/10.1184/R1/12707963.v1) · [ALFA study](https://doi.org/10.1177/0278364920966642) · [ALFA companion paper](https://doi.org/10.1109/ICRA.2019.8794286) · [MAVLink field definitions](https://mavlink.io/en/messages/common.html#VFR_HUD) · [NGAFID authors' study](https://www.se.rit.edu/~travis/papers/2024_IEEE_WCCI_ms_som.pdf) · [NGAFID release](https://github.com/zimenglyu/Minimally-Supervised-SOM/tree/b8bf3ebb52c9ecc4273fe77804f4c91831702f4a/Datasets) · [Cirrus release](https://github.com/captainkw/captain-dataset/tree/fbc8303d6ce15a0006b87be1928a59f6b1e376a7)

### Retrospective interval calibration

For ALFA, hold out one full provider collection date at a time. From entire control clips on the other dates, take the 90th percentile of absolute errors separately for each forecasting method, target, cadence and horizon, using the higher empirical order statistic. Apply that radius on the held-out date, including the full clips containing faults. Each held-out date appears once. Four sequences named July 30 have July 21 recorder timestamps. The fold builder keeps the provider group intact and rejects any split that places one observed UTC date in multiple folds. For five-second altitude at one-second cadence, the five calibration sets contain 6–9 control clips and 250–487 scorable pairs. Crewed recordings each represent a single mission and receive only the frozen synthetic interval evaluation. [Fold details](../../experiments/measured-forecasts.json) · [Source grouping and clock audit](../../src/flight_analyzer/external_calibration.py)

The summaries report coverage and average **full** interval width on scored predictions. The interval score adds the full width and twenty times the distance of an outside observation from the nearest interval boundary. Lower is better. This penalizes arbitrarily wide intervals. Signed point bias uses prediction minus observed. All error, width and score statistics retain target units. [Interval score, Gneiting and Raftery, section 6.2](https://doi.org/10.1198/016214506000001437)

## Altitude results

| Recording | Horizon / input spacing | Scored / scheduled pairs | Tree MAE, ft | Persistence MAE, ft | Tree coverage, frozen | Tree coverage, other field days |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| ALFA, HUD MSL | 5 s / 1 s | 4,461 / 4,490 | 11.76 | 9.83 | 63.6% | 88.3% |
| ALFA, HUD MSL | 5 s / 5 s | 914 / 916 | 11.03 | 10.18 | 66.4% | 86.3% |
| ALFA, HUD MSL | 15 s / 1 s | 4,005 / 4,030 | 23.12 | 12.02 | 77.3% | 88.8% |
| ALFA, HUD MSL | 15 s / 5 s | 822 / 824 | 20.02 | 12.82 | 76.8% | 86.3% |
| Cessna, AGL | 5 s / 1 s | 3,776 / 3,776 | 13.75 | 18.02 | 57.9% | — |
| Cessna, AGL | 5 s / 5 s | 756 / 756 | 14.14 | 18.00 | 57.5% | — |
| Cessna, AGL | 15 s / 1 s | 3,766 / 3,766 | 50.99 | 50.17 | 58.8% | — |
| Cessna, AGL | 15 s / 5 s | 754 / 754 | 48.41 | 50.11 | 59.4% | — |
| Cirrus, Garmin MSL | 5 s / 1 s | 3,873 / 4,216 | 11.98 | 21.68 | 67.2% | — |
| Cirrus, Garmin MSL | 5 s / 5 s | 774 / 844 | 12.12 | 21.84 | 66.4% | — |
| Cirrus, Garmin MSL | 15 s / 1 s | 3,834 / 4,206 | 36.80 | 63.31 | 65.8% | — |
| Cirrus, Garmin MSL | 15 s / 5 s | 769 / 842 | 37.09 | 63.85 | 65.5% | — |

The frozen tree intervals had full widths of 20.07 ft at five seconds and 53.06 ft at fifteen seconds. On ALFA, five-second, one-second-input tree intervals widened to a mean of 49.09 ft after field-day calibration. Coverage was 91.9% on 508 control pairs and 87.8% on 3,953 pairs from clips containing faults. The interval score fell from 127.77 to 98.88 ft. Persistence's frozen five-second interval had a width of 235.82 ft and covered all 4,461 pairs. Its recalibrated width averaged 34.88 ft, coverage was 86.3%, and its interval score was 90.03 ft. These results show why reporting the coverage percentage alone can give the wrong impression of practical precision.

## Other measured channels

Five-second UAV results at one-second input spacing are shown below. The JSON and interactive report include the remaining horizons and source-specific comparisons.

| Target | Scored / scheduled | Tree / persistence MAE | Tree coverage, frozen → recalibrated | Tree width, frozen → recalibrated |
| --- | ---: | ---: | ---: | ---: |
| HUD airspeed, kt | 1,412 / 4,490 | 5.95 / 2.77 | 32.1% → 94.9% | 3.85 → 36.87 |
| Ground speed, kt | 4,461 / 4,490 | 4.06 / 3.25 | 43.6% → 88.9% | 4.30 → 18.87 |
| Vertical speed, ft/min | 4,461 / 4,490 | 393.97 / 393.58 | 21.9% → 90.4% | 223.68 → 1,760.96 |

At 15 seconds and one-second spacing the ALFA ground-speed forecast had 33.79 kt MAE, against 5.02 kt for persistence. Widening the tree interval from 8.30 to 99.58 kt raised coverage from 3.5% to 91.8%. This retained a poor point forecast. At five seconds and one-second spacing on the Cirrus, pitch MAE was 1.32° for the tree and 0.32° for persistence across 3,909 pairs. The same comparison on Cessna yielded 1.83° and 0.99° across 3,776 pairs. Altitude model performance alone gives an incomplete picture of the model's transfer.

## Limits and reproduction

The source instruments, platforms, flight regimes and missing-value patterns differ. Errors compare predictions with logged telemetry and inherit each channel's sensor or derivation error. The UAV folds share an airframe and site. Adjacent forecasts overlap in time, and longer clips contribute more observations. These sample counts do not measure the number of independent missions. Retrospective date folds may use controls collected after a test date. The result supports a follow-up chronological experiment with additional independent aircraft, documented airspeed and altitude references, and an untouched deployment period. Operational interval settings require that independent evidence.

Run in the reference dependency environment. Use `--reference` with the benchmark written alongside your trained model so the model checksum matches. The experiment also checks the synthetic flight manifest, selected five-second methods and radii against the registered horizon study. Choose unused output paths. A first run downloads the pinned recordings, and subsequent runs verify cached bytes. The JSON from two complete executions on the reference environment was byte-identical. [Reference constraints](../../experiments/reference-constraints.txt) · [Study driver](../../scripts/benchmark_measured_forecasts.py)

```bash
flight-intel train work/reference --config configs/experiment.json
python scripts/benchmark_measured_forecasts.py --model work/reference/model.joblib --reference work/reference/benchmark.json --cache work/external-cache --output work/measured-forecasts.json --html work/measured-forecasts.html
```

The standalone HTML displays all supported targets and shows scorable pair counts on hover. For an actual rendered ALFA altitude screenshot, add `--png work/measured-forecast-intervals.png --channel msedge` with the browser extra and an installed Edge browser. Omitting `--channel` uses Playwright's installed Chromium.
