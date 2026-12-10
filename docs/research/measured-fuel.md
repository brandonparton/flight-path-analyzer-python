# Fuel indications and expected interval consumption on recorded flights

The Cirrus study compares three channels in one general-aviation recorder. The European aviation data challenge supplies a separate test of expected fuel mass against fuel-on-board differences from commercial aircraft. The Cirrus analysis uses recorder gallons. The transport model predicts kilograms over a caller-specified interval. Each study has its own source, reference, and units.

![Recorded Cirrus volume comparisons and held-out transport fuel errors](measured-fuel.png)

## Reproduce locally

From a checkout with the package installed, the following command creates an offline chart report, a normalized Cirrus archive for the desktop or CLI, and a machine-readable result. The first run downloads approximately 8.4 MB without an account. Subsequent runs verify and reuse the seven cached files. Choose new output filenames on each run. Raw data remain in the cache. The result includes source digests, source provenance, package versions, split and filter counts, and the executed metrics. [Checked-in benchmark](../../experiments/measured-fuel.json)

~~~console
python scripts/benchmark_measured_fuel.py --cache work/fuel-research --output work/fuel-study.json --html work/fuel-study.html --export-cirrus work/cirrus.parquet
~~~

For a single expected-burn calculation, the estimator loads only the four public training and validation files, approximately 4.8 MB. The published October labels play no role in fitting, selecting, or calibrating this estimate. The example asks about the next ten minutes for an A320, one hour after recorded takeoff.

~~~console
flight-intel estimate-fuel --cache work/fuel-research --aircraft-type A320 --elapsed-min 60 --horizon-min 10
~~~

The equivalent standalone invocation is `python -m flight_analyzer.interval_fuel_cli --cache work/fuel-research --aircraft-type A320 --elapsed-min 60 --horizon-min 10`. The fitted library object can be reused for many requests in one process.

~~~python
from pathlib import Path
from flight_analyzer.interval_fuel import fit_public_interval_fuel

fitted = fit_public_interval_fuel(Path("work/fuel-research"))
estimate = fitted.estimate("A320", elapsed_min=60, horizon_min=10)
print(estimate["expected_interval_kg"])
~~~

This example returned **360.86 kg** with a 258.76–462.96 kg empirical band. The A320 historical-rate baseline predicted 402.22 kg. The band uses the 90th percentile of absolute validation error over 9,679 intervals of 5–10 minutes from 1,595 flights across aircraft types. The estimator reports each aircraft type's observed elapsed-time and horizon ranges and rejects requests outside them. The A320 training intervals start between 0.000033 and 350.847 minutes since takeoff, with horizons from 5.0 to 59.9887 minutes. Those marginal ranges can contain sparsely sampled combinations. Each estimate describes a research scenario. Fuel planning, dispatch, and in-flight decisions require separate operational evidence.

## Recorded Cirrus channel balance

The Captain Flight Dataset by Kuangwei Hwang provides a Garmin Perspective+ recording from a Cirrus SR22 Turbo flying from Santa Monica to Santa Maria on March 11, 2026. The parser verifies the unit row before interpreting engine fuel flow (`E1 FFlow`, gph) and left and right tank quantities (`FQtyL`, `FQtyR`, gals). The file identifies these as recorded indications. The release does not document their sensor/calculation chain, calibration, fuel grade, density, or gallon convention. Garmin documents separate tank-quantity indications and a fuel totalizer in the aircraft manual. The comparison below uses the two tank channels. The package retains the source license notice in the normalized public archive. [Source description and pinned revision](https://github.com/captainkw/captain-dataset/tree/fbc8303d6ce15a0006b87be1928a59f6b1e376a7), [MIT notice](https://github.com/captainkw/captain-dataset/blob/fbc8303d6ce15a0006b87be1928a59f6b1e376a7/LICENSE), [Garmin Pilot's Guide, Engine Indication System](https://static.garmin.com/pumac/190-02183-03_a.pdf)

The adapter counted 4,065 source records, removed one adjacent identical sample on file line 6, and retained the truncated final row on line 4,068 with missing fields. The result has 4,064 timestamped observations and spans 4,220 seconds. The original bytes and SHA-256 identify the source independently of these processing steps. Canonical telemetry retains MSL altitude, separate true airspeed and ground speed, UTC-normalized timestamps, and original missing samples. The native import also accepts flow-only records or a subset of tanks. By default, a user's local recorder has unknown provenance until the analyst declares a source.

For every interval with a positive duration up to three seconds, the engine integrates the average of two nonnegative flow readings over elapsed time. It independently computes the signed decrease in the summed left and right tank indications. Each method requires all its own endpoint readings. The comparison then intersects their valid intervals. A negative tank decrease records an indicated gain. The report also groups intervals by their starting sample's estimated phase and by five-minute windows. A sample interval crossing a window boundary stays with its start, and the final window is partial. Threshold phases are provisional on this aircraft.

| Quantity | Observed result |
| --- | ---: |
| Common coverage | 4,219 s |
| Integrated indicated engine flow | 14.4553 gal |
| Net indicated tank decrease on the same intervals | 12.4300 gal |
| Flow minus tank change | +2.0253 gal |
| Time-weighted mean indicated flow | 12.3345 gal/h |

Six of the fifteen windows showed rising indicated tank quantity. Signed decreases ranged from −2.69 to +5.09 gal per window. Adding only positive decreases would discard those reversals and overstate net consumption. The difference between the two channels cannot establish which indication is closer to actual burn. There are no refueling receipts, independent test-instrument readings, or density measurements in this release. Single-tank records preserve that tank's readings and leave the two-tank comparison unavailable. [Adapter and integrator](../../src/flight_analyzer/measured_fuel.py)

## Transport-aircraft interval model

Sun, Spinielli, and Strohmeier published the EUROCONTROL PRC 2025 challenge dataset under CC BY 4.0. Airframes.io participants recorded ACARS fuel-on-board reports. The dataset creators subtracted consecutive reported quantities and inferred the original unit and scale with OpenAP when needed. Their released `fuel_kg` represents an interval mass difference based on these measurements. The files used here contain neither independent fuel-flow observations nor absolute tank quantity. The separate trajectory ZIP archives are unnecessary for this estimator. To redistribute the source data, credit the creators, link the license, and indicate modifications. [Versioned dataset](https://doi.org/10.5281/zenodo.19184662), [File schema and derivation](https://zenodo.org/records/19184662/files/readme.txt?download=1), [Authors' methods paper](https://journals.open.tudelft.nl/joas/article/view/8750), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

The six Parquet files have 193,275 interval labels and 15,761 flights. We joined fuel labels and flight metadata by complete flight ID. Inputs are aircraft type, known time since takeoff when the interval starts, and the duration the analyst asks to predict. Benchmark horizons match the recorded interval lengths in hindsight. The task assumes a specified prediction horizon in advance. Actual landing time, future positions, future fuel, and flight ID are excluded from the model inputs. The selected file subset cannot support full-flight fuel totals when intervals leave portions of a flight uncovered.

The release notes describe intervals from 5 to 60 minutes. The actual files include 76,723 shorter intervals. The protocol enforces the stated duration bounds and requires a start at or after recorded takeoff. Some eligible intervals can extend past recorded landing. The partitioner also removes entire earlier flights whose label times reach the first raw interval start in the next partition. Eight training flights crossed the September boundary. The final eligible training observations end on August 13 because the only further training flight date represented in the released files is August 31, and all eight flights on that date crossed the boundary. Details in the JSON include overlapping exclusion counts.

| Complete-flight split | Released flights / intervals | Eligible flights / intervals | Eligible aircraft types |
| --- | ---: | ---: | ---: |
| Training, April–August | 11,037 / 131,530 | 10,736 / 81,922 | 25 |
| Validation, September | 1,888 / 24,289 | 1,825 / 13,680 | 19 |
| Test, October | 2,836 / 37,456 | 2,703 / 20,034 | 20 |

Fleet and aircraft-specific baselines divide total training mass by total exposure, then multiply by the requested minutes. A third baseline estimates the rate by aircraft type and elapsed-time bin, requiring five distinct training flights per bin. Its fallback uses the aircraft rate and then the fleet rate for an unobserved type. Elapsed bins use boundaries of 10, 25, 60, 120, 240, and 480 minutes. Histogram gradient boosting predicts interval mass directly from the same three inputs, with 90 iterations, 15 leaves, a learning rate of 0.08, L2 regularization of 1, one numerical thread, and seed 42. All four candidates used the same training observations. September interval RMSE selected the model. The model remained frozen during the October comparison. [Estimator and partition code](../../src/flight_analyzer/interval_fuel.py)

| Candidate | September RMSE (kg) | October MAE (kg) | October RMSE (kg) | October mean signed error (kg) |
| --- | ---: | ---: | ---: | ---: |
| Fleet historical rate | 648.12 | 399.63 | 671.56 | +55.97 |
| Aircraft historical rate | 314.50 | 127.31 | 320.98 | −15.06 |
| Aircraft and elapsed-time rate | 315.64 | 113.26 | 308.15 | −20.42 |
| Gradient boosting | 304.87 | 112.61 | 297.05 | −12.10 |

Giving each test flight equal weight raises the selected model's MAE to 133.63 kg. The A20N accounts for 9,856 of the 20,034 eligible final intervals. The B77L contributes four intervals from one flight. Its MAE reached 1,382.26 kg with boosting against 121.60 kg for its aircraft historical rate. A single B77L flight cannot characterize type-wide accuracy. Every eligible October aircraft type appeared in training. Generalization to a previously unseen type is unverified.

For reproducibility the artifact includes the pooled 90th-percentile absolute validation error, 257.83 kg, and its overall October coverage, 90.63%. The single-interval estimator uses a separate validation quantile within each horizon group with at least 30 represented validation flights. It falls back to the pooled residual band for sparse groups and truncates a negative lower bound at zero. Bands are empirical, use the same September partition for selection and calibration, and are not guaranteed at every aircraft type, route or horizon. All four duration groups met the 30-flight requirement for this dataset.

| Requested horizon | October intervals | October MAE (kg) | Validation band half-width (kg) | October coverage |
| --- | ---: | ---: | ---: | ---: |
| 5–10 min | 14,138 | 54.12 | 102.10 | 89.87% |
| >10–20 min | 3,573 | 176.28 | 375.18 | 90.60% |
| >20–40 min | 1,372 | 339.30 | 597.34 | 91.25% |
| >40–60 min | 951 | 415.89 | 750.01 | 91.17% |

The challenge's public labels allow independent reproduction. Aircraft weight, configuration, wind and high-rate trajectory inputs are absent from these models. Future comparisons can add predictors known at interval start and test on a later, separately released cohort. The numbers in this report describe this filtered benchmark and cannot be compared directly with an unfiltered challenge leaderboard.
