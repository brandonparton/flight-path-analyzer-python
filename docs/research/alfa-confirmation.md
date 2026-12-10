# Does elapsed-time confirmation reduce false alerts on recorded ALFA flights?

On ten no-fault controls, requiring half a second of continuous threshold excess reduced the selected phase z-score detector's 11 alert starts to one. Across 36 sequences with documented faults, the same policy reduced fresh post-onset detections from 20 to zero. All 36 had sufficiently continuous observations for even a two-second confirmation. Isolation Forest retained five of its eleven detected sequences at half a second, while its control starts fell from 20 to two. The available controls total nine minutes and 12 seconds. [Executed results by sequence, field date and detector](../../experiments/alfa-confirmation.json)

![Measured control alert counts and newly detected fault sequences at four confirmation times](alfa-confirmation.png)

## Protocol and eligibility

This retrospective study extends the registered ALFA field-day calibration experiment. It uses the same 46 clips, 11,956 HUD observations, one fixed-wing Carbon-Z UAV and the original frozen synthetic-trained detector bundle. Ten provider-designated control clips had no injected failure. Each of the remaining 36 has an independently documented onset and a corresponding affected interval ending at the last HUD sample. One clip explicitly lacks reference status and is excluded. Scores are uncalibrated anomaly scores. [ALFA data, authors and release](https://doi.org/10.1184/R1/12707963.v1) · [Dataset paper](https://doi.org/10.1177/0278364920966642) · [Companion research](https://doi.org/10.1109/ICRA.2019.8794286) · [Adapter and source rights](independent-transfer.md)

For each of five held-out provider field dates, the threshold is the 99th percentile of finite scores from complete controls on the other four dates. The experiment checks that calibration uses only named no-failure controls, reproduces the original control IDs, thresholds and operating point, and keeps each observed UTC date within one fold. Known fault intervals enter detection evaluation only. Four clips whose dates disagree between provider name and ROS clock stay together. Evaluated detectors are the previously selected phase z-score, Isolation Forest and phase median absolute deviation (MAD). [Registered comparator](../../experiments/external-calibration.json) · [Operating-point methodology](independent-transfer.md#retrospective-threshold-recalibration)

Four fixed confirmations were specified before scoring this experiment: 0, 0.5, 1 and 2 elapsed seconds. An above-threshold run ends at the first missing, nonfinite or at-or-below-threshold score, a sample gap over one second, or the end of the recording. The alert is issued at the first observed sample that reaches the required elapsed time. It is never backdated to the beginning of the run. No further alert can issue from that run. All four policies use the same one-second gap bound. The original no-confirmation comparator used the model's 30-second window as its gap bound. On this dataset both gap bounds produced the same no-confirmation control counts, new detections and median delays. [Algorithm and comparator checks](../../src/flight_analyzer/alfa_confirmation.py)

A **fresh detection** requires both run start and confirmation inside the documented fault interval. A run already above threshold before onset can yield a later notice but cannot receive fresh-detection credit. An **eligible fault** has enough contiguous finite post-onset observations to span the requested confirmation, regardless of the scores' magnitudes. Each miss stays in the denominator. Delay is confirmation time minus documented onset. A blank delay means no fresh detections. Additional outputs include prior-run notices, eligible misses, and median and 90th-percentile delays conditional on detection.

## Measured operating points

Control alerts/hour divides starts on complete controls by their recorded 0.15345 hours. The JSON separately reports score-supported exposure, the sum of adjacent finite-scored intervals of at most one second. This is 0.15267 hours for phase z-score and MAD and 0.15236 for Isolation Forest. Every detector and confirmation had 36 eligible affected sequences.

| Detector | Confirmation, s | Control starts | Starts/control hour | Detected / 36 | Missed | Median detected delay, s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Phase z-score | 0 | 11 | 71.68 | 20 | 16 | 0.88 |
| Phase z-score | 0.5 | 1 | 6.52 | 0 | 36 | — |
| Phase z-score | 1 | 1 | 6.52 | 0 | 36 | — |
| Phase z-score | 2 | 0 | 0.00 | 0 | 36 | — |
| Isolation Forest | 0 | 20 | 130.33 | 11 | 25 | 1.98 |
| Isolation Forest | 0.5 | 2 | 13.03 | 5 | 31 | 2.71 |
| Isolation Forest | 1 | 1 | 6.52 | 4 | 32 | 3.19 |
| Isolation Forest | 2 | 1 | 6.52 | 3 | 33 | 4.09 |
| Phase MAD | 0 | 15 | 97.75 | 14 | 22 | 1.60 |
| Phase MAD | 0.5 | 0 | 0.00 | 0 | 36 | — |
| Phase MAD | 1 | 0 | 0.00 | 0 | 36 | — |
| Phase MAD | 2 | 0 | 0.00 | 0 | 36 | — |

Treating the prefix before each logged onset as additional nominal exposure yields 1.09033 total hours, including controls. For phase z-score this gives 61 nominal starts without confirmation (55.95/hour) and four with half a second (3.67/hour). For Isolation Forest the corresponding counts are 169 (155.00/hour) and 21 (19.26/hour). One Isolation Forest notice at half a second came from a run that began before fault onset. The study counts it separately. The four Isolation Forest detections at one second all came from the two July field dates. Aggregate rates alone conceal this concentration.

The selected detector's post-onset excursions failed to remain continuously above threshold long enough to satisfy the half-second rule. Short control excursions were also common. Requiring persistence reduced both outcomes. Isolation Forest's detected subset changed with confirmation, so differences between its conditional median delays combine the clock delay with a change in which sequences were detected. One additional control alert changes the reported rate by 6.52/hour. A zero count over this short exposure provides weak evidence about a future field campaign. The clips share one aircraft, site and provider protocols. Research on another airframe or campaign needs independently reserved controls, documented fault onset and much more nominal exposure. The production detector keeps its existing alert policy.

## Reproduce

Use the reference dependency environment and a trusted synthetic-trained bundle. If its digest matches the registered calibration, the study uses that record by default. For a newly trained local bundle, generate the companion calibration with the same protocol and pass it explicitly. Raw ALFA bytes are checked against the published archive SHA-256. The downloadable artifact is the original data, and the repository contains the resulting aggregate metrics and chart. Three complete executions produced byte-identical JSON. [Study driver](../../scripts/benchmark_alfa_confirmation.py) · [Reference dependency constraints](../../experiments/reference-constraints.txt)

```bash
flight-intel train work/reference --config configs/experiment.json
python scripts/calibrate_alfa.py --model work/reference/model.joblib --cache work/external-cache --output work/registered-alfa-calibration.json
python scripts/benchmark_alfa_confirmation.py --model work/reference/model.joblib --cache work/external-cache --prior work/registered-alfa-calibration.json --output work/alfa-confirmation.json --html work/alfa-confirmation.html
```
