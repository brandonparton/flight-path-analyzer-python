# Independent measured-flight import

The independent transfer study scores predictions against researcher-annotated phases, experimenter-recorded fault onsets and logged future targets. The NOAA case below exercises sparse-data import. [Measured-flight model evaluation and annotation protocol](independent-transfer.md)

The public NOAA National Hurricane Center archive contains a 1,434-byte segment of NOAA3 mission 1902A into Hurricane Beryl. Bulletin 22 covers July 4, 2024, 11:30:00–11:39:30 UTC. On December 10, 2026, the adapter retrieved the file without an account, converted it into a local Parquet archive, reloaded it and ran both the summary and trained model paths. The bulletin contains atmospheric and position measurements from an actual reconnaissance flight. [Archived bulletin](https://www.nhc.noaa.gov/archive/recon/2024/AHONT1/AHONT1-KWBC.202407041139.txt) · [NHC mission context](https://www.nhc.noaa.gov/archive/2024/al02/al022024.discus.024.shtml)

| Source identity | Value |
| --- | --- |
| Provider | NOAA / National Hurricane Center historical reconnaissance archive |
| Product | AHONT1-KWBC.202407041139.txt |
| App record ID | 20240704-NOAA3-1902A-BERYL-HDOB-22 |
| Source SHA-256 | `972933cc045ba28ed5ee29482f7b8b337f1111e339f91b85cb27d8c68a264f58` |
| Coverage | 20 observed positions at 30 s intervals, spanning 570 s |

NWS generally designates its data public domain and permits reuse with credit. Its policy addresses third-party exceptions, endorsement and representation of modified products. This repository contains the adapter, tests with original fictional format examples, source checksum and derived summary. Acquire raw observations directly from the archive. [NWS data-use terms](https://www.weather.gov/disclaimer)

## Reproduce locally

From an installed checkout, run the following commands. The acquisition script verifies the pinned sample and creates new destination files. Use the local-input invocation with an existing bulletin to avoid a second download.

```bash
python scripts/import_noaa_hdob.py --download-to work/AHONT1-KWBC.202407041139.txt --output work/beryl.parquet
flight-intel validate work/beryl.parquet
flight-intel analyze work/beryl.parquet
flight-intel report work/beryl.parquet work/beryl.html

python scripts/import_noaa_hdob.py --input work/AHONT1-KWBC.202407041139.txt --output work/beryl-copy.parquet
```

To reproduce the model smoke, train the documented experiment and pass its local `model.joblib` to `flight-intel analyze work/beryl.parquet --model PATH`. The check used seed 731, a 30-second feature window, a five-second forecast horizon and the validation-selected phase z-score.

## Encoding and quality

The parser uses the mission date for the first observation and supports a UTC midnight crossing. Signed latitude/longitude come from degrees and minutes. Geopotential height is reported in metres and normalized to feet. Its onboard derivation is unspecified. Aircraft static pressure is expressed in tenths of a millibar, converted to hPa. A four-digit coded pressure below 1000 is decoded in the 1000–1099.9 hPa band for these reconnaissance aircraft. The parser preserves raw-file identity and per-observation QC codes. [NHC HDOB specification, tables G-4 and G-5](https://www.nhc.noaa.gov/pdf/HDOB-specification.pdf)

Reported temperatures and horizontal winds are provider-calculated 30-second averages centred on the observation time. They include the following 15 seconds of measurements, which matters when choosing causal forecast inputs. The adapter decodes these weather fields separately from aircraft speed and heading. It recognizes slash-coded missing values and the specified wind sentinel 999. It leaves other weather products, including SFMR surface estimates, in the original bulletin. [NHC averaging conventions and missing codes](https://www.nhc.noaa.gov/pdf/HDOB-specification.pdf)

## Executed results

| Check | Result |
| --- | --- |
| Observation preservation | All 20 input positions survived import and Parquet reload |
| Physical bounds and nulls | Zero range findings or missing cells among the mapped fields |
| Provider quality | 18 records carried `00`, two carried `03` for questionable SFMR measurements |
| Horizontal distance | 43.737 nautical miles, calculated from successive minute-resolution position fixes over 570 s |
| Geopotential height | 8,316.93–8,395.67 ft |
| Fuel, aircraft speed and attitude | Absent from the bulletin |
| Flight phase | Unknown for all 20 observations in both the rule and trained-model runs |
| Anomaly detector | 18 rows scored, zero threshold crossings using the synthetic-trained detector |
| Five-second forecasts | Zero matched target observations on the 30-second clock |

This is a test of interoperability and missing-channel behavior. The bulletin covers part of a mission and has no reference phase labels or labeled anomalous events. Its provider QC flags describe observation quality. Precision, recall, forecast error and the safety of the flight cannot be established from these observations. Training, calibration and benchmark selection used synthetic flights exclusively.

The NASA ATom navigation collection remains a candidate for longer measured profiles. Its public granule catalogue identified `ATom1_flight_tracks.csv` as a protected data asset. The uncredentialed request returned HTTP 401. This session used the public NOAA sample for the executed check. [NASA granule catalogue](https://cmr.earthdata.nasa.gov/search/granules.json?short_name=ATom_nav_1613&page_size=1) · [ATom collection](https://doi.org/10.3334/ORNLDAAC/1613)
