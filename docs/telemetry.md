# Telemetry import and processing

Import one recording at a time with `flight_analyzer.telemetry.load_flight`. It accepts a JSON record array, a JSON envelope, a UTF-8 CSV with headers, an Excel worksheet, or a Parquet file. The original `flight-analyzer` viewer still uses the v2 strict JSON contract. The analytics importer accepts partial telemetry and preserves the order of source records.

## Example

```json
{
  "flight_id": "training-17",
  "source": "synthetic",
  "metadata": {
    "aircraft_type": "trainer",
    "route": "training circuit",
    "altitude_reference": "simulator reference plane",
    "units": {"altitude": "m", "ground_speed": "m/s"},
    "provenance": {"altitude": "synthetic", "ground_speed": "calculated"}
  },
  "records": [
    {"timestamp": "2025-01-01T09:00:00-06:00", "altitude": 300, "ground_speed": null},
    {"timestamp": "2025-01-01T09:00:05-06:00", "altitude": 309, "ground_speed": 48}
  ],
  "events": []
}
```

The normalized frame contains elapsed time `[0, 5]` in seconds, UTC timestamps, altitude in feet and ground speed in knots. The null observation stays missing. Save the example as `training-17.json` to run the following workflow.

```python
from flight_analyzer.telemetry import load_flight, resample, save_parquet, smooth

flight = load_flight("training-17.json")
print(flight.quality)
print(flight.metadata["processing"])
aligned = resample(flight, interval_s=1.0, max_age_s=2.0)
rolling = smooth(flight, ["altitude"], window_s=20.0)
save_parquet(flight, "training-17.parquet")
restored = load_flight("training-17.parquet")
```

## Time, identity and measurements

A recording needs at least one recognized measurement and a strictly increasing clock. Relative `time` values may start below zero. Absolute `timestamp` values must be ISO 8601 with a UTC offset or Z. When both clocks are supplied, elapsed intervals must agree within one microsecond. Duplicate and decreasing times report a one-based record number. The caller can correct the source or split separate recordings.

`flight_id` defaults to the filename stem. `source` defaults to `unknown`. Both accept explicit keyword arguments. A CSV or Parquet table can carry constant `flight_id`, `source`, `aircraft_id`, `aircraft_type`, and `route` columns. When both file metadata and rows declare an identifier, they must agree. An ordinary CSV or Parquet table uses canonical units. For differently scaled inputs supply a JSON envelope, or call `normalize_flight(frame, flight_id=..., metadata={"units": ...})` directly.

| Column | Canonical unit | Recognized alternatives in metadata.units |
| --- | --- | --- |
| time | s | ms, min |
| altitude | ft in source reference | m |
| ground_speed, airspeed, wind_speed | kt | m/s, km/h |
| vertical_speed | ft/min | m/s |
| latitude, longitude, heading, pitch, roll, yaw, wind_direction | deg | rad |
| throttle, fuel | % | fraction |
| fuel_kg | kg remaining | lb |
| fuel_rate | kg/h | lb/h |
| acceleration | m/s² | |
| engine_rpm | rpm | |
| temperature | °C | K |
| pressure | hPa | Pa |

Specify altitude datum, airspeed type and heading reference in user metadata when known. The importer retains supplied labels, sensor-specific columns, environmental readings and extension metadata. It gives each recognized measurement a provenance of `measured`, `calculated`, `estimated`, `synthetic` or `unknown`. Omitted provenance defaults to `synthetic` for sources named `synthetic` or `simulated`, and `unknown` otherwise. Percent fuel remaining, fuel mass and fuel flow occupy independent fields. Missing speed fields stay absent. Empty CSV cells and JSON nulls represent missing measurements.

## Quality and reproducibility

`flight.quality` records sample count, duration, median and maximum interval, missing-cell counts, absent measurement channels and physical-range findings. Each range finding contains its count and the first ten one-based record locations. Out-of-range readings remain in the frame so analysts can inspect sensor spikes. Invalid numeric values, malformed rows and ambiguous clocks fail import. The v2 viewer retains its stricter handling of coordinates and required fields.

The importer calculates the source file's SHA-256 digest, records unit conversions and writes only when the caller requests an export. A normalized Parquet archive embeds flight identity, provenance, source digest, conversion history and event annotations in Arrow schema metadata under `flight_analyzer.v1`. Quality findings are recomputed on read. An archive is created at a new destination on a filesystem that supports hard links. A concurrent writer or an existing file receives a file-exists error. Retain the raw file for exact reconstruction of original encodings and numeric precision.

`synchronize(flight, times, max_age_s=...)` aligns an explicitly supplied clock to prior observations. Matched rows expose `observation_time` and `sample_age_s`. A tolerance of zero accepts exact matches only. A matched row containing a missing reading keeps that gap. `resample` uses the same operation on a regular clock starting at the first observation. These derived views can skip spikes between grid times, so inspect anomalies on the original observations as well. [pandas backward as-of matching](https://pandas.pydata.org/docs/reference/api/pandas.merge_asof.html)

`smooth` appends a mean column per selected measurement using the interval (t − window, t]. It uses a circular mean for heading, wind direction, yaw, roll and longitude. Opposing directions and missing current observations yield a missing smoothed value. The mean weights each sample equally within the elapsed-time window. Record the chosen age limit, interval, columns and window alongside any derived export. [pandas time-window calculations](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.rolling.html)

All current importers materialize one flight in memory. Parquet is the preferred format for repeated analysis and preserving metadata. Use a separate file per flight for collection summaries. Excel imports require explicit conversion into a supported format with documented units.


Excel accepts the same canonical fields as CSV. Choose one sheet with `--sheet NAME` for multi-sheet workbooks. Native Excel dates lack an offset, so use elapsed seconds or an ISO-8601 timestamp string with an explicit offset. Formulas and spreadsheet error cells produce a diagnostic. The normalized archive records the worksheet and whole-workbook checksum.

## Recorded fuel volume

Native Garmin CSVs with the metadata row, units row, offset-aware local clock and one or more of `FQtyL`, `FQtyR`, and `E1 FFlow` can be imported with `flight-intel import-garmin`. Canonical channels are `fuel_left_gal`, `fuel_right_gal` and `fuel_flow_gph`. The adapter records partial lines, exact consecutive duplicates, source hash and declared provenance. For research comparisons, provide `--aircraft-type`, `--route` and, when documented for that recorder, `--gallon-standard us_liquid` or `imperial`. An unspecified convention retains recorder gallons for the individual flight.

The report integrates flow by trapezoids on adjacent supported observations. Each interval's signed tank decrease sums both tanks at each end. Flow-minus-tank uses only intervals supported by both instruments. Flow-derived NM/gal uses only intervals supporting both distance and nonnegative engine flow. Fleet and phase comparisons require full scope coverage, the same declared gallon standard, method and known input provenance. Fuel mass remains a separate measurement. [Fuel data and evaluation](research/measured-fuel.md)
