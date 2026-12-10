# Comparing completed flights

Start a local collection with two synthetic flights. Give the generator a new output filename for each run. The archive command stores a normalized Parquet recording and updates a SQLite catalog. Both stay under the directory you choose.

```sh
flight-intel generate work/trainer-1.json --seed 1 --clean
flight-intel generate work/trainer-2.json --seed 2 --clean
flight-intel archive work/trainer-1.json work/library
flight-intel archive work/trainer-2.json work/library
flight-intel search work/library --aircraft-type trainer --route valley --source synthetic
flight-intel compare work/library --min-duration 1200 --max-duration 2400 --output work/comparison.html
```

Open the HTML locally to explore the duration distribution, distance and fuel efficiency, and the mean altitude over flight progress. Two comparable flights support a mean profile. Four with varying measurements can support the similarity panel. Search uses inclusive durations in seconds. To compare particular flights, repeat `--flight-id` with the IDs printed by search.

## Reading the numbers

| Quantity | How the library calculates it |
| --- | --- |
| Duration and phases | Duration spans the first to last observation. Each interval takes its starting observation's phase. Gaps exceeding three times the flight's median interval are marked `unobserved` and excluded from distance and fuel calculations. Supply model phases to archive their classification. The Python API uses causal rules by default. |
| Observed distance (NM) | Great-circle distances between consecutive valid positions, or a trapezoidal integral of ground speed. The library uses the method with the most covered seconds over the flight. A tie selects positions. |
| Fuel consumed (kg) | Decreases in remaining mass between adjacent samples, or a trapezoidal integral of nonnegative flow in kg/h. The method with more covered seconds wins, with ties going to mass. An increase in mass can indicate a refill or measurement noise and that interval is excluded from the depletion estimate. |
| Fuel used (percentage points) | Decreases between adjacent valid percentage readings are reported separately. A drop from 70% to 65% contributes five percentage points. This quantity has no mass equivalent without additional calibration. |
| Efficiency | NM/kg and kg/NM use sums over the same intervals with usable distance **and** fuel mass. A zero denominator yields a missing ratio. Each phase has its own distance, fuel, efficiency and coverage. |
| Quality and event count | Coverage fields give valid seconds for each quantity. The summary also gives missing readings, range violations, interval statistics and unobserved time. A missing event count means detection was not supplied. Zero means an event list was supplied and was empty. |

Compare coverage with total duration before interpreting a flight total. A partial track can have meaningful local efficiency and still understate the full trip distance. The median-based gap rule cannot establish a normal cadence from a single interval. The endpoint-to-endpoint distance also misses turns between sparse fixes.

## Comparing like flights

Profiles group by source, aircraft type, route and altitude reference. Unknown source, type or route excludes a flight from pooling. Altitude averages need a known reference. Each flight contributes one interpolated value at each progress point where adjacent observations support it. A mean is shown only where at least two flights contribute. Hover over the curve to see its contributor count. Equal progress means the same fraction of observed duration, so phase transitions may occur at different horizontal positions.

Similarity uses per-flight duration, mean ground speed, maximum altitude, distance and fuel mass when those features are comparable and vary across flights. Speed, fuel and distance totals need complete temporal coverage for their respective features. Distance and fuel also need a common calculation method. The library standardizes eligible features within a cohort, projects them into two dimensions with PCA, and evaluates K-means groups of size two or larger. The candidate with the highest silhouette score is reported. When no candidate meets the group-size rule, points can still be inspected without cluster assignments. Nearest-flight distances use the full standardized feature space. Separate PCA fits have different axes. The chart's cohort selector lets you view one fit at a time.

Treat cluster assignments and silhouette as exploratory descriptions of the selected sample. They can change when the collection grows. They do not establish that an aircraft or flight was abnormal.

## Python access and storage

```python
from flight_analyzer.history import FlightLibrary

library = FlightLibrary("work/library")
flights = library.search(aircraft_type="trainer", route="valley")
altitude = library.profiles(flights, channel="altitude")
speed = library.profiles(flights, channel="ground_speed")
fuel_flow = library.profiles(flights, channel="fuel_rate")
groups = library.similarity(flights)
```

Each summary references its recording under `archives/`. The filename is the SHA-256 of the Parquet bytes. An atomic file link publishes each finished archive before its catalog entry commits. Retrying the same flight ID with the same telemetry reuses the archive. An ID collision with different telemetry raises an error and keeps the stored flight intact. Supplying new phase or event results refreshes those summaries. To move a collection, copy both `flights.sqlite3` and `archives/` together after writers finish.
