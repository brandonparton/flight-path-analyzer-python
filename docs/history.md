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

Open the HTML locally. The first figure shows the duration distribution, distance and fuel efficiency, and mean altitude by flight progress. Two comparable flights support a mean profile. Four with varying measurements can support the similarity panel. Search uses inclusive durations in seconds. To compare particular flights, repeat `--flight-id` with the IDs printed by search.

The second figure overlays actual altitude observations and 3D trajectories. Select **Flight progress** to align flights of different lengths or **Elapsed time** to compare minutes from the start. Click a flight in the legend to toggle its altitude, trajectory, phase bars and event rate together. Read the altitude reference in the hover label before comparing heights. The view includes the first 12 flights in selection order and displays up to 1,500 observations from each. Lines break across gaps and missing measurements even when the display skips over them. The 3D view also breaks at the antimeridian. The stored recordings and metrics keep their original resolution.

## Reading the numbers

| Quantity | How the library calculates it |
| --- | --- |
| Duration and phases | Duration spans the first to last observation. Each interval takes its starting observation's phase. Gaps exceeding three times the flight's median interval are marked `unobserved` and excluded from distance and fuel calculations. Supply model phases to archive their classification. The Python API uses causal rules by default. |
| Observed distance (NM) | Great-circle distances between consecutive valid positions, or a trapezoidal integral of ground speed. The library uses the method with the most covered seconds over the flight. A tie selects positions. |
| Fuel consumed (kg) | Decreases in remaining mass between adjacent samples, or a trapezoidal integral of nonnegative flow in kg/h. The method with more covered seconds wins, with ties going to mass. An increase in mass can indicate a refill or measurement noise and that interval is excluded from the depletion estimate. |
| Fuel used (percentage points) | Decreases between adjacent valid percentage readings are reported separately. A drop from 70% to 65% contributes five percentage points. This quantity has no mass equivalent without additional calibration. |
| Efficiency | NM/kg and kg/NM use sums over the same intervals with usable distance **and** fuel mass. A zero denominator yields a missing ratio. Each phase has its own distance, fuel, efficiency and coverage. |
| Quality and event count | Coverage fields give valid seconds for each quantity. The summary also gives missing readings, range violations, interval statistics and unobserved time. A missing event count means detection was not supplied. Zero means an event list was supplied and was empty. |
| Event starts per scored hour | Both ends of an interval must have a detector score, and the interval must pass the gap check. The numerator counts event starts inside these intervals, including their endpoints. The denominator is their total duration in hours. The chart omits the rate when event timing or exposure is unknown, or exposure is zero. Hover to see the count and number of scored seconds behind a rate. |

Compare coverage with total duration before interpreting a flight total. A partial track can have meaningful local efficiency and still understate the full trip distance. The median-based gap rule cannot establish a normal cadence from a single interval. The endpoint-to-endpoint distance also misses turns between sparse fixes.

## Comparing like flights

Profiles group by source, aircraft type, route and altitude reference. Unknown source, type or route excludes a flight from pooling. Altitude averages need a known reference. Each flight contributes one interpolated value at each progress point where adjacent observations support it. A mean is shown only where at least two flights contribute. Hover over the curve to see its contributor count. Equal progress means the same fraction of observed duration, so phase transitions may occur at different horizontal positions.

Similarity uses per-flight duration, mean ground speed, maximum altitude, distance and fuel mass when those features are comparable and vary across flights. Speed, fuel and distance totals need complete temporal coverage for their respective features. Distance and fuel also need a common calculation method. The library standardizes eligible features within a cohort, projects them into two dimensions with PCA, and evaluates K-means groups of size two or larger. The candidate with the highest silhouette score is reported. When no candidate meets the group-size rule, points can still be inspected without cluster assignments. Nearest-flight distances use the full standardized feature space. Separate PCA fits have different axes. The chart's cohort selector lets you view one fit at a time.

Treat cluster assignments and silhouette as exploratory descriptions of the selected sample. They can change when the collection grows.

## Python access and storage

```python
from flight_analyzer.history import FlightLibrary

library = FlightLibrary("work/library")
flights = library.search(aircraft_type="trainer", route="valley")
altitude = library.profiles(flights, channel="altitude")
speed = library.profiles(flights, channel="ground_speed")
fuel_flow = library.profiles(flights, channel="fuel_rate")
groups = library.similarity(flights)
overlay = library.comparison_figure(flights)
```

Each summary references its recording under `archives/`. The filename is the SHA-256 of the Parquet bytes. An atomic file link publishes each finished archive before its catalog entry commits. Retrying the same flight ID with the same telemetry reuses the archive. An ID collision with different telemetry raises an error and keeps the stored flight intact. Supplying analysis results replaces the whole phase and event summary, including detector exposure and model identity. A bare Python retry with the same flight preserves its previous analysis. A CLI archive run without a model stores rule phases and clears prior detections. To move a collection, copy both `flights.sqlite3` and `archives/` together after writers finish.

## Verification

The comparison was exercised with six clean synthetic trainer flights on the valley route, using seeds 1–6, a five-second interval and durations of 1,130–1,780 seconds in 130-second steps. The six-flight cohort's silhouette was 0.4525. In a headless Edge run, the offline HTML rendered both figures. Selecting flight progress changed the altitude axis to 0–100%, and toggling one flight hid its three available traces. No detector was used for those six flights, so the rate panel reported missing exposure.

The history tests also cover irregular clocks, missing measurements, latitude bounds and the antimeridian, partial detector coverage, simultaneous imports and ID collisions. A fixture with a declared measured altitude channel in metres and a clock in milliseconds verifies conversion to feet and seconds through archive readback and chart rendering. These checks exercise the software's handling of measured units and synthetic fixtures.

## Thousand-flight collection benchmark

The scale run generated 1,000 clean synthetic flights across two aircraft profiles and three routes. The recordings contain 140,580 observations at five-second intervals. The archive occupies 35.24 MB in decimal bytes, including its SQLite catalog. Generation took 2.27 s, normalization 5.45 s, and calculation of summaries plus durable archival 41.18 s on the recorded Windows environment. The generator supplied reference phases. This run measures the storage and collection workflow independently of telemetry model inference. [Full results and environment](../experiments/collection.json)

Reading all 1,000 summaries took 39.2 ms. A search using the SQLite context index returned the 167 synthetic trainer flights on the valley route in 6.56 ms. Adding duration bounds of 600–850 s returned 75 flights in 3.41 ms. Fetching three named summaries in the requested order took 0.46 ms. These are medians of five successive reads with normal OS caching.

All 167 flights contributed to each of 51 mean altitude samples. The profile took 1.03 s. Standardized five-feature PCA, nearest-flight matching and silhouette-based K-means selection took 0.139 s. The selected groups contained 86 and 81 flights and their silhouette was 0.465. Recomputing the cohort charts and writing the standalone HTML took 1.92 s. Both figures, including the 3D overlay, rendered in headless Edge in 1.91 s with HTTP(S) blocked.

To reproduce, choose a new or empty local collection directory. The script keeps the catalog, Parquet files and comparison HTML there.

```bash
python scripts/benchmark_collection.py work/collection-scale --output work/collection-scale-results.json
```

For optional browser timing, install Playwright and run the same command against a new directory with `--browser msedge` or `--browser chrome` for an installed Chromium channel. The benchmark writes aggregate JSON suitable for comparison across machines.
