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

## Exposure, trends and comparable baselines

The **Collection analytics** selector in a comparison report opens altitude, ground speed and airspeed distributions, recording quality, monthly trends, flight-level correlations and clustering results. Matched route and aircraft-type views appear when the selection has comparison groups. The Python API exposes the plotted inputs with `library.fleet(rows)`. Search filters choose the candidate flights.

| View | Interpretation |
| --- | --- |
| Telemetry distributions | Each supported adjacent interval contributes its duration to the band containing the mean of its two endpoint readings. The chart averages each flight's percentage of covered time, giving a short, frequently sampled recording the same weight as a long flight. Hover for flight count and total covered seconds. Gaps, missing endpoints and negative speed readings contribute no exposure. Time spent crossing several bands inside one long sample interval is uncertain. |
| Calendar trends | The first absolute telemetry timestamp determines the UTC recording month. Each point shows a median across qualifying flights with its contributor count. Relative clocks, filenames and archive dates supply no calendar evidence. Months without observations have no point. Synthetic timestamps describe the simulation calendar. |
| Correlations | The heatmap reports Pearson correlation between flight-level summaries within one comparison context, with the pairwise number of eligible flights on hover. At least three flights and nonconstant measurements are required. The input method and provenance identify separate estimates. Correlations from small cohorts can change substantially with one additional flight. |
| Route and aircraft comparisons | Route summaries hold source, aircraft type and datum fixed. Aircraft-type summaries hold source, route and datum fixed. Each cell gives the median and number of flights for a common measurement method. These are descriptive statistics. Differences in mission, weather and sampling may still influence the result. |
| Recording quality | Per-flight gap counts, gap time, channel-specific temporal coverage, missing cells and range flags accompany the collection. Absent columns and missing readings in available columns remain distinct in the Python output. |

Add `--baseline FLIGHT_ID` to compare one identified flight with the other eligible flights selected by the search. The selected flight may be outside the search results. Both an aircraft type and route must be known, and the altitude panel requires a shared, known altitude reference. Each metric reports its observed value, peer median, interquartile range, difference, eligible peer IDs and coverage in seconds. An empirical interquartile range is a middle-half description of these peers.

```sh
flight-intel search work/library --aircraft-type trainer --route valley
flight-intel compare work/library --aircraft-type trainer --route valley --baseline FLIGHT_ID --output work/peers.html
```

Comparable whole-flight speed, altitude, distance and fuel metrics require full supported temporal coverage. Distance and fuel require matching calculation methods and channel provenance. Event frequency uses its scored exposure and requires the same model artifact digest. Channel profiles can use partial recordings. At each of 51 normalized time points, the selected flight is excluded from all peer statistics and at least two other eligible curves are required to show a median or quartiles. Hover to inspect the local contributor count. Unknown measurement provenance is identified explicitly and comparisons carrying that label deserve verification from the original source.

The new archive summaries cache UTC recording start, channel provenance, time-band exposure and time-weighted means. Existing catalogs remain readable. The analytics library reconstructs absent summary fields on demand from the matching immutable Parquet recording, preserving its archived model identity and event counts.

![Exposure distribution from twelve recorded synthetic trainer flights](screenshots/fleet-distributions.png)

![Selected synthetic flight and leave-one-out baseline](screenshots/fleet-baseline.png)

## Comparing a flight phase across recordings

Use `flight-intel compare work/library --phase cruise --output work/cruise.html` to compare the intervals classified as cruise. The phase comparison chart shows one selected measure at a time, its per-flight supported seconds and medians for eligible cohorts. The other collection panels describe the complete recordings selected by the phase filter.

The interval uses the classification at its starting observation. Altitude, airspeed and ground speed each use a trapezoidal average over covered seconds with both endpoints present. Fuel mass and fuel flow reuse the archive's fuel method, and percentage-point depletion has a separate unit. A gap longer than three median sample intervals is assigned to `unobserved`. The individual table preserves partial coverage and shows the phase model and recording context.

Cohort medians give equal weight to flights with complete coverage for the selected measure. They require at least two flights sharing source, aircraft type, route, altitude datum, phase classifier identity and measurement provenance. Altitude comparisons also require a known datum. Model-based assignments use the trained artifact digest. Built-in rules have an explicit revision. Imported phase assignments can declare a shared `analysis_model.phase_reference_id`. An unidentified method remains available for inspecting one flight. Records classified as `unknown` or `unobserved` have individual entries only.

Older catalog entries preserve the phase durations and fuel totals already calculated. **Legacy duration and fuel only** marks entries where the historical per-phase altitude and speed measurements were never archived. A missing number of covered seconds indicates unavailable historical evidence. Zero covered seconds means that the calculation ran and found no supported interval. To obtain the new measurements from an older model run, reanalyze its archive with the original trusted phase-model artifact. Source annotations are preserved separately.

```python
from flight_analyzer.history import FlightLibrary

library = FlightLibrary("work/library")
cruise = library.phase_comparison(library.search(), "cruise")
```

![Cruise altitude medians and individual covered measurements from synthetic recordings](screenshots/phase-comparison.png)

## Comparing clustering methods

K-means, Ward agglomerative clustering and DBSCAN share the same standardized, comparable per-flight inputs. Duration, the observed peak altitude and eligible speed, distance and fuel metrics can contribute. Observed peak altitude depends on sampling and track coverage. PCA supplies a two-dimensional view with explained variance on each axis. Every clustering candidate is evaluated in the full input space.

K-means and Ward try two through five groups, subject to the number of distinct flights and a minimum of two members in each group. DBSCAN tries three radii from the distribution of distances to the minimum-samples neighbor. A valid silhouette requires at least two non-noise groups of at least two flights each. K-means and Ward select the highest silhouette. DBSCAN selects the highest silhouette minus the fraction of flights assigned to noise. View every candidate's raw silhouette, cluster count, evaluated population and noise count in **Clustering evaluation**. A numeric group ID has meaning only within the selected cohort and algorithm. [Silhouette definition](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.silhouette_score.html) · [Ward linkage](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.AgglomerativeClustering.html) · [DBSCAN density and noise](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.DBSCAN.html)

For cohorts above 1,000 flights, a repeatable sample of 1,000 controls pairwise costs for Ward and DBSCAN. K-means still fits the full cohort. Large silhouette calculations use a seeded sample supplemented with cluster representatives. The Python result distinguishes density noise (`-1`) from unevaluated or unsupported assignments (`None`). Similarity distances use standardized features before projection. Refit the analysis when changing the selected flights.

## End-to-end inference and historical analytics benchmark

The second scale experiment ran the trained v2 model on 1,000 synthetic flights with independent seeds, before summarizing and archiving each flight. It included two aircraft profiles, three routes, 20-minute to four-hour missions, sampling intervals of 2–30 seconds, missing airspeed and fuel channels, irregular gaps and controlled disturbances. Each archive records its applied aircraft calibration. The trainer detector threshold was 5.182 and the commuter threshold was 10.604. Five hundred recordings included an explicit simulated UTC calendar. The two aircraft profiles had different clock availability in this workload. [Machine-readable timings, candidate models and environment](../experiments/history_inference.json)

| Measurement | Executed result |
| --- | ---: |
| Observations scored for phases and anomalies | 526,830 |
| Flights with an inserted gap | 333 |
| Altitude predictions with a matched five-second target | 84,250 |
| Generation and normalization | 11.94 s |
| Inference, including forecast alignment and grouping | 68.31 s |
| Summary and archival | 43.00 s |
| Collection statistics for all flights | 0.90 s |
| Cruise interval comparison for 1,000 flights and 42 matched metric groups | 0.18 s |
| Cluster model comparison across all six cohorts | 0.24 s |
| Leave-one-out baseline with 166 candidate peers | 1.75 s |
| Wall time | 126.76 s |
| Peak process working set, including native libraries | 273.78 MB |
| SQLite catalog and normalized Parquet files | 78.89 MB |

Across the six cohorts the selected K-means silhouettes were 0.602–0.638, Ward 0.604–0.638, and DBSCAN 0.545–0.701 on its retained flights. DBSCAN classified 3–25 flights as noise per cohort. The synthetic scenarios explicitly vary mission duration, producing structure that can drive all three algorithms. No operational cluster interpretation was validated. The detector produced 16,474 candidate events in these mixed-cadence recordings. This workload measures execution cost. Counted events include false alarms and cannot establish detector accuracy. Coarse clocks also restrict the number of usable five-second forecasts.

Reproduce with a freshly trained v2 artifact from the reference experiment and an empty directory. The benchmark uses one process and one native compute thread. Results depend on CPU, filesystem and competing work.

```sh
python scripts/benchmark_history_inference.py work/scored-library work/experiment/model.joblib --output work/scored-results.json
```

## Fuel volume in matched comparisons

A recording with engine flow in gallons per hour can contribute integrated recorder gallons and NM per recorded gallon to peer, monthly and phase comparisons. The scope needs full coverage for the corresponding measurements. Efficiency uses the overlap with the selected distance method. Shared units, source, route, type, provenance and phase assignment govern pooling. Gauges without engine flow support individual signed tank changes. A recording with an unspecified gallon standard retains its individual results. [Fuel measurement contract](telemetry.md)
