"""Exercise offline historical analysis with a deterministic multi-cohort collection."""

import argparse
import json
import platform
import sqlite3
from collections import Counter
from contextlib import closing
from importlib.metadata import version
from pathlib import Path
from statistics import median
from time import perf_counter

import pandas as pd

from flight_analyzer.history import FlightLibrary
from flight_analyzer.reporting import figure_html
from flight_analyzer.simulation import generate_flight
from flight_analyzer.telemetry import normalize_flight


def _read_samples(operation, repeats=5):
    elapsed = []
    for _ in range(repeats):
        start = perf_counter()
        result = operation()
        elapsed.append(perf_counter() - start)
    return result, {"repeats": repeats, "median_s": median(elapsed), "flights": len(result)}


def _browser_check(path: Path, channel: str) -> dict:
    from playwright.sync_api import sync_playwright

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            channel=channel,
            args=["--enable-unsafe-swiftshader", "--use-angle=swiftshader"],
        )
        page = browser.new_page()
        errors: list[str] = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.route("https://**/*", lambda route: route.abort())
        page.route("http://**/*", lambda route: route.abort())
        start = perf_counter()
        page.goto(path.resolve().as_uri())
        page.wait_for_function(
            "document.querySelectorAll('.js-plotly-plot .main-svg').length >= 2 && "
            "[...document.querySelectorAll('.js-plotly-plot')].every(p => p._fullLayout && p.data.length)"
        )
        page.wait_for_selector(".gl-container canvas")
        seconds = perf_counter() - start
        figures = page.locator(".js-plotly-plot").count()
        if errors or figures != 2:
            raise ValueError(f"Browser rendered {figures} figures, errors: {errors}")
        return {
            "channel": channel,
            "version": browser.version,
            "figures": figures,
            "page_load_and_plot_s": seconds,
            "network": "HTTP(S) blocked",
        }


def benchmark(directory: Path, flights: int, seed: int, browser: str | None) -> dict:
    if flights < 24:
        raise ValueError("Use at least 24 flights for four examples per aircraft and route")
    if directory.exists() and any(directory.iterdir()):
        raise ValueError("Use a new or empty directory for a reproducible archive benchmark")
    library = FlightLibrary(directory)
    timings = {"generate_s": 0.0, "normalize_s": 0.0, "summarize_and_archive_s": 0.0}
    expected_ids = set()
    sizes = []
    routes = ("valley", "coastal", "plateau")
    for i in range(flights):
        start = perf_counter()
        duration_s = (80 + (17 * i) % 120) * 5
        envelope = generate_flight(
            seed + i,
            anomalies=False,
            profile=("trainer", "commuter")[i % 2],
            route=routes[(i // 2) % len(routes)],
            duration_s=duration_s,
            step_s=5,
        )
        normalized_start = perf_counter()
        frame = pd.DataFrame(envelope["records"])
        flight = normalize_flight(
            frame,
            flight_id=envelope["flight_id"],
            source=envelope["source"],
            metadata=envelope["metadata"],
            events=envelope["events"],
        )
        archive_start = perf_counter()
        # Scope this run to archival statistics; carry the generator's reference phase.
        summary = library.add(
            flight,
            phases=flight.frame.flight_phase,
            analysis_model={"phase": "synthetic reference", "detector": None},
        )
        timings["generate_s"] += normalized_start - start
        timings["normalize_s"] += archive_start - normalized_start
        timings["summarize_and_archive_s"] += perf_counter() - archive_start
        expected_ids.add(summary["flight_id"])
        sizes.append(summary["sample_count"])

    all_rows, search_all = _read_samples(library.search)
    if len(expected_ids) != flights or {row["flight_id"] for row in all_rows} != expected_ids:
        raise ValueError("Archived IDs do not match the generated population")
    filters = {"source": "synthetic", "aircraft_type": "trainer", "route": "valley"}
    group, search_group = _read_samples(lambda: library.search(**filters))
    narrowed, search_duration = _read_samples(
        lambda: library.search(**filters, min_duration_s=600, max_duration_s=850)
    )
    if any(not 600 <= item["duration_s"] <= 850 for item in narrowed):
        raise ValueError("Duration filter returned an out-of-range flight")
    identifiers = [group[i]["flight_id"] for i in (0, len(group) // 2, -1)]
    compared, comparison = _read_samples(lambda: library.compare(identifiers))
    if [item["flight_id"] for item in compared] != identifiers:
        raise ValueError("Comparison did not return the requested flight IDs in order")
    with closing(sqlite3.connect(library.database)) as db:
        query_plan = [
            row[3]
            for row in db.execute(
                "EXPLAIN QUERY PLAN SELECT summary_json FROM flights WHERE source=? AND aircraft_type=? AND route=? ORDER BY flight_id",
                ("synthetic", "trainer", "valley"),
            )
        ]
    start = perf_counter()
    (profile,) = library.profiles(group)
    timings["cohort_altitude_profile_s"] = perf_counter() - start
    start = perf_counter()
    (cluster,) = library.similarity(group)
    timings["cohort_similarity_s"] = perf_counter() - start
    bins = Counter(point["cluster"] for point in cluster["points"])
    start = perf_counter()
    dashboard = figure_html(
        "Historical flight comparison",
        [library.figure(group), library.comparison_figure(group)],
        f"{len(group)} synthetic trainer flights on the valley route.",
    )
    output = directory / "comparison.html"
    output.write_text(dashboard, encoding="utf-8")
    timings["dashboard_recompute_and_html_write_s"] = perf_counter() - start
    archives = list(library.archives.glob("*.parquet"))
    catalog_bytes = library.database.stat().st_size
    archive_bytes = sum(path.stat().st_size for path in archives)
    return {
        "scope": "Synthetic generation, normalization, supplied phase summaries and archival. No telemetry model training or inference.",
        "environment": {
            "python": platform.python_version(),
            "system": platform.system(),
            "machine": platform.machine(),
            "sqlite": sqlite3.sqlite_version,
            **{
                key: version(key)
                for key in ("pandas", "pyarrow", "scikit-learn", "plotly", "flight-path-analyzer")
            },
        },
        "config": {"seed_start": seed, "flights": flights, "step_s": 5, "injected_events": 0},
        "collection": {
            "total_rows": sum(sizes),
            "min_rows_per_flight": min(sizes),
            "max_rows_per_flight": max(sizes),
            "groups": dict(
                sorted(Counter(f"{r['aircraft_type']}/{r['route']}" for r in all_rows).items())
            ),
            "parquet_files": len(archives),
            "parquet_bytes": archive_bytes,
            "catalog_bytes": catalog_bytes,
            "collection_bytes": catalog_bytes + archive_bytes,
        },
        "timings": timings,
        "queries": {
            "all": search_all,
            "cohort": search_group,
            "cohort_duration_600_to_850_s": search_duration,
            "three_ids": comparison,
            "cohort_query_plan": query_plan,
        },
        "cohort_analysis": {
            "cohort": profile["cohort"],
            "profile_points": len(profile["mean"]),
            "contributors_min": min(profile["contributors"]),
            "contributors_max": max(profile["contributors"]),
            "features": cluster["features"],
            "pca_points": len(cluster["points"]),
            "cluster_sizes": dict(sorted(bins.items())),
            "silhouette": cluster["silhouette"],
        },
        "html_bytes": output.stat().st_size,
        "browser": _browser_check(output, browser) if browser else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="New or empty benchmark collection directory")
    parser.add_argument("--flights", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=90000)
    parser.add_argument(
        "--browser",
        help="Optionally verify offline rendering with Playwright and an installed Chromium channel",
    )
    parser.add_argument("--output", type=Path, help="Summary JSON destination (default: stdout)")
    args = parser.parse_args()
    try:
        result = benchmark(args.directory, args.flights, args.seed, args.browser)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")
    report = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report, encoding="utf-8")
    else:
        print(report, end="")


if __name__ == "__main__":
    main()
