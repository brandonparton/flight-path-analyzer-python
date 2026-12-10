"""Measure complete model-scored historical archival on mixed-cadence synthetic recordings."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import platform
from collections import Counter, defaultdict
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from flight_analyzer.history import FlightLibrary
from flight_analyzer.models import analyze, load_model
from flight_analyzer.reporting import model_metadata
from flight_analyzer.simulation import PROFILES, ROUTES, generate_flight
from flight_analyzer.telemetry import normalize_flight


def peak_resident_bytes() -> int:
    if platform.system() == "Windows":
        from ctypes import wintypes

        class ProcessCounters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
                (key, ctypes.c_size_t)
                for key in (
                    "PeakWorkingSetSize",
                    "WorkingSetSize",
                    "QuotaPeakPagedPoolUsage",
                    "QuotaPagedPoolUsage",
                    "QuotaPeakNonPagedPoolUsage",
                    "QuotaNonPagedPoolUsage",
                    "PagefileUsage",
                    "PeakPagefileUsage",
                )
            ]

        counters = ProcessCounters()
        size = ctypes.sizeof(counters)
        counters.cb = size
        handle = wintypes.HANDLE(-1)
        if not ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), size):
            raise OSError("Cannot read process working-set counters")
        return int(counters.PeakWorkingSetSize)
    from importlib import import_module

    resource = import_module("resource")

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(rss if platform.system() == "Darwin" else rss * 1024)


def recording(i, seed):
    # Six scenarios span sampling, duration, missingness and source channels independently of cohort.
    scenario = (i // 6 + i % 6) % 6
    duration = (1200, 2400, 5400, 7200, 10800, 14400)[scenario] + (i * 19) % 240
    step = (2, 5, 10, 20, 15, 30)[scenario]
    raw = generate_flight(
        seed + i,
        profile=tuple(PROFILES)[i % 2],
        route=tuple(ROUTES)[i // 2 % 3],
        duration_s=duration,
        step_s=step,
        anomalies=i % 3 == 0,
    )
    frame = pd.DataFrame(raw["records"])
    if scenario in (2, 4):
        frame = frame.loc[~frame.time.between(duration * 0.41, duration * 0.52)].copy()
        frame.loc[frame.index % 11 == 0, "ground_speed"] = np.nan
    if scenario in (3, 5):
        frame = frame.drop(columns=["airspeed", "throttle", "roll", "fuel_kg", "fuel_rate", "fuel"])
    if i % 2 == 0:
        utc = pd.Timestamp("2020-01-01", tz="UTC") + pd.Timedelta(days=i % 366)
        frame["timestamp"] = (utc + pd.to_timedelta(frame.time, unit="s")).map(
            lambda t: t.isoformat()
        )
    raw["metadata"]["benchmark_scenario"] = scenario
    return normalize_flight(
        frame,
        flight_id=f"bench-{i:05d}-{raw['flight_id']}",
        source=raw["source"],
        metadata=raw["metadata"],
        events=raw["events"],
    ), scenario


def run(directory, model_path, flights, seed):
    if flights < 24:
        raise ValueError("Use at least 24 flights to exercise multi-flight cohorts")
    if directory.exists() and any(directory.iterdir()):
        raise ValueError("Choose a fresh working directory")
    lib = FlightLibrary(directory)
    with model_path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    model = load_model(model_path)
    profile_info = {p: model_metadata(model, digest, aircraft_type=p) for p in PROFILES}
    times: dict[str, float] = defaultdict(float)
    scenarios: Counter[int] = Counter()
    counts: Counter[str] = Counter()
    sizes = []
    lengths = []
    start = perf_counter()
    with threadpool_limits(limits=1):
        for i in range(flights):
            begin = perf_counter()
            flight, scenario = recording(i, seed)
            scenarios[scenario] += 1
            generated = perf_counter()
            result, events = analyze(
                flight.frame,
                flight.flight_id,
                model,
                aircraft_type=flight.metadata.get("aircraft_type"),
            )
            inferred = perf_counter()
            scored = result.anomaly_score.notna()
            summary = lib.add(
                flight,
                phases=result.phase,
                events=events if scored.any() else None,
                scored=scored,
                analysis_model=profile_info[flight.metadata["aircraft_type"]],
            )
            times["generate_and_normalize_s"] += generated - begin
            times["model_inference_s"] += inferred - generated
            times["summarize_and_archive_s"] += perf_counter() - inferred
            sizes.append(len(result))
            lengths.append(summary["duration_s"])
            counts["scored_rows"] += int(scored.sum())
            counts["phase_classified_rows"] += int((result.phase != "unknown").sum())
            counts["grouped_events"] += len(events)
            counts["forecasted_altitudes"] += int(result.expected_altitude.notna().sum())
            counts["recorded_utc_flights"] += int(summary["start_utc"] is not None)
            counts["flights_with_gaps"] += int(summary["quality"]["gap_count"] > 0)
        begin = perf_counter()
        rows = lib.search()
        fleet = lib.fleet(rows)
        times["fleet_statistics_s"] = perf_counter() - begin
        begin = perf_counter()
        cruise = lib.phase_comparison(rows, "cruise")
        times["cruise_phase_comparison_s"] = perf_counter() - begin
        begin = perf_counter()
        clusters = lib.similarity(rows)
        times["cluster_comparison_s"] = perf_counter() - begin
        begin = perf_counter()
        baseline = lib.baseline(rows[0]["flight_id"], rows)
        times["leave_one_out_baseline_s"] = perf_counter() - begin
    counts["total_rows"] = sum(sizes)
    return {
        "scope": "Synthetic research workload, single process, one native thread. Existing trusted model; training time excluded.",
        "environment": {
            "system": platform.system(),
            "architecture": platform.machine(),
            "python": platform.python_version(),
            **{n: version(n) for n in ("scikit-learn", "numpy", "pandas", "pyarrow")},
        },
        "models_by_aircraft_type": profile_info,
        "seed": seed,
        "flights": flights,
        "scenarios": dict(scenarios),
        "counts": dict(counts),
        "rows_per_flight_range": [min(sizes), max(sizes)],
        "duration_s_range": [min(lengths), max(lengths)],
        "timings_s": dict(times),
        "wall_s": perf_counter() - start,
        "peak_resident_bytes": peak_resident_bytes(),
        "parquet_bytes": sum(p.stat().st_size for p in lib.archives.glob("*.parquet")),
        "catalog_bytes": lib.database.stat().st_size,
        "cruise_comparison": {
            "phase_rows": sum(r["status"] == "recorded" for r in cruise["flights"]),
            "comparable_metric_groups": len(cruise["cohorts"]),
        },
        "baseline_peer_count": len(baseline["peer_ids"]),
        "cohorts": [
            {
                "context": c["context"],
                "flights": c["flights"],
                "dated_flights": c["dated_flights"],
                "cluster_candidates": {
                    n: {"selected": a["selected"], "trials": a["trials"]}
                    for n, a in next(
                        (g["algorithms"] for g in clusters if g["cohort"] == c["context"]), {}
                    ).items()
                },
            }
            for c in fleet["cohorts"]
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--flights", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=47000)
    args = parser.parse_args()
    output = run(args.directory, args.model, args.flights, args.seed)
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
