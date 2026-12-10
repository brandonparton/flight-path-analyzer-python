from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import pytest

from flight_analyzer.history import FlightLibrary, summarize_flight
from flight_analyzer.telemetry import load_flight, normalize_flight


def flight(
    identifier="a",
    *,
    time=(0, 5, 10),
    aircraft="trainer",
    route="valley",
    source="synthetic",
    datum="MSL",
    **channels,
):
    return normalize_flight(
        pd.DataFrame({"time": time, **channels}),
        flight_id=identifier,
        source=source,
        metadata={"aircraft_type": aircraft, "route": route, "altitude_reference": datum},
    )


def test_distance_fuel_and_phase_use_overlapping_elapsed_seconds():
    value = flight(
        time=(0, 60, 180), ground_speed=[120, 120, 120], fuel_rate=[60, 60, 60], fuel=[50, 49, 47]
    )
    item = summarize_flight(value, phases=["climb", "cruise", "descent"], events=[])
    assert item["phase_durations_s"] == {"climb": 60, "cruise": 120}
    assert item["fuel_used_kg"] == pytest.approx(3)
    assert item["distance_nm"] == pytest.approx(6)
    assert item["efficiency_nm_per_kg"] == pytest.approx(2)
    assert item["fuel_kg_per_nm"] == pytest.approx(0.5)
    assert item["phase_summary"]["cruise"]["fuel_used_kg"] == pytest.approx(2)
    assert item["fuel_used_pct_points"] == pytest.approx(3)
    assert item["anomaly_events"] == 0


def test_missing_intervals_and_refueling_do_not_create_efficiency():
    value = flight(
        time=(0, 5, 10, 15, 200, 205),
        ground_speed=[80, 80, None, None, None, None],
        fuel_kg=[None, None, 5, 4, 4, 7],
        fuel=[None, None, 50, 49, 45, 50],
    )
    summary = summarize_flight(value, phases=["cruise"] * 6)
    assert summary["fuel_used_kg"] == 1
    assert summary["fuel_coverage_s"] == summary["distance_coverage_s"] == 5
    assert summary["efficiency_coverage_s"] == 0
    assert summary["efficiency_nm_per_kg"] is None
    assert summary["fuel_kg_per_nm"] is None
    assert summary["quality"]["gap_count"] == 1
    assert summary["phase_durations_s"]["unobserved"] == 185
    assert summary["anomaly_events"] is None


def test_wrapped_coordinates_invalid_positions_and_singletons():
    sample = flight(latitude=[0, 0, 120], longitude=[179.99, -179.99, 0])
    summary = summarize_flight(sample, phases=["unknown"] * 3)
    assert summary["distance_nm"] == pytest.approx(1.2, rel=0.01)
    assert summary["distance_coverage_s"] == 5
    assert summary["quality"]["range_violations"]["latitude"]["count"] == 1
    single = summarize_flight(flight(time=[0], fuel=[92.0]))
    assert single["distance_nm"] is single["fuel_used_pct_points"] is None
    assert single["phase_durations_s"] == {}
    with pytest.raises(ValueError, match="one phase"):
        summarize_flight(sample, phases=["cruise"])


def test_catalog_retries_conflict_and_filters(tmp_path):
    lib = FlightLibrary(tmp_path)
    a = flight(altitude=[1, 2, 3])
    with ThreadPoolExecutor(max_workers=2) as workers:
        rows = list(workers.map(lambda _: lib.add(a, phases=["ground"] * 3, events=[]), range(2)))
    assert rows[0] == rows[1]
    assert len(list(lib.archives.iterdir())) == 1
    archive = lib.directory / rows[0]["archive"]
    assert load_flight(archive).flight_id == "a"
    assert lib.add(load_flight(archive)) == rows[0]
    assert lib.add(a, events=[{}])["anomaly_events"] == 1
    assert lib.add(a)["anomaly_events"] == 1
    with pytest.raises(ValueError, match="different archive"):
        lib.add(flight(altitude=[2, 3, 4]))
    lib.add(flight("b", time=[0, 15, 30], aircraft="commuter", route="coast", altitude=[1, 2, 3]))
    assert [
        r["flight_id"]
        for r in lib.search(
            aircraft_type="trainer",
            source="synthetic",
            route="valley",
            min_duration_s=10,
            max_duration_s=10,
        )
    ] == ["a"]
    assert [r["flight_id"] for r in lib.compare(["b", "a"])] == ["b", "a"]
    assert not lib.search(route="' OR 1=1 --")
    with pytest.raises(ValueError, match="Unknown flight"):
        lib.compare(["missing"])
    with pytest.raises(ValueError, match="Minimum duration"):
        lib.search(min_duration_s=20, max_duration_s=10)


def test_profiles_skip_gaps_and_keep_sources_separate(tmp_path):
    lib = FlightLibrary(tmp_path)
    for ident, source, offset in [("a", "sim", 0), ("b", "sim", 2), ("c", "measured", 50)]:
        lib.add(
            flight(
                ident,
                source=source,
                time=[0, 1, 2, 9, 10],
                altitude=np.array([0, 1, 2, 9, 10]) + offset,
            )
        )
    (profile,) = lib.profiles(lib.search(), points=11)
    assert profile["mean"][:3] == [1, 2, 3]
    assert profile["contributors"][3:9] == [0] * 6
    assert profile["mean"][3:9] == [None] * 6
    assert profile["mean"][-2:] == [10, 11]
    assert lib.profiles(lib.search(source="measured")) == []
    assert lib.similarity(lib.search()) == []
    assert lib.figure([]).layout.title.text.endswith("0 flights")


def test_comparable_clusters_profiles_and_unknown_context(tmp_path):
    lib = FlightLibrary(tmp_path)
    for i, duration in enumerate([10, 11, 12, 60, 61, 62]):
        lib.add(
            flight(
                f"f{i}",
                time=[0, duration / 2, duration],
                altitude=[0, duration * 10, 0],
                ground_speed=[30, duration * 2, 35],
            )
        )
    lib.add(flight("unrelated", route=None, altitude=[900, 1200, 950]))
    rows = lib.search()
    (group,) = lib.similarity(rows)
    assert group["silhouette"] > 0.8
    assert {p["cluster"] for p in group["points"]} == {0, 1}
    assert all(p["nearest_flight"] != p["flight_id"] for p in group["points"])
    assert len(group["points"]) == 6
    assert len(lib.figure(rows).data) >= 5
