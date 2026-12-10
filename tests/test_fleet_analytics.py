"""Regression checks for comparable historical statistics."""

import json
import sqlite3
from contextlib import closing

import numpy as np
import pandas as pd
import pytest

from flight_analyzer.history import FlightLibrary
from flight_analyzer.partitions import evaluate_partitions
from flight_analyzer.telemetry import normalize_flight


def recording(
    ident,
    *,
    times=(0, 10, 20),
    altitude=(50, 50, 50),
    speed=90,
    source="measured",
    route="coastal",
    aircraft="trainer",
    datum="MSL",
    provenance="measured",
    absolute=None,
):
    seconds = np.asarray(times)
    frame = pd.DataFrame(
        {"time": seconds, "altitude": altitude, "ground_speed": speed, "airspeed": speed + 10}
    )
    if absolute:
        frame["timestamp"] = (pd.Timestamp(absolute) + pd.to_timedelta(seconds, unit="s")).map(
            lambda t: t.isoformat()
        )
    return normalize_flight(
        frame,
        flight_id=ident,
        source=source,
        metadata={
            "aircraft_type": aircraft,
            "route": route,
            "altitude_reference": datum,
            "provenance": {
                "altitude": provenance,
                "ground_speed": "measured",
                "airspeed": "measured",
            },
        },
    )


def test_equal_flight_distributions_preserve_cadence_provenance_and_gap_exposure(tmp_path):
    lib = FlightLibrary(tmp_path)
    lib.add(recording("brief", times=(0, 10, 20, 115, 125), altitude=[50] * 5))
    lib.add(recording("long", times=(0, 180, 360), altitude=[8000] * 3))
    lib.add(recording("different-input", provenance="estimated", altitude=[2000] * 3))
    result = lib.fleet()
    (cohort,) = result["cohorts"]
    alt = next(v for v in cohort["distributions"] if v["channel"] == "altitude")
    assert alt["provenance"] == "measured"
    assert alt["flights"] == 2 and alt["covered_s"] == 390
    assert sorted(v for v in alt["mean_percent"] if v) == [50, 50]
    q = next(r for r in result["quality"] if r["flight_id"] == "brief")
    assert (
        q["unobserved_s"] == 95
        and q["gap_count"] == 1
        and q["available_coverage_s"]["altitude"] == 30
    )


def test_baseline_uses_other_matching_flights_provenance_and_observed_support(tmp_path):
    lib = FlightLibrary(tmp_path)
    lib.add(recording("selected", times=(0, 25, 50, 75, 100), altitude=[500] * 5))
    lib.add(recording("a", times=(0, 10, 20, 95, 100), altitude=[100] * 5))
    lib.add(recording("b", times=(0, 25, 50, 75, 100), altitude=[300] * 5))
    lib.add(recording("other-provenance", provenance="estimated"))
    lib.add(recording("different-datum", datum="AGL"))
    lib.add(recording("different-source", source="synthetic"))
    result = lib.baseline("selected", points=5)
    assert set(result["peer_ids"]) == {"a", "b", "other-provenance"}
    profile = result["profiles"]["altitude"]
    assert profile["observed"] == [500] * 5
    assert profile["contributors"] == [2, 1, 1, 1, 2]
    assert profile["median"] == [200, None, None, None, 200]
    metric = next(r for r in result["metrics"] if r["metric"] == "mean_altitude_ft")
    assert metric["peer_ids"] == ["b"] and metric["median"] is None
    dur = next(r for r in result["metrics"] if r["metric"] == "duration_s")
    assert dur["median"] == 100 and dur["difference"] == 0
    one = lib.baseline("selected", lib.compare(["selected"]))
    assert one["peer_ids"] == [] and all(m["median"] is None for m in one["metrics"])
    assert lib.baseline_figure("selected").data
    with pytest.raises(ValueError, match="points"):
        lib.baseline("a", points=1)


def test_absolute_utc_months_correlation_and_matched_dimensions(tmp_path):
    lib = FlightLibrary(tmp_path)
    for i in range(5):
        lib.add(
            recording(
                f"flight-{i}",
                times=np.arange(3) * (i + 1),
                speed=10 * (i + 1),
                absolute="2021-03-01T00:30:00+02:00" if i < 4 else None,
            )
        )
    lib.add(recording("other-route", route="valley"))
    lib.add(recording("other-type", aircraft="jet"))
    lib.add(recording("unknown", source="unknown"))
    report = lib.fleet()
    (c,) = report["cohorts"]
    assert c["dated_flights"] == 4 and c["flights"] == 5
    duration = next(r for r in c["monthly"] if r["metric"] == "duration_s")
    assert (duration["month"], duration["flights"], duration["median"]) == ("2021-02", 4, 5)
    r = next(
        r for r in c["correlations"] if r["x"] == "duration_s" and r["y"] == "mean_ground_speed_kt"
    )
    assert r["n"] == 5 and r["r"] == pytest.approx(1)
    assert {r["dimension"] for r in report["comparisons"]} == {"aircraft_type", "route"}
    routes = next(
        r
        for r in report["comparisons"]
        if r["dimension"] == "route" and r["metric"] == "duration_s"
    )
    assert routes["matched"] == {
        "source": "measured",
        "aircraft_type": "trainer",
        "altitude_reference": "MSL",
    }
    assert set(routes["groups"]) == {"valley", "coastal"}
    plot = lib.fleet_figure()
    buttons = plot.layout.updatemenus[0].buttons
    assert set(["Recording quality", "Matched routes", "Monthly median · Duration"]).issubset(
        {b.label for b in buttons}
    )
    assert any(t.type == "heatmap" for t in plot.data)
    assert all(len(b.args[0]["visible"]) == len(plot.data) for b in buttons)
    assert len(lib.fleet_figure([]).data) == 1


def test_event_rates_require_common_model_and_scored_exposure(tmp_path):
    lib = FlightLibrary(tmp_path)
    for idx, digest in enumerate(["A", "A", "A", "B", None]):
        lib.add(
            recording(str(idx)),
            events=[],
            scored=[True, True, False],
            analysis_model={"artifact_sha256": digest},
        )
    result = lib.baseline("0")
    metric = next(r for r in result["metrics"] if r["metric"] == "anomaly_events_per_scored_hour")
    assert metric["peer_ids"] == ["1", "2"] and metric["median"] == 0


def test_legacy_catalog_reads_new_fields_without_overwriting_scoring(tmp_path):
    lib = FlightLibrary(tmp_path)
    lib.add(recording("v1"), events=[], scored=[True, True, True], analysis_model={"id": "legacy"})
    with closing(sqlite3.connect(lib.database)) as db, db:
        data = json.loads(db.execute("SELECT summary_json FROM flights").fetchone()[0])
        for k in (
            "start_utc",
            "channel_provenance",
            "band_exposure_s",
            "mean_airspeed_kt",
            "mean_altitude_ft",
        ):
            del data[k]
        db.execute("UPDATE flights SET summary_json=?", (json.dumps(data),))
    raw = lib.search()
    assert "band_exposure_s" not in raw[0]
    assert lib.fleet(raw)["quality"][0]["available_coverage_s"]["altitude"] == 20
    assert lib.search()[0]["analysis_model"] == {"id": "legacy"}
    assert lib.fleet([{"flight_id": "v1", "archive": "outside.parquet"}]) == lib.fleet()


def test_density_noise_ward_and_bounded_pairwise_labels(monkeypatch):
    from flight_analyzer import partitions

    monkeypatch.setattr(partitions, "PAIRWISE_LIMIT", 40)
    rng = np.random.default_rng(101)
    x = np.vstack(
        [rng.normal(0, 0.05, (30, 2)), rng.normal(3, 0.06, (30, 2)), rng.normal(10, 2, (4, 2))]
    )
    models = evaluate_partitions(x)
    assert set(models) == {"kmeans", "ward", "dbscan"}
    assert all(m["selected"]["silhouette"] > 0.5 for m in models.values())
    assert models["kmeans"]["selected"]["evaluated_flights"] == len(x)
    assert models["ward"]["selected"]["evaluated_flights"] == 40
    assert models["dbscan"]["assignments"].count(None) == len(x) - 40
    assert (
        models["dbscan"]["assignments"].count(-1)
        == models["dbscan"]["selected"]["noise_flights"]
        > 0
    )
    assert all(v is None for v in evaluate_partitions(np.zeros((4, 2)))["dbscan"]["assignments"])
