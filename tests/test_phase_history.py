"""Phase summaries retain temporal support, assignment identity and telemetry provenance."""

import json
import sqlite3
from contextlib import closing

import numpy as np
import pandas as pd
import pytest

from flight_analyzer.fleet_plots import phase_comparison_figure
from flight_analyzer.history import FlightLibrary
from flight_analyzer.telemetry import normalize_flight


def add(
    lib, name, *, model="forest-A", datum="MSL", offset=0, provenance="synthetic", missing=False
):
    frame = pd.DataFrame(
        {
            "time": [0, 2, 6, 8, 60, 62],
            "altitude": np.array([0, 20, 60, 80, 600, 620]) + offset,
            "airspeed": [40, 50, 60, 70, 80, 90],
            "ground_speed": [10, 20, 30, 40, 50, 60],
            "fuel_rate": [36] * 6,
        }
    )
    if missing:
        frame.loc[1, "ground_speed"] = np.nan
    f = normalize_flight(
        frame,
        flight_id=name,
        source="synthetic",
        metadata={
            "route": "coastal",
            "aircraft_type": "trainer",
            "altitude_reference": datum,
            "provenance": {"altitude": provenance},
        },
    )
    return lib.add(
        f,
        phases=["climb", "cruise", "cruise", "cruise", "descent", "landing"],
        analysis_model={"phase": "random_forest", "artifact_sha256": model},
    )


def test_phase_comparison_uses_start_label_duration_and_valid_endpoints(tmp_path):
    lib = FlightLibrary(tmp_path)
    add(lib, "a")
    add(lib, "b", offset=40)
    add(lib, "partial", missing=True)
    add(lib, "other-method", model="forest-B")
    add(lib, "other-datum", datum="AGL")
    add(lib, "estimated", provenance="estimated")
    result = lib.phase_comparison(lib.search(), "cruise")
    row = result["flights"][0]
    assert row["status"] == "recorded"
    metrics = row["metrics"]
    assert metrics["duration_s"]["value"] == 6
    assert metrics["mean_altitude_ft"]["value"] == 50
    assert metrics["mean_ground_speed_kt"]["value"] == pytest.approx(170 / 6)
    assert metrics["mean_airspeed_kt"]["value"] == pytest.approx(350 / 6)
    assert metrics["fuel_used_kg"]["value"] == pytest.approx(0.06)
    assert metrics["mean_fuel_rate_kg_h"]["value"] == pytest.approx(36)
    partial = next(r for r in result["flights"] if r["flight_id"] == "partial")["metrics"][
        "mean_ground_speed_kt"
    ]
    assert partial["coverage_s"] == 2 and partial["value"] == 35
    altitude = next(g for g in result["cohorts"] if g["metric"] == "mean_altitude_ft")
    assert altitude["flight_ids"] == ["a", "b", "partial"] and altitude["coverage_s"] == 18
    speed = next(g for g in result["cohorts"] if g["metric"] == "mean_ground_speed_kt")
    assert speed["flight_ids"] == ["a", "b", "estimated"]
    assert all(g["phase_method_id"] == "forest-A" for g in result["cohorts"])
    unobserved = lib.phase_comparison(lib.search(), "unobserved")
    assert not unobserved["cohorts"]
    assert unobserved["flights"][0]["metrics"]["mean_altitude_ft"] == {
        "coverage_s": 0.0,
        "inputs": ["altitude", "synthetic"],
        "value": None,
    }
    assert phase_comparison_figure(result).layout.updatemenus[0].buttons
    absent = lib.phase_comparison(lib.search(), "takeoff")
    assert {r["status"] for r in absent["flights"]} == {"phase absent"} and not absent["cohorts"]
    assert "No matched cohort" in phase_comparison_figure(absent).layout.annotations[0].text
    with pytest.raises(ValueError, match="nonempty"):
        lib.phase_comparison([], " ")


def test_legacy_phase_aggregates_remain_available_without_replaying_other_labels(tmp_path):
    lib = FlightLibrary(tmp_path)
    add(lib, "old")
    add(lib, "new")
    with closing(sqlite3.connect(lib.database)) as db, db:
        row = json.loads(
            db.execute("SELECT summary_json FROM flights WHERE flight_id='old'").fetchone()[0]
        )
        del row["phase_channels"]
        db.execute("UPDATE flights SET summary_json=? WHERE flight_id='old'", (json.dumps(row),))
    out = lib.phase_comparison(lib.search(), "cruise")
    legacy = next(r for r in out["flights"] if r["flight_id"] == "old")
    assert legacy["status"] == "legacy duration and fuel only"
    assert legacy["metrics"]["fuel_used_kg"]["coverage_s"] == 6
    assert legacy["metrics"]["mean_airspeed_kt"]["coverage_s"] is None
    assert {c["metric"] for c in out["cohorts"]} == {
        "duration_s",
        "fuel_used_kg",
        "mean_fuel_rate_kg_h",
    }


def test_rules_have_identity_and_unidentified_supplied_labels_are_individual_only(tmp_path):
    lib = FlightLibrary(tmp_path)
    for name in ("rules-1", "rules-2", "external"):
        f = normalize_flight(
            pd.DataFrame({"time": [0, 3, 6], "altitude": [5, 5, 5], "ground_speed": [2, 2, 2]}),
            flight_id=name,
            source="synthetic",
            metadata={"route": "a", "aircraft_type": "b", "altitude_reference": "MSL"},
        )
        lib.add(f, phases=["ground"] * 3 if name == "external" else None)
    report = lib.phase_comparison(lib.search(), "ground")
    assert report["flights"][0]["phase_method_id"] is None
    assert all(
        c["flight_ids"] == ["rules-1", "rules-2"] and c["phase_method_id"] == "rules-v1"
        for c in report["cohorts"]
    )
    assert {"duration_s", "mean_altitude_ft", "mean_ground_speed_kt"} == {
        c["metric"] for c in report["cohorts"]
    }
