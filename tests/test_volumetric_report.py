import json

import pandas as pd
import pytest

from flight_analyzer.cli import main
from flight_analyzer.history import FlightLibrary
from flight_analyzer.reporting import analyze_flight
from flight_analyzer.telemetry import load_flight, normalize_flight


def test_native_volume_import_to_report(tmp_path):
    raw = tmp_path / "recorder.csv"
    raw.write_text(
        "#airframe_info,fixture\n"
        "#yyy-mm-dd,hh:mm:ss,hh:mm,gph,gals,gals\n"
        "Lcl Date,Lcl Time,UTCOfst,E1 FFlow,FQtyL,FQtyR\n"
        "2026-01-02,03:04:05,+00:00,36,5,5\n"
        "2026-01-02,03:04:15,+00:00,36,4.9,5\n"
        "2026-01-02,03:04:25,+00:00,36,4.8,5\n",
        encoding="utf8",
    )
    archive = tmp_path / "flight.parquet"
    assert main(["import-garmin", str(raw), str(archive), "--flight-id", "example"]) == 0
    assert main(["import-garmin", str(raw), str(archive)]) == 1
    report = tmp_path / "analysis.json"
    assert main(["report", str(archive), str(report)]) == 0
    data = json.loads(report.read_text(encoding="utf8"))
    fuel = data["volumetric_fuel"]
    assert data["source"] == "unknown"
    assert data["metadata"]["units"]["fuel_left_gal"] == "gal"
    assert data["summary"]["fuel_used_kg"] is None
    assert fuel["totals"]["flow_burn_gal"] == pytest.approx(0.2)
    assert fuel["totals"]["signed_tank_decrease_gal"] == pytest.approx(0.2)
    assert fuel["totals"]["flow_minus_tank_gal"] == pytest.approx(0)
    assert fuel["totals"]["paired_coverage_s"] == 20
    assert sum(v["flow_burn_gal"] for v in fuel["by_phase"].values()) == pytest.approx(0.2)


def test_flow_only_data_and_interrupted_clock(tmp_path):
    raw = tmp_path / "flow.csv"
    raw.write_text("time,fuel_flow_gph\n0,36\n1,36\n2,36\n60,36\n", encoding="utf8")
    result, _ = analyze_flight(load_flight(raw))
    fuel = result["volumetric_fuel"]["totals"]
    assert fuel["flow_coverage_s"] == 2
    assert fuel["flow_burn_gal"] == pytest.approx(0.02)
    assert fuel["flow_minus_tank_gal"] is None
    assert fuel["signed_tank_decrease_gal"] is None
    raw.write_text("time,airspeed\n0,40\n1,42\n", encoding="utf8")
    result, _ = analyze_flight(load_flight(raw))
    assert "volumetric_fuel" not in result


def test_volume_comparisons_require_matching_units_method_and_coverage(tmp_path):
    library = FlightLibrary(tmp_path / "library")
    for name, standard, gap, origin in [
        ("A", "us_liquid", False, "measured"),
        ("B", "us_liquid", False, "measured"),
        ("C", "us_liquid", False, "measured"),
        ("different_unit", "imperial", False, "measured"),
        ("unspecified", None, False, "measured"),
        ("partial", "us_liquid", True, "measured"),
        ("estimated", "us_liquid", False, "estimated"),
    ]:
        flight = normalize_flight(
            pd.DataFrame(
                {
                    "time": [0, 10, 20, 30],
                    "ground_speed": [100.0] * 4,
                    "fuel_flow_gph": [10.0, None if gap else 10.0, 10.0, 10.0],
                }
            ),
            flight_id=name,
            source="measured",
            metadata={
                "route": "example",
                "aircraft_type": "type",
                "gallon_standard": standard,
                "provenance": {"fuel_flow_gph": origin, "ground_speed": "measured"},
            },
        )
        library.add(
            flight,
            phases=["cruise"] * 4,
            analysis_model={"phase": "supplied", "phase_reference_id": "study"},
        )
    rows = library.search()
    from flight_analyzer.fleet_statistics import peer_metrics

    selection = next(r for r in rows if r["flight_id"] == "A")
    metrics = peer_metrics(selection, [r for r in rows if r["flight_id"] != "A"])
    efficiency = next(m for m in metrics if m["metric"] == "efficiency_nm_per_gal")
    assert efficiency["observed"] == pytest.approx(10.0)
    assert efficiency["peer_ids"] == ["B", "C"]
    grouped = library.phase_comparison(rows, "cruise")
    cohort = next(m for m in grouped["cohorts"] if m["metric"] == "efficiency_nm_per_gal")
    assert cohort["flight_ids"] == ["A", "B", "C"] and cohort["coverage_s"] == 90
    partial = next(r for r in rows if r["flight_id"] == "partial")
    assert partial["efficiency_volume_coverage_s"] == 10
    assert partial["efficiency_nm_per_gal"] == pytest.approx(10.0)
