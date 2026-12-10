import hashlib

import numpy as np
import pandas as pd
import pytest

from flight_analyzer.measured_fuel import (
    analyze_volumetric_fuel,
    read_cirrus_flight,
    read_garmin_log,
)
from flight_analyzer.telemetry import normalize_flight


def make_log(path, channels="FQtyL,FQtyR,E1 FFlow", units="gals,gals,gph", rows=None):
    default = ["2026-03-11,15:22:46,-07:00,7,6,4", "2026-03-11,15:22:47,-07:00,7,6,4"]
    path.write_text(
        "#airframe_info, example\n#yyy-mm-dd,hh:mm:ss,hh:mm,"
        + units
        + "\nLcl Date,Lcl Time,UTCOfst,"
        + channels
        + "\n"
        + "\n".join(default if rows is None else rows),
        encoding="utf8",
    )
    return path


def test_log_accounts_for_exact_duplicates_partial_rows_and_offsets(tmp_path):
    complete = "2026-03-11,23:59:59,-07:00,7,6,4"
    source = make_log(
        tmp_path / "flight.csv", rows=[complete, complete, "2026-03-12,00:00:00,-07:00,7"]
    )
    f = read_garmin_log(source, flight_id="recording", source="measured")
    assert f.metadata["raw_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert f.metadata["source_rows"] == 3
    assert f.metadata["duplicate_source_lines"] == [5]
    assert f.metadata["partial_source_lines"] == [6]
    assert f.frame.time.tolist() == [0, 1]
    assert f.frame.timestamp.iloc[0] == pd.Timestamp("2026-03-12T06:59:59Z")
    assert pd.isna(f.frame.fuel_flow_gph.iloc[-1])
    assert f.metadata["provenance"]["fuel_left_gal"] == "measured"
    assert f.source == "measured"
    assert analyze_volumetric_fuel(f)["totals"]["flow_burn_gal"] is None


@pytest.mark.parametrize(
    ("source", "provenance"),
    [
        ("simulated", "synthetic"),
        ("synthetic", "synthetic"),
        ("unknown", "unknown"),
        ("custom", "unknown"),
    ],
)
def test_log_unit_checked_single_instrument_and_declared_source(tmp_path, source, provenance):
    path = make_log(
        tmp_path / "flow.csv",
        channels="E1 FFlow",
        units="gph",
        rows=["2026-03-11,15:22:46,-07:00,2", "2026-03-11,15:22:47,-07:00,4"],
    )
    f = read_garmin_log(path, flight_id="id", source=source)
    assert f.metadata["provenance"]["fuel_flow_gph"] == provenance
    assert f.metadata["missing_fuel_channels"] == ["FQtyL", "FQtyR"]
    totals = analyze_volumetric_fuel(f)["totals"]
    assert totals["mean_flow_gph"] == 3
    assert totals["tank_coverage_s"] == totals["paired_coverage_s"] == 0
    assert totals["signed_tank_decrease_gal"] is None and totals["flow_minus_tank_gal"] is None
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        read_cirrus_flight(path)


@pytest.mark.parametrize(
    ("keywords", "pattern"),
    [
        ({"units": "lb,gals,gph"}, "Unexpected Garmin unit"),
        ({"channels": "A,B,C"}, "Expected Garmin"),
        ({"rows": []}, "Empty Garmin"),
        ({"rows": ["2026-03-11,15:22:46,-07:00,1,2,3,4"]}, "Too many fields"),
        (
            {"rows": ["2026-03-11,15:22:46,-07:00,1,2,3", "2026-03-11,15:22:46,-07:00,4,2,3"]},
            "time",
        ),
    ],
)
def test_garmin_rejects_ambiguous_or_corrupt_input(tmp_path, keywords, pattern):
    with pytest.raises(ValueError, match=pattern):
        read_garmin_log(make_log(tmp_path / "source.csv", **keywords), flight_id="id")


def test_paired_support_signed_increases_and_gaps():
    # Both instruments support [0,2]. Only flow supports [2,3] and [3,4].
    # [4,10] is a long gap; [10,11] has only the two tank quantities.
    f = normalize_flight(
        pd.DataFrame(
            {
                "time": [0, 2, 3, 4, 10, 11],
                "fuel_flow_gph": [360, 360, 360, 720, 360, np.nan],
                "fuel_left_gal": [2, 3, np.nan, 2, 5, 3],
                "fuel_right_gal": [4, 4, 4, 4, 5, 5],
            }
        ),
        flight_id="two-fuel-channels",
    )
    analysis = analyze_volumetric_fuel(
        f, ["ground", "climb", "climb", "cruise", "cruise", "landing"], window_s=4
    )
    assert analysis["totals"] == pytest.approx(
        {
            "duration_s": 11,
            "interval_count": 5,
            "flow_coverage_s": 4,
            "flow_burn_gal": 0.45,
            "mean_flow_gph": 405,
            "tank_coverage_s": 3,
            "signed_tank_decrease_gal": 1,
            "paired_coverage_s": 2,
            "paired_flow_burn_gal": 0.2,
            "paired_tank_decrease_gal": -1,
            "flow_minus_tank_gal": 1.2,
        }
    )
    assert analysis["by_phase"]["unobserved"]["duration_s"] == 6
    assert analysis["by_phase"]["cruise"]["duration_s"] == 1
    assert analysis["by_phase"]["climb"]["flow_burn_gal"] == pytest.approx(0.25)
    assert analysis["by_phase"]["cruise"]["flow_burn_gal"] is None
    assert [w["start_s"] for w in analysis["windows"]] == [0, 4, 10]
    assert analysis["windows"][1]["paired_coverage_s"] == 0


def test_missing_phase_singleton_and_invalid_inputs():
    f = normalize_flight(pd.DataFrame({"time": [0], "fuel_left_gal": [1]}), flight_id="single-tank")
    assert analyze_volumetric_fuel(f)["windows"] == []
    assert analyze_volumetric_fuel(f)["totals"]["flow_burn_gal"] is None
    with pytest.raises(ValueError, match="one phase"):
        analyze_volumetric_fuel(f, ["ground", "climb"])
    with pytest.raises(ValueError, match="positive finite"):
        analyze_volumetric_fuel(f, window_s=np.nan)
    f.frame.loc[0, "time"] = np.inf
    with pytest.raises(ValueError, match="increasing"):
        analyze_volumetric_fuel(f)
