import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from flight_analyzer.telemetry import (
    load_flight,
    normalize_flight,
    resample,
    save_parquet,
    smooth,
    synchronize,
)


def flight(**columns):
    return normalize_flight(pd.DataFrame(columns), flight_id="A")


def test_original_sample_preserved():
    path = Path(__file__).resolve().parents[1] / "data" / "flight_data.json"
    result = load_flight(path, source="simulated")
    assert result.flight_id == "flight_data"
    assert result.quality["record_count"] == 17
    assert result.frame["time"].iloc[-1] == 1380
    assert result.metadata["provenance"]["fuel"] == "synthetic"
    assert result.metadata["raw_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert result.frame["yaw"].iloc[-1] == -100
    assert "ground_speed" in result.quality["unavailable"]


def test_missing_values_flags_and_extension_columns_preserved():
    raw = pd.DataFrame(
        {
            "time": [-1, 0, 4],
            "throttle": [100, None, 110],
            "fuel": [20, 12, 4],
            "latitude": [90, -100, 0],
            "custom": ["abc", "x", None],
        }
    )
    before = raw.copy()
    result = normalize_flight(raw, flight_id="demo")
    pd.testing.assert_frame_equal(raw, before)
    assert result.quality["missing"] == {"throttle": 1, "custom": 1}
    assert result.quality["range_violations"] == {
        "latitude": {"count": 1, "first_records": [2]},
        "throttle": {"count": 1, "first_records": [3]},
    }
    assert result.quality["duration_s"] == 5
    assert result.quality["median_interval_s"] == 2.5
    assert result.frame.at[2, "throttle"] == 110
    assert result.metadata["provenance"]["fuel"] == "unknown"
    json.dumps(result.quality, allow_nan=False)


def test_envelope_conversions_and_parquet_round_trip(tmp_path):
    path = tmp_path / "raw.json"
    payload = {
        "flight_id": "scenario-1",
        "source": "synthetic",
        "metadata": {
            "units": {"altitude": "m", "time": "ms", "ground_speed": "m/s"},
            "provenance": {"ground_speed": "calculated"},
            "generator_seed": 8,
        },
        "events": [{"start": 2.0, "end": 3.0, "category": "spike"}],
        "campaign": "x",
        "records": [
            {"time": 1000, "altitude": 304.8, "ground_speed": None, "note": "a"},
            {"time": 3000, "altitude": 0, "ground_speed": 1852 / 3600, "note": "b"},
        ],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    item = load_flight(path)
    assert item.frame["time"].tolist() == [1, 3]
    assert item.frame.at[0, "altitude"] == pytest.approx(1000)
    assert item.frame.at[1, "ground_speed"] == pytest.approx(1)
    assert "airspeed" not in item.frame
    assert item.metadata["envelope_fields"] == {"campaign": "x"}
    assert item.metadata["processing"][0]["from"] == payload["metadata"]["units"]
    assert item.metadata["units"]["altitude"] == "ft"
    dest = tmp_path / "normalized.parquet"
    save_parquet(item, dest)
    copy = load_flight(dest)
    pd.testing.assert_frame_equal(copy.frame, item.frame, check_dtype=False)
    assert (copy.events, copy.source, copy.flight_id) == (
        payload["events"],
        "synthetic",
        "scenario-1",
    )
    assert copy.metadata == item.metadata
    assert copy.quality == item.quality
    with pytest.raises(FileExistsError):
        save_parquet(item, dest)
    assert {f.name for f in tmp_path.iterdir()} == {"raw.json", "normalized.parquet"}


def test_external_parquet_and_csv_metadata(tmp_path):
    table = pd.DataFrame(
        {
            "timestamp": ["2025-01-01T01:00:00+01:00", "2025-01-01T00:00:12Z"],
            "airspeed": [80, 85],
            "flight_id": ["leg-a"] * 2,
            "aircraft_type": ["trainer"] * 2,
            "source": ["synthetic"] * 2,
            "route": ["A to B"] * 2,
        }
    )
    csv_path = tmp_path / "different-name.csv"
    table.to_csv(csv_path, index=False)
    pqt_path = tmp_path / "different-name.parquet"
    pq.write_table(pa.Table.from_pandas(table), pqt_path)
    for path in (csv_path, pqt_path):
        result = load_flight(path)
        assert result.flight_id == "leg-a"
        assert result.source == "synthetic"
        assert result.metadata["aircraft_type"] == "trainer"
        assert result.metadata["route"] == "A to B"
        assert result.frame["time"].tolist() == [0, 12]
        assert str(result.frame["timestamp"].dt.tz) == "UTC"
        assert result.metadata["provenance"]["time"] == "calculated"
        with pytest.raises(ValueError, match="Conflicting flight_id"):
            load_flight(path, flight_id="other")
        with pytest.raises(ValueError, match="Conflicting source"):
            load_flight(path, source="real-world")


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("time,altitude\n0,1,2", "fields, expected"),
        ("time,altitude\n0", "fields, expected"),
        ("time,altitude,altitude\n0,2,3", "headers"),
        ("time,,altitude\n0,2,3", "headers"),
        ('time,altitude\n"unclosed', "Invalid CSV"),
        ("time,altitude\n0,inf", "finite numbers"),
        ("time,altitude\n0,NA", "finite numbers"),
        ("time,altitude\n,200", "timestamp"),
    ],
)
def test_malformed_csv(tmp_path, text, message):
    path = tmp_path / "test.csv"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_flight(path)


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ("[]", "at least one"),
        ("null", "array"),
        ("{}", "array"),
        ("[3]", "array"),
        ('[{"time":0,"time":1,"altitude":4}]', "Duplicate JSON"),
        ('[{"time":0,"altitude":NaN}]', "Invalid JSON number"),
        ('[{"time":0,"altitude":true}]', "boolean"),
        ('[{"time":0,"ground_speed":1e999}]', "finite numbers"),
        ('[{"time":0}]', "recognized measurement"),
        ('[{"latitude":10}]', "Supply relative"),
        ('{"records":[{"time":1,"fuel":5}],"metadata":[]}', "metadata"),
        ('{"records":[{"time":1,"fuel":5}],"events":"yes"}', "events"),
    ],
)
def test_malformed_json(tmp_path, payload, message):
    path = tmp_path / "test.json"
    path.write_text(payload, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_flight(path)


@pytest.mark.parametrize(
    ("cols", "message"),
    [
        ({"time": [1, 1]}, "Duplicate"),
        ({"time": [3, 2]}, "out-of-order"),
        ({"timestamp": ["2024-11-01", "2024-11-02"]}, "UTC offset"),
        ({"timestamp": ["bobZ", "billZ"]}, "ISO-8601"),
        (
            {"time": [1, 3], "timestamp": ["2024-01-01T00:00:00Z", "2024-01-01T00:00:01Z"]},
            "intervals disagree",
        ),
        ({"flight_id": ["a", "b"], "time": [2, 3]}, "Multiple flight_id"),
    ],
)
def test_invalid_time_and_mixed_flights(cols, message):
    with pytest.raises(ValueError, match=message):
        flight(airspeed=[80, 90], **cols)


def test_unrecognized_units_and_provenance(tmp_path):
    path = tmp_path / "raw.json"
    payload = {"records": [{"time": 0, "altitude": 55}], "metadata": {"units": {"altitude": "mi"}}}
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported unit"):
        load_flight(path)
    payload["metadata"] = {"provenance": {"altitude": "other"}}
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="provenance"):
        load_flight(path)


def test_resampling_retains_missingness_and_avoids_future():
    item = flight(time=[-1, 1, 4], airspeed=[10, None, 30])
    before = item.frame.copy()
    aligned = resample(item, interval_s=1, max_age_s=1)
    assert aligned["time"].tolist() == [-1, 0, 1, 2, 3, 4]
    np.testing.assert_allclose(
        aligned["airspeed"], [10, 10, np.nan, np.nan, np.nan, 30], equal_nan=True
    )
    np.testing.assert_allclose(aligned["sample_age_s"], [0, 1, 0, 1, np.nan, 0], equal_nan=True)
    aligned = synchronize(item, [-10, 0, 4, 12], max_age_s=0)
    np.testing.assert_allclose(aligned["airspeed"], [np.nan, np.nan, 30, np.nan], equal_nan=True)
    pd.testing.assert_frame_equal(before, item.frame)


def test_time_window_and_circular_smoothing():
    item = flight(time=[0, 2, 4, 7], heading=[359, 1, 0, None], fuel_rate=[4, 8, 22, 30])
    view = smooth(item, ["heading", "fuel_rate"], window_s=3)
    assert abs(((view.at[1, "heading_mean"] + 180) % 360) - 180) < 1e-8
    assert pd.isna(view.at[3, "heading_mean"])
    assert view["fuel_rate_mean"].tolist() == [4, 6, 15, 30]
    assert "heading_mean" not in item.frame
    opposed = smooth(flight(time=[0, 1], yaw=[90, -90]), ["yaw"], window_s=2)
    assert pd.isna(opposed.at[1, "yaw_mean"])


def test_processing_arguments_and_single_sample():
    single = flight(time=[10], pitch=[2])
    assert single.quality["median_interval_s"] is None
    assert resample(single, interval_s=5, max_age_s=0)["pitch"].tolist() == [2]
    with pytest.raises(ValueError, match="interval_s"):
        resample(single, interval_s=0, max_age_s=0)
    with pytest.raises(ValueError, match="max_age_s"):
        synchronize(single, [0], max_age_s=-1)
    with pytest.raises(ValueError, match="window_s"):
        smooth(single, ["pitch"], window_s=0)
    with pytest.raises(ValueError, match="Unavailable"):
        smooth(single, ["ground_speed"], window_s=2)


def test_unusually_large_collection_without_row_loss():
    count = 100_000
    values = np.arange(count, dtype=float)
    item = flight(time=values, ground_speed=np.full(count, 200.0))
    assert item.quality["record_count"] == count
    assert item.frame["time"].iloc[-1] == count - 1


def test_fractional_regular_grid_keeps_exact_final_observation():
    item = flight(time=[0, 0.3], pitch=[2, 9])
    final = resample(item, interval_s=0.1, max_age_s=0).iloc[-1]
    assert final["time"] == 0.3
    assert final["pitch"] == 9


@pytest.mark.parametrize("invalid", [pd.Timestamp("2025-01-01"), pd.Timedelta("3s"), 4 + 2j])
def test_typed_nonmeasurement_data_rejected(invalid):
    with pytest.raises(ValueError, match="real numeric"):
        flight(time=[1], airspeed=[invalid])
