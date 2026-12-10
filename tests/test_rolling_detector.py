import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from flight_analyzer.features import flight_features
from flight_analyzer.models import Sample
from flight_analyzer.rolling_detector import (
    RollingCalibration,
    RollingSettings,
    analyze_rolling,
    calibrate_rolling,
    load_calibration,
    rolling_evidence,
)


def test_irregular_scores_match_direct_disjoint_clock_windows_and_scaling():
    time = np.array([0, 1, 3, 5, 8, 9, 13, 16, 17, 20, 23, 26, 29])
    values = np.array([100, 99, 101, 101, 100, 102, 100, 103, 104, 104, 105, 105, 106], dtype=float)
    frame = pd.DataFrame({"time": time, "airspeed": values}, index=np.arange(101, 114))
    phases = np.full(len(time), "cruise")
    settings = RollingSettings(reference_s=12, recent_s=5, min_reference=3, min_recent=2)
    rows = rolling_evidence(frame, phases, settings)
    assert rows.index.equals(frame.index)
    for i, now in enumerate(time):
        history = values[(time > now - 17) & (time <= now - 5)]
        recent = values[(time > now - 5) & (time <= now)]
        if len(history) < 3:
            assert (
                pd.isna(rows.anomaly_score.iloc[i]) and rows.rolling_available_channels.iloc[i] == 0
            )
            continue
        reference = np.median(history)
        scale = max(1, np.diff(np.quantile(history, [0.25, 0.75]))[0] / 1.349)
        point = abs(values[i] - reference) / scale
        shift = abs(np.median(recent) - reference) / scale * np.sqrt(2) if len(recent) >= 2 else 0
        assert rows.anomaly_score.iloc[i] == pytest.approx(max(point, shift))
        assert rows.rolling_feature.iloc[i] == "airspeed"
        assert rows.rolling_available_channels.iloc[i] == 1
        assert rows.rolling_expected.iloc[i] == pytest.approx(reference)
    pd.testing.assert_frame_equal(
        rolling_evidence(frame.iloc[:9], phases[:9], settings), rows.iloc[:9]
    )


def test_phase_changes_gaps_missing_channels_and_unknown_reset_the_reference():
    t = np.r_[np.arange(0, 120, 5), np.arange(200, 260, 5)]
    frame = pd.DataFrame({"time": t, "pitch": np.repeat(4.0, len(t))})
    phase = np.where(t < 60, "climb", "cruise").astype(object)
    phase[-1] = "unknown"
    frame.loc[frame.time == 105, "pitch"] = np.nan
    settings = RollingSettings(
        reference_s=45, recent_s=10, max_gap_s=15, min_reference=3, min_recent=2
    )
    rows = rolling_evidence(frame, phase, settings)
    assert (
        rows.loc[
            frame.time.isin([0, 60, 65, 70, 75, 105, 200, 205, 210, 215, 255]), "anomaly_score"
        ]
        .isna()
        .all()
    )
    assert (rows.loc[frame.time.isin([20, 80, 110, 220]), "anomaly_score"] == 0).all()
    with pytest.raises(ValueError, match="one inferred phase"):
        rolling_evidence(frame, phase[:1], settings)


def test_calibration_uses_only_complete_clean_validation_flights_and_roundtrips(tmp_path):
    t = np.arange(0, 400, 5)
    frame = pd.DataFrame({"time": t, "pitch": 5.0 + np.sin(t / 12)})
    phases = np.full(len(t), "cruise")
    clean = Sample("normal", frame, flight_features(frame), [])
    abnormal = Sample("injected", frame, flight_features(frame), [{"start_s": 60, "end_s": 65}])
    digest = "c" * 64
    fitted = calibrate_rolling(
        [clean, abnormal], [phases, phases], phase_model_sha256=digest, source="synthetic"
    )
    reference = rolling_evidence(frame, phases).anomaly_score.dropna()
    assert fitted.flight_ids == ["normal"]
    assert fitted.normal_rows == len(reference)
    assert fitted.threshold == np.quantile(reference, 0.99)
    path = tmp_path / "rolling.json"
    path.write_text(json.dumps({"calibration": fitted.as_dict()}))
    assert load_calibration(path, phase_model_sha256=digest) == fitted
    with pytest.raises(ValueError, match="same phase model"):
        load_calibration(path)
    with pytest.raises(ValueError, match="distinct validation"):
        calibrate_rolling([clean, clean], [phases, phases])
    with pytest.raises(ValueError, match="scorable reviewed normal"):
        calibrate_rolling([abnormal], [phases])
    path.write_text('{"threshold": 1}')
    with pytest.raises(ValueError, match="Invalid rolling calibration"):
        load_calibration(path)


def test_grouped_rolling_events_have_interpretable_peak_evidence_and_abstention():
    t = np.arange(0, 300, 5)
    speeds = np.full(len(t), 100.0)
    speeds[(t >= 150) & (t <= 185)] = 112.0
    speeds[t == 175] = np.nan
    frame = pd.DataFrame({"time": t, "airspeed": speeds})
    fit = RollingCalibration(RollingSettings(), 4.0, 0.99, ["calibration"], 128)
    rows, events = analyze_rolling(frame, "change", np.full(len(t), "cruise"), fit)
    assert rows.loc[frame.time == 175, "anomaly_score"].isna().all()
    assert rows.loc[frame.time < 55, "anomaly_score"].isna().all()
    assert len(events) == 2
    for event in events:
        assert event["flight_id"] == "change" and event["fields"] == ["airspeed"]
        assert event["detector"] == "rolling_iqr" and event["phase"] == "cruise"
        assert event["observed"] == {"airspeed": 112.0} and event["expected"] == {"airspeed": 100.0}
        assert event["score"] > event["threshold"] and event["component"] in (
            "point",
            "recent_median",
        )
        assert event["start_s"] <= event["peak_s"] <= event["end_s"]


def test_rolling_study_keeps_calibration_and_holdouts_disjoint():
    path = Path(__file__).resolve().parents[1] / "experiments"
    study = json.loads((path / "rolling-detector.json").read_text())
    frozen = json.loads((path / "benchmark.json").read_text())
    calibration = load_calibration(
        path / "rolling-detector.json", phase_model_sha256=frozen["model_sha256"]
    )
    assert calibration.source == "synthetic"
    original = {r["flight_id"] for rows in frozen["manifest"].values() for r in rows}
    assert set(calibration.flight_ids) <= {
        r["flight_id"] for r in frozen["manifest"]["validation"] if not r["events"]
    }
    for key in ("mixed", "sustained"):
        ids = {r["flight_id"] for r in study["test_manifest"][key]}
        assert not ids & original
        original.update(ids)
        metrics = study[key]["metrics"]
        assert metrics["rolling_iqr"]["all_rows"]["scored_rows"] < study[key]["rows"]
        assert len({m["same_available_rows"]["scored_rows"] for m in metrics.values()}) == 1
