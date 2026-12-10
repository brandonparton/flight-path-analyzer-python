import json

import joblib
import numpy as np
import pandas as pd
import pytest

from flight_analyzer.evaluation import (
    DEFAULT_CONFIG,
    evaluate_saved,
    flight_content_digest,
    prepare_splits,
    run_experiment,
)
from flight_analyzer.features import TARGETS, flight_features, position_segments_nm, rule_phases
from flight_analyzer.models import (
    DETECTORS,
    FORECAST_METHODS,
    Sample,
    analyze,
    detection_scores,
    event_groups,
    fit_forecast_model,
    fit_model,
    forecast_arrays,
    future_rows,
    load_model,
    phase_predictions,
    save_model,
    stabilize_phases,
    threshold_for,
    transition_counts,
)
from flight_analyzer.simulation import generate_flight
from flight_analyzer.telemetry import normalize_flight


@pytest.fixture(scope="module")
def flights():
    config = dict(DEFAULT_CONFIG, train_flights=4, validation_flights=4, test_flights=4, trees=8)
    splits, _ = prepare_splits(config)
    model = fit_model(
        splits["train"], splits["validation"], seed=22, window_s=30, horizon_s=5, trees=8
    )
    return model, splits


def test_features_obey_clock_time_and_circular_differences():
    frame = pd.DataFrame(
        {
            "time": [-2, 0, 4, 7],
            "altitude": [0, 10, 10, 25],
            "airspeed": [30, 35, 40, 45],
            "heading": [359, 1, 356, 358],
        }
    )
    original = frame.copy()
    x = flight_features(frame, window_s=5)
    assert x.heading_change.iloc[1] == 1
    assert x.heading_change.iloc[2] == -1.25
    assert x.airspeed_mean.iloc[-1] == 42.5
    assert x.vertical_speed.iloc[-1] == 300
    assert x.vertical_speed.iloc[1] == 300
    assert x.ground_speed.isna().all()
    assert x.vertical_disagreement.isna().all()
    pd.testing.assert_frame_equal(original, frame)


def test_distance_crosses_dateline_and_skips_invalid_endpoints():
    lat = pd.Series([0, 0, 110, 0, 0, np.nan, 0])
    lon = pd.Series([179.9, -179.9, -179, -178, -177, -176, -175])
    segments = position_segments_nm(lat, lon)
    assert segments.iloc[1] == pytest.approx(12, abs=0.02)
    assert segments.iloc[4] == pytest.approx(60, abs=0.08)
    assert segments.iloc[[0, 2, 3, 5, 6]].isna().all()


def test_curvature_and_pitch_evidence_exclude_stationary_and_missing_observations():
    frame = pd.DataFrame(
        {
            "time": [0, 5, 10, 15, 20, 25],
            "latitude": [0, 1 / 60, 1 / 60, 1 / 60, np.nan, 2 / 60],
            "longitude": [0, 0, 1 / 60, 1 / 60, 1 / 60, 1 / 60],
            "airspeed": [100, 100, 100, 10, np.nan, 100],
            "pitch": [5] * 6,
            "vertical_speed": [1000] * 6,
        }
    )
    x = flight_features(frame)
    assert x.path_curvature_rad_nm.iloc[2] == pytest.approx(np.pi / 2, rel=0.002)
    assert x.path_curvature_rad_nm.iloc[[0, 1, 3, 4, 5]].isna().all()
    assert x.pitch_path_difference.iloc[0] == pytest.approx(
        5 - np.rad2deg(np.arctan2(1000, 100 * 6076.11549 / 60))
    )
    assert x.pitch_path_difference.iloc[[3, 4]].isna().all()


def test_phase_confirmation_uses_elapsed_consecutive_evidence():
    raw = np.array(
        ["climb", "cruise", "climb", "cruise", "cruise", "cruise", "unknown", "descent", "ground"]
    )
    gaps = np.array([np.nan, 2, 3, 4, 2, 3, 2, 1, 90])
    confirmed = stabilize_phases(raw, gaps, 5, 30)
    assert confirmed.tolist() == ["climb"] * 5 + ["cruise", "unknown", "descent", "ground"]
    np.testing.assert_array_equal(stabilize_phases(raw, gaps, 0, 30), raw)


def test_repeated_phase_boundaries_preserve_one_to_one_compatible_matches():
    time = np.arange(51)
    truth = np.where(np.isin(time, [20, 21, 40, 41]), "climb", "cruise")
    predicted = np.where(np.isin(time, [7, 8, 25, 26]), "climb", "cruise")
    assert transition_counts(time, truth, predicted, 15) == (4, 4, 4)


def test_validation_grid_and_conditional_thresholds_match_data(flights):
    model, splits = flights
    grid = {(r["min_samples_leaf"], r["confirmation_s"]) for r in model.phase_trials}
    assert grid == {(leaf, delay) for leaf in (3, 8) for delay in (0, 5, 10)}
    chosen = max(model.phase_trials, key=lambda r: r["objective"])
    assert (chosen["min_samples_leaf"], chosen["confirmation_s"]) == (
        model.phase_model.min_samples_leaf,
        model.confirmation_s,
    )
    name = model.detector
    for profile in ("trainer", "commuter"):
        values = []
        for sample in splits["validation"]:
            if sample.metadata["aircraft_type"] == profile:
                scores, _ = detection_scores(
                    model, sample.x, phase_predictions(model, sample.x), [name]
                )
                values.extend(scores[name][~sample.labels])
        cutoff = np.nanquantile(values, 0.99)
        assert threshold_for(model, name, profile) == pytest.approx(cutoff)
        test = splits["test"][0]
        aligned, events = analyze(test.frame, test.flight_id, model, aircraft_type=profile)
        assert (aligned.anomaly_threshold == cutoff).all()
        np.testing.assert_array_equal(aligned.anomaly_flag, aligned.anomaly_score > cutoff)
        assert all(e["threshold"] == cutoff and e["observed_features"] for e in events)
    assert threshold_for(model, name, "unseen") == model.thresholds[name]


def test_all_forecasts_serialize_select_and_abstain_on_unobserved_targets(flights, tmp_path):
    model, splits = flights
    save_model(model, tmp_path / "models.joblib")
    loaded = load_model(tmp_path / "models.joblib")
    assert set(loaded.forecast_method) == set(TARGETS)
    sample = splits["test"][0]
    aligned, _ = analyze(sample.frame, sample.flight_id, loaded)
    for target in TARGETS:
        methods = loaded.forecast_trials[target]
        assert set(methods) == set(FORECAST_METHODS)
        method = min(methods, key=lambda k: methods[k]["validation_mae"])
        assert loaded.forecast_method[target] == method
        arrays = forecast_arrays(loaded, sample.x, sample.frame.time.to_numpy(), target)
        assert all(
            np.array_equal(np.isfinite(a), np.isfinite(arrays["ridge"])) for a in arrays.values()
        )
        np.testing.assert_allclose(arrays[method], aligned[f"expected_{target}"], equal_nan=True)
        np.testing.assert_allclose(
            aligned[f"{target}_lower"], arrays[method] - methods[method]["interval_half_width"]
        )
    partial = sample.frame.drop(columns="vertical_speed")
    output, _ = analyze(partial, sample.flight_id, loaded)
    assert flight_features(partial).vertical_speed.notna().any()
    assert output.expected_vertical_speed.isna().all()


@pytest.mark.parametrize(
    "frame,window",
    [
        (pd.DataFrame(), 30),
        (pd.DataFrame({"time": [0, 0]}), 30),
        (pd.DataFrame({"time": [2, 1]}), 30),
        (pd.DataFrame({"time": [np.inf]}), 30),
        (pd.DataFrame({"time": [0]}), 0),
    ],
)
def test_features_reject_invalid_clock(frame, window):
    with pytest.raises(ValueError):
        flight_features(frame, window)


def test_feature_pipeline_and_predictions_are_prefix_invariant(flights):
    model, splits = flights
    s = splits["test"][1]
    frame = s.frame.copy()
    original, _ = analyze(frame, s.flight_id, model)
    cut = len(frame) // 2
    frame.iloc[cut:, frame.columns.get_loc("altitude")] += 10000
    frame["flight_phase"] = "fabricated"
    frame["anomaly_score"] = 1000
    frame["anomaly_flag"] = True
    prefix, _ = analyze(frame.iloc[:cut], s.flight_id, model)
    pd.testing.assert_frame_equal(original.iloc[:cut], prefix)
    modified, _ = analyze(frame, s.flight_id, model)
    pd.testing.assert_frame_equal(prefix, modified.iloc[:cut])
    assert modified.expected_altitude.iloc[cut] == original.expected_altitude.iloc[cut]


def test_missing_telemetry_abstains_and_sustains_unavailability(flights):
    model, _ = flights
    frame = pd.DataFrame({"time": [0, 5, 10], "fuel": [10, 9, 10]})
    output, events = analyze(frame, "partial", model)
    assert list(output.phase) == ["unknown"] * 3
    assert output.anomaly_score.isna().all()
    assert output.expected_fuel_rate.isna().all()
    assert output.expected_altitude.isna().all()
    assert not events
    one, events = analyze(frame.iloc[:1], "one")
    assert one.phase.iloc[0] == "unknown" and not events
    partial = flight_features(pd.DataFrame({"time": [0, 5, 10], "pitch": [1, np.nan, np.nan]}))
    assert list(partial.missing_after_observation) == [0, 1, 1]
    assert all(rule_phases(partial) == "unknown")


def test_future_rows_and_forecasts_require_exact_time_separation(flights):
    m, _ = flights
    t = np.array([-2.0, -1, 1, 3, 4, 10])
    origin, target = future_rows(t, 5)
    np.testing.assert_array_equal(origin, [0, 1])
    np.testing.assert_array_equal(target, [3, 4])
    x = flight_features(pd.DataFrame({"time": t, "altitude": [20, 30, 40, 50, 60, 70]}))
    predicted = forecast_arrays(m, x, t, "altitude")
    np.testing.assert_allclose(
        predicted["persistence"], [np.nan, np.nan, np.nan, 20, 30, np.nan], equal_nan=True
    )
    assert np.sum(np.isfinite(predicted["ridge"])) == 2


def test_event_grouping_respects_samples_and_recording_gaps():
    groups = event_groups(
        np.array([0, 5, 10, 15, 100, 105]), np.array([True, True, False, True, True, True]), 30
    )
    assert [g.tolist() for g in groups] == [[0, 1], [3], [4, 5]]
    assert event_groups(np.array([1]), np.array([False]), 30) == []


def test_submicrosecond_horizons_cannot_read_current_or_future_measurements():
    time = np.array([0.0, 1e-8, 2e-8, 2.5e-8])
    source, target = future_rows(time, 1e-8)
    np.testing.assert_array_equal(source, [0, 1])
    np.testing.assert_array_equal(target, [1, 2])
    assert (source < target).all()
    assert not len(future_rows(time, 1e-9)[0])
    with pytest.raises(ValueError, match="horizon"):
        future_rows(time, 0)
    with pytest.raises(ValueError, match="increasing"):
        future_rows(time[::-1], 1)


def test_all_detectors_score_novel_flights_and_thresholds_use_validation(flights):
    m, splits = flights
    sample = splits["test"][1]
    scores, z = detection_scores(m, sample.x, phase_predictions(m, sample.x))
    assert set(scores) == set(DETECTORS)
    assert z.index.equals(sample.frame.index)
    assert all(np.isfinite(scores[name]).any() for name in scores)
    for k in DETECTORS:
        svals = [
            detection_scores(m, s.x, phase_predictions(m, s.x), (k,))[0][k][~s.labels]
            for s in splits["validation"]
        ]
        assert m.thresholds[k] == pytest.approx(np.nanquantile(np.concatenate(svals), 0.99))


def test_overlap_or_contaminated_training_fails(flights):
    _, splits = flights
    kwargs = dict(seed=1, window_s=30, horizon_s=5)
    with pytest.raises(ValueError, match="disjoint"):
        fit_model(splits["train"], splits["train"][:1], **kwargs)
    with pytest.raises(ValueError, match="normal flights"):
        fit_model(splits["validation"], splits["train"], **kwargs)
    with pytest.raises(ValueError, match="quantile"):
        fit_model(splits["train"], splits["validation"], normal_quantile=1, **kwargs)


def test_serialization_and_event_evidence(flights, tmp_path):
    model, splits = flights
    path = tmp_path / "models" / "bundle.joblib"
    save_model(model, path)
    bundle = load_model(path)
    s = splits["test"][1]
    frame = s.frame.copy()
    frame.loc[20:23, "fuel_rate"] *= 8
    result, events = analyze(frame, "tagged", model)
    result2, events2 = analyze(frame, "tagged", bundle)
    pd.testing.assert_frame_equal(result, result2)
    assert events and events == events2
    for event in events:
        assert event["flight_id"] == "tagged"
        assert event["end_s"] - event["start_s"] == event["duration_s"]
        assert event["start_s"] <= event["peak_s"] <= event["end_s"]
        assert event["score"] > model.thresholds[model.detector]
        assert event["feature_deviations"]
    joblib.dump({"wrong": "format"}, path)
    with pytest.raises(ValueError, match="incompatible"):
        load_model(path)
    bundle.sklearn_version = "different"
    save_model(bundle, path)
    with pytest.raises(ValueError, match="version mismatch"):
        load_model(path)


def test_experiment_reproduces_metrics_and_manifest(tmp_path):
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(dict(train_flights=4, validation_flights=3, test_flights=4, trees=6))
    )
    result = run_experiment(tmp_path, config_path)
    rerun = evaluate_saved(tmp_path)
    for name in rerun:
        assert rerun[name] == result[name]
    ids = {k: {s["flight_id"] for s in v} for k, v in result["manifest"].items()}
    assert not (
        ids["train"] & ids["validation"]
        or ids["train"] & ids["test"]
        or ids["validation"] & ids["test"]
    )
    assert "plateau" not in {s["route"] for s in result["manifest"]["train"]}
    assert (
        result["anomaly"]["phase_z"]["labeled_events"] == result["splits"]["test"]["labeled_events"]
    )
    assert (
        sum(map(sum, result["classification"]["random_forest"]["confusion_matrix"]))
        == result["splits"]["test"]["rows"]
    )
    assert result["forecast"]["altitude"]["ridge"]["rows"] < result["splits"]["test"]["rows"]
    record_path = tmp_path / "benchmark.json"
    result["manifest"]["test"][0]["flight_id"] = "edited"
    record_path.write_text(json.dumps(result))
    with pytest.raises(ValueError, match="manifest"):
        evaluate_saved(tmp_path)
    (tmp_path / "model.joblib").write_bytes(b"wrong local artifact")
    with pytest.raises(ValueError, match="checksum"):
        evaluate_saved(tmp_path)


def test_reject_overlapping_seed_ranges_and_invalid_config(tmp_path):
    config = tmp_path / "config.json"
    for override, error in [
        ({"unknown": 1}, "unknown"),
        ({"train_flights": 0}, "at least two"),
        ({"train_flights": 2, "validation_flights": 2, "test_seed": 730}, "test seed range"),
    ]:
        config.write_text(json.dumps(override))
        with pytest.raises(ValueError, match=error):
            run_experiment(tmp_path, config)


def test_unmodified_event_annotations_do_not_enter_feature_matrix():
    raw = generate_flight(9, duration_s=600)
    s = Sample.prepare(raw, 30)
    assert s.labels.sum() == sum(event["samples"] for event in s.events)
    assert "flight_phase" not in s.x
    assert not {"severity", "category", "time", "flight_id"} & set(s.x)


def test_saved_run_detects_regenerated_content_changes_in_all_splits(tmp_path, monkeypatch):
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps(dict(train_flights=2, validation_flights=2, test_flights=2, trees=4))
    )
    result = run_experiment(tmp_path, config)
    for split in ("train", "validation", "test"):
        seed = result["manifest"][split][-1]["seed"]

        def changed(current_seed, **options):
            flight = generate_flight(current_seed, **options)
            if current_seed == seed:
                if split == "train":
                    flight["records"][5]["altitude"] += 12
                elif split == "validation":
                    flight["records"][5]["flight_phase"] = "landing"
                else:
                    flight["events"][0]["severity"] += 0.1
            return flight

        monkeypatch.setattr("flight_analyzer.evaluation.generate_flight", changed)
        with pytest.raises(ValueError, match="manifest differs"):
            evaluate_saved(tmp_path)
    result["experiment_version"] = 1
    (tmp_path / "benchmark.json").write_text(json.dumps(result))
    with pytest.raises(ValueError, match="content digests"):
        evaluate_saved(tmp_path)


def test_content_digest_has_documented_float_precision_and_canonical_keys():
    data = {"time": 0, "altitude": 1012.1, "phase": "climb", "flag": None}
    same = dict(reversed(list(data.items())))
    same["time"] = -0.0
    same["altitude"] += 1e-13
    assert flight_content_digest(data) == flight_content_digest(same)
    same["altitude"] += 0.000001
    assert flight_content_digest(data) != flight_content_digest(same)


def test_utc_clock_change_and_missing_origins_respect_physical_horizon(flights):
    _, splits = flights
    frame = normalize_flight(
        pd.DataFrame(
            {
                "timestamp": [
                    "2025-11-02T01:59:55-05:00",
                    "2025-11-02T01:00:00-06:00",
                    "2025-11-02T01:00:15-06:00",
                    "2025-11-02T01:00:25-06:00",
                ],
                "altitude": [1000, None, 1030, 1050],
            }
        ),
        flight_id="fall-clock",
    ).frame
    np.testing.assert_allclose(frame.time, [0, 5, 20, 30])
    x = flight_features(frame)
    schedule = {
        5: [np.nan, 1000, np.nan, np.nan],
        15: [np.nan, np.nan, np.nan, np.nan],
        30: [np.nan, np.nan, np.nan, 1000],
        60: [np.nan] * 4,
    }
    for horizon, expected in schedule.items():
        fit = fit_forecast_model(splits["train"], horizon)
        forecasts = forecast_arrays(fit, x, frame.time.to_numpy(), "altitude")
        np.testing.assert_allclose(forecasts["persistence"], expected, equal_nan=True)
        np.testing.assert_array_equal(np.isfinite(forecasts["ridge"]), np.isfinite(expected))
