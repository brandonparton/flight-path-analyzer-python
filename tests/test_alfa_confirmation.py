import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from flight_analyzer import alfa_confirmation as study
from flight_analyzer.external_calibration import collection_days, control_quantiles, operating_point
from flight_analyzer.external_sources import PublicFile
from flight_analyzer.models import Sample


def clip(times, event=None, day=1, tag="no_failure"):
    t = np.asarray(times, dtype=float)
    date = f"2024-05-{day:02d}"
    frame = pd.DataFrame(
        {
            "time": t,
            "timestamp": [
                str(pd.Timestamp(date, tz="UTC") + pd.Timedelta(seconds=value)) for value in t
            ],
        }
    )
    return Sample(
        f"carbonZ_{date}-12-00-00_{tag}",
        frame,
        frame,
        [] if event is None else [{"start_s": event[0], "end_s": event[1], "category": "motor"}],
    )


def test_issued_alerts_exclude_carry_in_and_do_not_backdate_after_confirmation():
    time = np.arange(8.0)
    # First run begins before annotation and confirms at onset. Second one starts in interval.
    sample = clip(time, (2.0, 7.0), tag="engine_failure")
    scores = np.array([0, 8, 8, 0, 8, 8, 8, 0])
    first = study.sequence_result(sample, scores, 1, 1, 1)
    assert first["confirmed_starts"] == first["post_onset_notices"] == 2
    assert first["notices_from_pre_onset_runs"] == 1
    assert first["new_post_onset_starts"] == 1
    assert first["first_new_alert_delay_s"] == 3
    assert first["pre_onset_starts"] == 0
    zero = study.sequence_result(sample, scores, 1, 0, 1)
    assert zero["pre_onset_starts"] == 1 and zero["first_new_alert_delay_s"] == 2

    # Past decisions stay fixed when another sample arrives or the run ends.
    for length in range(1, len(time) + 1):
        prefix = study._confirmed(time[:length], scores[:length] > 1, 1, 1)
        full = study._confirmed(time, scores > 1, 1, 1)
        assert prefix == [alert for alert in full if alert[1] < length]


def test_clock_gaps_and_nonfinite_scores_reset_confirmation_and_support():
    t = np.array([0, 0.3, 0.5, 2.1, 2.5, 2.8, 3.1, 3.6])
    vals = np.array([5, 5, 5, 5, 1, 5, np.inf, 5])
    control = study.sequence_result(clip(t), vals, 1, 0.5, 1)
    assert control["confirmed_starts"] == 1
    assert control["scored_rows"] == 7
    assert control["score_supported_s"] == pytest.approx(1.2)
    assert control["duration_s"] == 3.6
    # Threshold equality, infinity, and the large time jump are all hard boundaries.
    assert study._confirmed(t, np.isfinite(vals) & (vals > 1), 0.5, 1) == [(0, 2)]
    fault = study.sequence_result(clip(t, (2.8, 3.6), tag="fault"), vals, 1, 0.5, 1)
    assert fault["post_onset_scored_rows"] == 2 and not fault["eligible_for_new_post_onset_start"]
    agg = study.summarize([control, fault])
    assert agg["fault_clips_missed"] == 1 and agg["missed_eligible_clips"] == 0
    assert agg["control_alert_starts_per_recorded_hour"] == 1000
    assert agg["recall_all"] == 0 and agg["recall_eligible"] is None
    assert agg["p90_detected_delay_s"] is None
    assert study.summarize([])["control_alert_starts_per_recorded_hour"] is None


def test_rejects_ambiguous_clocks_intervals_and_policies():
    for scores, seconds, gap in [(np.ones(1), 0, 1), (np.ones(2), -1, 1), (np.ones(2), 0, 0)]:
        with pytest.raises(ValueError, match="aligned finite"):
            study.sequence_result(clip([0, 1]), scores, 1, seconds, gap)
    with pytest.raises(ValueError, match="aligned finite"):
        study.sequence_result(clip([0, 0]), np.ones(2), 1, 0, 1)
    outside = clip([0, 1], (0, 3))
    with pytest.raises(ValueError, match="outside"):
        study.sequence_result(outside, np.ones(2), 1, 0, 1)
    outside.events *= 2
    with pytest.raises(ValueError, match="one provider"):
        study.sequence_result(outside, np.ones(2), 1, 0, 1)


def test_recompute_only_other_control_folds_and_require_comparator_reproduction(
    tmp_path, monkeypatch
):
    source = tmp_path / "source"
    source.write_bytes(b"verified")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    monkeypatch.setattr(study, "ALFA", PublicFile("raw", source.as_uri(), digest))
    model = tmp_path / "model"
    model.write_bytes(b"model")
    model_sha = hashlib.sha256(model.read_bytes()).hexdigest()
    bundle = SimpleNamespace(training_source="synthetic", window_s=30.0, detector="phase_z")
    monkeypatch.setattr(study, "load_model", lambda _: bundle)
    samples = [
        clip([0, 1, 2], day=1),
        clip([0, 1, 2], day=2),
        clip([0, 1, 2], (1, 2), day=1, tag="engine_failure"),
    ]
    series = [np.array(x, dtype=float) for x in [[0, 0, 0], [10, 10, 10], [0, 100, 100]]]
    monkeypatch.setattr(study, "alfa_predictions", lambda *_: (samples, {"phase_z": series}, []))
    days, _ = collection_days(samples)
    folds = control_quantiles(samples, series, days)
    prior = {
        "protocol": "alfa-leave-field-day-out-v1",
        "data_sha256": digest,
        "model_sha256": model_sha,
        "quantile": 0.99,
        "detectors": {
            "phase_z": {
                "folds": folds,
                "recalibrated": operating_point(
                    samples, series, [folds[d]["threshold"] for d in days], 30
                ),
            }
        },
    }
    path = tmp_path / "prior.json"
    path.write_text(json.dumps(prior))
    result = study.study(model, tmp_path / "cache", path)
    info = result["detectors"]["phase_z"]
    assert info["calibration_folds"]["2024-05-01"]["threshold"] == 10
    assert info["calibration_folds"]["2024-05-02"]["threshold"] == 0
    assert info["calibration_folds"]["2024-05-01"]["calibration_controls"] == [samples[1].flight_id]
    assert [r["confirmation_s"] for r in info["policies"]] == list(study.CONFIRMATION_SECONDS)
    assert info["policies"][2]["all"]["fault_clips_detected"] == 1
    assert info["policies"][3]["all"]["eligible_fault_clips"] == 0
    json.dumps(result, allow_nan=False)
    bundle.training_source = "measured"
    with pytest.raises(ValueError, match="synthetic-trained"):
        study.study(model, tmp_path / "cache", path)
    bundle.training_source = "synthetic"
    path.write_text(json.dumps(prior | {"model_sha256": "other"}))
    with pytest.raises(ValueError, match="registered ALFA"):
        study.study(model, tmp_path / "cache", path)
    prior["detectors"]["phase_z"]["recalibrated"]["event_recall"] = 0.123
    path.write_text(json.dumps(prior))
    with pytest.raises(ValueError, match="operating point"):
        study.study(model, tmp_path / "cache", path)
    prior["detectors"]["phase_z"]["folds"]["2024-05-01"]["threshold"] = 999
    path.write_text(json.dumps(prior))
    with pytest.raises(ValueError, match="folds and thresholds"):
        study.study(model, tmp_path / "cache", path)
    samples[1].flight_id = samples[1].flight_id.replace("no_failure", "undesignated")
    with pytest.raises(ValueError, match="designated no-failure"):
        study.study(model, tmp_path / "cache", path)
