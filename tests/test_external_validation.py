import hashlib
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest

from flight_analyzer.evaluation import DEFAULT_CONFIG, prepare_splits
from flight_analyzer.external_calibration import (
    calibrate_alfa,
    collection_days,
    control_quantiles,
    operating_point,
)
from flight_analyzer.external_sources import (
    PublicFile,
    alfa_sequences,
    export_public_flight,
    read_alfa,
    read_ngafid,
)
from flight_analyzer.external_validation import benchmark_external, onset_alerts, phase_transfer
from flight_analyzer.models import Sample, fit_model, save_model
from flight_analyzer.telemetry import load_flight


def test_acquisition_checks_cache_and_rejects_changed_bytes(tmp_path):
    source = tmp_path / "source"
    source.write_bytes(b"original fixture")
    file = PublicFile("data", source.as_uri(), hashlib.sha256(source.read_bytes()).hexdigest())
    cache = tmp_path / "cache"
    path = file.fetch(cache)
    source.unlink()
    assert file.fetch(cache) == path
    assert path.read_bytes() == b"original fixture"
    path.write_bytes(b"unexpected")
    with pytest.raises(ValueError, match="SHA-256"):
        file.fetch(cache)
    path.unlink()
    source.write_bytes(b"changed upstream")
    with pytest.raises(ValueError, match="SHA-256"):
        file.fetch(cache)
    assert list(cache.iterdir()) == []


def test_ngafid_keeps_labels_outside_features_and_datum_explicit(tmp_path):
    cols = "DateTime,AltAGL,TAS,GndSpd,VSpd,Pitch,Roll,HDG,OAT,E1 RPM,FlPhase"
    path = tmp_path / "example.csv"
    path.write_text(cols + "\n0,11,55,62,200,4,2,9,15,1700,2\n1,15,56,63,210,5,3,9,15,1800,5\n")
    flight, refs = read_ngafid(path)
    assert refs.tolist() == ["initial_climb", "en_route"]
    assert flight.frame.airspeed.tolist() == [55, 56] and flight.frame.ground_speed.tolist() == [
        62,
        63,
    ]
    assert flight.metadata["altitude_reference"] == "AGL"
    assert "FlPhase" not in flight.frame and "flight_phase" not in flight.frame
    path.write_text(path.read_text().replace("1800,5", "1800,6"))
    with pytest.raises(ValueError, match="phase code"):
        read_ngafid(path)


def example_sequence(archive: ZipFile, name: str, status: str | None = None):
    prefix = f"processed/{name}/{name}"
    archive.writestr(
        prefix + "-mavros-vfr_hud.csv",
        "%time,field.groundspeed,field.airspeed,field.altitude,field.climb,field.heading,field.throttle\n"
        "1000000000,20,0,100,2,10,0.5\n1400000000,21,19,101,2,11,0.6\n2300000000,23,20,103,3,12,0.7\n",
    )
    archive.writestr(
        prefix + "-mavros-global_position-global.csv",
        "%time,field.latitude,field.longitude\n1200000000,40,-70\n",
    )
    if status is not None:
        archive.writestr(prefix + "-failure_status-engines.csv", "%time,field.data\n" + status)


def test_alfa_causal_position_age_source_units_and_onset(tmp_path):
    path = tmp_path / "archive.zip"
    with ZipFile(path, "w") as archive:
        example_sequence(archive, "trial_engine_failure", "1350000000,1\n2050000000,1\n")
        example_sequence(archive, "trial_no_failure")
        example_sequence(archive, "trial_no_ground_truth")
        example_sequence(archive, "trial_failure_without_labels")
    with ZipFile(path) as archive:
        assert len(alfa_sequences(archive)) == 4
        flight = read_alfa(archive, "trial_engine_failure")
        assert read_alfa(archive, "trial_no_failure").events == []
        assert read_alfa(archive, "trial_no_ground_truth").metadata["label_status"] == "unknown"
        with pytest.raises(ValueError, match="fault status"):
            read_alfa(archive, "trial_failure_without_labels")
    assert pd.isna(flight.frame.airspeed.iloc[0]) and flight.frame.airspeed_raw_mps.iloc[0] == 0
    assert flight.frame.ground_speed.iloc[0] == pytest.approx(20 * 3600 / 1852)
    assert flight.frame.throttle.tolist() == [50, 60, 70]
    assert flight.frame.latitude.isna().tolist() == [True, False, True]
    assert flight.events[0]["start_s"] == pytest.approx(0.35)
    assert flight.events[0]["end_s"] == pytest.approx(1.3)
    assert all("failure" not in name for name in flight.frame)


def test_alfa_rejects_invalid_onset(tmp_path):
    path = tmp_path / "archive.zip"
    with ZipFile(path, "w") as archive:
        example_sequence(archive, "early", "850000000,1\n")
        example_sequence(archive, "silent", "1350000000,0\n")
    with ZipFile(path) as archive:
        with pytest.raises(ValueError, match="outside"):
            read_alfa(archive, "early")
        with pytest.raises(ValueError, match="active status"):
            read_alfa(archive, "silent")


def test_in_progress_alarm_cannot_earn_new_onset_detection():
    frame = pd.DataFrame({"time": [0, 1, 2, 3, 4, 5]})
    sample = Sample("one", frame, frame, [{"start_s": 2.5, "end_s": 5.0, "category": "test"}])
    early = onset_alerts(sample, np.array([3, 3, 3, 3, 0, 0]), 2, 10)
    assert early["first_new_alert_delay_s"] is None and early["pre_onset_alarms"] == 1
    later = onset_alerts(sample, np.array([3, 3, 3, 3, 0, 3]), 2, 10)
    assert later["first_new_alert_delay_s"] == 2.5
    sample.events.clear()
    control = onset_alerts(sample, np.array([0, 0, 1, 1, 1, 1]), 0.5, 10)
    assert control["first_new_alert_delay_s"] is None and control["pre_onset_alarms"] == 1


def test_unmapped_reference_rows_do_not_create_a_phase_boundary():
    reference = pd.Series(["taxi", "takeoff", "en_route", "approach", "landing"])
    output = np.array(["ground", "takeoff", "cruise", "descent", "landing"])
    result = phase_transfer(reference, output, np.arange(5))
    assert result["comparable_rows"] == 4 and result["accuracy"] == 0.75
    assert result["transitions"]["actual"] == 2
    assert result["unmapped_reference_predictions"] == {"cruise": 1}
    i, j = result["matrix_truth"].index("approach"), result["matrix_prediction"].index("descent")
    assert result["confusion_matrix"][i][j] == 1


def test_field_day_holdout_keeps_real_clock_and_publisher_groups_disjoint():
    def sample(name, date):
        frame = pd.DataFrame({"timestamp": [date + "T15:00:00Z"]})
        return Sample("carbonZ_" + name, frame, frame, [])

    samples = [
        sample("2018-07-30-16-23-00", "2018-07-21"),
        sample("2018-07-30-17-22-00", "2018-07-30"),
        sample("2018-10-05-15-22-00", "2018-10-05"),
    ]
    days, anomalies = collection_days(samples)
    assert days == ["2018-07-30", "2018-07-30", "2018-10-05"]
    assert anomalies == {samples[0].flight_id: ["2018-07-21"]}
    with pytest.raises(ValueError, match="span two"):
        collection_days([*samples, sample("2018-07-22-15-10-00", "2018-07-21")])
    with pytest.raises(ValueError, match="Missing ALFA"):
        collection_days([Sample("no-date", samples[0].frame, samples[0].frame, [])])


def test_control_calibration_ignores_fault_values_and_held_out_controls():
    frame = pd.DataFrame({"time": [0, 1, 2]})
    fault = [{"start_s": 1.5, "end_s": 2, "category": "test"}]
    samples = [
        Sample("a-control", frame, frame, []),
        Sample("a-fault", frame, frame, fault),
        Sample("b-control", frame, frame, []),
        Sample("b-fault", frame, frame, fault),
    ]
    scores = [
        np.array([10, 20, 30]),
        np.array([400, 500, 600]),
        np.array([1, 2, np.nan]),
        np.array([500, 600, 700]),
    ]
    days = ["a", "a", "b", "b"]
    folds = control_quantiles(samples, scores, days)
    assert folds["a"]["threshold"] == pytest.approx(1.99)
    assert folds["b"]["threshold"] == pytest.approx(29.8)
    assert folds["a"]["calibration_controls"] == ["b-control"]
    assert set(folds["b"]["held_out_sequences"]) == {"b-control", "b-fault"}
    with pytest.raises(ValueError, match="other dates"):
        control_quantiles(samples[:2], scores[:2], days[:2])
    with pytest.raises(ValueError, match="align"):
        control_quantiles(samples, scores, days[1:])
    metrics = operating_point(samples, scores, [15, 550, 1.5, 650], 5)
    assert metrics["control_fpr"] == 3 / 5 and metrics["event_recall"] == 1
    assert metrics["median_delay_s"] == 0.5 and metrics["control_alarm_starts"] == 2


def test_frozen_and_crossfit_experiments_operate_on_independent_sources(tmp_path, monkeypatch):
    # Purpose-built format fixtures; no published telemetry or network access required.
    ngafid = tmp_path / "flight_53438_labelled.csv"
    ngafid.write_text(
        "DateTime,AltAGL,TAS,GndSpd,VSpd,Pitch,Roll,HDG,OAT,E1 RPM,FlPhase\n"
        + "".join(f"{i},{25 * i},50,45,15,2,3,40,10,1000,{i % 6}\n" for i in range(20))
    )
    archive_path = tmp_path / "processed.zip"
    with ZipFile(archive_path, "w") as archive:
        for day in ["2018-07-18", "2018-10-05"]:
            base = pd.Timestamp(day, tz="UTC").value
            for suffix in ("no_ground_truth", "no_failure", "engine_failure"):
                name = f"carbonZ_{day}-15-00-00_{suffix}"
                prefix = f"processed/{name}/{name}"
                archive.writestr(
                    prefix + "-mavros-vfr_hud.csv",
                    "%time,field.groundspeed,field.airspeed,field.altitude,field.climb,field.heading,field.throttle\n"
                    + "".join(
                        f"{base + i * 10**9},{15 + i / 10},{14 + i / 10},{90 + i},2,{i},0.5\n"
                        for i in range(20)
                    ),
                )
                archive.writestr(
                    prefix + "-mavros-global_position-global.csv",
                    "%time,field.latitude,field.longitude\n"
                    + "".join(f"{base + i * 10**9},{40 + i / 1e4},-70\n" for i in range(20)),
                )
                if suffix == "engine_failure":
                    archive.writestr(
                        prefix + "-failure_status-engines.csv",
                        f"%time,field.data\n{base + 10 * 10**9},1\n",
                    )
    monkeypatch.setattr(PublicFile, "fetch", lambda self, cache: cache / self.filename)
    export_public_flight(tmp_path, tmp_path / "cessna.parquet")
    exported = load_flight(tmp_path / "cessna.parquet")
    assert exported.frame.reference_phase.iloc[0] == "taxi"
    assert exported.metadata["anomaly_reference"] == "unreviewed"
    export_public_flight(
        tmp_path,
        tmp_path / "alfa.parquet",
        alfa_sequence="carbonZ_2018-07-18-15-00-00_engine_failure",
    )
    assert load_flight(tmp_path / "alfa.parquet").events[0]["start_s"] == 10
    with pytest.raises(ValueError, match="Unknown ALFA"):
        export_public_flight(tmp_path, tmp_path / "missing.parquet", alfa_sequence="absent")
    config = dict(DEFAULT_CONFIG, train_flights=2, validation_flights=2, test_flights=2, trees=3)
    splits, _ = prepare_splits(config)
    model = fit_model(
        splits["train"], splits["validation"], seed=24, window_s=30, horizon_s=5, trees=3
    )
    path = tmp_path / "model.joblib"
    save_model(model, path)
    result = benchmark_external(path, tmp_path)
    assert result["ngafid"]["phase"]["trained"]["comparable_rows"] == 17
    assert result["ngafid"]["forecast"]["altitude"]["methods"]["persistence"]["rows"] == 15
    assert result["alfa"]["sequences"] == 4 and result["alfa"]["fault_sequences"] == 2
    assert len(result["alfa"]["excluded_no_ground_truth"]) == 2
    calibrated = calibrate_alfa(path, tmp_path)
    assert calibrated["field_days"] == ["2018-07-18", "2018-10-05"]
    for result in calibrated["detectors"].values():
        assert result["recalibrated"]["fault_sequences"] == 2
        assert result["recalibrated"]["control_scored_rows"] > 0
    model.training_source = "measured"
    save_model(model, path)
    for run in [calibrate_alfa, benchmark_external]:
        with pytest.raises(ValueError, match="synthetic"):
            run(path, tmp_path)
