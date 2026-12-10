import hashlib
import json
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest

from flight_analyzer import measured_forecasts as measured
from flight_analyzer import measured_fuel
from flight_analyzer.external_sources import PublicFile
from flight_analyzer.features import TARGETS
from flight_analyzer.models import FORECAST_FEATURES, FORECAST_METHODS, ForecastModel
from flight_analyzer.telemetry import normalize_flight


def frozen_model(targets=TARGETS):
    model = ForecastModel(
        5, dict.fromkeys(targets), pd.Series(0.0, index=FORECAST_FEATURES), {}, {}
    )
    return measured.FrozenForecast(
        model,
        30,
        dict.fromkeys(targets, "persistence"),
        {target: {"selected": 4.0, "persistence": 4.0} for target in targets},
    )


def test_forecasts_use_fresh_observed_endpoints_on_elapsed_clock():
    frame = pd.DataFrame(
        {
            "time": [0, 0.8, 2.01, 3.2, 4, 4.75, 5.20, 5.85, 7],
            "altitude": [10, 11, 99, 13, 14, 15, 999, 16, 17],
            "airspeed": [0, -1, 25, 30, 35, 40, 50, 60, 70],
        }
    )
    flight = normalize_flight(frame, flight_id="recorded", source="measured")
    frozen = frozen_model(("altitude", "airspeed", "pitch", "vertical_speed"))
    errors = measured.recording_errors(flight, frozen, 1, "A")
    altitude = errors[errors.target == "altitude"]
    # 5.20 is in the future at the 5-second target; the fix at 4.75 supplies that observation.
    np.testing.assert_allclose(altitude.selected, [-5, -5, np.nan], equal_nan=True)
    np.testing.assert_allclose(altitude.elapsed, [4.75, 5.05, np.nan], equal_nan=True)
    assert altitude.origin_available.tolist() == [True, True, False]
    assert altitude.target_available.all()
    airspeed = errors[errors.target == "airspeed"]
    assert airspeed.origin_available.tolist() == [True, False, False]
    assert (
        errors.loc[errors.target.isin(["pitch", "vertical_speed"]), "target_available"].sum() == 0
    )
    assert flight.frame.airspeed.iloc[1] == -1
    truncated = normalize_flight(frame.iloc[:-1], flight_id="recorded", source="measured")
    prefix = measured.recording_errors(truncated, frozen, 1, "A")
    # Appending the last fix cannot change an already scored forecast.
    assert prefix.loc[prefix.target == "altitude", "selected"].tolist() == [-5]


def test_other_day_control_calibration_reports_support_and_proper_interval_score():
    errors = pd.DataFrame(
        {
            "day": ["A", "A", "B", "B", "C", "C"],
            "flight_id": ["a0", "a1", "b0", "b1", "c0", "c0"],
            "control": [True, False, True, False, True, True],
            "origin_available": [True, True, True, True, True, False],
            "target_available": [True] * 6,
            "selected": [100, 50, 3, 2000, 2, np.nan],
            "persistence": [90, 20, 5, 5000, 1, np.nan],
            "elapsed": [5.0] * 6,
        }
    )
    widths = {"selected": 2, "persistence": 4}
    result = measured.interval_comparison(errors, widths, recalibrate=True)
    first = result["folds"]["A"]
    assert first["calibration_clips"] == ["b0", "c0"]
    assert first["calibration_days"] == ["B", "C"]
    assert first["calibration_pairs"] == 2
    assert first["half_widths"] == {"selected": 3, "persistence": 5}
    assert first["held_out"]["selected"]["field_day_recalibrated"] == pytest.approx(
        {
            "rows": 2,
            "coverage": 0,
            "mean_interval_width": 6,
            "interval_score": 6 + 20 * (97 + 47) / 2,
        }
    )
    assert result["all"]["common_pairs"] == 5
    assert result["all"]["target_available"] == result["all"]["scheduled_pairs"] == 6
    assert result["control_clips"]["common_pairs"] == 3
    assert result["fault_clips"]["common_pairs"] == 2
    assert result["folds"]["B"]["half_widths"]["selected"] == 100
    assert (
        result["all"]["selected"]["field_day_recalibrated"]["mean_interval_width"]
        == (6 * 2 + 200 * 3) / 5
    )

    only_day = measured.interval_comparison(errors.iloc[:2], widths, recalibrate=True)
    no_calibration = only_day["all"]["selected"]["field_day_recalibrated"]
    assert no_calibration["rows"] == 0 and no_calibration["coverage"] is None
    assert only_day["folds"]["A"]["half_widths"]["selected"] is None
    assert set(measured.interval_comparison(errors, widths, recalibrate=False)) == {"all"}
    assert measured.interval_comparison(errors.iloc[:0], widths, recalibrate=True)["folds"] == {}
    errors.loc[4, "flight_id"] = "a0"
    with pytest.raises(ValueError, match="span evaluation groups"):
        measured.interval_comparison(errors, widths, recalibrate=True)


def test_reference_load_checks_manifest_and_uses_only_synthetic_train_split(tmp_path, monkeypatch):
    model_path, reference, horizons = (
        tmp_path / name for name in ("model", "reference", "horizons")
    )
    model_path.write_bytes(b"test model")
    manifest = {"train": ["t"], "validation": ["v"], "test": ["z"]}
    digest = hashlib.sha256(
        json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    benchmark = {"model_sha256": "wrong", "config": {}, "manifest": manifest, "environment": {}}
    records = {
        t: {
            "methods": {
                m: {"validation_mae": int(m != "ridge"), "interval_half_width": 5}
                for m in FORECAST_METHODS
            }
        }
        for t in TARGETS
    }
    spec = {
        "reference_manifest_sha256": digest,
        "interval_nominal_coverage": 0.9,
        "horizons": [{"seconds": s, "targets": records} for s in (5, 15)],
    }
    horizons.write_text(json.dumps(spec))
    reference.write_text(json.dumps(benchmark))
    with pytest.raises(ValueError, match="checksum"):
        measured._reference_models(model_path, reference, horizons)
    benchmark["model_sha256"] = hashlib.sha256(model_path.read_bytes()).hexdigest()
    reference.write_text(json.dumps(benchmark))
    bundle = SimpleNamespace(
        training_source="measured",
        horizon_s=5,
        random_seed=3,
        window_s=30,
        forecast_method=dict.fromkeys(TARGETS, "ridge"),
        interval_width=dict.fromkeys(TARGETS, 5),
    )
    calls = []
    monkeypatch.setattr(measured, "load_model", lambda path: bundle)
    monkeypatch.setattr(measured, "prepare_splits", lambda config: (manifest, manifest))

    def fit(train, horizon, *, seed):
        calls.append((train, horizon, seed))
        return SimpleNamespace(horizon_s=horizon)

    monkeypatch.setattr(measured, "fit_forecast_model", fit)
    with pytest.raises(ValueError, match="synthetic reference"):
        measured._reference_models(model_path, reference, horizons)
    bundle.training_source = "synthetic"
    frozen, meta = measured._reference_models(model_path, reference, horizons)
    assert calls == [(["t"], 15, 3)]
    assert [f.model.horizon_s for f in frozen] == [5, 15]
    assert frozen[1].selected["altitude"] == "ridge"
    assert meta["synthetic_manifest_sha256"] == digest
    for changes, match in [
        ({"reference_manifest_sha256": "bad"}, "same flight manifest"),
        ({"interval_nominal_coverage": 0.5}, "coverage"),
    ]:
        horizons.write_text(json.dumps(spec | changes))
        with pytest.raises(ValueError, match=match):
            measured._reference_models(model_path, reference, horizons)
    horizons.write_text(json.dumps(spec))
    bundle.interval_width["altitude"] = 10
    with pytest.raises(ValueError, match="validation settings differ"):
        measured._reference_models(model_path, reference, horizons)


def test_three_source_study_with_pinned_local_fixtures(tmp_path, monkeypatch):
    paths = {
        key: tmp_path / name
        for key, name in (("ALFA", "alfa.zip"), ("NGAFID", "cessna.csv"), ("CIRRUS", "cirrus.csv"))
    }
    with ZipFile(paths["ALFA"], "w") as archive:
        for i, suffix in enumerate(("no_failure", "no_failure", "no_ground_truth")):
            date = f"2024-01-0{i + 1}"
            name = f"carbonZ_{date}-12-00-00_{suffix}"
            prefix = f"processed/{name}/{name}"
            start = pd.Timestamp(date, tz="UTC").value
            archive.writestr(
                prefix + "-mavros-vfr_hud.csv",
                "%time,field.groundspeed,field.airspeed,field.altitude,field.climb,field.heading,field.throttle\n"
                + "".join(f"{start + t * 10**9},10,0,{t},1,90,0.3\n" for t in range(12)),
            )
            archive.writestr(
                prefix + "-mavros-global_position-global.csv",
                f"%time,field.latitude,field.longitude\n{start},0,0\n",
            )
    paths["NGAFID"].write_text(
        "DateTime,AltAGL,TAS,GndSpd,VSpd,Pitch,Roll,HDG,OAT,E1 RPM,FlPhase\n"
        + "".join(f"{t},{t},54,50,200,4,2,90,15,1700,1\n" for t in range(12))
    )
    paths["CIRRUS"].write_text(
        "#airframe_info\n, , ,gals,gals,gph,ft msl,kt,kt\nLcl Date,Lcl Time,UTCOfst,FQtyL,FQtyR,E1 FFlow,AltMSL,TAS,GndSpd\n"
        + "".join(
            f"2024-01-21,12:00:{t:02d},+00:00,18,19,10,{t},{-1 if t == 0 else 55},45\n"
            for t in range(12)
        )
    )
    for key, path in paths.items():
        public = PublicFile(path.name, path.as_uri(), hashlib.sha256(path.read_bytes()).hexdigest())
        monkeypatch.setattr(measured, key, public)
        if key == "CIRRUS":
            monkeypatch.setattr(measured_fuel, key, public)
    monkeypatch.setattr(measured, "_reference_models", lambda *_: ([frozen_model()], {}))
    unused = tmp_path / "unused"
    result = measured.study(unused, tmp_path / "verified-cache", unused, unused)
    assert len(result["alfa"]["collection_days"]) == 2
    assert len(result["alfa"]["unknown_status_exclusions"]) == 1
    air = result["alfa"]["runs"][0]["targets"]["airspeed"]["all"]
    assert air["scheduled_pairs"] == 14 and air["common_pairs"] == 0
    assert air["persistence"]["mae"] is None
    for source in ("alfa", "ngafid", "cirrus"):
        assert result[source]["runs"][0]["targets"]["fuel_rate"]["available"] is False
    assert result["cirrus"]["negative_speed_samples"]["airspeed"] == 1
    assert result["cirrus"]["runs"][0]["targets"]["airspeed"]["all"]["common_pairs"] == 6
    assert result["ngafid"]["runs"][0]["targets"]["altitude"]["all"]["selected"]["mae"] == 5
    json.dumps(result, allow_nan=False)
