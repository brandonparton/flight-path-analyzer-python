import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier

from flight_analyzer import phase_transfer_study as study
from flight_analyzer.evaluation import DEFAULT_CONFIG, prepare_splits
from flight_analyzer.external_sources import PublicFile
from flight_analyzer.features import PHASE_FEATURES, flight_features
from flight_analyzer.models import Sample


def motion_frame():
    return pd.DataFrame(
        {
            "time": [0, 1, 2, 4, 9, 32],
            "altitude": [700, 700, 710, 730, 750, 800],
            "ground_speed": [4, 11, 26, 35, 50, 58],
            "airspeed": [0, 10, 25, 40, 55, 62],
            "vertical_speed": [0, 0, 200, 300, 600, 620],
            "pitch": [1, 1, 4, 7, 8, 8],
            "throttle": [15, 65, 80, 90, 90, 88],
        }
    )


def small_reference(train):
    columns = list(PHASE_FEATURES)
    features = pd.concat([s.x[columns] for s in train], ignore_index=True)
    fill = features.median().fillna(0)
    phase_model = RandomForestClassifier(n_estimators=4, max_depth=4, random_state=11).fit(
        features.fillna(fill), np.concatenate([s.frame.flight_phase for s in train])
    )
    return SimpleNamespace(
        window_s=30,
        confirmation_s=0,
        phase_model=phase_model,
        phase_fill=fill,
        training_source="synthetic",
    )


def test_motion_inputs_use_only_observed_prefix_and_physical_units():
    f = motion_frame()
    masked = study.motion_inputs(f, 30, ("throttle", "airspeed"))
    prefix = study.motion_inputs(f.iloc[:4], 30, ("throttle", "airspeed"))
    pd.testing.assert_frame_equal(prefix, masked.iloc[:4])
    assert masked.initial_field_height.tolist() == [0, 0, 10, 30, 50, 100]
    assert masked.throttle.isna().all() and masked.airspeed.isna().all()
    assert masked.recent_min_ground_speed.iloc[-1] == 35
    assert masked.recent_max_ground_speed.iloc[-1] == 58
    assert np.isnan(masked.ground_flight_path_angle.iloc[1])
    assert masked.ground_flight_path_angle.iloc[4] == pytest.approx(
        np.degrees(np.arctan2(600, 50 * 6076.11549 / 60))
    )
    assert study.motion_rules(prefix).tolist() == study.motion_rules(masked)[:4].tolist()
    offset = study.motion_inputs(f.assign(altitude=f.altitude + 5000), 30)
    assert offset.initial_field_height.equals(masked.initial_field_height)
    airborne = f.assign(ground_speed=50)
    assert study.motion_inputs(airborne, 30).initial_field_height.isna().all()
    assert study.motion_rules(
        study.motion_inputs(f.drop(columns=["ground_speed", "airspeed"]), 30)
    ).tolist() == ["unknown"] * len(f)


def test_training_is_invariant_to_throttle_and_inference_ignores_reference_labels():
    frame = motion_frame().assign(
        flight_phase=["ground", "ground", "takeoff", "climb", "climb", "cruise"]
    )

    def sample(f):
        return Sample("demo", f, flight_features(f), [])

    train = [sample(frame)]
    reference = small_reference(train)
    a = study.fit_candidates(train, reference)
    b = study.fit_candidates([sample(frame.assign(throttle=[4, 5, 6, 7, 8, 9]))], reference)
    x = study.motion_inputs(frame, 30)
    with_different_labels = study.motion_inputs(frame.assign(flight_phase="descent"), 30)
    for key, item in a.items():
        assert "throttle" not in item.fill and "flight_phase" not in item.fill
        assert item.description() == b[key].description()
        np.testing.assert_array_equal(
            item.predict(x, 0, 30), b[key].predict(with_different_labels, 0, 30)
        )
    assert set(a["motion_forest"].fill.index) == set(study.MOTION)
    assert "ground_flight_path_angle" not in a["no_throttle_forest"].fill


def test_study_keeps_fresh_flights_and_native_phase_mask(tmp_path, monkeypatch):
    config = DEFAULT_CONFIG | {"train_flights": 2, "validation_flights": 2, "test_flights": 2}
    split, manifest = prepare_splits(config)
    bundle = small_reference(split["train"])
    model = tmp_path / "model"
    model.write_bytes(b"fixture")
    ref = tmp_path / "benchmark.json"
    record = dict(
        model_sha256=hashlib.sha256(model.read_bytes()).hexdigest(),
        environment={},
        config=config,
        manifest=manifest,
    )
    ref.write_text(json.dumps(record))
    source = tmp_path / "ngafid.csv"
    source.write_text(
        "DateTime,AltAGL,TAS,GndSpd,VSpd,Pitch,Roll,HDG,OAT,E1 RPM,FlPhase\n"
        + "".join(
            f"{t},{t},54,50,200,4,2,90,15,1700,{phase}\n"
            for t, phase in enumerate([0, 1, 2, 5, 3, 4])
        )
    )
    monkeypatch.setattr(
        study,
        "NGAFID",
        PublicFile(source.name, source.as_uri(), hashlib.sha256(source.read_bytes()).hexdigest()),
    )
    monkeypatch.setattr(study, "load_model", lambda _: bundle)
    result = study.study(model, ref, tmp_path / "cache")
    assert result["manifest"]["test"][0]["seed"] == study.FRESH_TEST_SEED
    assert result["manifest"]["train"] == manifest["train"]
    assert result["manifest"]["validation"] == manifest["validation"]
    assert set(result["synthetic"]["test"]) == set(study.PROJECTIONS)
    measured = result["measured"]["candidates"]
    assert len(measured) == 5
    for candidate in measured.values():
        assert candidate["comparable_rows"] == 5
        assert candidate["transitions"]["actual"] == 3  # no transition across the unmapped sample
        assert np.sum(candidate["confusion_matrix"]) == 5
        assert sum(candidate["unmapped_reference_predictions"].values()) == 1
    assert (
        result["synthetic"]["test"]["full"]["motion_rules"]
        == result["synthetic"]["test"]["no_throttle"]["motion_rules"]
    )
    json.dumps(result, allow_nan=False)
    ref.write_text(json.dumps(record | {"model_sha256": "incorrect"}))
    with pytest.raises(ValueError, match="checksum"):
        study.study(model, ref, tmp_path / "cache")
    ref.write_text(json.dumps(record | {"manifest": manifest | {"train": []}}))
    with pytest.raises(ValueError, match="training and validation"):
        study.study(model, ref, tmp_path / "cache")
    ref.write_text(
        json.dumps(record | {"manifest": manifest | {"test": [{"seed": study.FRESH_TEST_SEED}]}})
    )
    with pytest.raises(ValueError, match="overlap"):
        study.study(model, ref, tmp_path / "cache")
    ref.write_text(json.dumps(record))
    bundle.training_source = "measured"
    with pytest.raises(ValueError, match="synthetic reference"):
        study.study(model, ref, tmp_path / "cache")
