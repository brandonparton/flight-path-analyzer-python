import hashlib
import json

import joblib
import pandas as pd
import pytest

from flight_analyzer import phase_compare_cli as compare
from flight_analyzer.cli import main
from flight_analyzer.evaluation import DEFAULT_CONFIG, prepare_splits
from flight_analyzer.models import fit_model, save_model
from flight_analyzer.phase_transfer_study import MOTION


@pytest.fixture(scope="module")
def synthetic_reference(tmp_path_factory):
    folder = tmp_path_factory.mktemp("phase-reference")
    config = DEFAULT_CONFIG | {
        "train_flights": 2,
        "validation_flights": 2,
        "test_flights": 2,
        "trees": 3,
    }
    splits, manifest = prepare_splits(config)
    bundle = fit_model(
        splits["train"],
        splits["validation"],
        seed=config["seed"],
        window_s=30,
        horizon_s=5,
        trees=3,
    )
    model = folder / "model.joblib"
    save_model(bundle, model)
    reference = {
        "model_sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
        "dataset": "synthetic",
        "manifest": manifest,
        "config": config,
    }
    (folder / "benchmark.json").write_text(json.dumps(reference))
    return model


def call(input_path, output, model, *rest):
    return main(
        ["compare-phases", str(input_path), str(output), "--model", str(model), *map(str, rest)]
    )


def test_real_model_cli_keeps_one_row_per_fix_and_ignores_provider_labels(
    tmp_path, synthetic_reference, capsys, monkeypatch
):
    src, out, cache = (tmp_path / p for p in ("flight.json", "comparison.csv", "phase.joblib"))
    records = [
        {"timestamp": "2024-05-01T12:00:00+02:00", "altitude": 18, "ground_speed": 0, "pitch": 1},
        {"timestamp": "2024-05-01T12:00:01+02:00", "altitude": 19, "airspeed": -1},
        {"timestamp": "2024-05-01T12:00:03+02:00", "altitude": 22, "ground_speed": 27, "pitch": 4},
        {"timestamp": "2024-05-01T12:01:13+02:00", "altitude": None, "ground_speed": None},
    ]
    payload = {
        "flight_id": "review",
        "source": "measured",
        "metadata": {
            "provenance": {"altitude": "calculated", "ground_speed": "measured"},
            "altitude_reference": "AGL",
        },
        "records": records,
    }
    src.write_text(json.dumps(payload))
    original = src.read_bytes()
    assert call(src, out, synthetic_reference, "--candidate-cache", cache) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["candidate_cache"] == "created" and summary["samples"] == 4
    assert src.read_bytes() == original
    rows = pd.read_csv(out)
    assert rows.elapsed_s.tolist() == [0, 1, 3, 73]
    assert pd.Timestamp(rows.timestamp_utc.iloc[0]) == pd.Timestamp("2024-05-01T10:00:00Z")
    assert rows.altitude_provenance.tolist() == ["calculated"] * 4
    assert rows.throttle_provenance.tolist() == ["unavailable"] * 4
    assert rows.ground_speed_provenance.tolist() == ["measured"] * 4
    assert rows.vertical_rate_evidence.tolist() == [
        "unavailable",
        "calculated_from_altitude",
        "calculated_from_altitude",
        "unavailable",
    ]
    assert rows.motion_inputs_supported.tolist() == [True, False, True, False]
    assert rows.reference_inputs_supported.tolist() == [True, True, True, False]
    assert pd.isna(rows.motion_forest_disagrees_with_reference_forest.iloc[1])
    assert rows.motion_forest.iloc[-1] == rows.reference_forest.iloc[-1] == "unknown"
    assert rows.altitude_reference.iloc[0] == "AGL" and not rows.airspeed_available.any()
    assert rows.data_source.iloc[0] == "measured"
    assert (
        rows.raw_source_sha256.iloc[0]
        == rows.input_file_sha256.iloc[0]
        == hashlib.sha256(original).hexdigest()
    )

    def fail_refit(*args):
        pytest.fail("Existing compatible cache should be reused without fitting")

    monkeypatch.setattr(compare, "_fit_training_record", fail_refit)
    for record in records:
        record["flight_phase"] = "landing"
        record["reference_phase"] = "private annotation"
    payload["events"] = [{"category": "private event"}]
    src.write_text(json.dumps(payload))
    other = tmp_path / "second.csv"
    assert call(src, other, synthetic_reference, "--candidate-cache", cache) == 0
    assert json.loads(capsys.readouterr().out)["candidate_cache"] == "loaded"
    modified = pd.read_csv(other)
    pd.testing.assert_frame_equal(
        rows.drop(columns=["raw_source_sha256", "input_file_sha256"]),
        modified.drop(columns=["raw_source_sha256", "input_file_sha256"]),
    )
    assert "private" not in other.read_text()
    assert call(src, out, synthetic_reference, "--candidate-cache", cache) == 1
    assert "already exists" in capsys.readouterr().err


def test_cache_validation_and_incompatible_paths(tmp_path, synthetic_reference, capsys):
    src, cache, out = (tmp_path / p for p in ("small.csv", "phase.joblib", "out.csv"))
    src.write_text("time,ground_speed,pitch\n20,1,2\n")
    assert call(src, out, synthetic_reference, "--source", "simulated", "--flight-id", " A1 ") == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["candidate_cache"] == "fitted_in_memory"
    rows = pd.read_csv(out)
    assert (
        rows.timestamp_utc.isna().all()
        and rows.source_time_s.tolist() == [20]
        and rows.elapsed_s.tolist() == [0]
    )
    assert rows.pitch_provenance.tolist() == ["synthetic"]
    unused = tmp_path / "unwritten.csv"
    assert call(src, unused, synthetic_reference, "--candidate-cache", cache) == 0
    capsys.readouterr()
    after = tmp_path / "after.csv"
    cached = joblib.load(cache)
    bad = dict(cached, identity={})
    joblib.dump(bad, cache)
    assert call(src, after, synthetic_reference, "--candidate-cache", cache) == 1
    assert "does not match" in capsys.readouterr().err
    cached["variants"]["motion_forest"].fill = cached["variants"]["motion_forest"].fill.drop(
        MOTION[0]
    )
    joblib.dump(cached, cache)
    assert call(src, after, synthetic_reference, "--candidate-cache", cache) == 1
    assert "schema" in capsys.readouterr().err
    cache.write_bytes(b"bad bytes")
    assert call(src, after, synthetic_reference, "--candidate-cache", cache) == 1
    assert "Unreadable" in capsys.readouterr().err
    assert not after.exists()
    bad_ref = tmp_path / "wrong.json"
    bad_ref.write_text('{"dataset":"synthetic","model_sha256":"nope"}')
    assert call(src, after, synthetic_reference, "--reference", bad_ref) == 1
    assert "matching synthetic benchmark" in capsys.readouterr().err
    reference = json.loads(synthetic_reference.with_name("benchmark.json").read_text())
    reference["manifest"]["train"][0]["content_sha256"] = "bad"
    bad_ref.write_text(json.dumps(reference))
    assert call(src, after, synthetic_reference, "--reference", bad_ref) == 1
    assert "training manifest" in capsys.readouterr().err
    assert call(src, src, synthetic_reference) == 1
    assert call(src, after, synthetic_reference, "--candidate-cache", synthetic_reference) == 1
    assert call(src, tmp_path / "bad.txt", synthetic_reference) == 1
    assert src.read_text().startswith("time,ground_speed,pitch") and not after.exists()


def test_spreadsheet_identity_and_source_sheet_are_exported(tmp_path, synthetic_reference):
    src = tmp_path / "missions.xlsx"
    with pd.ExcelWriter(src) as writer:
        for sheet in ("first", "second"):
            pd.DataFrame({"time": [1, 4], "ground_speed": [3, 6], "pitch": [1, 4]}).to_excel(
                writer, sheet_name=sheet, index=False
            )
    out = tmp_path / "sheet.csv"
    assert (
        call(
            src,
            out,
            synthetic_reference,
            "--sheet",
            "second",
            "--flight-id",
            "selected",
            "--source",
            "measured",
        )
        == 0
    )
    row = pd.read_csv(out).iloc[0]
    assert (
        row.flight_id == "selected" and row.worksheet == "second" and row.data_source == "measured"
    )


def test_html_destination_matches_csv_counts_without_ancillary_text(
    tmp_path, synthetic_reference, capsys
):
    src, csv, page, cache = [
        tmp_path / name
        for name in ("source.csv", "comparison.csv", "comparison.html", "candidates.joblib")
    ]
    src.write_text(
        "time,altitude,ground_speed,pitch,reference_phase\n0,5,1,2,PRIVATE-LABEL\n2,15,20,3,PRIVATE-LABEL\n"
    )
    common = ("--source", "PRIVATE-OUTCOME", "--candidate-cache", cache)
    assert call(src, csv, synthetic_reference, *common) == 0
    c = json.loads(capsys.readouterr().out)
    assert call(src, page, synthetic_reference, *common) == 0
    h = json.loads(capsys.readouterr().out)
    for key in (
        "samples",
        "comparable_samples",
        "motion_forest_vs_reference_forest_disagreements",
        "identity",
    ):
        assert h[key] == c[key]
    exported = page.read_text(encoding="utf-8")
    assert 'id="phase-comparison"' in exported and "PRIVATE-" not in exported
    assert all(
        v in exported
        for v in (
            "Reference rules",
            "Reference forest",
            "Motion rules",
            "No-throttle forest",
            "Motion forest",
        )
    )
    assert "plotly.js v" in exported and '<script src="https:' not in exported
    assert call(src, page, synthetic_reference, *common) == 1
    assert "already exists" in capsys.readouterr().err
