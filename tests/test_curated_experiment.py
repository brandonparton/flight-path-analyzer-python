import json
from copy import deepcopy

import pandas as pd
import pytest

from flight_analyzer.curated_experiment import prepare_manifest, run_curated
from flight_analyzer.evaluation import evaluate_saved
from flight_analyzer.models import load_model
from flight_analyzer.simulation import generate_flight


@pytest.fixture
def manifest(tmp_path):
    spec = {"dataset": "synthetic", "config": {"trees": 4}, "splits": {}}
    for seed, split in enumerate(("train", "validation", "test"), start=10):
        flight = generate_flight(seed, duration_s=600, anomalies=split != "train")
        filename = f"{split}.json"
        if split == "test":
            filename = "test.csv"
            pd.DataFrame(flight["records"]).to_csv(tmp_path / filename, index=False)
        else:
            (tmp_path / filename).write_text(json.dumps(flight), encoding="utf-8")
        spec["splits"][split] = [
            {
                "flight_id": flight["flight_id"],
                "parent_flight_id": flight["flight_id"],
                "path": filename,
                "events": flight["events"],
            }
        ]
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(spec), encoding="utf-8")
    return path


def rewrite(path, callback):
    spec = json.loads(path.read_text())
    callback(spec)
    path.write_text(json.dumps(spec))


def test_train_verify_and_detect_manifest_changes(manifest, tmp_path):
    run = tmp_path / "run"
    result = run_curated(manifest, run)
    assert result["experiment_kind"] == "curated"
    assert result["dataset"] == "synthetic"
    assert result["manifest"]["test"][0]["source"] == "unknown"
    assert load_model(run / "model.joblib").training_source == "synthetic"
    assert result["splits"]["validation"]["labeled_events"] == 3
    evaluated = run_curated(manifest, run, reevaluate=True)
    assert all(result[k] == v for k, v in evaluated.items())
    with pytest.raises(FileExistsError):
        run_curated(manifest, run)
    with pytest.raises(ValueError, match="original input manifest"):
        evaluate_saved(run)
    rewrite(manifest, lambda s: s["config"].update(trees=3))
    with pytest.raises(ValueError, match="differ"):
        run_curated(manifest, run, reevaluate=True)


@pytest.mark.parametrize(
    "change,error",
    [
        (lambda s: s.update(dataset="measured"), "provenance"),
        (lambda s: s["config"].update(typo=True), "Supported training"),
        (lambda s: s["splits"]["train"][0].pop("events"), "explicit events"),
        (lambda s: s["splits"]["test"][0].update(events=[]), "requires both"),
        (lambda s: s["splits"]["validation"][0].update(events=[]), "conflict with embedded"),
        (
            lambda s: s["splits"]["train"][0].update(
                events=[dict(start_s=0, end_s=5, category="test")]
            ),
            "normal",
        ),
        (lambda s: s["splits"]["test"][0]["events"][0].update(end_s=900), "bounds"),
        (lambda s: s["splits"]["test"][0]["events"][0].update(start_s=True), "finite seconds"),
        (lambda s: s["splits"]["test"][0]["events"][0].pop("category"), "category"),
        (
            lambda s: s["splits"]["test"][0].update(flight_id=s["splits"]["train"][0]["flight_id"]),
            "Duplicate",
        ),
        (
            lambda s: s["splits"]["test"][0].update(path=s["splits"]["train"][0]["path"]),
            "Duplicate",
        ),
        (lambda s: s["splits"].pop("validation"), "train, validation and test"),
    ],
)
def test_invalid_inputs_are_rejected_before_training(manifest, change, error):
    rewrite(manifest, change)
    with pytest.raises(ValueError, match=error):
        prepare_manifest(manifest)


def test_same_flight_renamed_cannot_cross_splits(manifest):
    spec = json.loads(manifest.read_text())
    raw = json.loads((manifest.parent / "train.json").read_text())
    for row in raw["records"]:
        row["time"] += 100
    raw["flight_id"] = "relabeled"
    (manifest.parent / "different.json").write_text(json.dumps(raw))
    spec["splits"]["validation"].append(
        dict(
            path="different.json",
            flight_id="relabeled",
            parent_flight_id="other-declared-sortie",
            events=[],
        )
    )
    manifest.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="Duplicate source digest or normalized"):
        prepare_manifest(manifest)


def test_channel_provenance_and_unknown_reference_classes_rejected(manifest):
    path = manifest.parent / "train.json"
    raw = json.loads(path.read_text())
    copy = deepcopy(raw)
    copy["metadata"]["provenance"] = {"pitch": "measured"}
    path.write_text(json.dumps(copy))
    with pytest.raises(ValueError, match="provenance"):
        prepare_manifest(manifest)
    raw["records"][1]["flight_phase"] = "unknown"
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="reference flight_phase"):
        prepare_manifest(manifest)


def test_missing_extra_channels_can_train_sparse_detectors(manifest, tmp_path):
    spec = json.loads(manifest.read_text())
    for name, items in spec["splits"].items():
        path = manifest.parent / items[0]["path"]
        if path.suffix == ".json":
            raw = json.loads(path.read_text())
            frame = pd.DataFrame(raw["records"])
        else:
            frame = pd.read_csv(path)
        partial = frame[["time", "altitude", "airspeed", "flight_phase"]]
        filename = f"{name}-partial.csv"
        partial.to_csv(manifest.parent / filename, index=False)
        items[0]["path"] = filename
    manifest.write_text(json.dumps(spec))
    result = run_curated(manifest, tmp_path / "sparse")
    assert "phase_z" in result["anomaly"]
    assert "isolation_forest" not in result["anomaly"]
    assert "fuel_rate" not in result["forecast"]


def test_fragments_from_one_sortie_stay_in_one_partition(manifest):
    spec = json.loads(manifest.read_text())
    train = spec["splits"]["train"][0]
    raw = json.loads((manifest.parent / train["path"]).read_text())
    # An excerpt has different row count, source digest, normalized digest and flight ID.
    fragment = {**raw, "flight_id": "fragment", "records": raw["records"][10:61]}
    fragment["metadata"]["sortie_id"] = train["parent_flight_id"]
    (manifest.parent / "fragment.json").write_text(json.dumps(fragment))
    entry = {"flight_id": "fragment", "path": "fragment.json", "events": []}
    spec["splits"]["train"].append(entry)
    manifest.write_text(json.dumps(spec))
    _, _, _, record = prepare_manifest(manifest)
    assert record["train"][1]["parent_flight_id"] == train["parent_flight_id"]
    spec["splits"]["train"].pop()
    spec["splits"]["validation"].append(entry)
    manifest.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="multiple splits"):
        prepare_manifest(manifest)


def test_missing_and_conflicting_sortie_identity_fail(manifest):
    rewrite(manifest, lambda spec: spec["splits"]["train"][0].pop("parent_flight_id"))
    with pytest.raises(ValueError, match="needs parent_flight_id"):
        prepare_manifest(manifest)
    rewrite(
        manifest,
        lambda spec: spec["splits"]["train"][0].update(parent_flight_id="a", sortie_id="b"),
    )
    with pytest.raises(ValueError, match="Conflicting parent_flight_id"):
        prepare_manifest(manifest)


def test_utc_overlap_checks_known_aircraft_with_distinct_mission_ids(manifest):
    for split in ("train", "validation"):
        path = manifest.parent / f"{split}.json"
        raw = json.loads(path.read_text())
        raw["metadata"]["aircraft_id"] = "TEST-AIRCRAFT"
        for row in raw["records"]:
            row["timestamp"] = (
                pd.Timestamp("2025-04-01T09:00Z") + pd.Timedelta(seconds=row["time"])
            ).isoformat()
        path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="Overlapping UTC"):
        prepare_manifest(manifest)
    raw["metadata"]["aircraft_id"] = "INDEPENDENT-AIRCRAFT"
    path.write_text(json.dumps(raw))
    prepare_manifest(manifest)
