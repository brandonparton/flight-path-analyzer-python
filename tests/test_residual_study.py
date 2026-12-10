import json
from pathlib import Path

import numpy as np
import pytest

from scripts.benchmark_residuals import calibrate, study


class ValidationFlight:
    def __init__(self, labels):
        self.labels = np.asarray(labels)


def test_fusion_scales_exclude_labeled_events_and_unpaired_rows():
    samples = [ValidationFlight([False, False, False, False, True])]
    original = np.array([-2.0, -1.0, 0.0, np.nan, 50.0])
    residual = np.array([0.1, 0.5, 1.1, 4.0, 60.0])
    first = calibrate(samples, [(original, residual)])
    original[-1] = -500
    residual[-2:] = [9_000, 7_000]
    assert calibrate(samples, [(original, residual)]) == first
    assert first["normal_validation_rows"] == 3
    assert first["residual_cutoff"] == pytest.approx(np.quantile([0.1, 0.5, 1.1], 0.99))
    with pytest.raises(ValueError, match="variation"):
        calibrate(samples, [(original, np.ones(5))])
    with pytest.raises(ValueError, match="both detector and forecast"):
        calibrate(samples, [(np.full(5, np.nan), residual)])


def test_residual_experiment_rejects_unmatched_artifacts(tmp_path):
    (tmp_path / "model.joblib").write_bytes(b"mismatch")
    (tmp_path / "benchmark.json").write_text(
        json.dumps({"experiment_kind": "generated", "model_sha256": "bad"})
    )
    with pytest.raises(ValueError, match="matched"):
        study(tmp_path)


def test_fusion_record_uses_fresh_complete_flights_and_matched_model():
    directory = Path(__file__).resolve().parents[1] / "experiments"
    benchmark = json.loads((directory / "benchmark.json").read_text())
    record = json.loads((directory / "residual-fusion.json").read_text())
    assert record["reference_model_sha256"] == benchmark["model_sha256"]
    earlier = {flight["flight_id"] for split in benchmark["manifest"].values() for flight in split}
    fresh = {flight["flight_id"] for flight in record["test_manifest"]}
    assert len(fresh) == 18
    assert not fresh & earlier
    metrics = list(record["metrics"].values())
    assert {m["scored_rows"] for m in metrics} == {metrics[0]["scored_rows"]}
    assert {m["labeled_events"] for m in metrics} == {
        sum(f["events"] for f in record["test_manifest"])
    }
