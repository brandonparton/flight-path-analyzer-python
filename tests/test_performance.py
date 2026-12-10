import json
import subprocess
import sys
from pathlib import Path

import pytest

from flight_analyzer.performance import benchmark_figures

ROOT = Path(__file__).resolve().parents[1]


def test_recorded_experiment_charts_match_metrics():
    record = json.loads((ROOT / "experiments" / "benchmark.json").read_text(encoding="utf-8"))
    figures = benchmark_figures(record)
    assert len(figures) == 7 + 2 * len(record["forecast_method"])
    assert len(figures[-3].data[0].cells.values[0]) == len(record["phase_validation_trials"])
    assert "Pooled cutoff" in figures[-2].data[0].cells.values[0]
    matrix = figures[1].data
    assert len(matrix) == len(record["classification"])
    for trace, phase in zip(matrix, record["classification"].values(), strict=True):
        assert list(trace.x) == phase["labels"]
        assert list(trace.y) == phase["labels"]
        assert [list(row) for row in trace.z] == phase["confusion_matrix"]
    curves = figures[3].data
    first = next(iter(record["anomaly"].values()))
    assert list(curves[0].x) == first["precision_recall_curve"]["x"]
    assert list(curves[1].y) == first["roc_curve"]["y"]
    assert len(curves) == 2 * len(record["anomaly"])
    for index, (target, method) in enumerate(record["forecast_method"].items()):
        residual = figures[5 + 2 * index].data[0]
        assert sum(residual.y) == record["forecast"][target][method]["rows"]
    assert sum(figures[-1].data[0].x) == pytest.approx(1)


def test_performance_requires_executed_metrics():
    with pytest.raises(ValueError, match="benchmark results"):
        benchmark_figures({})
    with pytest.raises(ValueError, match="Incomplete model benchmark"):
        benchmark_figures({"classification": {"rules": {}}, "anomaly": {"phase_mad": {}}})


def test_storage_benchmark_script(tmp_path):
    path = ROOT / "scripts" / "benchmark_storage.py"
    out = tmp_path / "storage.json"
    subprocess.run(
        [sys.executable, str(path), "--rows", "10", "--repeats", "2", "--output", str(out)],
        check=True,
        timeout=60,
    )
    result = json.loads(out.read_text(encoding="utf-8"))
    assert result["rows"] == 10
    assert len(result["raw_sha256"]) == 64
    assert len(result["csv_reads_s"]) == len(result["parquet_reads_s"]) == 2
    assert result["dataframe_bytes"] >= 10 * 3 * 8
    assert result["median_csv_read_s"] >= 0
