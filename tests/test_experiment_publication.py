import hashlib
import json
import os
import sqlite3
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from threading import Barrier

import joblib
import pytest

from flight_analyzer import evaluation
from flight_analyzer.curated_experiment import run_curated


def test_concurrent_publishers_commit_only_the_winning_model_and_metrics(tmp_path, monkeypatch):
    barrier = Barrier(2)
    save = evaluation.save_model

    def rendezvous(value, path):
        save(value, path)
        barrier.wait(timeout=10)

    monkeypatch.setattr(evaluation, "save_model", rendezvous)

    def publish(tag):
        try:
            evaluation._publish_experiment(tmp_path, tag, {"experiment": tag})
            return tag
        except FileExistsError:
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        winners = [value for value in pool.map(publish, ["first", "second"]) if value]
    (winner,) = winners
    report = json.loads((tmp_path / "benchmark.json").read_text())
    model = tmp_path / "model.joblib"
    assert report["experiment"] == joblib.load(model) == winner
    assert report["model_sha256"] == hashlib.sha256(model.read_bytes()).hexdigest()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["benchmark.json", "model.joblib"]


def test_link_failure_rolls_back_without_touching_unrelated_files(tmp_path, monkeypatch):
    notes = tmp_path / "keep.txt"
    notes.write_text("untouched")
    link = evaluation.os.link

    def fail_report(source, destination):
        if destination.name == "benchmark.json":
            raise PermissionError("simulated publication failure")
        link(source, destination)

    with monkeypatch.context() as scoped:
        scoped.setattr(evaluation.os, "link", fail_report)
        with pytest.raises(PermissionError, match="simulated publication failure"):
            evaluation._publish_experiment(tmp_path, "first", {})
    assert list(tmp_path.iterdir()) == [notes]
    evaluation._publish_experiment(tmp_path, "retry", {"tag": "retry"})
    assert notes.read_text() == "untouched"
    assert joblib.load(tmp_path / "model.joblib") == "retry"


def test_process_exit_after_model_link_recovers_its_own_staged_benchmark(tmp_path):
    code = """
import os, sys
from pathlib import Path
from flight_analyzer import evaluation
link = os.link
def stop_after_model(source, destination):
    link(source, destination)
    if destination.name == "model.joblib":
        os._exit(79)
evaluation.os.link = stop_after_model
evaluation._publish_experiment(Path(sys.argv[1]), "prior model", {"tag": "prior benchmark"})
"""
    stopped = subprocess.run([sys.executable, "-c", code, str(tmp_path)], timeout=30)
    assert stopped.returncode == 79
    model = tmp_path / "model.joblib"
    assert model.exists() and not (tmp_path / "benchmark.json").exists()
    with pytest.raises(FileExistsError, match="Recovered"):
        evaluation.run_experiment(tmp_path)
    report = json.loads((tmp_path / "benchmark.json").read_text())
    assert report == {
        "tag": "prior benchmark",
        "model_sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
    }
    assert joblib.load(model) == "prior model"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["benchmark.json", "model.joblib"]
    with pytest.raises(FileExistsError, match="preserve"):
        run_curated(tmp_path / "missing-manifest.json", tmp_path)


@pytest.mark.parametrize("foreign", ["benchmark.json", "model.joblib"])
def test_unrelated_files_at_reserved_names_rejected_before_training(tmp_path, foreign):
    path = tmp_path / foreign
    path.write_bytes(b"foreign content")
    with pytest.raises(FileExistsError, match="preserve"):
        evaluation.run_prepared_experiment(tmp_path, {}, {}, {}, 0)
    with pytest.raises(FileExistsError, match="preserve"):
        evaluation.run_experiment(tmp_path, Path("missing-config.json"))
    assert path.read_bytes() == b"foreign content"


@pytest.mark.parametrize(
    "problem",
    ["foreign marker", "different digest", "stage symlink", "report symlink", "guard symlink"],
)
def test_recovery_leaves_unverified_files_intact(tmp_path, problem):
    directory = tmp_path / "output"
    directory.mkdir()
    stage = directory / ".flight-run-test"
    actual = tmp_path / "elsewhere" if problem == "stage symlink" else stage
    actual.mkdir()
    model = directory / "model.joblib"
    model.write_bytes(b"prior model")
    os.link(model, actual / model.name)
    report = actual / "benchmark.json"
    model_hash = hashlib.sha256(model.read_bytes()).hexdigest()
    report.write_text(json.dumps({"model_sha256": model_hash, "note": "foreign"}))
    guard = actual / "publisher.sqlite3"
    with closing(sqlite3.connect(guard)) as db, db:
        db.execute(
            "CREATE TABLE flight_publication (stage TEXT, model_digest TEXT, report_digest TEXT)"
        )
        db.execute(
            "INSERT INTO flight_publication VALUES (?, ?, ?)",
            (
                "foreign" if problem == "foreign marker" else stage.name,
                model_hash,
                "x"
                if problem == "different digest"
                else hashlib.sha256(report.read_bytes()).hexdigest(),
            ),
        )
    if problem.endswith("symlink"):
        try:
            if problem == "stage symlink":
                stage.symlink_to(actual, target_is_directory=True)
            else:
                path = guard if problem == "guard symlink" else report
                outside = tmp_path / path.name
                path.rename(outside)
                path.symlink_to(outside)
        except OSError as exc:
            if sys.platform == "win32" and problem == "stage symlink" and exc.winerror == 1314:
                import _winapi

                _winapi.CreateJunction(str(actual), str(stage))
            else:
                pytest.skip(f"File system lacks symlink privileges: {exc}")
    with pytest.raises((FileExistsError, ValueError)):
        evaluation.check_experiment_destination(directory)
    assert model.read_bytes() == b"prior model"
    assert not (directory / report.name).exists()
    assert guard.exists() and report.exists() and (actual / model.name).exists()
